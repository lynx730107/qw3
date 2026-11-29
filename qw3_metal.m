#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>

#include <stdint.h>
#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <math.h>

#include "qw3_metal.h"

extern const uint8_t qw3_ksigns_iq2xs[128];
extern const uint16_t qw3_iq1_grid[2048];
extern const uint16_t qw3_iq2xxs_kgrid[256];
extern const uint16_t qw3_iq2xs_kgrid[512];
extern const uint16_t qw3_iq2s_kgrid[1024];
extern const uint16_t qw3_iq3xxs_kgrid[256];
#include "qw3_runtime_fingerprint.h"

/*
 * Minimal Metal bridge for qw3.
 *
 * This intentionally starts much smaller than ds4_metal.m: initialize the
 * device/queue and expose the GGUF tensor-data region as a shared Metal buffer.
 * Actual graph kernels will grow from this boundary one primitive at a time.
 */

static id<MTLDevice> g_device;
static unsigned char g_kernel_fingerprint[CC_SHA256_DIGEST_LENGTH];

void qw3_metal_kernel_fingerprint(unsigned char out[32]) {
    static const char *names[] = QW3_RUNTIME_ENV_NAMES;
    NSMutableData *identity = [NSMutableData dataWithBytes:g_kernel_fingerprint length:32];
    for (size_t i = 0; names[i]; i++) {
        const char *value = getenv(names[i]);
        const unsigned char present = value != NULL;
        [identity appendBytes:names[i] length:strlen(names[i]) + 1];
        [identity appendBytes:&present length:1];
        if (value) [identity appendBytes:value length:strlen(value) + 1];
    }
    CC_SHA256([identity bytes], (CC_LONG)[identity length], out);
}
static id<MTLCommandQueue> g_queue;
static id<MTLCommandBuffer> g_batch_cb;
static id<MTLComputeCommandEncoder> g_batch_enc;
static int g_batch_concurrent;
static int g_batch_separate_encoders;
static NSMutableArray<id<MTLCommandBuffer>> *g_pending_cbs;

static NSMutableArray<id<MTLBuffer>> *g_model_buffers;
static NSMutableDictionary<NSString *, id<MTLBuffer>> *g_model_temp_buffers;
static id<MTLBuffer> g_iq3s_kgrid_buffer;
static id<MTLBuffer> g_iq3s_expanded_kgrid_buffer;
static id<MTLBuffer> g_iq_signs_buffer;
static id<MTLBuffer> g_iq1_grid_buffer;
static id<MTLComputePipelineState> g_matvec_iq1_pipeline;
static id<MTLComputePipelineState> g_matvec_iq1_add_x0_pipeline;
static id<MTLComputePipelineState> g_matmul_iq1_mpp_pipeline;
static id<MTLComputePipelineState> g_matmul_iq1_mpp_staged128_pipeline;
static id<MTLBuffer> g_iq2xxs_kgrid_buffer;
static id<MTLBuffer> g_iq2xs_kgrid_buffer;
static id<MTLBuffer> g_iq2s_kgrid_buffer;
static id<MTLBuffer> g_iq3xxs_kgrid_buffer;
static id<MTLBuffer> g_iq3xxs_expanded_kgrid_buffer;
static id<MTLLibrary> g_library;
static id<MTLComputePipelineState> g_rmsnorm_plain_pipeline;
static id<MTLComputePipelineState> g_rmsnorm_weight_f32_pipeline;
static id<MTLComputePipelineState> g_rmsnorm_weight_f32_rows_pipeline;
static id<MTLComputePipelineState> g_rmsnorm_weight_f32_rows_to_out_pipeline;
static id<MTLComputePipelineState> g_rmsnorm_weight_f32_rows_to_f16_pipeline;
static id<MTLComputePipelineState> g_embed_q8_0_pipeline;
static id<MTLComputePipelineState> g_embed_q8_0_batch_pipeline;
static id<MTLComputePipelineState> g_embed_q3_k_pipeline;
static id<MTLComputePipelineState> g_embed_q3_k_batch_pipeline;
static id<MTLComputePipelineState> g_matvec_q8_0_pipeline;
static id<MTLComputePipelineState> g_matmul_q8_0_batch4_pipeline;
static id<MTLComputePipelineState> g_matmul_q8_0_mm_pipeline;
static id<MTLComputePipelineState> g_matmul_q8_0_mm_bc_pipeline;
static id<MTLComputePipelineState> g_matmul_q8_0_nax_pipeline;
static id<MTLComputePipelineState> g_matmul_q8_0_nax_n64_pipeline;
static id<MTLComputePipelineState> g_matmul_q8_0_nax_n128_pipeline;
static id<MTLComputePipelineState> g_matvec_q8_0_pair_pipeline;
static id<MTLComputePipelineState> g_matvec_q8_0_pair_silu_pipeline;
static id<MTLComputePipelineState> g_shared_gate_up_silu_pipeline;
static id<MTLComputePipelineState> g_matvec_q8_0_inner_scale_add_x0_pipeline;
static id<MTLComputePipelineState> g_matvec_iq4_xs_pipeline;
static id<MTLComputePipelineState> g_matvec_q5_k_pipeline;
static id<MTLComputePipelineState> g_matvec_q2_k_pipeline;
static id<MTLComputePipelineState> g_matvec_q2_k_fast_pipeline;
static id<MTLComputePipelineState> g_matvec_q2_k_add_x0_fast_pipeline;
static id<MTLComputePipelineState> g_matmul_q2_k_batch4_pipeline;
static id<MTLComputePipelineState> g_matmul_q2_k_mpp_pipeline;
static id<MTLComputePipelineState> g_matmul_q2_k_mpp_staged128_pipeline;
static id<MTLComputePipelineState> g_matvec_q4_k_pipeline;
static id<MTLComputePipelineState> g_matvec_q4_k_words_pipeline;
static id<MTLComputePipelineState> g_matvec_q4_k_fast_pipeline;
static id<MTLComputePipelineState> g_matvec_q4_k_add_x0_fast_pipeline;
static int g_dense_q4_words;
static id<MTLComputePipelineState> g_matvec_q3_k_pipeline;
static id<MTLComputePipelineState> g_matmul_q3_k_batch4_pipeline;
static id<MTLComputePipelineState> g_matmul_q3_k_mpp_pipeline;
static id<MTLComputePipelineState> g_matmul_q3_k_mpp_staged128_pipeline;
static id<MTLComputePipelineState> g_matmul_q4_q5_k_mpp_pipeline;
static id<MTLComputePipelineState> g_matmul_q4_q5_k_mpp_staged128_pipeline;

static bool g_partial_dense_tiles;

static bool qw3_metal_dense_staged_rows(uint32_t n_tokens) {
    return n_tokens % 128u == 0u ||
           (g_partial_dense_tiles && n_tokens >= 64u);
}

static int qw3_metal_staged128_enabled(void) {
    const char *env = getenv("QW3_METAL_STAGED128");
    return !env || !env[0] || strcmp(env, "0") != 0;
}

/* Private geometry probes can override this without a production runtime knob. */
#ifndef QW3_METAL_STAGED128_COLUMNS
#define QW3_METAL_STAGED128_COLUMNS(pipeline) 64u
#endif
#ifndef QW3_METAL_STAGED128_THREADS
#define QW3_METAL_STAGED128_THREADS(pipeline) 128u
#endif

int qw3_metal_dense_q3_k_batch_enabled(uint32_t n_tokens) {
    const char *env = getenv("QW3_METAL_DENSE_Q3_K_BATCH");
    if (env && env[0]) return strcmp(env, "0") != 0;
    return n_tokens >= 16u && g_matmul_q3_k_mpp_pipeline != nil;
}
int qw3_metal_dense_q4_q5_k_batch_enabled(uint32_t n_tokens) {
    const char *env = getenv("QW3_METAL_DENSE_Q4_Q5_K_BATCH");
    return n_tokens >= 16u && g_matmul_q4_q5_k_mpp_pipeline != nil &&
        !(env && env[0] && strcmp(env, "0") == 0);
}
static id<MTLComputePipelineState> g_matvec_iq4_nl_pipeline;
static id<MTLComputePipelineState> g_matmul_iq4_nl_mpp_pipeline;
static id<MTLComputePipelineState> g_matvec_iq2_xs_pipeline;
static id<MTLComputePipelineState> g_matvec_iq2_xxs_pipeline;
static NSUInteger g_iq1_decode_simdgroups;
static int g_dense_iq2_vector;
static uint32_t g_dense_iq2_simdgroups;
static id<MTLComputePipelineState> g_matvec_iq2_xxs_sg8_pipeline;
static id<MTLComputePipelineState> g_matvec_iq2_xxs_add_x0_sg8_pipeline;
static id<MTLComputePipelineState> g_matvec_iq2_xs_sg8_pipeline;
static id<MTLComputePipelineState> g_matvec_iq2_xs_add_x0_sg8_pipeline;
static id<MTLComputePipelineState> g_matvec_iq2_s_sg8_pipeline;
static id<MTLComputePipelineState> g_matvec_iq2_s_add_x0_sg8_pipeline;
static id<MTLComputePipelineState> g_matmul_iq2_xs_mpp_pipeline;
static id<MTLComputePipelineState> g_matmul_iq2_xs_mpp_staged128_pipeline;
static id<MTLComputePipelineState> g_matmul_iq2_xxs_mpp_pipeline;
static id<MTLComputePipelineState> g_matmul_iq2_xxs_mpp_staged128_pipeline;
static id<MTLComputePipelineState> g_matvec_iq2_s_pipeline;
static id<MTLComputePipelineState> g_matmul_iq2_s_batch4_pipeline;
static id<MTLComputePipelineState> g_matmul_iq2_s_mpp_pipeline;
static id<MTLComputePipelineState> g_matmul_iq2_s_mpp_staged128_pipeline;
static id<MTLComputePipelineState> g_matvec_iq3_xxs_pipeline;
static id<MTLComputePipelineState> g_matvec_iq3_xxs_sg8_pipeline;
static id<MTLComputePipelineState> g_matvec_iq3_xxs_add_x0_sg8_pipeline;
static id<MTLComputePipelineState> g_matmul_iq3_xxs_batch4_pipeline;
static id<MTLComputePipelineState> g_matmul_iq3_xxs_short_pipeline;
static id<MTLComputePipelineState> g_matmul_iq2_s_short_pipeline;
static id<MTLComputePipelineState> g_matmul_iq3_xxs_mpp_pipeline;
static id<MTLComputePipelineState> g_matmul_iq3_xxs_mpp_staged128_pipeline;

static id<MTLComputePipelineState> g_matvec_q6_k_pipeline;
static id<MTLComputePipelineState> g_matmul_q6_k_mpp_pipeline;
static id<MTLComputePipelineState> g_matmul_q6_k_mpp_staged128_pipeline;
static id<MTLComputePipelineState> g_matvec_iq4_xs_pair_pipeline;
static id<MTLComputePipelineState> g_matvec_iq4_xs_pair_swiglu_pipeline;
static id<MTLComputePipelineState> g_matvec_iq4_xs_add_x0_pipeline;
static id<MTLComputePipelineState> g_matvec_q6_k_add_x0_pipeline;
static id<MTLComputePipelineState> g_matvec_iq4_xs_swiglu_add_x0_pipeline;
static id<MTLComputePipelineState> g_matvec_q6_k_swiglu_add_x0_pipeline;
static id<MTLComputePipelineState> g_matvec_iq3_s_pipeline;
static id<MTLComputePipelineState> g_matvec_iq3_s_sg8_pipeline;
static id<MTLComputePipelineState> g_matvec_iq3_s_add_x0_pipeline;
static id<MTLComputePipelineState> g_matvec_iq3_s_pair_pipeline;
static id<MTLComputePipelineState> g_matvec_pair_iq3xxs_iq3xxs_swiglu_pipeline;
static id<MTLComputePipelineState> g_matvec_pair_iq3xxs_iq3xxs_split_pipeline;
static id<MTLComputePipelineState> g_matvec_pair_iq3xxs_iq3s_swiglu_pipeline;
static id<MTLComputePipelineState> g_matvec_pair_iq3xxs_iq3s_split_pipeline;
static id<MTLComputePipelineState> g_matvec_pair_iq3s_iq3s_swiglu_pipeline;
static id<MTLComputePipelineState> g_matvec_pair_iq3s_iq3s_split_pipeline;
static id<MTLComputePipelineState> g_matvec_pair_iq2s_iq2s_swiglu_pipeline;
static id<MTLComputePipelineState> g_matvec_pair_iq2s_iq2s_split_pipeline;
static id<MTLComputePipelineState> g_matvec_pair_iq2s_iq3xxs_swiglu_pipeline;
static id<MTLComputePipelineState> g_matvec_pair_iq2s_iq3xxs_split_pipeline;
static id<MTLComputePipelineState> g_matvec_pair_iq2s_iq3s_swiglu_pipeline;
static id<MTLComputePipelineState> g_matvec_pair_iq2s_iq3s_split_pipeline;
static id<MTLComputePipelineState> g_matvec_pair_iq2xxs_iq2xxs_swiglu_pipeline;
static id<MTLComputePipelineState> g_matvec_pair_iq2xxs_iq2xs_swiglu_pipeline;
static id<MTLComputePipelineState> g_matvec_pair_iq2xxs_iq2s_swiglu_pipeline;
static id<MTLComputePipelineState> g_matvec_pair_iq2xxs_iq2s_split_pipeline;
static id<MTLComputePipelineState> g_matvec_pair_iq2xxs_iq3xxs_swiglu_pipeline;
static id<MTLComputePipelineState> g_matvec_pair_iq2xxs_iq3xxs_split_pipeline;
static id<MTLComputePipelineState> g_matvec_pair_iq2xs_iq2xs_swiglu_pipeline;
static id<MTLComputePipelineState> g_matvec_pair_iq2xs_iq2s_swiglu_pipeline;
static id<MTLComputePipelineState> g_matvec_pair_iq2xs_iq3xxs_swiglu_pipeline;
static id<MTLComputePipelineState> g_matmul_iq3_s_mpp_pipeline;
static id<MTLComputePipelineState> g_matmul_iq4_xs_mpp_pipeline;
static id<MTLComputePipelineState> g_matmul_iq3_s_mpp_staged128_pipeline;
static id<MTLComputePipelineState> g_matmul_iq3_s_mpp_staged128_k64_pipeline;
static id<MTLComputePipelineState> g_matmul_iq4_xs_mpp_staged128_pipeline;
static id<MTLComputePipelineState> g_moe_iq3_s_pair_batch_pipeline;
static id<MTLComputePipelineState> g_moe_down_iq4_xs_batch_pipeline;
static id<MTLComputePipelineState> g_moe_down_iq4_xs_pair_pipeline;
static id<MTLComputePipelineState> g_moe_down_iq4_xs_batch_reduce_pipeline;
static id<MTLComputePipelineState> g_moe_down_q6_k_batch_pipeline;
static id<MTLComputePipelineState> g_moe_reduce_batch_pipeline;
static id<MTLComputePipelineState> g_moe_iq3_s_prefill_batch_pipeline;
static id<MTLComputePipelineState> g_moe_down_iq4_xs_prefill_reduce_pipeline;
static id<MTLComputePipelineState> g_moe_down_q6_k_prefill_reduce_pipeline;
static id<MTLComputePipelineState> g_moe_topk_expert_map_pipeline;
static id<MTLComputePipelineState> g_moe_iq3_s_prefill_mapped_pipeline;
static id<MTLComputePipelineState> g_moe_iq3_s_prefill_mapped_mpp_pipeline;
static id<MTLComputePipelineState> g_moe_iq3_s_prefill_pair_mapped_pipeline;
static id<MTLComputePipelineState> g_moe_iq3_s_prefill_pair_mapped_mpp_pipeline;
static id<MTLComputePipelineState> g_moe_swiglu_slots_to_hidden_pipeline;
static id<MTLComputePipelineState> g_moe_swiglu_slots_to_mid_f32_pipeline;
static id<MTLComputePipelineState> g_moe_swiglu_slots_to_hidden_f16_pipeline;
static id<MTLComputePipelineState> g_moe_down_iq4_xs_prefill_mapped_pipeline;
static id<MTLComputePipelineState> g_moe_down_iq4_xs_prefill_mapped_mid_f32_pipeline;
static id<MTLComputePipelineState> g_moe_down_iq4_xs_prefill_mapped_mid_f32_mpp_pipeline;
static id<MTLComputePipelineState> g_moe_down_iq4_xs_prefill_mapped_f16_pipeline;
static id<MTLComputePipelineState> g_moe_down_iq4_xs_prefill_mapped_f16_mpp_pipeline;
static id<MTLComputePipelineState> g_moe_down_q6_k_prefill_mapped_pipeline;
static id<MTLComputePipelineState> g_moe_down_q6_k_prefill_mapped_mpp_pipeline;
static id<MTLComputePipelineState> g_moe_down_prefill_reduce_slots_pipeline;
static id<MTLComputePipelineState> g_matvec_f32_pipeline;
static id<MTLComputePipelineState> g_matvec_f32_pair_pipeline;
static id<MTLComputePipelineState> g_matvec_f32_fast_pipeline;
static id<MTLComputePipelineState> g_matmul_f32_batch4_pipeline;
static id<MTLComputePipelineState> g_matmul_f32_pair_batch4_pipeline;
static id<MTLComputePipelineState> g_deltanet_conv1d_zero_pipeline;
static id<MTLComputePipelineState> g_deltanet_conv1d_step_pipeline;
static id<MTLComputePipelineState> g_deltanet_conv1d_batch_pipeline;
static id<MTLComputePipelineState> g_deltanet_conv1d_batch_state_pipeline;
static id<MTLComputePipelineState> g_l2norm_heads_pipeline;
static id<MTLComputePipelineState> g_l2norm_qk_decode_pipeline;
static id<MTLComputePipelineState> g_l2norm_qk_batch_pipeline;
static id<MTLComputePipelineState> g_gqa_q_norm_gate_pipeline;
static id<MTLComputePipelineState> g_gqa_k_norm_pipeline;
static id<MTLComputePipelineState> g_gqa_q_norm_gate_rope_decode_pipeline;
static id<MTLComputePipelineState> g_gqa_k_norm_rope_store_f16_decode_pipeline;
static id<MTLComputePipelineState> g_gqa_q_norm_gate_batch_pipeline;
static id<MTLComputePipelineState> g_gqa_k_norm_batch_pipeline;
static id<MTLComputePipelineState> g_gqa_q_norm_gate_rope_batch_pipeline;
static id<MTLComputePipelineState> g_gqa_k_norm_rope_batch_pipeline;
static id<MTLComputePipelineState> g_rope_heads_pipeline;
static id<MTLComputePipelineState> g_rope_heads_batch_pipeline;
static id<MTLComputePipelineState> g_gqa_single_token_inner_pipeline;
static id<MTLComputePipelineState> g_gqa_attend2_inner_pipeline;
static id<MTLComputePipelineState> g_gqa_attend_n_inner_pipeline;
static id<MTLComputePipelineState> g_gqa_attend_n_inner_heads3_pipeline;
static id<MTLComputePipelineState> g_gqa_prefill_attend_inner_pipeline;
static id<MTLComputePipelineState> g_gqa_prefill_write_cache_pipeline;
static id<MTLComputePipelineState> g_gqa_prefill_cached_attend_inner_pipeline;
static id<MTLComputePipelineState> g_gqa_prefill_cached_attend_block2_pipeline;
static id<MTLComputePipelineState> g_gqa_prefill_cached_attend_block4_pipeline;
static id<MTLComputePipelineState> g_gqa_prefill_cached_attend_src8_pipeline;
static id<MTLComputePipelineState> g_gqa_flash_gate_pipeline;
static id<MTLComputePipelineState> g_gqa_flash_causal_mask_pipeline;
static id<MTLComputePipelineState> g_gqa_flash_pad_pipeline;
static id<MTLComputePipelineState> g_gqa_flash_blk_pipeline;
static id<MTLComputePipelineState> g_gqa_flash_attn_pipeline;
static id<MTLComputePipelineState> g_gqa_flash_decode_pad_pipeline;
static id<MTLComputePipelineState> g_gqa_flash_decode_gate_pipeline;
static id<MTLComputePipelineState> g_gqa_flash_group_reduce_pipeline;
static id<MTLComputePipelineState> g_gqa_flash_group_pipelines[2];
static uint32_t g_gqa_flash_group_pipeline_strides[2];
static uint8_t g_gqa_flash_group_pipeline_unavailable[2];
static id<MTLComputePipelineState> g_gqa_flash_decode_pipelines[2][3][2];
static uint32_t g_gqa_flash_decode_pipeline_strides[2][3][2];
static uint8_t g_gqa_flash_decode_pipeline_unavailable[2][3][2];
static id<MTLComputePipelineState> g_gqa_flash_decode_reduce_pipelines[2];
static int g_gqa_flash_attn_external_enabled;
static id<MTLComputePipelineState> g_gqa_store_token_cache_f16_pipeline;
static id<MTLComputePipelineState> g_gqa_kv_quant_q8_pipeline;
static id<MTLComputePipelineState> g_gqa_attend_n_q8_inner_pipeline;
static id<MTLComputePipelineState> g_gqa_attend_n_split_partial_pipeline;
static id<MTLComputePipelineState> g_gqa_attend_n_split_reduce_pipeline;
static id<MTLComputePipelineState> g_gqa_attend_n_q8_split_partial_pipeline;
static id<MTLComputePipelineState> g_gqa_attend_n_q8_split_reduce_pipeline;
static id<MTLComputePipelineState> g_deltanet_recur_zero_pipeline;
static id<MTLComputePipelineState> g_deltanet_recur_pipeline;
static id<MTLComputePipelineState> g_deltanet_recur_scratch_gates_pipeline;
static id<MTLComputePipelineState> g_deltanet_prepare_scratch_gates_pipeline;
static id<MTLComputePipelineState> g_deltanet_recur_scratch_gates_tiled_pipeline;
static id<MTLComputePipelineState> g_deltanet_fused_gdn_scratch_pipeline;
static id<MTLComputePipelineState> g_deltanet_fused_gdn_cache64_pipeline;
#ifndef QW3_METAL_GDN_PIPELINE
#define QW3_METAL_GDN_PIPELINE(pipeline) (pipeline)
#endif
static id<MTLComputePipelineState> g_deltanet_batch_fused_gdn_pipeline;
static id<MTLComputePipelineState> g_deltanet_batch_recur_tiled_pipeline;
static id<MTLComputePipelineState> g_deltanet_batch_recur_packed8_pipeline;
static id<MTLComputePipelineState> g_deltanet_batch_prep_gates_pipeline;
static id<MTLComputePipelineState> g_deltanet_batch_recur_packed8_precomp_pipeline;
static id<MTLComputePipelineState> g_deltanet_batch_recur_wy32_pipeline;
static id<MTLComputePipelineState> g_deltanet_batch_recur_tiled2_pipeline;
static id<MTLComputePipelineState> g_deltanet_batch_recur_tiled4_pipeline;
static id<MTLComputePipelineState> g_deltanet_batch_gated_rmsnorm_pipeline;
static id<MTLComputePipelineState> g_deltanet_gated_rmsnorm_pipeline;
static id<MTLComputePipelineState> g_residual_rmsnorm_weight_f32_pipeline;
static id<MTLComputePipelineState> g_residual_rmsnorm_update_x0_pipeline;
static id<MTLComputePipelineState> g_residual_rmsnorm_batch_update_x0_pipeline;
static id<MTLComputePipelineState> g_residual_rmsnorm_batch_update_x0_f16_pipeline;
static id<MTLComputePipelineState> g_silu_mul_pipeline;
static id<MTLComputePipelineState> g_silu_mul_to_f16_pipeline;
static id<MTLComputePipelineState> g_matmul_q8_0_nax_f16_pipeline;
static id<MTLComputePipelineState> g_matmul_q8_0_nax_n64_f16_pipeline;
static id<MTLComputePipelineState> g_matmul_q8_0_nax_n128_f16_pipeline;
static id<MTLComputePipelineState> g_matmul_q2_k_mpp_staged128_f16_pipeline;
static id<MTLComputePipelineState> g_matmul_q3_k_mpp_staged128_f16_pipeline;
static id<MTLComputePipelineState> g_matmul_q4_q5_k_mpp_staged128_f16_pipeline;
static id<MTLComputePipelineState> g_matmul_q6_k_mpp_staged128_f16_pipeline;
static id<MTLComputePipelineState> g_matmul_iq1_mpp_staged128_f16_pipeline;
static id<MTLComputePipelineState> g_matmul_iq2_xxs_mpp_staged128_f16_pipeline;
static id<MTLComputePipelineState> g_matmul_iq2_xs_mpp_staged128_f16_pipeline;
static id<MTLComputePipelineState> g_matmul_iq2_s_mpp_staged128_f16_pipeline;
static id<MTLComputePipelineState> g_matmul_iq3_xxs_mpp_staged128_f16_pipeline;
static id<MTLComputePipelineState> g_matmul_iq3_s_mpp_staged128_k64_f16_pipeline;
static id<MTLComputePipelineState> g_matmul_iq4_xs_mpp_staged128_f16_pipeline;
static NSMutableDictionary<NSNumber *, id<MTLComputePipelineState>> *g_dense_ffn_gu_pipelines;
static id<MTLComputePipelineState> g_round_f16_inplace_pipeline;
static id<MTLComputePipelineState> g_copy_rows_pipeline;
static id<MTLComputePipelineState> g_scale_pipeline;
static id<MTLComputePipelineState> g_argmax_blocks_pipeline;
static id<MTLComputePipelineState> g_argmax_penalty_blocks_pipeline;
static id<MTLComputePipelineState> g_topk_penalty_blocks_pipeline;
static id<MTLComputePipelineState> g_add_moe_to_x0_pipeline;
static id<MTLComputePipelineState> g_silu_mul_offsets_pipeline;
static id<MTLComputePipelineState> g_silu_mul_rows_offsets_pipeline;
static id<MTLComputePipelineState> g_scale_x1_scalar_add_x0_pipeline;
static id<MTLComputePipelineState> g_scale_x1_add_x0_pipeline;
static id<MTLComputePipelineState> g_scale_scratch_add_x0_pipeline;
static id<MTLComputePipelineState> g_sigmoid_scale_scratch_add_x0_rows_pipeline;
static id<MTLComputePipelineState> g_router_top8_pipeline;
static id<MTLComputePipelineState> g_router_top8_batch_pipeline;
static id<MTLComputePipelineState> g_matvec_iq3_s_expert_slot_pipeline;
static id<MTLComputePipelineState> g_matvec_iq3_s_expert_slot_pair_pipeline;
static id<MTLComputePipelineState> g_matvec_iq4_xs_expert_slot_pipeline;
static id<MTLComputePipelineState> g_matvec_q6_k_expert_slot_pipeline;
static id<MTLComputePipelineState> g_scale_scratch_add_x0_slot_pipeline;
static const uint8_t *g_model_view_ptrs[32];
static uint64_t g_model_view_offsets[32];
static uint64_t g_model_view_sizes[32];
static uint32_t g_model_view_count;
static char g_device_name[256];

/* Only the measured M5 large projections opt in automatically. A missing
 * optional pipeline, one-token decode and larger prefill keep their old paths. */
static int qw3_metal_dense_short_vector_enabled(uint32_t n_tokens,
                                               uint32_t n_in, uint32_t n_out) {
    if (n_tokens < 2u || n_tokens > 8u || n_in < 4096u || n_out < 4096u) return 0;
    const char *env = getenv("QW3_METAL_DENSE_SHORT_VECTOR");
    return env && env[0] ? strcmp(env, "0") != 0 : strcmp(g_device_name, "Apple M5") == 0;
}
static const void *g_model_map_ptr;
static uint64_t g_model_map_size;
static uint64_t g_model_offset;
static uint64_t g_model_size;
static int g_initialized;
static int g_metal4_runtime_available;
static int g_metal4_family_supported;
static int g_metal4_queue_supported;
static int g_metal4_m5_neural_accelerators_hint;
static int g_metal4_tensor_api_enabled;
static int g_metal4_tensor_api_compile_supported;

static int qw3_metal_env_bool(const char *name) {
    const char *v = getenv(name);
    if (!v || !v[0]) return 0;
    if (strcmp(v, "0") == 0 ||
        strcmp(v, "false") == 0 ||
        strcmp(v, "FALSE") == 0 ||
        strcmp(v, "no") == 0 ||
        strcmp(v, "NO") == 0) return 0;
    return 1;
}

static int qw3_metal_layer_is_full_attention(uint32_t il,
                                             uint32_t interval) {
    return interval != 0u && ((il + 1u) % interval) == 0u;
}

static uint32_t qw3_metal_env_n_gpu_layers(uint32_t n_layer) {
    const char *env = getenv("QW3_METAL_NGL");
    if (!env || !env[0]) return n_layer;
    char *end = NULL;
    long v = strtol(env, &end, 10);
    if (end == env) return n_layer;
    if (v < 0) return n_layer;
    if ((uint64_t)v > n_layer) return n_layer;
    return (uint32_t)v;
}

static int qw3_metal_llama_split_enabled(void) {
    const char *env = getenv("QW3_METAL_LLAMACPP_SPLIT");
    if (env && env[0]) return strcmp(env, "0") != 0;
    return 1;
}

static uint32_t qw3_metal_llama_split_start(uint32_t n_gpu_layers,
                                            uint32_t n_layer,
                                            uint32_t interval) {
    uint32_t start;
    if (n_gpu_layers == 0) start = n_layer;
    else if (n_gpu_layers >= n_layer + 1u) start = 0u;
    else start = n_layer + 1u - n_gpu_layers;
    if (qw3_metal_env_bool("QW3_METAL_SPLIT_AVOID_CPU_FULL_ATTN")) {
        for (uint32_t il = 0; il < start; il++) {
            if (qw3_metal_layer_is_full_attention(il, interval)) return il;
        }
    }
    return start;
}

static void qw3_metal_count_layer_types_before(uint32_t n_layers,
                                               uint32_t total_layers,
                                               uint32_t interval,
                                               uint32_t *n_full,
                                               uint32_t *n_linear) {
    if (n_layers > total_layers) n_layers = total_layers;
    uint32_t full = 0;
    uint32_t linear = 0;
    for (uint32_t il = 0; il < n_layers; il++) {
        if (qw3_metal_layer_is_full_attention(il, interval)) full++;
        else linear++;
    }
    if (n_full) *n_full = full;
    if (n_linear) *n_linear = linear;
}

static void qw3_metal_count_layer_types_from(uint32_t first_layer,
                                             uint32_t total_layers,
                                             uint32_t interval,
                                             uint32_t *n_full,
                                             uint32_t *n_linear) {
    if (first_layer > total_layers) first_layer = total_layers;
    uint32_t full = 0;
    uint32_t linear = 0;
    for (uint32_t il = first_layer; il < total_layers; il++) {
        if (qw3_metal_layer_is_full_attention(il, interval)) full++;
        else linear++;
    }
    if (n_full) *n_full = full;
    if (n_linear) *n_linear = linear;
}

static uint64_t qw3_metal_alloc_size(uint64_t bytes) {
    return bytes ? bytes : 1ull;
}

static int qw3_metal_device_name_contains(const char *needle) {
    return g_device_name[0] != '\0' && strstr(g_device_name, needle) != NULL;
}

static int qw3_metal_compile_tensor_probe(void) {
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (!g_device) return 0;
    if (@available(macOS 26.0, *)) {
        const char *src =
            "#include <metal_stdlib>\n"
            "#include <metal_tensor>\n"
            "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
            "using namespace metal;\n"
            "using namespace mpp::tensor_ops;\n"
            "kernel void qw3_tensor_probe(\n"
            "        tensor<device half,  dextents<int32_t, 2>> A [[buffer(0)]],\n"
            "        tensor<device half,  dextents<int32_t, 2>> B [[buffer(1)]],\n"
            "        device float *C [[buffer(2)]],\n"
            "        uint2 tgid [[threadgroup_position_in_grid]]) {\n"
            "    auto tA = A.slice(0, (int)tgid.y);\n"
            "    auto tB = B.slice((int)tgid.x, 0);\n"
            "    matmul2d<matmul2d_descriptor(16, 16, dynamic_extent), execution_simdgroups<4>> mm;\n"
            "    auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();\n"
            "    auto sA = tA.slice(0, 0);\n"
            "    auto sB = tB.slice(0, 0);\n"
            "    mm.run(sB, sA, cT);\n"
            "    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(16, 16));\n"
            "    cT.store(tC);\n"
            "}\n";

        NSError *error = nil;
        NSString *source = [NSString stringWithUTF8String:src];
        id<MTLLibrary> probe_library =
            [g_device newLibraryWithSource:source options:[MTLCompileOptions new] error:&error];
        if (!probe_library) {
            fprintf(stderr, "qw3: Metal 4 tensor API probe compile failed: %s\n",
                    error ? [[error localizedDescription] UTF8String] : "(unknown)");
            return 0;
        }
        id<MTLFunction> fn = [probe_library newFunctionWithName:@"qw3_tensor_probe"];
        if (!fn) {
            fprintf(stderr, "qw3: Metal 4 tensor API probe function missing\n");
            return 0;
        }
        error = nil;
        id<MTLComputePipelineState> pipeline =
            [g_device newComputePipelineStateWithFunction:fn error:&error];
        if (!pipeline) {
            fprintf(stderr, "qw3: Metal 4 tensor API probe pipeline failed: %s\n",
                    error ? [[error localizedDescription] UTF8String] : "(unknown)");
            return 0;
        }
        return 1;
    }
#endif
    return 0;
}

static void qw3_metal_detect_metal4_features(void) {
    g_metal4_runtime_available = 0;
    g_metal4_family_supported = 0;
    g_metal4_queue_supported = 0;
    g_metal4_m5_neural_accelerators_hint = 0;
    g_metal4_tensor_api_enabled = 0;
    g_metal4_tensor_api_compile_supported = 0;

    if (!g_device) return;

    const int metal4_disabled = qw3_metal_env_bool("QW3_METAL_DISABLE_METAL4");

#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        g_metal4_runtime_available = 1;
        g_metal4_family_supported =
            !metal4_disabled && [g_device supportsFamily:MTLGPUFamilyMetal4] ? 1 : 0;
        g_metal4_queue_supported =
            [g_device respondsToSelector:@selector(newMTL4CommandQueue)] ? 1 : 0;

        if (g_metal4_family_supported && qw3_metal_device_name_contains("M5")) {
            g_metal4_m5_neural_accelerators_hint = 1;
        }

        if (g_metal4_family_supported) {
            const int default_enable =
                qw3_metal_device_name_contains("M5") ||
                qw3_metal_device_name_contains("M6") ||
                qw3_metal_device_name_contains("A19") ||
                qw3_metal_device_name_contains("A20");
            if (default_enable) {
                g_metal4_tensor_api_compile_supported = qw3_metal_compile_tensor_probe();
                g_metal4_tensor_api_enabled = g_metal4_tensor_api_compile_supported;
                if (!g_metal4_tensor_api_enabled) {
                    fprintf(stderr, "qw3: Metal 4 tensor API probe failed; using legacy Metal kernels\n");
                }
            } else {
                fprintf(stderr, "qw3: Metal 4 tensor API disabled for pre-M5/pre-A19 devices\n");
            }
        }
    }
#else
    (void)metal4_disabled;
#endif
}

static id<MTLCommandBuffer> qw3_metal_command_buffer(int *owned) {
    if (g_batch_cb) {
        if (owned) *owned = 0;
        return g_batch_cb;
    }
    if (owned) *owned = 1;
    if (getenv("QW3_METAL_RETAINED_COMMAND_BUFFERS") == NULL) {
        return [g_queue commandBufferWithUnretainedReferences];
    }
    return [g_queue commandBuffer];
}

static NSUInteger qw3_metal_matvec_threads(id<MTLComputePipelineState> pipeline,
                                            uint32_t n_blocks) {
    NSUInteger threads = 64;
    while (threads < n_blocks && threads < 256) threads <<= 1;
    const NSUInteger max_threads = pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > max_threads) threads = max_threads & ~(NSUInteger)31;
    return threads >= 32 ? threads : 32;
}

static id<MTLComputeCommandEncoder> qw3_metal_compute_encoder(id<MTLCommandBuffer> cb) {
    if (g_batch_cb && cb == g_batch_cb) {
        if (!g_batch_enc) {
            g_batch_enc = g_batch_concurrent ?
                [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] :
                [cb computeCommandEncoder];
        }
        return g_batch_enc;
    }
    return [cb computeCommandEncoder];
}

static void qw3_metal_end_compute_encoder(id<MTLCommandBuffer> cb,
                                          id<MTLComputeCommandEncoder> enc) {
    if (!enc) return;
    if (g_batch_cb && cb == g_batch_cb && enc == g_batch_enc) {
        if (!g_batch_separate_encoders) return;
        [enc endEncoding];
        g_batch_enc = nil;
        return;
    }
    [enc endEncoding];
}

static void qw3_metal_close_batch_encoder(void) {
    if (!g_batch_enc) return;
    [g_batch_enc endEncoding];
    g_batch_enc = nil;
}

static int qw3_metal_wait_command_buffer(id<MTLCommandBuffer> cb,
                                         const char *label) {
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal %s command failed: %s\n",
                label ? label : "batch",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    return 1;
}

static int qw3_metal_wait_pending_command_buffers(const char *label) {
    int ok = 1;
    for (id<MTLCommandBuffer> pending in g_pending_cbs) {
        if (!qw3_metal_wait_command_buffer(pending, label)) ok = 0;
    }
    [g_pending_cbs removeAllObjects];
    return ok;
}

static int qw3_metal_finish_command_buffer(id<MTLCommandBuffer> cb,
                                           int owned,
                                           const char *label) {
    if (!cb) return 0;
    if (!owned) return 1;
    [cb commit];
    int ok = qw3_metal_wait_pending_command_buffers(label);
    if (!qw3_metal_wait_command_buffer(cb, label)) ok = 0;
    return ok;
}

@interface QW3MetalSessionObj : NSObject
@property(nonatomic, strong) id<MTLBuffer> gqaK;
@property(nonatomic, strong) id<MTLBuffer> gqaV;
@property(nonatomic, strong) NSArray<id<MTLBuffer>> *gqaKLayers;
@property(nonatomic, strong) NSArray<id<MTLBuffer>> *gqaVLayers;
@property(nonatomic, strong) NSArray<id<MTLBuffer>> *gqaFlashTailLayers;
@property(nonatomic, strong) id<MTLBuffer> deltanetState;
@property(nonatomic, strong) id<MTLBuffer> convState;
@property(nonatomic, strong) id<MTLBuffer> logits;
@property(nonatomic, strong) id<MTLBuffer> x0;
@property(nonatomic, strong) id<MTLBuffer> x1;
@property(nonatomic, strong) id<MTLBuffer> scratch;
@property(nonatomic, strong) id<MTLBuffer> qkvConv;
@property(nonatomic, strong) id<MTLBuffer> qNorm;
@property(nonatomic, strong) id<MTLBuffer> kNorm;
@property(nonatomic, strong) id<MTLBuffer> core;
@property(nonatomic, strong) id<MTLBuffer> inner;
@property(nonatomic, strong) id<MTLBuffer> gqaTmpQ;
@property(nonatomic, strong) id<MTLBuffer> gqaTmpK;
@property(nonatomic, strong) id<MTLBuffer> gqaTokenQ;
@property(nonatomic, strong) id<MTLBuffer> gqaTokenK;
@property(nonatomic, strong) id<MTLBuffer> gqaTokenV;
@property(nonatomic, strong) id<MTLBuffer> gqaTokenGate;
@property(nonatomic, strong) id<MTLBuffer> gqaAttnPartial;
@property(nonatomic, strong) id<MTLBuffer> routerIds;
@property(nonatomic, strong) id<MTLBuffer> routerWeights;
@property(nonatomic, strong) id<MTLBuffer> argmaxVals;
@property(nonatomic, strong) id<MTLBuffer> argmaxIdxs;
@property(nonatomic, strong) id<MTLBuffer> argmaxSeen;
@property(nonatomic, strong) id<MTLBuffer> logitsReadback;
@property(nonatomic) BOOL argmaxCached;
@property(nonatomic) uint32_t argmaxCachedN;
@property(nonatomic, strong) id<MTLBuffer> prefillTokens;
@property(nonatomic, strong) id<MTLBuffer> prefillX0;
@property(nonatomic, strong) id<MTLBuffer> prefillX1;
@property(nonatomic, strong) id<MTLBuffer> prefillX1F16;
@property(nonatomic, strong) id<MTLBuffer> prefillScratch;
@property(nonatomic) BOOL densePrefill;
@property(nonatomic, strong) id<MTLBuffer> denseBatchCount;
@property(nonatomic, strong) id<MTLBuffer> denseBatchPairIds;
@property(nonatomic, strong) id<MTLBuffer> denseBatchBlockIds;
@property(nonatomic, strong) id<MTLBuffer> denseBatchGate;
@property(nonatomic, strong) id<MTLBuffer> denseBatchGateF16;
@property(nonatomic, strong) id<MTLBuffer> denseBatchUp;
@property(nonatomic, strong) id<MTLBuffer> denseBatchDown;
@property(nonatomic, strong) id<MTLBuffer> denseBatchQkv;
@property(nonatomic, strong) id<MTLBuffer> denseBatchZ;
@property(nonatomic, strong) id<MTLBuffer> denseBatchGqaQ;
@property(nonatomic, strong) id<MTLBuffer> denseBatchGqaK;
@property(nonatomic, strong) id<MTLBuffer> denseBatchGqaV;
@property(nonatomic, strong) id<MTLBuffer> flashAttnOut;
@property(nonatomic, strong) id<MTLBuffer> flashAttnMask;
@property(nonatomic, strong) id<MTLBuffer> flashAttnBlock;
@property(nonatomic, strong) id<MTLBuffer> flashAttnPad;
@property(nonatomic, strong) id<MTLBuffer> moeExpertCounts;
@property(nonatomic, strong) id<MTLBuffer> moePairIds;
@property(nonatomic, strong) id<MTLBuffer> moeBlockCount;
@property(nonatomic, strong) id<MTLBuffer> moeBlockIds;
@property(nonatomic, strong) id<MTLBuffer> moeBlockDispatchFF;
@property(nonatomic, strong) id<MTLBuffer> moeBlockDispatchEmbd;
@property(nonatomic, strong) id<MTLBuffer> prefillMoeGate;
@property(nonatomic, strong) id<MTLBuffer> prefillMoeUp;
@property(nonatomic, strong) id<MTLBuffer> prefillMoeMidF16;
@property(nonatomic, strong) id<MTLBuffer> prefillMoeDown;
@property(nonatomic) qw3_metal_session_info info;
@property(nonatomic) uint32_t ctxSize;
@property(nonatomic) uint32_t vocabSize;
@property(nonatomic) uint32_t pos;
@property(nonatomic) uint32_t prefillCap;
@property(nonatomic) BOOL gqaKvQ8;
@property(nonatomic) BOOL gqaKvF16;
@property(nonatomic) BOOL gqaSplitQ8;
@property(nonatomic) BOOL gqaSplitAttn;
@property(nonatomic) uint32_t gqaMaxQ8Splits;
@property(nonatomic) uint32_t gqaMaxAttnSplits;
@property(nonatomic) uint32_t flashAttnMaskPos0;
@property(nonatomic) uint32_t flashAttnMaskTokens;
@property(nonatomic) uint32_t flashAttnMaskKeys;
@property(nonatomic) uint32_t metalFullLayers;
@property(nonatomic) uint32_t metalLinearLayers;
@property(nonatomic) uint32_t nEmbd;
@property(nonatomic) uint32_t nHead;
@property(nonatomic) uint32_t nHeadKv;
@property(nonatomic) uint32_t nHeadDim;
@property(nonatomic) uint32_t nLinearQkHeads;
@property(nonatomic) uint32_t nLinearVHeads;
@property(nonatomic) uint32_t nLinearHeadDim;
@property(nonatomic) uint32_t nLinearQkv;
@property(nonatomic) uint32_t nLinearInner;
@property(nonatomic) uint32_t nLinearConvK;
@end

@implementation QW3MetalSessionObj
@end

/* The measured dense profile retains the original buffer layout and reductions.
 * Unaligned views, other profiles and other devices keep the byte kernel. */
static id<MTLComputePipelineState> qw3_metal_dense_q4_pipeline(
    QW3MetalSessionObj *obj, id<MTLComputePipelineState> pipeline,
    uint64_t row_bytes, uint64_t weight_offset) {
    if (pipeline == g_matvec_q4_k_pipeline &&
        ((row_bytes | weight_offset) & 3u) == 0u) {
        static int q4_fast_init = 0;
        static int q4_fast_en = 1;
        if (!q4_fast_init) {
            const char *e = getenv("QW3_METAL_Q4_K_FAST");
            q4_fast_en = !e || strcmp(e, "0") != 0;
            q4_fast_init = 1;
        }
        if (g_matvec_q4_k_fast_pipeline && q4_fast_en) {
            return g_matvec_q4_k_fast_pipeline;
        }
        if (g_dense_q4_words && g_matvec_q4_k_words_pipeline &&
            obj.metalFullLayers == 16u && obj.metalLinearLayers == 48u &&
            obj.x0.length == 5120u * sizeof(float)) {
            return g_matvec_q4_k_words_pipeline;
        }
    }
    return pipeline;
}

struct qw3_metal_session {
    void *obj;
};

static int qw3_metal_session_linear_slot_valid(qw3_metal_session *s,
                                               uint32_t layer_slot) {
    if (!s || !s->obj) return 0;
    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    return layer_slot < obj.metalLinearLayers;
}

enum {
    /* Remaining MoE-only optimized kernels retain their exact fast-path
     * shapes. Session/cache geometry itself is profile-driven above. */
    QW3_METAL_N_EMBD = 2048,
    QW3_METAL_N_EXPERT = 256,
};

static const uint16_t g_iq3s_kgrid[512] = {
       0,    1,    2,    5,    7,    8,    9,   10,   12,   14,   16,   17,   21,   27,   32,   34,
      37,   39,   41,   43,   48,   50,   57,   60,   63,   64,   65,   66,   68,   72,   73,   77,
      80,   83,   87,   89,   93,  100,  113,  117,  122,  128,  129,  133,  135,  136,  139,  142,
     145,  149,  152,  156,  162,  165,  167,  169,  171,  184,  187,  195,  201,  205,  208,  210,
     217,  219,  222,  228,  232,  234,  247,  249,  253,  256,  267,  271,  273,  276,  282,  288,
     291,  297,  312,  322,  324,  336,  338,  342,  347,  353,  357,  359,  374,  379,  390,  393,
     395,  409,  426,  441,  448,  450,  452,  464,  466,  470,  475,  488,  492,  512,  513,  514,
     516,  520,  521,  523,  525,  527,  528,  530,  537,  540,  542,  556,  558,  561,  570,  576,
     577,  579,  582,  584,  588,  593,  600,  603,  609,  616,  618,  632,  638,  640,  650,  653,
     655,  656,  660,  666,  672,  675,  685,  688,  698,  705,  708,  711,  712,  715,  721,  727,
     728,  732,  737,  754,  760,  771,  773,  778,  780,  793,  795,  802,  806,  808,  812,  833,
     840,  843,  849,  856,  858,  873,  912,  916,  919,  932,  934,  961,  963,  968,  970,  977,
     989,  993, 1010, 1016, 1024, 1025, 1027, 1029, 1031, 1032, 1034, 1036, 1038, 1041, 1043, 1047,
    1048, 1050, 1057, 1059, 1061, 1064, 1066, 1079, 1080, 1083, 1085, 1088, 1090, 1096, 1099, 1103,
    1106, 1109, 1113, 1116, 1122, 1129, 1153, 1156, 1159, 1169, 1171, 1176, 1183, 1185, 1195, 1199,
    1209, 1212, 1216, 1218, 1221, 1225, 1234, 1236, 1241, 1243, 1250, 1256, 1270, 1281, 1287, 1296,
    1299, 1306, 1309, 1313, 1338, 1341, 1348, 1353, 1362, 1375, 1376, 1387, 1400, 1408, 1410, 1415,
    1425, 1453, 1457, 1477, 1481, 1494, 1496, 1507, 1512, 1538, 1545, 1547, 1549, 1551, 1554, 1561,
    1563, 1565, 1570, 1572, 1575, 1577, 1587, 1593, 1601, 1603, 1605, 1612, 1617, 1619, 1632, 1648,
    1658, 1662, 1664, 1674, 1680, 1690, 1692, 1704, 1729, 1736, 1740, 1745, 1747, 1751, 1752, 1761,
    1763, 1767, 1773, 1787, 1795, 1801, 1806, 1810, 1817, 1834, 1840, 1844, 1857, 1864, 1866, 1877,
    1882, 1892, 1902, 1915, 1934, 1953, 1985, 1987, 2000, 2002, 2013, 2048, 2052, 2058, 2064, 2068,
    2071, 2074, 2081, 2088, 2104, 2114, 2119, 2121, 2123, 2130, 2136, 2141, 2147, 2153, 2157, 2177,
    2179, 2184, 2189, 2193, 2203, 2208, 2223, 2226, 2232, 2244, 2249, 2251, 2256, 2258, 2265, 2269,
    2304, 2306, 2324, 2335, 2336, 2361, 2373, 2375, 2385, 2418, 2443, 2460, 2480, 2504, 2509, 2520,
    2531, 2537, 2562, 2568, 2572, 2578, 2592, 2596, 2599, 2602, 2614, 2620, 2625, 2627, 2629, 2634,
    2641, 2650, 2682, 2688, 2697, 2707, 2712, 2718, 2731, 2754, 2759, 2760, 2775, 2788, 2793, 2805,
    2811, 2817, 2820, 2832, 2842, 2854, 2890, 2902, 2921, 2923, 2978, 3010, 3012, 3026, 3081, 3083,
    3085, 3097, 3099, 3120, 3136, 3152, 3159, 3188, 3210, 3228, 3234, 3245, 3250, 3256, 3264, 3276,
    3281, 3296, 3349, 3363, 3378, 3392, 3395, 3420, 3440, 3461, 3488, 3529, 3531, 3584, 3588, 3591,
    3600, 3602, 3614, 3616, 3628, 3634, 3650, 3657, 3668, 3683, 3685, 3713, 3716, 3720, 3726, 3729,
    3736, 3753, 3778, 3802, 3805, 3819, 3841, 3845, 3851, 3856, 3880, 3922, 3938, 3970, 3993, 4032,
};

static uint64_t round_up_u64(uint64_t v, uint64_t align) {
    return (v + align - 1) & ~(align - 1);
}

static NSString *qw3_metal_read_text_file(NSString *path, NSError **error) {
    return [NSString stringWithContentsOfFile:path
                                    encoding:NSUTF8StringEncoding
                                       error:error];
}

static NSString *qw3_metal_join_path(NSString *dir, NSString *name) {
    return [dir stringByAppendingPathComponent:name];
}

static NSArray<NSString *> *qw3_metal_kernel_source_parts(void) {
    return @[
        @"qw3_core_common.metal",
        @"qw3_core_linear.metal",
        @"qw3_core_sequence.metal",
        @"qw3_core_deltanet.metal",
        @"qw3_core_moe.metal",
        @"qw3_core_argmax.metal",
    ];
}

static NSString *qw3_metal_kernel_source_from_dir(NSString *dir,
                                                  NSString **missing_path,
                                                  NSError **missing_error) {
    NSMutableString *source = [NSMutableString string];
    for (NSString *part in qw3_metal_kernel_source_parts()) {
        NSError *read_error = nil;
        NSString *path = qw3_metal_join_path(dir, part);
        NSString *part_source = qw3_metal_read_text_file(path, &read_error);
        if (!part_source) {
            if (missing_path) *missing_path = path;
            if (missing_error) *missing_error = read_error;
            return nil;
        }
        [source appendString:part_source];
    }
    return source;
}

static NSString *qw3_metal_kernel_source(void) {
    const char *kernel_path_env = getenv("QW3_METAL_KERNEL_SOURCE");
    NSError *read_error = nil;
    if (kernel_path_env && kernel_path_env[0]) {
        NSString *path = [NSString stringWithUTF8String:kernel_path_env];
        NSString *source = qw3_metal_read_text_file(path, &read_error);
        if (source) return source;
        fprintf(stderr, "qw3: failed to read Metal kernel source %s: %s\n",
                [path UTF8String],
                read_error ? [[read_error localizedDescription] UTF8String] : "(unknown)");
        return nil;
    }

    const char *kernel_dir_env = getenv("QW3_METAL_KERNEL_DIR");
    if (kernel_dir_env && kernel_dir_env[0]) {
        NSString *dir = [NSString stringWithUTF8String:kernel_dir_env];
        NSString *missing_path = nil;
        NSError *missing_error = nil;
        NSString *source =
            qw3_metal_kernel_source_from_dir(dir, &missing_path, &missing_error);
        if (source) return source;
        fprintf(stderr, "qw3: failed to read split Metal kernel source %s: %s\n",
                missing_path ? [missing_path UTF8String] : [dir UTF8String],
                missing_error ? [[missing_error localizedDescription] UTF8String] : "(unknown)");
        return nil;
    }

    NSArray<NSString *> *dirs = @[
        @"metal",
        @"../metal",
    ];
    NSString *last_missing_path = nil;
    NSError *last_missing_error = nil;
    for (NSString *dir in dirs) {
        NSString *missing_path = nil;
        NSError *missing_error = nil;
        NSString *source =
            qw3_metal_kernel_source_from_dir(dir, &missing_path, &missing_error);
        if (source) return source;
        last_missing_path = missing_path;
        last_missing_error = missing_error;
    }

    NSArray<NSString *> *monolithic_candidates = @[
        @"metal/qw3_kernels.metal",
        @"../metal/qw3_kernels.metal",
    ];
    for (NSString *candidate in monolithic_candidates) {
        read_error = nil;
        NSString *source = qw3_metal_read_text_file(candidate, &read_error);
        if (source) return source;
    }
    fprintf(stderr,
            "qw3: failed to read split Metal kernel sources; last missing source %s: %s "
            "(set QW3_METAL_KERNEL_DIR, set QW3_METAL_KERNEL_SOURCE, or run from the project root)\n",
            last_missing_path ? [last_missing_path UTF8String] : "(unknown)",
            last_missing_error ? [[last_missing_error localizedDescription] UTF8String] : "(unknown)");
    return nil;
}

static NSString *qw3_metal_full_kernel_source(void) {
    NSString *core_source = qw3_metal_kernel_source();
    if (!core_source) return nil;
    NSMutableString *source = [NSMutableString stringWithString:core_source];
    g_gqa_flash_attn_external_enabled = 0;
    const char *flash_env = getenv("QW3_METAL_FLASH_ATTN");
    const char *gqa_flash_env = getenv("QW3_METAL_GQA_FLASH_ATTN");
    const char *gqa_flash_disable_env = getenv("QW3_METAL_GQA_FLASH_ATTN_DISABLE");
    const char *flash_path_env = getenv("QW3_METAL_FLASH_ATTN_SOURCE");
    const int gqa_flash_disabled =
        gqa_flash_disable_env != NULL ||
        (gqa_flash_env && gqa_flash_env[0] && strcmp(gqa_flash_env, "0") == 0);
    if (gqa_flash_disabled && (!flash_env || !flash_env[0]) &&
        (!flash_path_env || !flash_path_env[0])) {
        return source;
    }
    const int explicit_flash =
        (flash_env && flash_env[0]) ||
        (gqa_flash_env && gqa_flash_env[0] && strcmp(gqa_flash_env, "0") != 0) ||
        (flash_path_env && flash_path_env[0]);

    NSError *read_error = nil;
    NSString *path = nil;
    NSString *flash_source = nil;
    if (flash_path_env && flash_path_env[0]) {
        path = [NSString stringWithUTF8String:flash_path_env];
        flash_source = [NSString stringWithContentsOfFile:path
                                                 encoding:NSUTF8StringEncoding
                                                    error:&read_error];
    } else {
        NSArray<NSString *> *candidates = @[
            @"metal/flash_attn.metal",
            @"../ds4/metal/flash_attn.metal",
            @"../metal/flash_attn.metal",
        ];
        for (NSString *candidate in candidates) {
            read_error = nil;
            NSString *candidate_source =
                [NSString stringWithContentsOfFile:candidate
                                          encoding:NSUTF8StringEncoding
                                             error:&read_error];
            if (candidate_source) {
                path = candidate;
                flash_source = candidate_source;
                break;
            }
        }
        if (!path) path = [candidates lastObject];
    }
    if (!flash_source) {
        if (explicit_flash) {
            fprintf(stderr, "qw3: failed to read Metal flash attention source %s: %s\n",
                    [path UTF8String],
                    read_error ? [[read_error localizedDescription] UTF8String] : "(unknown)");
        }
        return explicit_flash ? nil : source;
    }
    g_gqa_flash_attn_external_enabled = 1;

    [source appendString:
        @"\n// QW3 FlashAttention prelude\n"
         "#ifndef MAX\n"
         "#define MAX(x, y) ((x) > (y) ? (x) : (y))\n"
         "#endif\n"
         "#ifndef MIN\n"
         "#define MIN(x, y) ((x) < (y) ? (x) : (y))\n"
         "#endif\n"
         "#ifndef N_SIMDWIDTH\n"
         "#define N_SIMDWIDTH 32\n"
         "#endif\n"
         "#ifndef FOR_UNROLL\n"
         "#define FOR_UNROLL(x) _Pragma(\"clang loop unroll(full)\") for (x)\n"
         "#endif\n"];
    [source appendFormat:@"\n// appended flash attention\n%@\n", flash_source];
    [source appendString:
        @"\n// QW3 Qwen3 full-attention prefill instantiation, head_dim = 256.\n"
         "#define QW3_FA_NONVEC_TYPES \\\n"
         "    half,   half4,     simdgroup_half8x8,  \\\n"
         "    half,   half4x4,   simdgroup_half8x8,  \\\n"
         "    half,   half4x4,   simdgroup_half8x8,  \\\n"
         "    float,             simdgroup_float8x8, \\\n"
         "    float,  float2,    simdgroup_float8x8, \\\n"
         "    float,  float4,    simdgroup_float8x8\n"
         "typedef decltype(kernel_flash_attn_ext<QW3_FA_NONVEC_TYPES, half4x4, 1, dequantize_f16, half4x4, 1, dequantize_f16, 256, 256>) qw3_flash_attn_ext_dk256_t;\n"
         "template [[host_name(\"qw3_kernel_flash_attn_ext_f16_dk256_dv256\")]]\n"
         "kernel qw3_flash_attn_ext_dk256_t kernel_flash_attn_ext<QW3_FA_NONVEC_TYPES, half4x4, 1, dequantize_f16, half4x4, 1, dequantize_f16, 256, 256>;\n"
         "#undef QW3_FA_NONVEC_TYPES\n"
         "#define QW3_FA_VEC_TYPES half4, half4, half4, float, float, float4, float4\n"
         "typedef decltype(kernel_flash_attn_ext_vec<QW3_FA_VEC_TYPES, half4, 1, dequantize_f16_t4, half4, 1, dequantize_f16_t4, 256, 256, 4>) qw3_flash_attn_ext_vec_dk256_t;\n"
         "template [[host_name(\"qw3_kernel_flash_attn_ext_vec_f16_dk256_dv256\")]]\n"
         "kernel qw3_flash_attn_ext_vec_dk256_t kernel_flash_attn_ext_vec<QW3_FA_VEC_TYPES, half4, 1, dequantize_f16_t4, half4, 1, dequantize_f16_t4, 256, 256, 4>;\n"
         "#undef QW3_FA_VEC_TYPES\n"];
    return source;
}

static int qw3_metal_compile_kernels(void) {
    if (g_library && g_rmsnorm_plain_pipeline &&
        g_rmsnorm_weight_f32_pipeline &&
        g_rmsnorm_weight_f32_rows_pipeline &&
        g_rmsnorm_weight_f32_rows_to_out_pipeline &&
        g_embed_q8_0_pipeline &&
        g_embed_q8_0_batch_pipeline &&
        g_embed_q3_k_pipeline &&
        g_embed_q3_k_batch_pipeline &&
        g_matvec_q8_0_pipeline && g_matmul_q8_0_batch4_pipeline &&
        g_matmul_q8_0_mm_pipeline && g_matmul_q8_0_mm_bc_pipeline &&
        g_matvec_q8_0_pair_pipeline &&
        g_matvec_q8_0_pair_silu_pipeline &&
        g_shared_gate_up_silu_pipeline &&
        g_matvec_q8_0_inner_scale_add_x0_pipeline &&
        g_matvec_iq4_xs_pipeline && g_matvec_iq4_xs_pair_pipeline &&
        g_matvec_q5_k_pipeline &&
        g_matvec_q2_k_pipeline && g_matmul_q2_k_batch4_pipeline &&
        g_matvec_iq1_pipeline && g_matvec_iq2_xxs_pipeline &&
        g_matvec_q4_k_pipeline && (!g_dense_q4_words || g_matvec_q4_k_words_pipeline) && g_matvec_q3_k_pipeline &&
        g_matmul_q3_k_batch4_pipeline &&
        g_matvec_iq4_nl_pipeline &&
        g_matvec_iq2_xs_pipeline && g_matvec_iq2_s_pipeline &&
        g_matmul_iq2_s_batch4_pipeline &&
        g_matvec_iq3_xxs_pipeline && g_matmul_iq3_xxs_batch4_pipeline &&
        g_matvec_q6_k_pipeline && g_matvec_iq4_xs_add_x0_pipeline &&
        g_matvec_q6_k_add_x0_pipeline &&
        g_matvec_iq4_xs_swiglu_add_x0_pipeline &&
        g_matvec_q6_k_swiglu_add_x0_pipeline &&
        g_matvec_iq3_s_pipeline && g_matvec_iq3_s_pair_pipeline &&
        g_moe_iq3_s_pair_batch_pipeline &&
        g_moe_down_iq4_xs_batch_pipeline &&
        g_moe_down_iq4_xs_pair_pipeline &&
        g_moe_down_iq4_xs_batch_reduce_pipeline &&
        g_moe_down_q6_k_batch_pipeline &&
        g_moe_reduce_batch_pipeline &&
        g_moe_iq3_s_prefill_batch_pipeline &&
        g_moe_down_iq4_xs_prefill_reduce_pipeline &&
        g_moe_down_q6_k_prefill_reduce_pipeline &&
        g_moe_topk_expert_map_pipeline &&
        g_moe_iq3_s_prefill_mapped_pipeline &&
        g_moe_iq3_s_prefill_pair_mapped_pipeline &&
        g_moe_swiglu_slots_to_hidden_pipeline &&
        g_moe_swiglu_slots_to_mid_f32_pipeline &&
        g_moe_swiglu_slots_to_hidden_f16_pipeline &&
        g_moe_down_iq4_xs_prefill_mapped_pipeline &&
        g_moe_down_iq4_xs_prefill_mapped_mid_f32_pipeline &&
        g_moe_down_iq4_xs_prefill_mapped_f16_pipeline &&
        g_moe_down_q6_k_prefill_mapped_pipeline &&
        g_moe_down_prefill_reduce_slots_pipeline &&
        g_matvec_f32_pipeline && g_matvec_f32_pair_pipeline &&
        g_matvec_f32_fast_pipeline &&
        g_matmul_f32_batch4_pipeline &&
        g_matmul_f32_pair_batch4_pipeline &&
        g_deltanet_conv1d_zero_pipeline &&
        g_deltanet_conv1d_step_pipeline &&
        g_deltanet_conv1d_batch_pipeline &&
        g_deltanet_conv1d_batch_state_pipeline &&
        g_l2norm_heads_pipeline &&
        g_l2norm_qk_batch_pipeline &&
        g_gqa_q_norm_gate_pipeline && g_gqa_k_norm_pipeline &&
        g_gqa_q_norm_gate_batch_pipeline && g_gqa_k_norm_batch_pipeline &&
        g_gqa_q_norm_gate_rope_batch_pipeline &&
        g_gqa_k_norm_rope_batch_pipeline &&
        g_rope_heads_pipeline && g_rope_heads_batch_pipeline &&
        g_gqa_single_token_inner_pipeline &&
        g_gqa_attend2_inner_pipeline &&
        g_gqa_attend_n_inner_pipeline &&
        g_gqa_prefill_attend_inner_pipeline &&
        g_gqa_prefill_write_cache_pipeline &&
        g_gqa_prefill_cached_attend_inner_pipeline &&
        g_gqa_prefill_cached_attend_block2_pipeline &&
        g_gqa_prefill_cached_attend_block4_pipeline &&
        g_gqa_prefill_cached_attend_src8_pipeline &&
        g_gqa_flash_gate_pipeline &&
        g_gqa_flash_decode_pad_pipeline &&
        g_gqa_flash_decode_gate_pipeline &&
        g_gqa_flash_group_reduce_pipeline &&
        g_gqa_flash_causal_mask_pipeline &&
        g_gqa_store_token_cache_f16_pipeline &&
        g_gqa_kv_quant_q8_pipeline &&
        g_gqa_attend_n_q8_inner_pipeline &&
        g_gqa_attend_n_split_partial_pipeline &&
        g_gqa_attend_n_split_reduce_pipeline &&
        g_gqa_attend_n_q8_split_partial_pipeline &&
        g_gqa_attend_n_q8_split_reduce_pipeline &&
        g_deltanet_recur_zero_pipeline &&
        g_deltanet_recur_pipeline && g_deltanet_recur_scratch_gates_pipeline &&
        g_deltanet_prepare_scratch_gates_pipeline &&
        g_deltanet_recur_scratch_gates_tiled_pipeline &&
        g_deltanet_fused_gdn_scratch_pipeline &&
        g_deltanet_batch_fused_gdn_pipeline &&
        g_deltanet_batch_recur_tiled_pipeline &&
        g_deltanet_batch_recur_tiled2_pipeline &&
        g_deltanet_batch_recur_tiled4_pipeline &&
        g_deltanet_batch_gated_rmsnorm_pipeline &&
        g_deltanet_gated_rmsnorm_pipeline &&
        g_residual_rmsnorm_weight_f32_pipeline &&
        g_residual_rmsnorm_update_x0_pipeline &&
        g_residual_rmsnorm_batch_update_x0_pipeline &&
        g_silu_mul_pipeline &&
        g_scale_pipeline && g_argmax_blocks_pipeline &&
        g_argmax_penalty_blocks_pipeline &&
        g_topk_penalty_blocks_pipeline &&
        g_add_moe_to_x0_pipeline && g_silu_mul_offsets_pipeline &&
        g_silu_mul_rows_offsets_pipeline &&
        g_scale_x1_scalar_add_x0_pipeline && g_scale_x1_add_x0_pipeline &&
        g_scale_scratch_add_x0_pipeline &&
        g_sigmoid_scale_scratch_add_x0_rows_pipeline &&
        g_router_top8_pipeline &&
        g_router_top8_batch_pipeline &&
        g_matvec_iq3_s_expert_slot_pipeline &&
        g_matvec_iq3_s_expert_slot_pair_pipeline &&
        g_matvec_iq4_xs_expert_slot_pipeline &&
        g_matvec_q6_k_expert_slot_pipeline &&
        g_scale_scratch_add_x0_slot_pipeline) return 1;
    NSError *error = nil;
    MTLCompileOptions *options = [MTLCompileOptions new];
    NSString *kernel_source = qw3_metal_full_kernel_source();
    if (!kernel_source) return 0;
    NSMutableDictionary *macros = [NSMutableDictionary dictionary];
    if (g_metal4_tensor_api_enabled) macros[@"QW3_METAL_HAS_TENSOR"] = @"1";
    const char *partial = getenv("QW3_METAL_DENSE_PARTIAL_TILES");
    const char *nibble = getenv("QW3_METAL_IQ3_NIBBLE");
    const bool m5 = strcmp(g_device_name, "Apple M5") == 0;
    g_partial_dense_tiles = m5 && g_metal4_tensor_api_enabled &&
        (!partial || strcmp(partial, "0") != 0) &&
        [kernel_source containsString:@"#define QW3_PARTIAL_LINEAR_TILE"] &&
        [kernel_source containsString:@"#define QW3_PARTIAL_IQ_TILE"];
    if (g_partial_dense_tiles) macros[@"QW3_ENABLE_PARTIAL_TILES"] = @"1";
    if (m5 && nibble && strcmp(nibble, "1") == 0)
        macros[@"QW3_ENABLE_IQ3_NIBBLE"] = @"1";
    options.preprocessorMacros = macros;
    g_library = [g_device newLibraryWithSource:kernel_source
                                       options:options
                                         error:&error];
    if (!g_library) {
        fprintf(stderr, "qw3: Metal library compile failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    /* Capture the exact assembled source and effective tensor compile option. */
    NSData *source_bytes = [kernel_source dataUsingEncoding:NSUTF8StringEncoding];
    NSMutableData *identity = [source_bytes mutableCopy];
    for (NSString *key in [[macros allKeys] sortedArrayUsingSelector:@selector(compare:)])
        [identity appendData:[key dataUsingEncoding:NSUTF8StringEncoding]];
    const unsigned char tensor_enabled = g_metal4_tensor_api_enabled != 0;
    [identity appendBytes:&tensor_enabled length:1];
    NSString *math_config;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    if (@available(macOS 15.0, *)) {
        math_config = [NSString stringWithFormat:@"%lu:%lu",
            (unsigned long)options.mathMode,
            (unsigned long)options.mathFloatingPointFunctions];
    } else
#endif
    {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        math_config = [NSString stringWithFormat:@"legacy:%d", options.fastMathEnabled];
#pragma clang diagnostic pop
    }
    NSString *compile_config = [NSString stringWithFormat:@"%@:%lu:%@:%@",
        math_config, (unsigned long)options.languageVersion,
        [[NSProcessInfo processInfo] operatingSystemVersionString], g_device.name];
    [identity appendData:[compile_config dataUsingEncoding:NSUTF8StringEncoding]];
    CC_SHA256([identity bytes], (CC_LONG)[identity length], g_kernel_fingerprint);
    id<MTLFunction> fn = [g_library newFunctionWithName:@"qw3_rmsnorm_plain"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_rmsnorm_plain not found\n");
        return 0;
    }
    g_rmsnorm_plain_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                       error:&error];
    if (!g_rmsnorm_plain_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_rmsnorm_plain failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_rmsnorm_weight_f32"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_rmsnorm_weight_f32 not found\n");
        return 0;
    }
    g_rmsnorm_weight_f32_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                            error:&error];
    if (!g_rmsnorm_weight_f32_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_rmsnorm_weight_f32 failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_rmsnorm_weight_f32_rows"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_rmsnorm_weight_f32_rows not found\n");
        return 0;
    }
    g_rmsnorm_weight_f32_rows_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                                 error:&error];
    if (!g_rmsnorm_weight_f32_rows_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_rmsnorm_weight_f32_rows failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_rmsnorm_weight_f32_rows_to_out"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_rmsnorm_weight_f32_rows_to_out not found\n");
        return 0;
    }
    g_rmsnorm_weight_f32_rows_to_out_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_rmsnorm_weight_f32_rows_to_out_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_rmsnorm_weight_f32_rows_to_out failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_rmsnorm_weight_f32_rows_to_f16"];
    g_rmsnorm_weight_f32_rows_to_f16_pipeline = fn ?
        [g_device newComputePipelineStateWithFunction:fn error:&error] : nil;
    fn = [g_library newFunctionWithName:@"qw3_embed_q8_0"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_embed_q8_0 not found\n");
        return 0;
    }
    g_embed_q8_0_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                     error:&error];
    if (!g_embed_q8_0_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_embed_q8_0 failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_embed_q8_0_batch"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_embed_q8_0_batch not found\n");
        return 0;
    }
    g_embed_q8_0_batch_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                          error:&error];
    if (!g_embed_q8_0_batch_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_embed_q8_0_batch failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_embed_q3_k"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_embed_q3_k not found\n");
        return 0;
    }
    g_embed_q3_k_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                    error:&error];
    if (!g_embed_q3_k_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_embed_q3_k failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_embed_q3_k_batch"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_embed_q3_k_batch not found\n");
        return 0;
    }
    g_embed_q3_k_batch_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_embed_q3_k_batch_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_embed_q3_k_batch failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_matvec_q8_0"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_matvec_q8_0 not found\n");
        return 0;
    }
    g_matvec_q8_0_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                      error:&error];
    if (!g_matvec_q8_0_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_matvec_q8_0 failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_matmul_q8_0_batch4"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_matmul_q8_0_batch4 not found\n");
        return 0;
    }
    g_matmul_q8_0_batch4_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                            error:&error];
    if (!g_matmul_q8_0_batch4_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_matmul_q8_0_batch4 failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    {
        const BOOL bc_values[2] = { NO, YES };
        const char *labels[2] = {
            "qw3_matmul_q8_0_mm",
            "qw3_matmul_q8_0_mm(boundary)"
        };
        for (int i = 0; i < 2; i++) {
            MTLFunctionConstantValues *constants =
                [[MTLFunctionConstantValues alloc] init];
            BOOL bc_out = bc_values[i];
            [constants setConstantValue:&bc_out
                                    type:MTLDataTypeBool
                                 atIndex:700];
            fn = [g_library newFunctionWithName:@"qw3_matmul_q8_0_mm"
                                  constantValues:constants
                                           error:&error];
            if (!fn) {
                fprintf(stderr, "qw3: Metal function %s not found: %s\n",
                        labels[i], [[error localizedDescription] UTF8String]);
                return 0;
            }
            id<MTLComputePipelineState> pipeline =
                [g_device newComputePipelineStateWithFunction:fn
                                                        error:&error];
            if (!pipeline) {
                fprintf(stderr, "qw3: Metal pipeline %s failed: %s\n",
                        labels[i], [[error localizedDescription] UTF8String]);
                return 0;
            }
            if (i == 0) {
                g_matmul_q8_0_mm_pipeline = pipeline;
            } else {
                g_matmul_q8_0_mm_bc_pipeline = pipeline;
            }
        }
    }
    fn = [g_library newFunctionWithName:@"qw3_matvec_q8_0_pair"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_matvec_q8_0_pair not found\n");
        return 0;
    }
    g_matvec_q8_0_pair_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                          error:&error];
    if (!g_matvec_q8_0_pair_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_matvec_q8_0_pair failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_matvec_q8_0_pair_silu_fast"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_matvec_q8_0_pair_silu_fast not found\n");
        return 0;
    }
    g_matvec_q8_0_pair_silu_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                                error:&error];
    if (!g_matvec_q8_0_pair_silu_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_matvec_q8_0_pair_silu_fast failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_shared_gate_up_silu_fast"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_shared_gate_up_silu_fast not found\n");
        return 0;
    }
    g_shared_gate_up_silu_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                              error:&error];
    if (!g_shared_gate_up_silu_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_shared_gate_up_silu_fast failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_matvec_q8_0_inner_scale_add_x0_fast"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_matvec_q8_0_inner_scale_add_x0_fast not found\n");
        return 0;
    }
    g_matvec_q8_0_inner_scale_add_x0_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                                        error:&error];
    if (!g_matvec_q8_0_inner_scale_add_x0_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_matvec_q8_0_inner_scale_add_x0_fast failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_matvec_iq4_xs_fast"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_matvec_iq4_xs_fast not found\n");
        return 0;
    }
    g_matvec_iq4_xs_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                       error:&error];
    if (!g_matvec_iq4_xs_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_matvec_iq4_xs_fast failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_matvec_iq4_xs_pair_fast"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_matvec_iq4_xs_pair_fast not found\n");
        return 0;
    }
    g_matvec_iq4_xs_pair_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_matvec_iq4_xs_pair_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_matvec_iq4_xs_pair_fast failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_matvec_q2_k"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_matvec_q2_k not found\n");
        return 0;
    }
    g_matvec_q2_k_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                     error:&error];
    if (!g_matvec_q2_k_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_matvec_q2_k failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_matvec_q2_k_fast"];
    g_matvec_q2_k_fast_pipeline = fn ?
        [g_device newComputePipelineStateWithFunction:fn error:&error] : nil;
    fn = [g_library newFunctionWithName:@"qw3_matvec_q2_k_add_x0_fast"];
    g_matvec_q2_k_add_x0_fast_pipeline = fn ?
        [g_device newComputePipelineStateWithFunction:fn error:&error] : nil;
    fn = [g_library newFunctionWithName:@"qw3_matmul_q2_k_batch4"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_matmul_q2_k_batch4 not found\n");
        return 0;
    }
    g_matmul_q2_k_batch4_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_matmul_q2_k_batch4_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_matmul_q2_k_batch4 failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    g_matmul_q2_k_mpp_pipeline = nil;
    g_matmul_q2_k_mpp_staged128_pipeline = nil;
    if (g_metal4_tensor_api_enabled) {
        fn = [g_library newFunctionWithName:@"qw3_matmul_q2_k_mpp_direct"];
        if (fn) {
            g_matmul_q2_k_mpp_pipeline =
                [g_device newComputePipelineStateWithFunction:fn error:&error];
            if (!g_matmul_q2_k_mpp_pipeline)
                fprintf(stderr, "qw3: Metal pipeline qw3_matmul_q2_k_mpp_direct failed: %s\n",
                        [[error localizedDescription] UTF8String]);
        }
        fn = [g_library newFunctionWithName:@"qw3_matmul_q2_k_mpp_staged128"];
        if (fn) {
            g_matmul_q2_k_mpp_staged128_pipeline =
                [g_device newComputePipelineStateWithFunction:fn error:&error];
        }
    }
    fn = [g_library newFunctionWithName:@"qw3_matvec_q5_k_fast"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_matvec_q5_k_fast not found\n");
        return 0;
    }
    g_matvec_q5_k_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                      error:&error];
    if (!g_matvec_q5_k_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_matvec_q5_k failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_matvec_q4_k"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_matvec_q4_k not found\n");
        return 0;
    }
    g_matvec_q4_k_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                      error:&error];
    if (!g_matvec_q4_k_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_matvec_q4_k failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_matvec_q4_k_fast"];
    g_matvec_q4_k_fast_pipeline = fn ?
        [g_device newComputePipelineStateWithFunction:fn error:&error] : nil;
    fn = [g_library newFunctionWithName:@"qw3_matvec_q4_k_add_x0_fast"];
    g_matvec_q4_k_add_x0_fast_pipeline = fn ?
        [g_device newComputePipelineStateWithFunction:fn error:&error] : nil;
    g_dense_q4_words = strcmp(g_device_name, "Apple M5") == 0;
    if (g_dense_q4_words) {
        fn = [g_library newFunctionWithName:@"qw3_matvec_q4_k_words"];
        g_matvec_q4_k_words_pipeline = fn ?
            [g_device newComputePipelineStateWithFunction:fn error:&error] : nil;
        if (!g_matvec_q4_k_words_pipeline ||
            g_matvec_q4_k_words_pipeline.threadExecutionWidth != 32u ||
            g_matvec_q4_k_words_pipeline.maxTotalThreadsPerThreadgroup < 256u ||
            g_matvec_q4_k_words_pipeline.staticThreadgroupMemoryLength !=
                g_matvec_q4_k_pipeline.staticThreadgroupMemoryLength) {
            g_matvec_q4_k_words_pipeline = nil;
            g_dense_q4_words = 0;
        }
    }
    fn = [g_library newFunctionWithName:@"qw3_matvec_q3_k_fast"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_matvec_q3_k_fast not found\n");
        return 0;
    }
    g_matvec_q3_k_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                      error:&error];
    if (!g_matvec_q3_k_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_matvec_q3_k failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_matmul_q3_k_batch4"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_matmul_q3_k_batch4 not found\n");
        return 0;
    }
    g_matmul_q3_k_batch4_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_matmul_q3_k_batch4_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_matmul_q3_k_batch4 failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    g_matmul_q3_k_mpp_pipeline = nil;
    g_matmul_q3_k_mpp_staged128_pipeline = nil;
    if (g_metal4_tensor_api_enabled) {
        fn = [g_library newFunctionWithName:@"qw3_matmul_q3_k_mpp_direct"];
        if (fn) {
            g_matmul_q3_k_mpp_pipeline =
                [g_device newComputePipelineStateWithFunction:fn error:&error];
            if (!g_matmul_q3_k_mpp_pipeline)
                fprintf(stderr,
                        "qw3: Metal pipeline qw3_matmul_q3_k_mpp failed: %s\n",
                        [[error localizedDescription] UTF8String]);
        }
        fn = [g_library newFunctionWithName:@"qw3_matmul_q3_k_mpp_staged128"];
        if (fn) {
            g_matmul_q3_k_mpp_staged128_pipeline =
                [g_device newComputePipelineStateWithFunction:fn error:&error];
            if (!g_matmul_q3_k_mpp_staged128_pipeline)
                fprintf(stderr,
                        "qw3: Metal pipeline qw3_matmul_q3_k_mpp_staged128 failed: %s\n",
                        [[error localizedDescription] UTF8String]);
        }
    }
    g_matmul_q4_q5_k_mpp_pipeline = nil;
    g_matmul_q4_q5_k_mpp_staged128_pipeline = nil;
    if (g_metal4_tensor_api_enabled) {
        fn = [g_library newFunctionWithName:@"qw3_matmul_q4_q5_k_mpp_direct"];
        if (fn) {
            g_matmul_q4_q5_k_mpp_pipeline =
                [g_device newComputePipelineStateWithFunction:fn error:&error];
            if (!g_matmul_q4_q5_k_mpp_pipeline)
                fprintf(stderr,
                        "qw3: Metal pipeline qw3_matmul_q4_q5_k_mpp failed: %s\n",
                        [[error localizedDescription] UTF8String]);
        }
        fn = [g_library newFunctionWithName:@"qw3_matmul_q4_q5_k_mpp_staged128"];
        if (fn) {
            g_matmul_q4_q5_k_mpp_staged128_pipeline =
                [g_device newComputePipelineStateWithFunction:fn error:&error];
        }
    }
    fn = [g_library newFunctionWithName:@"qw3_matvec_iq4_nl"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_matvec_iq4_nl not found\n");
        return 0;
    }
    g_matvec_iq4_nl_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                        error:&error];
    if (!g_matvec_iq4_nl_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_matvec_iq4_nl failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    g_matmul_iq4_nl_mpp_pipeline = nil;
    if (g_metal4_tensor_api_enabled) {
        fn = [g_library newFunctionWithName:@"qw3_matmul_iq4_nl_mpp_direct"];
        if (fn) {
            g_matmul_iq4_nl_mpp_pipeline =
                [g_device newComputePipelineStateWithFunction:fn error:&error];
            if (!g_matmul_iq4_nl_mpp_pipeline)
                fprintf(stderr, "qw3: Metal pipeline qw3_matmul_iq4_nl_mpp_direct failed: %s\n",
                        [[error localizedDescription] UTF8String]);
        }
    }
    fn = [g_library newFunctionWithName:@"qw3_matvec_iq1"];
    if (!fn) return 0;
    g_matvec_iq1_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_matvec_iq1_pipeline) return 0;
    fn = [g_library newFunctionWithName:@"qw3_matvec_iq1_add_x0"];
    g_matvec_iq1_add_x0_pipeline = fn ?
        [g_device newComputePipelineStateWithFunction:fn error:&error] : nil;
    const char *iq2_vector_env = getenv("QW3_METAL_DENSE_IQ2_VECTOR");
    g_dense_iq2_vector = !(iq2_vector_env && strcmp(iq2_vector_env, "0") == 0);
    fn = [g_library newFunctionWithName:g_dense_iq2_vector ?
          @"qw3_matvec_iq2_xxs_fast" : @"qw3_matvec_iq2_xxs"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_matvec_iq2_xxs not found\n");
        return 0;
    }
    g_matvec_iq2_xxs_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                        error:&error];
    if (!g_matvec_iq2_xxs_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_matvec_iq2_xxs failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    const char *iq1_groups = getenv("QW3_METAL_IQ1_DECODE_GROUPS");
    g_iq1_decode_simdgroups = m5 ? 4u : 1u;
    if (iq1_groups) {
        for (NSUInteger n = 1; n <= 8; n *= 2) {
            if (iq1_groups[0] == '0' + n && !iq1_groups[1]) g_iq1_decode_simdgroups = n;
        }
    }
    const char *iq1_batch = getenv("QW3_METAL_IQ1_BATCH");
    g_matmul_iq1_mpp_pipeline = nil;
    g_matmul_iq1_mpp_staged128_pipeline = nil;
    if (m5 && g_metal4_tensor_api_enabled && (!iq1_batch || strcmp(iq1_batch, "0"))) {
        fn = [g_library newFunctionWithName:@"qw3_matmul_iq1_mpp_direct"];
        if (fn) g_matmul_iq1_mpp_pipeline =
            [g_device newComputePipelineStateWithFunction:fn error:&error];
        fn = [g_library newFunctionWithName:@"qw3_matmul_iq1_mpp_staged128"];
        if (fn) g_matmul_iq1_mpp_staged128_pipeline =
            [g_device newComputePipelineStateWithFunction:fn error:&error];
    }
    g_matmul_iq2_xxs_mpp_pipeline = nil;
    g_matmul_iq2_xxs_mpp_staged128_pipeline = nil;
    if (g_metal4_tensor_api_enabled) {
        fn = [g_library newFunctionWithName:@"qw3_matmul_iq2_xxs_mpp_direct"];
        if (fn) {
            g_matmul_iq2_xxs_mpp_pipeline =
                [g_device newComputePipelineStateWithFunction:fn error:&error];
            if (!g_matmul_iq2_xxs_mpp_pipeline)
                fprintf(stderr,
                        "qw3: Metal pipeline qw3_matmul_iq2_xxs_mpp failed: %s\n",
                        [[error localizedDescription] UTF8String]);
        }
        fn = [g_library newFunctionWithName:@"qw3_matmul_iq2_xxs_mpp_staged128"];
        if (fn) {
            g_matmul_iq2_xxs_mpp_staged128_pipeline =
                [g_device newComputePipelineStateWithFunction:fn error:&error];
        }
    }
    fn = [g_library newFunctionWithName:g_dense_iq2_vector ?
          @"qw3_matvec_iq2_xs_fast" : @"qw3_matvec_iq2_xs"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_matvec_iq2_xs not found\n");
        return 0;
    }
    g_matvec_iq2_xs_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                        error:&error];
    if (!g_matvec_iq2_xs_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_matvec_iq2_xs failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    g_matmul_iq2_xs_mpp_pipeline = nil;
    g_matmul_iq2_xs_mpp_staged128_pipeline = nil;
    if (g_metal4_tensor_api_enabled) {
        fn = [g_library newFunctionWithName:@"qw3_matmul_iq2_xs_mpp_direct"];
        if (fn) {
            g_matmul_iq2_xs_mpp_pipeline =
                [g_device newComputePipelineStateWithFunction:fn error:&error];
            if (!g_matmul_iq2_xs_mpp_pipeline)
                fprintf(stderr,
                        "qw3: Metal pipeline qw3_matmul_iq2_xs_mpp failed: %s\n",
                        [[error localizedDescription] UTF8String]);
        }
        fn = [g_library newFunctionWithName:@"qw3_matmul_iq2_xs_mpp_staged128"];
        if (fn) {
            g_matmul_iq2_xs_mpp_staged128_pipeline =
                [g_device newComputePipelineStateWithFunction:fn error:&error];
        }
    }
    fn = [g_library newFunctionWithName:g_dense_iq2_vector ?
          @"qw3_matvec_iq2_s_fast" : @"qw3_matvec_iq2_s"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_matvec_iq2_s not found\n");
        return 0;
    }
    g_matvec_iq2_s_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                       error:&error];
    if (!g_matvec_iq2_s_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_matvec_iq2_s failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_matmul_iq2_s_batch4"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_matmul_iq2_s_batch4 not found\n");
        return 0;
    }
    g_matmul_iq2_s_batch4_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_matmul_iq2_s_batch4_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_matmul_iq2_s_batch4 failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    g_matmul_iq2_s_mpp_pipeline = nil;
    g_matmul_iq2_s_mpp_staged128_pipeline = nil;
    if (g_metal4_tensor_api_enabled) {
        fn = [g_library newFunctionWithName:@"qw3_matmul_iq2_s_mpp_direct"];
        if (fn) {
            g_matmul_iq2_s_mpp_pipeline =
                [g_device newComputePipelineStateWithFunction:fn error:&error];
            if (!g_matmul_iq2_s_mpp_pipeline)
                fprintf(stderr,
                        "qw3: Metal pipeline qw3_matmul_iq2_s_mpp failed: %s\n",
                        [[error localizedDescription] UTF8String]);
        }
        fn = [g_library newFunctionWithName:@"qw3_matmul_iq2_s_mpp_staged128"];
        if (fn) {
            g_matmul_iq2_s_mpp_staged128_pipeline =
                [g_device newComputePipelineStateWithFunction:fn error:&error];
        }
    }
    /* Measured on the base M5, not inferred for Pro/Max or older GPUs. Other
     * devices retain the existing launch geometry unless explicitly opted in. */
    const char *iq2_groups_env = getenv("QW3_METAL_DENSE_IQ2_SIMDGROUPS");
    g_dense_iq2_simdgroups = iq2_groups_env ?
        (strcmp(iq2_groups_env, "8") == 0 ? 8u : 2u) :
        (strcmp(g_device_name, "Apple M5") == 0 ? 8u : 2u);
    if (g_dense_iq2_vector && g_dense_iq2_simdgroups == 8u) {
        fn = [g_library newFunctionWithName:@"qw3_matvec_iq2_xxs_sg8"];
        if (fn) g_matvec_iq2_xxs_sg8_pipeline =
            [g_device newComputePipelineStateWithFunction:fn error:&error];
        fn = [g_library newFunctionWithName:@"qw3_matvec_iq2_xs_sg8"];
        if (fn) g_matvec_iq2_xs_sg8_pipeline =
            [g_device newComputePipelineStateWithFunction:fn error:&error];
        fn = [g_library newFunctionWithName:@"qw3_matvec_iq2_s_sg8"];
        if (fn) g_matvec_iq2_s_sg8_pipeline =
            [g_device newComputePipelineStateWithFunction:fn error:&error];
    }
    fn = [g_library newFunctionWithName:@"qw3_matvec_iq2_xxs_add_x0_sg8"];
    g_matvec_iq2_xxs_add_x0_sg8_pipeline = fn ?
        [g_device newComputePipelineStateWithFunction:fn error:&error] : nil;
    fn = [g_library newFunctionWithName:@"qw3_matvec_iq2_xs_add_x0_sg8"];
    g_matvec_iq2_xs_add_x0_sg8_pipeline = fn ?
        [g_device newComputePipelineStateWithFunction:fn error:&error] : nil;
    fn = [g_library newFunctionWithName:@"qw3_matvec_iq2_s_add_x0_sg8"];
    g_matvec_iq2_s_add_x0_sg8_pipeline = fn ?
        [g_device newComputePipelineStateWithFunction:fn error:&error] : nil;
    fn = [g_library newFunctionWithName:@"qw3_matvec_iq3_xxs_fast"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_matvec_iq3_xxs_fast not found\n");
        return 0;
    }
    g_matvec_iq3_xxs_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                         error:&error];
    if (!g_matvec_iq3_xxs_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_matvec_iq3_xxs_fast failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_matvec_iq3_xxs_sg8"];
    g_matvec_iq3_xxs_sg8_pipeline = fn ?
        [g_device newComputePipelineStateWithFunction:fn error:&error] : nil;
    fn = [g_library newFunctionWithName:@"qw3_matvec_iq3_xxs_add_x0_sg8"];
    g_matvec_iq3_xxs_add_x0_sg8_pipeline = fn ?
        [g_device newComputePipelineStateWithFunction:fn error:&error] : nil;
    fn = [g_library newFunctionWithName:@"qw3_matvec_iq4_xs_pair_swiglu_fast"];
    g_matvec_iq4_xs_pair_swiglu_pipeline = fn ?
        [g_device newComputePipelineStateWithFunction:fn error:&error] : nil;
    fn = [g_library newFunctionWithName:@"qw3_matmul_iq3_xxs_batch4"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_matmul_iq3_xxs_batch4 not found\n");
        return 0;
    }
    g_matmul_iq3_xxs_batch4_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_matmul_iq3_xxs_batch4_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_matmul_iq3_xxs_batch4 failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_matmul_iq3_xxs_short"];
    g_matmul_iq3_xxs_short_pipeline = fn ?
        [g_device newComputePipelineStateWithFunction:fn error:&error] : nil;
    fn = [g_library newFunctionWithName:@"qw3_matmul_iq2_s_short"];
    g_matmul_iq2_s_short_pipeline = fn ?
        [g_device newComputePipelineStateWithFunction:fn error:&error] : nil;
    g_matmul_iq3_xxs_mpp_pipeline = nil;
    g_matmul_iq3_xxs_mpp_staged128_pipeline = nil;
    if (g_metal4_tensor_api_enabled) {
        fn = [g_library newFunctionWithName:@"qw3_matmul_iq3_xxs_mpp_direct"];
        if (fn) {
            g_matmul_iq3_xxs_mpp_pipeline =
                [g_device newComputePipelineStateWithFunction:fn error:&error];
            if (!g_matmul_iq3_xxs_mpp_pipeline)
                fprintf(stderr,
                        "qw3: Metal pipeline qw3_matmul_iq3_xxs_mpp_direct failed: %s\n",
                        [[error localizedDescription] UTF8String]);
        }
        fn = [g_library newFunctionWithName:@"qw3_matmul_iq3_xxs_mpp_staged128"];
        if (fn) {
            g_matmul_iq3_xxs_mpp_staged128_pipeline =
                [g_device newComputePipelineStateWithFunction:fn error:&error];
        }
    }
    fn = [g_library newFunctionWithName:@"qw3_matvec_iq4_xs_add_x0_fast"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_matvec_iq4_xs_add_x0_fast not found\n");
        return 0;
    }
    g_matvec_iq4_xs_add_x0_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                              error:&error];
    if (!g_matvec_iq4_xs_add_x0_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_matvec_iq4_xs_add_x0_fast failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_matvec_iq4_xs_swiglu_add_x0"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_matvec_iq4_xs_swiglu_add_x0 not found\n");
        return 0;
    }
    g_matvec_iq4_xs_swiglu_add_x0_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                                     error:&error];
    if (!g_matvec_iq4_xs_swiglu_add_x0_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_matvec_iq4_xs_swiglu_add_x0 failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_matvec_q6_k_fast"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_matvec_q6_k_fast not found\n");
        return 0;
    }
    g_matvec_q6_k_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                      error:&error];
    if (!g_matvec_q6_k_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_matvec_q6_k_fast failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    g_matmul_q6_k_mpp_pipeline = nil;
    g_matmul_q6_k_mpp_staged128_pipeline = nil;
    if (g_metal4_tensor_api_enabled) {
        fn = [g_library newFunctionWithName:@"qw3_matmul_q6_k_mpp_staged128"];
        if (fn) {
            g_matmul_q6_k_mpp_staged128_pipeline =
                [g_device newComputePipelineStateWithFunction:fn error:&error];
        }
        fn = [g_library newFunctionWithName:@"qw3_matmul_q6_k_mpp_direct"];
        if (fn) {
            g_matmul_q6_k_mpp_pipeline =
                [g_device newComputePipelineStateWithFunction:fn error:&error];
            if (!g_matmul_q6_k_mpp_pipeline)
                fprintf(stderr,
                        "qw3: Metal pipeline qw3_matmul_q6_k_mpp failed: %s\n",
                        [[error localizedDescription] UTF8String]);
        }
    }
    fn = [g_library newFunctionWithName:@"qw3_matvec_q6_k_add_x0"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_matvec_q6_k_add_x0 not found\n");
        return 0;
    }
    g_matvec_q6_k_add_x0_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                            error:&error];
    if (!g_matvec_q6_k_add_x0_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_matvec_q6_k_add_x0 failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_matvec_q6_k_swiglu_add_x0"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_matvec_q6_k_swiglu_add_x0 not found\n");
        return 0;
    }
    g_matvec_q6_k_swiglu_add_x0_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                                  error:&error];
    if (!g_matvec_q6_k_swiglu_add_x0_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_matvec_q6_k_swiglu_add_x0 failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_matvec_iq3_s_fast"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_matvec_iq3_s_fast not found\n");
        return 0;
    }
    g_matvec_iq3_s_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                      error:&error];
    if (!g_matvec_iq3_s_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_matvec_iq3_s_fast failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_matvec_iq3_s_pair_fast"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_matvec_iq3_s_pair_fast not found\n");
        return 0;
    }
    g_matvec_iq3_s_pair_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                           error:&error];
    if (!g_matvec_iq3_s_pair_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_matvec_iq3_s_pair_fast failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_matvec_iq3_s_sg8"];
    g_matvec_iq3_s_sg8_pipeline = fn ?
        [g_device newComputePipelineStateWithFunction:fn error:&error] : nil;
    fn = [g_library newFunctionWithName:@"qw3_matvec_iq3_s_add_x0_fast"];
    g_matvec_iq3_s_add_x0_pipeline = fn ?
        [g_device newComputePipelineStateWithFunction:fn error:&error] : nil;
    fn = [g_library newFunctionWithName:@"qw3_matvec_pair_iq3xxs_iq3xxs_swiglu"];
    g_matvec_pair_iq3xxs_iq3xxs_swiglu_pipeline = fn ?
        [g_device newComputePipelineStateWithFunction:fn error:&error] : nil;
    fn = [g_library newFunctionWithName:@"qw3_matvec_pair_iq3xxs_iq3xxs_split"];
    g_matvec_pair_iq3xxs_iq3xxs_split_pipeline = fn ?
        [g_device newComputePipelineStateWithFunction:fn error:&error] : nil;
    fn = [g_library newFunctionWithName:@"qw3_matvec_pair_iq3xxs_iq3s_swiglu"];
    g_matvec_pair_iq3xxs_iq3s_swiglu_pipeline = fn ?
        [g_device newComputePipelineStateWithFunction:fn error:&error] : nil;
    fn = [g_library newFunctionWithName:@"qw3_matvec_pair_iq3xxs_iq3s_split"];
    g_matvec_pair_iq3xxs_iq3s_split_pipeline = fn ?
        [g_device newComputePipelineStateWithFunction:fn error:&error] : nil;
    fn = [g_library newFunctionWithName:@"qw3_matvec_pair_iq3s_iq3s_swiglu"];
    g_matvec_pair_iq3s_iq3s_swiglu_pipeline = fn ?
        [g_device newComputePipelineStateWithFunction:fn error:&error] : nil;
    fn = [g_library newFunctionWithName:@"qw3_matvec_pair_iq3s_iq3s_split"];
    g_matvec_pair_iq3s_iq3s_split_pipeline = fn ?
        [g_device newComputePipelineStateWithFunction:fn error:&error] : nil;
    fn = [g_library newFunctionWithName:@"qw3_matvec_pair_iq2s_iq2s_swiglu"];
    g_matvec_pair_iq2s_iq2s_swiglu_pipeline = fn ?
        [g_device newComputePipelineStateWithFunction:fn error:&error] : nil;
    fn = [g_library newFunctionWithName:@"qw3_matvec_pair_iq2s_iq2s_split"];
    g_matvec_pair_iq2s_iq2s_split_pipeline = fn ?
        [g_device newComputePipelineStateWithFunction:fn error:&error] : nil;
    fn = [g_library newFunctionWithName:@"qw3_matvec_pair_iq2s_iq3xxs_swiglu"];
    g_matvec_pair_iq2s_iq3xxs_swiglu_pipeline = fn ?
        [g_device newComputePipelineStateWithFunction:fn error:&error] : nil;
    fn = [g_library newFunctionWithName:@"qw3_matvec_pair_iq2s_iq3xxs_split"];
    g_matvec_pair_iq2s_iq3xxs_split_pipeline = fn ?
        [g_device newComputePipelineStateWithFunction:fn error:&error] : nil;
    fn = [g_library newFunctionWithName:@"qw3_matvec_pair_iq2s_iq3s_swiglu"];
    g_matvec_pair_iq2s_iq3s_swiglu_pipeline = fn ?
        [g_device newComputePipelineStateWithFunction:fn error:&error] : nil;
    fn = [g_library newFunctionWithName:@"qw3_matvec_pair_iq2s_iq3s_split"];
    g_matvec_pair_iq2s_iq3s_split_pipeline = fn ?
        [g_device newComputePipelineStateWithFunction:fn error:&error] : nil;
    fn = [g_library newFunctionWithName:@"qw3_matvec_pair_iq2xxs_iq2xxs_swiglu"];
    g_matvec_pair_iq2xxs_iq2xxs_swiglu_pipeline = fn ?
        [g_device newComputePipelineStateWithFunction:fn error:&error] : nil;
    fn = [g_library newFunctionWithName:@"qw3_matvec_pair_iq2xxs_iq2xs_swiglu"];
    g_matvec_pair_iq2xxs_iq2xs_swiglu_pipeline = fn ?
        [g_device newComputePipelineStateWithFunction:fn error:&error] : nil;
    fn = [g_library newFunctionWithName:@"qw3_matvec_pair_iq2xxs_iq2s_swiglu"];
    g_matvec_pair_iq2xxs_iq2s_swiglu_pipeline = fn ?
        [g_device newComputePipelineStateWithFunction:fn error:&error] : nil;
    fn = [g_library newFunctionWithName:@"qw3_matvec_pair_iq2xxs_iq2s_split"];
    g_matvec_pair_iq2xxs_iq2s_split_pipeline = fn ?
        [g_device newComputePipelineStateWithFunction:fn error:&error] : nil;
    fn = [g_library newFunctionWithName:@"qw3_matvec_pair_iq2xxs_iq3xxs_swiglu"];
    g_matvec_pair_iq2xxs_iq3xxs_swiglu_pipeline = fn ?
        [g_device newComputePipelineStateWithFunction:fn error:&error] : nil;
    fn = [g_library newFunctionWithName:@"qw3_matvec_pair_iq2xxs_iq3xxs_split"];
    g_matvec_pair_iq2xxs_iq3xxs_split_pipeline = fn ?
        [g_device newComputePipelineStateWithFunction:fn error:&error] : nil;
    fn = [g_library newFunctionWithName:@"qw3_matvec_pair_iq2xs_iq2xs_swiglu"];
    g_matvec_pair_iq2xs_iq2xs_swiglu_pipeline = fn ?
        [g_device newComputePipelineStateWithFunction:fn error:&error] : nil;
    fn = [g_library newFunctionWithName:@"qw3_matvec_pair_iq2xs_iq2s_swiglu"];
    g_matvec_pair_iq2xs_iq2s_swiglu_pipeline = fn ?
        [g_device newComputePipelineStateWithFunction:fn error:&error] : nil;
    fn = [g_library newFunctionWithName:@"qw3_matvec_pair_iq2xs_iq3xxs_swiglu"];
    g_matvec_pair_iq2xs_iq3xxs_swiglu_pipeline = fn ?
        [g_device newComputePipelineStateWithFunction:fn error:&error] : nil;
    fn = [g_library newFunctionWithName:@"qw3_moe_iq3_s_swiglu_batch_fast"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_moe_iq3_s_swiglu_batch_fast not found\n");
        return 0;
    }
    g_moe_iq3_s_pair_batch_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                              error:&error];
    if (!g_moe_iq3_s_pair_batch_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_moe_iq3_s_swiglu_batch_fast failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_moe_down_iq4_xs_batch_fast"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_moe_down_iq4_xs_batch_fast not found\n");
        return 0;
    }
    g_moe_down_iq4_xs_batch_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                               error:&error];
    if (!g_moe_down_iq4_xs_batch_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_moe_down_iq4_xs_batch_fast failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_moe_down_iq4_xs_pair_fast"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_moe_down_iq4_xs_pair_fast not found\n");
        return 0;
    }
    g_moe_down_iq4_xs_pair_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                               error:&error];
    if (!g_moe_down_iq4_xs_pair_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_moe_down_iq4_xs_pair_fast failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_moe_down_iq4_xs_batch_reduce_fast"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_moe_down_iq4_xs_batch_reduce_fast not found\n");
        return 0;
    }
    g_moe_down_iq4_xs_batch_reduce_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                                      error:&error];
    if (!g_moe_down_iq4_xs_batch_reduce_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_moe_down_iq4_xs_batch_reduce_fast failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_moe_down_q6_k_batch_fast"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_moe_down_q6_k_batch_fast not found\n");
        return 0;
    }
    g_moe_down_q6_k_batch_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                             error:&error];
    if (!g_moe_down_q6_k_batch_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_moe_down_q6_k_batch_fast failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_moe_reduce_batch"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_moe_reduce_batch not found\n");
        return 0;
    }
    g_moe_reduce_batch_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                          error:&error];
    if (!g_moe_reduce_batch_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_moe_reduce_batch failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_moe_iq3_s_swiglu_prefill_batch_fast"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_moe_iq3_s_swiglu_prefill_batch_fast not found\n");
        return 0;
    }
    g_moe_iq3_s_prefill_batch_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                                 error:&error];
    if (!g_moe_iq3_s_prefill_batch_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_moe_iq3_s_swiglu_prefill_batch_fast failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_moe_down_iq4_xs_prefill_batch_reduce_fast"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_moe_down_iq4_xs_prefill_batch_reduce_fast not found\n");
        return 0;
    }
    g_moe_down_iq4_xs_prefill_reduce_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                                        error:&error];
    if (!g_moe_down_iq4_xs_prefill_reduce_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_moe_down_iq4_xs_prefill_batch_reduce_fast failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_moe_down_q6_k_prefill_batch_reduce_fast"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_moe_down_q6_k_prefill_batch_reduce_fast not found\n");
        return 0;
    }
    g_moe_down_q6_k_prefill_reduce_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                                      error:&error];
    if (!g_moe_down_q6_k_prefill_reduce_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_moe_down_q6_k_prefill_batch_reduce_fast failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_moe_topk_expert_map"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_moe_topk_expert_map not found\n");
        return 0;
    }
    g_moe_topk_expert_map_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                             error:&error];
    if (!g_moe_topk_expert_map_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_moe_topk_expert_map failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_moe_iq3_s_prefill_mapped"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_moe_iq3_s_prefill_mapped not found\n");
        return 0;
    }
    g_moe_iq3_s_prefill_mapped_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_moe_iq3_s_prefill_mapped_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_moe_iq3_s_prefill_mapped failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    g_moe_iq3_s_prefill_mapped_mpp_pipeline = nil;
    if (g_metal4_tensor_api_enabled) {
        fn = [g_library newFunctionWithName:@"qw3_matmul_iq3_s_mpp_direct"];
        if (fn) {
            g_matmul_iq3_s_mpp_pipeline =
                [g_device newComputePipelineStateWithFunction:fn error:&error];
            if (!g_matmul_iq3_s_mpp_pipeline)
                fprintf(stderr, "qw3: Metal pipeline qw3_matmul_iq3_s_mpp_direct failed: %s\n",
                        [[error localizedDescription] UTF8String]);
        } else {
            fprintf(stderr, "qw3: Metal function qw3_matmul_iq3_s_mpp_direct not found\n");
        }
        fn = [g_library newFunctionWithName:@"qw3_matmul_iq3_s_mpp_staged128"];
        if (fn) {
            g_matmul_iq3_s_mpp_staged128_pipeline =
                [g_device newComputePipelineStateWithFunction:fn error:&error];
        }
        /* Optional: keep the original staged128 path for external libraries
         * without the new kernel and for devices outside the validated M5. */
        if (strcmp(g_device_name, "Apple M5") == 0) {
            fn = [g_library newFunctionWithName:@"qw3_matmul_iq3_s_mpp_staged128_k64"];
            if (fn) g_matmul_iq3_s_mpp_staged128_k64_pipeline =
                [g_device newComputePipelineStateWithFunction:fn error:&error];
            if (g_matmul_iq3_s_mpp_staged128_k64_pipeline.maxTotalThreadsPerThreadgroup < 128u)
                g_matmul_iq3_s_mpp_staged128_k64_pipeline = nil;
        }
        g_matmul_q2_k_mpp_staged128_f16_pipeline = nil;
        g_matmul_q3_k_mpp_staged128_f16_pipeline = nil;
        g_matmul_q4_q5_k_mpp_staged128_f16_pipeline = nil;
        g_matmul_q6_k_mpp_staged128_f16_pipeline = nil;
        g_matmul_iq1_mpp_staged128_f16_pipeline = nil;
        g_matmul_iq2_xxs_mpp_staged128_f16_pipeline = nil;
        g_matmul_iq2_xs_mpp_staged128_f16_pipeline = nil;
        g_matmul_iq2_s_mpp_staged128_f16_pipeline = nil;
        g_matmul_iq3_xxs_mpp_staged128_f16_pipeline = nil;
        g_matmul_iq3_s_mpp_staged128_k64_f16_pipeline = nil;
        g_matmul_iq4_xs_mpp_staged128_f16_pipeline = nil;
        if ((fn = [g_library newFunctionWithName:@"qw3_matmul_q2_k_mpp_staged128_f16"]))
            g_matmul_q2_k_mpp_staged128_f16_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
        if ((fn = [g_library newFunctionWithName:@"qw3_matmul_q3_k_mpp_staged128_f16"]))
            g_matmul_q3_k_mpp_staged128_f16_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
        if ((fn = [g_library newFunctionWithName:@"qw3_matmul_q4_q5_k_mpp_staged128_f16"]))
            g_matmul_q4_q5_k_mpp_staged128_f16_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
        if ((fn = [g_library newFunctionWithName:@"qw3_matmul_q6_k_mpp_staged128_f16"]))
            g_matmul_q6_k_mpp_staged128_f16_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
        if ((fn = [g_library newFunctionWithName:@"qw3_matmul_iq1_mpp_staged128_f16"]))
            g_matmul_iq1_mpp_staged128_f16_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
        if ((fn = [g_library newFunctionWithName:@"qw3_matmul_iq2_xxs_mpp_staged128_f16"]))
            g_matmul_iq2_xxs_mpp_staged128_f16_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
        if ((fn = [g_library newFunctionWithName:@"qw3_matmul_iq2_xs_mpp_staged128_f16"]))
            g_matmul_iq2_xs_mpp_staged128_f16_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
        if ((fn = [g_library newFunctionWithName:@"qw3_matmul_iq2_s_mpp_staged128_f16"]))
            g_matmul_iq2_s_mpp_staged128_f16_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
        if ((fn = [g_library newFunctionWithName:@"qw3_matmul_iq3_xxs_mpp_staged128_f16"]))
            g_matmul_iq3_xxs_mpp_staged128_f16_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
        if ((fn = [g_library newFunctionWithName:@"qw3_matmul_iq3_s_mpp_staged128_k64_f16"]))
            g_matmul_iq3_s_mpp_staged128_k64_f16_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
        if (g_matmul_iq3_s_mpp_staged128_k64_f16_pipeline &&
            g_matmul_iq3_s_mpp_staged128_k64_f16_pipeline.maxTotalThreadsPerThreadgroup < 128u)
            g_matmul_iq3_s_mpp_staged128_k64_f16_pipeline = nil;
        if ((fn = [g_library newFunctionWithName:@"qw3_matmul_iq4_xs_mpp_staged128_f16"]))
            g_matmul_iq4_xs_mpp_staged128_f16_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
        fn = [g_library newFunctionWithName:@"qw3_moe_iq3_s_prefill_mapped_mpp"];
        if (fn) {
            g_moe_iq3_s_prefill_mapped_mpp_pipeline =
                [g_device newComputePipelineStateWithFunction:fn error:&error];
            if (!g_moe_iq3_s_prefill_mapped_mpp_pipeline) {
                fprintf(stderr, "qw3: Metal pipeline qw3_moe_iq3_s_prefill_mapped_mpp failed: %s\n",
                        [[error localizedDescription] UTF8String]);
            }
        } else {
            fprintf(stderr, "qw3: Metal function qw3_moe_iq3_s_prefill_mapped_mpp not found\n");
        }
    }
    fn = [g_library newFunctionWithName:@"qw3_moe_iq3_s_swiglu_prefill_pair_mapped"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_moe_iq3_s_swiglu_prefill_pair_mapped not found\n");
        return 0;
    }
    g_moe_iq3_s_prefill_pair_mapped_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_moe_iq3_s_prefill_pair_mapped_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_moe_iq3_s_swiglu_prefill_pair_mapped failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    g_moe_iq3_s_prefill_pair_mapped_mpp_pipeline = nil;
    if (g_metal4_tensor_api_enabled) {
        fn = [g_library newFunctionWithName:@"qw3_moe_iq3_s_swiglu_prefill_pair_mapped_mpp"];
        if (fn) {
            g_moe_iq3_s_prefill_pair_mapped_mpp_pipeline =
                [g_device newComputePipelineStateWithFunction:fn error:&error];
            if (!g_moe_iq3_s_prefill_pair_mapped_mpp_pipeline) {
                fprintf(stderr, "qw3: Metal pipeline qw3_moe_iq3_s_swiglu_prefill_pair_mapped_mpp failed: %s\n",
                        [[error localizedDescription] UTF8String]);
            }
        } else {
            fprintf(stderr, "qw3: Metal function qw3_moe_iq3_s_swiglu_prefill_pair_mapped_mpp not found\n");
        }
    }
    fn = [g_library newFunctionWithName:@"qw3_moe_swiglu_slots_to_hidden"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_moe_swiglu_slots_to_hidden not found\n");
        return 0;
    }
    g_moe_swiglu_slots_to_hidden_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_moe_swiglu_slots_to_hidden_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_moe_swiglu_slots_to_hidden failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_moe_swiglu_slots_to_mid_f32"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_moe_swiglu_slots_to_mid_f32 not found\n");
        return 0;
    }
    g_moe_swiglu_slots_to_mid_f32_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_moe_swiglu_slots_to_mid_f32_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_moe_swiglu_slots_to_mid_f32 failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_moe_swiglu_slots_to_hidden_f16"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_moe_swiglu_slots_to_hidden_f16 not found\n");
        return 0;
    }
    g_moe_swiglu_slots_to_hidden_f16_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_moe_swiglu_slots_to_hidden_f16_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_moe_swiglu_slots_to_hidden_f16 failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_moe_down_iq4_xs_prefill_mapped"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_moe_down_iq4_xs_prefill_mapped not found\n");
        return 0;
    }
    g_moe_down_iq4_xs_prefill_mapped_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_moe_down_iq4_xs_prefill_mapped_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_moe_down_iq4_xs_prefill_mapped failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_moe_down_iq4_xs_prefill_mapped_mid_f32"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_moe_down_iq4_xs_prefill_mapped_mid_f32 not found\n");
        return 0;
    }
    g_moe_down_iq4_xs_prefill_mapped_mid_f32_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_moe_down_iq4_xs_prefill_mapped_mid_f32_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_moe_down_iq4_xs_prefill_mapped_mid_f32 failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    g_moe_down_iq4_xs_prefill_mapped_mid_f32_mpp_pipeline = nil;
    if (g_metal4_tensor_api_enabled) {
        fn = [g_library newFunctionWithName:@"qw3_matmul_iq4_xs_mpp_direct"];
        if (fn) {
            g_matmul_iq4_xs_mpp_pipeline =
                [g_device newComputePipelineStateWithFunction:fn error:&error];
            if (!g_matmul_iq4_xs_mpp_pipeline) {
                fprintf(stderr, "qw3: Metal pipeline qw3_matmul_iq4_xs_mpp_direct failed: %s\n",
                        [[error localizedDescription] UTF8String]);
            }
        } else {
            fprintf(stderr, "qw3: Metal function qw3_matmul_iq4_xs_mpp_direct not found\n");
        }
        fn = [g_library newFunctionWithName:@"qw3_matmul_iq4_xs_mpp_staged128"];
        if (fn) {
            g_matmul_iq4_xs_mpp_staged128_pipeline =
                [g_device newComputePipelineStateWithFunction:fn error:&error];
        }
        fn = [g_library newFunctionWithName:@"qw3_moe_down_iq4_xs_prefill_mapped_mid_f32_mpp"];
        if (fn) {
            g_moe_down_iq4_xs_prefill_mapped_mid_f32_mpp_pipeline =
                [g_device newComputePipelineStateWithFunction:fn error:&error];
            if (!g_moe_down_iq4_xs_prefill_mapped_mid_f32_mpp_pipeline) {
                fprintf(stderr, "qw3: Metal pipeline qw3_moe_down_iq4_xs_prefill_mapped_mid_f32_mpp failed: %s\n",
                        [[error localizedDescription] UTF8String]);
            }
        } else {
            fprintf(stderr, "qw3: Metal function qw3_moe_down_iq4_xs_prefill_mapped_mid_f32_mpp not found\n");
        }
    }
    fn = [g_library newFunctionWithName:@"qw3_moe_down_iq4_xs_prefill_mapped_f16"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_moe_down_iq4_xs_prefill_mapped_f16 not found\n");
        return 0;
    }
    g_moe_down_iq4_xs_prefill_mapped_f16_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_moe_down_iq4_xs_prefill_mapped_f16_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_moe_down_iq4_xs_prefill_mapped_f16 failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    g_moe_down_iq4_xs_prefill_mapped_f16_mpp_pipeline = nil;
    if (g_metal4_tensor_api_enabled) {
        fn = [g_library newFunctionWithName:@"qw3_moe_down_iq4_xs_prefill_mapped_f16_mpp"];
        if (fn) {
            g_moe_down_iq4_xs_prefill_mapped_f16_mpp_pipeline =
                [g_device newComputePipelineStateWithFunction:fn error:&error];
            if (!g_moe_down_iq4_xs_prefill_mapped_f16_mpp_pipeline) {
                fprintf(stderr, "qw3: Metal pipeline qw3_moe_down_iq4_xs_prefill_mapped_f16_mpp failed: %s\n",
                        [[error localizedDescription] UTF8String]);
            }
        } else {
            fprintf(stderr, "qw3: Metal function qw3_moe_down_iq4_xs_prefill_mapped_f16_mpp not found\n");
        }
    }
    fn = [g_library newFunctionWithName:@"qw3_moe_down_q6_k_prefill_mapped"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_moe_down_q6_k_prefill_mapped not found\n");
        return 0;
    }
    g_moe_down_q6_k_prefill_mapped_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_moe_down_q6_k_prefill_mapped_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_moe_down_q6_k_prefill_mapped failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    g_moe_down_q6_k_prefill_mapped_mpp_pipeline = nil;
    if (g_metal4_tensor_api_enabled) {
        fn = [g_library newFunctionWithName:@"qw3_moe_down_q6_k_prefill_mapped_mpp"];
        if (fn) {
            g_moe_down_q6_k_prefill_mapped_mpp_pipeline =
                [g_device newComputePipelineStateWithFunction:fn error:&error];
            if (!g_moe_down_q6_k_prefill_mapped_mpp_pipeline) {
                fprintf(stderr, "qw3: Metal pipeline qw3_moe_down_q6_k_prefill_mapped_mpp failed: %s\n",
                        [[error localizedDescription] UTF8String]);
            }
        } else {
            fprintf(stderr, "qw3: Metal function qw3_moe_down_q6_k_prefill_mapped_mpp not found\n");
        }
    }
    fn = [g_library newFunctionWithName:@"qw3_moe_down_prefill_reduce_slots"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_moe_down_prefill_reduce_slots not found\n");
        return 0;
    }
    g_moe_down_prefill_reduce_slots_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_moe_down_prefill_reduce_slots_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_moe_down_prefill_reduce_slots failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_matvec_f32"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_matvec_f32 not found\n");
        return 0;
    }
    g_matvec_f32_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                    error:&error];
    if (!g_matvec_f32_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_matvec_f32 failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_matvec_f32_pair"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_matvec_f32_pair not found\n");
        return 0;
    }
    g_matvec_f32_pair_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                          error:&error];
    if (!g_matvec_f32_pair_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_matvec_f32_pair failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_matvec_f32_fast"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_matvec_f32_fast not found\n");
        return 0;
    }
    g_matvec_f32_fast_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                         error:&error];
    if (!g_matvec_f32_fast_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_matvec_f32_fast failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_matmul_f32_batch4"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_matmul_f32_batch4 not found\n");
        return 0;
    }
    g_matmul_f32_batch4_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                           error:&error];
    if (!g_matmul_f32_batch4_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_matmul_f32_batch4 failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_matmul_f32_pair_batch4"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_matmul_f32_pair_batch4 not found\n");
        return 0;
    }
    g_matmul_f32_pair_batch4_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_matmul_f32_pair_batch4_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_matmul_f32_pair_batch4 failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_deltanet_conv1d_zero"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_deltanet_conv1d_zero not found\n");
        return 0;
    }
    g_deltanet_conv1d_zero_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                              error:&error];
    if (!g_deltanet_conv1d_zero_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_deltanet_conv1d_zero failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_deltanet_conv1d_step"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_deltanet_conv1d_step not found\n");
        return 0;
    }
    g_deltanet_conv1d_step_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                              error:&error];
    if (!g_deltanet_conv1d_step_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_deltanet_conv1d_step failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_deltanet_conv1d_batch"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_deltanet_conv1d_batch not found\n");
        return 0;
    }
    g_deltanet_conv1d_batch_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_deltanet_conv1d_batch_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_deltanet_conv1d_batch failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_deltanet_conv1d_batch_state"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_deltanet_conv1d_batch_state not found\n");
        return 0;
    }
    g_deltanet_conv1d_batch_state_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_deltanet_conv1d_batch_state_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_deltanet_conv1d_batch_state failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_l2norm_heads"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_l2norm_heads not found\n");
        return 0;
    }
    g_l2norm_heads_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                      error:&error];
    if (!g_l2norm_heads_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_l2norm_heads failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_l2norm_qk_decode"];
    g_l2norm_qk_decode_pipeline = fn ?
        [g_device newComputePipelineStateWithFunction:fn error:&error] : nil;
    fn = [g_library newFunctionWithName:@"qw3_l2norm_qk_batch"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_l2norm_qk_batch not found\n");
        return 0;
    }
    g_l2norm_qk_batch_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                         error:&error];
    if (!g_l2norm_qk_batch_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_l2norm_qk_batch failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_gqa_q_norm_gate"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_gqa_q_norm_gate not found\n");
        return 0;
    }
    g_gqa_q_norm_gate_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                         error:&error];
    if (!g_gqa_q_norm_gate_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_gqa_q_norm_gate failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_gqa_q_norm_gate_rope_decode"];
    g_gqa_q_norm_gate_rope_decode_pipeline = fn ?
        [g_device newComputePipelineStateWithFunction:fn error:&error] : nil;
    fn = [g_library newFunctionWithName:@"qw3_gqa_k_norm_rope_store_f16_decode"];
    g_gqa_k_norm_rope_store_f16_decode_pipeline = fn ?
        [g_device newComputePipelineStateWithFunction:fn error:&error] : nil;
    fn = [g_library newFunctionWithName:@"qw3_gqa_k_norm"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_gqa_k_norm not found\n");
        return 0;
    }
    g_gqa_k_norm_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                    error:&error];
    if (!g_gqa_k_norm_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_gqa_k_norm failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_gqa_q_norm_gate_batch"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_gqa_q_norm_gate_batch not found\n");
        return 0;
    }
    g_gqa_q_norm_gate_batch_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_gqa_q_norm_gate_batch_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_gqa_q_norm_gate_batch failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_gqa_k_norm_batch"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_gqa_k_norm_batch not found\n");
        return 0;
    }
    g_gqa_k_norm_batch_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_gqa_k_norm_batch_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_gqa_k_norm_batch failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_gqa_q_norm_gate_rope_batch"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_gqa_q_norm_gate_rope_batch not found\n");
        return 0;
    }
    g_gqa_q_norm_gate_rope_batch_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_gqa_q_norm_gate_rope_batch_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_gqa_q_norm_gate_rope_batch failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_gqa_k_norm_rope_batch"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_gqa_k_norm_rope_batch not found\n");
        return 0;
    }
    g_gqa_k_norm_rope_batch_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_gqa_k_norm_rope_batch_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_gqa_k_norm_rope_batch failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_rope_heads"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_rope_heads not found\n");
        return 0;
    }
    g_rope_heads_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                    error:&error];
    if (!g_rope_heads_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_rope_heads failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_rope_heads_batch"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_rope_heads_batch not found\n");
        return 0;
    }
    g_rope_heads_batch_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_rope_heads_batch_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_rope_heads_batch failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_gqa_single_token_inner"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_gqa_single_token_inner not found\n");
        return 0;
    }
    g_gqa_single_token_inner_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                                error:&error];
    if (!g_gqa_single_token_inner_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_gqa_single_token_inner failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_gqa_attend2_inner"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_gqa_attend2_inner not found\n");
        return 0;
    }
    g_gqa_attend2_inner_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                           error:&error];
    if (!g_gqa_attend2_inner_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_gqa_attend2_inner failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_gqa_attend_n_inner"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_gqa_attend_n_inner not found\n");
        return 0;
    }
    g_gqa_attend_n_inner_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                            error:&error];
    if (!g_gqa_attend_n_inner_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_gqa_attend_n_inner failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    /* Optional M5 pipeline: unsupported devices or metadata retain the original route. */
    g_gqa_attend_n_inner_heads3_pipeline = nil;
    if (strcmp(g_device_name, "Apple M5") == 0) {
        NSError *heads3_error = nil;
        id<MTLFunction> heads3_fn =
            [g_library newFunctionWithName:@"qw3_gqa_attend_n_inner_heads3"];
        id<MTLComputePipelineState> heads3 = heads3_fn ?
            [g_device newComputePipelineStateWithFunction:heads3_fn error:&heads3_error] : nil;
        if (heads3 && heads3.threadExecutionWidth == 32u &&
            heads3.maxTotalThreadsPerThreadgroup >= 256u &&
            heads3.staticThreadgroupMemoryLength == g_gqa_attend_n_inner_pipeline.staticThreadgroupMemoryLength) {
            g_gqa_attend_n_inner_heads3_pipeline = heads3;
        }
    }
    fn = [g_library newFunctionWithName:@"qw3_gqa_prefill_attend_inner"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_gqa_prefill_attend_inner not found\n");
        return 0;
    }
    g_gqa_prefill_attend_inner_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_gqa_prefill_attend_inner_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_gqa_prefill_attend_inner failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_gqa_prefill_write_cache"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_gqa_prefill_write_cache not found\n");
        return 0;
    }
    g_gqa_prefill_write_cache_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_gqa_prefill_write_cache_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_gqa_prefill_write_cache failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_gqa_prefill_cached_attend_inner"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_gqa_prefill_cached_attend_inner not found\n");
        return 0;
    }
    g_gqa_prefill_cached_attend_inner_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_gqa_prefill_cached_attend_inner_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_gqa_prefill_cached_attend_inner failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_gqa_prefill_cached_attend_block2"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_gqa_prefill_cached_attend_block2 not found\n");
        return 0;
    }
    g_gqa_prefill_cached_attend_block2_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_gqa_prefill_cached_attend_block2_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_gqa_prefill_cached_attend_block2 failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_gqa_prefill_cached_attend_block4"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_gqa_prefill_cached_attend_block4 not found\n");
        return 0;
    }
    g_gqa_prefill_cached_attend_block4_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_gqa_prefill_cached_attend_block4_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_gqa_prefill_cached_attend_block4 failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_gqa_prefill_cached_attend_src8"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_gqa_prefill_cached_attend_src8 not found\n");
        return 0;
    }
    g_gqa_prefill_cached_attend_src8_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_gqa_prefill_cached_attend_src8_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_gqa_prefill_cached_attend_src8 failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_gqa_flash_gate_from_compact"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_gqa_flash_gate_from_compact not found\n");
        return 0;
    }
    g_gqa_flash_gate_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_gqa_flash_gate_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_gqa_flash_gate_from_compact failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_gqa_flash_decode_pad_f16"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_gqa_flash_decode_pad_f16 not found\n");
        return 0;
    }
    g_gqa_flash_decode_pad_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_gqa_flash_decode_pad_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_gqa_flash_decode_pad_f16 failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_gqa_flash_decode_gate"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_gqa_flash_decode_gate not found\n");
        return 0;
    }
    g_gqa_flash_decode_gate_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_gqa_flash_decode_gate_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_gqa_flash_decode_gate failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_gqa_flash_group_reduce"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_gqa_flash_group_reduce not found\n");
        return 0;
    }
    g_gqa_flash_group_reduce_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_gqa_flash_group_reduce_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_gqa_flash_group_reduce failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_gqa_flash_causal_mask_block"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_gqa_flash_causal_mask_block not found\n");
        return 0;
    }
    g_gqa_flash_causal_mask_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_gqa_flash_causal_mask_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_gqa_flash_causal_mask_block failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_gqa_kv_quant_q8"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_gqa_kv_quant_q8 not found\n");
        return 0;
    }
    g_gqa_kv_quant_q8_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                          error:&error];
    if (!g_gqa_kv_quant_q8_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_gqa_kv_quant_q8 failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_gqa_store_token_cache_f16"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_gqa_store_token_cache_f16 not found\n");
        return 0;
    }
    g_gqa_store_token_cache_f16_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_gqa_store_token_cache_f16_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_gqa_store_token_cache_f16 failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_gqa_attend_n_q8_inner"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_gqa_attend_n_q8_inner not found\n");
        return 0;
    }
    g_gqa_attend_n_q8_inner_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_gqa_attend_n_q8_inner_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_gqa_attend_n_q8_inner failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_gqa_attend_n_split_partial"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_gqa_attend_n_split_partial not found\n");
        return 0;
    }
    g_gqa_attend_n_split_partial_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_gqa_attend_n_split_partial_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_gqa_attend_n_split_partial failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_gqa_attend_n_split_reduce"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_gqa_attend_n_split_reduce not found\n");
        return 0;
    }
    g_gqa_attend_n_split_reduce_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_gqa_attend_n_split_reduce_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_gqa_attend_n_split_reduce failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_gqa_attend_n_q8_split_partial"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_gqa_attend_n_q8_split_partial not found\n");
        return 0;
    }
    g_gqa_attend_n_q8_split_partial_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_gqa_attend_n_q8_split_partial_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_gqa_attend_n_q8_split_partial failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_gqa_attend_n_q8_split_reduce"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_gqa_attend_n_q8_split_reduce not found\n");
        return 0;
    }
    g_gqa_attend_n_q8_split_reduce_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_gqa_attend_n_q8_split_reduce_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_gqa_attend_n_q8_split_reduce failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_deltanet_recur_zero"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_deltanet_recur_zero not found\n");
        return 0;
    }
    g_deltanet_recur_zero_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                             error:&error];
    if (!g_deltanet_recur_zero_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_deltanet_recur_zero failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_deltanet_recur"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_deltanet_recur not found\n");
        return 0;
    }
    g_deltanet_recur_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                        error:&error];
    if (!g_deltanet_recur_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_deltanet_recur failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_deltanet_recur_scratch_gates"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_deltanet_recur_scratch_gates not found\n");
        return 0;
    }
    g_deltanet_recur_scratch_gates_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                                      error:&error];
    if (!g_deltanet_recur_scratch_gates_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_deltanet_recur_scratch_gates failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_deltanet_prepare_scratch_gates"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_deltanet_prepare_scratch_gates not found\n");
        return 0;
    }
    g_deltanet_prepare_scratch_gates_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_deltanet_prepare_scratch_gates_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_deltanet_prepare_scratch_gates failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_deltanet_recur_scratch_gates_tiled"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_deltanet_recur_scratch_gates_tiled not found\n");
        return 0;
    }
    g_deltanet_recur_scratch_gates_tiled_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_deltanet_recur_scratch_gates_tiled_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_deltanet_recur_scratch_gates_tiled failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_deltanet_fused_gdn_scratch"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_deltanet_fused_gdn_scratch not found\n");
        return 0;
    }
    g_deltanet_fused_gdn_scratch_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_deltanet_fused_gdn_scratch_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_deltanet_fused_gdn_scratch failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    /* Optional pipeline: old external libraries retain their native fallback. */
    if (strcmp(g_device_name, "Apple M5") == 0) {
        fn = [g_library newFunctionWithName:@"qw3_deltanet_fused_gdn_cache64"];
        if (fn) g_deltanet_fused_gdn_cache64_pipeline =
            [g_device newComputePipelineStateWithFunction:fn error:&error];
        if (g_deltanet_fused_gdn_cache64_pipeline.maxTotalThreadsPerThreadgroup < 128u)
            g_deltanet_fused_gdn_cache64_pipeline = nil;
    }
    fn = [g_library newFunctionWithName:@"qw3_deltanet_batch_fused_gdn"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_deltanet_batch_fused_gdn not found\n");
        return 0;
    }
    g_deltanet_batch_fused_gdn_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_deltanet_batch_fused_gdn_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_deltanet_batch_fused_gdn failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_deltanet_batch_recur_tiled"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_deltanet_batch_recur_tiled not found\n");
        return 0;
    }
    g_deltanet_batch_recur_tiled_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_deltanet_batch_recur_tiled_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_deltanet_batch_recur_tiled failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_deltanet_batch_recur_tiled2"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_deltanet_batch_recur_tiled2 not found\n");
        return 0;
    }
    g_deltanet_batch_recur_tiled2_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_deltanet_batch_recur_tiled2_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_deltanet_batch_recur_tiled2 failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    /* Optional: unsupported devices or old external libraries keep tiled2. */
    if (strcmp(g_device_name, "Apple M5") == 0) {
        fn = [g_library newFunctionWithName:@"qw3_deltanet_batch_recur_packed8"];
        if (fn) g_deltanet_batch_recur_packed8_pipeline =
            [g_device newComputePipelineStateWithFunction:fn error:&error];
        if (g_deltanet_batch_recur_packed8_pipeline.maxTotalThreadsPerThreadgroup < 128)
            g_deltanet_batch_recur_packed8_pipeline = nil;
        fn = [g_library newFunctionWithName:@"qw3_deltanet_batch_prep_gates"];
        if (fn) g_deltanet_batch_prep_gates_pipeline =
            [g_device newComputePipelineStateWithFunction:fn error:&error];
        fn = [g_library newFunctionWithName:@"qw3_deltanet_batch_recur_packed8_precomp"];
        if (fn) g_deltanet_batch_recur_packed8_precomp_pipeline =
            [g_device newComputePipelineStateWithFunction:fn error:&error];
        if (g_deltanet_batch_recur_packed8_precomp_pipeline.maxTotalThreadsPerThreadgroup < 128)
            g_deltanet_batch_recur_packed8_precomp_pipeline = nil;
        fn = [g_library newFunctionWithName:@"qw3_deltanet_batch_recur_wy32"];
        if (fn) g_deltanet_batch_recur_wy32_pipeline =
            [g_device newComputePipelineStateWithFunction:fn error:&error];
        if (g_deltanet_batch_recur_wy32_pipeline.maxTotalThreadsPerThreadgroup < 128)
            g_deltanet_batch_recur_wy32_pipeline = nil;
    }
    fn = [g_library newFunctionWithName:@"qw3_deltanet_batch_recur_tiled4"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_deltanet_batch_recur_tiled4 not found\n");
        return 0;
    }
    g_deltanet_batch_recur_tiled4_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_deltanet_batch_recur_tiled4_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_deltanet_batch_recur_tiled4 failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_deltanet_batch_gated_rmsnorm"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_deltanet_batch_gated_rmsnorm not found\n");
        return 0;
    }
    g_deltanet_batch_gated_rmsnorm_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_deltanet_batch_gated_rmsnorm_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_deltanet_batch_gated_rmsnorm failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_deltanet_gated_rmsnorm"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_deltanet_gated_rmsnorm not found\n");
        return 0;
    }
    g_deltanet_gated_rmsnorm_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                                error:&error];
    if (!g_deltanet_gated_rmsnorm_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_deltanet_gated_rmsnorm failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_residual_rmsnorm_weight_f32"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_residual_rmsnorm_weight_f32 not found\n");
        return 0;
    }
    g_residual_rmsnorm_weight_f32_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                                     error:&error];
    if (!g_residual_rmsnorm_weight_f32_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_residual_rmsnorm_weight_f32 failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_residual_rmsnorm_update_x0"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_residual_rmsnorm_update_x0 not found\n");
        return 0;
    }
    g_residual_rmsnorm_update_x0_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                                    error:&error];
    if (!g_residual_rmsnorm_update_x0_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_residual_rmsnorm_update_x0 failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_residual_rmsnorm_batch_update_x0"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_residual_rmsnorm_batch_update_x0 not found\n");
        return 0;
    }
    g_residual_rmsnorm_batch_update_x0_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_residual_rmsnorm_batch_update_x0_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_residual_rmsnorm_batch_update_x0 failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_residual_rmsnorm_batch_update_x0_f16"];
    g_residual_rmsnorm_batch_update_x0_f16_pipeline = fn ?
        [g_device newComputePipelineStateWithFunction:fn error:&error] : nil;
    fn = [g_library newFunctionWithName:@"qw3_round_f16_inplace"];
    if (fn) {
        g_round_f16_inplace_pipeline =
            [g_device newComputePipelineStateWithFunction:fn error:&error];
    }
    fn = [g_library newFunctionWithName:@"qw3_copy_rows"];
    if (fn) {
        g_copy_rows_pipeline =
            [g_device newComputePipelineStateWithFunction:fn error:&error];
    }
    fn = [g_library newFunctionWithName:@"qw3_silu_mul"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_silu_mul not found\n");
        return 0;
    }
    g_silu_mul_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                  error:&error];
    if (!g_silu_mul_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_silu_mul failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_silu_mul_to_f16"];
    g_silu_mul_to_f16_pipeline = fn ?
        [g_device newComputePipelineStateWithFunction:fn error:&error] : nil;
    fn = [g_library newFunctionWithName:@"qw3_scale"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_scale not found\n");
        return 0;
    }
    g_scale_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                               error:&error];
    if (!g_scale_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_scale failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_add_moe_to_x0"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_add_moe_to_x0 not found\n");
        return 0;
    }
    g_add_moe_to_x0_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                       error:&error];
    if (!g_add_moe_to_x0_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_add_moe_to_x0 failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_silu_mul_offsets"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_silu_mul_offsets not found\n");
        return 0;
    }
    g_silu_mul_offsets_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                          error:&error];
    if (!g_silu_mul_offsets_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_silu_mul_offsets failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_silu_mul_rows_offsets"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_silu_mul_rows_offsets not found\n");
        return 0;
    }
    g_silu_mul_rows_offsets_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                           error:&error];
    if (!g_silu_mul_rows_offsets_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_silu_mul_rows_offsets failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_scale_x1_scalar_add_x0"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_scale_x1_scalar_add_x0 not found\n");
        return 0;
    }
    g_scale_x1_scalar_add_x0_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                                error:&error];
    if (!g_scale_x1_scalar_add_x0_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_scale_x1_scalar_add_x0 failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_scale_x1_add_x0"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_scale_x1_add_x0 not found\n");
        return 0;
    }
    g_scale_x1_add_x0_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                         error:&error];
    if (!g_scale_x1_add_x0_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_scale_x1_add_x0 failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_scale_scratch_add_x0"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_scale_scratch_add_x0 not found\n");
        return 0;
    }
    g_scale_scratch_add_x0_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                              error:&error];
    if (!g_scale_scratch_add_x0_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_scale_scratch_add_x0 failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_sigmoid_scale_scratch_add_x0_rows"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_sigmoid_scale_scratch_add_x0_rows not found\n");
        return 0;
    }
    g_sigmoid_scale_scratch_add_x0_rows_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_sigmoid_scale_scratch_add_x0_rows_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_sigmoid_scale_scratch_add_x0_rows failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_router_top8"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_router_top8 not found\n");
        return 0;
    }
    g_router_top8_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                     error:&error];
    if (!g_router_top8_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_router_top8 failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_router_top8_batch"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_router_top8_batch not found\n");
        return 0;
    }
    g_router_top8_batch_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                           error:&error];
    if (!g_router_top8_batch_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_router_top8_batch failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_matvec_iq3_s_expert_slot"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_matvec_iq3_s_expert_slot not found\n");
        return 0;
    }
    g_matvec_iq3_s_expert_slot_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                                  error:&error];
    if (!g_matvec_iq3_s_expert_slot_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_matvec_iq3_s_expert_slot failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_matvec_iq3_s_expert_slot_pair_fast"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_matvec_iq3_s_expert_slot_pair_fast not found\n");
        return 0;
    }
    g_matvec_iq3_s_expert_slot_pair_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                                       error:&error];
    if (!g_matvec_iq3_s_expert_slot_pair_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_matvec_iq3_s_expert_slot_pair_fast failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_matvec_iq4_xs_expert_slot_add_x0_fast"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_matvec_iq4_xs_expert_slot_add_x0_fast not found\n");
        return 0;
    }
    g_matvec_iq4_xs_expert_slot_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                                   error:&error];
    if (!g_matvec_iq4_xs_expert_slot_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_matvec_iq4_xs_expert_slot_add_x0_fast failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_matvec_q6_k_expert_slot"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_matvec_q6_k_expert_slot not found\n");
        return 0;
    }
    g_matvec_q6_k_expert_slot_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                                 error:&error];
    if (!g_matvec_q6_k_expert_slot_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_matvec_q6_k_expert_slot failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_scale_scratch_add_x0_slot"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_scale_scratch_add_x0_slot not found\n");
        return 0;
    }
    g_scale_scratch_add_x0_slot_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                                   error:&error];
    if (!g_scale_scratch_add_x0_slot_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_scale_scratch_add_x0_slot failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_argmax_blocks"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_argmax_blocks not found\n");
        return 0;
    }
    g_argmax_blocks_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                       error:&error];
    if (!g_argmax_blocks_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_argmax_blocks failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_argmax_penalty_blocks"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_argmax_penalty_blocks not found\n");
        return 0;
    }
    g_argmax_penalty_blocks_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                               error:&error];
    if (!g_argmax_penalty_blocks_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_argmax_penalty_blocks failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    fn = [g_library newFunctionWithName:@"qw3_topk_penalty_blocks"];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_topk_penalty_blocks not found\n");
        return 0;
    }
    g_topk_penalty_blocks_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                                             error:&error];
    if (!g_topk_penalty_blocks_pipeline) {
        fprintf(stderr, "qw3: Metal pipeline qw3_topk_penalty_blocks failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return 0;
    }
    return 1;
}

static id<MTLBuffer> qw3_metal_model_view_for(uint64_t offset, uint64_t bytes,
                                              uint64_t *inner_offset) {
    if (!g_model_map_ptr || offset > g_model_map_size ||
        bytes > g_model_map_size - offset) {
        return nil;
    }
    const uint8_t *ptr = (const uint8_t *)g_model_map_ptr + offset;
    for (uint32_t i = 0; i < g_model_view_count; i++) {
        uint64_t vs = g_model_view_sizes[i];
        const uint8_t *base = g_model_view_ptrs[i];
        if (!base) continue;
        uintptr_t delta = (uintptr_t)(ptr - base);
        if (ptr >= base && (uint64_t)delta <= vs &&
            bytes <= vs - (uint64_t)delta) {
            if (inner_offset) *inner_offset = (uint64_t)delta;
            return [g_model_buffers objectAtIndex:i];
        }
    }
    return nil;
}

static id<MTLBuffer> qw3_metal_model_temp_buffer_for(uint64_t offset,
                                                     uint64_t bytes,
                                                     uint64_t *inner_offset) {
    if (!g_model_map_ptr || offset > g_model_map_size ||
        bytes > g_model_map_size - offset) {
        return nil;
    }
    const uint64_t page = (uint64_t)getpagesize();
    const uint64_t page_offset = offset & ~(page - 1);
    const uint64_t leading = offset - page_offset;
    const uint64_t wrap_size = round_up_u64(leading + bytes, page);
    if (wrap_size > (uint64_t)[g_device maxBufferLength]) return nil;
    if (!g_model_temp_buffers) {
        g_model_temp_buffers = [[NSMutableDictionary alloc] init];
    }
    NSString *key = [NSString stringWithFormat:@"%llu:%llu",
                     (unsigned long long)page_offset,
                     (unsigned long long)wrap_size];
    id<MTLBuffer> cached = [g_model_temp_buffers objectForKey:key];
    if (cached) {
        if (inner_offset) *inner_offset = leading;
        return cached;
    }
    id<MTLBuffer> b = [g_device newBufferWithBytesNoCopy:(void *)((const uint8_t *)g_model_map_ptr + page_offset)
                                                  length:(NSUInteger)wrap_size
                                                 options:MTLResourceStorageModeShared
                                             deallocator:nil];
    if (b) [g_model_temp_buffers setObject:b forKey:key];
    if (inner_offset) *inner_offset = leading;
    return b;
}

const char *qw3_metal_device_name(void) {
    return g_device_name[0] ? g_device_name : "unknown Metal device";
}

int qw3_metal_begin_commands(void) {
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (g_batch_cb) return 0;
    g_batch_concurrent = 0;
    g_batch_separate_encoders = 0;
    if (getenv("QW3_METAL_RETAINED_COMMAND_BUFFERS") == NULL) {
        g_batch_cb = [g_queue commandBufferWithUnretainedReferences];
    } else {
        g_batch_cb = [g_queue commandBuffer];
    }
    return g_batch_cb != nil;
}

int qw3_metal_begin_dense_layer_commands(void) {
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (g_batch_cb) return 0;
    const char *conc_env = getenv("QW3_METAL_DENSE_PREFILL_CONCURRENT");
    const int use_conc = conc_env && strcmp(conc_env, "1") == 0;
    const char *single_env = getenv("QW3_METAL_DENSE_PREFILL_SINGLE_ENCODER");
    const int use_single = !single_env || strcmp(single_env, "0") != 0;
    g_batch_concurrent = use_conc ? 1 : 0;
    g_batch_separate_encoders = (use_conc || use_single) ? 0 : 1;
    g_batch_cb = [g_queue commandBuffer];
    if (!g_batch_cb) {
        g_batch_concurrent = 0;
        g_batch_separate_encoders = 0;
    }
    return g_batch_cb != nil;
}

int qw3_metal_begin_commands_concurrent(void) {
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (g_batch_cb) return 0;
    g_batch_concurrent = 1;
    g_batch_separate_encoders = 0;
    if (getenv("QW3_METAL_RETAINED_COMMAND_BUFFERS") == NULL) {
        g_batch_cb = [g_queue commandBufferWithUnretainedReferences];
    } else {
        g_batch_cb = [g_queue commandBuffer];
    }
    if (!g_batch_cb) g_batch_concurrent = 0;
    return g_batch_cb != nil;
}

int qw3_metal_batch_barrier(void) {
    if (!g_batch_cb || !g_batch_concurrent) return 1;
    if (!g_batch_enc) return 1;
    [g_batch_enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    return 1;
}

int qw3_metal_flush_commands(void) {
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!g_batch_cb) return 0;
    qw3_metal_close_batch_encoder();
    id<MTLCommandBuffer> cb = g_batch_cb;
    g_batch_cb = nil;
    [cb commit];
    [g_pending_cbs addObject:cb];
    if (!g_batch_separate_encoders &&
        getenv("QW3_METAL_RETAINED_COMMAND_BUFFERS") == NULL) {
        g_batch_cb = [g_queue commandBufferWithUnretainedReferences];
    } else {
        g_batch_cb = [g_queue commandBuffer];
    }
    if (!g_batch_cb) {
        (void)qw3_metal_wait_pending_command_buffers("command batch");
        g_batch_concurrent = 0;
        g_batch_separate_encoders = 0;
        return 0;
    }
    return 1;
}

int qw3_metal_commit_commands(void) {
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!g_batch_cb) return 1;
    qw3_metal_close_batch_encoder();
    id<MTLCommandBuffer> cb = g_batch_cb;
    g_batch_cb = nil;
    g_batch_concurrent = 0;
    g_batch_separate_encoders = 0;
    [cb commit];
    [g_pending_cbs addObject:cb];
    return 1;
}

int qw3_metal_end_commands(void) {
    if (!g_batch_cb) return 0;
    qw3_metal_close_batch_encoder();
    id<MTLCommandBuffer> cb = g_batch_cb;
    g_batch_cb = nil;
    g_batch_concurrent = 0;
    g_batch_separate_encoders = 0;
    return qw3_metal_finish_command_buffer(cb, 1, "command batch");
}

int qw3_metal_synchronize(void) {
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (g_batch_cb) return qw3_metal_end_commands();
    if ([g_pending_cbs count] != 0) {
        return qw3_metal_wait_pending_command_buffers("synchronize");
    }
    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    if (!cb) return 0;
    return qw3_metal_finish_command_buffer(cb, owned, "synchronize");
}

static uint64_t qw3_metal_session_align(uint64_t n) {
    const uint64_t align = 256;
    return (n + align - 1) & ~(align - 1);
}

static id<MTLBuffer> qw3_metal_new_private_buffer(uint64_t bytes) {
    if (!g_device || bytes == 0) return nil;
    return [g_device newBufferWithLength:(NSUInteger)qw3_metal_session_align(bytes)
                                 options:MTLResourceStorageModePrivate];
}

static NSArray<id<MTLBuffer>> *qw3_metal_new_private_buffer_layers(uint32_t n_layers,
                                                                    uint64_t bytes) {
    if (!g_device || n_layers == 0 || bytes == 0 ||
        bytes > (uint64_t)NSUIntegerMax) {
        return nil;
    }
    NSMutableArray<id<MTLBuffer>> *layers =
        [NSMutableArray arrayWithCapacity:n_layers];
    for (uint32_t i = 0; i < n_layers; i++) {
        id<MTLBuffer> b = qw3_metal_new_private_buffer(bytes);
        if (!b) return nil;
        [layers addObject:b];
    }
    return [layers copy];
}

static int qw3_metal_gqa_layer_buffers(QW3MetalSessionObj *obj,
                                       uint32_t layer_slot,
                                       uint64_t cache_layer_bytes,
                                       id<MTLBuffer> *k_buffer,
                                       id<MTLBuffer> *v_buffer,
                                       NSUInteger *offset) {
    if (!obj || layer_slot >= obj.metalFullLayers ||
        !k_buffer || !v_buffer || !offset) {
        return 0;
    }
    if (obj.gqaKLayers.count > 0 || obj.gqaVLayers.count > 0) {
        if (layer_slot >= obj.gqaKLayers.count ||
            layer_slot >= obj.gqaVLayers.count) {
            return 0;
        }
        id<MTLBuffer> kb = obj.gqaKLayers[layer_slot];
        id<MTLBuffer> vb = obj.gqaVLayers[layer_slot];
        if (!kb || !vb || kb.length < cache_layer_bytes ||
            vb.length < cache_layer_bytes) {
            return 0;
        }
        *k_buffer = kb;
        *v_buffer = vb;
        *offset = 0;
        return 1;
    }
    const uint64_t cache_offset = (uint64_t)layer_slot * cache_layer_bytes;
    if (!obj.gqaK || !obj.gqaV ||
        obj.gqaK.length < cache_offset + cache_layer_bytes ||
        obj.gqaV.length < cache_offset + cache_layer_bytes ||
        cache_offset > (uint64_t)NSUIntegerMax) {
        return 0;
    }
    *k_buffer = obj.gqaK;
    *v_buffer = obj.gqaV;
    *offset = (NSUInteger)cache_offset;
    return 1;
}

static id<MTLBuffer> qw3_metal_gqa_flash_tail_buffer(
        QW3MetalSessionObj *obj, uint32_t layer_slot) {
    if (!obj || !obj.gqaKvF16 ||
        layer_slot >= obj.gqaFlashTailLayers.count) {
        return nil;
    }
    return obj.gqaFlashTailLayers[layer_slot];
}

typedef struct {
    int32_t  ne01;
    int32_t  ne02;
    int32_t  ne03;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne11;
    int32_t  ne_12_2;
    int32_t  ne_12_3;
    int32_t  ns10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    int32_t  ns20;
    uint64_t nb21;
    uint64_t nb22;
    uint64_t nb23;
    int32_t  ne31;
    int32_t  ne32;
    int32_t  ne33;
    uint64_t nb31;
    uint64_t nb32;
    uint64_t nb33;
    int32_t  ne1;
    int32_t  ne2;
    int32_t  ne3;
    float    scale;
    float    max_bias;
    float    m0;
    float    m1;
    int32_t  n_head_log2;
    float    logit_softcap;
} qw3_metal_flash_attn_args;

typedef struct {
    int32_t  ne11;
    int32_t  ne_12_2;
    int32_t  ne_12_3;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    uint64_t nb21;
    uint64_t nb22;
    uint64_t nb23;
    int32_t  ne31;
    int32_t  ne32;
    int32_t  ne33;
    uint64_t nb31;
    uint64_t nb32;
    uint64_t nb33;
} qw3_metal_flash_attn_pad_args;

typedef struct {
    int32_t  ne01;
    int32_t  ne30;
    int32_t  ne31;
    int32_t  ne32;
    int32_t  ne33;
    uint64_t nb31;
    uint64_t nb32;
    uint64_t nb33;
} qw3_metal_flash_attn_blk_args;

static id<MTLComputePipelineState> qw3_metal_gqa_flash_pad_pipeline(void) {
    static int unavailable;
    if (g_gqa_flash_pad_pipeline) return g_gqa_flash_pad_pipeline;
    if (unavailable || !g_library) return nil;

    NSError *error = nil;
    id<MTLFunction> fn =
        [g_library newFunctionWithName:@"qw3_gqa_flash_pad_interleaved"];
    if (!fn) {
        unavailable = 1;
        return nil;
    }
    g_gqa_flash_pad_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_gqa_flash_pad_pipeline) {
        unavailable = 1;
        return nil;
    }
    return g_gqa_flash_pad_pipeline;
}

static id<MTLComputePipelineState> qw3_metal_gqa_flash_blk_pipeline(void) {
    static int unavailable;
    if (g_gqa_flash_blk_pipeline) return g_gqa_flash_blk_pipeline;
    if (unavailable || !g_library) return nil;

    const int32_t nqptg = 8;
    const int32_t ncpsg = 64;
    MTLFunctionConstantValues *constants = [[MTLFunctionConstantValues alloc] init];
    [constants setConstantValue:&nqptg type:MTLDataTypeInt atIndex:224];
    [constants setConstantValue:&ncpsg type:MTLDataTypeInt atIndex:225];

    NSError *error = nil;
    id<MTLFunction> fn =
        [g_library newFunctionWithName:@"kernel_flash_attn_ext_blk"
                        constantValues:constants
                                 error:&error];
    if (!fn) {
        unavailable = 1;
        return nil;
    }
    g_gqa_flash_blk_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_gqa_flash_blk_pipeline) {
        unavailable = 1;
        return nil;
    }
    return g_gqa_flash_blk_pipeline;
}

static id<MTLComputePipelineState> qw3_metal_gqa_flash_attn_pipeline(uint32_t kv_stride_elems,
                                                                      int has_kvpad,
                                                                      int bc_mask) {
    static uint32_t cached_kv_stride_elems;
    static int cached_has_kvpad;
    static int cached_bc_mask;
    static int unavailable;
    if (g_gqa_flash_attn_pipeline &&
        cached_kv_stride_elems == kv_stride_elems &&
        cached_has_kvpad == has_kvpad &&
        cached_bc_mask == bc_mask) {
        return g_gqa_flash_attn_pipeline;
    }
    if (g_gqa_flash_attn_pipeline) {
        g_gqa_flash_attn_pipeline = nil;
    }
    if (unavailable || !g_library || kv_stride_elems == 0) return nil;

    const bool has_mask = true;
    const bool has_sinks = false;
    const bool has_bias = false;
    const bool has_scap = false;
    const bool has_kvpad_bool = has_kvpad != 0;
    const bool partial = false;
    const bool bc_mask_bool = bc_mask != 0;
    const int32_t ns10 = (int32_t)kv_stride_elems;
    const int32_t ns20 = (int32_t)kv_stride_elems;
    const int32_t nsg = 4;

    MTLFunctionConstantValues *constants = [[MTLFunctionConstantValues alloc] init];
    [constants setConstantValue:&has_mask  type:MTLDataTypeBool atIndex:300];
    [constants setConstantValue:&has_sinks type:MTLDataTypeBool atIndex:301];
    [constants setConstantValue:&has_bias  type:MTLDataTypeBool atIndex:302];
    [constants setConstantValue:&has_scap  type:MTLDataTypeBool atIndex:303];
    [constants setConstantValue:&has_kvpad_bool type:MTLDataTypeBool atIndex:304];
    [constants setConstantValue:&partial type:MTLDataTypeBool atIndex:305];
    [constants setConstantValue:&bc_mask_bool   type:MTLDataTypeBool atIndex:310];
    [constants setConstantValue:&ns10 type:MTLDataTypeInt atIndex:320];
    [constants setConstantValue:&ns20 type:MTLDataTypeInt atIndex:321];
    [constants setConstantValue:&nsg  type:MTLDataTypeInt atIndex:322];

    NSError *error = nil;
    id<MTLFunction> fn =
        [g_library newFunctionWithName:@"qw3_kernel_flash_attn_ext_f16_dk256_dv256"
                        constantValues:constants
                                 error:&error];
    if (!fn) {
        unavailable = 1;
        fprintf(stderr, "qw3: Metal FlashAttention function not found: %s\n",
                error ? [[error localizedDescription] UTF8String] : "(unknown)");
        return nil;
    }

    g_gqa_flash_attn_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_gqa_flash_attn_pipeline) {
        unavailable = 1;
        fprintf(stderr, "qw3: Metal FlashAttention pipeline failed: %s\n",
                error ? [[error localizedDescription] UTF8String] : "(unknown)");
        return nil;
    }
    cached_kv_stride_elems = kv_stride_elems;
    cached_has_kvpad = has_kvpad;
    cached_bc_mask = bc_mask;
    return g_gqa_flash_attn_pipeline;
}

static id<MTLComputePipelineState>
qw3_metal_gqa_flash_group_pipeline(uint32_t kv_stride_elems, int has_kvpad) {
    const int pad_index = has_kvpad ? 1 : 0;
    if (!g_library || kv_stride_elems == 0) return nil;
    id<MTLComputePipelineState> cached =
        g_gqa_flash_group_pipelines[pad_index];
    if (cached &&
        g_gqa_flash_group_pipeline_strides[pad_index] == kv_stride_elems) {
        return cached;
    }
    g_gqa_flash_group_pipelines[pad_index] = nil;
    if (g_gqa_flash_group_pipeline_unavailable[pad_index]) return nil;

    const bool disabled = false;
    const bool has_kvpad_bool = has_kvpad != 0;
    const bool partial = true;
    const int32_t ns10 = (int32_t)kv_stride_elems;
    const int32_t ns20 = (int32_t)kv_stride_elems;
    const int32_t nsg = 4;
    MTLFunctionConstantValues *constants = [[MTLFunctionConstantValues alloc] init];
    [constants setConstantValue:&disabled type:MTLDataTypeBool atIndex:300];
    [constants setConstantValue:&disabled type:MTLDataTypeBool atIndex:301];
    [constants setConstantValue:&disabled type:MTLDataTypeBool atIndex:302];
    [constants setConstantValue:&disabled type:MTLDataTypeBool atIndex:303];
    [constants setConstantValue:&has_kvpad_bool type:MTLDataTypeBool atIndex:304];
    [constants setConstantValue:&partial type:MTLDataTypeBool atIndex:305];
    [constants setConstantValue:&disabled type:MTLDataTypeBool atIndex:310];
    [constants setConstantValue:&ns10 type:MTLDataTypeInt atIndex:320];
    [constants setConstantValue:&ns20 type:MTLDataTypeInt atIndex:321];
    [constants setConstantValue:&nsg type:MTLDataTypeInt atIndex:322];

    NSError *error = nil;
    id<MTLFunction> fn =
        [g_library newFunctionWithName:@"qw3_kernel_flash_attn_ext_f16_dk256_dv256"
                        constantValues:constants error:&error];
    if (!fn) {
        g_gqa_flash_group_pipeline_unavailable[pad_index] = 1;
        fprintf(stderr, "qw3: Metal grouped FlashAttention function unavailable: %s\n",
                error ? [[error localizedDescription] UTF8String] : "(unknown)");
        return nil;
    }
    id<MTLComputePipelineState> pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!pipeline) {
        g_gqa_flash_group_pipeline_unavailable[pad_index] = 1;
        fprintf(stderr, "qw3: Metal grouped FlashAttention pipeline failed: %s\n",
                error ? [[error localizedDescription] UTF8String] : "(unknown)");
        return nil;
    }
    g_gqa_flash_group_pipelines[pad_index] = pipeline;
    g_gqa_flash_group_pipeline_strides[pad_index] = kv_stride_elems;
    return pipeline;
}

static id<MTLComputePipelineState>
qw3_metal_gqa_flash_decode_pipeline(uint32_t kv_stride_elems,
                                    int has_kvpad, int32_t nsg, int32_t nwg) {
    const int pad_index = has_kvpad ? 1 : 0;
    const int nsg_index = nsg == 1 ? 0 : nsg == 2 ? 1 : nsg == 4 ? 2 : -1;
    const int nwg_index = nwg == 16 ? 0 : nwg == 32 ? 1 : -1;
    if (nsg_index < 0 || nwg_index < 0 || !g_library || kv_stride_elems == 0) {
        return nil;
    }
    id<MTLComputePipelineState> cached =
        g_gqa_flash_decode_pipelines[pad_index][nsg_index][nwg_index];
    if (cached &&
        g_gqa_flash_decode_pipeline_strides[pad_index][nsg_index][nwg_index] ==
            kv_stride_elems) {
        return cached;
    }
    g_gqa_flash_decode_pipelines[pad_index][nsg_index][nwg_index] = nil;
    if (g_gqa_flash_decode_pipeline_unavailable[pad_index][nsg_index][nwg_index]) return nil;

    const bool disabled = false;
    const bool has_kvpad_bool = has_kvpad != 0;
    const int32_t ns10 = (int32_t)kv_stride_elems;
    const int32_t ns20 = (int32_t)kv_stride_elems;
    MTLFunctionConstantValues *constants = [[MTLFunctionConstantValues alloc] init];
    [constants setConstantValue:&disabled type:MTLDataTypeBool atIndex:400];
    [constants setConstantValue:&disabled type:MTLDataTypeBool atIndex:401];
    [constants setConstantValue:&disabled type:MTLDataTypeBool atIndex:402];
    [constants setConstantValue:&disabled type:MTLDataTypeBool atIndex:403];
    [constants setConstantValue:&has_kvpad_bool type:MTLDataTypeBool atIndex:404];
    [constants setConstantValue:&ns10 type:MTLDataTypeInt atIndex:420];
    [constants setConstantValue:&ns20 type:MTLDataTypeInt atIndex:421];
    [constants setConstantValue:&nsg type:MTLDataTypeInt atIndex:422];
    [constants setConstantValue:&nwg type:MTLDataTypeInt atIndex:423];

    NSError *error = nil;
    id<MTLFunction> fn =
        [g_library newFunctionWithName:@"qw3_kernel_flash_attn_ext_vec_f16_dk256_dv256"
                        constantValues:constants error:&error];
    if (!fn) {
        g_gqa_flash_decode_pipeline_unavailable[pad_index][nsg_index][nwg_index] = 1;
        fprintf(stderr, "qw3: Metal decode FlashAttention function unavailable: %s\n",
                error ? [[error localizedDescription] UTF8String] : "(unknown)");
        return nil;
    }
    id<MTLComputePipelineState> pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!pipeline) {
        g_gqa_flash_decode_pipeline_unavailable[pad_index][nsg_index][nwg_index] = 1;
        fprintf(stderr, "qw3: Metal decode FlashAttention pipeline failed: %s\n",
                error ? [[error localizedDescription] UTF8String] : "(unknown)");
        return nil;
    }
    g_gqa_flash_decode_pipelines[pad_index][nsg_index][nwg_index] = pipeline;
    g_gqa_flash_decode_pipeline_strides[pad_index][nsg_index][nwg_index] = kv_stride_elems;
    return pipeline;
}

static id<MTLComputePipelineState>
qw3_metal_gqa_flash_decode_reduce_pipeline(int32_t nwg) {
    static uint8_t unavailable[2];
    const int nwg_index = nwg == 16 ? 0 : nwg == 32 ? 1 : -1;
    if (nwg_index < 0 || !g_library) return nil;
    if (g_gqa_flash_decode_reduce_pipelines[nwg_index])
        return g_gqa_flash_decode_reduce_pipelines[nwg_index];
    if (unavailable[nwg_index]) return nil;

    const int32_t dv = 256;
    MTLFunctionConstantValues *constants = [[MTLFunctionConstantValues alloc] init];
    [constants setConstantValue:&dv type:MTLDataTypeInt atIndex:500];
    [constants setConstantValue:&nwg type:MTLDataTypeInt atIndex:501];
    NSError *error = nil;
    id<MTLFunction> fn =
        [g_library newFunctionWithName:@"kernel_flash_attn_ext_vec_reduce"
                        constantValues:constants error:&error];
    if (!fn) {
        unavailable[nwg_index] = 1;
        return nil;
    }
    g_gqa_flash_decode_reduce_pipelines[nwg_index] =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_gqa_flash_decode_reduce_pipelines[nwg_index])
        unavailable[nwg_index] = 1;
    return g_gqa_flash_decode_reduce_pipelines[nwg_index];
}

static int qw3_metal_session_ensure_flash_attn_buffers(QW3MetalSessionObj *obj,
                                                        uint32_t pos0,
                                                        uint32_t n_tokens,
                                                        uint32_t n_keys,
                                                        uint32_t n_heads,
                                                        uint32_t n_kv_heads,
                                                        uint32_t head_dim) {
    if (!obj || !g_device || n_tokens == 0 || n_keys == 0 ||
        n_heads == 0 || n_kv_heads == 0 || head_dim == 0) {
        return 0;
    }
    const uint32_t ncpsg = 64u;
    const int has_kvpad = (n_keys % ncpsg) != 0u;
    const uint64_t out_bytes =
        (uint64_t)n_tokens * n_heads * head_dim * sizeof(float);
    const uint64_t mask_bytes =
        (uint64_t)n_tokens * n_keys * sizeof(uint16_t);
    const uint64_t block_bytes =
        (((uint64_t)n_tokens + 7ull) / 8ull) *
        (((uint64_t)n_keys + 63ull) / 64ull);
    const uint64_t kv_stride = (uint64_t)n_kv_heads * head_dim;
    const uint64_t pad_bytes = has_kvpad ?
        (uint64_t)ncpsg *
            (2ull * (uint64_t)n_kv_heads * kv_stride * sizeof(uint16_t) +
             (uint64_t)n_tokens * sizeof(uint16_t)) :
        1ull;
    if (out_bytes > (uint64_t)NSUIntegerMax ||
        mask_bytes > (uint64_t)NSUIntegerMax ||
        block_bytes > (uint64_t)NSUIntegerMax ||
        pad_bytes > (uint64_t)NSUIntegerMax) {
        return 0;
    }

    const int need_realloc =
        (!obj.flashAttnOut || obj.flashAttnOut.length < out_bytes) ||
        (!obj.flashAttnMask || obj.flashAttnMask.length < mask_bytes) ||
        (!obj.flashAttnBlock || obj.flashAttnBlock.length < block_bytes) ||
        (!obj.flashAttnPad || obj.flashAttnPad.length < pad_bytes);
    if (need_realloc && [g_pending_cbs count] != 0) {
        if (!qw3_metal_wait_pending_command_buffers("flash attn buffer grow")) return 0;
    }

    if (!obj.flashAttnOut || obj.flashAttnOut.length < out_bytes) {
        obj.flashAttnOut = qw3_metal_new_private_buffer(out_bytes);
        if (!obj.flashAttnOut) return 0;
    }
    int refresh = obj.flashAttnMaskPos0 != pos0 ||
        obj.flashAttnMaskTokens != n_tokens ||
        obj.flashAttnMaskKeys != n_keys;
    if (!obj.flashAttnMask || obj.flashAttnMask.length < mask_bytes) {
        obj.flashAttnMask =
            [g_device newBufferWithLength:(NSUInteger)qw3_metal_session_align(mask_bytes)
                                  options:MTLResourceStorageModeShared];
        if (!obj.flashAttnMask) return 0;
        refresh = 1;
    }
    if (!obj.flashAttnBlock || obj.flashAttnBlock.length < block_bytes) {
        obj.flashAttnBlock =
            [g_device newBufferWithLength:(NSUInteger)qw3_metal_session_align(block_bytes)
                                  options:MTLResourceStorageModeShared];
        if (!obj.flashAttnBlock) return 0;
        refresh = 1;
    }
    if (!obj.flashAttnPad || obj.flashAttnPad.length < pad_bytes) {
        obj.flashAttnPad = qw3_metal_new_private_buffer(pad_bytes);
        if (!obj.flashAttnPad) return 0;
    }
    if (!refresh) return 3;

    const char *gpu_mask_env = getenv("QW3_METAL_GQA_FLASH_GPU_MASK");
    const int gpu_mask =
        gpu_mask_env && gpu_mask_env[0] && strcmp(gpu_mask_env, "0") != 0;
    if (gpu_mask) {
        obj.flashAttnMaskPos0 = pos0;
        obj.flashAttnMaskTokens = n_tokens;
        obj.flashAttnMaskKeys = n_keys;
        return 2;
    }

    if (g_batch_cb && !qw3_metal_synchronize()) return 0;

    uint16_t *mask = (uint16_t *)obj.flashAttnMask.contents;
    if (!mask) return 0;
    const uint16_t neg_inf_half = 0xfbffu;
    for (uint32_t q = 0; q < n_tokens; q++) {
        uint16_t *row = mask + (uint64_t)q * n_keys;
        uint32_t allowed = pos0 + q + 1u;
        if (allowed > n_keys) allowed = n_keys;
        for (uint32_t k = 0; k < allowed; k++) row[k] = 0;
        for (uint32_t k = allowed; k < n_keys; k++) row[k] = neg_inf_half;
    }
    if (obj.flashAttnMask.storageMode == MTLStorageModeManaged) {
        [obj.flashAttnMask didModifyRange:NSMakeRange(0, (NSUInteger)mask_bytes)];
    }

    obj.flashAttnMaskPos0 = pos0;
    obj.flashAttnMaskTokens = n_tokens;
    obj.flashAttnMaskKeys = n_keys;
    return 1;
}

static id<MTLBuffer> qw3_metal_iq3s_kgrid_buffer(void) {
    if (!g_device) return nil;
    if (!g_iq3s_kgrid_buffer) {
        g_iq3s_kgrid_buffer = [g_device newBufferWithBytes:g_iq3s_kgrid
                                                    length:sizeof(g_iq3s_kgrid)
                                                   options:MTLResourceStorageModeShared];
    }
    return g_iq3s_kgrid_buffer;
}

static id<MTLBuffer> qw3_metal_iq3s_expanded_kgrid_buffer(void) {
    if (!g_device) return nil;
    if (!g_iq3s_expanded_kgrid_buffer) {
        uint8_t grid[512 * 4];
        for (uint32_t i = 0; i < 512; ++i) {
            const uint16_t packed = g_iq3s_kgrid[i];
            for (uint32_t j = 0; j < 4; ++j) {
                grid[4 * i + j] =
                    (uint8_t)(2 * ((packed >> (3 * j)) & 7) + 1);
            }
        }
        g_iq3s_expanded_kgrid_buffer =
            [g_device newBufferWithBytes:grid
                                   length:sizeof(grid)
                                  options:MTLResourceStorageModeShared];
    }
    return g_iq3s_expanded_kgrid_buffer;
}

static id<MTLBuffer> qw3_metal_iq3xxs_expanded_kgrid_buffer(void) {
    if (!g_device) return nil;
    if (!g_iq3xxs_expanded_kgrid_buffer) {
        __fp16 grid[256 * 4];
        for (uint32_t i = 0; i < 256; ++i) {
            const uint16_t packed = qw3_iq3xxs_kgrid[i];
            for (uint32_t j = 0; j < 4; ++j) {
                const uint32_t k = (packed >> (3 * j)) & 7u;
                grid[4 * i + j] = (__fp16)(float)((k << 3u) + 4u + (k == 7u ? 2u : 0u));
            }
        }
        g_iq3xxs_expanded_kgrid_buffer =
            [g_device newBufferWithBytes:grid
                                   length:sizeof(grid)
                                  options:MTLResourceStorageModeShared];
    }
    return g_iq3xxs_expanded_kgrid_buffer;
}

static int qw3_metal_dense_iq_buffers(id<MTLBuffer> *signs,
                                      id<MTLBuffer> *iq2xs,
                                      id<MTLBuffer> *iq2s,
                                      id<MTLBuffer> *iq3xxs) {
    if (!g_device) return 0;
    if (!g_iq_signs_buffer) {
        g_iq_signs_buffer = [g_device newBufferWithBytes:qw3_ksigns_iq2xs
                                                  length:sizeof(qw3_ksigns_iq2xs)
                                                 options:MTLResourceStorageModeShared];
    }
    if (!g_iq2xs_kgrid_buffer) {
        g_iq2xs_kgrid_buffer = [g_device newBufferWithBytes:qw3_iq2xs_kgrid
                                                     length:sizeof(qw3_iq2xs_kgrid)
                                                    options:MTLResourceStorageModeShared];
    }
    if (!g_iq1_grid_buffer)
        g_iq1_grid_buffer = [g_device newBufferWithBytes:qw3_iq1_grid length:sizeof(qw3_iq1_grid) options:MTLResourceStorageModeShared];
    if (!g_iq2xxs_kgrid_buffer) {
        g_iq2xxs_kgrid_buffer = [g_device newBufferWithBytes:qw3_iq2xxs_kgrid
                                                      length:sizeof(qw3_iq2xxs_kgrid)
                                                     options:MTLResourceStorageModeShared];
    }
    if (!g_iq2s_kgrid_buffer) {
        g_iq2s_kgrid_buffer = [g_device newBufferWithBytes:qw3_iq2s_kgrid
                                                    length:sizeof(qw3_iq2s_kgrid)
                                                   options:MTLResourceStorageModeShared];
    }
    if (!g_iq3xxs_kgrid_buffer) {
        g_iq3xxs_kgrid_buffer = [g_device newBufferWithBytes:qw3_iq3xxs_kgrid
                                                      length:sizeof(qw3_iq3xxs_kgrid)
                                                     options:MTLResourceStorageModeShared];
    }
    if (!g_iq_signs_buffer || !g_iq2xxs_kgrid_buffer || !g_iq2xs_kgrid_buffer ||
        !g_iq2s_kgrid_buffer || !g_iq3xxs_kgrid_buffer) return 0;
    if (signs) *signs = g_iq_signs_buffer;
    if (iq2xs) *iq2xs = g_iq2xs_kgrid_buffer;
    if (iq2s) *iq2s = g_iq2s_kgrid_buffer;
    if (iq3xxs) *iq3xxs = g_iq3xxs_kgrid_buffer;
    return 1;
}

@interface QW3MetalInklingObj : NSObject
@property (nonatomic, strong) id<MTLBuffer> vectors;
@property (nonatomic, strong) id<MTLBuffer> scratch;
@property (nonatomic, strong) id<MTLBuffer> routeIds;
@property (nonatomic, strong) id<MTLBuffer> routeCoefficients;
@property (nonatomic, strong) id<MTLBuffer> logits;
@property (nonatomic, strong) id<MTLCommandBuffer> command;
@property (nonatomic, strong) id<MTLComputeCommandEncoder> encoder;
@property (nonatomic, strong) id<MTLComputePipelineState> nvfp4;
@property (nonatomic, strong) id<MTLComputePipelineState> float16;
@property (nonatomic, strong) id<MTLComputePipelineState> q8;
@property (nonatomic, strong) id<MTLComputePipelineState> inklingQ8;
@property (nonatomic, strong) id<MTLComputePipelineState> inklingQ8Pair;
@property (nonatomic, strong) id<MTLComputePipelineState> inklingF32Small;
@property (nonatomic, strong) id<MTLComputePipelineState> inklingFloat16Small;
@property (nonatomic, strong) id<MTLComputePipelineState> inklingRmsnormPair;
@property (nonatomic, strong) id<MTLComputePipelineState> inklingControl;
@property (nonatomic, strong) id<MTLComputePipelineState> inklingControlFast;
@property (nonatomic, strong) id<MTLComputePipelineState> inklingMoeGateUpNvfp4;
@property (nonatomic, strong) id<MTLComputePipelineState> inklingMoeDownNvfp4;
@property (nonatomic, strong) NSDictionary<NSNumber *, id<MTLComputePipelineState>> *inklingMoeGateUpByType;
@property (nonatomic, strong) NSDictionary<NSNumber *, id<MTLComputePipelineState>> *inklingMoeDownByType;
@property (nonatomic, strong) id<MTLComputePipelineState> inklingMoeReduceConvAdd;
@property (nonatomic, strong) id<MTLComputePipelineState> inklingPostConvAdd;
@property (nonatomic, strong) id<MTLComputePipelineState> inklingMix4;
@property (nonatomic, strong) id<MTLComputePipelineState> inklingMix4Batch;
@property (nonatomic, strong) id<MTLComputePipelineState> inklingMixNorm;
@property (nonatomic, strong) id<MTLComputePipelineState> inklingMixNormBatch;
@property (nonatomic, strong) id<MTLComputePipelineState> inklingQ5KCap;
@property (nonatomic, strong) id<MTLComputePipelineState> expertActivation;
@property (nonatomic, strong) id<MTLComputePipelineState> expertReduce;
@property (nonatomic, strong) id<MTLComputePipelineState> attentionPrepare;
@property (nonatomic, strong) id<MTLComputePipelineState> attentionPrepareQ8;
@property (nonatomic, strong) id<MTLComputePipelineState> attentionPartition;
@property (nonatomic, strong) id<MTLComputePipelineState> attentionPartitionQ8;
@property (nonatomic, strong) id<MTLComputePipelineState> attentionMerge;
@property (nonatomic, strong) id<MTLComputePipelineState> postConv;
@property (nonatomic, strong) id<MTLComputePipelineState> embed;
@property (nonatomic, strong) id<MTLComputePipelineState> vectorOp;
@property (nonatomic, strong) id<MTLComputePipelineState> mix;
@property (nonatomic, strong) id<MTLComputePipelineState> route;
@property (nonatomic, strong) id<MTLComputePipelineState> logitCap;
@property (nonatomic, strong) NSArray<id<MTLBuffer>> *kv;
@property (nonatomic, strong) NSArray<id<MTLBuffer>> *history;
@property (nonatomic, strong) id<MTLBuffer> attentionPartial;
@property (nonatomic, strong) id<MTLComputePipelineState> embedBatch;
@property (nonatomic, strong) id<MTLComputePipelineState> mixBatch;
@property (nonatomic, strong) id<MTLComputePipelineState> routeBatch;
@property (nonatomic, strong) id<MTLComputePipelineState> postConvBatch;
@property (nonatomic, strong) id<MTLComputePipelineState> postConvAddBatch;
@property (nonatomic, strong) id<MTLComputePipelineState> moeReduceConvAddBatch;
@property (nonatomic, strong) id<MTLComputePipelineState> attentionPrepareQBatch;
@property (nonatomic, strong) id<MTLComputePipelineState> attentionPrepareKVBatch;
@property (nonatomic, strong) id<MTLComputePipelineState> attentionBatchTiled;
@property (nonatomic, strong) id<MTLComputePipelineState> attentionBatchTiledQ8;
@property (nonatomic, strong) id<MTLComputePipelineState> attentionCommitBatch;
@property (nonatomic, strong) id<MTLComputePipelineState> attentionCommitBatchQ8;
@property (nonatomic, strong) id<MTLComputePipelineState> controlApplyBatch;
@property (nonatomic, strong) id<MTLComputePipelineState> expertActivationBatch;
@property (nonatomic, strong) id<MTLComputePipelineState> expertReduceBatch;
@property (nonatomic, strong) id<MTLComputePipelineState> rmsnormPairBatch;
@property (nonatomic, strong) id<MTLComputePipelineState> matmulNvfp4Mpp;
@property (nonatomic, strong) id<MTLComputePipelineState> matmulFloatMpp;
@property (nonatomic, strong) id<MTLComputePipelineState> matmulFloatMppS32;
@property (nonatomic, strong) id<MTLComputePipelineState> matmulFloatMppS16;
@property (nonatomic, strong) id<MTLComputePipelineState> matmulFloatMppS32N64;
@property (nonatomic, strong) id<MTLComputePipelineState> matmulFloatMppS16N64;
@property (nonatomic, strong) id<MTLComputePipelineState> moeMappedMpp;
@property (nonatomic, strong) id<MTLComputePipelineState> moeTopkMapN16;
@property (nonatomic, strong) id<MTLComputePipelineState> moeTopkMapN64;
@property (nonatomic, strong) id<MTLComputePipelineState> moeTopkMapHybrid;
@property (nonatomic, strong) id<MTLComputePipelineState> moeGatherXF16;
@property (nonatomic, strong) id<MTLComputePipelineState> moeMappedNvfp4N16;
@property (nonatomic, strong) id<MTLComputePipelineState> moeMappedNvfp4N32;
@property (nonatomic, strong) id<MTLComputePipelineState> moeMappedNvfp4N64;
@property (nonatomic, strong) id<MTLComputePipelineState> moeMappedNvfp4N128;
@property (nonatomic, strong) id<MTLComputePipelineState> moeGateUpNvfp4N16;
@property (nonatomic, strong) id<MTLComputePipelineState> moeGateUpNvfp4N32;
@property (nonatomic, strong) id<MTLComputePipelineState> moeGateUpNvfp4N64;
@property (nonatomic, strong) id<MTLComputePipelineState> moeGateUpNvfp4N128;
@property (nonatomic, strong) NSDictionary<NSNumber *, id<MTLComputePipelineState>> *moeMappedN16ByType;
@property (nonatomic, strong) NSDictionary<NSNumber *, id<MTLComputePipelineState>> *moeMappedN32ByType;
@property (nonatomic, strong) NSDictionary<NSNumber *, id<MTLComputePipelineState>> *moeMappedN64ByType;
@property (nonatomic, strong) NSDictionary<NSNumber *, id<MTLComputePipelineState>> *moeMappedN128ByType;
@property (nonatomic, strong) NSDictionary<NSNumber *, id<MTLComputePipelineState>> *moeGateUpN16ByType;
@property (nonatomic, strong) NSDictionary<NSNumber *, id<MTLComputePipelineState>> *moeGateUpN32ByType;
@property (nonatomic, strong) NSDictionary<NSNumber *, id<MTLComputePipelineState>> *moeGateUpN64ByType;
@property (nonatomic, strong) NSDictionary<NSNumber *, id<MTLComputePipelineState>> *moeGateUpN128ByType;
@property (nonatomic, assign) uint32_t batchMaxBlocksPerBucket;
@property (nonatomic, strong) id<MTLComputePipelineState> controlApplyBatchMpp;
@property (nonatomic, strong) id<MTLComputePipelineState> attentionBatchNax;
@property (nonatomic, strong) id<MTLComputePipelineState> attentionBatchNaxQ8;
@property (nonatomic, assign) BOOL kvQ8;
@property (nonatomic, assign) uint32_t batchCapacity;
@property (nonatomic, strong) id<MTLBuffer> batchVectors;
@property (nonatomic, strong) id<MTLBuffer> batchTokens;
@property (nonatomic, strong) id<MTLBuffer> batchAttnScratch;
@property (nonatomic, strong) id<MTLBuffer> batchMoeSlots;
@property (nonatomic, strong) id<MTLBuffer> batchMoeHidden;
@property (nonatomic, strong) id<MTLBuffer> batchRouterLogits;
@property (nonatomic, strong) id<MTLBuffer> batchRouterIds;
@property (nonatomic, strong) id<MTLBuffer> batchGateScales;
@property (nonatomic, strong) id<MTLBuffer> batchDownWeights;
@property (nonatomic, strong) id<MTLBuffer> batchExpertCounts;
@property (nonatomic, strong) id<MTLBuffer> batchPairIds;
@property (nonatomic, strong) id<MTLBuffer> batchBlockCount;
@property (nonatomic, strong) id<MTLBuffer> batchBlockIds;
@property (nonatomic, strong) id<MTLBuffer> batchDispatchGate;
@property (nonatomic, strong) id<MTLBuffer> batchDispatchDown;
@property (nonatomic, assign) BOOL batchActive;
@property (nonatomic, assign) BOOL concurrentActive;
@end
@implementation QW3MetalInklingObj
@end

enum {
    QW3_INK_GPU_VISITS = 48, QW3_INK_GPU_D = 2304, QW3_INK_GPU_HEADS = 24,
    QW3_INK_GPU_KV = 1024, QW3_INK_GPU_PART_ROWS = 128,
    QW3_INK_GPU_RANK = 64, QW3_INK_GPU_EXPERTS = 8, QW3_INK_GPU_FF = 1152,
    QW3_INK_GPU_VECTOR_BYTES = QW3_INK_GPU_D * sizeof(float),
    QW3_INK_GPU_SCRATCH_BYTES = QW3_INK_GPU_EXPERTS * (2 * QW3_INK_GPU_FF + QW3_INK_GPU_D) * sizeof(float),
    QW3_INK_GPU_KV_ROW_BYTES = 2 * QW3_INK_GPU_KV * sizeof(uint16_t),
    QW3_INK_GPU_KV_Q8_ROW_BYTES = 2176,
    QW3_INK_GPU_HISTORY_BYTES = 3 * (2 * QW3_INK_GPU_KV + 2 * QW3_INK_GPU_D) * sizeof(float),
};

struct qw3_metal_inkling_session {
    void *obj;
    uint32_t capacities[QW3_INK_GPU_VISITS];
};

qw3_metal_inkling_session *qw3_metal_inkling_session_create(
        const uint32_t *visit_capacities, uint32_t visit_count) {
    if (!visit_capacities || visit_count != QW3_INK_GPU_VISITS) return NULL;
    @autoreleasepool {
        if (!qw3_metal_compile_kernels() ||
            !qw3_metal_dense_iq_buffers(NULL, NULL, NULL, NULL)) return NULL;
        QW3MetalInklingObj *obj = [QW3MetalInklingObj new];
        NSArray<NSString *> *kernels = @[@"qw3_matvec_nvfp4",
                                         @"qw3_matvec_float16",
                                         @"qw3_matvec_q8_0_fast",
                                         @"qw3_inkling_control_apply",
                                         @"qw3_inkling_expert_activation",
                                         @"qw3_inkling_expert_reduce",
                                         @"qw3_inkling_attention_prepare",
                                         @"qw3_inkling_attention_partition",
                                         @"qw3_inkling_attention_merge",
                                         @"qw3_inkling_post_conv",
                                         @"qw3_inkling_embed",
                                         @"qw3_inkling_vector_op",
                                         @"qw3_inkling_mix",
                                         @"qw3_inkling_route",
                                         @"qw3_inkling_logit_cap",
                                         @"qw3_inkling_embed_batch",
                                         @"qw3_inkling_mix_batch",
                                         @"qw3_inkling_route_batch",
                                         @"qw3_inkling_post_conv_batch",
                                         @"qw3_inkling_attention_prepare_q_batch",
                                         @"qw3_inkling_attention_prepare_kv_batch",
                                         @"qw3_inkling_attention_batch_tiled",
                                         @"qw3_inkling_control_apply_batch",
                                         @"qw3_inkling_expert_activation_batch",
                                         @"qw3_inkling_expert_reduce_batch",
                                         @"qw3_inkling_rmsnorm_pair_batch",
                                         @"qw3_inkling_attention_commit_batch",
                                         @"qw3_inkling_matvec_q8_0",
                                         @"qw3_inkling_matvec_f32_small",
                                         @"qw3_inkling_matvec_float16_small",
                                         @"qw3_inkling_rmsnorm_pair",
                                         @"qw3_inkling_control_apply_fast",
                                         @"qw3_inkling_moe_gate_up_situ_nvfp4",
                                         @"qw3_inkling_moe_down_nvfp4",
                                         @"qw3_inkling_moe_reduce_conv_add",
                                         @"qw3_inkling_post_conv_add",
                                         @"qw3_inkling_mix4",
                                         @"qw3_inkling_mix4_batch",
                                         @"qw3_inkling_matvec_q5_k_cap",
                                         @"qw3_inkling_matvec_q8_0_pair",
                                         @"qw3_inkling_mix_norm",
                                         @"qw3_inkling_mix_norm_batch",
                                         @"qw3_inkling_post_conv_add_batch",
                                         @"qw3_inkling_moe_reduce_conv_add_batch",
                                         @"qw3_inkling_attention_prepare_q8",
                                         @"qw3_inkling_attention_partition_q8",
                                         @"qw3_inkling_attention_batch_tiled_q8",
                                         @"qw3_inkling_attention_commit_batch_q8"];
        NSMutableArray<id<MTLComputePipelineState>> *pipelines = [NSMutableArray new];
        for (NSString *name in kernels) {
            NSError *error = nil;
            id<MTLFunction> fn = [g_library newFunctionWithName:name];
            id<MTLComputePipelineState> pipeline = fn ?
                [g_device newComputePipelineStateWithFunction:fn error:&error] : nil;
            if (!pipeline) {
                fprintf(stderr, "qw3: Metal Inkling projection %s unavailable: %s\n",
                        name.UTF8String, error ? error.localizedDescription.UTF8String : "missing kernel");
                return NULL;
            }
            [pipelines addObject:pipeline];
        }
        obj.nvfp4 = pipelines[0];
        obj.float16 = pipelines[1];
        obj.q8 = pipelines[2];
        obj.inklingControl = pipelines[3];
        obj.expertActivation = pipelines[4];
        obj.expertReduce = pipelines[5];
        obj.attentionPrepare = pipelines[6];
        obj.attentionPartition = pipelines[7];
        obj.attentionMerge = pipelines[8];
        obj.postConv = pipelines[9];
        obj.embed = pipelines[10];
        obj.vectorOp = pipelines[11];
        obj.mix = pipelines[12];
        obj.route = pipelines[13];
        obj.logitCap = pipelines[14];
        obj.embedBatch = pipelines[15];
        obj.mixBatch = pipelines[16];
        obj.routeBatch = pipelines[17];
        obj.postConvBatch = pipelines[18];
        obj.attentionPrepareQBatch = pipelines[19];
        obj.attentionPrepareKVBatch = pipelines[20];
        obj.attentionBatchTiled = pipelines[21];
        obj.controlApplyBatch = pipelines[22];
        obj.expertActivationBatch = pipelines[23];
        obj.expertReduceBatch = pipelines[24];
        obj.rmsnormPairBatch = pipelines[25];
        obj.attentionCommitBatch = pipelines[26];
        obj.inklingQ8 = pipelines[27];
        obj.inklingF32Small = pipelines[28];
        obj.inklingFloat16Small = pipelines[29];
        obj.inklingRmsnormPair = pipelines[30];
        obj.inklingControlFast = pipelines[31];
        obj.inklingMoeGateUpNvfp4 = pipelines[32];
        obj.inklingMoeDownNvfp4 = pipelines[33];
        obj.inklingMoeReduceConvAdd = pipelines[34];
        obj.inklingPostConvAdd = pipelines[35];
        obj.inklingMix4 = pipelines[36];
        obj.inklingMix4Batch = pipelines[37];
        obj.inklingQ5KCap = pipelines[38];
        obj.inklingQ8Pair = pipelines[39];
        obj.inklingMixNorm = pipelines[40];
        obj.inklingMixNormBatch = pipelines[41];
        obj.postConvAddBatch = pipelines[42];
        obj.moeReduceConvAddBatch = pipelines[43];
        obj.attentionPrepareQ8 = pipelines[44];
        obj.attentionPartitionQ8 = pipelines[45];
        obj.attentionBatchTiledQ8 = pipelines[46];
        obj.attentionCommitBatchQ8 = pipelines[47];
        {
            static const uint32_t kMoeTypes[] = {8, 11, 12, 13, 14, 17, 18, 20, 21, 22, 23};
            NSMutableDictionary<NSNumber *, id<MTLComputePipelineState>> *guMap = [NSMutableDictionary new];
            NSMutableDictionary<NSNumber *, id<MTLComputePipelineState>> *dnMap = [NSMutableDictionary new];
            for (size_t i = 0; i < sizeof(kMoeTypes) / sizeof(kMoeTypes[0]); i++) {
                const uint32_t t = kMoeTypes[i];
                NSError *error = nil;
                NSString *guName = [NSString stringWithFormat:@"qw3_inkling_moe_gate_up_situ_t%u", t];
                id<MTLFunction> guFn = [g_library newFunctionWithName:guName];
                if (guFn) {
                    id<MTLComputePipelineState> p = [g_device newComputePipelineStateWithFunction:guFn error:&error];
                    if (p) guMap[@(t)] = p;
                }
                NSString *dnName = [NSString stringWithFormat:@"qw3_inkling_moe_down_t%u", t];
                id<MTLFunction> dnFn = [g_library newFunctionWithName:dnName];
                if (dnFn) {
                    id<MTLComputePipelineState> p = [g_device newComputePipelineStateWithFunction:dnFn error:&error];
                    if (p) dnMap[@(t)] = p;
                }
            }
            obj.inklingMoeGateUpByType = guMap;
            obj.inklingMoeDownByType = dnMap;
        }
        if (g_metal4_tensor_api_enabled) {
            NSError *error = nil;
            id<MTLFunction> fn = [g_library newFunctionWithName:@"qw3_matmul_nvfp4_mpp_direct"];
            if (fn) obj.matmulNvfp4Mpp = [g_device newComputePipelineStateWithFunction:fn error:&error];
            fn = [g_library newFunctionWithName:@"qw3_matmul_float_mpp_direct"];
            if (fn) obj.matmulFloatMpp = [g_device newComputePipelineStateWithFunction:fn error:&error];
            fn = [g_library newFunctionWithName:@"qw3_matmul_float_mpp_s32"];
            if (fn) obj.matmulFloatMppS32 = [g_device newComputePipelineStateWithFunction:fn error:&error];
            fn = [g_library newFunctionWithName:@"qw3_matmul_float_mpp_s16"];
            if (fn) obj.matmulFloatMppS16 = [g_device newComputePipelineStateWithFunction:fn error:&error];
            fn = [g_library newFunctionWithName:@"qw3_matmul_float_mpp_s32_n64"];
            if (fn) obj.matmulFloatMppS32N64 = [g_device newComputePipelineStateWithFunction:fn error:&error];
            fn = [g_library newFunctionWithName:@"qw3_matmul_float_mpp_s16_n64"];
            if (fn) obj.matmulFloatMppS16N64 = [g_device newComputePipelineStateWithFunction:fn error:&error];
            fn = [g_library newFunctionWithName:@"qw3_inkling_moe_mapped_mpp"];
            if (fn) obj.moeMappedMpp = [g_device newComputePipelineStateWithFunction:fn error:&error];
            fn = [g_library newFunctionWithName:@"qw3_moe_topk_expert_map_n16"];
            if (fn) obj.moeTopkMapN16 = [g_device newComputePipelineStateWithFunction:fn error:&error];
            fn = [g_library newFunctionWithName:@"qw3_moe_topk_expert_map_n64"];
            if (fn) obj.moeTopkMapN64 = [g_device newComputePipelineStateWithFunction:fn error:&error];
            fn = [g_library newFunctionWithName:@"qw3_inkling_moe_topk_map_hybrid"];
            if (fn) obj.moeTopkMapHybrid = [g_device newComputePipelineStateWithFunction:fn error:&error];
            fn = [g_library newFunctionWithName:@"qw3_inkling_moe_gather_x_f16"];
            if (fn) obj.moeGatherXF16 = [g_device newComputePipelineStateWithFunction:fn error:&error];
            fn = [g_library newFunctionWithName:@"qw3_inkling_moe_mapped_nvfp4_n16"];
            if (fn) obj.moeMappedNvfp4N16 = [g_device newComputePipelineStateWithFunction:fn error:&error];
            fn = [g_library newFunctionWithName:@"qw3_inkling_moe_mapped_nvfp4_n32"];
            if (fn) obj.moeMappedNvfp4N32 = [g_device newComputePipelineStateWithFunction:fn error:&error];
            fn = [g_library newFunctionWithName:@"qw3_inkling_moe_mapped_nvfp4_n64"];
            if (fn) obj.moeMappedNvfp4N64 = [g_device newComputePipelineStateWithFunction:fn error:&error];
            fn = [g_library newFunctionWithName:@"qw3_inkling_moe_mapped_nvfp4_n128"];
            if (fn) obj.moeMappedNvfp4N128 = [g_device newComputePipelineStateWithFunction:fn error:&error];
            fn = [g_library newFunctionWithName:@"qw3_inkling_moe_gate_up_situ_nvfp4_n16"];
            if (fn) obj.moeGateUpNvfp4N16 = [g_device newComputePipelineStateWithFunction:fn error:&error];
            fn = [g_library newFunctionWithName:@"qw3_inkling_moe_gate_up_situ_nvfp4_n32"];
            if (fn) obj.moeGateUpNvfp4N32 = [g_device newComputePipelineStateWithFunction:fn error:&error];
            fn = [g_library newFunctionWithName:@"qw3_inkling_moe_gate_up_situ_nvfp4_n64"];
            if (fn) obj.moeGateUpNvfp4N64 = [g_device newComputePipelineStateWithFunction:fn error:&error];
            fn = [g_library newFunctionWithName:@"qw3_inkling_moe_gate_up_situ_nvfp4_n128"];
            if (fn) obj.moeGateUpNvfp4N128 = [g_device newComputePipelineStateWithFunction:fn error:&error];
            fn = [g_library newFunctionWithName:@"qw3_inkling_control_apply_batch_mpp"];
            if (fn) obj.controlApplyBatchMpp = [g_device newComputePipelineStateWithFunction:fn error:&error];
            fn = [g_library newFunctionWithName:@"qw3_inkling_attention_batch_nax"];
            if (fn) {
                obj.attentionBatchNax = [g_device newComputePipelineStateWithFunction:fn error:&error];
                if (!obj.attentionBatchNax && error) {
                    fprintf(stderr, "qw3: Metal Inkling NAX attention unavailable: %s\n",
                            error.localizedDescription.UTF8String);
                }
            }
            fn = [g_library newFunctionWithName:@"qw3_inkling_attention_batch_nax_q8"];
            if (fn) {
                obj.attentionBatchNaxQ8 = [g_device newComputePipelineStateWithFunction:fn error:&error];
                if (!obj.attentionBatchNaxQ8 && error) {
                    fprintf(stderr, "qw3: Metal Inkling NAX Q8 attention unavailable: %s\n",
                            error.localizedDescription.UTF8String);
                }
            }
            static const uint32_t kMoeTypes[] = {8, 11, 12, 13, 14, 17, 18, 20, 21, 22, 23};
            NSMutableDictionary<NSNumber *, id<MTLComputePipelineState>> *n16Map = [NSMutableDictionary new];
            NSMutableDictionary<NSNumber *, id<MTLComputePipelineState>> *n32Map = [NSMutableDictionary new];
            NSMutableDictionary<NSNumber *, id<MTLComputePipelineState>> *n64Map = [NSMutableDictionary new];
            NSMutableDictionary<NSNumber *, id<MTLComputePipelineState>> *n128Map = [NSMutableDictionary new];
            NSMutableDictionary<NSNumber *, id<MTLComputePipelineState>> *gu16Map = [NSMutableDictionary new];
            NSMutableDictionary<NSNumber *, id<MTLComputePipelineState>> *gu32Map = [NSMutableDictionary new];
            NSMutableDictionary<NSNumber *, id<MTLComputePipelineState>> *gu64Map = [NSMutableDictionary new];
            NSMutableDictionary<NSNumber *, id<MTLComputePipelineState>> *gu128Map = [NSMutableDictionary new];
            for (size_t i = 0; i < sizeof(kMoeTypes) / sizeof(kMoeTypes[0]); i++) {
                const uint32_t t = kMoeTypes[i];
                id<MTLFunction> f16 = [g_library newFunctionWithName:
                    [NSString stringWithFormat:@"qw3_inkling_moe_mapped_t%u_n16", t]];
                if (f16) {
                    id<MTLComputePipelineState> p = [g_device newComputePipelineStateWithFunction:f16 error:&error];
                    if (p) n16Map[@(t)] = p;
                }
                id<MTLFunction> f32 = [g_library newFunctionWithName:
                    [NSString stringWithFormat:@"qw3_inkling_moe_mapped_t%u_n32", t]];
                if (f32) {
                    id<MTLComputePipelineState> p = [g_device newComputePipelineStateWithFunction:f32 error:&error];
                    if (p) n32Map[@(t)] = p;
                }
                id<MTLFunction> f64 = [g_library newFunctionWithName:
                    [NSString stringWithFormat:@"qw3_inkling_moe_mapped_t%u_n64", t]];
                if (f64) {
                    id<MTLComputePipelineState> p = [g_device newComputePipelineStateWithFunction:f64 error:&error];
                    if (p) n64Map[@(t)] = p;
                }
                id<MTLFunction> f128 = [g_library newFunctionWithName:
                    [NSString stringWithFormat:@"qw3_inkling_moe_mapped_t%u_n128", t]];
                if (f128) {
                    id<MTLComputePipelineState> p = [g_device newComputePipelineStateWithFunction:f128 error:&error];
                    if (p) n128Map[@(t)] = p;
                }
                id<MTLFunction> g16 = [g_library newFunctionWithName:
                    [NSString stringWithFormat:@"qw3_inkling_moe_gate_up_situ_t%u_n16", t]];
                if (g16) {
                    id<MTLComputePipelineState> p = [g_device newComputePipelineStateWithFunction:g16 error:&error];
                    if (p) gu16Map[@(t)] = p;
                }
                id<MTLFunction> g32 = [g_library newFunctionWithName:
                    [NSString stringWithFormat:@"qw3_inkling_moe_gate_up_situ_t%u_n32", t]];
                if (g32) {
                    id<MTLComputePipelineState> p = [g_device newComputePipelineStateWithFunction:g32 error:&error];
                    if (p) gu32Map[@(t)] = p;
                }
                id<MTLFunction> g64 = [g_library newFunctionWithName:
                    [NSString stringWithFormat:@"qw3_inkling_moe_gate_up_situ_t%u_n64", t]];
                if (g64) {
                    id<MTLComputePipelineState> p = [g_device newComputePipelineStateWithFunction:g64 error:&error];
                    if (p) gu64Map[@(t)] = p;
                }
                id<MTLFunction> g128 = [g_library newFunctionWithName:
                    [NSString stringWithFormat:@"qw3_inkling_moe_gate_up_situ_t%u_n128", t]];
                if (g128) {
                    id<MTLComputePipelineState> p = [g_device newComputePipelineStateWithFunction:g128 error:&error];
                    if (p) gu128Map[@(t)] = p;
                }
            }
            obj.moeMappedN16ByType = n16Map;
            obj.moeMappedN32ByType = n32Map;
            obj.moeMappedN64ByType = n64Map;
            obj.moeMappedN128ByType = n128Map;
            obj.moeGateUpN16ByType = gu16Map;
            obj.moeGateUpN32ByType = gu32Map;
            obj.moeGateUpN64ByType = gu64Map;
            obj.moeGateUpN128ByType = gu128Map;
        }
        obj.vectors = qw3_metal_new_private_buffer(QW3_INKLING_VECTOR_SLOTS * QW3_INK_GPU_VECTOR_BYTES);
        obj.scratch = qw3_metal_new_private_buffer(QW3_INK_GPU_SCRATCH_BYTES);
        obj.routeCoefficients = qw3_metal_new_private_buffer(2 * QW3_INK_GPU_EXPERTS * sizeof(float));
        obj.routeIds = [g_device newBufferWithLength:QW3_INK_GPU_EXPERTS * sizeof(uint32_t)
                                            options:MTLResourceStorageModeShared];
        if (!obj.vectors || !obj.scratch || !obj.routeCoefficients || !obj.routeIds) return NULL;
        const char *kv_q8_env = getenv("QW3_METAL_KV_Q8_0");
        const BOOL use_kv_q8 = (kv_q8_env && strcmp(kv_q8_env, "0") != 0) ? YES : NO;
        obj.kvQ8 = use_kv_q8;
        const uint64_t kv_row_bytes = use_kv_q8 ? QW3_INK_GPU_KV_Q8_ROW_BYTES : QW3_INK_GPU_KV_ROW_BYTES;
        obj.history = qw3_metal_new_private_buffer_layers(visit_count, QW3_INK_GPU_HISTORY_BYTES);
        NSMutableArray<id<MTLBuffer>> *kv = [NSMutableArray arrayWithCapacity:visit_count];
        for (uint32_t i = 0; i < visit_count; i++) {
            id<MTLBuffer> cache = qw3_metal_new_private_buffer(
                (uint64_t)visit_capacities[i] * kv_row_bytes);
            if (!cache || !obj.history) {
                fprintf(stderr, "qw3: could not allocate Inkling Metal state for visit %u (%u KV rows)\n",
                        i, visit_capacities[i]);
                return NULL;
            }
            [kv addObject:cache];
        }
        obj.kv = kv;
        qw3_metal_inkling_session *work = calloc(1, sizeof(*work));
        if (work) {
            work->obj = (__bridge_retained void *)obj;
            memcpy(work->capacities, visit_capacities, sizeof(work->capacities));
        }
        return work;
    }
}

void qw3_metal_inkling_session_free(qw3_metal_inkling_session *work) {
    if (!work) return;
    qw3_metal_inkling_discard(work);
    CFBridgingRelease(work->obj);
    free(work);
}

static int qw3_metal_encode_projection(QW3MetalInklingObj *work,
        id<MTLComputeCommandEncoder> enc, const qw3_metal_projection *req,
        id<MTLBuffer> input, NSUInteger input_offset, id<MTLBuffer> output, NSUInteger output_offset) {
    id<MTLComputePipelineState> pipeline = nil;
    id<MTLBuffer> grid = nil;
    NSUInteger rows = 1, threads = 64;
    bool scratch = true;
    switch (req->type) {
    case 0:
        if (req->n_out <= 256u && (req->n_in & 3u) == 0u && work.inklingF32Small) {
            pipeline = work.inklingF32Small; rows = 1; threads = 128; scratch = false;
        } else {
            pipeline = g_matvec_f32_fast_pipeline; rows = 8; threads = 128;
        }
        break;
    case 1: case 30:
        if (req->n_out <= 256u && (req->n_in & 3u) == 0u && work.inklingFloat16Small) {
            pipeline = work.inklingFloat16Small; rows = 1; threads = 128; scratch = false;
        } else {
            pipeline = work.float16; rows = 4; threads = 128; scratch = false;
        }
        break;
    case 8:
        if ((req->n_in % 32u) == 0u && work.inklingQ8) {
            pipeline = work.inklingQ8; rows = 8; threads = 128; scratch = false;
        } else {
            pipeline = work.q8; rows = 8; threads = 128;
        }
        break;
    case 10: pipeline = g_matvec_q2_k_pipeline; break;
    case 11: pipeline = g_matvec_q3_k_pipeline; rows = 4; break;
    case 12: pipeline = g_matvec_q4_k_pipeline; break;
    case 13: pipeline = g_matvec_q5_k_pipeline; rows = 2; break;
    case 14: pipeline = g_matvec_q6_k_pipeline; rows = 4; break;
    case 16: pipeline = g_matvec_iq2_xxs_pipeline; grid = g_iq2xxs_kgrid_buffer; break;
    case 17: pipeline = g_matvec_iq2_xs_pipeline; grid = g_iq2xs_kgrid_buffer; break;
    case 18: pipeline = g_matvec_iq3_xxs_pipeline; grid = g_iq3xxs_kgrid_buffer; rows = 4; break;
    case 19: case 29:
        pipeline = g_matvec_iq1_pipeline; grid = g_iq1_grid_buffer;
        rows = g_iq1_decode_simdgroups; threads = rows * 32; scratch = false; break;
    case 20: pipeline = g_matvec_iq4_nl_pipeline; break;
    case 21: pipeline = g_matvec_iq3_s_pipeline; grid = qw3_metal_iq3s_kgrid_buffer(); rows = 8; break;
    case 22: pipeline = g_matvec_iq2_s_pipeline; grid = g_iq2s_kgrid_buffer; break;
    case 23: pipeline = g_matvec_iq4_xs_pipeline; rows = 4; break;
    case 40: pipeline = work.nvfp4; rows = 4; threads = 128; scratch = false; break;
    default:
        fprintf(stderr, "qw3: unsupported Inkling Metal projection type %u\n", req->type);
        return 0;
    }
    if (!pipeline) return 0;
    if (g_dense_iq2_vector && (req->type == 16 || req->type == 17 || req->type == 22)) rows = 4;
    const uint64_t bytes = (uint64_t)req->row_bytes * req->n_out;
    uint64_t model_offset = 0;
    id<MTLBuffer> weights = qw3_metal_model_view_for(req->tensor_offset, bytes, &model_offset);
    if (!weights) return 0;
    const uint32_t args[3] = { req->n_in, req->n_out, req->row_bytes };
    [enc setComputePipelineState:pipeline];
    [enc setBytes:args length:sizeof(args) atIndex:0];
    [enc setBuffer:weights offset:(NSUInteger)model_offset atIndex:1];
    [enc setBuffer:input offset:input_offset atIndex:2];
    [enc setBuffer:output offset:output_offset atIndex:3];
    if (grid) {
        [enc setBuffer:grid offset:0 atIndex:4];
        if (pipeline != g_matvec_iq1_pipeline) [enc setBuffer:g_iq_signs_buffer offset:0 atIndex:5];
    }
    if (pipeline == work.float16 || pipeline == work.inklingFloat16Small) {
        [enc setBytes:&req->type length:sizeof(req->type) atIndex:4];
    }
    if (scratch) [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake((req->n_out + rows - 1) / rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    return 1;
}

enum {
    INK_PROF_MIX_NORM = 0,
    INK_PROF_CONTROL,
    INK_PROF_ATTN_PROJ,
    INK_PROF_ATTN_CORE,
    INK_PROF_ATTN_OUT,
    INK_PROF_MOE_ROUTE,
    INK_PROF_MOE_GATE_NVFP4,
    INK_PROF_MOE_GATE_OTHER,
    INK_PROF_MOE_DOWN_NVFP4,
    INK_PROF_MOE_DOWN_OTHER,
    INK_PROF_MOE_REDUCE,
    INK_PROF_LOGITS,
    INK_PROF_COUNT
};
static int g_inkling_profile_decode = -1;
static double g_inkling_prof_ms[INK_PROF_COUNT];
static uint64_t g_inkling_prof_calls[INK_PROF_COUNT];
static uint64_t g_inkling_prof_tokens = 0;

static bool qw3_inkling_profile_enabled(void) {
    if (g_inkling_profile_decode < 0) {
        const char *e = getenv("QW3_INKLING_PROFILE_DECODE");
        g_inkling_profile_decode = (e && e[0] && strcmp(e, "0") != 0) ? 1 : 0;
    }
    return g_inkling_profile_decode != 0;
}

static void qw3_inkling_profile_flush(QW3MetalInklingObj *work, int bucket) {
    if (!qw3_inkling_profile_enabled()) return;
    id<MTLCommandBuffer> cb = work.command;
    if (!cb || !work.encoder) return;
    [work.encoder endEncoding];
    work.encoder = nil;
    work.command = nil;
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusCompleted) {
        double dt = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        if (dt > 0.0) g_inkling_prof_ms[bucket] += dt;
        g_inkling_prof_calls[bucket]++;
    }
}

static void qw3_inkling_barrier(QW3MetalInklingObj *work, id<MTLComputeCommandEncoder> enc) {
    if (work.concurrentActive) {
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
}

static id<MTLComputeCommandEncoder> qw3_metal_inkling_encoder(QW3MetalInklingObj *work) {
    if (!work.encoder) {
        if (!work.command) work.command = [g_queue commandBuffer];
        if (!work.batchActive && !qw3_inkling_profile_enabled()) {
            work.encoder = [work.command computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            work.concurrentActive = (work.encoder != nil);
        } else {
            work.encoder = [work.command computeCommandEncoder];
            work.concurrentActive = NO;
        }
    }
    return work.encoder;
}

static int qw3_metal_inkling_submit(QW3MetalInklingObj *work, const char *label) {
    id<MTLCommandBuffer> cb = work.command;
    if (!cb || !work.encoder) return 0;
    [work.encoder endEncoding];
    work.encoder = nil;
    work.command = nil;
    work.concurrentActive = NO;
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusCompleted) return 1;
    fprintf(stderr, "qw3: Metal Inkling %s failed: %s\n", label,
            cb.error.localizedDescription.UTF8String ?: "unknown error");
    return 0;
}

void qw3_metal_inkling_discard(qw3_metal_inkling_session *workspace) {
    if (!workspace) return;
    QW3MetalInklingObj *work = (__bridge QW3MetalInklingObj *)workspace->obj;
    [work.encoder endEncoding];
    work.encoder = nil;
    work.command = nil;
    work.batchActive = NO;
    work.concurrentActive = NO;
}

static int qw3_metal_bind_model_tensor(id<MTLComputeCommandEncoder> enc,
                                      NSUInteger index, uint64_t offset, uint64_t bytes) {
    uint64_t inner = 0;
    id<MTLBuffer> buffer = qw3_metal_model_view_for(offset, bytes, &inner);
    if (!buffer) return 0;
    [enc setBuffer:buffer offset:(NSUInteger)inner atIndex:index];
    return 1;
}

static NSUInteger qw3_inkling_vector(uint32_t slot) {
    return (NSUInteger)slot * QW3_INK_GPU_VECTOR_BYTES;
}

static void qw3_inkling_dispatch(id<MTLComputeCommandEncoder> enc, uint32_t n) {
    [enc dispatchThreadgroups:MTLSizeMake((n + 127) / 128, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

int qw3_metal_inkling_embed(qw3_metal_inkling_session *workspace,
                           const qw3_metal_projection *embedding, uint32_t token, uint32_t dst) {
    @autoreleasepool {
        QW3MetalInklingObj *work = (__bridge QW3MetalInklingObj *)workspace->obj;
        id<MTLComputeCommandEncoder> enc = qw3_metal_inkling_encoder(work);
        if (!enc) return 0;
        switch (embedding->type) {
        case 0: case 1: case 8: case 10: case 11: case 12: case 13: case 14: case 20: case 30: break;
        default:
            fprintf(stderr, "qw3: unsupported Inkling Metal embedding type %u\n", embedding->type);
            return 0;
        }
        const uint32_t args[2] = {embedding->n_in, embedding->type};
        const uint64_t offset = embedding->tensor_offset + (uint64_t)token * embedding->row_bytes;
        [enc setComputePipelineState:work.embed];
        [enc setBytes:args length:sizeof(args) atIndex:0];
        if (!qw3_metal_bind_model_tensor(enc, 1, offset, embedding->row_bytes)) return 0;
        [enc setBuffer:work.vectors offset:qw3_inkling_vector(dst) atIndex:2];
        qw3_inkling_dispatch(enc, embedding->n_in);
        qw3_inkling_barrier(work, enc);
        return 1;
    }
}

static void qw3_inkling_rms_args(id<MTLComputeCommandEncoder> enc) {
    const struct { uint32_t n; float eps; } args = {QW3_INK_GPU_D, 1.0e-6f};
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
}

int qw3_metal_inkling_norm(qw3_metal_inkling_session *workspace, uint32_t vector, uint64_t weights) {
    @autoreleasepool {
        QW3MetalInklingObj *work = (__bridge QW3MetalInklingObj *)workspace->obj;
        id<MTLComputeCommandEncoder> enc = qw3_metal_inkling_encoder(work);
        if (!enc) return 0;
        [enc setComputePipelineState:g_rmsnorm_weight_f32_pipeline];
        qw3_inkling_rms_args(enc);
        [enc setBuffer:work.vectors offset:qw3_inkling_vector(vector) atIndex:1];
        if (!qw3_metal_bind_model_tensor(enc, 2, weights, QW3_INK_GPU_VECTOR_BYTES)) return 0;
        [enc setBuffer:work.vectors offset:qw3_inkling_vector(vector) atIndex:3];
        qw3_inkling_dispatch(enc, 128);
        qw3_inkling_barrier(work, enc);
        return 1;
    }
}

int qw3_metal_inkling_vector_op(qw3_metal_inkling_session *workspace,
                               uint32_t dst, uint32_t src, uint32_t count, bool add) {
    if (!count) return 1;
    @autoreleasepool {
        QW3MetalInklingObj *work = (__bridge QW3MetalInklingObj *)workspace->obj;
        id<MTLComputeCommandEncoder> enc = qw3_metal_inkling_encoder(work);
        if (!enc) return 0;
        const uint32_t args[2] = {QW3_INK_GPU_D * count, add};
        [enc setComputePipelineState:work.vectorOp];
        [enc setBytes:args length:sizeof(args) atIndex:0];
        [enc setBuffer:work.vectors offset:qw3_inkling_vector(dst) atIndex:1];
        [enc setBuffer:work.vectors offset:qw3_inkling_vector(src) atIndex:2];
        qw3_inkling_dispatch(enc, args[0]);
        qw3_inkling_barrier(work, enc);
        return 1;
    }
}

int qw3_metal_inkling_mix(qw3_metal_inkling_session *workspace,
                         uint32_t dst, uint32_t src, uint32_t history, uint32_t banks, uint64_t query) {
    @autoreleasepool {
        QW3MetalInklingObj *work = (__bridge QW3MetalInklingObj *)workspace->obj;
        id<MTLComputeCommandEncoder> enc = qw3_metal_inkling_encoder(work);
        if (!enc) return 0;
        [enc setComputePipelineState:work.mix];
        [enc setBytes:&banks length:sizeof(banks) atIndex:0];
        if (!qw3_metal_bind_model_tensor(enc, 1, query, QW3_INK_GPU_VECTOR_BYTES)) return 0;
        [enc setBuffer:work.vectors offset:qw3_inkling_vector(src) atIndex:2];
        [enc setBuffer:work.vectors offset:qw3_inkling_vector(history) atIndex:3];
        [enc setBuffer:work.vectors offset:qw3_inkling_vector(dst) atIndex:4];
        qw3_inkling_dispatch(enc, 128);
        qw3_inkling_barrier(work, enc);
        return 1;
    }
}

int qw3_metal_inkling_mix_norm(qw3_metal_inkling_session *workspace,
                               uint32_t dst, uint32_t src, uint32_t history, uint32_t banks,
                               uint64_t query, uint64_t norm_weights) {
    @autoreleasepool {
        QW3MetalInklingObj *work = (__bridge QW3MetalInklingObj *)workspace->obj;
        id<MTLComputeCommandEncoder> enc = qw3_metal_inkling_encoder(work);
        if (!enc) return 0;
        [enc setComputePipelineState:work.inklingMixNorm];
        [enc setBytes:&banks length:sizeof(banks) atIndex:0];
        if (!qw3_metal_bind_model_tensor(enc, 1, query, QW3_INK_GPU_VECTOR_BYTES) ||
            !qw3_metal_bind_model_tensor(enc, 2, norm_weights, QW3_INK_GPU_VECTOR_BYTES)) return 0;
        [enc setBuffer:work.vectors offset:qw3_inkling_vector(src) atIndex:3];
        [enc setBuffer:work.vectors offset:qw3_inkling_vector(history) atIndex:4];
        [enc setBuffer:work.vectors offset:qw3_inkling_vector(dst) atIndex:5];
        qw3_inkling_dispatch(enc, 128);
        qw3_inkling_barrier(work, enc);
        return 1;
    }
}

int qw3_metal_inkling_mix4(qw3_metal_inkling_session *workspace,
                           uint32_t dst_base, uint32_t src, uint32_t history, uint32_t banks,
                           uint64_t q_attn, uint64_t q_kv) {
    @autoreleasepool {
        QW3MetalInklingObj *work = (__bridge QW3MetalInklingObj *)workspace->obj;
        id<MTLComputeCommandEncoder> enc = qw3_metal_inkling_encoder(work);
        if (!enc) return 0;
        [enc setComputePipelineState:work.inklingMix4];
        [enc setBytes:&banks length:sizeof(banks) atIndex:0];
        if (!qw3_metal_bind_model_tensor(enc, 1, q_attn, 2 * QW3_INK_GPU_VECTOR_BYTES) ||
            !qw3_metal_bind_model_tensor(enc, 2, q_kv, 2 * QW3_INK_GPU_VECTOR_BYTES)) return 0;
        [enc setBuffer:work.vectors offset:qw3_inkling_vector(src) atIndex:3];
        [enc setBuffer:work.vectors offset:qw3_inkling_vector(history) atIndex:4];
        [enc setBuffer:work.vectors offset:qw3_inkling_vector(dst_base) atIndex:5];
        qw3_inkling_dispatch(enc, 128);
        qw3_inkling_barrier(work, enc);
        return 1;
    }
}

int qw3_metal_inkling_apply_control_from(qw3_metal_inkling_session *workspace,
                                         const qw3_metal_inkling_control *control,
                                         uint32_t src_state, uint32_t dst_state, uint32_t message) {
    @autoreleasepool {
        QW3MetalInklingObj *work = (__bridge QW3MetalInklingObj *)workspace->obj;
        id<MTLComputeCommandEncoder> enc = qw3_metal_inkling_encoder(work);
        if (!enc) return 0;
        const uint32_t width = QW3_INK_GPU_D;
        [enc setComputePipelineState:work.inklingRmsnormPair];
        [enc setBytes:&width length:sizeof(width) atIndex:0];
        [enc setBuffer:work.vectors offset:qw3_inkling_vector(src_state) atIndex:1];
        [enc setBuffer:work.vectors offset:qw3_inkling_vector(message) atIndex:2];
        [enc setBuffer:work.scratch offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        qw3_inkling_barrier(work, enc);

        const NSUInteger code_offset = 2 * QW3_INK_GPU_VECTOR_BYTES;
        const qw3_metal_projection down = {
            .tensor_offset = control->down_offset, .type = 0, .n_in = 2 * QW3_INK_GPU_D,
            .n_out = QW3_INK_GPU_RANK, .row_bytes = 2 * QW3_INK_GPU_VECTOR_BYTES
        };
        if (!qw3_metal_encode_projection(work, enc, &down, work.scratch, 0, work.scratch, code_offset))
            return 0;
        qw3_inkling_barrier(work, enc);
        [enc setComputePipelineState:work.inklingControlFast];
        const uint32_t shape[] = {QW3_INK_GPU_D, QW3_INK_GPU_RANK};
        [enc setBytes:shape length:sizeof(shape) atIndex:0];
        const uint64_t bytes = QW3_INK_GPU_D * QW3_INK_GPU_RANK * sizeof(float);
        if (!qw3_metal_bind_model_tensor(enc, 1, control->gain_offset, bytes) ||
            !qw3_metal_bind_model_tensor(enc, 2, control->forget_offset, bytes)) return 0;
        [enc setBuffer:work.scratch offset:code_offset atIndex:3];
        [enc setBuffer:work.vectors offset:qw3_inkling_vector(src_state) atIndex:4];
        [enc setBuffer:work.vectors offset:qw3_inkling_vector(message) atIndex:5];
        [enc setBuffer:work.vectors offset:qw3_inkling_vector(dst_state) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((QW3_INK_GPU_D + 15u) / 16u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        qw3_inkling_barrier(work, enc);
        qw3_inkling_profile_flush(work, INK_PROF_CONTROL);
        return 1;
    }
}

int qw3_metal_inkling_apply_control(qw3_metal_inkling_session *workspace,
                                   const qw3_metal_inkling_control *control,
                                   uint32_t state, uint32_t message) {
    return qw3_metal_inkling_apply_control_from(workspace, control, state, state, message);
}

static void qw3_inkling_bind_iq_tables_at(id<MTLComputeCommandEncoder> enc, uint32_t type,
                                          id<MTLBuffer> fallback, NSUInteger base_idx) {
    id<MTLBuffer> grid16 = fallback, signs = fallback, iq3s = fallback;
    if (type == 17u) {
        grid16 = g_iq2xs_kgrid_buffer ?: fallback;
        signs = g_iq_signs_buffer ?: fallback;
    } else if (type == 18u) {
        grid16 = g_iq3xxs_kgrid_buffer ?: fallback;
        signs = g_iq_signs_buffer ?: fallback;
    } else if (type == 22u) {
        grid16 = g_iq2s_kgrid_buffer ?: fallback;
    } else if (type == 21u) {
        iq3s = qw3_metal_iq3s_expanded_kgrid_buffer() ?: fallback;
    }
    [enc setBuffer:grid16 offset:0 atIndex:base_idx];
    [enc setBuffer:signs offset:0 atIndex:base_idx + 1];
    [enc setBuffer:iq3s offset:0 atIndex:base_idx + 2];
}

static int qw3_inkling_encode_route(QW3MetalInklingObj *work, id<MTLComputeCommandEncoder> enc,
                                    const qw3_metal_inkling_router *router, uint32_t src) {
    if (!qw3_metal_encode_projection(work, enc, &router->matrix,
            work.vectors, qw3_inkling_vector(src), work.scratch, 0)) return 0;
    qw3_inkling_barrier(work, enc);
    [enc setComputePipelineState:work.route];
    [enc setBuffer:work.scratch offset:0 atIndex:1];
    const uint64_t optional[] = {router->bias, router->gate_scale, router->down_scale};
    uint32_t flags = 0;
    for (uint32_t i = 0; i < 3; i++) {
        if (optional[i]) {
            if (!qw3_metal_bind_model_tensor(enc, i + 2, optional[i], 128 * sizeof(float)))
                return 0;
            flags |= 1u << i;
        } else {
            [enc setBuffer:work.scratch offset:0 atIndex:i + 2];
        }
    }
    const struct { float scale; uint32_t flags; } args = {router->scale, flags};
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:work.routeIds offset:0 atIndex:5];
    [enc setBuffer:work.routeCoefficients offset:0 atIndex:6];
    qw3_inkling_dispatch(enc, 128);
    qw3_inkling_barrier(work, enc);
    return 1;
}

int qw3_metal_inkling_route(qw3_metal_inkling_session *workspace,
                           const qw3_metal_inkling_router *router, uint32_t src, uint32_t ids[8]) {
    @autoreleasepool {
        QW3MetalInklingObj *work = (__bridge QW3MetalInklingObj *)workspace->obj;
        id<MTLComputeCommandEncoder> enc = qw3_metal_inkling_encoder(work);
        if (!enc || !qw3_inkling_encode_route(work, enc, router, src)) return 0;
        if (!qw3_metal_inkling_submit(work, "router")) return 0;
        memcpy(ids, work.routeIds.contents, QW3_INK_GPU_EXPERTS * sizeof(*ids));
        return 1;
    }
}

int qw3_metal_inkling_ffn(qw3_metal_inkling_session *workspace,
                          const qw3_metal_inkling_router *router,
                          const qw3_metal_inkling_moe_weights *moe,
                          uint32_t src, uint32_t cur_dst,
                          float beta, float limit,
                          uint32_t visit, uint32_t pos,
                          uint64_t post_conv) {
    if (!workspace || !router || !moe || visit >= QW3_INK_GPU_VISITS) return 0;
    @autoreleasepool {
        QW3MetalInklingObj *work = (__bridge QW3MetalInklingObj *)workspace->obj;
        id<MTLComputeCommandEncoder> enc = qw3_metal_inkling_encoder(work);
        if (!enc) return 0;
        // 1. Router projection + parallel top-8 selection entirely on GPU (zero CPU sync!)
        qw3_inkling_profile_flush(work, INK_PROF_MIX_NORM);
        enc = qw3_metal_inkling_encoder(work);
        if (!enc || !qw3_inkling_encode_route(work, enc, router, src)) return 0;
        qw3_inkling_profile_flush(work, INK_PROF_MOE_ROUTE);
        enc = qw3_metal_inkling_encoder(work);
        if (!enc) return 0;

        // 2. GPU-indexed fused gate_up + SiTU -> work.scratch[0 .. 8*1152)
        const uint32_t n_ff = QW3_INK_GPU_FF;
        const NSUInteger down_start = (NSUInteger)QW3_INK_GPU_EXPERTS * n_ff * sizeof(float);
        const uint64_t gate_total = (uint64_t)moe->gate_up_expert_bytes * 128ull;
        uint64_t gate_inner = 0;
        id<MTLBuffer> gate_w = qw3_metal_model_view_for(moe->gate_up.tensor_offset, gate_total, &gate_inner);
        if (!gate_w) return 0;
        const struct {
            uint32_t n_in, n_out, row_bytes, expert_bytes;
            float beta, limit;
        } gate_args = {
            moe->gate_up.n_in, n_ff, moe->gate_up.row_bytes, moe->gate_up_expert_bytes, beta, limit
        };
        if (moe->gate_up.type == 40u) {
            [enc setComputePipelineState:work.inklingMoeGateUpNvfp4];
            [enc setBytes:&gate_args length:sizeof(gate_args) atIndex:0];
            [enc setBuffer:gate_w offset:(NSUInteger)gate_inner atIndex:1];
            [enc setBuffer:work.vectors offset:qw3_inkling_vector(src) atIndex:2];
            [enc setBuffer:work.routeIds offset:0 atIndex:3];
            [enc setBuffer:work.routeCoefficients offset:0 atIndex:4];
            [enc setBuffer:work.scratch offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((n_ff + 3u) / 4u, QW3_INK_GPU_EXPERTS, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            id<MTLComputePipelineState> p = work.inklingMoeGateUpByType[@(moe->gate_up.type)];
            if (!p) return 0;
            [enc setComputePipelineState:p];
            [enc setBytes:&gate_args length:sizeof(gate_args) atIndex:0];
            [enc setBuffer:gate_w offset:(NSUInteger)gate_inner atIndex:1];
            [enc setBuffer:work.vectors offset:qw3_inkling_vector(src) atIndex:2];
            [enc setBuffer:work.routeIds offset:0 atIndex:3];
            [enc setBuffer:work.routeCoefficients offset:0 atIndex:4];
            [enc setBuffer:work.scratch offset:0 atIndex:5];
            qw3_inkling_bind_iq_tables_at(enc, moe->gate_up.type, work.routeIds, 6);
            [enc dispatchThreadgroups:MTLSizeMake((n_ff + 3u) / 4u, QW3_INK_GPU_EXPERTS, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        qw3_inkling_barrier(work, enc);
        qw3_inkling_profile_flush(work, moe->gate_up.type == 40u ? INK_PROF_MOE_GATE_NVFP4 : INK_PROF_MOE_GATE_OTHER);
        enc = qw3_metal_inkling_encoder(work);
        if (!enc) return 0;

        // 3. GPU-indexed down projection -> work.scratch[down_start .. down_start + 8*2304)
        const uint64_t down_total = (uint64_t)moe->down_expert_bytes * 128ull;
        uint64_t down_inner = 0;
        id<MTLBuffer> down_w = qw3_metal_model_view_for(moe->down.tensor_offset, down_total, &down_inner);
        if (!down_w) return 0;
        const struct {
            uint32_t n_in, n_out, row_bytes, expert_bytes;
            float beta, limit;
        } down_args = {
            moe->down.n_in, moe->down.n_out, moe->down.row_bytes, moe->down_expert_bytes, 0.0f, 0.0f
        };
        if (moe->down.type == 40u) {
            [enc setComputePipelineState:work.inklingMoeDownNvfp4];
            [enc setBytes:&down_args length:sizeof(down_args) atIndex:0];
            [enc setBuffer:down_w offset:(NSUInteger)down_inner atIndex:1];
            [enc setBuffer:work.scratch offset:0 atIndex:2];
            [enc setBuffer:work.routeIds offset:0 atIndex:3];
            [enc setBuffer:work.scratch offset:down_start atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((QW3_INK_GPU_D + 7u) / 8u, QW3_INK_GPU_EXPERTS, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            id<MTLComputePipelineState> p = work.inklingMoeDownByType[@(moe->down.type)];
            if (!p) return 0;
            [enc setComputePipelineState:p];
            [enc setBytes:&down_args length:sizeof(down_args) atIndex:0];
            [enc setBuffer:down_w offset:(NSUInteger)down_inner atIndex:1];
            [enc setBuffer:work.scratch offset:0 atIndex:2];
            [enc setBuffer:work.routeIds offset:0 atIndex:3];
            [enc setBuffer:work.scratch offset:down_start atIndex:4];
            qw3_inkling_bind_iq_tables_at(enc, moe->down.type, work.routeIds, 5);
            [enc dispatchThreadgroups:MTLSizeMake((QW3_INK_GPU_D + 7u) / 8u, QW3_INK_GPU_EXPERTS, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        qw3_inkling_barrier(work, enc);
        qw3_inkling_profile_flush(work, moe->down.type == 40u ? INK_PROF_MOE_DOWN_NVFP4 : INK_PROF_MOE_DOWN_OTHER);
        enc = qw3_metal_inkling_encoder(work);
        if (!enc) return 0;

        // 4. Fused top-8 reduce + post-FFN short conv + residual add into cur_dst
        const uint32_t rargs[4] = {QW3_INK_GPU_D, pos, 2 * QW3_INK_GPU_KV + QW3_INK_GPU_D, 0};
        [enc setComputePipelineState:work.inklingMoeReduceConvAdd];
        [enc setBytes:rargs length:sizeof(rargs) atIndex:0];
        [enc setBuffer:work.routeCoefficients offset:QW3_INK_GPU_EXPERTS * sizeof(float) atIndex:1];
        [enc setBuffer:work.scratch offset:down_start atIndex:2];
        if (!qw3_metal_bind_model_tensor(enc, 3, post_conv, 4 * QW3_INK_GPU_VECTOR_BYTES)) return 0;
        [enc setBuffer:work.history[visit] offset:0 atIndex:4];
        [enc setBuffer:work.vectors offset:qw3_inkling_vector(cur_dst) atIndex:5];
        qw3_inkling_dispatch(enc, QW3_INK_GPU_D);
        qw3_inkling_barrier(work, enc);
        qw3_inkling_profile_flush(work, INK_PROF_MOE_REDUCE);
        return 1;
    }
}

static int qw3_inkling_post_conv(QW3MetalInklingObj *work, id<MTLComputeCommandEncoder> enc,
        uint32_t dst, uint32_t visit, uint32_t pos, uint32_t channel, uint64_t weights) {
    [enc setComputePipelineState:work.postConv];
    const uint32_t args[4] = {QW3_INK_GPU_D, pos, channel, 0};
    [enc setBytes:args length:sizeof(args) atIndex:0];
    [enc setBuffer:work.vectors offset:qw3_inkling_vector(dst) atIndex:1];
    if (!qw3_metal_bind_model_tensor(enc, 2, weights, 4 * QW3_INK_GPU_VECTOR_BYTES)) return 0;
    [enc setBuffer:work.history[visit] offset:0 atIndex:3];
    qw3_inkling_dispatch(enc, QW3_INK_GPU_D);
    return 1;
}

int qw3_metal_inkling_experts(qw3_metal_inkling_session *workspace,
                             const qw3_metal_inkling_expert experts[8], uint32_t src, uint32_t dst,
                             float beta, float limit, uint32_t visit, uint32_t pos,
                             uint64_t post_conv) {
    @autoreleasepool {
        QW3MetalInklingObj *work = (__bridge QW3MetalInklingObj *)workspace->obj;
        id<MTLComputeCommandEncoder> enc = qw3_metal_inkling_encoder(work);
        if (!enc) return 0;
        const uint32_t count = QW3_INK_GPU_EXPERTS, width = QW3_INK_GPU_FF;
        const NSUInteger up_stride = 2 * width * sizeof(float), down_stride = QW3_INK_GPU_VECTOR_BYTES;
        const NSUInteger down_start = count * up_stride;
        for (uint32_t i = 0; i < count; i++) {
            if (!qw3_metal_encode_projection(work, enc, &experts[i].gate_up, work.vectors,
                    qw3_inkling_vector(src), work.scratch, i * up_stride)) return 0;
        }
        const uint32_t activation_shape[2] = {width, 2 * width};
        const float limits[2] = {beta, limit};
        [enc setComputePipelineState:work.expertActivation];
        [enc setBytes:activation_shape length:sizeof(activation_shape) atIndex:0];
        [enc setBytes:limits length:sizeof(limits) atIndex:1];
        [enc setBuffer:work.routeCoefficients offset:0 atIndex:2];
        [enc setBuffer:work.scratch offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((width + 127) / 128, count, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        for (uint32_t i = 0; i < count; i++) {
            if (!qw3_metal_encode_projection(work, enc, &experts[i].down, work.scratch,
                    i * up_stride, work.scratch, down_start + i * down_stride)) return 0;
        }
        const uint32_t reduce_shape[4] = {QW3_INK_GPU_D, QW3_INK_GPU_D, count, 0};
        [enc setComputePipelineState:work.expertReduce];
        [enc setBytes:reduce_shape length:sizeof(reduce_shape) atIndex:0];
        [enc setBuffer:work.routeCoefficients offset:count * sizeof(float) atIndex:1];
        [enc setBuffer:work.scratch offset:down_start atIndex:2];
        [enc setBuffer:work.vectors offset:qw3_inkling_vector(dst) atIndex:3];
        qw3_inkling_dispatch(enc, QW3_INK_GPU_D);
        return qw3_inkling_post_conv(work, enc, dst, visit, pos, 2 * QW3_INK_GPU_KV + QW3_INK_GPU_D,
                                     post_conv);
    }
}

static int qw3_inkling_encode_logits_cap(QW3MetalInklingObj *work, id<MTLComputeCommandEncoder> enc,
        const qw3_metal_projection *output, id<MTLBuffer> input, NSUInteger input_offset,
        float cap, id<MTLBuffer> out_buf) {
    if (output->type == 13u && (output->n_in % 256u) == 0u && work.inklingQ5KCap) {
        const uint64_t wbytes = (uint64_t)output->row_bytes * output->n_out;
        uint64_t model_offset = 0;
        id<MTLBuffer> weights = qw3_metal_model_view_for(output->tensor_offset, wbytes, &model_offset);
        if (!weights) return 0;
        const struct { uint32_t n_in, n_out, row_bytes; float cap; } args = {
            output->n_in, output->n_out, output->row_bytes, cap
        };
        [enc setComputePipelineState:work.inklingQ5KCap];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:weights offset:(NSUInteger)model_offset atIndex:1];
        [enc setBuffer:input offset:input_offset atIndex:2];
        [enc setBuffer:out_buf offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((output->n_out + 1u) / 2u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        return 1;
    }
    if (!qw3_metal_encode_projection(work, enc, output, input, input_offset, out_buf, 0)) return 0;
    qw3_inkling_barrier(work, enc);
    [enc setComputePipelineState:work.logitCap];
    const struct { uint32_t n; float cap; } args = {output->n_out, cap};
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:out_buf offset:0 atIndex:1];
    qw3_inkling_dispatch(enc, output->n_out);
    return 1;
}

int qw3_metal_inkling_logits(qw3_metal_inkling_session *workspace,
                            const qw3_metal_projection *output, uint32_t src, float cap, float *logits) {
    @autoreleasepool {
        QW3MetalInklingObj *work = (__bridge QW3MetalInklingObj *)workspace->obj;
        const NSUInteger bytes = output->n_out * sizeof(float);
        if (work.logits.length < bytes) {
            work.logits = [g_device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        }
        id<MTLComputeCommandEncoder> enc = qw3_metal_inkling_encoder(work);
        if (!enc || !work.logits) return 0;
        qw3_inkling_profile_flush(work, INK_PROF_MIX_NORM);
        enc = qw3_metal_inkling_encoder(work);
        if (!enc || !qw3_inkling_encode_logits_cap(work, enc, output,
                work.vectors, qw3_inkling_vector(src), cap, work.logits)) return 0;
        if (qw3_inkling_profile_enabled()) {
            qw3_inkling_profile_flush(work, INK_PROF_LOGITS);
            g_inkling_prof_tokens++;
            if (g_inkling_prof_tokens == 10 || g_inkling_prof_tokens == 30) {
                static const char *names[INK_PROF_COUNT] = {
                    "mix_norm", "control", "attn_proj", "attn_core", "attn_out",
                    "moe_route", "moe_gate_nvfp4", "moe_gate_other",
                    "moe_down_nvfp4", "moe_down_other", "moe_reduce", "logits"
                };
                double tot = 0.0;
                for (int k = 0; k < INK_PROF_COUNT; k++) tot += g_inkling_prof_ms[k];
                fprintf(stderr, "\n=== INKLING DECODE GPU PROFILE (avg over %llu tok, sum=%.2f ms/tok) ===\n",
                        (unsigned long long)g_inkling_prof_tokens, tot / (double)g_inkling_prof_tokens);
                for (int k = 0; k < INK_PROF_COUNT; k++) {
                    double avg = g_inkling_prof_ms[k] / (double)g_inkling_prof_tokens;
                    double pct = tot > 0.0 ? (100.0 * g_inkling_prof_ms[k] / tot) : 0.0;
                    fprintf(stderr, "  %-16s %6.2f ms (%5.1f%%)  calls/tok=%.1f\n",
                            names[k], avg, pct, (double)g_inkling_prof_calls[k] / (double)g_inkling_prof_tokens);
                }
            }
        } else {
            if (!qw3_metal_inkling_submit(work, "logits")) return 0;
        }
        memcpy(logits, work.logits.contents, bytes);
        return 1;
    }
}

typedef struct {
    uint32_t pos, capacity, extent, partitions;
    uint32_t q, k, v, gate, relative, sink, k_taps, v_taps;
    uint32_t mixed, sliding;
    float qk_limit, relative_limit, tau;
} qw3_inkling_metal_attention_args;

static int qw3_metal_encode_q8_pair(QW3MetalInklingObj *work,
        id<MTLComputeCommandEncoder> enc,
        const qw3_metal_projection *a, const qw3_metal_projection *b,
        id<MTLBuffer> input, NSUInteger input_offset,
        id<MTLBuffer> output, NSUInteger out_a_offset, NSUInteger out_b_offset) {
    const uint64_t bytes_a = (uint64_t)a->row_bytes * a->n_out;
    const uint64_t bytes_b = (uint64_t)b->row_bytes * b->n_out;
    uint64_t off_a = 0, off_b = 0;
    id<MTLBuffer> wa = qw3_metal_model_view_for(a->tensor_offset, bytes_a, &off_a);
    id<MTLBuffer> wb = qw3_metal_model_view_for(b->tensor_offset, bytes_b, &off_b);
    if (!wa || !wb) return 0;
    const uint32_t args[4] = { a->n_in, a->n_out, a->row_bytes, b->row_bytes };
    [enc setComputePipelineState:work.inklingQ8Pair];
    [enc setBytes:args length:sizeof(args) atIndex:0];
    [enc setBuffer:wa offset:(NSUInteger)off_a atIndex:1];
    [enc setBuffer:wb offset:(NSUInteger)off_b atIndex:2];
    [enc setBuffer:input offset:input_offset atIndex:3];
    [enc setBuffer:output offset:out_a_offset atIndex:4];
    [enc setBuffer:output offset:out_b_offset atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((a->n_out + 7u) / 8u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return 1;
}

int qw3_metal_inkling_attend(qw3_metal_inkling_session *workspace,
                            const qw3_metal_inkling_attention *a,
                            uint32_t src, uint32_t dst, uint32_t visit, uint32_t pos) {
    if (!workspace || !a || visit >= QW3_INK_GPU_VISITS) return 0;
    @autoreleasepool {
        QW3MetalInklingObj *work = (__bridge QW3MetalInklingObj *)workspace->obj;
        const qw3_metal_projection *projections[] = {
            &a->q, &a->k, &a->v, &a->gate, &a->relative, &a->sink, &a->k_taps, &a->v_taps
        };
        const uint32_t count = a->sliding ? 6 : 8;
        uint32_t offsets[8] = {0}, projected_bytes = 0;
        for (uint32_t i = 0; i < count; i++) {
            offsets[i] = projected_bytes;
            projected_bytes += (uint32_t)round_up_u64(projections[i]->n_out * sizeof(float), 16);
        }
        const uint32_t mixed = projected_bytes;

        const uint32_t capacity = workspace->capacities[visit];
        const uint32_t rows = pos < capacity ? pos + 1 : capacity;
        const uint32_t parts = (rows + QW3_INK_GPU_PART_ROWS - 1) / QW3_INK_GPU_PART_ROWS;
        const NSUInteger partial_bytes = QW3_INK_GPU_HEADS * parts * 33 * 4 * sizeof(float);
        if (work.attentionPartial.length < partial_bytes) {
            work.attentionPartial = qw3_metal_new_private_buffer(partial_bytes);
            if (!work.attentionPartial) return 0;
        }
        const qw3_inkling_metal_attention_args args = {
            pos, capacity, a->relative_extent, parts,
            offsets[0] / sizeof(float), offsets[1] / sizeof(float), offsets[2] / sizeof(float),
            offsets[3] / sizeof(float), offsets[4] / sizeof(float), offsets[5] / sizeof(float),
            offsets[6] / sizeof(float), offsets[7] / sizeof(float), mixed / sizeof(float), a->sliding,
            a->qk_limit, a->relative_limit, a->tau,
        };
        id<MTLBuffer> kv = work.kv[visit], history = work.history[visit];
        id<MTLComputeCommandEncoder> enc = qw3_metal_inkling_encoder(work);
        if (!enc) return 0;
        qw3_inkling_profile_flush(work, INK_PROF_MIX_NORM);
        enc = qw3_metal_inkling_encoder(work);
        if (!enc) return 0;
        const uint32_t input_index[] = {0, 1, 2, 0, 0, 0, 1, 2};
        const bool fuse_qg = work.inklingQ8Pair &&
            projections[0]->type == 8u && projections[3]->type == 8u &&
            projections[0]->n_in == projections[3]->n_in &&
            projections[0]->n_out == projections[3]->n_out &&
            (projections[0]->n_in % 32u) == 0u;
        const bool fuse_kv = a->shared_qkv && work.inklingQ8Pair &&
            projections[1]->type == 8u && projections[2]->type == 8u &&
            projections[1]->n_in == projections[2]->n_in &&
            projections[1]->n_out == projections[2]->n_out &&
            (projections[1]->n_in % 32u) == 0u;
        if (fuse_qg) {
            if (!qw3_metal_encode_q8_pair(work, enc, projections[0], projections[3],
                    work.vectors, qw3_inkling_vector(src), work.scratch, offsets[0], offsets[3]))
                goto failed;
        }
        if (fuse_kv) {
            if (!qw3_metal_encode_q8_pair(work, enc, projections[1], projections[2],
                    work.vectors, qw3_inkling_vector(src), work.scratch, offsets[1], offsets[2]))
                goto failed;
        }
        for (uint32_t i = 0; i < count; i++) {
            if (fuse_qg && (i == 0u || i == 3u)) continue;
            if (fuse_kv && (i == 1u || i == 2u)) continue;
            const uint32_t slot = a->shared_qkv ? src : (src + input_index[i]);
            if (!qw3_metal_encode_projection(work, enc, projections[i], work.vectors,
                    qw3_inkling_vector(slot), work.scratch, offsets[i])) goto failed;
        }
        qw3_inkling_barrier(work, enc);
        qw3_inkling_profile_flush(work, INK_PROF_ATTN_PROJ);
        enc = qw3_metal_inkling_encoder(work);
        if (!enc) goto failed;
        [enc setComputePipelineState:(work.kvQ8 ? work.attentionPrepareQ8 : work.attentionPrepare)];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:work.scratch offset:0 atIndex:1];
        [enc setBuffer:kv offset:0 atIndex:2];
        [enc setBuffer:history offset:0 atIndex:3];
        if (!qw3_metal_bind_model_tensor(enc, 4, a->k_conv, QW3_INK_GPU_KV * 4 * sizeof(float)) ||
            !qw3_metal_bind_model_tensor(enc, 5, a->v_conv, QW3_INK_GPU_KV * 4 * sizeof(float)) ||
            !qw3_metal_bind_model_tensor(enc, 6, a->q_clip, a->q.n_out * sizeof(float)) ||
            !qw3_metal_bind_model_tensor(enc, 7, a->relative_clip, a->relative.n_out * sizeof(float)))
            goto failed;
        [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        qw3_inkling_barrier(work, enc);

        // 3-head GQA grouped partition kernel: 8 KV heads x parts.
        [enc setComputePipelineState:(work.kvQ8 ? work.attentionPartitionQ8 : work.attentionPartition)];
        [enc setBuffer:work.attentionPartial offset:0 atIndex:4];
        if (!qw3_metal_bind_model_tensor(enc, 3, a->relative_bias,
                                        (uint64_t)a->relative_extent * 16 * sizeof(float))) goto failed;
        [enc dispatchThreadgroups:MTLSizeMake(8, parts, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        qw3_inkling_barrier(work, enc);
        if (parts > 1u) {
            [enc setComputePipelineState:work.attentionMerge];
            [enc setBuffer:work.attentionPartial offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(QW3_INK_GPU_HEADS, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            qw3_inkling_barrier(work, enc);
        }
        qw3_inkling_profile_flush(work, INK_PROF_ATTN_CORE);
        enc = qw3_metal_inkling_encoder(work);
        if (!enc) goto failed;
        if (a->add_dst) {
            // Write wo output to work.scratch[0..D) (disjoint from mixed >= 32KB), then fused conv+add into dst.
            if (!qw3_metal_encode_projection(work, enc, &a->output, work.scratch, mixed,
                    work.scratch, 0)) goto failed;
            qw3_inkling_barrier(work, enc);
            const uint32_t cargs[4] = {QW3_INK_GPU_D, pos, 2 * QW3_INK_GPU_KV, 1u};
            [enc setComputePipelineState:work.inklingPostConvAdd];
            [enc setBytes:cargs length:sizeof(cargs) atIndex:0];
            [enc setBuffer:work.scratch offset:0 atIndex:1];
            [enc setBuffer:work.vectors offset:qw3_inkling_vector(dst) atIndex:2];
            if (!qw3_metal_bind_model_tensor(enc, 3, a->post_conv, 4 * QW3_INK_GPU_VECTOR_BYTES))
                goto failed;
            [enc setBuffer:work.history[visit] offset:0 atIndex:4];
            qw3_inkling_dispatch(enc, QW3_INK_GPU_D);
            qw3_inkling_barrier(work, enc);
            qw3_inkling_profile_flush(work, INK_PROF_ATTN_OUT);
            return 1;
        }
        if (!qw3_metal_encode_projection(work, enc, &a->output, work.scratch, mixed,
                work.vectors, qw3_inkling_vector(dst))) goto failed;
        qw3_inkling_barrier(work, enc);
        if (!qw3_inkling_post_conv(work, enc, dst, visit, pos, 2 * QW3_INK_GPU_KV, a->post_conv))
            goto failed;
        qw3_inkling_barrier(work, enc);
        qw3_inkling_profile_flush(work, INK_PROF_ATTN_OUT);
        return 1;

failed:
        fprintf(stderr, "qw3: could not encode Inkling Metal attention for visit %u\n", visit);
        return 0;
    }
}

static NSUInteger qw3_inkling_batch_slot_bytes(uint32_t batch_cap) {
    return (NSUInteger)batch_cap * QW3_INK_GPU_VECTOR_BYTES;
}

static NSUInteger qw3_inkling_batch_slot_offset(QW3MetalInklingObj *work, uint32_t slot) {
    return (NSUInteger)slot * qw3_inkling_batch_slot_bytes(work.batchCapacity);
}

static int qw3_inkling_ensure_batch_buffers(QW3MetalInklingObj *work, uint32_t n_tokens) {
    if (!work || n_tokens == 0) return 0;
    if (work.batchCapacity >= n_tokens && work.batchVectors && work.batchAttnScratch &&
        work.batchMoeSlots && work.batchMoeHidden) return 1;
    const uint32_t cap = n_tokens;
    const uint64_t slot_bytes = (uint64_t)cap * QW3_INK_GPU_VECTOR_BYTES;
    const uint64_t vectors_bytes = (uint64_t)QW3_INKLING_VECTOR_SLOTS * slot_bytes;
    // Attention scratch (<= 12288*cap floats) and MoE slots (18432*cap floats) have disjoint
    // lifetimes, so aliasing them saves ~48 KB/token of private GPU memory.
    const uint64_t slots_bytes = (uint64_t)cap * 12288ull * sizeof(float);
    const uint64_t hidden_bytes = (uint64_t)cap * QW3_INK_GPU_EXPERTS * QW3_INK_GPU_FF * sizeof(uint16_t);
    const uint64_t router_bytes = (uint64_t)cap * 128ull * sizeof(float);
    const uint64_t route_ids_bytes = (uint64_t)cap * QW3_INK_GPU_EXPERTS * sizeof(int32_t);
    const uint64_t route_wt_bytes = (uint64_t)cap * QW3_INK_GPU_EXPERTS * sizeof(float);
    const uint64_t counts_bytes = 256ull * sizeof(uint32_t);
    const uint64_t pair_ids_bytes = (128ull + QW3_INK_GPU_EXPERTS) * (uint64_t)cap * sizeof(int32_t);
    const uint64_t max_blocks_per_bucket = (128ull + ((uint64_t)cap * QW3_INK_GPU_EXPERTS) / 32ull + 16ull);
    const uint64_t block_ids_bytes = 4ull * max_blocks_per_bucket * sizeof(uint32_t);

    work.batchMaxBlocksPerBucket = (uint32_t)max_blocks_per_bucket;
    work.batchVectors = qw3_metal_new_private_buffer(vectors_bytes);
    work.batchTokens = [g_device newBufferWithLength:(NSUInteger)((uint64_t)cap * sizeof(uint32_t))
                                             options:MTLResourceStorageModeShared];
    work.batchMoeSlots = qw3_metal_new_private_buffer(slots_bytes);
    work.batchAttnScratch = work.batchMoeSlots;
    work.batchMoeHidden = qw3_metal_new_private_buffer(hidden_bytes);
    work.batchRouterLogits = qw3_metal_new_private_buffer(router_bytes);
    work.batchRouterIds = qw3_metal_new_private_buffer(route_ids_bytes);
    work.batchGateScales = qw3_metal_new_private_buffer(route_wt_bytes);
    work.batchDownWeights = qw3_metal_new_private_buffer(route_wt_bytes);
    work.batchExpertCounts = qw3_metal_new_private_buffer(counts_bytes);
    work.batchPairIds = qw3_metal_new_private_buffer(pair_ids_bytes);
    work.batchBlockCount = qw3_metal_new_private_buffer(4 * sizeof(uint32_t));
    work.batchBlockIds = qw3_metal_new_private_buffer(block_ids_bytes);
    work.batchDispatchGate = qw3_metal_new_private_buffer(16 * sizeof(uint32_t));
    work.batchDispatchDown = qw3_metal_new_private_buffer(16 * sizeof(uint32_t));
    if (!work.batchVectors || !work.batchTokens || !work.batchAttnScratch ||
        !work.batchMoeSlots || !work.batchMoeHidden || !work.batchRouterLogits ||
        !work.batchRouterIds || !work.batchGateScales || !work.batchDownWeights ||
        !work.batchExpertCounts || !work.batchPairIds || !work.batchBlockCount ||
        !work.batchBlockIds || !work.batchDispatchGate || !work.batchDispatchDown) {
        work.batchCapacity = 0;
        return 0;
    }
    work.batchCapacity = cap;
    return 1;
}

static id<MTLComputePipelineState> qw3_metal_q8_nax_pipeline(uint32_t tile_n);

static int qw3_metal_encode_inkling_batch_projection(QW3MetalInklingObj *work,
        id<MTLComputeCommandEncoder> enc, const qw3_metal_projection *req,
        id<MTLBuffer> input, NSUInteger input_offset,
        id<MTLBuffer> output, NSUInteger output_offset,
        uint32_t n_tokens) {
    const uint64_t bytes = (uint64_t)req->row_bytes * req->n_out;
    uint64_t model_offset = 0;
    id<MTLBuffer> weights = qw3_metal_model_view_for(req->tensor_offset, bytes, &model_offset);
    if (!weights) return 0;

    // Fast path for Q8_0 (type 8)
    if (req->type == 8u) {
        if (g_metal4_tensor_api_enabled && n_tokens >= 32u && (n_tokens % 32u) == 0u &&
            (req->n_in % 64u) == 0u && (req->n_out % 64u) == 0u) {
            uint32_t tile_n;
            if (req->n_out <= 512u) {
                tile_n = (n_tokens >= 256u && (n_tokens % 64u) == 0u) ? 64u : 32u;
            } else if (req->n_out <= 1024u) {
                tile_n = (n_tokens >= 512u && (n_tokens % 128u) == 0u) ? 128u :
                         ((n_tokens >= 256u && (n_tokens % 64u) == 0u) ? 64u : 32u);
            } else {
                tile_n = (n_tokens >= 256u && (n_tokens % 128u) == 0u) ? 128u :
                         ((n_tokens % 64u) == 0u ? 64u : 32u);
            }
            id<MTLComputePipelineState> pipeline = qw3_metal_q8_nax_pipeline(tile_n);
            if (pipeline) {
                const struct {
                    uint32_t n_in, n_out, row_bytes, n_tokens, in_stride, out_stride;
                } args = {req->n_in, req->n_out, req->row_bytes, n_tokens, req->n_in, req->n_out};
                [enc setComputePipelineState:pipeline];
                [enc setBytes:&args length:sizeof(args) atIndex:0];
                [enc setBuffer:weights offset:(NSUInteger)model_offset atIndex:1];
                [enc setBuffer:input offset:input_offset atIndex:2];
                [enc setBuffer:output offset:output_offset atIndex:3];
                [enc setThreadgroupMemoryLength:64u * 64u * sizeof(uint16_t) atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(n_tokens / tile_n, req->n_out / 64u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return 1;
            }
        }
        if (n_tokens >= 8u && (req->n_in % 32u) == 0u) {
            const int bc_out = ((req->n_out % 64u) != 0 || (n_tokens % 32u) != 0);
            id<MTLComputePipelineState> pipeline =
                bc_out ? g_matmul_q8_0_mm_bc_pipeline : g_matmul_q8_0_mm_pipeline;
            if (pipeline) {
                const struct {
                    uint32_t n_in, n_out, row_bytes, n_tokens, in_stride, out_stride;
                } args = {req->n_in, req->n_out, req->row_bytes, n_tokens, req->n_in, req->n_out};
                [enc setComputePipelineState:pipeline];
                [enc setBytes:&args length:sizeof(args) atIndex:0];
                [enc setBuffer:weights offset:(NSUInteger)model_offset atIndex:1];
                [enc setBuffer:input offset:input_offset atIndex:2];
                [enc setBuffer:output offset:output_offset atIndex:3];
                [enc setThreadgroupMemoryLength:(bc_out ? 8192u : 6144u) atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake((n_tokens + 31u) / 32u,
                                                      (req->n_out + 63u) / 64u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return 1;
            }
        }
        const struct {
            uint32_t n_in, n_out, row_bytes, n_tokens;
            uint32_t in_offset, in_stride, out_offset, out_stride;
        } args = {req->n_in, req->n_out, req->row_bytes, n_tokens, 0u, req->n_in, 0u, req->n_out};
        [enc setComputePipelineState:g_matmul_q8_0_batch4_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:weights offset:(NSUInteger)model_offset atIndex:1];
        [enc setBuffer:input offset:input_offset atIndex:2];
        [enc setBuffer:output offset:output_offset atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((req->n_out + 3u) / 4u, (n_tokens + 3u) / 4u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return 1;
    }

    // Fast path for Q4_K / Q5_K / Q6_K / Q3_K / Q2_K / IQ4_NL / IQ3_S / IQ2_XS / IQ2_S / IQ3_XXS / IQ4_XS via Metal 4 MPP
    if (g_metal4_tensor_api_enabled && n_tokens >= 8u) {
        const bool use_staged = qw3_metal_dense_staged_rows(n_tokens) && qw3_metal_staged128_enabled();
        if ((req->type == 12u || req->type == 13u) && (req->n_in % 256u) == 0u &&
            g_matmul_q4_q5_k_mpp_pipeline) {
            const bool s128 = use_staged && g_matmul_q4_q5_k_mpp_staged128_pipeline != nil;
            const struct {
                uint32_t n_in, n_out, row_bytes, n_tokens;
                uint32_t in_offset, in_stride, out_offset, out_stride, is_q5;
            } args = {req->n_in, req->n_out, req->row_bytes, n_tokens,
                      0u, req->n_in, 0u, req->n_out, req->type == 13u};
            [enc setComputePipelineState:(s128 ? g_matmul_q4_q5_k_mpp_staged128_pipeline
                                               : g_matmul_q4_q5_k_mpp_pipeline)];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:weights offset:(NSUInteger)model_offset atIndex:1];
            [enc setBuffer:input offset:input_offset atIndex:2];
            [enc setBuffer:output offset:output_offset atIndex:3];
            [enc setThreadgroupMemoryLength:8192u atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(s128 ? (n_tokens + 127u) / 128u : (n_tokens + 63u) / 64u,
                                                  (req->n_out + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return 1;
        }
        if (req->type == 14u && (req->n_in % 256u) == 0u && g_matmul_q6_k_mpp_pipeline) {
            const bool s128 = use_staged && g_matmul_q6_k_mpp_staged128_pipeline != nil;
            const struct {
                uint32_t n_in, n_out, row_bytes, n_tokens;
                uint32_t in_offset, in_stride, out_offset, out_stride;
            } args = {req->n_in, req->n_out, req->row_bytes, n_tokens,
                      0u, req->n_in, 0u, req->n_out};
            [enc setComputePipelineState:(s128 ? g_matmul_q6_k_mpp_staged128_pipeline
                                               : g_matmul_q6_k_mpp_pipeline)];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:weights offset:(NSUInteger)model_offset atIndex:1];
            [enc setBuffer:input offset:input_offset atIndex:2];
            [enc setBuffer:output offset:output_offset atIndex:3];
            [enc setThreadgroupMemoryLength:8192u atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(s128 ? (n_tokens + 127u) / 128u : (n_tokens + 63u) / 64u,
                                                  (req->n_out + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return 1;
        }
        if (req->type == 11u && (req->n_in % 256u) == 0u && g_matmul_q3_k_mpp_pipeline) {
            const bool s128 = use_staged && g_matmul_q3_k_mpp_staged128_pipeline != nil;
            const struct {
                uint32_t n_in, n_out, row_bytes, n_tokens;
                uint32_t in_offset, in_stride, out_offset, out_stride;
            } args = {req->n_in, req->n_out, req->row_bytes, n_tokens,
                      0u, req->n_in, 0u, req->n_out};
            [enc setComputePipelineState:(s128 ? g_matmul_q3_k_mpp_staged128_pipeline
                                               : g_matmul_q3_k_mpp_pipeline)];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:weights offset:(NSUInteger)model_offset atIndex:1];
            [enc setBuffer:input offset:input_offset atIndex:2];
            [enc setBuffer:output offset:output_offset atIndex:3];
            [enc setThreadgroupMemoryLength:8192u atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(s128 ? (n_tokens + 127u) / 128u : (n_tokens + 63u) / 64u,
                                                  (req->n_out + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return 1;
        }
        if (req->type == 20u && (req->n_in % 32u) == 0u && g_matmul_iq4_nl_mpp_pipeline) {
            const struct {
                uint32_t n_in, n_out, row_bytes, n_tokens;
                uint32_t in_offset, in_stride, out_offset, out_stride;
            } args = {req->n_in, req->n_out, req->row_bytes, n_tokens,
                      0u, req->n_in, 0u, req->n_out};
            [enc setComputePipelineState:g_matmul_iq4_nl_mpp_pipeline];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:weights offset:(NSUInteger)model_offset atIndex:1];
            [enc setBuffer:input offset:input_offset atIndex:2];
            [enc setBuffer:output offset:output_offset atIndex:3];
            [enc setThreadgroupMemoryLength:8192u atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((n_tokens + 63u) / 64u,
                                                  (req->n_out + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return 1;
        }
        if (req->type == 40u && (req->n_in % 64u) == 0u && work.matmulNvfp4Mpp) {
            const struct {
                uint32_t n_in, n_out, row_bytes, n_tokens;
                uint32_t in_offset, in_stride, out_offset, out_stride, type;
            } args = {req->n_in, req->n_out, req->row_bytes, n_tokens,
                      0u, req->n_in, 0u, req->n_out, req->type};
            [enc setComputePipelineState:work.matmulNvfp4Mpp];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:weights offset:(NSUInteger)model_offset atIndex:1];
            [enc setBuffer:input offset:input_offset atIndex:2];
            [enc setBuffer:output offset:output_offset atIndex:3];
            [enc setThreadgroupMemoryLength:8192u atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((n_tokens + 63u) / 64u,
                                                  (req->n_out + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return 1;
        }
        if ((req->type == 0u || req->type == 1u || req->type == 30u) &&
            (req->n_in % 32u) == 0u && work.matmulFloatMpp) {
            const struct {
                uint32_t n_in, n_out, row_bytes, n_tokens;
                uint32_t in_offset, in_stride, out_offset, out_stride, type;
            } args = {req->n_in, req->n_out, req->row_bytes, n_tokens,
                      0u, req->n_in, 0u, req->n_out, req->type};
            id<MTLComputePipelineState> fp = work.matmulFloatMpp;
            uint32_t nr0 = 64u, nr1 = 64u;
            NSUInteger shmem = 8192u;
            if (req->n_out <= 64u && n_tokens >= 64u && (req->n_in % 64u) == 0u && work.matmulFloatMppS16N64) {
                fp = work.matmulFloatMppS16N64; nr0 = 16u; nr1 = 64u; shmem = 2048u;
            } else if (req->n_out <= 64u && work.matmulFloatMppS16) {
                fp = work.matmulFloatMppS16; nr0 = 16u; nr1 = 32u; shmem = 1024u;
            } else if (req->n_out <= 256u && n_tokens >= 64u && (req->n_in % 64u) == 0u && work.matmulFloatMppS32N64) {
                fp = work.matmulFloatMppS32N64; nr0 = 32u; nr1 = 64u; shmem = 4096u;
            } else if (req->n_out <= 256u && work.matmulFloatMppS32) {
                fp = work.matmulFloatMppS32; nr0 = 32u; nr1 = 32u; shmem = 2048u;
            }
            [enc setComputePipelineState:fp];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:weights offset:(NSUInteger)model_offset atIndex:1];
            [enc setBuffer:input offset:input_offset atIndex:2];
            [enc setBuffer:output offset:output_offset atIndex:3];
            [enc setThreadgroupMemoryLength:shmem atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((n_tokens + nr1 - 1u) / nr1,
                                                  (req->n_out + nr0 - 1u) / nr0, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return 1;
        }
    }

    // F32 batch4 fallback
    if (req->type == 0u && g_matmul_f32_batch4_pipeline) {
        const struct {
            uint32_t n_in, n_out, n_tokens, in_offset, in_stride, out_offset, out_stride;
        } args = {req->n_in, req->n_out, n_tokens, 0u, req->n_in, 0u, req->n_out};
        [enc setComputePipelineState:g_matmul_f32_batch4_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:weights offset:(NSUInteger)model_offset atIndex:1];
        [enc setBuffer:input offset:input_offset atIndex:2];
        [enc setBuffer:output offset:output_offset atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((req->n_out + 3u) / 4u, (n_tokens + 3u) / 4u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return 1;
    }

    // Generic fallback: per-token matvec loop on the same encoder
    const NSUInteger in_row = (NSUInteger)req->n_in * sizeof(float);
    const NSUInteger out_row = (NSUInteger)req->n_out * sizeof(float);
    for (uint32_t t = 0; t < n_tokens; t++) {
        if (!qw3_metal_encode_projection(work, enc, req, input, input_offset + t * in_row,
                                         output, output_offset + t * out_row)) return 0;
    }
    return 1;
}

int qw3_metal_inkling_batch_begin(qw3_metal_inkling_session *workspace, uint32_t n_tokens) {
    if (!workspace || n_tokens == 0) return 0;
    @autoreleasepool {
        QW3MetalInklingObj *work = (__bridge QW3MetalInklingObj *)workspace->obj;
        if (!work.moeMappedMpp) return 0;
        work.batchActive = YES;
        return qw3_inkling_ensure_batch_buffers(work, n_tokens);
    }
}

int qw3_metal_inkling_batch_embed(qw3_metal_inkling_session *workspace,
                                  const qw3_metal_projection *embedding,
                                  const int *tokens, uint32_t n_tokens, uint32_t dst) {
    if (!workspace || !embedding || !tokens || n_tokens == 0) return 0;
    @autoreleasepool {
        QW3MetalInklingObj *work = (__bridge QW3MetalInklingObj *)workspace->obj;
        if (n_tokens > work.batchCapacity) return 0;
        switch (embedding->type) {
        case 0: case 1: case 8: case 10: case 11: case 12: case 13: case 14: case 20: case 30: break;
        default: return 0;
        }
        memcpy(work.batchTokens.contents, tokens, (size_t)n_tokens * sizeof(uint32_t));
        id<MTLComputeCommandEncoder> enc = qw3_metal_inkling_encoder(work);
        if (!enc) return 0;
        const uint64_t total_bytes = (uint64_t)embedding->row_bytes * embedding->n_out;
        const uint32_t args[4] = {embedding->n_in, embedding->type, embedding->row_bytes, n_tokens};
        [enc setComputePipelineState:work.embedBatch];
        [enc setBytes:args length:sizeof(args) atIndex:0];
        if (!qw3_metal_bind_model_tensor(enc, 1, embedding->tensor_offset, total_bytes)) return 0;
        [enc setBuffer:work.batchTokens offset:0 atIndex:2];
        [enc setBuffer:work.batchVectors offset:qw3_inkling_batch_slot_offset(work, dst) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((embedding->n_in + 127u) / 128u, n_tokens, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return 1;
    }
}

int qw3_metal_inkling_upload_embd(qw3_metal_inkling_session *workspace,
                                  const float *embd, uint32_t dst) {
    if (!workspace || !embd) return 0;
    @autoreleasepool {
        QW3MetalInklingObj *work = (__bridge QW3MetalInklingObj *)workspace->obj;
        if (work.encoder) {
            [work.encoder endEncoding];
            work.encoder = nil;
        }
        if (!work.command) work.command = [g_queue commandBuffer];
        if (!work.command) return 0;
        const NSUInteger nbytes = QW3_INK_GPU_VECTOR_BYTES;
        id<MTLBuffer> src = [g_device newBufferWithBytes:embd
                                                  length:nbytes
                                                 options:MTLResourceStorageModeShared];
        if (!src) return 0;
        id<MTLBlitCommandEncoder> blit = [work.command blitCommandEncoder];
        if (!blit) return 0;
        [blit copyFromBuffer:src
                sourceOffset:0
                    toBuffer:work.vectors
           destinationOffset:qw3_inkling_vector(dst)
                        size:nbytes];
        [blit endEncoding];
        return 1;
    }
}

int qw3_metal_inkling_batch_upload_embd(qw3_metal_inkling_session *workspace,
                                        const float *embd, uint32_t n_tokens,
                                        uint32_t dst) {
    if (!workspace || !embd || n_tokens == 0) return 0;
    @autoreleasepool {
        QW3MetalInklingObj *work = (__bridge QW3MetalInklingObj *)workspace->obj;
        if (n_tokens > work.batchCapacity) return 0;
        if (work.encoder) {
            [work.encoder endEncoding];
            work.encoder = nil;
        }
        if (!work.command) work.command = [g_queue commandBuffer];
        if (!work.command) return 0;
        const NSUInteger nbytes = (NSUInteger)n_tokens * QW3_INK_GPU_VECTOR_BYTES;
        id<MTLBuffer> src = [g_device newBufferWithBytes:embd
                                                  length:nbytes
                                                 options:MTLResourceStorageModeShared];
        if (!src) return 0;
        id<MTLBlitCommandEncoder> blit = [work.command blitCommandEncoder];
        if (!blit) return 0;
        [blit copyFromBuffer:src
                sourceOffset:0
                    toBuffer:work.batchVectors
           destinationOffset:qw3_inkling_batch_slot_offset(work, dst)
                        size:nbytes];
        [blit endEncoding];
        return 1;
    }
}

int qw3_metal_inkling_batch_norm(qw3_metal_inkling_session *workspace,
                                 uint32_t vector, uint64_t weights, uint32_t n_tokens) {
    @autoreleasepool {
        QW3MetalInklingObj *work = (__bridge QW3MetalInklingObj *)workspace->obj;
        id<MTLComputeCommandEncoder> enc = qw3_metal_inkling_encoder(work);
        if (!enc) return 0;
        const struct { uint32_t n; float eps; uint32_t n_rows; } args = {
            QW3_INK_GPU_D, 1.0e-6f, n_tokens
        };
        [enc setComputePipelineState:g_rmsnorm_weight_f32_rows_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:work.batchVectors offset:qw3_inkling_batch_slot_offset(work, vector) atIndex:1];
        if (!qw3_metal_bind_model_tensor(enc, 2, weights, QW3_INK_GPU_VECTOR_BYTES)) return 0;
        [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(n_tokens, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return 1;
    }
}

int qw3_metal_inkling_batch_vector_op(qw3_metal_inkling_session *workspace,
                                      uint32_t dst, uint32_t src, uint32_t count,
                                      uint32_t n_tokens, bool add) {
    if (!count) return 1;
    @autoreleasepool {
        QW3MetalInklingObj *work = (__bridge QW3MetalInklingObj *)workspace->obj;
        id<MTLComputeCommandEncoder> enc = qw3_metal_inkling_encoder(work);
        if (!enc) return 0;
        [enc setComputePipelineState:work.vectorOp];
        const uint32_t elems = QW3_INK_GPU_D * n_tokens;
        const uint32_t args[2] = {elems, add};
        [enc setBytes:args length:sizeof(args) atIndex:0];
        for (uint32_t i = 0; i < count; i++) {
            [enc setBuffer:work.batchVectors offset:qw3_inkling_batch_slot_offset(work, dst + i) atIndex:1];
            [enc setBuffer:work.batchVectors offset:qw3_inkling_batch_slot_offset(work, src + i) atIndex:2];
            qw3_inkling_dispatch(enc, elems);
        }
        return 1;
    }
}

int qw3_metal_inkling_batch_mix(qw3_metal_inkling_session *workspace,
                                uint32_t dst, uint32_t src, uint32_t history, uint32_t banks,
                                uint64_t query, uint32_t n_tokens) {
    @autoreleasepool {
        QW3MetalInklingObj *work = (__bridge QW3MetalInklingObj *)workspace->obj;
        id<MTLComputeCommandEncoder> enc = qw3_metal_inkling_encoder(work);
        if (!enc) return 0;
        const struct { uint32_t banks, n_tokens, slot_stride_vec4; } args = {
            banks, n_tokens, work.batchCapacity * (QW3_INK_GPU_D / 4u)
        };
        [enc setComputePipelineState:work.mixBatch];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        if (!qw3_metal_bind_model_tensor(enc, 1, query, QW3_INK_GPU_VECTOR_BYTES)) return 0;
        [enc setBuffer:work.batchVectors offset:qw3_inkling_batch_slot_offset(work, src) atIndex:2];
        [enc setBuffer:work.batchVectors offset:qw3_inkling_batch_slot_offset(work, history) atIndex:3];
        [enc setBuffer:work.batchVectors offset:qw3_inkling_batch_slot_offset(work, dst) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(n_tokens, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return 1;
    }
}

int qw3_metal_inkling_batch_mix_norm(qw3_metal_inkling_session *workspace,
                                     uint32_t dst, uint32_t src, uint32_t history, uint32_t banks,
                                     uint64_t query, uint64_t norm_weights, uint32_t n_tokens) {
    @autoreleasepool {
        QW3MetalInklingObj *work = (__bridge QW3MetalInklingObj *)workspace->obj;
        id<MTLComputeCommandEncoder> enc = qw3_metal_inkling_encoder(work);
        if (!enc) return 0;
        const struct { uint32_t banks, n_tokens, slot_stride_vec4; } args = {
            banks, n_tokens, work.batchCapacity * (QW3_INK_GPU_D / 4u)
        };
        [enc setComputePipelineState:work.inklingMixNormBatch];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        if (!qw3_metal_bind_model_tensor(enc, 1, query, QW3_INK_GPU_VECTOR_BYTES) ||
            !qw3_metal_bind_model_tensor(enc, 2, norm_weights, QW3_INK_GPU_VECTOR_BYTES)) return 0;
        [enc setBuffer:work.batchVectors offset:qw3_inkling_batch_slot_offset(work, src) atIndex:3];
        [enc setBuffer:work.batchVectors offset:qw3_inkling_batch_slot_offset(work, history) atIndex:4];
        [enc setBuffer:work.batchVectors offset:qw3_inkling_batch_slot_offset(work, dst) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(n_tokens, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return 1;
    }
}

int qw3_metal_inkling_batch_mix4(qw3_metal_inkling_session *workspace,
                                 uint32_t dst_base, uint32_t src, uint32_t history, uint32_t banks,
                                 uint64_t q_attn, uint64_t q_kv, uint32_t n_tokens) {
    @autoreleasepool {
        QW3MetalInklingObj *work = (__bridge QW3MetalInklingObj *)workspace->obj;
        id<MTLComputeCommandEncoder> enc = qw3_metal_inkling_encoder(work);
        if (!enc) return 0;
        const struct { uint32_t banks, n_tokens, slot_stride_vec4; } args = {
            banks, n_tokens, work.batchCapacity * (QW3_INK_GPU_D / 4u)
        };
        [enc setComputePipelineState:work.inklingMix4Batch];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        if (!qw3_metal_bind_model_tensor(enc, 1, q_attn, 2 * QW3_INK_GPU_VECTOR_BYTES) ||
            !qw3_metal_bind_model_tensor(enc, 2, q_kv, 2 * QW3_INK_GPU_VECTOR_BYTES)) return 0;
        [enc setBuffer:work.batchVectors offset:qw3_inkling_batch_slot_offset(work, src) atIndex:3];
        [enc setBuffer:work.batchVectors offset:qw3_inkling_batch_slot_offset(work, history) atIndex:4];
        [enc setBuffer:work.batchVectors offset:qw3_inkling_batch_slot_offset(work, dst_base) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(n_tokens, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return 1;
    }
}

int qw3_metal_inkling_batch_apply_control_from(qw3_metal_inkling_session *workspace,
                                               const qw3_metal_inkling_control *control,
                                               uint32_t src_state, uint32_t dst_state,
                                               uint32_t message, uint32_t n_tokens) {
    @autoreleasepool {
        QW3MetalInklingObj *work = (__bridge QW3MetalInklingObj *)workspace->obj;
        id<MTLComputeCommandEncoder> enc = qw3_metal_inkling_encoder(work);
        if (!enc) return 0;
        const uint32_t pair_args[2] = {QW3_INK_GPU_D, n_tokens};
        [enc setComputePipelineState:work.rmsnormPairBatch];
        [enc setBytes:pair_args length:sizeof(pair_args) atIndex:0];
        [enc setBuffer:work.batchVectors offset:qw3_inkling_batch_slot_offset(work, src_state) atIndex:1];
        [enc setBuffer:work.batchVectors offset:qw3_inkling_batch_slot_offset(work, message) atIndex:2];
        [enc setBuffer:work.batchAttnScratch offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(n_tokens, 2, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        const NSUInteger code_offset = (NSUInteger)round_up_u64(
            (uint64_t)n_tokens * 2u * QW3_INK_GPU_VECTOR_BYTES, 256);
        const qw3_metal_projection down = {
            .tensor_offset = control->down_offset, .type = 0,
            .n_in = 2 * QW3_INK_GPU_D, .n_out = QW3_INK_GPU_RANK,
            .row_bytes = 2 * QW3_INK_GPU_VECTOR_BYTES
        };
        if (!qw3_metal_encode_inkling_batch_projection(work, enc, &down,
                work.batchAttnScratch, 0, work.batchAttnScratch, code_offset, n_tokens))
            return 0;

        const uint32_t shape[4] = {QW3_INK_GPU_D, QW3_INK_GPU_RANK, n_tokens, 0};
        const uint64_t mat_bytes = (uint64_t)QW3_INK_GPU_D * QW3_INK_GPU_RANK * sizeof(float);
        if (work.controlApplyBatchMpp && n_tokens >= 8u) {
            [enc setComputePipelineState:work.controlApplyBatchMpp];
            [enc setBytes:shape length:sizeof(shape) atIndex:0];
            if (!qw3_metal_bind_model_tensor(enc, 1, control->gain_offset, mat_bytes) ||
                !qw3_metal_bind_model_tensor(enc, 2, control->forget_offset, mat_bytes)) return 0;
            [enc setBuffer:work.batchAttnScratch offset:code_offset atIndex:3];
            [enc setBuffer:work.batchVectors offset:qw3_inkling_batch_slot_offset(work, src_state) atIndex:4];
            [enc setBuffer:work.batchVectors offset:qw3_inkling_batch_slot_offset(work, message) atIndex:5];
            [enc setBuffer:work.batchVectors offset:qw3_inkling_batch_slot_offset(work, dst_state) atIndex:6];
            [enc setThreadgroupMemoryLength:16384u atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((QW3_INK_GPU_D + 63u) / 64u, (n_tokens + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return 1;
        }
        if (src_state != dst_state) {
            const uint32_t elems = QW3_INK_GPU_D * n_tokens;
            const uint32_t cargs[2] = {elems, 0u};
            [enc setComputePipelineState:work.vectorOp];
            [enc setBytes:cargs length:sizeof(cargs) atIndex:0];
            [enc setBuffer:work.batchVectors offset:qw3_inkling_batch_slot_offset(work, dst_state) atIndex:1];
            [enc setBuffer:work.batchVectors offset:qw3_inkling_batch_slot_offset(work, src_state) atIndex:2];
            qw3_inkling_dispatch(enc, elems);
        }
        [enc setComputePipelineState:work.controlApplyBatch];
        [enc setBytes:shape length:sizeof(shape) atIndex:0];
        if (!qw3_metal_bind_model_tensor(enc, 1, control->gain_offset, mat_bytes) ||
            !qw3_metal_bind_model_tensor(enc, 2, control->forget_offset, mat_bytes)) return 0;
        [enc setBuffer:work.batchAttnScratch offset:code_offset atIndex:3];
        [enc setBuffer:work.batchVectors offset:qw3_inkling_batch_slot_offset(work, dst_state) atIndex:4];
        [enc setBuffer:work.batchVectors offset:qw3_inkling_batch_slot_offset(work, message) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((QW3_INK_GPU_D + 3u) / 4u, n_tokens, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return 1;
    }
}

int qw3_metal_inkling_batch_apply_control(qw3_metal_inkling_session *workspace,
                                          const qw3_metal_inkling_control *control,
                                          uint32_t state, uint32_t message, uint32_t n_tokens) {
    return qw3_metal_inkling_batch_apply_control_from(workspace, control, state, state, message, n_tokens);
}

static int qw3_inkling_post_conv_batch(QW3MetalInklingObj *work, id<MTLComputeCommandEncoder> enc,
        uint32_t dst, uint32_t visit, uint32_t pos0, uint32_t channel, uint32_t n_tokens,
        uint64_t weights) {
    const struct { uint32_t width, pos0, channel, n_tokens; } args = {
        QW3_INK_GPU_D, pos0, channel, n_tokens
    };
    [enc setComputePipelineState:work.postConvBatch];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:work.batchVectors offset:qw3_inkling_batch_slot_offset(work, dst) atIndex:1];
    if (!qw3_metal_bind_model_tensor(enc, 2, weights, 4 * QW3_INK_GPU_VECTOR_BYTES)) return 0;
    [enc setBuffer:work.history[visit] offset:0 atIndex:3];
    qw3_inkling_dispatch(enc, QW3_INK_GPU_D);
    return 1;
}

int qw3_metal_inkling_batch_attend(qw3_metal_inkling_session *workspace,
                                   const qw3_metal_inkling_attention *a,
                                   uint32_t src, uint32_t dst, uint32_t visit,
                                   uint32_t pos0, uint32_t n_tokens,
                                   float log_alpha, float log_floor) {
    if (!workspace || !a || visit >= QW3_INK_GPU_VISITS || n_tokens == 0) return 0;
    @autoreleasepool {
        QW3MetalInklingObj *work = (__bridge QW3MetalInklingObj *)workspace->obj;
        const qw3_metal_projection *projections[] = {
            &a->q, &a->k, &a->v, &a->gate, &a->relative, &a->sink, &a->k_taps, &a->v_taps
        };
        const uint32_t count = a->sliding ? 6 : 8;
        NSUInteger offsets[8] = {0}, cursor = 0;
        for (uint32_t i = 0; i < count; i++) {
            offsets[i] = cursor;
            cursor += (NSUInteger)round_up_u64((uint64_t)n_tokens * projections[i]->n_out * sizeof(float), 256);
        }
        const NSUInteger mixed_offset = cursor;
        id<MTLComputeCommandEncoder> enc = qw3_metal_inkling_encoder(work);
        if (!enc) return 0;
        const uint32_t input_index[] = {0, 1, 2, 0, 0, 0, 1, 2};
        for (uint32_t i = 0; i < count; i++) {
            const uint32_t slot = a->shared_qkv ? src : (src + input_index[i]);
            if (!qw3_metal_encode_inkling_batch_projection(work, enc, projections[i],
                    work.batchVectors, qw3_inkling_batch_slot_offset(work, slot),
                    work.batchAttnScratch, offsets[i], n_tokens)) return 0;
        }
        const struct {
            uint32_t pos0, n_tokens, capacity, extent, sliding;
            float qk_limit, relative_limit, log_alpha, log_floor;
        } attn_args = {
            pos0, n_tokens, workspace->capacities[visit], a->relative_extent,
            a->sliding ? 1u : 0u, a->qk_limit, a->relative_limit, log_alpha, log_floor
        };

        // Clip Q and relative vectors across all tokens
        [enc setComputePipelineState:work.attentionPrepareQBatch];
        [enc setBytes:&attn_args length:sizeof(attn_args) atIndex:0];
        [enc setBuffer:work.batchAttnScratch offset:offsets[0] atIndex:1];
        [enc setBuffer:work.batchAttnScratch offset:offsets[4] atIndex:2];
        if (!qw3_metal_bind_model_tensor(enc, 3, a->q_clip, a->q.n_out * sizeof(float)) ||
            !qw3_metal_bind_model_tensor(enc, 4, a->relative_clip, a->relative.n_out * sizeof(float)))
            return 0;
        [enc dispatchThreadgroups:MTLSizeMake(QW3_INK_GPU_HEADS, n_tokens, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        // Reuse the MoE hidden scratch before the FFN. The history ring must
        // stay intact until every query in this batch has consumed it.
        id<MTLBuffer> incoming = work.batchMoeHidden;
        [enc setComputePipelineState:work.attentionPrepareKVBatch];
        [enc setBytes:&attn_args length:sizeof(attn_args) atIndex:0];
        [enc setBuffer:work.batchAttnScratch offset:offsets[1] atIndex:1];
        [enc setBuffer:work.batchAttnScratch offset:offsets[2] atIndex:2];
        [enc setBuffer:work.batchAttnScratch offset:(a->sliding ? 0 : offsets[6]) atIndex:3];
        [enc setBuffer:work.batchAttnScratch offset:(a->sliding ? 0 : offsets[7]) atIndex:4];
        [enc setBuffer:incoming offset:0 atIndex:5];
        [enc setBuffer:work.history[visit] offset:0 atIndex:6];
        if (!qw3_metal_bind_model_tensor(enc, 7, a->k_conv, QW3_INK_GPU_KV * 4 * sizeof(float)) ||
            !qw3_metal_bind_model_tensor(enc, 8, a->v_conv, QW3_INK_GPU_KV * 4 * sizeof(float)))
            return 0;
        [enc dispatchThreadgroups:MTLSizeMake(8, 2, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        // Multi-query causal attention: use Metal 4 NAX FlashAttention when n_tokens >= 8
        id<MTLComputePipelineState> nax_pipe = work.kvQ8 ? work.attentionBatchNaxQ8 : work.attentionBatchNax;
        if (nax_pipe && n_tokens >= 8u) {
            [enc setComputePipelineState:nax_pipe];
            [enc setBytes:&attn_args length:sizeof(attn_args) atIndex:0];
            [enc setBuffer:work.batchAttnScratch offset:offsets[0] atIndex:1];
            [enc setBuffer:work.batchAttnScratch offset:offsets[4] atIndex:2];
            [enc setBuffer:work.batchAttnScratch offset:offsets[5] atIndex:3];
            [enc setBuffer:work.batchAttnScratch offset:offsets[3] atIndex:4];
            [enc setBuffer:work.kv[visit] offset:0 atIndex:5];
            if (!qw3_metal_bind_model_tensor(enc, 6, a->relative_bias,
                    (uint64_t)a->relative_extent * 16 * sizeof(float))) return 0;
            [enc setBuffer:work.batchAttnScratch offset:mixed_offset atIndex:7];
            [enc setBuffer:incoming offset:0 atIndex:8];
            [enc setThreadgroupMemoryLength:25088u atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(QW3_INK_GPU_HEADS, (n_tokens + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:(work.kvQ8 ? work.attentionBatchTiledQ8 : work.attentionBatchTiled)];
            [enc setBytes:&attn_args length:sizeof(attn_args) atIndex:0];
            [enc setBuffer:work.batchAttnScratch offset:offsets[0] atIndex:1];
            [enc setBuffer:work.batchAttnScratch offset:offsets[4] atIndex:2];
            [enc setBuffer:work.batchAttnScratch offset:offsets[5] atIndex:3];
            [enc setBuffer:work.batchAttnScratch offset:offsets[3] atIndex:4];
            [enc setBuffer:work.kv[visit] offset:0 atIndex:5];
            if (!qw3_metal_bind_model_tensor(enc, 6, a->relative_bias,
                    (uint64_t)a->relative_extent * 16 * sizeof(float))) return 0;
            [enc setBuffer:work.batchAttnScratch offset:mixed_offset atIndex:7];
            [enc setBuffer:incoming offset:0 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(QW3_INK_GPU_HEADS, (n_tokens + 3u) / 4u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        if (work.kvQ8) {
            [enc setComputePipelineState:work.attentionCommitBatchQ8];
            [enc setBytes:&attn_args length:sizeof(attn_args) atIndex:0];
            [enc setBuffer:work.kv[visit] offset:0 atIndex:1];
            [enc setBuffer:incoming offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(16, n_tokens, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else {
            [enc setComputePipelineState:work.attentionCommitBatch];
            [enc setBytes:&attn_args length:sizeof(attn_args) atIndex:0];
            [enc setBuffer:work.kv[visit] offset:0 atIndex:1];
            [enc setBuffer:incoming offset:0 atIndex:2];
            const uint32_t kv_vecs = QW3_INK_GPU_KV_ROW_BYTES / (4u * sizeof(uint16_t));
            [enc dispatchThreadgroups:MTLSizeMake((kv_vecs + 127u) / 128u, n_tokens, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        // Output projection + causal post-attention short conv (+ fused residual add when add_dst)
        int ok = 1;
        if (a->add_dst) {
            if (!qw3_metal_encode_inkling_batch_projection(work, enc, &a->output,
                    work.batchAttnScratch, mixed_offset,
                    work.batchAttnScratch, 0, n_tokens))
                return 0;
            const struct { uint32_t width, pos0, channel, n_tokens; } pc_args = {
                QW3_INK_GPU_D, pos0, 2 * QW3_INK_GPU_KV, n_tokens
            };
            [enc setComputePipelineState:work.postConvAddBatch];
            [enc setBytes:&pc_args length:sizeof(pc_args) atIndex:0];
            [enc setBuffer:work.batchAttnScratch offset:0 atIndex:1];
            [enc setBuffer:work.batchVectors offset:qw3_inkling_batch_slot_offset(work, dst) atIndex:2];
            if (!qw3_metal_bind_model_tensor(enc, 3, a->post_conv, 4 * QW3_INK_GPU_VECTOR_BYTES)) return 0;
            [enc setBuffer:work.history[visit] offset:0 atIndex:4];
            qw3_inkling_dispatch(enc, QW3_INK_GPU_D);
        } else {
            if (!qw3_metal_encode_inkling_batch_projection(work, enc, &a->output,
                    work.batchAttnScratch, mixed_offset,
                    work.batchVectors, qw3_inkling_batch_slot_offset(work, dst), n_tokens))
                return 0;
            ok = qw3_inkling_post_conv_batch(work, enc, dst, visit, pos0, 2 * QW3_INK_GPU_KV,
                                             n_tokens, a->post_conv);
        }
        return ok;
    }
}

static void qw3_inkling_bind_iq_tables(id<MTLComputeCommandEncoder> enc, uint32_t type,
                                       id<MTLBuffer> fallback) {
    id<MTLBuffer> grid16 = fallback, signs = fallback, iq3s = fallback;
    if (type == 17u) {
        grid16 = g_iq2xs_kgrid_buffer ?: fallback;
        signs = g_iq_signs_buffer ?: fallback;
    } else if (type == 18u) {
        grid16 = g_iq3xxs_kgrid_buffer ?: fallback;
        signs = g_iq_signs_buffer ?: fallback;
    } else if (type == 22u) {
        grid16 = g_iq2s_kgrid_buffer ?: fallback;
    } else if (type == 21u) {
        iq3s = qw3_metal_iq3s_expanded_kgrid_buffer() ?: fallback;
    }
    [enc setBuffer:grid16 offset:0 atIndex:7];
    [enc setBuffer:signs offset:0 atIndex:8];
    [enc setBuffer:iq3s offset:0 atIndex:9];
}

int qw3_metal_inkling_batch_ffn(qw3_metal_inkling_session *workspace,
                                const qw3_metal_inkling_router *router,
                                const qw3_metal_inkling_moe_weights *moe,
                                uint32_t src, uint32_t dst,
                                float beta, float limit,
                                uint32_t visit, uint32_t pos0, uint32_t n_tokens,
                                uint64_t post_conv) {
    if (!workspace || !router || !moe || n_tokens == 0) return 0;
    @autoreleasepool {
        QW3MetalInklingObj *work = (__bridge QW3MetalInklingObj *)workspace->obj;
        id<MTLComputeCommandEncoder> enc = qw3_metal_inkling_encoder(work);
        if (!enc || !work.moeMappedMpp) return 0;

        // 1. Batched router projection: [n_tokens, 2304] -> [n_tokens, 128]
        if (!qw3_metal_encode_inkling_batch_projection(work, enc, &router->matrix,
                work.batchVectors, qw3_inkling_batch_slot_offset(work, src),
                work.batchRouterLogits, 0, n_tokens)) return 0;

        // 2. Batched top-8 routing entirely on GPU (no CPU sync)
        const uint64_t optional[] = {router->bias, router->gate_scale, router->down_scale};
        uint32_t flags = 0;
        [enc setComputePipelineState:work.routeBatch];
        [enc setBuffer:work.batchRouterLogits offset:0 atIndex:1];
        for (uint32_t i = 0; i < 3; i++) {
            if (optional[i]) {
                if (!qw3_metal_bind_model_tensor(enc, i + 2, optional[i], 128 * sizeof(float)))
                    return 0;
                flags |= 1u << i;
            } else {
                [enc setBuffer:work.batchRouterLogits offset:0 atIndex:i + 2];
            }
        }
        const struct { float scale; uint32_t flags, n_tokens; } r_args = {
            router->scale, flags, n_tokens
        };
        [enc setBytes:&r_args length:sizeof(r_args) atIndex:0];
        [enc setBuffer:work.batchRouterIds offset:0 atIndex:5];
        [enc setBuffer:work.batchGateScales offset:0 atIndex:6];
        [enc setBuffer:work.batchDownWeights offset:0 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(n_tokens, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        // 3. Build 4-bucket hybrid (N16/N32/N64/N128) L2-friendly expert->(token,slot) worklist on GPU
        id<MTLComputePipelineState> gu_p[4];
        if (moe->gate_up.type == 40u) {
            gu_p[0] = work.moeGateUpNvfp4N16;
            gu_p[1] = work.moeGateUpNvfp4N32;
            gu_p[2] = work.moeGateUpNvfp4N64;
            gu_p[3] = work.moeGateUpNvfp4N128;
        } else {
            gu_p[0] = work.moeGateUpN16ByType[@(moe->gate_up.type)];
            gu_p[1] = work.moeGateUpN32ByType[@(moe->gate_up.type)];
            gu_p[2] = work.moeGateUpN64ByType[@(moe->gate_up.type)];
            gu_p[3] = work.moeGateUpN128ByType[@(moe->gate_up.type)];
        }
        id<MTLComputePipelineState> dn_p[4];
        if (moe->down.type == 40u) {
            dn_p[0] = work.moeMappedNvfp4N16;
            dn_p[1] = work.moeMappedNvfp4N32;
            dn_p[2] = work.moeMappedNvfp4N64;
            dn_p[3] = work.moeMappedNvfp4N128;
        } else {
            dn_p[0] = work.moeMappedN16ByType[@(moe->down.type)];
            dn_p[1] = work.moeMappedN32ByType[@(moe->down.type)];
            dn_p[2] = work.moeMappedN64ByType[@(moe->down.type)];
            dn_p[3] = work.moeMappedN128ByType[@(moe->down.type)];
        }
        const uint32_t max_bpb = work.batchMaxBlocksPerBucket;
        const struct {
            uint32_t n_tokens, n_active, n_expert, pair_capacity;
            uint32_t n_ff_tiles, n_embd_tiles, max_blocks_per_bucket;
        } map_args = {
            n_tokens, QW3_INK_GPU_EXPERTS, 128u, n_tokens,
            (moe->gate_up.n_out + 63u) / 64u, (moe->down.n_out + 63u) / 64u, max_bpb
        };
        if (!work.moeTopkMapHybrid || !work.moeGatherXF16) return 0;
        [enc setComputePipelineState:work.moeTopkMapHybrid];
        [enc setBytes:&map_args length:sizeof(map_args) atIndex:0];
        [enc setBuffer:work.batchRouterIds offset:0 atIndex:1];
        [enc setBuffer:work.batchExpertCounts offset:0 atIndex:2];
        [enc setBuffer:work.batchPairIds offset:0 atIndex:3];
        [enc setBuffer:work.batchBlockCount offset:0 atIndex:4];
        [enc setBuffer:work.batchBlockIds offset:0 atIndex:5];
        [enc setBuffer:work.batchDispatchGate offset:0 atIndex:6];
        [enc setBuffer:work.batchDispatchDown offset:0 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        // 3b. Gather FP32 tokens into expert-contiguous FP16 scratch (aliases batchMoeSlots during gate_up)
        const uint32_t total_slots = n_tokens * QW3_INK_GPU_EXPERTS;
        const uint32_t g_args[2] = {QW3_INK_GPU_D, total_slots};
        [enc setComputePipelineState:work.moeGatherXF16];
        [enc setBytes:g_args length:sizeof(g_args) atIndex:0];
        [enc setBuffer:work.batchVectors offset:qw3_inkling_batch_slot_offset(work, src) atIndex:1];
        [enc setBuffer:work.batchPairIds offset:(NSUInteger)(128ull * n_tokens * sizeof(int32_t)) atIndex:2];
        [enc setBuffer:work.batchMoeSlots offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(total_slots, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];


        static const NSUInteger kBucketShmem[4] = {8192u, 8192u, 8192u, 8192u};
        const uint32_t n_buckets = (n_tokens > 64u) ? 4u : ((n_tokens > 32u) ? 3u : ((n_tokens > 16u) ? 2u : 1u));

        // 4+5. Direct-tensor zero-sb fused gate_up + SiTU -> expert-contiguous FP16 batchMoeHidden
        const uint64_t gate_total = (uint64_t)moe->gate_up_expert_bytes * 128ull;
        uint64_t gate_inner = 0;
        id<MTLBuffer> gate_w = qw3_metal_model_view_for(moe->gate_up.tensor_offset, gate_total, &gate_inner);
        if (!gate_w) return 0;
        if (gu_p[0] && gu_p[1] && gu_p[2] && gu_p[3]) {
            const struct {
                uint32_t n_in, n_ff, row_bytes, expert_bytes;
                uint32_t n_tokens, n_active, type, in_stride;
                float beta, limit;
            } gu_args = {
                moe->gate_up.n_in, QW3_INK_GPU_FF, moe->gate_up.row_bytes,
                moe->gate_up_expert_bytes, n_tokens, QW3_INK_GPU_EXPERTS,
                moe->gate_up.type, QW3_INK_GPU_D, beta, limit
            };
            [enc setBytes:&gu_args length:sizeof(gu_args) atIndex:0];
            [enc setBuffer:gate_w offset:(NSUInteger)gate_inner atIndex:1];
            [enc setBuffer:work.batchMoeSlots offset:0 atIndex:2];
            [enc setBuffer:work.batchMoeHidden offset:0 atIndex:3];
            [enc setBuffer:work.batchExpertCounts offset:0 atIndex:4];
            [enc setBuffer:work.batchPairIds offset:0 atIndex:5];
            if (moe->gate_up.type == 40u) {
                [enc setBuffer:work.batchGateScales offset:0 atIndex:7];
            } else {
                qw3_inkling_bind_iq_tables(enc, moe->gate_up.type, work.batchBlockCount);
                [enc setBuffer:work.batchGateScales offset:0 atIndex:10];
            }
            for (uint32_t b = 0; b < n_buckets; b++) {
                [enc setComputePipelineState:gu_p[b]];
                [enc setBuffer:work.batchBlockIds offset:(NSUInteger)b * max_bpb * sizeof(uint32_t) atIndex:6];
                [enc setThreadgroupMemoryLength:kBucketShmem[b] atIndex:0];
                [enc dispatchThreadgroupsWithIndirectBuffer:work.batchDispatchGate
                                       indirectBufferOffset:(NSUInteger)b * 16u
                                      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        } else {
            return 0;
        }

        // 6. Indirect mapped down projection: FP16 batchMoeHidden[slot, FF] -> batchMoeSlots[slot, D]
        const uint64_t down_total = (uint64_t)moe->down_expert_bytes * 128ull;
        uint64_t down_inner = 0;
        id<MTLBuffer> down_w = qw3_metal_model_view_for(moe->down.tensor_offset, down_total, &down_inner);
        if (!down_w) return 0;
        const struct {
            uint32_t n_in, n_out, row_bytes, expert_bytes;
            uint32_t n_tokens, n_active, type, input_is_slot;
            uint32_t in_stride, out_stride;
        } down_args = {
            moe->down.n_in, moe->down.n_out, moe->down.row_bytes,
            moe->down_expert_bytes, n_tokens, QW3_INK_GPU_EXPERTS,
            moe->down.type, 1u, QW3_INK_GPU_FF, QW3_INK_GPU_D
        };
        if (dn_p[0] && dn_p[1] && dn_p[2] && dn_p[3]) {
            [enc setBytes:&down_args length:sizeof(down_args) atIndex:0];
            [enc setBuffer:down_w offset:(NSUInteger)down_inner atIndex:1];
            [enc setBuffer:work.batchMoeHidden offset:0 atIndex:2];
            [enc setBuffer:work.batchMoeSlots offset:0 atIndex:3];
            [enc setBuffer:work.batchExpertCounts offset:0 atIndex:4];
            [enc setBuffer:work.batchPairIds offset:0 atIndex:5];
            if (moe->down.type == 40u) {
                [enc setBuffer:work.batchDownWeights offset:0 atIndex:7];
            } else {
                qw3_inkling_bind_iq_tables(enc, moe->down.type, work.batchBlockCount);
                [enc setBuffer:work.batchDownWeights offset:0 atIndex:10];
            }
            for (uint32_t b = 0; b < n_buckets; b++) {
                [enc setComputePipelineState:dn_p[b]];
                [enc setBuffer:work.batchBlockIds offset:(NSUInteger)b * max_bpb * sizeof(uint32_t) atIndex:6];
                [enc setThreadgroupMemoryLength:kBucketShmem[b] atIndex:0];
                [enc dispatchThreadgroupsWithIndirectBuffer:work.batchDispatchDown
                                       indirectBufferOffset:(NSUInteger)b * 16u
                                      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        } else {
            return 0;
        }

        // 7. Fused top-8 FP16 expert reduce + causal post-FFN short conv + residual add into cur (dst)
        const struct { uint32_t width, pos0, channel, n_tokens; } rca_args = {
            QW3_INK_GPU_D, pos0, 2 * QW3_INK_GPU_KV + QW3_INK_GPU_D, n_tokens
        };
        [enc setComputePipelineState:work.moeReduceConvAddBatch];
        [enc setBytes:&rca_args length:sizeof(rca_args) atIndex:0];
        [enc setBuffer:work.batchDownWeights offset:0 atIndex:1];
        [enc setBuffer:work.batchMoeSlots offset:0 atIndex:2];
        if (!qw3_metal_bind_model_tensor(enc, 3, post_conv, 4 * QW3_INK_GPU_VECTOR_BYTES)) return 0;
        [enc setBuffer:work.history[visit] offset:0 atIndex:4];
        [enc setBuffer:work.batchVectors offset:qw3_inkling_batch_slot_offset(work, dst) atIndex:5];
        qw3_inkling_dispatch(enc, QW3_INK_GPU_D);
        int ok = 1;
        return ok;
    }
}

int qw3_metal_inkling_batch_finish(qw3_metal_inkling_session *workspace,
                                   const qw3_metal_projection *output,
                                   uint32_t src, uint32_t n_tokens,
                                   float cap, float *logits) {
    if (!workspace || n_tokens == 0) return 0;
    @autoreleasepool {
        QW3MetalInklingObj *work = (__bridge QW3MetalInklingObj *)workspace->obj;
        if (logits && output) {
            const NSUInteger bytes = (NSUInteger)output->n_out * sizeof(float);
            if (work.logits.length < bytes) {
                work.logits = [g_device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            }
            id<MTLComputeCommandEncoder> enc = qw3_metal_inkling_encoder(work);
            const NSUInteger last_offset = qw3_inkling_batch_slot_offset(work, src) +
                                           (NSUInteger)(n_tokens - 1u) * QW3_INK_GPU_VECTOR_BYTES;
            if (!enc || !work.logits || !qw3_inkling_encode_logits_cap(work, enc, output,
                    work.batchVectors, last_offset, cap, work.logits)) {
                work.batchActive = NO;
                return 0;
            }
            int ok = qw3_metal_inkling_submit(work, "batch_logits");
            work.batchActive = NO;
            if (!ok) return 0;
            memcpy(logits, work.logits.contents, bytes);
            return 1;
        }
        int ok = qw3_metal_inkling_submit(work, "batch_prefill");
        work.batchActive = NO;
        return ok;
    }
}

static int qw3_metal_session_ensure_prefill_buffers(QW3MetalSessionObj *obj,
                                                     uint32_t n_tokens,
                                                     uint64_t x0_bytes,
                                                     uint64_t x1_bytes) {
    if (!obj || n_tokens == 0) return 0;
    const uint64_t token_bytes = (uint64_t)n_tokens * sizeof(uint32_t);
    if (!obj.prefillTokens || obj.prefillTokens.length < token_bytes) {
        obj.prefillTokens = [g_device newBufferWithLength:(NSUInteger)qw3_metal_session_align(token_bytes)
                                                  options:MTLResourceStorageModeShared];
    }
    if (x0_bytes && (!obj.prefillX0 || obj.prefillX0.length < x0_bytes)) {
        obj.prefillX0 = qw3_metal_new_private_buffer(x0_bytes);
    }
    if (x1_bytes && (!obj.prefillX1 || obj.prefillX1.length < x1_bytes)) {
        obj.prefillX1 = qw3_metal_new_private_buffer(x1_bytes);
    }
    const uint64_t x1_f16_bytes = x1_bytes / 2u;
    if (x1_f16_bytes && (!obj.prefillX1F16 || obj.prefillX1F16.length < x1_f16_bytes)) {
        obj.prefillX1F16 = qw3_metal_new_private_buffer(x1_f16_bytes);
    }
    if (!obj.prefillTokens ||
        (x0_bytes && !obj.prefillX0) ||
        (x1_bytes && !obj.prefillX1)) {
        return 0;
    }
    if (n_tokens > obj.prefillCap) obj.prefillCap = n_tokens;
    return 1;
}

static int qw3_metal_session_ensure_prefill_scratch(QW3MetalSessionObj *obj,
                                                     uint32_t n_tokens,
                                                     uint64_t bytes) {
    if (!obj || n_tokens == 0 || bytes == 0) return 0;
    if (!obj.prefillScratch || obj.prefillScratch.length < bytes) {
        if (obj.prefillScratch && [g_pending_cbs count] != 0) {
            if (!qw3_metal_wait_pending_command_buffers("prefill scratch grow")) return 0;
        }
        obj.prefillScratch = qw3_metal_new_private_buffer(bytes);
    }
    if (!obj.prefillScratch) return 0;
    if (n_tokens > obj.prefillCap) obj.prefillCap = n_tokens;
    return 1;
}

static int qw3_metal_session_ensure_router_buffers(QW3MetalSessionObj *obj,
                                                    uint32_t n_slots) {
    if (!obj || n_slots == 0) return 0;
    const uint64_t ids_bytes = (uint64_t)n_slots * sizeof(int32_t);
    const uint64_t weights_bytes = (uint64_t)n_slots * sizeof(float);
    if (!obj.routerIds || obj.routerIds.length < ids_bytes) {
        obj.routerIds = qw3_metal_new_private_buffer(ids_bytes);
    }
    if (!obj.routerWeights || obj.routerWeights.length < weights_bytes) {
        obj.routerWeights = qw3_metal_new_private_buffer(weights_bytes);
    }
    return obj.routerIds && obj.routerWeights;
}

static int qw3_metal_session_ensure_moe_map_buffers(QW3MetalSessionObj *obj,
                                                     uint32_t n_tokens,
                                                     uint32_t n_active,
                                                     uint32_t n_expert,
                                                     uint32_t n_embd,
                                                     uint32_t n_ff,
                                                     int need_gateup,
                                                     int need_down,
                                                     int need_mid_f16) {
    if (!obj || n_tokens == 0 || n_active == 0 ||
        n_expert == 0 || (need_down && n_embd == 0) ||
        (need_gateup && n_ff == 0)) {
        return 0;
    }
    const uint64_t counts_bytes = (uint64_t)n_expert * sizeof(uint32_t);
    const uint64_t pair_ids_bytes =
        (uint64_t)n_expert * (uint64_t)n_tokens * sizeof(int32_t);
    const uint64_t block_ids_bytes =
        (uint64_t)n_expert * (uint64_t)((n_tokens + 31u) / 32u) *
        sizeof(uint32_t);
    const uint64_t block_count_bytes = sizeof(uint32_t);
    const uint64_t dispatch_bytes = 3u * sizeof(uint32_t);
    const uint64_t down_bytes = need_down ?
        (uint64_t)n_tokens * (uint64_t)n_active *
        (uint64_t)n_embd * sizeof(float) : 0;
    const uint64_t gateup_bytes = need_gateup ?
        (uint64_t)n_tokens * (uint64_t)n_active *
        (uint64_t)n_ff * sizeof(float) : 0;
    const uint64_t mid_f16_bytes = need_mid_f16 ?
        (uint64_t)n_tokens * (uint64_t)n_active *
        (uint64_t)n_ff * sizeof(uint16_t) : 0;
    if (!obj.moeExpertCounts || obj.moeExpertCounts.length < counts_bytes) {
        obj.moeExpertCounts = qw3_metal_new_private_buffer(counts_bytes);
    }
    if (!obj.moePairIds || obj.moePairIds.length < pair_ids_bytes) {
        obj.moePairIds = qw3_metal_new_private_buffer(pair_ids_bytes);
    }
    if (!obj.moeBlockCount || obj.moeBlockCount.length < block_count_bytes) {
        obj.moeBlockCount = qw3_metal_new_private_buffer(block_count_bytes);
    }
    if (!obj.moeBlockIds || obj.moeBlockIds.length < block_ids_bytes) {
        obj.moeBlockIds = qw3_metal_new_private_buffer(block_ids_bytes);
    }
    if (!obj.moeBlockDispatchFF ||
        obj.moeBlockDispatchFF.length < dispatch_bytes) {
        obj.moeBlockDispatchFF = qw3_metal_new_private_buffer(dispatch_bytes);
    }
    if (!obj.moeBlockDispatchEmbd ||
        obj.moeBlockDispatchEmbd.length < dispatch_bytes) {
        obj.moeBlockDispatchEmbd = qw3_metal_new_private_buffer(dispatch_bytes);
    }
    if (need_gateup &&
        (!obj.prefillMoeGate || obj.prefillMoeGate.length < gateup_bytes)) {
        obj.prefillMoeGate = qw3_metal_new_private_buffer(gateup_bytes);
    }
    if (need_gateup &&
        (!obj.prefillMoeUp || obj.prefillMoeUp.length < gateup_bytes)) {
        obj.prefillMoeUp = qw3_metal_new_private_buffer(gateup_bytes);
    }
    if (need_mid_f16 &&
        (!obj.prefillMoeMidF16 || obj.prefillMoeMidF16.length < mid_f16_bytes)) {
        obj.prefillMoeMidF16 = qw3_metal_new_private_buffer(mid_f16_bytes);
    }
    if (need_down &&
        (!obj.prefillMoeDown || obj.prefillMoeDown.length < down_bytes)) {
        obj.prefillMoeDown = qw3_metal_new_private_buffer(down_bytes);
    }
    return obj.moeExpertCounts && obj.moePairIds &&
           obj.moeBlockCount && obj.moeBlockIds &&
           obj.moeBlockDispatchFF && obj.moeBlockDispatchEmbd &&
           (!need_gateup || (obj.prefillMoeGate && obj.prefillMoeUp)) &&
           (!need_mid_f16 || obj.prefillMoeMidF16) &&
           (!need_down || obj.prefillMoeDown);
}

qw3_metal_session *qw3_metal_session_create(
        uint32_t ctx_size, const qw3_metal_model_config *config) {
    if (!g_initialized || !g_device || ctx_size == 0 || !config ||
        config->n_layer == 0 || config->n_embd == 0 ||
        config->vocab_size == 0 || config->n_head == 0 ||
        config->n_head_kv == 0 || config->n_head_dim == 0 ||
        config->n_linear_qk_heads == 0 ||
        config->n_linear_v_heads == 0 ||
        config->n_linear_head_dim == 0 || config->n_linear_qkv == 0 ||
        config->n_linear_inner == 0 || config->n_linear_conv_k < 2 ||
        config->full_attn_interval == 0) {
        return NULL;
    }
    const uint32_t vocab_size = config->vocab_size;

    const char *kv_q8_env = getenv("QW3_METAL_KV_Q8_0");
    const BOOL gqa_kv_q8 = kv_q8_env && strcmp(kv_q8_env, "0") != 0;
    const char *kv_f16_env = getenv("QW3_METAL_KV_F16");
    const BOOL gqa_kv_f16 =
        !gqa_kv_q8 && (!kv_f16_env || strcmp(kv_f16_env, "0") != 0);
    const BOOL gqa_split_q8 =
        gqa_kv_q8 && getenv("QW3_METAL_LEGACY_Q8_ATTN") == NULL;
    const char *split_attn_env = getenv("QW3_METAL_GQA_SPLIT_ATTN");
    const BOOL gqa_split_attn =
        !gqa_kv_q8 && (!split_attn_env || strcmp(split_attn_env, "0") != 0);
    const uint32_t gqa_max_q8_splits = !gqa_split_q8 ||
        getenv("QW3_METAL_Q8_SPLIT_32") != NULL ? 32u :
        (getenv("QW3_METAL_Q8_SPLIT_64") != NULL ? 64u :
         (getenv("QW3_METAL_Q8_SPLIT_128") != NULL ? 128u : 256u));
    const uint32_t gqa_max_attn_splits = gqa_split_attn ? 256u : 32u;
    uint32_t metal_full_layers = 0;
    uint32_t metal_linear_layers = 0;
    const uint32_t ngl = qw3_metal_env_n_gpu_layers(config->n_layer);
    if (ngl < config->n_layer && qw3_metal_llama_split_enabled()) {
        qw3_metal_count_layer_types_from(
                                         qw3_metal_llama_split_start(
                                             ngl, config->n_layer,
                                             config->full_attn_interval),
                                         config->n_layer,
                                         config->full_attn_interval,
                                         &metal_full_layers,
                                         &metal_linear_layers);
    } else {
        qw3_metal_count_layer_types_before(ngl, config->n_layer,
                                           config->full_attn_interval,
                                           &metal_full_layers,
                                           &metal_linear_layers);
    }
    const uint64_t gqa_cache_token_bytes = gqa_kv_q8 ?
        (uint64_t)config->n_head_kv * (config->n_head_dim / 32u) * 34ull :
        (gqa_kv_f16 ?
         (uint64_t)config->n_head_kv * config->n_head_dim * sizeof(uint16_t) :
         (uint64_t)config->n_head_kv * config->n_head_dim * sizeof(float));
    const uint64_t gqa_kv_bytes =
        (uint64_t)metal_full_layers * ctx_size *
        gqa_cache_token_bytes;
    const uint64_t gqa_flash_tail_layer_bytes = gqa_kv_f16 ?
        2ull * 32ull * config->n_head_kv * gqa_cache_token_bytes : 0ull;
    const uint64_t gqa_flash_tail_bytes =
        (uint64_t)metal_full_layers * gqa_flash_tail_layer_bytes;
    const uint64_t deltanet_state_bytes =
        (uint64_t)metal_linear_layers * config->n_linear_v_heads *
        config->n_linear_head_dim * config->n_linear_head_dim *
        sizeof(float);
    const uint64_t conv_state_bytes =
        (uint64_t)metal_linear_layers * config->n_linear_qkv *
        (config->n_linear_conv_k - 1u) * sizeof(float);
    const uint64_t logits_bytes = (uint64_t)vocab_size * sizeof(float);
    const uint64_t scratch_bytes = 32ull * config->n_embd * sizeof(float);
    const uint64_t qkv_conv_bytes = (uint64_t)config->n_linear_qkv * sizeof(float);
    const uint64_t qk_norm_bytes =
        (uint64_t)config->n_linear_qk_heads * config->n_linear_head_dim *
        sizeof(float);
    const uint64_t inner_elems = config->n_ff_dense > config->n_linear_inner ?
        config->n_ff_dense : config->n_linear_inner;
    const uint64_t inner_bytes = inner_elems * sizeof(float);
    const uint64_t gqa_q_bytes =
        (uint64_t)config->n_head * config->n_head_dim * sizeof(float);
    const uint64_t gqa_kv_token_bytes =
        (uint64_t)config->n_head_kv * config->n_head_dim * sizeof(float);
    const uint32_t gqa_max_splits =
        gqa_max_q8_splits > gqa_max_attn_splits ?
        gqa_max_q8_splits : gqa_max_attn_splits;
    const uint64_t gqa_attn_partial_bytes = (gqa_split_q8 || gqa_split_attn) ?
        (uint64_t)gqa_max_splits * config->n_head *
            (config->n_head_dim + 2ull) * sizeof(float) :
        0ull;

    QW3MetalSessionObj *obj = [[QW3MetalSessionObj alloc] init];
    obj.ctxSize = ctx_size;
    obj.vocabSize = vocab_size;
    obj.gqaKvQ8 = gqa_kv_q8;
    obj.gqaKvF16 = gqa_kv_f16;
    obj.gqaSplitQ8 = gqa_split_q8;
    obj.gqaSplitAttn = gqa_split_attn;
    obj.gqaMaxQ8Splits = gqa_max_q8_splits;
    obj.gqaMaxAttnSplits = gqa_max_attn_splits;
    obj.metalFullLayers = metal_full_layers;
    obj.metalLinearLayers = metal_linear_layers;
    obj.nEmbd = config->n_embd;
    obj.nHead = config->n_head;
    obj.nHeadKv = config->n_head_kv;
    obj.nHeadDim = config->n_head_dim;
    obj.nLinearQkHeads = config->n_linear_qk_heads;
    obj.nLinearVHeads = config->n_linear_v_heads;
    obj.nLinearHeadDim = config->n_linear_head_dim;
    obj.nLinearQkv = config->n_linear_qkv;
    obj.nLinearInner = config->n_linear_inner;
    obj.nLinearConvK = config->n_linear_conv_k;
    qw3_metal_session_info info = {
        .gqa_kv_bytes = 2 * gqa_kv_bytes,
        .deltanet_state_bytes = deltanet_state_bytes,
        .conv_state_bytes = conv_state_bytes,
        .logits_bytes = logits_bytes,
        .scratch_bytes = scratch_bytes + qkv_conv_bytes + 2 * qk_norm_bytes +
                         2 * inner_bytes + 4 * gqa_q_bytes + 2 * gqa_kv_token_bytes +
                         gqa_attn_partial_bytes + gqa_flash_tail_bytes,
    };
    info.total_bytes = info.gqa_kv_bytes +
                       info.deltanet_state_bytes +
                       info.conv_state_bytes +
                       info.logits_bytes +
                       info.scratch_bytes;
    obj.info = info;

    const char *gqa_layer_buffers_env = getenv("QW3_METAL_GQA_LAYER_BUFFERS");
    const BOOL gqa_layer_buffers = metal_full_layers > 0 &&
        (!gqa_layer_buffers_env || strcmp(gqa_layer_buffers_env, "0") != 0);
    if (gqa_layer_buffers) {
        const uint64_t gqa_layer_bytes =
            (uint64_t)ctx_size * gqa_cache_token_bytes;
        obj.gqaKLayers =
            qw3_metal_new_private_buffer_layers(metal_full_layers,
                                                qw3_metal_alloc_size(gqa_layer_bytes));
        obj.gqaVLayers =
            qw3_metal_new_private_buffer_layers(metal_full_layers,
                                                qw3_metal_alloc_size(gqa_layer_bytes));
    } else {
        obj.gqaK =
            qw3_metal_new_private_buffer(qw3_metal_alloc_size(gqa_kv_bytes));
        obj.gqaV =
            qw3_metal_new_private_buffer(qw3_metal_alloc_size(gqa_kv_bytes));
    }
    if (gqa_flash_tail_layer_bytes > 0 && metal_full_layers > 0) {
        obj.gqaFlashTailLayers =
            qw3_metal_new_private_buffer_layers(
                metal_full_layers,
                qw3_metal_alloc_size(gqa_flash_tail_layer_bytes));
    }
    obj.deltanetState =
        qw3_metal_new_private_buffer(qw3_metal_alloc_size(deltanet_state_bytes));
    obj.convState =
        qw3_metal_new_private_buffer(qw3_metal_alloc_size(conv_state_bytes));
    obj.logits = qw3_metal_new_private_buffer(logits_bytes);
    obj.x0 = qw3_metal_new_private_buffer((uint64_t)config->n_embd * sizeof(float));
    obj.x1 = qw3_metal_new_private_buffer((uint64_t)config->n_embd * sizeof(float));
    obj.scratch = qw3_metal_new_private_buffer(scratch_bytes);
    obj.qkvConv = qw3_metal_new_private_buffer(qkv_conv_bytes);
    obj.qNorm = qw3_metal_new_private_buffer(qk_norm_bytes);
    obj.kNorm = qw3_metal_new_private_buffer(qk_norm_bytes);
    obj.core = qw3_metal_new_private_buffer(inner_bytes);
    obj.inner = qw3_metal_new_private_buffer(inner_bytes);
    obj.gqaTmpQ = qw3_metal_new_private_buffer(gqa_q_bytes);
    obj.gqaTmpK = qw3_metal_new_private_buffer(gqa_kv_token_bytes);
    obj.gqaTokenQ = qw3_metal_new_private_buffer(gqa_q_bytes);
    obj.gqaTokenK = qw3_metal_new_private_buffer(gqa_kv_token_bytes);
    obj.gqaTokenV = qw3_metal_new_private_buffer(gqa_kv_token_bytes);
    obj.gqaTokenGate = qw3_metal_new_private_buffer(gqa_q_bytes);
    if (gqa_attn_partial_bytes > 0) {
        obj.gqaAttnPartial = qw3_metal_new_private_buffer(gqa_attn_partial_bytes);
    }
    obj.routerIds = qw3_metal_new_private_buffer(8ull * sizeof(int32_t));
    obj.routerWeights = qw3_metal_new_private_buffer(8ull * sizeof(float));
    const uint64_t argmax_blocks = ((uint64_t)vocab_size + 255ull) / 256ull;
    obj.argmaxVals = [g_device newBufferWithLength:(NSUInteger)(argmax_blocks * sizeof(float))
                                           options:MTLResourceStorageModeShared];
    obj.argmaxIdxs = [g_device newBufferWithLength:(NSUInteger)(argmax_blocks * sizeof(uint32_t))
                                           options:MTLResourceStorageModeShared];
    obj.argmaxSeen = [g_device newBufferWithLength:(NSUInteger)vocab_size
                                           options:MTLResourceStorageModeShared];

    if (((gqa_layer_buffers && (!obj.gqaKLayers || !obj.gqaVLayers)) ||
         (!gqa_layer_buffers && (!obj.gqaK || !obj.gqaV))) ||
        !obj.deltanetState || !obj.convState ||
        !obj.logits || !obj.x0 || !obj.x1 || !obj.scratch ||
        !obj.qkvConv || !obj.qNorm || !obj.kNorm || !obj.core || !obj.inner ||
        !obj.gqaTmpQ || !obj.gqaTmpK || !obj.gqaTokenQ || !obj.gqaTokenK ||
        !obj.gqaTokenV || !obj.gqaTokenGate || !obj.routerIds ||
        (gqa_kv_f16 && metal_full_layers > 0 && !obj.gqaFlashTailLayers) ||
        ((gqa_split_q8 || gqa_split_attn) && !obj.gqaAttnPartial) ||
        !obj.routerWeights || !obj.argmaxVals || !obj.argmaxIdxs ||
        !obj.argmaxSeen) {
        return NULL;
    }

    qw3_metal_session *s = calloc(1, sizeof(*s));
    if (!s) return NULL;
    s->obj = (__bridge_retained void *)obj;
    if (!qw3_metal_session_clear(s)) {
        qw3_metal_session_free(s);
        return NULL;
    }
    return s;
}

void qw3_metal_session_free(qw3_metal_session *s) {
    if (!s) return;
    if (s->obj) {
        CFBridgingRelease(s->obj);
        s->obj = NULL;
    }
    free(s);
}

int qw3_metal_session_clear(qw3_metal_session *s) {
    if (!s || !s->obj || !g_queue) return 0;
    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const char *force_kv_clear_env = getenv("QW3_METAL_FORCE_KV_CLEAR");
    const int clear_kv =
        force_kv_clear_env && strcmp(force_kv_clear_env, "0") != 0;
    const char *force_prefill_clear_env = getenv("QW3_METAL_FORCE_PREFILL_CLEAR");
    const int clear_prefill =
        force_prefill_clear_env && strcmp(force_prefill_clear_env, "0") != 0;
    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    if (!cb) return 0;
    qw3_metal_close_batch_encoder();
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    if (!blit) return 0;
    if (clear_kv) {
        if (obj.gqaKLayers.count > 0 || obj.gqaVLayers.count > 0) {
            for (id<MTLBuffer> b in obj.gqaKLayers) {
                if (b.length > 0) {
                    [blit fillBuffer:b range:NSMakeRange(0, b.length) value:0];
                }
            }
            for (id<MTLBuffer> b in obj.gqaVLayers) {
                if (b.length > 0) {
                    [blit fillBuffer:b range:NSMakeRange(0, b.length) value:0];
                }
            }
        } else {
            if (obj.gqaK.length > 0) {
                [blit fillBuffer:obj.gqaK range:NSMakeRange(0, obj.gqaK.length) value:0];
            }
            if (obj.gqaV.length > 0) {
                [blit fillBuffer:obj.gqaV range:NSMakeRange(0, obj.gqaV.length) value:0];
            }
        }
    }
    NSArray<id<MTLBuffer>> *buffers = @[
        obj.deltanetState, obj.convState,
        obj.logits, obj.x0, obj.x1, obj.scratch,
        obj.qkvConv, obj.qNorm, obj.kNorm, obj.core, obj.inner,
        obj.gqaTmpQ, obj.gqaTmpK, obj.gqaTokenQ, obj.gqaTokenK,
        obj.gqaTokenV, obj.gqaTokenGate, obj.routerIds, obj.routerWeights
    ];
    for (id<MTLBuffer> b in buffers) {
        if (b.length > 0) {
            [blit fillBuffer:b range:NSMakeRange(0, b.length) value:0];
        }
    }
    if (obj.gqaAttnPartial.length > 0) {
        [blit fillBuffer:obj.gqaAttnPartial
                   range:NSMakeRange(0, obj.gqaAttnPartial.length) value:0];
    }
    if (clear_prefill) {
        if (obj.prefillX0.length > 0) {
            [blit fillBuffer:obj.prefillX0
                       range:NSMakeRange(0, obj.prefillX0.length) value:0];
        }
        if (obj.prefillX1.length > 0) {
            [blit fillBuffer:obj.prefillX1
                       range:NSMakeRange(0, obj.prefillX1.length) value:0];
        }
        if (obj.prefillScratch.length > 0) {
            [blit fillBuffer:obj.prefillScratch
                       range:NSMakeRange(0, obj.prefillScratch.length) value:0];
        }
    }
    [blit endEncoding];
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    obj.pos = 0;
    return cb.status == MTLCommandBufferStatusCompleted;
}

qw3_metal_session_info qw3_metal_session_get_info(qw3_metal_session *s) {
    if (!s || !s->obj) return (qw3_metal_session_info){0};
    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    return obj.info;
}

int qw3_metal_session_get_state_info(qw3_metal_session *s,
                                     qw3_metal_state_info *info) {
    if (!s || !s->obj || !info) return 0;
    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t kv_row_bytes = obj.gqaKvQ8 ?
        (uint64_t)obj.nHeadKv * (obj.nHeadDim / 32u) * 34ull :
        (uint64_t)obj.nHeadKv * obj.nHeadDim *
            (obj.gqaKvF16 ? sizeof(uint16_t) : sizeof(float));
    *info = (qw3_metal_state_info){
        .ctx_size = obj.ctxSize,
        .vocab_size = obj.vocabSize,
        .kv_type = obj.gqaKvQ8 ? 2u : (obj.gqaKvF16 ? 1u : 0u),
        .n_full_layers = obj.metalFullLayers,
        .n_linear_layers = obj.metalLinearLayers,
        .reserved = 0,
        .kv_row_bytes = kv_row_bytes,
        .flash_tail_layer_bytes = obj.gqaKvF16 ?
            2ull * 32ull * obj.nHeadKv * kv_row_bytes : 0ull,
        .deltanet_bytes = (uint64_t)obj.metalLinearLayers *
            obj.nLinearVHeads * obj.nLinearHeadDim *
            obj.nLinearHeadDim * sizeof(float),
        .conv_bytes = (uint64_t)obj.metalLinearLayers * obj.nLinearQkv *
            (obj.nLinearConvK - 1u) * sizeof(float),
        .logits_bytes = (uint64_t)obj.vocabSize * sizeof(float),
    };
    return 1;
}

static int qw3_metal_session_state_span(
        QW3MetalSessionObj *obj, qw3_metal_state_buffer kind,
        uint32_t layer_slot, id<MTLBuffer> *buffer,
        uint64_t *base, uint64_t *length) {
    if (!obj || !buffer || !base || !length) return 0;
    qw3_metal_state_info info;
    qw3_metal_session wrapper = { .obj = (__bridge void *)obj };
    if (!qw3_metal_session_get_state_info(&wrapper, &info)) return 0;

    *buffer = nil;
    *base = 0;
    *length = 0;
    if (kind == QW3_METAL_STATE_GQA_K ||
        kind == QW3_METAL_STATE_GQA_V) {
        const uint64_t layer_bytes = (uint64_t)obj.ctxSize * info.kv_row_bytes;
        id<MTLBuffer> kb = nil;
        id<MTLBuffer> vb = nil;
        NSUInteger layer_offset = 0;
        if (!qw3_metal_gqa_layer_buffers(obj, layer_slot, layer_bytes,
                                         &kb, &vb, &layer_offset)) {
            return 0;
        }
        *buffer = kind == QW3_METAL_STATE_GQA_K ? kb : vb;
        *base = (uint64_t)layer_offset;
        *length = layer_bytes;
        return 1;
    }
    if (kind == QW3_METAL_STATE_GQA_FLASH_TAIL) {
        id<MTLBuffer> tail = qw3_metal_gqa_flash_tail_buffer(obj, layer_slot);
        if (!tail || info.flash_tail_layer_bytes == 0) return 0;
        *buffer = tail;
        *length = info.flash_tail_layer_bytes;
        return tail.length >= *length;
    }
    if (layer_slot != 0) return 0;
    switch (kind) {
        case QW3_METAL_STATE_DELTANET:
            *buffer = obj.deltanetState;
            *length = info.deltanet_bytes;
            break;
        case QW3_METAL_STATE_CONV:
            *buffer = obj.convState;
            *length = info.conv_bytes;
            break;
        case QW3_METAL_STATE_LOGITS:
            *buffer = obj.logits;
            *length = info.logits_bytes;
            break;
        default:
            return 0;
    }
    return *buffer && (*buffer).length >= *length;
}

int qw3_metal_session_read_state(qw3_metal_session *s,
                                 qw3_metal_state_buffer kind,
                                 uint32_t layer_slot, uint64_t offset,
                                 void *out, uint64_t bytes) {
    if (!s || !s->obj || (!out && bytes != 0) || bytes > NSUIntegerMax) return 0;
    if (bytes == 0) return 1;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_synchronize()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    id<MTLBuffer> source = nil;
    uint64_t base = 0;
    uint64_t length = 0;
    if (!qw3_metal_session_state_span(obj, kind, layer_slot,
                                      &source, &base, &length) ||
        offset > length || bytes > length - offset ||
        base > NSUIntegerMax || offset > NSUIntegerMax - base) {
        return 0;
    }

    id<MTLBuffer> staging =
        [g_device newBufferWithLength:(NSUInteger)bytes
                              options:MTLResourceStorageModeShared];
    if (!staging) return 0;
    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    if (!cb) return 0;
    qw3_metal_close_batch_encoder();
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    if (!blit) return 0;
    [blit copyFromBuffer:source sourceOffset:(NSUInteger)(base + offset)
                toBuffer:staging destinationOffset:0 size:(NSUInteger)bytes];
    [blit endEncoding];
    if (!qw3_metal_finish_command_buffer(cb, owned, "state read")) return 0;
    memcpy(out, staging.contents, (size_t)bytes);
    return 1;
}

int qw3_metal_session_write_state(qw3_metal_session *s,
                                  qw3_metal_state_buffer kind,
                                  uint32_t layer_slot, uint64_t offset,
                                  const void *src, uint64_t bytes) {
    if (!s || !s->obj || (!src && bytes != 0) || bytes > NSUIntegerMax) return 0;
    if (bytes == 0) return 1;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_synchronize()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    id<MTLBuffer> destination = nil;
    uint64_t base = 0;
    uint64_t length = 0;
    if (!qw3_metal_session_state_span(obj, kind, layer_slot,
                                      &destination, &base, &length) ||
        offset > length || bytes > length - offset ||
        base > NSUIntegerMax || offset > NSUIntegerMax - base) {
        return 0;
    }

    id<MTLBuffer> staging =
        [g_device newBufferWithLength:(NSUInteger)bytes
                              options:MTLResourceStorageModeShared];
    if (!staging) return 0;
    memcpy(staging.contents, src, (size_t)bytes);
    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    if (!cb) return 0;
    qw3_metal_close_batch_encoder();
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    if (!blit) return 0;
    [blit copyFromBuffer:staging sourceOffset:0 toBuffer:destination
       destinationOffset:(NSUInteger)(base + offset) size:(NSUInteger)bytes];
    [blit endEncoding];
    return qw3_metal_finish_command_buffer(cb, owned, "state write");
}

int qw3_metal_session_embed_q8_0(qw3_metal_session *s, uint64_t tensor_offset,
                                 uint32_t token, uint32_t n_embd,
                                 float *out) {
    if (!s || !s->obj || n_embd == 0 || (n_embd % 32) != 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t out_bytes = (uint64_t)n_embd * sizeof(float);
    if (!obj.x0 || obj.x0.length < out_bytes) return 0;

    const uint64_t row_bytes = (uint64_t)(n_embd / 32) * 34ull;
    const uint64_t row_offset = tensor_offset + (uint64_t)token * row_bytes;
    uint64_t inner = 0;
    id<MTLBuffer> wb = qw3_metal_model_view_for(row_offset, row_bytes, &inner);
    if (!wb) {
        fprintf(stderr, "qw3: Metal session embedding row is outside mapped model views\n");
        return 0;
    }

    struct {
        uint32_t n_embd;
        uint32_t row_bytes;
    } args = { n_embd, (uint32_t)row_bytes };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_embed_q8_0_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wb offset:(NSUInteger)inner atIndex:1];
    [enc setBuffer:obj.x0 offset:0 atIndex:2];
    NSUInteger threads = g_embed_q8_0_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    [enc dispatchThreads:MTLSizeMake(n_embd, 1, 1)
    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);

    id<MTLBuffer> readback = nil;
    if (out) {
        readback = [g_device newBufferWithLength:(NSUInteger)out_bytes
                                         options:MTLResourceStorageModeShared];
        if (!readback) return 0;
        qw3_metal_close_batch_encoder();
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:obj.x0 sourceOffset:0
                    toBuffer:readback destinationOffset:0
                        size:(NSUInteger)out_bytes];
        [blit endEncoding];
    }

    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal session embedding command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    if (out) memcpy(out, readback.contents, (size_t)out_bytes);
    return 1;
}

int qw3_metal_session_embed_k(qw3_metal_session *s, uint64_t tensor_offset,
        uint32_t type, uint32_t token, uint32_t n_embd, float *out) {
    if (type != 10u && type != 11u) return 0;
    if (!s || !s->obj || n_embd == 0 || (n_embd % 256u) != 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t out_bytes = (uint64_t)n_embd * sizeof(float);
    if (!obj.x0 || obj.x0.length < out_bytes) return 0;

    const uint64_t row_bytes = (uint64_t)(n_embd / 256u) * (type == 10u ? 84ull : 110ull);
    const uint64_t row_offset = tensor_offset + (uint64_t)token * row_bytes;
    uint64_t inner = 0;
    id<MTLBuffer> wb = qw3_metal_model_view_for(row_offset, row_bytes, &inner);
    if (!wb) {
        fprintf(stderr,
                "qw3: Metal K-quant embedding row is outside mapped model views\n");
        return 0;
    }

    struct { uint32_t n_embd, type; } args = { n_embd, type };
    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_embed_q3_k_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wb offset:(NSUInteger)inner atIndex:1];
    [enc setBuffer:obj.x0 offset:0 atIndex:2];
    NSUInteger threads = g_embed_q3_k_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    [enc dispatchThreads:MTLSizeMake(n_embd, 1, 1)
    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);

    id<MTLBuffer> readback = nil;
    if (out) {
        readback = [g_device newBufferWithLength:(NSUInteger)out_bytes
                                         options:MTLResourceStorageModeShared];
        if (!readback) return 0;
        qw3_metal_close_batch_encoder();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:obj.x0 sourceOffset:0
                    toBuffer:readback destinationOffset:0
                        size:(NSUInteger)out_bytes];
        [blit endEncoding];
    }

    if (!qw3_metal_finish_command_buffer(cb, owned, "K-quant embedding")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal K-quant embedding command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    if (out) memcpy(out, readback.contents, (size_t)out_bytes);
    return 1;
}

int qw3_metal_session_embed_q3_k(qw3_metal_session *s, uint64_t tensor_offset,
                                 uint32_t token, uint32_t n_embd,
                                 float *out) {
    return qw3_metal_session_embed_k(s, tensor_offset, 11u, token, n_embd, out);
}

int qw3_metal_session_batch_embed_q8_0(qw3_metal_session *s,
                                       uint64_t tensor_offset,
                                       const uint32_t *tokens,
                                       uint32_t n_tokens,
                                       uint32_t n_embd) {
    if (!s || !s->obj || !tokens || n_tokens == 0 ||
        n_embd == 0 || (n_embd % 32) != 0) {
        return 0;
    }
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t row_bytes = (uint64_t)(n_embd / 32u) * 34ull;
    const uint64_t out_bytes = (uint64_t)n_tokens * n_embd * sizeof(float);
    if (!qw3_metal_session_ensure_prefill_buffers(obj, n_tokens,
                                                  out_bytes, 0)) {
        return 0;
    }
    memcpy(obj.prefillTokens.contents, tokens,
           (size_t)n_tokens * sizeof(uint32_t));

    const uint64_t tensor_bytes = row_bytes * (uint64_t)obj.vocabSize;
    uint64_t inner = 0;
    id<MTLBuffer> wb = qw3_metal_model_view_for(tensor_offset,
                                                tensor_bytes, &inner);
    if (!wb) {
        fprintf(stderr, "qw3: Metal batch embedding tensor is outside mapped model views\n");
        return 0;
    }

    struct {
        uint32_t n_embd;
        uint32_t row_bytes;
        uint32_t n_tokens;
    } args = { n_embd, (uint32_t)row_bytes, n_tokens };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_embed_q8_0_batch_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wb offset:(NSUInteger)inner atIndex:1];
    [enc setBuffer:obj.prefillTokens offset:0 atIndex:2];
    [enc setBuffer:obj.prefillX0 offset:0 atIndex:3];
    NSUInteger threads = g_embed_q8_0_batch_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    [enc dispatchThreads:MTLSizeMake((NSUInteger)n_tokens * n_embd, 1, 1)
    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal batch embedding command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    return 1;
}

int qw3_metal_session_batch_embed_k(qw3_metal_session *s, uint64_t tensor_offset,
        uint32_t type, const uint32_t *tokens, uint32_t n_tokens, uint32_t n_embd) {
    if (type != 10u && type != 11u) return 0;
    if (!s || !s->obj || !tokens || n_tokens == 0 || n_embd == 0 ||
        (n_embd % 256u) != 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t row_bytes = (uint64_t)(n_embd / 256u) * (type == 10u ? 84ull : 110ull);
    const uint64_t out_bytes = (uint64_t)n_tokens * n_embd * sizeof(float);
    if (!qw3_metal_session_ensure_prefill_buffers(obj, n_tokens,
                                                  out_bytes, 0)) return 0;
    memcpy(obj.prefillTokens.contents, tokens,
           (size_t)n_tokens * sizeof(uint32_t));
    uint64_t inner = 0;
    id<MTLBuffer> wb = qw3_metal_model_view_for(
        tensor_offset, row_bytes * (uint64_t)obj.vocabSize, &inner);
    if (!wb) return 0;
    struct { uint32_t n_embd, row_bytes, n_tokens, type; } args = {
        n_embd, (uint32_t)row_bytes, n_tokens, type
    };
    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_embed_q3_k_batch_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wb offset:(NSUInteger)inner atIndex:1];
    [enc setBuffer:obj.prefillTokens offset:0 atIndex:2];
    [enc setBuffer:obj.prefillX0 offset:0 atIndex:3];
    NSUInteger threads = g_embed_q3_k_batch_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    [enc dispatchThreads:MTLSizeMake((NSUInteger)n_tokens * n_embd, 1, 1)
    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    return qw3_metal_finish_command_buffer(cb, owned, "batch K-quant embedding");
}

int qw3_metal_session_batch_embed_q3_k(qw3_metal_session *s,
                                      uint64_t tensor_offset,
                                      const uint32_t *tokens,
                                      uint32_t n_tokens,
                                      uint32_t n_embd) {
    return qw3_metal_session_batch_embed_k(s, tensor_offset, 11u, tokens, n_tokens, n_embd);
}

static int qw3_metal_dense_batch_prepare_map(QW3MetalSessionObj *obj,
                                              uint32_t n_tokens) {
    if (obj.denseBatchCount && obj.denseBatchPairIds && obj.denseBatchBlockIds &&
        obj.denseBatchPairIds.length >= (uint64_t)n_tokens * sizeof(int32_t) &&
        *(uint32_t *)obj.denseBatchCount.contents == n_tokens) {
        return 1;
    }
    if (!obj.denseBatchCount) {
        obj.denseBatchCount = [g_device newBufferWithLength:sizeof(uint32_t)
                       options:MTLResourceStorageModeShared];
    }
    if (!obj.denseBatchPairIds ||
        obj.denseBatchPairIds.length < (uint64_t)n_tokens * sizeof(int32_t)) {
        obj.denseBatchPairIds = [g_device newBufferWithLength:
            (NSUInteger)n_tokens * sizeof(int32_t)
            options:MTLResourceStorageModeShared];
    }
    if (!obj.denseBatchBlockIds) {
        obj.denseBatchBlockIds = [g_device newBufferWithLength:sizeof(uint32_t)
                         options:MTLResourceStorageModeShared];
    }
    if (!obj.denseBatchCount || !obj.denseBatchPairIds ||
        !obj.denseBatchBlockIds) return 0;
    *(uint32_t *)obj.denseBatchCount.contents = n_tokens;
    int32_t *pair_ids = (int32_t *)obj.denseBatchPairIds.contents;
    for (uint32_t i = 0; i < n_tokens; i++) pair_ids[i] = (int32_t)i;
    *(uint32_t *)obj.denseBatchBlockIds.contents = 0;
    return 1;
}

/* Validated on the base M5. Zero restores the compact prefill path. */
int qw3_metal_dense_prefill_fast_enabled(uint32_t n_tokens) {
#ifdef QW3_PRIVATE_ORDINARY_PREFILL_BASELINE
    (void)n_tokens;
    return 0;
#else
    const char *env = getenv("QW3_METAL_DENSE_PREFILL_FAST");
    return n_tokens >= 16u && strcmp(g_device_name, "Apple M5") == 0 &&
        (!env || strcmp(env, "0") != 0);
#endif
}

int qw3_metal_dense_prefill_strided_enabled(uint32_t type, uint32_t n_tokens) {
    if (!qw3_metal_dense_prefill_fast_enabled(n_tokens)) return 0;
    switch (type) {
        case 10: return g_matmul_q2_k_batch4_pipeline != nil;
        case 11: return g_matmul_q3_k_batch4_pipeline != nil;
        case 12: case 13: return g_matmul_q4_q5_k_mpp_pipeline != nil;
        case 14: return g_matmul_q6_k_mpp_pipeline != nil;
        case 16: return g_matmul_iq2_xxs_mpp_pipeline != nil;
        case 17: return g_matmul_iq2_xs_mpp_pipeline != nil;
        case 18: return g_matmul_iq3_xxs_batch4_pipeline != nil;
        case 19: case 29: return g_matmul_iq1_mpp_pipeline != nil;
        case 20: return g_matmul_iq4_nl_mpp_pipeline != nil;
        case 21: return g_matmul_iq3_s_mpp_pipeline != nil;
        case 22: return g_matmul_iq2_s_batch4_pipeline != nil;
        case 23: return g_matmul_iq4_xs_mpp_pipeline != nil;
        default: return 0;
    }
}

static int qw3_metal_dense_f16_x1_enabled(uint32_t n_tokens) {
    const char *env = getenv("QW3_METAL_DENSE_PREFILL_F16_ACT");
    if (env && strcmp(env, "0") == 0) return 0;
    return g_metal4_tensor_api_enabled &&
        n_tokens >= 128u && (n_tokens % 128u) == 0u &&
        qw3_metal_staged128_enabled() &&
        g_rmsnorm_weight_f32_rows_to_f16_pipeline != nil &&
        g_residual_rmsnorm_batch_update_x0_f16_pipeline != nil;
}

static int qw3_metal_dense_type_has_f16_staged128(uint32_t type, uint32_t n_tokens) {
    if (!qw3_metal_dense_f16_x1_enabled(n_tokens)) return 0;
    switch (type) {
        case 10u: return g_matmul_q2_k_mpp_staged128_f16_pipeline != nil && getenv("QW3_METAL_Q2_K_BATCH4") == NULL;
        case 11u: return g_matmul_q3_k_mpp_staged128_f16_pipeline != nil && getenv("QW3_METAL_Q3_K_BATCH4") == NULL;
        case 12u: case 13u: return g_matmul_q4_q5_k_mpp_staged128_f16_pipeline != nil;
        case 14u: return g_matmul_q6_k_mpp_staged128_f16_pipeline != nil;
        case 16u: return g_matmul_iq2_xxs_mpp_staged128_f16_pipeline != nil;
        case 17u: return g_matmul_iq2_xs_mpp_staged128_f16_pipeline != nil;
        case 18u: return g_matmul_iq3_xxs_mpp_staged128_f16_pipeline != nil && getenv("QW3_METAL_IQ3_XXS_BATCH4") == NULL;
        case 19u: case 29u: return g_matmul_iq1_mpp_staged128_f16_pipeline != nil;
        case 21u: {
            const char *k64_env = getenv("QW3_METAL_DENSE_PREFILL_K64");
            return g_matmul_iq3_s_mpp_staged128_k64_f16_pipeline != nil &&
                (!k64_env || strcmp(k64_env, "0") != 0);
        }
        case 22u: return g_matmul_iq2_s_mpp_staged128_f16_pipeline != nil && getenv("QW3_METAL_IQ2_S_BATCH4") == NULL;
        case 23u: return g_matmul_iq4_xs_mpp_staged128_f16_pipeline != nil;
        default: return 0;
    }
}

/* The mapped MoE kernels also handle a single expert with identity pair IDs. */
static int qw3_metal_encode_dense_batch_matmul_strided_ex(
    QW3MetalSessionObj *obj, id<MTLCommandBuffer> cb,
    uint64_t tensor_offset, uint32_t tensor_type, uint32_t n_tokens,
    uint32_t n_in, uint32_t n_out, id<MTLBuffer> src, id<MTLBuffer> dst,
    uint32_t in_offset, uint32_t in_stride,
    uint32_t out_offset, uint32_t out_stride, int src_is_f16) {
    if (!obj || !cb || !src || !dst || !n_tokens || !n_in || !n_out ||
        (n_in % 256u) != 0 ||
        (tensor_type != 10u && tensor_type != 11u && tensor_type != 12u &&
         tensor_type != 13u && tensor_type != 14u &&
         tensor_type != 16u && tensor_type != 17u &&
         tensor_type != 18u && tensor_type != 19u && tensor_type != 20u &&
         tensor_type != 21u && tensor_type != 22u &&
         tensor_type != 23u && tensor_type != 29u)) return 0;
    if (in_offset > in_stride || n_in > in_stride - in_offset ||
        out_offset > out_stride || n_out > out_stride - out_offset) return 0;
    const uint32_t staged_tiles = 1u + (n_tokens - 1u) / 128u;
    const uint64_t x_bytes = ((uint64_t)(n_tokens - 1u) * in_stride +
                             in_offset + n_in) * (src_is_f16 ? sizeof(uint16_t) : sizeof(float));
    const uint64_t out_bytes = ((uint64_t)(n_tokens - 1u) * out_stride +
                               out_offset + n_out) * sizeof(float);
    const uint64_t row_bytes = tensor_type == 20u ?
        (uint64_t)(n_in / 32u) * 18ull : (uint64_t)(n_in / 256u) *
        (tensor_type == 10u ? 84ull :
         tensor_type == 11u ? 110ull :
         tensor_type == 12u ? 144ull :
         tensor_type == 13u ? 176ull :
         tensor_type == 14u ? 210ull :
         tensor_type == 16u ? 66ull :
         tensor_type == 17u ? 74ull :
         tensor_type == 19u ? 50ull : tensor_type == 29u ? 56ull :
         tensor_type == 18u ? 98ull :
         tensor_type == 21u ? 110ull :
         tensor_type == 22u ? 82ull : 136ull);
    const uint64_t weight_bytes = row_bytes * n_out;
    if (row_bytes > UINT32_MAX || weight_bytes > UINT32_MAX ||
        src.length < x_bytes || dst.length < out_bytes ||
        !obj.denseBatchCount || !obj.denseBatchPairIds ||
        !obj.denseBatchBlockIds) return 0;
    uint64_t inner = 0;
    id<MTLBuffer> weights = qw3_metal_model_view_for(
        tensor_offset, weight_bytes, &inner);
    if (tensor_type == 12u || tensor_type == 13u) {
        if (!weights || !g_matmul_q4_q5_k_mpp_pipeline ||
            n_tokens < 16u) return 0;
        struct {
            uint32_t n_in, n_out, row_bytes, n_tokens;
            uint32_t in_offset, in_stride, out_offset, out_stride;
            uint32_t is_q5;
        } args = {n_in, n_out, (uint32_t)row_bytes, n_tokens,
                  in_offset, in_stride, out_offset, out_stride, tensor_type == 13u};
        const int use_staged128 = qw3_metal_dense_staged_rows(n_tokens) &&
            g_matmul_q4_q5_k_mpp_staged128_pipeline &&
            qw3_metal_staged128_enabled();
        id<MTLComputePipelineState> pipe = (src_is_f16 && use_staged128 && g_matmul_q4_q5_k_mpp_staged128_f16_pipeline) ?
            g_matmul_q4_q5_k_mpp_staged128_f16_pipeline :
            (use_staged128 ? g_matmul_q4_q5_k_mpp_staged128_pipeline : g_matmul_q4_q5_k_mpp_pipeline);
        if (src_is_f16 && pipe != g_matmul_q4_q5_k_mpp_staged128_f16_pipeline) return 0;
        id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
        [enc setComputePipelineState:pipe];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:weights offset:(NSUInteger)inner atIndex:1];
        [enc setBuffer:src offset:0 atIndex:2];
        [enc setBuffer:dst offset:0 atIndex:3];
        [enc setThreadgroupMemoryLength:8192u atIndex:0];
        [enc dispatchThreadgroups:
             MTLSizeMake(use_staged128 ? staged_tiles :
                         (n_tokens + 63u) / 64u,
                         (n_out + 63u) / 64u, 1u)
             threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        qw3_metal_end_compute_encoder(cb, enc);
        return 1;
    }
    if (tensor_type == 11u) {
        if (!weights || !g_matmul_q3_k_batch4_pipeline) return 0;
        const int use_mpp = n_tokens >= 16u &&
            g_matmul_q3_k_mpp_pipeline &&
            getenv("QW3_METAL_Q3_K_BATCH4") == NULL;
        const int use_staged128 = use_mpp && qw3_metal_dense_staged_rows(n_tokens) &&
            g_matmul_q3_k_mpp_staged128_pipeline &&
            qw3_metal_staged128_enabled();
        id<MTLComputePipelineState> pipe = (src_is_f16 && use_staged128 && g_matmul_q3_k_mpp_staged128_f16_pipeline) ?
            g_matmul_q3_k_mpp_staged128_f16_pipeline :
            (use_staged128 ? g_matmul_q3_k_mpp_staged128_pipeline :
             (use_mpp ? g_matmul_q3_k_mpp_pipeline : g_matmul_q3_k_batch4_pipeline));
        if (src_is_f16 && pipe != g_matmul_q3_k_mpp_staged128_f16_pipeline) return 0;
        struct {
            uint32_t n_in, n_out, row_bytes, n_tokens;
            uint32_t in_offset, in_stride, out_offset, out_stride;
        } args = {n_in, n_out, (uint32_t)row_bytes, n_tokens,
                  in_offset, in_stride, out_offset, out_stride};
        id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
        [enc setComputePipelineState:pipe];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:weights offset:(NSUInteger)inner atIndex:1];
        [enc setBuffer:src offset:0 atIndex:2];
        [enc setBuffer:dst offset:0 atIndex:3];
        if (use_mpp) [enc setThreadgroupMemoryLength:8192u atIndex:0];
        [enc dispatchThreadgroups:use_staged128 ?
             MTLSizeMake(staged_tiles, (n_out + 63u) / 64u, 1u) : (use_mpp ?
             MTLSizeMake((n_tokens + 63u) / 64u, (n_out + 63u) / 64u, 1u) :
             MTLSizeMake((n_out + 3u) / 4u, (n_tokens + 3u) / 4u, 1u)
             )
             threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        qw3_metal_end_compute_encoder(cb, enc);
        return 1;
    }
    if (tensor_type == 10u) {
        if (!weights || !g_matmul_q2_k_batch4_pipeline) return 0;
        const int use_mpp = n_tokens >= 16u &&
            g_matmul_q2_k_mpp_pipeline &&
            getenv("QW3_METAL_Q2_K_BATCH4") == NULL;
        const int use_staged128 = use_mpp && qw3_metal_dense_staged_rows(n_tokens) &&
            g_matmul_q2_k_mpp_staged128_pipeline &&
            qw3_metal_staged128_enabled();
        id<MTLComputePipelineState> pipe = (src_is_f16 && use_staged128 && g_matmul_q2_k_mpp_staged128_f16_pipeline) ?
            g_matmul_q2_k_mpp_staged128_f16_pipeline :
            (use_staged128 ? g_matmul_q2_k_mpp_staged128_pipeline :
             (use_mpp ? g_matmul_q2_k_mpp_pipeline : g_matmul_q2_k_batch4_pipeline));
        if (src_is_f16 && pipe != g_matmul_q2_k_mpp_staged128_f16_pipeline) return 0;
        struct {
            uint32_t n_in, n_out, row_bytes, n_tokens;
            uint32_t in_offset, in_stride, out_offset, out_stride;
        } args = {n_in, n_out, (uint32_t)row_bytes, n_tokens,
                  in_offset, in_stride, out_offset, out_stride};
        id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
        [enc setComputePipelineState:pipe];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:weights offset:(NSUInteger)inner atIndex:1];
        [enc setBuffer:src offset:0 atIndex:2];
        [enc setBuffer:dst offset:0 atIndex:3];
        if (use_mpp) [enc setThreadgroupMemoryLength:8192u atIndex:0];
        [enc dispatchThreadgroups:use_staged128 ?
             MTLSizeMake(staged_tiles, (n_out + 63u) / 64u, 1u) : (use_mpp ?
             MTLSizeMake((n_tokens + 63u) / 64u, (n_out + 63u) / 64u, 1u) :
             MTLSizeMake((n_out + 3u) / 4u, (n_tokens + 3u) / 4u, 1u))
             threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        qw3_metal_end_compute_encoder(cb, enc);
        return 1;
    }
    if (tensor_type == 20u) {
        if (src_is_f16 || !weights || !g_matmul_iq4_nl_mpp_pipeline ||
            n_tokens < 16u) return 0;
        struct {
            uint32_t n_in, n_out, row_bytes, n_tokens;
            uint32_t in_offset, in_stride, out_offset, out_stride;
        } args = {n_in, n_out, (uint32_t)row_bytes, n_tokens,
                  in_offset, in_stride, out_offset, out_stride};
        id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
        [enc setComputePipelineState:g_matmul_iq4_nl_mpp_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:weights offset:(NSUInteger)inner atIndex:1];
        [enc setBuffer:src offset:0 atIndex:2];
        [enc setBuffer:dst offset:0 atIndex:3];
        [enc setThreadgroupMemoryLength:8192u atIndex:0];
        [enc dispatchThreadgroups:
             MTLSizeMake((n_tokens + 63u) / 64u, (n_out + 63u) / 64u, 1u)
             threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        qw3_metal_end_compute_encoder(cb, enc);
        return 1;
    }
    if (tensor_type == 14u) {
        if (!weights || !g_matmul_q6_k_mpp_pipeline ||
            n_tokens < 16u) return 0;
        const bool s128 = qw3_metal_dense_staged_rows(n_tokens) &&
            g_matmul_q6_k_mpp_staged128_pipeline && qw3_metal_staged128_enabled();
        id<MTLComputePipelineState> pipe = (src_is_f16 && s128 && g_matmul_q6_k_mpp_staged128_f16_pipeline) ?
            g_matmul_q6_k_mpp_staged128_f16_pipeline :
            (s128 ? g_matmul_q6_k_mpp_staged128_pipeline : g_matmul_q6_k_mpp_pipeline);
        if (src_is_f16 && pipe != g_matmul_q6_k_mpp_staged128_f16_pipeline) return 0;
        struct {
            uint32_t n_in, n_out, row_bytes, n_tokens;
            uint32_t in_offset, in_stride, out_offset, out_stride;
        } args = {n_in, n_out, (uint32_t)row_bytes, n_tokens,
                  in_offset, in_stride, out_offset, out_stride};
        id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
        [enc setComputePipelineState:pipe];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:weights offset:(NSUInteger)inner atIndex:1];
        [enc setBuffer:src offset:0 atIndex:2];
        [enc setBuffer:dst offset:0 atIndex:3];
        [enc setThreadgroupMemoryLength:8192u atIndex:0];
        [enc dispatchThreadgroups:
             MTLSizeMake(s128 ? (n_tokens + 127u) / 128u : (n_tokens + 63u) / 64u, (n_out + 63u) / 64u, 1u)
             threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        qw3_metal_end_compute_encoder(cb, enc);
        return 1;
    }
    const bool iq1 = tensor_type == 19u || tensor_type == 29u;
    if (iq1 || tensor_type == 16u || tensor_type == 17u) {
        id<MTLBuffer> signs = nil, grid = nil;
        id<MTLComputePipelineState> base_pipeline = g_matmul_iq1_mpp_pipeline;
        id<MTLComputePipelineState> staged_pipeline = src_is_f16 ?
            g_matmul_iq1_mpp_staged128_f16_pipeline : g_matmul_iq1_mpp_staged128_pipeline;
        if (!iq1) {
            base_pipeline = tensor_type == 16u ?
                g_matmul_iq2_xxs_mpp_pipeline : g_matmul_iq2_xs_mpp_pipeline;
            staged_pipeline = tensor_type == 16u ?
                (src_is_f16 ? g_matmul_iq2_xxs_mpp_staged128_f16_pipeline : g_matmul_iq2_xxs_mpp_staged128_pipeline) :
                (src_is_f16 ? g_matmul_iq2_xs_mpp_staged128_f16_pipeline : g_matmul_iq2_xs_mpp_staged128_pipeline);
        }
        const int use_staged128 = qw3_metal_dense_staged_rows(n_tokens) &&
            staged_pipeline && qw3_metal_staged128_enabled();
        if (src_is_f16 && !use_staged128) return 0;
        id<MTLComputePipelineState> pipeline = use_staged128 ? staged_pipeline : base_pipeline;
        if (!weights || !pipeline || n_tokens < 16u ||
            !qw3_metal_dense_iq_buffers(&signs,
                tensor_type == 17u ? &grid : NULL, NULL, NULL)) return 0;
        if (iq1) grid = g_iq1_grid_buffer;
        if (tensor_type == 16u) grid = g_iq2xxs_kgrid_buffer;
        if (!grid) return 0;
        struct {
            uint32_t n_in, n_out, row_bytes, n_tokens;
            uint32_t in_offset, in_stride, out_offset, out_stride;
        } args = {n_in, n_out, (uint32_t)row_bytes, n_tokens,
                  in_offset, in_stride, out_offset, out_stride};
        id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:weights offset:(NSUInteger)inner atIndex:1];
        [enc setBuffer:src offset:0 atIndex:2];
        [enc setBuffer:dst offset:0 atIndex:3];
        [enc setBuffer:grid offset:0 atIndex:4];
        [enc setBuffer:signs offset:0 atIndex:5];
        [enc setThreadgroupMemoryLength:8192u atIndex:0];
        [enc dispatchThreadgroups:use_staged128 ?
             MTLSizeMake(staged_tiles, (n_out + 63u) / 64u, 1u) :
             MTLSizeMake((n_tokens + 63u) / 64u, (n_out + 63u) / 64u, 1u)
             threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        qw3_metal_end_compute_encoder(cb, enc);
        return 1;
    }
    if (tensor_type == 18u || tensor_type == 22u) {
        id<MTLBuffer> grid = nil;
        id<MTLBuffer> signs = nil;
        const int use_mpp = n_tokens >= 16u &&
            (tensor_type == 18u ?
             (g_matmul_iq3_xxs_mpp_pipeline &&
              getenv("QW3_METAL_IQ3_XXS_BATCH4") == NULL) :
             (g_matmul_iq2_s_mpp_pipeline &&
              getenv("QW3_METAL_IQ2_S_BATCH4") == NULL));
        id<MTLComputePipelineState> pipeline = use_mpp ?
            (tensor_type == 18u ? g_matmul_iq3_xxs_mpp_pipeline :
                                  g_matmul_iq2_s_mpp_pipeline) :
            (tensor_type == 18u ? g_matmul_iq3_xxs_batch4_pipeline :
                                  g_matmul_iq2_s_batch4_pipeline);
        if (!use_mpp && qw3_metal_dense_short_vector_enabled(n_tokens, n_in, n_out)) {
            id<MTLComputePipelineState> short_pipeline = tensor_type == 18u ?
                g_matmul_iq3_xxs_short_pipeline : g_matmul_iq2_s_short_pipeline;
            if (short_pipeline && short_pipeline.maxTotalThreadsPerThreadgroup >= 128u)
                pipeline = short_pipeline;
        }
        const int use_staged128 = tensor_type == 18u && use_mpp &&
            qw3_metal_dense_staged_rows(n_tokens) &&
            (src_is_f16 ? g_matmul_iq3_xxs_mpp_staged128_f16_pipeline : g_matmul_iq3_xxs_mpp_staged128_pipeline) &&
            qw3_metal_staged128_enabled();
        const int use_iq2s_staged128 = tensor_type == 22u && use_mpp &&
            qw3_metal_dense_staged_rows(n_tokens) &&
            (src_is_f16 ? g_matmul_iq2_s_mpp_staged128_f16_pipeline : g_matmul_iq2_s_mpp_staged128_pipeline) &&
            qw3_metal_staged128_enabled();
        if (src_is_f16 && !use_staged128 && !use_iq2s_staged128) return 0;
        if (use_staged128)
            pipeline = src_is_f16 ? g_matmul_iq3_xxs_mpp_staged128_f16_pipeline :
                                    g_matmul_iq3_xxs_mpp_staged128_pipeline;
        else if (use_iq2s_staged128)
            pipeline = src_is_f16 ? g_matmul_iq2_s_mpp_staged128_f16_pipeline :
                                    g_matmul_iq2_s_mpp_staged128_pipeline;
        if (!weights || !pipeline ||
            !qw3_metal_dense_iq_buffers(tensor_type == 18u ? &signs : NULL,
                NULL, tensor_type == 22u ? &grid : NULL,
                tensor_type == 18u ? &grid : NULL)) return 0;
        if (use_staged128) {
            grid = qw3_metal_iq3xxs_expanded_kgrid_buffer();
            if (!grid) return 0;
        }
        struct {
            uint32_t n_in, n_out, row_bytes, n_tokens;
            uint32_t in_offset, in_stride, out_offset, out_stride;
        } args = {n_in, n_out, (uint32_t)row_bytes, n_tokens,
                  in_offset, in_stride, out_offset, out_stride};
        id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:weights offset:(NSUInteger)inner atIndex:1];
        [enc setBuffer:src offset:0 atIndex:2];
        [enc setBuffer:dst offset:0 atIndex:3];
        [enc setBuffer:grid offset:0 atIndex:4];
        if (tensor_type == 18u)
            [enc setBuffer:signs offset:0 atIndex:5];
        if (use_mpp) [enc setThreadgroupMemoryLength:8192u atIndex:0];
        [enc dispatchThreadgroups:(use_staged128 || use_iq2s_staged128) ?
             MTLSizeMake(staged_tiles, (n_out + 63u) / 64u, 1u) : (use_mpp ?
             MTLSizeMake((n_tokens + 63u) / 64u, (n_out + 63u) / 64u, 1u) :
             MTLSizeMake((n_out + 3u) / 4u, (n_tokens + 3u) / 4u, 1u)
             )
             threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        qw3_metal_end_compute_encoder(cb, enc);
        return 1;
    }
    if (tensor_type == 23u && n_tokens >= 16u &&
        g_matmul_iq4_xs_mpp_pipeline) {
        const int use_staged128 = qw3_metal_dense_staged_rows(n_tokens) &&
            (src_is_f16 ? g_matmul_iq4_xs_mpp_staged128_f16_pipeline : g_matmul_iq4_xs_mpp_staged128_pipeline) &&
            qw3_metal_staged128_enabled();
        if (src_is_f16 && !use_staged128) return 0;
        struct {
            uint32_t n_in, n_out, row_bytes, n_tokens;
            uint32_t in_offset, in_stride, out_offset, out_stride;
        } direct_args = {n_in, n_out, (uint32_t)row_bytes, n_tokens,
                         in_offset, in_stride, out_offset, out_stride};
        id<MTLComputeCommandEncoder> direct =
            qw3_metal_compute_encoder(cb);
        id<MTLComputePipelineState> selected_pipeline = use_staged128 ?
            (src_is_f16 ? g_matmul_iq4_xs_mpp_staged128_f16_pipeline : g_matmul_iq4_xs_mpp_staged128_pipeline) :
            g_matmul_iq4_xs_mpp_pipeline;
        const uint32_t columns = use_staged128 ?
            QW3_METAL_STAGED128_COLUMNS(selected_pipeline) : 64u;
        const uint32_t threads = use_staged128 ?
            QW3_METAL_STAGED128_THREADS(selected_pipeline) : 128u;
        [direct setComputePipelineState:selected_pipeline];
        [direct setBytes:&direct_args length:sizeof(direct_args) atIndex:0];
        [direct setBuffer:weights offset:(NSUInteger)inner atIndex:1];
        [direct setBuffer:src offset:0 atIndex:2];
        [direct setBuffer:dst offset:0 atIndex:3];
        [direct setThreadgroupMemoryLength:8192u atIndex:0];
        [direct dispatchThreadgroups:
            MTLSizeMake(use_staged128 ? staged_tiles :
                        (n_tokens + 63u) / 64u,
                        (n_out + columns - 1u) / columns, 1u)
            threadsPerThreadgroup:MTLSizeMake(threads, 1u, 1u)];
        qw3_metal_end_compute_encoder(cb, direct);
        return 1;
    }
    id<MTLBuffer> kgrid = tensor_type == 21u ?
        qw3_metal_iq3s_expanded_kgrid_buffer() : nil;
    if (!weights || (tensor_type == 21u && !kgrid)) return 0;
    if (tensor_type == 21u && n_tokens >= 16u &&
        g_matmul_iq3_s_mpp_pipeline) {
        const int use_staged128 = qw3_metal_dense_staged_rows(n_tokens) &&
            g_matmul_iq3_s_mpp_staged128_pipeline &&
            qw3_metal_staged128_enabled();
        struct {
            uint32_t n_in, n_out, row_bytes, n_tokens;
            uint32_t in_offset, in_stride, out_offset, out_stride;
        } direct_args = {n_in, n_out, (uint32_t)row_bytes, n_tokens,
                         in_offset, in_stride, out_offset, out_stride};
        id<MTLComputeCommandEncoder> direct =
            qw3_metal_compute_encoder(cb);
        id<MTLComputePipelineState> selected_pipeline = use_staged128 ?
            g_matmul_iq3_s_mpp_staged128_pipeline :
            g_matmul_iq3_s_mpp_pipeline;
        const char *k64_env = getenv("QW3_METAL_DENSE_PREFILL_K64");
        if (use_staged128 &&
            qw3_metal_dense_prefill_fast_enabled(n_tokens) &&
            (!k64_env || strcmp(k64_env, "0") != 0)) {
            if (src_is_f16 && g_matmul_iq3_s_mpp_staged128_k64_f16_pipeline)
                selected_pipeline = g_matmul_iq3_s_mpp_staged128_k64_f16_pipeline;
            else if (!src_is_f16 && g_matmul_iq3_s_mpp_staged128_k64_pipeline)
                selected_pipeline = g_matmul_iq3_s_mpp_staged128_k64_pipeline;
        }
        if (src_is_f16 && selected_pipeline != g_matmul_iq3_s_mpp_staged128_k64_f16_pipeline) return 0;
        const uint32_t columns = use_staged128 ?
            QW3_METAL_STAGED128_COLUMNS(selected_pipeline) : 64u;
        const uint32_t threads = use_staged128 ?
            QW3_METAL_STAGED128_THREADS(selected_pipeline) : 128u;
        [direct setComputePipelineState:selected_pipeline];
        [direct setBytes:&direct_args length:sizeof(direct_args) atIndex:0];
        [direct setBuffer:weights offset:(NSUInteger)inner atIndex:1];
        [direct setBuffer:src offset:0 atIndex:2];
        [direct setBuffer:dst offset:0 atIndex:3];
        [direct setBuffer:kgrid offset:0 atIndex:4];
        [direct setThreadgroupMemoryLength:8192u atIndex:0];
        [direct dispatchThreadgroups:
            MTLSizeMake(use_staged128 ? staged_tiles :
                        (n_tokens + 63u) / 64u,
                        (n_out + columns - 1u) / columns, 1u)
            threadsPerThreadgroup:MTLSizeMake(threads, 1u, 1u)];
        qw3_metal_end_compute_encoder(cb, direct);
        return 1;
    }
    if (src_is_f16) return 0;
    /* The mapped fallback has a compact-only ABI. */
    if (in_offset || out_offset || in_stride != n_in || out_stride != n_out)
        return 0;
    struct {
        uint32_t n_in, n_ff, n_embd, n_tokens, n_active;
        uint32_t iq3_row_bytes, iq3_expert_bytes;
        uint32_t down_row_bytes, down_expert_bytes;
        uint32_t stride, hidden_offset, compact_blocks, mid_preweighted;
    } args = {n_in, tensor_type == 21u ? n_out : n_in,
              tensor_type == 21u ? n_in : n_out, n_tokens, 1u,
              (uint32_t)row_bytes, (uint32_t)weight_bytes,
              (uint32_t)row_bytes, (uint32_t)weight_bytes,
              0u, 0u, 0u, 1u};
    id<MTLComputePipelineState> pipeline =
        tensor_type == 23u ?
        (g_moe_down_iq4_xs_prefill_mapped_mid_f32_mpp_pipeline ?
         g_moe_down_iq4_xs_prefill_mapped_mid_f32_mpp_pipeline :
         g_moe_down_iq4_xs_prefill_mapped_mid_f32_pipeline) :
        g_moe_iq3_s_prefill_mapped_mpp_pipeline ?
        g_moe_iq3_s_prefill_mapped_mpp_pipeline :
        g_moe_iq3_s_prefill_mapped_pipeline;
    if (!pipeline) return 0;
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:weights offset:(NSUInteger)inner atIndex:1];
    [enc setBuffer:src offset:0 atIndex:2];
    [enc setBuffer:dst offset:0 atIndex:3];
    if (tensor_type == 21u) {
        [enc setBuffer:kgrid offset:0 atIndex:4];
        [enc setBuffer:obj.denseBatchCount offset:0 atIndex:5];
        [enc setBuffer:obj.denseBatchPairIds offset:0 atIndex:6];
        [enc setBuffer:obj.denseBatchBlockIds offset:0 atIndex:7];
    } else {
        [enc setBuffer:obj.denseBatchCount offset:0 atIndex:4];
        [enc setBuffer:obj.denseBatchPairIds offset:0 atIndex:5];
        [enc setBuffer:obj.denseBatchCount offset:0 atIndex:6];
        [enc setBuffer:obj.denseBatchBlockIds offset:0 atIndex:7];
    }
    [enc setThreadgroupMemoryLength:8192u atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake((n_tokens + 31u) / 32u,
                                           (n_out + 63u) / 64u, 1u)
         threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    qw3_metal_end_compute_encoder(cb, enc);
    return 1;
}

static int qw3_metal_encode_dense_batch_matmul_strided(
    QW3MetalSessionObj *obj, id<MTLCommandBuffer> cb,
    uint64_t tensor_offset, uint32_t tensor_type, uint32_t n_tokens,
    uint32_t n_in, uint32_t n_out, id<MTLBuffer> src, id<MTLBuffer> dst,
    uint32_t in_offset, uint32_t in_stride,
    uint32_t out_offset, uint32_t out_stride) {
    return qw3_metal_encode_dense_batch_matmul_strided_ex(
        obj, cb, tensor_offset, tensor_type, n_tokens, n_in, n_out, src, dst,
        in_offset, in_stride, out_offset, out_stride, 0);
}

static int qw3_metal_encode_dense_batch_matmul_ex(
    QW3MetalSessionObj *obj, id<MTLCommandBuffer> cb,
    uint64_t tensor_offset, uint32_t tensor_type, uint32_t n_tokens,
    uint32_t n_in, uint32_t n_out, id<MTLBuffer> src, id<MTLBuffer> dst,
    int src_is_f16) {
    return qw3_metal_encode_dense_batch_matmul_strided_ex(obj, cb, tensor_offset,
        tensor_type, n_tokens, n_in, n_out, src, dst, 0, n_in, 0, n_out, src_is_f16);
}

static int qw3_metal_encode_dense_batch_matmul(
    QW3MetalSessionObj *obj, id<MTLCommandBuffer> cb,
    uint64_t tensor_offset, uint32_t tensor_type, uint32_t n_tokens,
    uint32_t n_in, uint32_t n_out, id<MTLBuffer> src, id<MTLBuffer> dst) {
    return qw3_metal_encode_dense_batch_matmul_strided_ex(obj, cb, tensor_offset,
        tensor_type, n_tokens, n_in, n_out, src, dst, 0, n_in, 0, n_out, 0);
}

/* Reuse the Metal 4 paired IQ3_S tile for a dense gate/up projection.
 * The dense identity map is a one-expert instance of the mapped MoE ABI. */
static int qw3_metal_encode_dense_iq3_s_gate_up(
    QW3MetalSessionObj *obj, id<MTLCommandBuffer> cb,
    uint64_t gate_offset, uint64_t up_offset,
    uint32_t n_tokens, uint32_t n_embd, uint32_t n_ff) {
    if (!obj || !cb || !n_tokens || !n_embd || !n_ff ||
        (n_embd % 256u) != 0u ||
        !g_moe_iq3_s_prefill_pair_mapped_mpp_pipeline ||
        !obj.prefillX1 || !obj.denseBatchGate ||
        !obj.denseBatchCount || !obj.denseBatchPairIds ||
        !obj.denseBatchBlockIds) return 0;
    const uint64_t row_bytes = (uint64_t)(n_embd / 256u) * 110ull;
    const uint64_t weight_bytes = row_bytes * n_ff;
    if (row_bytes > UINT32_MAX || weight_bytes > UINT32_MAX ||
        obj.prefillX1.length < (uint64_t)n_tokens * n_embd * sizeof(float) ||
        obj.denseBatchGate.length <
            (uint64_t)n_tokens * n_ff * sizeof(float)) return 0;
    uint64_t gate_inner = 0, up_inner = 0;
    id<MTLBuffer> gate = qw3_metal_model_view_for(
        gate_offset, weight_bytes, &gate_inner);
    id<MTLBuffer> up = qw3_metal_model_view_for(
        up_offset, weight_bytes, &up_inner);
    id<MTLBuffer> kgrid = qw3_metal_iq3s_expanded_kgrid_buffer();
    if (!gate || !up || !kgrid) return 0;
    struct {
        uint32_t n_in, n_ff, n_embd, n_tokens, n_active;
        uint32_t iq3_row_bytes, iq3_expert_bytes;
        uint32_t down_row_bytes, down_expert_bytes;
        uint32_t stride, hidden_offset, compact_blocks, mid_preweighted;
    } args = {
        n_embd, n_ff, n_embd, n_tokens, 1u,
        (uint32_t)row_bytes, (uint32_t)weight_bytes,
        0u, 0u, n_ff, 0u, 0u, 0u
    };
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:
        g_moe_iq3_s_prefill_pair_mapped_mpp_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:gate offset:(NSUInteger)gate_inner atIndex:1];
    [enc setBuffer:up offset:(NSUInteger)up_inner atIndex:2];
    [enc setBuffer:obj.prefillX1 offset:0 atIndex:3];
    [enc setBuffer:obj.denseBatchGate offset:0 atIndex:4];
    [enc setBuffer:kgrid offset:0 atIndex:5];
    [enc setBuffer:obj.denseBatchCount offset:0 atIndex:6];
    [enc setBuffer:obj.denseBatchPairIds offset:0 atIndex:7];
    [enc setBuffer:obj.denseBatchBlockIds offset:0 atIndex:8];
    [enc setBuffer:obj.denseBatchCount offset:0 atIndex:9];
    [enc setThreadgroupMemoryLength:16384u atIndex:0];
    [enc dispatchThreadgroups:
        MTLSizeMake((n_tokens + 31u) / 32u, (n_ff + 63u) / 64u, 1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    qw3_metal_end_compute_encoder(cb, enc);
    return 1;
}

/* Standalone probe; the production graph will preallocate stable buffers. */
int qw3_metal_session_batch_matmul_quant_x1_to_scratch(
    qw3_metal_session *s, uint64_t tensor_offset, uint32_t tensor_type,
    uint32_t n_tokens, uint32_t n_in, uint32_t n_out) {
    if (!s || !s->obj || !n_tokens || !n_in || !n_out ||
        (n_in % 256u) != 0 || g_batch_cb ||
        (tensor_type != 10u && tensor_type != 11u && tensor_type != 12u &&
         tensor_type != 13u && tensor_type != 14u &&
         tensor_type != 16u && tensor_type != 17u &&
         tensor_type != 18u && tensor_type != 20u &&
         tensor_type != 21u && tensor_type != 22u &&
         tensor_type != 23u)) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t out_bytes = (uint64_t)n_tokens * n_out * sizeof(float);
    if (!qw3_metal_session_ensure_prefill_scratch(obj, n_tokens, out_bytes) ||
        !qw3_metal_dense_batch_prepare_map(obj, n_tokens)) return 0;
    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    if (!cb) return 0;
    if (!qw3_metal_encode_dense_batch_matmul(
            obj, cb, tensor_offset, tensor_type, n_tokens, n_in, n_out,
            obj.prefillX1, obj.prefillScratch)) return 0;
    return qw3_metal_finish_command_buffer(cb, owned,
                                             "dense quant batch matmul");
}

int qw3_metal_session_prepare_dense_ffn_batch(qw3_metal_session *s,
    uint32_t n_tokens, uint32_t n_embd, uint32_t n_ff) {
    if (!s || !s->obj || !n_tokens || !n_embd || !n_ff ||
        (n_embd % 256u) != 0 || (n_ff % 256u) != 0 ||
        (uint64_t)n_tokens * n_ff > UINT32_MAX ||
        (uint64_t)n_tokens * n_embd > UINT32_MAX) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;
    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t x_bytes = (uint64_t)n_tokens * n_embd * sizeof(float);
    const uint64_t ff_bytes = (uint64_t)n_tokens * n_ff * sizeof(float);
    if (!obj.prefillX0 || obj.prefillX0.length < x_bytes ||
        !obj.prefillX1 || obj.prefillX1.length < x_bytes ||
        !qw3_metal_dense_batch_prepare_map(obj, n_tokens)) return 0;
    if (!obj.denseBatchGate || obj.denseBatchGate.length < ff_bytes)
        obj.denseBatchGate = qw3_metal_new_private_buffer(ff_bytes);
    const uint64_t ff_f16_bytes = ff_bytes / 2u;
    if (!obj.denseBatchGateF16 || obj.denseBatchGateF16.length < ff_f16_bytes)
        obj.denseBatchGateF16 = qw3_metal_new_private_buffer(ff_f16_bytes);
    if (!obj.denseBatchUp || obj.denseBatchUp.length < ff_bytes)
        obj.denseBatchUp = qw3_metal_new_private_buffer(ff_bytes);
    if (!obj.denseBatchDown || obj.denseBatchDown.length < x_bytes)
        obj.denseBatchDown = qw3_metal_new_private_buffer(x_bytes);
    return obj.denseBatchGate && obj.denseBatchGateF16 && obj.denseBatchUp && obj.denseBatchDown;
}

int qw3_metal_session_copy_scratch_to_dense_ffn_row(qw3_metal_session *s,
    uint32_t row, uint32_t n_ff, int up) {
    if (!s || !s->obj || !n_ff) return 0;
    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    id<MTLBuffer> dst = up ? obj.denseBatchUp : obj.denseBatchGate;
    const uint64_t bytes = (uint64_t)n_ff * sizeof(float);
    const uint64_t dst_offset = (uint64_t)row * bytes;
    if (!obj.scratch || obj.scratch.length < bytes || !dst ||
        dst.length < dst_offset + bytes) return 0;
    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    if (!cb) return 0;
    qw3_metal_close_batch_encoder();
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:obj.scratch sourceOffset:0
                toBuffer:dst destinationOffset:(NSUInteger)dst_offset
                    size:(NSUInteger)bytes];
    [blit endEncoding];
    return qw3_metal_finish_command_buffer(cb, owned,
                                             "dense FFN row copy");
}

int qw3_metal_session_copy_dense_hidden_to_inner(qw3_metal_session *s,
    uint32_t row, uint32_t n_ff) {
    if (!s || !s->obj || !n_ff) return 0;
    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t bytes = (uint64_t)n_ff * sizeof(float);
    const uint64_t src_offset = (uint64_t)row * bytes;
    if (!obj.denseBatchGate || obj.denseBatchGate.length < src_offset + bytes ||
        !obj.inner || obj.inner.length < bytes) return 0;
    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    if (!cb) return 0;
    qw3_metal_close_batch_encoder();
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:obj.denseBatchGate
           sourceOffset:(NSUInteger)src_offset
                toBuffer:obj.inner destinationOffset:0
                    size:(NSUInteger)bytes];
    [blit endEncoding];
    return qw3_metal_finish_command_buffer(cb, owned,
                                             "dense FFN hidden copy");
}

static int qw3_metal_dense_ffn_gu_type_supported(uint32_t type) {
    switch (type) {
        case 11u: case 12u: case 13u: case 14u:
        case 16u: case 17u: case 18u: case 19u:
        case 21u: case 22u: case 23u: case 29u:
            return 1;
        default:
            return 0;
    }
}

static uint64_t qw3_metal_dense_ffn_gu_row_bytes(uint32_t type, uint32_t n_in) {
    const uint64_t nblk = (uint64_t)(n_in / 256u);
    switch (type) {
        case 11u: return nblk * 110ull;
        case 12u: return nblk * 144ull;
        case 13u: return nblk * 176ull;
        case 14u: return nblk * 210ull;
        case 16u: return nblk * 66ull;
        case 17u: return nblk * 74ull;
        case 18u: return nblk * 98ull;
        case 19u: return nblk * 50ull;
        case 21u: return nblk * 110ull;
        case 22u: return nblk * 82ull;
        case 23u: return nblk * 136ull;
        case 29u: return nblk * 56ull;
        default: return 0ull;
    }
}

static id<MTLBuffer> qw3_metal_dense_ffn_gu_grid_buffer(uint32_t type,
                                                        id<MTLBuffer> signs_fallback) {
    id<MTLBuffer> grid = nil;
    switch (type) {
        case 18u:
            return qw3_metal_iq3xxs_expanded_kgrid_buffer();
        case 21u:
            return qw3_metal_iq3s_expanded_kgrid_buffer();
        case 22u:
            if (!qw3_metal_dense_iq_buffers(NULL, NULL, &grid, NULL)) return nil;
            return grid;
        case 17u:
            if (!qw3_metal_dense_iq_buffers(NULL, &grid, NULL, NULL)) return nil;
            return grid;
        case 16u:
            return g_iq2xxs_kgrid_buffer;
        case 19u:
        case 29u:
            return g_iq1_grid_buffer;
        case 11u:
        case 12u:
        case 13u:
        case 14u:
        case 23u:
            return signs_fallback;
        default:
            return nil;
    }
}

static id<MTLComputePipelineState> qw3_metal_dense_ffn_gu_pipeline(
    uint32_t gate_type, uint32_t up_type, int out_f16) {
    if (!g_library) return nil;
    if (!g_dense_ffn_gu_pipelines) {
        g_dense_ffn_gu_pipelines = [[NSMutableDictionary alloc] init];
    }
    const uint32_t key_val = ((gate_type & 63u) << 7) |
                             ((up_type & 63u) << 1) |
                             (out_f16 ? 1u : 0u);
    NSNumber *key = @(key_val);
    id<MTLComputePipelineState> cached = g_dense_ffn_gu_pipelines[key];
    if (cached) return cached;
    MTLFunctionConstantValues *fc = [[MTLFunctionConstantValues alloc] init];
    uint32_t g_val = gate_type;
    uint32_t u_val = up_type;
    bool out_f16_val = out_f16 ? true : false;
    [fc setConstantValue:&g_val type:MTLDataTypeUInt atIndex:710];
    [fc setConstantValue:&u_val type:MTLDataTypeUInt atIndex:711];
    [fc setConstantValue:&out_f16_val type:MTLDataTypeBool atIndex:712];
    NSError *err = nil;
    id<MTLFunction> fn = [g_library newFunctionWithName:@"qw3_dense_ffn_gate_up_swiglu_staged128_f16"
                                         constantValues:fc
                                                  error:&err];
    if (!fn) {
        fprintf(stderr, "qw3: Metal function qw3_dense_ffn_gate_up_swiglu_staged128_f16 (%u,%u,%d) failed: %s\n",
                gate_type, up_type, out_f16,
                err ? [[err localizedDescription] UTF8String] : "not found");
        return nil;
    }
    id<MTLComputePipelineState> pipe = [g_device newComputePipelineStateWithFunction:fn error:&err];
    if (!pipe) {
        fprintf(stderr, "qw3: Metal pipeline qw3_dense_ffn_gate_up_swiglu_staged128_f16 (%u,%u,%d) failed: %s\n",
                gate_type, up_type, out_f16,
                err ? [[err localizedDescription] UTF8String] : "error");
        return nil;
    }
    g_dense_ffn_gu_pipelines[key] = pipe;
    return pipe;
}

static int qw3_metal_encode_dense_ffn_gate_up_swiglu(
    QW3MetalSessionObj *obj, id<MTLCommandBuffer> cb,
    uint64_t gate_offset, uint32_t gate_type,
    uint64_t up_offset, uint32_t up_type,
    uint32_t n_tokens, uint32_t n_embd, uint32_t n_ff,
    id<MTLBuffer> src_f16, id<MTLBuffer> dst, int out_f16) {
    if (!obj || !cb || !src_f16 || !dst || !n_tokens || !n_embd || !n_ff ||
        (n_embd % 256u) != 0u) return 0;
    const uint64_t gate_row_bytes = qw3_metal_dense_ffn_gu_row_bytes(gate_type, n_embd);
    const uint64_t up_row_bytes = qw3_metal_dense_ffn_gu_row_bytes(up_type, n_embd);
    if (!gate_row_bytes || !up_row_bytes ||
        gate_row_bytes > UINT32_MAX || up_row_bytes > UINT32_MAX) return 0;
    const uint64_t gate_bytes = gate_row_bytes * n_ff;
    const uint64_t up_bytes = up_row_bytes * n_ff;
    const uint64_t x_bytes = (uint64_t)n_tokens * n_embd * sizeof(uint16_t);
    const uint64_t out_bytes = (uint64_t)n_tokens * n_ff * (out_f16 ? sizeof(uint16_t) : sizeof(float));
    if (gate_bytes > UINT32_MAX || up_bytes > UINT32_MAX ||
        src_f16.length < x_bytes || dst.length < out_bytes) return 0;
    id<MTLBuffer> signs = nil;
    if (!qw3_metal_dense_iq_buffers(&signs, NULL, NULL, NULL) || !signs) return 0;
    id<MTLBuffer> gate_grid = qw3_metal_dense_ffn_gu_grid_buffer(gate_type, signs);
    id<MTLBuffer> up_grid = qw3_metal_dense_ffn_gu_grid_buffer(up_type, signs);
    if (!gate_grid || !up_grid) return 0;
    id<MTLComputePipelineState> pipe = qw3_metal_dense_ffn_gu_pipeline(gate_type, up_type, out_f16);
    if (!pipe) return 0;
    uint64_t gate_inner = 0, up_inner = 0;
    id<MTLBuffer> gate_w = qw3_metal_model_view_for(gate_offset, gate_bytes, &gate_inner);
    id<MTLBuffer> up_w = qw3_metal_model_view_for(up_offset, up_bytes, &up_inner);
    if (!gate_w || !up_w) return 0;
    struct {
        uint32_t n_in;
        uint32_t n_out;
        uint32_t gate_row_bytes;
        uint32_t up_row_bytes;
        uint32_t n_tokens;
        uint32_t in_stride;
    } args = {
        n_embd, n_ff, (uint32_t)gate_row_bytes, (uint32_t)up_row_bytes, n_tokens, n_embd
    };
    const uint32_t staged_tiles = 1u + (n_tokens - 1u) / 128u;
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    if (!enc) return 0;
    [enc setComputePipelineState:pipe];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:gate_w offset:(NSUInteger)gate_inner atIndex:1];
    [enc setBuffer:up_w offset:(NSUInteger)up_inner atIndex:2];
    [enc setBuffer:src_f16 offset:0 atIndex:3];
    [enc setBuffer:dst offset:0 atIndex:4];
    [enc setBuffer:gate_grid offset:0 atIndex:5];
    [enc setBuffer:up_grid offset:0 atIndex:6];
    [enc setBuffer:signs offset:0 atIndex:7];
    [enc setThreadgroupMemoryLength:8192u atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(staged_tiles, (n_ff + 31u) / 32u, 1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    qw3_metal_end_compute_encoder(cb, enc);
    return 1;
}

/* Supported projections run across tokens; unsupported gate/up rows
 * must have been copied into denseBatchGate/Up during the attention pass.
 * When down is unsupported, the SwiGLU result remains in denseBatchGate for
 * the caller's tokenwise down projection. */
int qw3_metal_session_batch_dense_ffn_mixed_next_norm(qw3_metal_session *s,
    uint64_t gate_offset, uint32_t gate_type,
    uint64_t up_offset, uint32_t up_type,
    uint64_t down_offset, uint32_t down_type,
    uint32_t n_tokens, uint32_t n_embd, uint32_t n_ff,
    uint64_t next_norm_offset, float eps, int next_write_f32) {
    const int gate_batch = qw3_metal_dense_quant_batch_available(
        gate_type, n_tokens);
    const int up_batch = qw3_metal_dense_quant_batch_available(
        up_type, n_tokens);
    const int down_batch = qw3_metal_dense_quant_batch_available(
        down_type, n_tokens);
    if (gate_batch + up_batch + down_batch < 2 ||
        !qw3_metal_session_prepare_dense_ffn_batch(
            s, n_tokens, n_embd, n_ff)) return 0;
    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const char *pair_env = getenv("QW3_METAL_DENSE_PREFILL_IQ3_PAIR");
    /* The mapped pair tile processes 32 tokens; two staged128 projections
     * reuse the weights over the complete chunk and are faster on dense FFNs. */
    const int enable_pair = pair_env ? strcmp(pair_env, "0") != 0 :
        !(qw3_metal_dense_staged_rows(n_tokens) && g_matmul_iq3_s_mpp_staged128_pipeline &&
          g_round_f16_inplace_pipeline && qw3_metal_staged128_enabled());
    const int iq3_pair_eligible = gate_batch && up_batch &&
        gate_type == 21u && up_type == 21u &&
        g_moe_iq3_s_prefill_pair_mapped_mpp_pipeline != nil;
    const int paired_iq3_s = iq3_pair_eligible &&
        (enable_pair || !g_round_f16_inplace_pipeline);
    const char *fused_gu_env = getenv("QW3_METAL_DENSE_PREFILL_FUSED_GU");
    const int fused_gu_enabled = !fused_gu_env || strcmp(fused_gu_env, "0") != 0;
    const int down_f16 = !paired_iq3_s && down_batch && obj.denseBatchGateF16 &&
        g_silu_mul_to_f16_pipeline != nil &&
        qw3_metal_dense_type_has_f16_staged128(down_type, n_tokens);
    const int fused_gu = fused_gu_enabled && !paired_iq3_s &&
        gate_batch && up_batch && obj.prefillX1F16 &&
        qw3_metal_dense_f16_x1_enabled(n_tokens) &&
        qw3_metal_dense_staged_rows(n_tokens) &&
        qw3_metal_staged128_enabled() &&
        qw3_metal_dense_ffn_gu_type_supported(gate_type) &&
        qw3_metal_dense_ffn_gu_type_supported(up_type) &&
        qw3_metal_dense_ffn_gu_pipeline(gate_type, up_type, down_f16) != nil;
    const int gate_f16 = !paired_iq3_s && !fused_gu && gate_batch && obj.prefillX1F16 &&
        qw3_metal_dense_type_has_f16_staged128(gate_type, n_tokens);
    const int up_f16 = !paired_iq3_s && !fused_gu && up_batch && obj.prefillX1F16 &&
        qw3_metal_dense_type_has_f16_staged128(up_type, n_tokens);

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    if (!cb) return 0;
    if (iq3_pair_eligible && !paired_iq3_s && !fused_gu && !(gate_f16 && up_f16)) {
        /* Preserve the pair kernel's F16 activation rounding. X1 is FFN-only
         * here and is overwritten by the next layer's normalization. */
        const uint32_t count = n_tokens * n_embd;
        id<MTLComputeCommandEncoder> round_enc = qw3_metal_compute_encoder(cb);
        [round_enc setComputePipelineState:g_round_f16_inplace_pipeline];
        [round_enc setBytes:&count length:sizeof(count) atIndex:0];
        [round_enc setBuffer:obj.prefillX1 offset:0 atIndex:1];
        NSUInteger round_threads = g_round_f16_inplace_pipeline.maxTotalThreadsPerThreadgroup;
        if (round_threads > 256) round_threads = 256;
        [round_enc dispatchThreads:MTLSizeMake(count, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(round_threads, 1, 1)];
        qw3_metal_end_compute_encoder(cb, round_enc);
        if (!qw3_metal_batch_barrier()) return 0;
    }
    if (fused_gu) {
        if (!qw3_metal_encode_dense_ffn_gate_up_swiglu(
                obj, cb, gate_offset, gate_type, up_offset, up_type,
                n_tokens, n_embd, n_ff, obj.prefillX1F16,
                down_f16 ? obj.denseBatchGateF16 : obj.denseBatchGate,
                down_f16)) return 0;
    } else if ((paired_iq3_s && !qw3_metal_encode_dense_iq3_s_gate_up(
            obj, cb, gate_offset, up_offset,
            n_tokens, n_embd, n_ff)) ||
        (!paired_iq3_s && gate_batch && !qw3_metal_encode_dense_batch_matmul_ex(
            obj, cb, gate_offset, gate_type, n_tokens, n_embd, n_ff,
            gate_f16 ? obj.prefillX1F16 : obj.prefillX1, obj.denseBatchGate, gate_f16)) ||
        (!paired_iq3_s && up_batch && !qw3_metal_encode_dense_batch_matmul_ex(
            obj, cb, up_offset, up_type, n_tokens, n_embd, n_ff,
            up_f16 ? obj.prefillX1F16 : obj.prefillX1, obj.denseBatchUp, up_f16))) return 0;

    struct { uint32_t n; float scale; } unary = {
        n_tokens * n_ff, 1.0f
    };
    id<MTLComputeCommandEncoder> enc = nil;
    NSUInteger threads = 0;
    if (!paired_iq3_s && !fused_gu) {
        if (!qw3_metal_batch_barrier()) return 0;
        enc = qw3_metal_compute_encoder(cb);
        if (down_f16) {
            [enc setComputePipelineState:g_silu_mul_to_f16_pipeline];
            [enc setBytes:&unary length:sizeof(unary) atIndex:0];
            [enc setBuffer:obj.denseBatchGate offset:0 atIndex:1];
            [enc setBuffer:obj.denseBatchUp offset:0 atIndex:2];
            [enc setBuffer:obj.denseBatchGateF16 offset:0 atIndex:3];
            threads = g_silu_mul_to_f16_pipeline.maxTotalThreadsPerThreadgroup;
        } else {
            [enc setComputePipelineState:g_silu_mul_pipeline];
            [enc setBytes:&unary length:sizeof(unary) atIndex:0];
            [enc setBuffer:obj.denseBatchGate offset:0 atIndex:1];
            [enc setBuffer:obj.denseBatchUp offset:0 atIndex:2];
            [enc setBuffer:obj.denseBatchGate offset:0 atIndex:3];
            threads = g_silu_mul_pipeline.maxTotalThreadsPerThreadgroup;
        }
        if (threads > 256) threads = 256;
        [enc dispatchThreads:MTLSizeMake(unary.n, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        qw3_metal_end_compute_encoder(cb, enc);
    }

    if (down_batch) {
        if (!qw3_metal_batch_barrier()) return 0;
        if (!qw3_metal_encode_dense_batch_matmul_ex(
                obj, cb, down_offset, down_type, n_tokens, n_ff, n_embd,
                down_f16 ? obj.denseBatchGateF16 : obj.denseBatchGate,
                obj.denseBatchDown, down_f16)) return 0;
        if (!qw3_metal_batch_barrier()) return 0;
        if (next_norm_offset) {
            uint64_t norm_inner = 0;
            id<MTLBuffer> wb = qw3_metal_model_view_for(
                next_norm_offset, (uint64_t)n_embd * sizeof(float), &norm_inner);
            if (!wb) return 0;
            const int use_f16_out = qw3_metal_dense_f16_x1_enabled(n_tokens) && obj.prefillX1F16;
            enc = qw3_metal_compute_encoder(cb);
            if (use_f16_out) {
                struct {
                    uint32_t n; float eps; uint32_t n_tokens;
                    uint32_t residual_offset; uint32_t residual_stride; uint32_t write_f32;
                } rargs = { n_embd, eps, n_tokens, 0u, n_embd, (uint32_t)(next_write_f32 ? 1u : 0u) };
                [enc setComputePipelineState:g_residual_rmsnorm_batch_update_x0_f16_pipeline];
                [enc setBytes:&rargs length:sizeof(rargs) atIndex:0];
                [enc setBuffer:obj.prefillX0 offset:0 atIndex:1];
                [enc setBuffer:obj.denseBatchDown offset:0 atIndex:2];
                [enc setBuffer:wb offset:(NSUInteger)norm_inner atIndex:3];
                [enc setBuffer:obj.prefillX1 offset:0 atIndex:4];
                [enc setBuffer:obj.prefillX1F16 offset:0 atIndex:5];
                threads = g_residual_rmsnorm_batch_update_x0_f16_pipeline.maxTotalThreadsPerThreadgroup;
            } else {
                struct {
                    uint32_t n; float eps; uint32_t n_tokens;
                    uint32_t residual_offset; uint32_t residual_stride;
                } rargs = { n_embd, eps, n_tokens, 0u, n_embd };
                [enc setComputePipelineState:g_residual_rmsnorm_batch_update_x0_pipeline];
                [enc setBytes:&rargs length:sizeof(rargs) atIndex:0];
                [enc setBuffer:obj.prefillX0 offset:0 atIndex:1];
                [enc setBuffer:obj.denseBatchDown offset:0 atIndex:2];
                [enc setBuffer:wb offset:(NSUInteger)norm_inner atIndex:3];
                [enc setBuffer:obj.prefillX1 offset:0 atIndex:4];
                threads = g_residual_rmsnorm_batch_update_x0_pipeline.maxTotalThreadsPerThreadgroup;
            }
            [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
            if (threads > 256) threads = 256;
            [enc dispatchThreadgroups:MTLSizeMake(n_tokens, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
            qw3_metal_end_compute_encoder(cb, enc);
        } else {
            unary.n = n_tokens * n_embd;
            enc = qw3_metal_compute_encoder(cb);
            [enc setComputePipelineState:g_scale_x1_add_x0_pipeline];
            [enc setBytes:&unary length:sizeof(unary) atIndex:0];
            [enc setBuffer:obj.prefillX0 offset:0 atIndex:1];
            [enc setBuffer:obj.denseBatchDown offset:0 atIndex:2];
            threads = g_scale_x1_add_x0_pipeline.maxTotalThreadsPerThreadgroup;
            if (threads > 256) threads = 256;
            [enc dispatchThreads:MTLSizeMake(unary.n, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
            qw3_metal_end_compute_encoder(cb, enc);
        }
    }
    return qw3_metal_finish_command_buffer(cb, owned,
                                             "dense mixed batch FFN");
}

int qw3_metal_session_batch_dense_ffn_mixed(qw3_metal_session *s,
    uint64_t gate_offset, uint32_t gate_type,
    uint64_t up_offset, uint32_t up_type,
    uint64_t down_offset, uint32_t down_type,
    uint32_t n_tokens, uint32_t n_embd, uint32_t n_ff) {
    return qw3_metal_session_batch_dense_ffn_mixed_next_norm(
        s, gate_offset, gate_type, up_offset, up_type, down_offset, down_type,
        n_tokens, n_embd, n_ff, 0, 0.0f, 1);
}

int qw3_metal_session_batch_dense_ffn(qw3_metal_session *s,
    uint64_t gate_offset, uint32_t gate_type,
    uint64_t up_offset, uint32_t up_type,
    uint64_t down_offset, uint32_t down_type,
    uint32_t n_tokens, uint32_t n_embd, uint32_t n_ff) {
    if ((gate_type != 11u && gate_type != 12u && gate_type != 13u &&
         gate_type != 14u &&
         gate_type != 16u && gate_type != 17u && gate_type != 18u &&
         gate_type != 21u && gate_type != 22u &&
         gate_type != 23u) ||
        (up_type != 11u && up_type != 12u && up_type != 13u &&
         up_type != 14u &&
         up_type != 16u && up_type != 17u && up_type != 18u &&
         up_type != 21u && up_type != 22u &&
         up_type != 23u) ||
        (down_type != 11u && down_type != 12u && down_type != 13u &&
         down_type != 14u &&
         down_type != 16u && down_type != 17u && down_type != 18u &&
         down_type != 21u && down_type != 22u &&
         down_type != 23u)) return 0;
    return qw3_metal_session_batch_dense_ffn_mixed(
        s, gate_offset, gate_type, up_offset, up_type,
        down_offset, down_type, n_tokens, n_embd, n_ff);
}

int qw3_metal_session_batch_dense_deltanet_projections_layout(
    qw3_metal_session *s,
    uint64_t qkv_offset, uint32_t qkv_type,
    uint64_t z_offset, uint32_t z_type,
    uint32_t n_tokens, uint32_t n_embd,
    uint32_t n_qkv, uint32_t n_z,
    uint32_t scratch_qkv_offset, uint32_t scratch_z_offset, uint32_t scratch_stride) {
    const int qkv_batch = qw3_metal_dense_quant_batch_available(
        qkv_type, n_tokens);
    const int z_batch = qw3_metal_dense_quant_batch_available(
        z_type, n_tokens);
    if (!s || !s->obj || !n_tokens || !n_embd || !n_qkv || !n_z ||
        (n_embd % 256u) != 0 ||
        (!qkv_batch && !z_batch)) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;
    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t x_bytes = (uint64_t)n_tokens * n_embd * sizeof(float);
    const uint64_t qkv_bytes = (uint64_t)n_tokens * n_qkv * sizeof(float);
    const uint64_t z_bytes = (uint64_t)n_tokens * n_z * sizeof(float);
    if (!obj.prefillX1 || obj.prefillX1.length < x_bytes ||
        !qw3_metal_dense_batch_prepare_map(obj, n_tokens)) return 0;
    if (scratch_stride) {
        if (!qkv_batch || !z_batch ||
            !qw3_metal_session_ensure_prefill_scratch(obj, n_tokens,
                (uint64_t)n_tokens * scratch_stride * sizeof(float))) return 0;
    } else {
        if (qkv_batch && (!obj.denseBatchQkv ||
                          obj.denseBatchQkv.length < qkv_bytes))
            obj.denseBatchQkv = qw3_metal_new_private_buffer(qkv_bytes);
        if (z_batch && (!obj.denseBatchZ || obj.denseBatchZ.length < z_bytes))
            obj.denseBatchZ = qw3_metal_new_private_buffer(z_bytes);
        if ((qkv_batch && !obj.denseBatchQkv) ||
            (z_batch && !obj.denseBatchZ)) return 0;
    }
    const int qkv_f16 = qkv_batch && obj.prefillX1F16 &&
        qw3_metal_dense_type_has_f16_staged128(qkv_type, n_tokens);
    const int z_f16 = z_batch && obj.prefillX1F16 &&
        qw3_metal_dense_type_has_f16_staged128(z_type, n_tokens);
    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    if (!cb ||
        (qkv_batch && !qw3_metal_encode_dense_batch_matmul_strided_ex(
            obj, cb, qkv_offset, qkv_type, n_tokens, n_embd, n_qkv,
            qkv_f16 ? obj.prefillX1F16 : obj.prefillX1,
            scratch_stride ? obj.prefillScratch : obj.denseBatchQkv,
            0, n_embd, scratch_stride ? scratch_qkv_offset : 0,
            scratch_stride ? scratch_stride : n_qkv, qkv_f16)) ||
        (z_batch && !qw3_metal_encode_dense_batch_matmul_strided_ex(
            obj, cb, z_offset, z_type, n_tokens, n_embd, n_z,
            z_f16 ? obj.prefillX1F16 : obj.prefillX1,
            scratch_stride ? obj.prefillScratch : obj.denseBatchZ,
            0, n_embd, scratch_stride ? scratch_z_offset : 0,
            scratch_stride ? scratch_stride : n_z, z_f16))) return 0;
    return qw3_metal_finish_command_buffer(cb, owned,
                                             "dense DeltaNet batch projections");
}

int qw3_metal_session_batch_dense_deltanet_projections(
    qw3_metal_session *s,
    uint64_t qkv_offset, uint32_t qkv_type,
    uint64_t z_offset, uint32_t z_type,
    uint32_t n_tokens, uint32_t n_embd,
    uint32_t n_qkv, uint32_t n_z) {
    return qw3_metal_session_batch_dense_deltanet_projections_layout(s, qkv_offset, qkv_type, z_offset, z_type, n_tokens, n_embd, n_qkv, n_z, 0, 0, 0);
}

int qw3_metal_dense_quant_batch_available(uint32_t type, uint32_t n_tokens) {
    if (type == 19u || type == 29u) return n_tokens >= 16u && g_matmul_iq1_mpp_pipeline != nil;
    if (type == 10u) return g_matmul_q2_k_batch4_pipeline != nil;
    if (type == 14u) return n_tokens >= 16u &&
        g_matmul_q6_k_mpp_pipeline != nil;
    if (type == 16u) return n_tokens >= 16u &&
        g_matmul_iq2_xxs_mpp_pipeline != nil;
    if (type == 17u) return n_tokens >= 16u &&
        g_matmul_iq2_xs_mpp_pipeline != nil;
    if (type == 20u) return n_tokens >= 16u && g_matmul_iq4_nl_mpp_pipeline != nil;
    if (type == 11u) return qw3_metal_dense_q3_k_batch_enabled(n_tokens);
    if (type == 12u || type == 13u)
        return qw3_metal_dense_q4_q5_k_batch_enabled(n_tokens);
    return type == 18u || type == 21u || type == 22u || type == 23u;
}

/* Batch only the supported GQA projections. The other projections retain
 * their tokenwise matvec in gqa_project_cache_typed_prefill. */
int qw3_metal_session_batch_dense_gqa_projections_layout(
    qw3_metal_session *s,
    uint64_t q_offset, uint32_t q_type,
    uint64_t k_offset, uint32_t k_type,
    uint64_t v_offset, uint32_t v_type,
    uint32_t n_tokens, uint32_t n_embd,
    uint32_t qg_n, uint32_t kv_n, uint32_t batch_mask,
    uint32_t scratch_q_offset, uint32_t scratch_k_offset, uint32_t scratch_v_offset, uint32_t scratch_stride) {
    if (!s || !s->obj || !n_tokens || !n_embd || !qg_n || !kv_n ||
        !batch_mask || (batch_mask & ~7u) ||
        ((batch_mask & 1u) &&
         !qw3_metal_dense_quant_batch_available(q_type, n_tokens)) ||
        ((batch_mask & 2u) &&
         !qw3_metal_dense_quant_batch_available(k_type, n_tokens)) ||
        ((batch_mask & 4u) &&
         !qw3_metal_dense_quant_batch_available(v_type, n_tokens))) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;
    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t x_bytes = (uint64_t)n_tokens * n_embd * sizeof(float);
    const uint64_t q_bytes = (uint64_t)n_tokens * qg_n * sizeof(float);
    const uint64_t kv_bytes = (uint64_t)n_tokens * kv_n * sizeof(float);
    if (!obj.prefillX1 || obj.prefillX1.length < x_bytes ||
        !qw3_metal_dense_batch_prepare_map(obj, n_tokens)) return 0;
    if (scratch_stride) {
        if (batch_mask != 7u ||
            !qw3_metal_session_ensure_prefill_scratch(obj, n_tokens,
                (uint64_t)n_tokens * scratch_stride * sizeof(float))) return 0;
    } else {
        if ((batch_mask & 1u) &&
            (!obj.denseBatchGqaQ || obj.denseBatchGqaQ.length < q_bytes))
            obj.denseBatchGqaQ = qw3_metal_new_private_buffer(q_bytes);
        if ((batch_mask & 2u) &&
            (!obj.denseBatchGqaK || obj.denseBatchGqaK.length < kv_bytes))
            obj.denseBatchGqaK = qw3_metal_new_private_buffer(kv_bytes);
        if ((batch_mask & 4u) &&
            (!obj.denseBatchGqaV || obj.denseBatchGqaV.length < kv_bytes))
            obj.denseBatchGqaV = qw3_metal_new_private_buffer(kv_bytes);
        if (((batch_mask & 1u) && !obj.denseBatchGqaQ) ||
            ((batch_mask & 2u) && !obj.denseBatchGqaK) ||
            ((batch_mask & 4u) && !obj.denseBatchGqaV)) return 0;
    }
    const int q_f16 = (batch_mask & 1u) && obj.prefillX1F16 &&
        qw3_metal_dense_type_has_f16_staged128(q_type, n_tokens);
    const int k_f16 = (batch_mask & 2u) && obj.prefillX1F16 &&
        qw3_metal_dense_type_has_f16_staged128(k_type, n_tokens);
    const int v_f16 = (batch_mask & 4u) && obj.prefillX1F16 &&
        qw3_metal_dense_type_has_f16_staged128(v_type, n_tokens);
    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    if (!cb ||
        ((batch_mask & 1u) && !qw3_metal_encode_dense_batch_matmul_strided_ex(
            obj, cb, q_offset, q_type, n_tokens, n_embd, qg_n,
            q_f16 ? obj.prefillX1F16 : obj.prefillX1,
            scratch_stride ? obj.prefillScratch : obj.denseBatchGqaQ,
            0, n_embd, scratch_stride ? scratch_q_offset : 0,
            scratch_stride ? scratch_stride : qg_n, q_f16)) ||
        ((batch_mask & 2u) && !qw3_metal_encode_dense_batch_matmul_strided_ex(
            obj, cb, k_offset, k_type, n_tokens, n_embd, kv_n,
            k_f16 ? obj.prefillX1F16 : obj.prefillX1,
            scratch_stride ? obj.prefillScratch : obj.denseBatchGqaK,
            0, n_embd, scratch_stride ? scratch_k_offset : 0,
            scratch_stride ? scratch_stride : kv_n, k_f16)) ||
        ((batch_mask & 4u) && !qw3_metal_encode_dense_batch_matmul_strided_ex(
            obj, cb, v_offset, v_type, n_tokens, n_embd, kv_n,
            v_f16 ? obj.prefillX1F16 : obj.prefillX1,
            scratch_stride ? obj.prefillScratch : obj.denseBatchGqaV,
            0, n_embd, scratch_stride ? scratch_v_offset : 0,
            scratch_stride ? scratch_stride : kv_n, v_f16))) return 0;
    return qw3_metal_finish_command_buffer(cb, owned,
                                            "dense GQA batch projections");
}

int qw3_metal_session_batch_dense_gqa_projections(
    qw3_metal_session *s,
    uint64_t q_offset, uint32_t q_type,
    uint64_t k_offset, uint32_t k_type,
    uint64_t v_offset, uint32_t v_type,
    uint32_t n_tokens, uint32_t n_embd,
    uint32_t qg_n, uint32_t kv_n, uint32_t batch_mask) {
    return qw3_metal_session_batch_dense_gqa_projections_layout(s, q_offset, q_type, k_offset, k_type, v_offset, v_type, n_tokens, n_embd, qg_n, kv_n, batch_mask, 0, 0, 0, 0);
}

static int qw3_metal_dense_gpu_copy_enabled(uint32_t n_tokens) {
    if (!g_copy_rows_pipeline || n_tokens < 16u) return 0;
    const char *env = getenv("QW3_METAL_DENSE_GPU_COPY");
    if (env && env[0]) return strcmp(env, "0") != 0;
    return n_tokens >= 128u && strcmp(g_device.name.UTF8String, "Apple M5") == 0;
}

static int qw3_metal_encode_copy_rows(id<MTLCommandBuffer> cb,
    id<MTLBuffer> src, id<MTLBuffer> dst, uint32_t rows, uint32_t n,
    uint32_t src_stride, uint32_t dst_stride,
    uint32_t src_offset, uint32_t dst_offset) {
    if (!cb || !src || !dst || !rows || !n || !g_copy_rows_pipeline ||
        src_offset > src_stride || n > src_stride - src_offset ||
        dst_offset > dst_stride || n > dst_stride - dst_offset ||
        ((uint64_t)(rows - 1u) * src_stride + src_offset + n) * 4u > src.length ||
        ((uint64_t)(rows - 1u) * dst_stride + dst_offset + n) * 4u > dst.length)
        return 0;
    struct {
        uint32_t n, rows, src_stride, dst_stride, src_offset, dst_offset;
    } args = {n, rows, src_stride, dst_stride, src_offset, dst_offset};
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    if (!enc) return 0;
    [enc setComputePipelineState:g_copy_rows_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:src offset:0 atIndex:1];
    [enc setBuffer:dst offset:0 atIndex:2];
    NSUInteger threads = MIN((NSUInteger)256,
        g_copy_rows_pipeline.maxTotalThreadsPerThreadgroup);
    [enc dispatchThreads:MTLSizeMake(n, rows, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    return 1;
}

int qw3_metal_session_stage_dense_gqa_projections(
    qw3_metal_session *s, uint32_t n_tokens,
    uint32_t qg_n, uint32_t kv_n,
    uint32_t q_offset, uint32_t k_offset, uint32_t v_offset,
    uint32_t stride) {
    if (!s || !s->obj || !n_tokens || !qg_n || !kv_n || !stride ||
        q_offset > stride || qg_n > stride - q_offset ||
        k_offset > stride || kv_n > stride - k_offset ||
        v_offset > stride || kv_n > stride - v_offset) return 0;
    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t q_bytes = (uint64_t)n_tokens * qg_n * sizeof(float);
    const uint64_t kv_bytes = (uint64_t)n_tokens * kv_n * sizeof(float);
    const uint64_t scratch_bytes =
        (uint64_t)n_tokens * stride * sizeof(float);
    if (!obj.denseBatchGqaQ || obj.denseBatchGqaQ.length < q_bytes ||
        !obj.denseBatchGqaK || obj.denseBatchGqaK.length < kv_bytes ||
        !obj.denseBatchGqaV || obj.denseBatchGqaV.length < kv_bytes ||
        !qw3_metal_session_ensure_prefill_scratch(
            obj, n_tokens, scratch_bytes)) return 0;
    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    if (!cb) return 0;
    if (qw3_metal_dense_gpu_copy_enabled(n_tokens)) {
        if (!qw3_metal_encode_copy_rows(cb, obj.denseBatchGqaQ, obj.prefillScratch,
                n_tokens, qg_n, qg_n, stride, 0u, q_offset) ||
            !qw3_metal_encode_copy_rows(cb, obj.denseBatchGqaK, obj.prefillScratch,
                n_tokens, kv_n, kv_n, stride, 0u, k_offset) ||
            !qw3_metal_encode_copy_rows(cb, obj.denseBatchGqaV, obj.prefillScratch,
                n_tokens, kv_n, kv_n, stride, 0u, v_offset)) return 0;
        return qw3_metal_finish_command_buffer(cb, owned, "dense GQA GPU staging");
    }
    qw3_metal_close_batch_encoder();
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    const NSUInteger q_row_bytes = (NSUInteger)qg_n * sizeof(float);
    const NSUInteger kv_row_bytes = (NSUInteger)kv_n * sizeof(float);
    const NSUInteger dst_stride = (NSUInteger)stride * sizeof(float);
    for (uint32_t t = 0; t < n_tokens; t++) {
        const NSUInteger dst = (NSUInteger)t * dst_stride;
        [blit copyFromBuffer:obj.denseBatchGqaQ
                sourceOffset:(NSUInteger)t * q_row_bytes
                    toBuffer:obj.prefillScratch
           destinationOffset:dst + (NSUInteger)q_offset * sizeof(float)
                        size:q_row_bytes];
        [blit copyFromBuffer:obj.denseBatchGqaK
                sourceOffset:(NSUInteger)t * kv_row_bytes
                    toBuffer:obj.prefillScratch
           destinationOffset:dst + (NSUInteger)k_offset * sizeof(float)
                        size:kv_row_bytes];
        [blit copyFromBuffer:obj.denseBatchGqaV
                sourceOffset:(NSUInteger)t * kv_row_bytes
                    toBuffer:obj.prefillScratch
           destinationOffset:dst + (NSUInteger)v_offset * sizeof(float)
                        size:kv_row_bytes];
    }
    [blit endEncoding];
    return qw3_metal_finish_command_buffer(cb, owned,
                                            "dense GQA projection staging");
}

int qw3_metal_session_stage_dense_deltanet_projections(
    qw3_metal_session *s, uint32_t n_tokens,
    uint32_t n_qkv, uint32_t n_z,
    uint32_t qkv_offset, uint32_t z_offset, uint32_t stride) {
    if (!s || !s->obj || !n_tokens || !n_qkv || !n_z || !stride ||
        qkv_offset > stride || n_qkv > stride - qkv_offset ||
        z_offset > stride || n_z > stride - z_offset) return 0;
    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t qkv_bytes = (uint64_t)n_tokens * n_qkv * sizeof(float);
    const uint64_t z_bytes = (uint64_t)n_tokens * n_z * sizeof(float);
    const uint64_t scratch_bytes =
        (uint64_t)n_tokens * stride * sizeof(float);
    if (!obj.denseBatchQkv || obj.denseBatchQkv.length < qkv_bytes ||
        !obj.denseBatchZ || obj.denseBatchZ.length < z_bytes ||
        !qw3_metal_session_ensure_prefill_scratch(
            obj, n_tokens, scratch_bytes)) return 0;
    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    if (!cb) return 0;
    if (qw3_metal_dense_gpu_copy_enabled(n_tokens)) {
        if (!qw3_metal_encode_copy_rows(cb, obj.denseBatchQkv, obj.prefillScratch,
                n_tokens, n_qkv, n_qkv, stride, 0u, qkv_offset) ||
            !qw3_metal_encode_copy_rows(cb, obj.denseBatchZ, obj.prefillScratch,
                n_tokens, n_z, n_z, stride, 0u, z_offset)) return 0;
        return qw3_metal_finish_command_buffer(cb, owned, "dense DeltaNet GPU staging");
    }
    qw3_metal_close_batch_encoder();
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    const NSUInteger qkv_row_bytes = (NSUInteger)n_qkv * sizeof(float);
    const NSUInteger z_row_bytes = (NSUInteger)n_z * sizeof(float);
    const NSUInteger dst_stride = (NSUInteger)stride * sizeof(float);
    for (uint32_t t = 0; t < n_tokens; t++) {
        const NSUInteger dst = (NSUInteger)t * dst_stride;
        [blit copyFromBuffer:obj.denseBatchQkv
                sourceOffset:(NSUInteger)t * qkv_row_bytes
                    toBuffer:obj.prefillScratch
           destinationOffset:dst + (NSUInteger)qkv_offset * sizeof(float)
                        size:qkv_row_bytes];
        [blit copyFromBuffer:obj.denseBatchZ
                sourceOffset:(NSUInteger)t * z_row_bytes
                    toBuffer:obj.prefillScratch
           destinationOffset:dst + (NSUInteger)z_offset * sizeof(float)
                        size:z_row_bytes];
    }
    [blit endEncoding];
    return qw3_metal_finish_command_buffer(
        cb, owned, "dense DeltaNet projection staging");
}

int qw3_metal_session_copy_batch_scratch_to_x1(
    qw3_metal_session *s, uint32_t n_tokens, uint32_t n,
    uint32_t src_offset, uint32_t stride) {
    if (!s || !s->obj || !n_tokens || !n || !stride ||
        src_offset > stride || n > stride - src_offset) return 0;
    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t scratch_bytes =
        (uint64_t)n_tokens * stride * sizeof(float);
    const uint64_t x1_bytes = (uint64_t)n_tokens * n * sizeof(float);
    if (!obj.prefillScratch || obj.prefillScratch.length < scratch_bytes ||
        !qw3_metal_session_ensure_prefill_buffers(
            obj, n_tokens, 0, x1_bytes)) return 0;
    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    if (!cb) return 0;
    if (qw3_metal_dense_gpu_copy_enabled(n_tokens)) {
        if (!qw3_metal_encode_copy_rows(cb, obj.prefillScratch, obj.prefillX1,
                n_tokens, n, stride, n, src_offset, 0u)) return 0;
        return qw3_metal_finish_command_buffer(cb, owned, "dense GPU compaction");
    }
    qw3_metal_close_batch_encoder();
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    const NSUInteger row_bytes = (NSUInteger)n * sizeof(float);
    const NSUInteger src_stride = (NSUInteger)stride * sizeof(float);
    for (uint32_t t = 0; t < n_tokens; t++) {
        [blit copyFromBuffer:obj.prefillScratch
                sourceOffset:(NSUInteger)t * src_stride +
                             (NSUInteger)src_offset * sizeof(float)
                    toBuffer:obj.prefillX1
           destinationOffset:(NSUInteger)t * row_bytes
                        size:row_bytes];
    }
    [blit endEncoding];
    return qw3_metal_finish_command_buffer(cb, owned,
                                            "dense GQA attention compaction");
}

int qw3_metal_session_batch_dense_gqa_output_add_layout(
    qw3_metal_session *s, uint64_t weight_offset, uint32_t weight_type,
    uint32_t n_tokens, uint32_t n_in, uint32_t n_embd,
    uint32_t input_offset, uint32_t input_stride) {
    if (!s || !s->obj || !n_tokens || !n_in || !n_embd ||
        !qw3_metal_dense_quant_batch_available(weight_type, n_tokens)) return 0;
    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t in_bytes = (uint64_t)n_tokens * n_in * sizeof(float);
    const uint64_t out_bytes = (uint64_t)n_tokens * n_embd * sizeof(float);
    if ((!input_stride && (!obj.prefillX1 || obj.prefillX1.length < in_bytes)) ||
        !obj.prefillX0 || obj.prefillX0.length < out_bytes) return 0;
    if (!obj.denseBatchDown || obj.denseBatchDown.length < out_bytes)
        obj.denseBatchDown = qw3_metal_new_private_buffer(out_bytes);
    if (!obj.denseBatchDown) return 0;
    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    if (!cb || !qw3_metal_encode_dense_batch_matmul_strided(
            obj, cb, weight_offset, weight_type, n_tokens, n_in, n_embd,
            input_stride ? obj.prefillScratch : obj.prefillX1, obj.denseBatchDown,
            input_stride ? input_offset : 0, input_stride ? input_stride : n_in,
            0, n_embd)) return 0;
    struct { uint32_t n; float scale; } args = {
        n_tokens * n_embd, 1.0f
    };
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_scale_x1_add_x0_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:obj.prefillX0 offset:0 atIndex:1];
    [enc setBuffer:obj.denseBatchDown offset:0 atIndex:2];
    NSUInteger threads =
        g_scale_x1_add_x0_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    [enc dispatchThreads:MTLSizeMake(args.n, 1, 1)
    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    return qw3_metal_finish_command_buffer(cb, owned,
                                            "dense GQA batch output");
}

int qw3_metal_session_batch_dense_gqa_output_residual_rmsnorm_layout(
    qw3_metal_session *s, uint64_t weight_offset, uint32_t weight_type,
    uint32_t n_tokens, uint32_t n_in, uint32_t n_embd,
    uint32_t input_offset, uint32_t input_stride,
    uint64_t norm_weight_offset, float eps, int write_f32) {
    if (!s || !s->obj || !n_tokens || !n_in || !n_embd ||
        !qw3_metal_dense_quant_batch_available(weight_type, n_tokens)) return 0;
    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t in_bytes = (uint64_t)n_tokens * n_in * sizeof(float);
    const uint64_t out_bytes = (uint64_t)n_tokens * n_embd * sizeof(float);
    if ((!input_stride && (!obj.prefillX1 || obj.prefillX1.length < in_bytes)) ||
        !obj.prefillX0 || obj.prefillX0.length < out_bytes) return 0;
    if (!obj.denseBatchDown || obj.denseBatchDown.length < out_bytes)
        obj.denseBatchDown = qw3_metal_new_private_buffer(out_bytes);
    if (!obj.denseBatchDown) return 0;
    uint64_t norm_inner = 0;
    id<MTLBuffer> wb = qw3_metal_model_view_for(
        norm_weight_offset, (uint64_t)n_embd * sizeof(float), &norm_inner);
    if (!wb) return 0;
    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    if (!cb || !qw3_metal_encode_dense_batch_matmul_strided(
            obj, cb, weight_offset, weight_type, n_tokens, n_in, n_embd,
            input_stride ? obj.prefillScratch : obj.prefillX1, obj.denseBatchDown,
            input_stride ? input_offset : 0, input_stride ? input_stride : n_in,
            0, n_embd)) return 0;
    if (!qw3_metal_batch_barrier()) return 0;
    const int use_f16_out = qw3_metal_dense_f16_x1_enabled(n_tokens) && obj.prefillX1F16;
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    NSUInteger threads = 0;
    if (use_f16_out) {
        struct {
            uint32_t n; float eps; uint32_t n_tokens;
            uint32_t residual_offset; uint32_t residual_stride; uint32_t write_f32;
        } rargs = { n_embd, eps, n_tokens, 0u, n_embd, (uint32_t)(write_f32 ? 1u : 0u) };
        [enc setComputePipelineState:g_residual_rmsnorm_batch_update_x0_f16_pipeline];
        [enc setBytes:&rargs length:sizeof(rargs) atIndex:0];
        [enc setBuffer:obj.prefillX0 offset:0 atIndex:1];
        [enc setBuffer:obj.denseBatchDown offset:0 atIndex:2];
        [enc setBuffer:wb offset:(NSUInteger)norm_inner atIndex:3];
        [enc setBuffer:obj.prefillX1 offset:0 atIndex:4];
        [enc setBuffer:obj.prefillX1F16 offset:0 atIndex:5];
        threads = g_residual_rmsnorm_batch_update_x0_f16_pipeline.maxTotalThreadsPerThreadgroup;
    } else {
        struct {
            uint32_t n; float eps; uint32_t n_tokens;
            uint32_t residual_offset; uint32_t residual_stride;
        } rargs = { n_embd, eps, n_tokens, 0u, n_embd };
        [enc setComputePipelineState:g_residual_rmsnorm_batch_update_x0_pipeline];
        [enc setBytes:&rargs length:sizeof(rargs) atIndex:0];
        [enc setBuffer:obj.prefillX0 offset:0 atIndex:1];
        [enc setBuffer:obj.denseBatchDown offset:0 atIndex:2];
        [enc setBuffer:wb offset:(NSUInteger)norm_inner atIndex:3];
        [enc setBuffer:obj.prefillX1 offset:0 atIndex:4];
        threads = g_residual_rmsnorm_batch_update_x0_pipeline.maxTotalThreadsPerThreadgroup;
    }
    [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    if (threads > 256) threads = 256;
    [enc dispatchThreadgroups:MTLSizeMake(n_tokens, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    return qw3_metal_finish_command_buffer(cb, owned,
                                            "dense batch output residual rmsnorm");
}

int qw3_metal_session_batch_dense_gqa_output_add(
    qw3_metal_session *s, uint64_t weight_offset, uint32_t weight_type,
    uint32_t n_tokens, uint32_t n_in, uint32_t n_embd) {
    return qw3_metal_session_batch_dense_gqa_output_add_layout(s, weight_offset, weight_type, n_tokens, n_in, n_embd, 0, 0);
}

int qw3_metal_session_copy_dense_attention_row_to_scratch(
    qw3_metal_session *s, uint32_t row, uint32_t n,
    uint32_t scratch_offset, int z_projection) {
    if (!s || !s->obj || !n) return 0;
    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    id<MTLBuffer> src = z_projection ? obj.denseBatchZ : obj.denseBatchQkv;
    const uint64_t bytes = (uint64_t)n * sizeof(float);
    const uint64_t src_offset = (uint64_t)row * bytes;
    const uint64_t dst_offset = (uint64_t)scratch_offset * sizeof(float);
    if (!src || src.length < src_offset + bytes || !obj.scratch ||
        obj.scratch.length < dst_offset + bytes) return 0;
    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    if (!cb) return 0;
    qw3_metal_close_batch_encoder();
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:src sourceOffset:(NSUInteger)src_offset
                toBuffer:obj.scratch destinationOffset:(NSUInteger)dst_offset
                    size:(NSUInteger)bytes];
    [blit endEncoding];
    return qw3_metal_finish_command_buffer(cb, owned,
                                             "dense attention row copy");
}

int qw3_metal_session_batch_rmsnorm_weight_f32_x0_inplace(
    qw3_metal_session *s, uint64_t weight_offset, uint32_t n_tokens,
    uint32_t n, float eps) {
    if (!s || !s->obj || n_tokens == 0 || n == 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t x_bytes = (uint64_t)n_tokens * n * sizeof(float);
    if (!qw3_metal_session_ensure_prefill_buffers(obj, n_tokens,
                                                  x_bytes, 0)) {
        return 0;
    }
    uint64_t inner = 0;
    id<MTLBuffer> wb = qw3_metal_model_view_for(weight_offset,
                                                (uint64_t)n * sizeof(float),
                                                &inner);
    if (!wb) return 0;
    struct {
        uint32_t n;
        float eps;
        uint32_t n_rows;
    } args = { n, eps, n_tokens };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_rmsnorm_weight_f32_rows_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:obj.prefillX0 offset:0 atIndex:1];
    [enc setBuffer:wb offset:(NSUInteger)inner atIndex:2];
    [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    NSUInteger threads = g_rmsnorm_weight_f32_rows_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    [enc dispatchThreadgroups:MTLSizeMake(n_tokens, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal batch rmsnorm command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    return 1;
}

int qw3_metal_session_batch_rmsnorm_weight_f32_x0_to_x1(
    qw3_metal_session *s, uint64_t weight_offset, uint32_t n_tokens,
    uint32_t n, float eps) {
    if (!s || !s->obj || n_tokens == 0 || n == 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t x_bytes = (uint64_t)n_tokens * n * sizeof(float);
    if (!qw3_metal_session_ensure_prefill_buffers(obj, n_tokens,
                                                  x_bytes, x_bytes)) {
        return 0;
    }
    uint64_t inner = 0;
    id<MTLBuffer> wb = qw3_metal_model_view_for(weight_offset,
                                                (uint64_t)n * sizeof(float),
                                                &inner);
    if (!wb) return 0;
    struct {
        uint32_t n;
        float eps;
        uint32_t n_rows;
    } args = { n, eps, n_tokens };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_rmsnorm_weight_f32_rows_to_out_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:obj.prefillX0 offset:0 atIndex:1];
    [enc setBuffer:wb offset:(NSUInteger)inner atIndex:2];
    [enc setBuffer:obj.prefillX1 offset:0 atIndex:3];
    [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    NSUInteger threads =
        g_rmsnorm_weight_f32_rows_to_out_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    [enc dispatchThreadgroups:MTLSizeMake(n_tokens, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal batch rmsnorm x0->x1 command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    return 1;
}

int qw3_metal_session_batch_rmsnorm_weight_f32_x0_to_x1_ex(
    qw3_metal_session *s, uint64_t weight_offset, uint32_t n_tokens,
    uint32_t n, float eps, int write_f32) {
    if (!qw3_metal_dense_f16_x1_enabled(n_tokens)) {
        return qw3_metal_session_batch_rmsnorm_weight_f32_x0_to_x1(
            s, weight_offset, n_tokens, n, eps);
    }
    if (!s || !s->obj || n_tokens == 0 || n == 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t x_bytes = (uint64_t)n_tokens * n * sizeof(float);
    if (!qw3_metal_session_ensure_prefill_buffers(obj, n_tokens,
                                                  x_bytes, x_bytes) ||
        !obj.prefillX1F16) {
        return 0;
    }
    uint64_t inner = 0;
    id<MTLBuffer> wb = qw3_metal_model_view_for(weight_offset,
                                                (uint64_t)n * sizeof(float),
                                                &inner);
    if (!wb) return 0;
    struct {
        uint32_t n;
        float eps;
        uint32_t n_rows;
        uint32_t write_f32;
    } args = { n, eps, n_tokens, (uint32_t)(write_f32 ? 1u : 0u) };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_rmsnorm_weight_f32_rows_to_f16_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:obj.prefillX0 offset:0 atIndex:1];
    [enc setBuffer:wb offset:(NSUInteger)inner atIndex:2];
    [enc setBuffer:obj.prefillX1 offset:0 atIndex:3];
    [enc setBuffer:obj.prefillX1F16 offset:0 atIndex:4];
    [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    NSUInteger threads =
        g_rmsnorm_weight_f32_rows_to_f16_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    [enc dispatchThreadgroups:MTLSizeMake(n_tokens, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal batch rmsnorm x0->x1_f16 command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    return 1;
}

static int qw3_metal_use_q8_mm(uint32_t n_tokens, uint32_t n_in,
                               uint32_t n_out) {
    if (getenv("QW3_METAL_Q8_MM_DISABLE")) return 0;
    if (n_tokens < 32u) return 0;
    if ((n_in % 32u) != 0) return 0;
    if (n_out < 64u) return 0;
    return 1;
}

static id<MTLComputePipelineState> qw3_metal_q8_nax_pipeline_ex(uint32_t tile_n, int src_is_f16) {
    if (!g_metal4_tensor_api_enabled ||
        getenv("QW3_METAL_Q8_NAX_DISABLE") != NULL) {
        return nil;
    }

    __strong id<MTLComputePipelineState> *slot = NULL;
    const char *fn_name = NULL;
    if (tile_n == 128u) {
        slot = src_is_f16 ? &g_matmul_q8_0_nax_n128_f16_pipeline : &g_matmul_q8_0_nax_n128_pipeline;
        fn_name = src_is_f16 ? "qw3_matmul_q8_0_nax_direct_rhs_n128_f16" : "qw3_matmul_q8_0_nax_direct_rhs_n128";
    } else if (tile_n == 64u) {
        slot = src_is_f16 ? &g_matmul_q8_0_nax_n64_f16_pipeline : &g_matmul_q8_0_nax_n64_pipeline;
        fn_name = src_is_f16 ? "qw3_matmul_q8_0_nax_direct_rhs_n64_f16" : "qw3_matmul_q8_0_nax_direct_rhs_n64";
    } else {
        slot = src_is_f16 ? &g_matmul_q8_0_nax_f16_pipeline : &g_matmul_q8_0_nax_pipeline;
        fn_name = src_is_f16 ? "qw3_matmul_q8_0_nax_direct_rhs_f16" : "qw3_matmul_q8_0_nax_direct_rhs";
    }
    if (*slot) return *slot;
    if (!g_library || !fn_name) return nil;

    NSError *error = nil;
    id<MTLFunction> fn =
        [g_library newFunctionWithName:[NSString stringWithUTF8String:fn_name]];
    if (!fn) {
        static int warned;
        if (!warned && getenv("QW3_METAL_Q8_NAX") != NULL) {
            fprintf(stderr, "qw3: Metal Q8_0 NAX function %s not found\n", fn_name);
            warned = 1;
        }
        return nil;
    }
    *slot = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!*slot) {
        static int warned;
        if (!warned && getenv("QW3_METAL_Q8_NAX") != NULL) {
            fprintf(stderr, "qw3: Metal Q8_0 NAX pipeline %s failed: %s\n",
                    fn_name, error ? [[error localizedDescription] UTF8String] : "(unknown)");
            warned = 1;
        }
        return nil;
    }
    return *slot;
}

static id<MTLComputePipelineState> qw3_metal_q8_nax_pipeline(uint32_t tile_n) {
    return qw3_metal_q8_nax_pipeline_ex(tile_n, 0);
}

static int qw3_metal_encode_batch_matmul_q8_0_ex(
    id<MTLBuffer> wbuf, NSUInteger woff, id<MTLBuffer> xbuf,
    NSUInteger xoff, id<MTLBuffer> outbuf, NSUInteger outoff,
    uint32_t n_tokens, uint32_t n_in, uint32_t n_out, uint32_t in_stride,
    uint32_t out_stride, uint32_t row_bytes, int src_is_f16) {
    if (getenv("QW3_METAL_Q8_NAX_DISABLE") == NULL &&
        n_tokens >= 32u && (n_tokens % 32u) == 0u &&
        (n_in % 64u) == 0u && ((n_out % 64u) == 0u || n_out < 64u)) {
        uint32_t tile_n = 32u;
        if ((n_tokens % 128u) == 0u) {
            tile_n = 128u;
        } else if ((n_tokens % 64u) == 0u) {
            tile_n = 64u;
        }
        const char *tile_env = getenv("QW3_METAL_Q8_NAX_TILE");
        if (tile_env && tile_env[0]) {
            const long forced = strtol(tile_env, NULL, 10);
            if ((forced == 32 || forced == 64 || forced == 128) &&
                (n_tokens % (uint32_t)forced) == 0u) {
                tile_n = (uint32_t)forced;
            }
        }
        id<MTLComputePipelineState> pipeline =
            qw3_metal_q8_nax_pipeline_ex(tile_n, src_is_f16);
        if (pipeline) {
            struct {
                uint32_t n_in;
                uint32_t n_out;
                uint32_t row_bytes;
                uint32_t n_tokens;
                uint32_t in_stride;
                uint32_t out_stride;
            } args = {
                n_in, n_out, row_bytes, n_tokens, in_stride, out_stride
            };
            int owned = 0;
            id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
            id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
            [enc setComputePipelineState:pipeline];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:wbuf offset:woff atIndex:1];
            [enc setBuffer:xbuf offset:xoff atIndex:2];
            [enc setBuffer:outbuf offset:outoff atIndex:3];
            [enc setThreadgroupMemoryLength:64u * 64u * sizeof(uint16_t)
                                    atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(n_tokens / tile_n,
                                                  (n_out + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            qw3_metal_end_compute_encoder(cb, enc);
            if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
            if (cb.status == MTLCommandBufferStatusError) {
                fprintf(stderr, "qw3: Metal Q8_0 NAX prefill mm command failed: %s\n",
                        [[cb.error localizedDescription] UTF8String]);
                return 0;
            }
            return 1;
        }
    }
    if (src_is_f16) return 0;

    if (qw3_metal_use_q8_mm(n_tokens, n_in, n_out)) {
        struct {
            uint32_t n_in;
            uint32_t n_out;
            uint32_t row_bytes;
            uint32_t n_tokens;
            uint32_t in_stride;
            uint32_t out_stride;
        } args = {
            n_in, n_out, row_bytes, n_tokens, in_stride, out_stride
        };
        const int bc_out = ((n_out % 64u) != 0 || (n_tokens % 32u) != 0);
        id<MTLComputePipelineState> pipeline =
            bc_out ? g_matmul_q8_0_mm_bc_pipeline : g_matmul_q8_0_mm_pipeline;
        int owned = 0;
        id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:wbuf offset:woff atIndex:1];
        [enc setBuffer:xbuf offset:xoff atIndex:2];
        [enc setBuffer:outbuf offset:outoff atIndex:3];
        [enc setThreadgroupMemoryLength:(bc_out ? 8192u : 6144u) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((n_tokens + 31u) / 32u,
                                              (n_out + 63u) / 64u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        qw3_metal_end_compute_encoder(cb, enc);
        if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
        if (cb.status == MTLCommandBufferStatusError) {
            fprintf(stderr, "qw3: Metal Q8_0 prefill mm command failed: %s\n",
                    [[cb.error localizedDescription] UTF8String]);
            return 0;
        }
        return 1;
    }

    struct {
        uint32_t n_in;
        uint32_t n_out;
        uint32_t row_bytes;
        uint32_t n_tokens;
        uint32_t in_offset;
        uint32_t in_stride;
        uint32_t out_offset;
        uint32_t out_stride;
    } args = {
        n_in, n_out, row_bytes, n_tokens, 0, in_stride, 0, out_stride
    };
    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_matmul_q8_0_batch4_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wbuf offset:woff atIndex:1];
    [enc setBuffer:xbuf offset:xoff atIndex:2];
    [enc setBuffer:outbuf offset:outoff atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((n_out + 3u) / 4u,
                                          (n_tokens + 3u) / 4u, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal batch q8_0 matmul command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    return 1;
}

int qw3_metal_session_batch_matmul_q8_0_x0_to_x1(qw3_metal_session *s,
                                                 uint64_t tensor_offset,
                                                 uint32_t n_tokens,
                                                 uint32_t n_in,
                                                 uint32_t n_out) {
    if (!s || !s->obj || n_tokens == 0 || n_in == 0 || n_out == 0 ||
        (n_in % 32) != 0) {
        return 0;
    }
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t x_bytes = (uint64_t)n_tokens * n_in * sizeof(float);
    const uint64_t out_bytes = (uint64_t)n_tokens * n_out * sizeof(float);
    if (!qw3_metal_session_ensure_prefill_buffers(obj, n_tokens,
                                                  x_bytes, out_bytes)) {
        return 0;
    }

    const uint64_t row_bytes = (uint64_t)(n_in / 32u) * 34ull;
    const uint64_t tensor_bytes = row_bytes * (uint64_t)n_out;
    uint64_t inner = 0;
    id<MTLBuffer> wb = qw3_metal_model_view_for(tensor_offset,
                                                tensor_bytes, &inner);
    if (!wb) {
        fprintf(stderr, "qw3: Metal batch q8_0 tensor is outside mapped model views\n");
        return 0;
    }

    return qw3_metal_encode_batch_matmul_q8_0_ex(
        wb, (NSUInteger)inner, obj.prefillX0, 0, obj.prefillX1, 0,
        n_tokens, n_in, n_out, n_in, n_out, (uint32_t)row_bytes, 0);
}

int qw3_metal_session_batch_matmul_q8_0_x1_to_scratch(
    qw3_metal_session *s, uint64_t tensor_offset, uint32_t n_tokens,
    uint32_t n_in, uint32_t n_out, uint32_t out_offset,
    uint32_t out_stride) {
    if (!s || !s->obj || n_tokens == 0 || n_in == 0 || n_out == 0 ||
        (n_in % 32) != 0 || out_stride == 0 ||
        out_offset > out_stride || n_out > out_stride - out_offset) {
        return 0;
    }
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t x_bytes = (uint64_t)n_tokens * n_in * sizeof(float);
    const uint64_t out_bytes =
        (uint64_t)n_tokens * out_stride * sizeof(float);
    if (!obj.prefillX1 || obj.prefillX1.length < x_bytes) return 0;
    if (!qw3_metal_session_ensure_prefill_scratch(obj, n_tokens, out_bytes)) {
        return 0;
    }

    const uint64_t row_bytes = (uint64_t)(n_in / 32u) * 34ull;
    const uint64_t tensor_bytes = row_bytes * (uint64_t)n_out;
    uint64_t inner = 0;
    id<MTLBuffer> wb = qw3_metal_model_view_for(tensor_offset,
                                                tensor_bytes, &inner);
    if (!wb) {
        fprintf(stderr, "qw3: Metal batch q8_0 tensor is outside mapped model views\n");
        return 0;
    }

    const int use_f16 = obj.densePrefill && obj.prefillX1F16 &&
        qw3_metal_dense_f16_x1_enabled(n_tokens) &&
        getenv("QW3_METAL_Q8_NAX_DISABLE") == NULL &&
        n_tokens >= 32u && (n_tokens % 32u) == 0u &&
        (n_in % 64u) == 0u && ((n_out % 64u) == 0u || n_out < 64u);
    if (use_f16 && qw3_metal_encode_batch_matmul_q8_0_ex(
            wb, (NSUInteger)inner, obj.prefillX1F16, 0, obj.prefillScratch,
            (NSUInteger)out_offset * sizeof(float), n_tokens, n_in, n_out,
            n_in, out_stride, (uint32_t)row_bytes, 1)) {
        return 1;
    }
    return qw3_metal_encode_batch_matmul_q8_0_ex(
        wb, (NSUInteger)inner, obj.prefillX1, 0, obj.prefillScratch,
        (NSUInteger)out_offset * sizeof(float), n_tokens, n_in, n_out,
        n_in, out_stride, (uint32_t)row_bytes, 0);
}

int qw3_metal_session_batch_matmul_q8_0_scratch_to_scratch(
    qw3_metal_session *s, uint64_t tensor_offset, uint32_t n_tokens,
    uint32_t n_in, uint32_t n_out, uint32_t in_offset,
    uint32_t out_offset, uint32_t stride) {
    if (!s || !s->obj || n_tokens == 0 || n_in == 0 || n_out == 0 ||
        (n_in % 32) != 0 || stride == 0 ||
        in_offset > stride || out_offset > stride ||
        n_in > stride - in_offset ||
        n_out > stride - out_offset) {
        return 0;
    }
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t scratch_bytes = (uint64_t)n_tokens * stride * sizeof(float);
    if (!obj.prefillScratch || obj.prefillScratch.length < scratch_bytes) {
        return 0;
    }

    const uint64_t row_bytes = (uint64_t)(n_in / 32u) * 34ull;
    const uint64_t tensor_bytes = row_bytes * (uint64_t)n_out;
    uint64_t inner = 0;
    id<MTLBuffer> wb = qw3_metal_model_view_for(tensor_offset,
                                                tensor_bytes, &inner);
    if (!wb) {
        fprintf(stderr, "qw3: Metal batch q8_0 tensor is outside mapped model views\n");
        return 0;
    }

    return qw3_metal_encode_batch_matmul_q8_0_ex(
        wb, (NSUInteger)inner, obj.prefillScratch,
        (NSUInteger)in_offset * sizeof(float), obj.prefillScratch,
        (NSUInteger)out_offset * sizeof(float), n_tokens, n_in, n_out,
        stride, stride, (uint32_t)row_bytes, 0);
}

int qw3_metal_session_batch_matmul_f32_x0_to_x1(qw3_metal_session *s,
                                                uint64_t tensor_offset,
                                                uint32_t n_tokens,
                                                uint32_t n_in,
                                                uint32_t n_out) {
    if (!s || !s->obj || n_tokens == 0 || n_in == 0 || n_out == 0) {
        return 0;
    }
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t x_bytes = (uint64_t)n_tokens * n_in * sizeof(float);
    const uint64_t out_bytes = (uint64_t)n_tokens * n_out * sizeof(float);
    if (!qw3_metal_session_ensure_prefill_buffers(obj, n_tokens,
                                                  x_bytes, out_bytes)) {
        return 0;
    }

    const uint64_t tensor_bytes =
        (uint64_t)n_in * (uint64_t)n_out * sizeof(float);
    uint64_t inner = 0;
    id<MTLBuffer> wb = qw3_metal_model_view_for(tensor_offset,
                                                tensor_bytes, &inner);
    if (!wb) {
        fprintf(stderr, "qw3: Metal batch f32 tensor is outside mapped model views\n");
        return 0;
    }

    struct {
        uint32_t n_in;
        uint32_t n_out;
        uint32_t n_tokens;
        uint32_t in_offset;
        uint32_t in_stride;
        uint32_t out_offset;
        uint32_t out_stride;
    } args = { n_in, n_out, n_tokens, 0, n_in, 0, n_out };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_matmul_f32_batch4_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wb offset:(NSUInteger)inner atIndex:1];
    [enc setBuffer:obj.prefillX0 offset:0 atIndex:2];
    [enc setBuffer:obj.prefillX1 offset:0 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((n_out + 3u) / 4u,
                                          (n_tokens + 3u) / 4u, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal batch f32 matmul command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    return 1;
}

int qw3_metal_session_batch_matmul_f32_x1_to_scratch(
    qw3_metal_session *s, uint64_t tensor_offset, uint32_t n_tokens,
    uint32_t n_in, uint32_t n_out, uint32_t out_offset,
    uint32_t out_stride) {
    if (!s || !s->obj || n_tokens == 0 || n_in == 0 || n_out == 0 ||
        out_stride == 0 || out_offset > out_stride ||
        n_out > out_stride - out_offset) {
        return 0;
    }
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t x_bytes = (uint64_t)n_tokens * n_in * sizeof(float);
    const uint64_t out_bytes =
        (uint64_t)n_tokens * out_stride * sizeof(float);
    if (!obj.prefillX1 || obj.prefillX1.length < x_bytes) return 0;
    if (!qw3_metal_session_ensure_prefill_scratch(obj, n_tokens, out_bytes)) {
        return 0;
    }

    const uint64_t tensor_bytes =
        (uint64_t)n_in * (uint64_t)n_out * sizeof(float);
    uint64_t inner = 0;
    id<MTLBuffer> wb = qw3_metal_model_view_for(tensor_offset,
                                                tensor_bytes, &inner);
    if (!wb) {
        fprintf(stderr, "qw3: Metal batch f32 tensor is outside mapped model views\n");
        return 0;
    }

    struct {
        uint32_t n_in;
        uint32_t n_out;
        uint32_t n_tokens;
        uint32_t in_offset;
        uint32_t in_stride;
        uint32_t out_offset;
        uint32_t out_stride;
    } args = { n_in, n_out, n_tokens, 0, n_in, out_offset, out_stride };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_matmul_f32_batch4_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wb offset:(NSUInteger)inner atIndex:1];
    [enc setBuffer:obj.prefillX1 offset:0 atIndex:2];
    [enc setBuffer:obj.prefillScratch offset:0 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((n_out + 3u) / 4u,
                                          (n_tokens + 3u) / 4u, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal batch f32 scratch matmul command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    return 1;
}

int qw3_metal_session_batch_matmul_f32_pair_x0_to_x1(
    qw3_metal_session *s, uint64_t tensor_a_offset, uint64_t tensor_b_offset,
    uint32_t n_tokens, uint32_t n_in, uint32_t n_out,
    uint32_t out_a_offset, uint32_t out_b_offset, uint32_t out_stride) {
    if (!s || !s->obj || n_tokens == 0 || n_in == 0 || n_out == 0 ||
        out_stride == 0 ||
        out_a_offset > out_stride || out_b_offset > out_stride ||
        n_out > out_stride - out_a_offset ||
        n_out > out_stride - out_b_offset) {
        return 0;
    }
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t x_bytes = (uint64_t)n_tokens * n_in * sizeof(float);
    const uint64_t out_bytes =
        (uint64_t)n_tokens * out_stride * sizeof(float);
    if (!qw3_metal_session_ensure_prefill_buffers(obj, n_tokens,
                                                  x_bytes, out_bytes)) {
        return 0;
    }

    const uint64_t tensor_bytes =
        (uint64_t)n_in * (uint64_t)n_out * sizeof(float);
    uint64_t inner_a = 0, inner_b = 0;
    id<MTLBuffer> wa =
        qw3_metal_model_view_for(tensor_a_offset, tensor_bytes, &inner_a);
    id<MTLBuffer> wb =
        qw3_metal_model_view_for(tensor_b_offset, tensor_bytes, &inner_b);
    if (!wa || !wb) {
        fprintf(stderr, "qw3: Metal batch f32 pair tensor is outside mapped model views\n");
        return 0;
    }

    struct {
        uint32_t n_in;
        uint32_t n_out;
        uint32_t n_tokens;
        uint32_t out_a_offset;
        uint32_t out_b_offset;
        uint32_t out_stride;
    } args = {
        n_in, n_out, n_tokens, out_a_offset, out_b_offset, out_stride
    };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_matmul_f32_pair_batch4_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wa offset:(NSUInteger)inner_a atIndex:1];
    [enc setBuffer:wb offset:(NSUInteger)inner_b atIndex:2];
    [enc setBuffer:obj.prefillX0 offset:0 atIndex:3];
    [enc setBuffer:obj.prefillX1 offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((n_out + 3u) / 4u,
                                          (n_tokens + 3u) / 4u, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal batch f32 pair matmul command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    return 1;
}

int qw3_metal_session_batch_matmul_f32_pair_x1_to_scratch(
    qw3_metal_session *s, uint64_t tensor_a_offset, uint64_t tensor_b_offset,
    uint32_t n_tokens, uint32_t n_in, uint32_t n_out,
    uint32_t out_a_offset, uint32_t out_b_offset, uint32_t out_stride) {
    if (!s || !s->obj || n_tokens == 0 || n_in == 0 || n_out == 0 ||
        out_stride == 0 ||
        out_a_offset > out_stride || out_b_offset > out_stride ||
        n_out > out_stride - out_a_offset ||
        n_out > out_stride - out_b_offset) {
        return 0;
    }
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t x_bytes = (uint64_t)n_tokens * n_in * sizeof(float);
    const uint64_t out_bytes =
        (uint64_t)n_tokens * out_stride * sizeof(float);
    if (!obj.prefillX1 || obj.prefillX1.length < x_bytes) return 0;
    if (!qw3_metal_session_ensure_prefill_scratch(obj, n_tokens, out_bytes)) {
        return 0;
    }

    const uint64_t tensor_bytes =
        (uint64_t)n_in * (uint64_t)n_out * sizeof(float);
    uint64_t inner_a = 0, inner_b = 0;
    id<MTLBuffer> wa =
        qw3_metal_model_view_for(tensor_a_offset, tensor_bytes, &inner_a);
    id<MTLBuffer> wb =
        qw3_metal_model_view_for(tensor_b_offset, tensor_bytes, &inner_b);
    if (!wa || !wb) {
        fprintf(stderr, "qw3: Metal batch f32 pair tensor is outside mapped model views\n");
        return 0;
    }

    struct {
        uint32_t n_in;
        uint32_t n_out;
        uint32_t n_tokens;
        uint32_t out_a_offset;
        uint32_t out_b_offset;
        uint32_t out_stride;
    } args = {
        n_in, n_out, n_tokens, out_a_offset, out_b_offset, out_stride
    };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_matmul_f32_pair_batch4_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wa offset:(NSUInteger)inner_a atIndex:1];
    [enc setBuffer:wb offset:(NSUInteger)inner_b atIndex:2];
    [enc setBuffer:obj.prefillX1 offset:0 atIndex:3];
    [enc setBuffer:obj.prefillScratch offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((n_out + 3u) / 4u,
                                          (n_tokens + 3u) / 4u, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal batch f32 pair scratch matmul command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    return 1;
}

int qw3_metal_session_batch_conv1d_step_from_scratch(
    qw3_metal_session *s, uint64_t weight_offset, uint32_t layer_slot,
    uint32_t n_tokens, uint32_t n_channels, uint32_t qkv_offset,
    uint32_t conv_offset, uint32_t stride) {
    if (!s || !s->obj || n_tokens == 0 || n_channels == 0 ||
        !qw3_metal_session_linear_slot_valid(s, layer_slot) ||
        stride == 0 || qkv_offset > stride || conv_offset > stride ||
        n_channels > stride - qkv_offset ||
        n_channels > stride - conv_offset) {
        return 0;
    }
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t scratch_bytes =
        (uint64_t)n_tokens * stride * sizeof(float);
    const uint64_t state_bytes = (uint64_t)n_channels * 3ull * sizeof(float);
    const uint64_t state_offset = (uint64_t)layer_slot * state_bytes;
    if (!obj.prefillScratch || obj.prefillScratch.length < scratch_bytes ||
        !obj.convState || obj.convState.length < state_offset ||
        obj.convState.length - state_offset < state_bytes) {
        return 0;
    }

    const uint64_t weight_bytes = (uint64_t)n_channels * 4ull * sizeof(float);
    uint64_t weight_inner = 0;
    id<MTLBuffer> wb =
        qw3_metal_model_view_for(weight_offset, weight_bytes, &weight_inner);
    if (!wb) {
        fprintf(stderr, "qw3: Metal batch DeltaNet conv weight is outside mapped model views\n");
        return 0;
    }

    struct {
        uint32_t n_channels;
        uint32_t n_tokens;
        uint32_t qkv_offset;
        uint32_t conv_offset;
        uint32_t stride;
    } args = { n_channels, n_tokens, qkv_offset, conv_offset, stride };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_deltanet_conv1d_batch_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wb offset:(NSUInteger)weight_inner atIndex:1];
    [enc setBuffer:obj.prefillScratch offset:0 atIndex:2];
    [enc setBuffer:obj.convState offset:(NSUInteger)state_offset atIndex:3];
    NSUInteger threads = g_deltanet_conv1d_batch_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    [enc dispatchThreads:MTLSizeMake((NSUInteger)n_tokens * n_channels, 1, 1)
    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [enc setComputePipelineState:g_deltanet_conv1d_batch_state_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:obj.prefillScratch offset:0 atIndex:1];
    [enc setBuffer:obj.convState offset:(NSUInteger)state_offset atIndex:2];
    NSUInteger state_threads =
        g_deltanet_conv1d_batch_state_pipeline.maxTotalThreadsPerThreadgroup;
    if (state_threads > 256) state_threads = 256;
    [enc dispatchThreads:MTLSizeMake((NSUInteger)n_channels, 1, 1)
    threadsPerThreadgroup:MTLSizeMake(state_threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal batch DeltaNet conv command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    return 1;
}

int qw3_metal_session_batch_l2norm_qk_from_scratch(
    qw3_metal_session *s, uint32_t n_tokens, uint32_t conv_offset,
    uint32_t stride, uint32_t n_qk_heads, uint32_t head_dim, float eps) {
    if (!s || !s->obj || n_tokens == 0 || stride == 0 ||
        n_qk_heads == 0 || head_dim == 0) {
        return 0;
    }
    const uint32_t qk_n = n_qk_heads * head_dim;
    if (conv_offset > stride || qk_n > stride - conv_offset ||
        qk_n > stride - (conv_offset + qk_n)) {
        return 0;
    }
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t bytes = (uint64_t)n_tokens * stride * sizeof(float);
    if (!obj.prefillScratch || obj.prefillScratch.length < bytes) return 0;

    struct {
        uint32_t n_tokens;
        uint32_t conv_offset;
        uint32_t stride;
        uint32_t n_qk_heads;
        uint32_t head_dim;
        float eps;
    } args = { n_tokens, conv_offset, stride, n_qk_heads, head_dim, eps };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_l2norm_qk_batch_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:obj.prefillScratch offset:0 atIndex:1];
    [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    NSUInteger threads = g_l2norm_qk_batch_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_qk_heads * n_tokens * 2u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal batch DeltaNet q/k l2norm command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    return 1;
}

int qw3_metal_session_batch_deltanet_fused_gdn_from_scratch(
    qw3_metal_session *s, uint64_t dt_bias_offset, uint64_t a_offset,
    uint64_t norm_weight_offset, uint32_t layer_slot, uint32_t n_tokens,
    uint32_t conv_offset, uint32_t z_offset, uint32_t alpha_offset,
    uint32_t beta_offset, uint32_t inner_offset, uint32_t stride,
    uint32_t q_heads, uint32_t v_heads, uint32_t head_dim, float eps) {
    if (!s || !s->obj || n_tokens == 0 || stride == 0 ||
        q_heads == 0 || v_heads == 0 || head_dim == 0 ||
        !qw3_metal_session_linear_slot_valid(s, layer_slot) ||
        head_dim > 256) {
        return 0;
    }
    const uint32_t qk_n = q_heads * head_dim;
    const uint32_t inner_n = v_heads * head_dim;
    if (conv_offset > stride || z_offset > stride ||
        alpha_offset > stride || beta_offset > stride ||
        inner_offset > stride ||
        2u * qk_n + inner_n > stride - conv_offset ||
        inner_n > stride - z_offset ||
        v_heads > stride - alpha_offset ||
        v_heads > stride - beta_offset ||
        inner_n > stride - inner_offset) {
        return 0;
    }
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t scratch_bytes =
        (uint64_t)n_tokens * stride * sizeof(float);
    const uint64_t state_bytes =
        (uint64_t)v_heads * head_dim * head_dim * sizeof(float);
    const uint64_t state_offset = (uint64_t)layer_slot * state_bytes;
    if (!obj.prefillScratch || obj.prefillScratch.length < scratch_bytes ||
        !obj.deltanetState || obj.deltanetState.length < state_offset ||
        obj.deltanetState.length - state_offset < state_bytes) {
        return 0;
    }

    const uint64_t gates_bytes = (uint64_t)v_heads * sizeof(float);
    const uint64_t weight_bytes = (uint64_t)head_dim * sizeof(float);
    uint64_t dt_inner = 0, a_inner = 0, w_inner = 0;
    id<MTLBuffer> dtb =
        qw3_metal_model_view_for(dt_bias_offset, gates_bytes, &dt_inner);
    id<MTLBuffer> ab =
        qw3_metal_model_view_for(a_offset, gates_bytes, &a_inner);
    id<MTLBuffer> wb =
        qw3_metal_model_view_for(norm_weight_offset, weight_bytes, &w_inner);
    if (!dtb || !ab || !wb ||
        head_dim > g_deltanet_batch_fused_gdn_pipeline.maxTotalThreadsPerThreadgroup) {
        fprintf(stderr, "qw3: Metal batch Gated DeltaNet weights are outside mapped model views\n");
        return 0;
    }

    struct {
        uint32_t q_heads;
        uint32_t v_heads;
        uint32_t head_dim;
        uint32_t n_tokens;
        uint32_t conv_offset;
        uint32_t z_offset;
        uint32_t alpha_offset;
        uint32_t beta_offset;
        uint32_t inner_offset;
        uint32_t stride;
        float eps;
    } args = {
        q_heads, v_heads, head_dim, n_tokens, conv_offset, z_offset,
        alpha_offset, beta_offset, inner_offset, stride, eps
    };

    const int use_tiled =
        getenv("QW3_METAL_BATCH_GDN_LEGACY") == NULL &&
        (head_dim % 4u) == 0u;
    const int use_tiled4 =
        use_tiled && g_deltanet_batch_recur_tiled4_pipeline &&
        getenv("QW3_METAL_BATCH_GDN_TILED4") != NULL;
    const int use_tiled2 =
        use_tiled && !use_tiled4 && g_deltanet_batch_recur_tiled2_pipeline &&
        (head_dim % 8u) == 0u &&
        getenv("QW3_METAL_BATCH_GDN_TILED2_DISABLE") == NULL;
    const int use_packed8 = use_tiled2 && obj.densePrefill && head_dim == 128u &&
        qw3_metal_dense_prefill_fast_enabled(n_tokens) &&
        g_deltanet_batch_recur_packed8_pipeline;
    const char *wy_env = getenv("QW3_METAL_BATCH_GDN_WY");
    const int use_wy32 = use_packed8 && n_tokens >= 32u &&
        g_deltanet_batch_recur_wy32_pipeline &&
        (wy_env && strcmp(wy_env, "1") == 0);
    const char *precomp_env = getenv("QW3_METAL_BATCH_GDN_PRECOMP");
    const int use_packed8_precomp = use_packed8 && !use_wy32 &&
        g_deltanet_batch_prep_gates_pipeline &&
        g_deltanet_batch_recur_packed8_precomp_pipeline &&
        (!precomp_env || strcmp(precomp_env, "0") != 0);
    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    if (use_tiled) {
        if (use_packed8_precomp) {
            [enc setComputePipelineState:g_deltanet_batch_prep_gates_pipeline];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:obj.prefillScratch offset:0 atIndex:1];
            [enc setBuffer:dtb offset:(NSUInteger)dt_inner atIndex:2];
            [enc setBuffer:ab offset:(NSUInteger)a_inner atIndex:3];
            [enc dispatchThreads:MTLSizeMake(v_heads, n_tokens, 1)
                threadsPerThreadgroup:MTLSizeMake(MIN((NSUInteger)v_heads, (NSUInteger)64), 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:g_deltanet_batch_recur_packed8_precomp_pipeline];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:obj.deltanetState offset:(NSUInteger)state_offset atIndex:1];
            [enc setBuffer:obj.prefillScratch offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(head_dim + 15u) / 16u,
                                                  v_heads, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:use_wy32 ?
             g_deltanet_batch_recur_wy32_pipeline :
             use_packed8 ?
             g_deltanet_batch_recur_packed8_pipeline :
             use_tiled4 ? g_deltanet_batch_recur_tiled4_pipeline :
             use_tiled2 ?
             g_deltanet_batch_recur_tiled2_pipeline :
             g_deltanet_batch_recur_tiled_pipeline];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:obj.deltanetState offset:(NSUInteger)state_offset atIndex:1];
            [enc setBuffer:obj.prefillScratch offset:0 atIndex:2];
            [enc setBuffer:dtb offset:(NSUInteger)dt_inner atIndex:3];
            [enc setBuffer:ab offset:(NSUInteger)a_inner atIndex:4];
            if (use_wy32) {
                [enc setThreadgroupMemoryLength:28672u atIndex:0];
            }
            [enc dispatchThreadgroups:MTLSizeMake(use_wy32 ?
                                                  (NSUInteger)(head_dim / 32u) :
                                                  (use_packed8 || use_tiled4) ?
                                                  (NSUInteger)(head_dim + 15u) / 16u :
                                                  use_tiled2 ?
                                                  (NSUInteger)(head_dim + 7u) / 8u :
                                                  (NSUInteger)(head_dim + 3u) / 4u,
                                                  v_heads, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:g_deltanet_batch_gated_rmsnorm_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:obj.prefillScratch offset:0 atIndex:1];
        [enc setBuffer:wb offset:(NSUInteger)w_inner atIndex:2];
        [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
        NSUInteger norm_threads =
            g_deltanet_batch_gated_rmsnorm_pipeline.maxTotalThreadsPerThreadgroup;
        if (norm_threads > 256) norm_threads = 256;
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_tokens * v_heads, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(norm_threads, 1, 1)];
        qw3_metal_end_compute_encoder(cb, enc);
        if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
        if (cb.status == MTLCommandBufferStatusError) {
            fprintf(stderr, "qw3: Metal batch tiled Gated DeltaNet command failed: %s\n",
                    [[cb.error localizedDescription] UTF8String]);
            return 0;
        }
        return 1;
    }

    [enc setComputePipelineState:g_deltanet_batch_fused_gdn_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:obj.deltanetState offset:(NSUInteger)state_offset atIndex:1];
    [enc setBuffer:obj.prefillScratch offset:0 atIndex:2];
    [enc setBuffer:dtb offset:(NSUInteger)dt_inner atIndex:3];
    [enc setBuffer:ab offset:(NSUInteger)a_inner atIndex:4];
    [enc setBuffer:wb offset:(NSUInteger)w_inner atIndex:5];
    [enc setThreadgroupMemoryLength:64 * sizeof(float) atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(v_heads, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(head_dim, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal batch Gated DeltaNet command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    return 1;
}

int qw3_metal_session_batch_residual_rmsnorm_update_x0_from_scratch(
    qw3_metal_session *s, uint64_t weight_offset, uint32_t n_tokens,
    uint32_t n, uint32_t residual_offset, uint32_t residual_stride,
    float eps) {
    if (!s || !s->obj || n_tokens == 0 || n == 0 ||
        residual_stride == 0 || residual_offset > residual_stride ||
        n > residual_stride - residual_offset) {
        return 0;
    }
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t x_bytes = (uint64_t)n_tokens * n * sizeof(float);
    const uint64_t scratch_bytes =
        (uint64_t)n_tokens * residual_stride * sizeof(float);
    if (!obj.prefillX0 || obj.prefillX0.length < x_bytes ||
        !obj.prefillScratch || obj.prefillScratch.length < scratch_bytes) {
        return 0;
    }
    if (!qw3_metal_session_ensure_prefill_buffers(obj, n_tokens, x_bytes,
                                                  x_bytes)) {
        return 0;
    }

    uint64_t inner = 0;
    id<MTLBuffer> wb =
        qw3_metal_model_view_for(weight_offset, (uint64_t)n * sizeof(float),
                                 &inner);
    if (!wb) {
        fprintf(stderr, "qw3: Metal batch residual RMSNorm weight is outside mapped model views\n");
        return 0;
    }

    struct {
        uint32_t n;
        float eps;
        uint32_t n_tokens;
        uint32_t residual_offset;
        uint32_t residual_stride;
    } args = { n, eps, n_tokens, residual_offset, residual_stride };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_residual_rmsnorm_batch_update_x0_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:obj.prefillX0 offset:0 atIndex:1];
    [enc setBuffer:obj.prefillScratch offset:0 atIndex:2];
    [enc setBuffer:wb offset:(NSUInteger)inner atIndex:3];
    [enc setBuffer:obj.prefillX1 offset:0 atIndex:4];
    [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    NSUInteger threads =
        g_residual_rmsnorm_batch_update_x0_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    [enc dispatchThreadgroups:MTLSizeMake(n_tokens, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal batch residual RMSNorm command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    return 1;
}

int qw3_metal_session_batch_silu_mul_scratch_to_scratch(
    qw3_metal_session *s, uint32_t n_tokens, uint32_t n,
    uint32_t a_offset, uint32_t b_offset, uint32_t out_offset,
    uint32_t stride) {
    if (!s || !s->obj || n_tokens == 0 || n == 0 || stride == 0 ||
        a_offset > stride || b_offset > stride || out_offset > stride ||
        n > stride - a_offset || n > stride - b_offset ||
        n > stride - out_offset) {
        return 0;
    }
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t bytes = (uint64_t)n_tokens * stride * sizeof(float);
    if (!obj.prefillScratch || obj.prefillScratch.length < bytes) return 0;

    struct {
        uint32_t n;
        uint32_t n_rows;
        uint32_t stride;
        uint32_t a_offset;
        uint32_t b_offset;
        uint32_t out_offset;
    } args = { n, n_tokens, stride, a_offset, b_offset, out_offset };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_silu_mul_rows_offsets_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:obj.prefillScratch offset:0 atIndex:1];
    [enc setBuffer:obj.prefillScratch offset:0 atIndex:2];
    NSUInteger threads = g_silu_mul_rows_offsets_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    [enc dispatchThreads:MTLSizeMake((NSUInteger)n_tokens * n, 1, 1)
    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal batch scratch SwiGLU command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    return 1;
}

int qw3_metal_session_batch_sigmoid_scale_scratch_add_x0(
    qw3_metal_session *s, uint32_t n_tokens, uint32_t n,
    uint32_t src_offset, uint32_t scalar_offset, uint32_t stride) {
    if (!s || !s->obj || n_tokens == 0 || n == 0 || stride == 0 ||
        src_offset > stride || scalar_offset >= stride ||
        n > stride - src_offset) {
        return 0;
    }
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t x_bytes = (uint64_t)n_tokens * n * sizeof(float);
    const uint64_t scratch_bytes = (uint64_t)n_tokens * stride * sizeof(float);
    if (!obj.prefillX0 || !obj.prefillScratch ||
        obj.prefillX0.length < x_bytes ||
        obj.prefillScratch.length < scratch_bytes) {
        return 0;
    }

    struct {
        uint32_t n;
        uint32_t n_rows;
        uint32_t stride;
        uint32_t a_offset;
        uint32_t b_offset;
        uint32_t out_offset;
    } args = { n, n_tokens, stride, src_offset, scalar_offset, 0 };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_sigmoid_scale_scratch_add_x0_rows_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:obj.prefillX0 offset:0 atIndex:1];
    [enc setBuffer:obj.prefillScratch offset:0 atIndex:2];
    NSUInteger threads =
        g_sigmoid_scale_scratch_add_x0_rows_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    [enc dispatchThreads:MTLSizeMake((NSUInteger)n_tokens * n, 1, 1)
    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal batch shared expert add command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    return 1;
}

int qw3_metal_session_read_batch_x0(qw3_metal_session *s, float *out,
                                    uint32_t n_tokens, uint32_t n_out) {
    if (!s || !s->obj || !out || n_tokens == 0 || n_out == 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t bytes = (uint64_t)n_tokens * n_out * sizeof(float);
    if (!obj.prefillX0 || obj.prefillX0.length < bytes) return 0;
    id<MTLBuffer> readback = [g_device newBufferWithLength:(NSUInteger)bytes
                                                    options:MTLResourceStorageModeShared];
    if (!readback) return 0;
    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    qw3_metal_close_batch_encoder();
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:obj.prefillX0 sourceOffset:0
                toBuffer:readback destinationOffset:0
                    size:(NSUInteger)bytes];
    [blit endEncoding];
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal batch x0 read command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    memcpy(out, readback.contents, (size_t)bytes);
    return 1;
}

int qw3_metal_session_read_batch_x1(qw3_metal_session *s, float *out,
                                    uint32_t n_tokens, uint32_t n_out) {
    if (!s || !s->obj || !out || n_tokens == 0 || n_out == 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t bytes = (uint64_t)n_tokens * n_out * sizeof(float);
    if (!obj.prefillX1 || obj.prefillX1.length < bytes) return 0;
    id<MTLBuffer> readback = [g_device newBufferWithLength:(NSUInteger)bytes
                                                    options:MTLResourceStorageModeShared];
    if (!readback) return 0;
    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    qw3_metal_close_batch_encoder();
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:obj.prefillX1 sourceOffset:0
                toBuffer:readback destinationOffset:0
                    size:(NSUInteger)bytes];
    [blit endEncoding];
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal batch x1 read command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    memcpy(out, readback.contents, (size_t)bytes);
    return 1;
}

int qw3_metal_session_read_batch_scratch(qw3_metal_session *s, float *out,
                                         uint32_t n_tokens,
                                         uint32_t n_out) {
    if (!s || !s->obj || !out || n_tokens == 0 || n_out == 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t bytes = (uint64_t)n_tokens * n_out * sizeof(float);
    if (!obj.prefillScratch || obj.prefillScratch.length < bytes) return 0;
    id<MTLBuffer> readback = [g_device newBufferWithLength:(NSUInteger)bytes
                                                    options:MTLResourceStorageModeShared];
    if (!readback) return 0;
    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    qw3_metal_close_batch_encoder();
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:obj.prefillScratch sourceOffset:0
                toBuffer:readback destinationOffset:0
                    size:(NSUInteger)bytes];
    [blit endEncoding];
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal batch scratch read command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    memcpy(out, readback.contents, (size_t)bytes);
    return 1;
}

int qw3_metal_session_read_conv_state(qw3_metal_session *s,
                                      uint32_t layer_slot,
                                      uint32_t n_channels, float *out) {
    if (!s || !s->obj || !out || n_channels == 0 ||
        !qw3_metal_session_linear_slot_valid(s, layer_slot)) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t bytes = (uint64_t)n_channels * 3ull * sizeof(float);
    const uint64_t offset = (uint64_t)layer_slot * bytes;
    if (!obj.convState || obj.convState.length < offset ||
        obj.convState.length - offset < bytes) {
        return 0;
    }

    id<MTLBuffer> readback = [g_device newBufferWithLength:(NSUInteger)bytes
                                                    options:MTLResourceStorageModeShared];
    if (!readback) return 0;
    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    qw3_metal_close_batch_encoder();
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:obj.convState sourceOffset:(NSUInteger)offset
                toBuffer:readback destinationOffset:0
                    size:(NSUInteger)bytes];
    [blit endEncoding];
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal session conv-state read command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    memcpy(out, readback.contents, (size_t)bytes);
    return 1;
}

int qw3_metal_session_read_deltanet_state(qw3_metal_session *s,
                                          uint32_t layer_slot,
                                          uint32_t v_heads,
                                          uint32_t head_dim, float *out) {
    if (!s || !s->obj || !out || v_heads == 0 || head_dim == 0 ||
        !qw3_metal_session_linear_slot_valid(s, layer_slot)) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t bytes =
        (uint64_t)v_heads * head_dim * head_dim * sizeof(float);
    const uint64_t offset = (uint64_t)layer_slot * bytes;
    if (!obj.deltanetState || obj.deltanetState.length < offset ||
        obj.deltanetState.length - offset < bytes) {
        return 0;
    }

    id<MTLBuffer> readback = [g_device newBufferWithLength:(NSUInteger)bytes
                                                    options:MTLResourceStorageModeShared];
    if (!readback) return 0;
    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    qw3_metal_close_batch_encoder();
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:obj.deltanetState sourceOffset:(NSUInteger)offset
                toBuffer:readback destinationOffset:0
                    size:(NSUInteger)bytes];
    [blit endEncoding];
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal session DeltaNet-state read command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    memcpy(out, readback.contents, (size_t)bytes);
    return 1;
}

int qw3_metal_session_prepare_dense_prefill_buffers(
    qw3_metal_session *s, uint32_t n_tokens, uint32_t n_embd) {
    if (!s || !s->obj || !n_tokens || !n_embd || g_batch_cb) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    obj.densePrefill = YES;
    const uint64_t bytes = (uint64_t)n_tokens * n_embd * sizeof(float);
    return qw3_metal_session_ensure_prefill_buffers(
        obj, n_tokens, bytes, bytes);
}

int qw3_metal_session_copy_x0_x1_to_batch(qw3_metal_session *s,
    uint32_t row, uint32_t n, int copy_x1) {
    if (!s || !s->obj || !n) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t row_bytes = (uint64_t)n * sizeof(float);
    const uint64_t dst_offset = (uint64_t)row * row_bytes;
    if (!obj.x0 || !obj.prefillX0 || obj.x0.length < row_bytes ||
        obj.prefillX0.length < dst_offset + row_bytes ||
        (copy_x1 && (!obj.x1 || !obj.prefillX1 ||
         obj.x1.length < row_bytes ||
         obj.prefillX1.length < dst_offset + row_bytes))) return 0;
    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    if (!cb) return 0;
    qw3_metal_close_batch_encoder();
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:obj.x0 sourceOffset:0
                toBuffer:obj.prefillX0 destinationOffset:(NSUInteger)dst_offset
                    size:(NSUInteger)row_bytes];
    if (copy_x1) {
        [blit copyFromBuffer:obj.x1 sourceOffset:0
                    toBuffer:obj.prefillX1
          destinationOffset:(NSUInteger)dst_offset
                        size:(NSUInteger)row_bytes];
    }
    [blit endEncoding];
    return qw3_metal_finish_command_buffer(cb, owned,
                                             "dense batch state copy");
}

int qw3_metal_session_copy_batch_x0_to_x0(qw3_metal_session *s,
                                          uint32_t row, uint32_t n) {
    if (!s || !s->obj || n == 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t row_bytes = (uint64_t)n * sizeof(float);
    const uint64_t src_offset = (uint64_t)row * row_bytes;
    if (!obj.prefillX0 || !obj.x0 ||
        obj.prefillX0.length < src_offset + row_bytes ||
        obj.x0.length < row_bytes) {
        return 0;
    }

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    qw3_metal_close_batch_encoder();
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:obj.prefillX0 sourceOffset:(NSUInteger)src_offset
                toBuffer:obj.x0 destinationOffset:0
                    size:(NSUInteger)row_bytes];
    [blit endEncoding];
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal batch x0 copy command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    return 1;
}

int qw3_metal_session_copy_batch_x1_to_x1(qw3_metal_session *s,
                                          uint32_t row, uint32_t n) {
    if (!s || !s->obj || !n) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t row_bytes = (uint64_t)n * sizeof(float);
    const uint64_t src_offset = (uint64_t)row * row_bytes;
    if (!obj.prefillX1 || !obj.x1 ||
        obj.prefillX1.length < src_offset + row_bytes ||
        obj.x1.length < row_bytes) return 0;
    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    if (!cb) return 0;
    qw3_metal_close_batch_encoder();
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:obj.prefillX1 sourceOffset:(NSUInteger)src_offset
                toBuffer:obj.x1 destinationOffset:0
                    size:(NSUInteger)row_bytes];
    [blit endEncoding];
    return qw3_metal_finish_command_buffer(cb, owned,
                                             "dense batch x1 copy");
}

int qw3_metal_session_write_x0(qw3_metal_session *s, const float *x,
                               uint32_t n) {
    if (!s || !s->obj || !x || n == 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t bytes = (uint64_t)n * sizeof(float);
    if (!obj.x0 || obj.x0.length < bytes) return 0;

    id<MTLBuffer> xb = [g_device newBufferWithBytes:x
                                             length:(NSUInteger)bytes
                                            options:MTLResourceStorageModeShared];
    if (!xb) return 0;
    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    qw3_metal_close_batch_encoder();
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:xb sourceOffset:0
                toBuffer:obj.x0 destinationOffset:0
                    size:(NSUInteger)bytes];
    [blit endEncoding];
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal session write x0 command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    return 1;
}

int qw3_metal_session_read_x0(qw3_metal_session *s, float *out,
                              uint32_t n) {
    if (!s || !s->obj || !out || n == 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t bytes = (uint64_t)n * sizeof(float);
    if (!obj.x0 || obj.x0.length < bytes) return 0;

    id<MTLBuffer> readback = [g_device newBufferWithLength:(NSUInteger)bytes
                                                    options:MTLResourceStorageModeShared];
    if (!readback) return 0;
    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    qw3_metal_close_batch_encoder();
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:obj.x0 sourceOffset:0
                toBuffer:readback destinationOffset:0
                    size:(NSUInteger)bytes];
    [blit endEncoding];
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal session read x0 command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    memcpy(out, readback.contents, (size_t)bytes);
    return 1;
}

int qw3_metal_session_read_scratch(qw3_metal_session *s, float *out,
                                    uint32_t offset, uint32_t n) {
    if (!s || !s->obj || !out || !n) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t bytes = (uint64_t)n * sizeof(float);
    const uint64_t start = (uint64_t)offset * sizeof(float);
    if (!obj.scratch || start > obj.scratch.length ||
        bytes > obj.scratch.length - start) return 0;
    id<MTLBuffer> readback = [g_device newBufferWithLength:(NSUInteger)bytes
                                   options:MTLResourceStorageModeShared];
    if (!readback) return 0;
    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    if (!cb) return 0;
    qw3_metal_close_batch_encoder();
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:obj.scratch sourceOffset:(NSUInteger)start
                toBuffer:readback destinationOffset:0 size:(NSUInteger)bytes];
    [blit endEncoding];
    if (!qw3_metal_finish_command_buffer(cb, owned, "read scratch")) return 0;
    if (cb.status == MTLCommandBufferStatusError) return 0;
    memcpy(out, readback.contents, (size_t)bytes);
    return 1;
}

int qw3_metal_session_add_moe_to_x0(qw3_metal_session *s, const float *moe,
                                    uint32_t n) {
    if (!s || !s->obj || !moe || n == 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t bytes = (uint64_t)n * sizeof(float);
    if (!obj.x0 || !obj.x1 || obj.x0.length < bytes || obj.x1.length < bytes) {
        return 0;
    }
    id<MTLBuffer> mb = [g_device newBufferWithBytes:moe
                                             length:(NSUInteger)bytes
                                            options:MTLResourceStorageModeShared];
    if (!mb) return 0;
    struct {
        uint32_t n;
        float scale;
    } args = { n, 1.0f };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_add_moe_to_x0_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:obj.x0 offset:0 atIndex:1];
    [enc setBuffer:obj.x1 offset:0 atIndex:2];
    [enc setBuffer:mb offset:0 atIndex:3];
    NSUInteger threads = g_add_moe_to_x0_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    [enc dispatchThreads:MTLSizeMake(n, 1, 1)
    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal session add MoE command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    return 1;
}

int qw3_metal_session_silu_mul_scratch_to_inner(qw3_metal_session *s,
                                                uint32_t a_offset,
                                                uint32_t b_offset,
                                                uint32_t n) {
    if (!s || !s->obj || n == 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t a_bytes = (uint64_t)a_offset * sizeof(float);
    const uint64_t b_bytes = (uint64_t)b_offset * sizeof(float);
    const uint64_t bytes = (uint64_t)n * sizeof(float);
    if (!obj.scratch || !obj.inner ||
        obj.scratch.length < a_bytes + bytes ||
        obj.scratch.length < b_bytes + bytes ||
        obj.inner.length < bytes) {
        return 0;
    }
    struct {
        uint32_t n;
        uint32_t a_offset;
        uint32_t b_offset;
    } args = { n, a_offset, b_offset };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_silu_mul_offsets_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:obj.scratch offset:0 atIndex:1];
    [enc setBuffer:obj.inner offset:0 atIndex:2];
    NSUInteger threads = g_silu_mul_offsets_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    [enc dispatchThreads:MTLSizeMake(n, 1, 1)
    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal session scratch silu_mul command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    return 1;
}

int qw3_metal_session_scale_x1_by_scratch_scalar_add_x0(qw3_metal_session *s,
                                                        uint32_t scalar_offset,
                                                        uint32_t n) {
    if (!s || !s->obj || n == 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t bytes = (uint64_t)n * sizeof(float);
    const uint64_t scalar_bytes = (uint64_t)scalar_offset * sizeof(float);
    if (!obj.x0 || !obj.x1 || !obj.scratch ||
        obj.x0.length < bytes || obj.x1.length < bytes ||
        obj.scratch.length < scalar_bytes + sizeof(float)) {
        return 0;
    }
    struct {
        uint32_t n;
        uint32_t a_offset;
        uint32_t b_offset;
    } args = { n, scalar_offset, 0 };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_scale_x1_scalar_add_x0_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:obj.x0 offset:0 atIndex:1];
    [enc setBuffer:obj.x1 offset:0 atIndex:2];
    [enc setBuffer:obj.scratch offset:0 atIndex:3];
    NSUInteger threads = g_scale_x1_scalar_add_x0_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    [enc dispatchThreads:MTLSizeMake(n, 1, 1)
    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal session shared add command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    return 1;
}

int qw3_metal_session_scale_x1_add_x0(qw3_metal_session *s,
                                      float scale,
                                      uint32_t n) {
    if (!s || !s->obj || n == 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t bytes = (uint64_t)n * sizeof(float);
    if (!obj.x0 || !obj.x1 || obj.x0.length < bytes || obj.x1.length < bytes) {
        return 0;
    }
    struct {
        uint32_t n;
        float scale;
    } args = { n, scale };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_scale_x1_add_x0_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:obj.x0 offset:0 atIndex:1];
    [enc setBuffer:obj.x1 offset:0 atIndex:2];
    NSUInteger threads = g_scale_x1_add_x0_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    [enc dispatchThreads:MTLSizeMake(n, 1, 1)
    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal session scale-add command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    return 1;
}

int qw3_metal_session_scale_scratch_add_x0(qw3_metal_session *s,
                                           uint32_t scratch_offset,
                                           float scale,
                                           uint32_t n) {
    if (!s || !s->obj || n == 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t bytes = (uint64_t)n * sizeof(float);
    const uint64_t scratch_offset_bytes = (uint64_t)scratch_offset * sizeof(float);
    if (!obj.x0 || !obj.scratch || obj.x0.length < bytes ||
        obj.scratch.length < scratch_offset_bytes ||
        obj.scratch.length - scratch_offset_bytes < bytes) {
        return 0;
    }
    struct {
        uint32_t n;
        uint32_t a_offset;
        uint32_t b_offset;
    } args = { n, scratch_offset, 0 };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_scale_scratch_add_x0_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBytes:&scale length:sizeof(scale) atIndex:1];
    [enc setBuffer:obj.x0 offset:0 atIndex:2];
    [enc setBuffer:obj.scratch offset:0 atIndex:3];
    NSUInteger threads = g_scale_scratch_add_x0_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    [enc dispatchThreads:MTLSizeMake(n, 1, 1)
    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal session scratch scale-add command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    return 1;
}

int qw3_metal_session_rmsnorm_weight_f32(qw3_metal_session *s,
                                         uint64_t weight_offset,
                                         uint32_t n, float eps,
                                         float *out) {
    if (!s || !s->obj || n == 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t bytes = (uint64_t)n * sizeof(float);
    if (!obj.x0 || !obj.x1 || obj.x0.length < bytes || obj.x1.length < bytes) {
        return 0;
    }

    const uint64_t weight_bytes = (uint64_t)n * sizeof(float);
    if (!g_model_map_ptr || weight_offset > g_model_map_size ||
        weight_bytes > g_model_map_size - weight_offset) {
        fprintf(stderr, "qw3: Metal session RMSNorm weight is outside mapped model\n");
        return 0;
    }
    uint64_t weight_inner = 0;
    id<MTLBuffer> wb = qw3_metal_model_view_for(weight_offset, weight_bytes, &weight_inner);
    if (!wb) return 0;

    struct {
        uint32_t n;
        float eps;
    } args = { n, eps };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_rmsnorm_weight_f32_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:obj.x0 offset:0 atIndex:1];
    [enc setBuffer:wb offset:(NSUInteger)weight_inner atIndex:2];
    [enc setBuffer:obj.x1 offset:0 atIndex:3];
    [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    NSUInteger threads = g_rmsnorm_weight_f32_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    if (threads < 32) threads = 32;
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);

    id<MTLBuffer> readback = nil;
    if (out) {
        readback = [g_device newBufferWithLength:(NSUInteger)bytes
                                         options:MTLResourceStorageModeShared];
        if (!readback) return 0;
        qw3_metal_close_batch_encoder();
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:obj.x1 sourceOffset:0
                    toBuffer:readback destinationOffset:0
                        size:(NSUInteger)bytes];
        [blit endEncoding];
    }

    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal session RMSNorm command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    if (out) memcpy(out, readback.contents, (size_t)bytes);
    return 1;
}

int qw3_metal_session_matvec_q8_0_x1(qw3_metal_session *s,
                                     uint64_t tensor_offset,
                                     uint32_t n_in, uint32_t n_out,
                                     float *out) {
    return qw3_metal_session_matvec_q8_0_x1_to_scratch(
        s, tensor_offset, n_in, n_out, 0, out);
}

int qw3_metal_session_matvec_q8_0_x1_to_scratch(qw3_metal_session *s,
                                                uint64_t tensor_offset,
                                                uint32_t n_in,
                                                uint32_t n_out,
                                                uint32_t out_offset,
                                                float *out) {
    if (!s || !s->obj || n_in == 0 || n_out == 0 || (n_in % 32) != 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t x_bytes = (uint64_t)n_in * sizeof(float);
    const uint64_t out_bytes = (uint64_t)n_out * sizeof(float);
    const uint64_t out_offset_bytes = (uint64_t)out_offset * sizeof(float);
    if (!obj.x1 || !obj.scratch ||
        obj.x1.length < x_bytes ||
        obj.scratch.length < out_offset_bytes ||
        obj.scratch.length - out_offset_bytes < out_bytes) {
        return 0;
    }

    const uint64_t row_bytes = (uint64_t)(n_in / 32) * 34ull;
    const uint64_t tensor_bytes = row_bytes * (uint64_t)n_out;
    uint64_t inner = 0;
    id<MTLBuffer> wb = qw3_metal_model_view_for(tensor_offset, tensor_bytes, &inner);
    if (!wb) {
        fprintf(stderr, "qw3: Metal session q8_0 matvec tensor is outside mapped model views\n");
        return 0;
    }

    struct {
        uint32_t n_in;
        uint32_t n_out;
        uint32_t row_bytes;
    } args = { n_in, n_out, (uint32_t)row_bytes };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_matvec_q8_0_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wb offset:(NSUInteger)inner atIndex:1];
    [enc setBuffer:obj.x1 offset:0 atIndex:2];
    [enc setBuffer:obj.scratch offset:(NSUInteger)out_offset_bytes atIndex:3];
    [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    NSUInteger threads = qw3_metal_matvec_threads(
        g_matvec_q8_0_pipeline, n_in / 32u);
    [enc dispatchThreadgroups:MTLSizeMake(n_out, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);

    id<MTLBuffer> readback = nil;
    if (out) {
        readback = [g_device newBufferWithLength:(NSUInteger)out_bytes
                                         options:MTLResourceStorageModeShared];
        if (!readback) return 0;
        qw3_metal_close_batch_encoder();
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:obj.scratch sourceOffset:(NSUInteger)out_offset_bytes
                    toBuffer:readback destinationOffset:0
                        size:(NSUInteger)out_bytes];
        [blit endEncoding];
    }

    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal session q8_0 matvec command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    if (out) memcpy(out, readback.contents, (size_t)out_bytes);
    return 1;
}

int qw3_metal_session_matvec_iq4_xs_x1_to_scratch(
        qw3_metal_session *s, uint64_t tensor_offset,
        uint32_t n_in, uint32_t n_out, uint32_t out_offset, float *out) {
    if (!s || !s->obj || n_in == 0 || n_out == 0 ||
        (n_in % 256u) != 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t x_bytes = (uint64_t)n_in * sizeof(float);
    const uint64_t out_bytes = (uint64_t)n_out * sizeof(float);
    const uint64_t out_offset_bytes = (uint64_t)out_offset * sizeof(float);
    if (!obj.x1 || !obj.scratch || obj.x1.length < x_bytes ||
        obj.scratch.length < out_offset_bytes ||
        obj.scratch.length - out_offset_bytes < out_bytes) {
        return 0;
    }

    const uint64_t row_bytes = (uint64_t)(n_in / 256u) * 136ull;
    const uint64_t tensor_bytes = row_bytes * (uint64_t)n_out;
    uint64_t inner = 0;
    id<MTLBuffer> wb = qw3_metal_model_view_for(tensor_offset,
                                                tensor_bytes, &inner);
    if (!wb) {
        fprintf(stderr,
                "qw3: Metal session iq4_xs matvec tensor is outside mapped model views\n");
        return 0;
    }

    struct {
        uint32_t n_in;
        uint32_t n_out;
        uint32_t row_bytes;
    } args = { n_in, n_out, (uint32_t)row_bytes };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_matvec_iq4_xs_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wb offset:(NSUInteger)inner atIndex:1];
    [enc setBuffer:obj.x1 offset:0 atIndex:2];
    [enc setBuffer:obj.scratch offset:(NSUInteger)out_offset_bytes atIndex:3];
    [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    // The fast kernel assigns two rows to each of two SIMD groups, so one
    // 64-thread group covers four output rows.
    [enc dispatchThreadgroups:MTLSizeMake((n_out + 3u) / 4u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
    qw3_metal_end_compute_encoder(cb, enc);

    id<MTLBuffer> readback = nil;
    if (out) {
        readback = [g_device newBufferWithLength:(NSUInteger)out_bytes
                                         options:MTLResourceStorageModeShared];
        if (!readback) return 0;
        qw3_metal_close_batch_encoder();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:obj.scratch
                sourceOffset:(NSUInteger)out_offset_bytes
                    toBuffer:readback destinationOffset:0
                        size:(NSUInteger)out_bytes];
        [blit endEncoding];
    }

    if (!qw3_metal_finish_command_buffer(cb, owned, "iq4_xs matvec")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal session iq4_xs matvec command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    if (out) memcpy(out, readback.contents, (size_t)out_bytes);
    return 1;
}

static int qw3_metal_session_matvec_dense_iq(
        qw3_metal_session *s, uint64_t tensor_offset,
        uint32_t n_in, uint32_t n_out, uint32_t out_offset,
        uint32_t block_bytes, id<MTLComputePipelineState> pipeline,
        id<MTLBuffer> grid, int input_inner, int output_x1,
        const char *name, float *out) {
    if (!s || !s->obj || !pipeline || !grid || n_in == 0 || n_out == 0 ||
        (n_in % 256u) != 0) return 0;
    id<MTLBuffer> signs = nil;
    if (!qw3_metal_dense_iq_buffers(&signs, NULL, NULL, NULL)) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    id<MTLBuffer> input = input_inner ? obj.inner : obj.x1;
    id<MTLBuffer> output = output_x1 ? obj.x1 : obj.scratch;
    const uint64_t input_bytes = (uint64_t)n_in * sizeof(float);
    const uint64_t out_bytes = (uint64_t)n_out * sizeof(float);
    const uint64_t out_offset_bytes = output_x1 ? 0 :
        (uint64_t)out_offset * sizeof(float);
    if (!input || !output || input.length < input_bytes ||
        output.length < out_offset_bytes ||
        output.length - out_offset_bytes < out_bytes) return 0;

    const uint64_t row_bytes = (uint64_t)(n_in / 256u) * block_bytes;
    const uint64_t tensor_bytes = row_bytes * (uint64_t)n_out;
    uint64_t model_offset = 0;
    id<MTLBuffer> wb = qw3_metal_model_view_for(
        tensor_offset, tensor_bytes, &model_offset);
    if (!wb) {
        fprintf(stderr, "qw3: Metal session %s tensor is outside mapped model views\n",
                name);
        return 0;
    }
    struct {
        uint32_t n_in;
        uint32_t n_out;
        uint32_t row_bytes;
    } args = { n_in, n_out, (uint32_t)row_bytes };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    id<MTLComputePipelineState> grouped_pipeline = nil;
    if (g_dense_iq2_vector && g_dense_iq2_simdgroups == 8u &&
        n_in >= 4096u && n_out >= 4096u) {
        if (pipeline == g_matvec_iq2_xxs_pipeline) grouped_pipeline = g_matvec_iq2_xxs_sg8_pipeline;
        if (pipeline == g_matvec_iq2_xs_pipeline) grouped_pipeline = g_matvec_iq2_xs_sg8_pipeline;
        if (pipeline == g_matvec_iq2_s_pipeline) grouped_pipeline = g_matvec_iq2_s_sg8_pipeline;
        if (pipeline == g_matvec_iq3_xxs_pipeline) grouped_pipeline = g_matvec_iq3_xxs_sg8_pipeline;
        if (pipeline == g_matvec_iq3_s_pipeline) grouped_pipeline = g_matvec_iq3_s_sg8_pipeline;
    }
    const int grouped = grouped_pipeline != nil;
    [enc setComputePipelineState:grouped ? grouped_pipeline : pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wb offset:(NSUInteger)model_offset atIndex:1];
    [enc setBuffer:input offset:0 atIndex:2];
    [enc setBuffer:output offset:(NSUInteger)out_offset_bytes atIndex:3];
    [enc setBuffer:grid offset:0 atIndex:4];
    if (pipeline != g_matvec_iq1_pipeline) {
        [enc setBuffer:signs offset:0 atIndex:5];
        [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    }
    const int iq3s_fast = pipeline == g_matvec_iq3_s_pipeline;
    const int iq3xxs_fast = pipeline == g_matvec_iq3_xxs_pipeline;
    const int iq2_fast = g_dense_iq2_vector &&
        (pipeline == g_matvec_iq2_xxs_pipeline ||
         pipeline == g_matvec_iq2_xs_pipeline || pipeline == g_matvec_iq2_s_pipeline);
    const NSUInteger iq1_groups = pipeline == g_matvec_iq1_pipeline ? g_iq1_decode_simdgroups : 0;
    NSUInteger threads = iq1_groups ? 32u * iq1_groups : grouped ? 256u : (iq3s_fast || iq3xxs_fast || iq2_fast) ? 64u :
        qw3_metal_matvec_threads(pipeline, n_in / 256u);
    NSUInteger groups = iq1_groups ? (n_out + iq1_groups - 1) / iq1_groups :
        grouped ? (n_out + 31u) / 32u : iq3s_fast ? (n_out + 7u) / 8u :
        (iq3xxs_fast || iq2_fast) ? (n_out + 3u) / 4u : n_out;
    [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);

    id<MTLBuffer> readback = nil;
    if (out) {
        readback = [g_device newBufferWithLength:(NSUInteger)out_bytes
                                         options:MTLResourceStorageModeShared];
        if (!readback) return 0;
        qw3_metal_close_batch_encoder();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:output sourceOffset:(NSUInteger)out_offset_bytes
                    toBuffer:readback destinationOffset:0
                        size:(NSUInteger)out_bytes];
        [blit endEncoding];
    }
    if (!qw3_metal_finish_command_buffer(cb, owned, name)) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal session %s command failed: %s\n",
                name, [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    if (out) memcpy(out, readback.contents, (size_t)out_bytes);
    return 1;
}

int qw3_metal_session_matvec_iq2_xs_x1_to_scratch(
        qw3_metal_session *s, uint64_t tensor_offset,
        uint32_t n_in, uint32_t n_out, uint32_t out_offset, float *out) {
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;
    id<MTLBuffer> grid = nil;
    if (!qw3_metal_dense_iq_buffers(NULL, &grid, NULL, NULL)) return 0;
    return qw3_metal_session_matvec_dense_iq(
        s, tensor_offset, n_in, n_out, out_offset, 74,
        g_matvec_iq2_xs_pipeline, grid, 0, 0, "iq2_xs matvec", out);
}

static int qw3_metal_session_matvec_iq2_xxs_x1_to_scratch(
        qw3_metal_session *s, uint64_t tensor_offset,
        uint32_t n_in, uint32_t n_out, uint32_t out_offset, float *out) {
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;
    if (!qw3_metal_dense_iq_buffers(NULL, NULL, NULL, NULL)) return 0;
    return qw3_metal_session_matvec_dense_iq(
        s, tensor_offset, n_in, n_out, out_offset, 66,
        g_matvec_iq2_xxs_pipeline, g_iq2xxs_kgrid_buffer,
        0, 0, "iq2_xxs matvec", out);
}

int qw3_metal_session_matvec_iq2_s_x1_to_scratch(
        qw3_metal_session *s, uint64_t tensor_offset,
        uint32_t n_in, uint32_t n_out, uint32_t out_offset, float *out) {
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;
    id<MTLBuffer> grid = nil;
    if (!qw3_metal_dense_iq_buffers(NULL, NULL, &grid, NULL)) return 0;
    return qw3_metal_session_matvec_dense_iq(
        s, tensor_offset, n_in, n_out, out_offset, 82,
        g_matvec_iq2_s_pipeline, grid, 0, 0, "iq2_s matvec", out);
}

int qw3_metal_session_matvec_iq3_xxs_inner_to_x1(
        qw3_metal_session *s, uint64_t tensor_offset,
        uint32_t n_in, uint32_t n_out, float *out) {
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;
    id<MTLBuffer> grid = nil;
    if (!qw3_metal_dense_iq_buffers(NULL, NULL, NULL, &grid)) return 0;
    return qw3_metal_session_matvec_dense_iq(
        s, tensor_offset, n_in, n_out, 0, 98,
        g_matvec_iq3_xxs_pipeline, grid, 1, 1, "iq3_xxs matvec", out);
}

int qw3_metal_session_matvec_iq3_s_pair_x1_to_scratch(
    qw3_metal_session *s, uint64_t gate_offset, uint64_t up_offset,
    uint32_t n_in, uint32_t n_out) {
    if (!s || !s->obj || !n_in || !n_out || (n_in % 256u) != 0u)
        return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;
    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t x_bytes = (uint64_t)n_in * sizeof(float);
    const uint64_t out_bytes = (uint64_t)n_out * 2u * sizeof(float);
    const uint64_t row_bytes = (uint64_t)(n_in / 256u) * 110ull;
    const uint64_t weight_bytes = row_bytes * n_out;
    if (!obj.x1 || obj.x1.length < x_bytes ||
        !obj.scratch || obj.scratch.length < out_bytes ||
        row_bytes > UINT32_MAX || !g_matvec_iq3_s_pair_pipeline) return 0;
    uint64_t gate_inner = 0, up_inner = 0;
    id<MTLBuffer> gate = qw3_metal_model_view_for(
        gate_offset, weight_bytes, &gate_inner);
    id<MTLBuffer> up = qw3_metal_model_view_for(
        up_offset, weight_bytes, &up_inner);
    id<MTLBuffer> kgrid = qw3_metal_iq3s_kgrid_buffer();
    if (!gate || !up || !kgrid) return 0;
    struct { uint32_t n_in, n_out, row_bytes; } args = {
        n_in, n_out, (uint32_t)row_bytes
    };
    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    if (!cb) return 0;
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_matvec_iq3_s_pair_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:gate offset:(NSUInteger)gate_inner atIndex:1];
    [enc setBuffer:up offset:(NSUInteger)up_inner atIndex:2];
    [enc setBuffer:obj.x1 offset:0 atIndex:3];
    [enc setBuffer:obj.scratch offset:0 atIndex:4];
    [enc setBuffer:kgrid offset:0 atIndex:5];
    [enc setThreadgroupMemoryLength:64u * sizeof(float) atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake((n_out + 7u) / 8u, 1u, 1u)
         threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
    qw3_metal_end_compute_encoder(cb, enc);
    return qw3_metal_finish_command_buffer(cb, owned,
                                            "dense IQ3_S gate/up pair");
}

int qw3_metal_session_matvec_iq4_xs_pair_x1_to_scratch(
    qw3_metal_session *s, uint64_t gate_offset, uint64_t up_offset,
    uint32_t n_in, uint32_t n_out) {
    if (!s || !s->obj || !n_in || !n_out || (n_in % 256u) != 0u)
        return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;
    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t x_bytes = (uint64_t)n_in * sizeof(float);
    const uint64_t out_bytes = (uint64_t)n_out * 2u * sizeof(float);
    const uint64_t row_bytes = (uint64_t)(n_in / 256u) * 136ull;
    const uint64_t weight_bytes = row_bytes * n_out;
    if (!obj.x1 || obj.x1.length < x_bytes ||
        !obj.scratch || obj.scratch.length < out_bytes ||
        row_bytes > UINT32_MAX || !g_matvec_iq4_xs_pair_pipeline)
        return 0;
    uint64_t gate_inner = 0, up_inner = 0;
    id<MTLBuffer> gate = qw3_metal_model_view_for(
        gate_offset, weight_bytes, &gate_inner);
    id<MTLBuffer> up = qw3_metal_model_view_for(
        up_offset, weight_bytes, &up_inner);
    if (!gate || !up) return 0;
    struct { uint32_t n_in, n_out, row_bytes; } args = {
        n_in, n_out, (uint32_t)row_bytes
    };
    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    if (!cb) return 0;
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_matvec_iq4_xs_pair_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:gate offset:(NSUInteger)gate_inner atIndex:1];
    [enc setBuffer:up offset:(NSUInteger)up_inner atIndex:2];
    [enc setBuffer:obj.x1 offset:0 atIndex:3];
    [enc setBuffer:obj.scratch offset:0 atIndex:4];
    [enc setThreadgroupMemoryLength:32u * sizeof(float) atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake((n_out + 3u) / 4u, 1u, 1u)
         threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
    qw3_metal_end_compute_encoder(cb, enc);
    return qw3_metal_finish_command_buffer(cb, owned,
                                            "dense IQ4_XS gate/up pair");
}

static uint32_t qw3_metal_iq_pair_block_bytes(uint32_t t) {
    if (t == 16u) return 66u;
    if (t == 17u) return 74u;
    if (t == 18u) return 98u;
    if (t == 21u) return 110u;
    if (t == 22u) return 82u;
    return 0u;
}

static id<MTLBuffer> qw3_metal_iq_pair_grid_buffer(uint32_t t) {
    if (t == 16u) return g_iq2xxs_kgrid_buffer;
    if (t == 17u) return g_iq2xs_kgrid_buffer;
    if (t == 18u) return g_iq3xxs_kgrid_buffer;
    if (t == 21u) return qw3_metal_iq3s_kgrid_buffer();
    if (t == 22u) return g_iq2s_kgrid_buffer;
    return nil;
}

int qw3_metal_session_matvec_dense_pair_swiglu_x1_to_inner(
    qw3_metal_session *s,
    uint64_t gate_offset, uint32_t gate_type,
    uint64_t up_offset, uint32_t up_type,
    uint32_t n_in, uint32_t n_out) {
    if (!s || !s->obj || !n_in || !n_out || (n_in % 256u) != 0u) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;
    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t x_bytes = (uint64_t)n_in * sizeof(float);
    const uint64_t out_bytes = (uint64_t)n_out * sizeof(float);
    if (!obj.x1 || obj.x1.length < x_bytes ||
        !obj.inner || obj.inner.length < out_bytes) return 0;

    if (gate_type == 23u && up_type == 23u) {
        if (!g_matvec_iq4_xs_pair_swiglu_pipeline) return 0;
        const uint64_t row_bytes = (uint64_t)(n_in / 256u) * 136ull;
        const uint64_t weight_bytes = row_bytes * n_out;
        if (row_bytes > UINT32_MAX) return 0;
        uint64_t gate_inner = 0, up_inner = 0;
        id<MTLBuffer> gate = qw3_metal_model_view_for(gate_offset, weight_bytes, &gate_inner);
        id<MTLBuffer> up = qw3_metal_model_view_for(up_offset, weight_bytes, &up_inner);
        if (!gate || !up) return 0;
        struct { uint32_t n_in, n_out, row_bytes; } args = { n_in, n_out, (uint32_t)row_bytes };
        int owned = 0;
        id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
        [enc setComputePipelineState:g_matvec_iq4_xs_pair_swiglu_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:gate offset:(NSUInteger)gate_inner atIndex:1];
        [enc setBuffer:up offset:(NSUInteger)up_inner atIndex:2];
        [enc setBuffer:obj.x1 offset:0 atIndex:3];
        [enc setBuffer:obj.inner offset:0 atIndex:4];
        [enc setThreadgroupMemoryLength:32u * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((n_out + 3u) / 4u, 1u, 1u)
             threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
        qw3_metal_end_compute_encoder(cb, enc);
        return qw3_metal_finish_command_buffer(cb, owned, "dense IQ4_XS pair SwiGLU");
    }

    id<MTLComputePipelineState> pipeline = nil;
    uint32_t swap_gate = 0u;
    uint32_t type_a = gate_type, type_b = up_type;
    uint64_t off_a = gate_offset, off_b = up_offset;
    if (gate_type == 18u && up_type == 18u) {
        pipeline = g_matvec_pair_iq3xxs_iq3xxs_swiglu_pipeline;
    } else if (gate_type == 18u && up_type == 21u) {
        pipeline = g_matvec_pair_iq3xxs_iq3s_swiglu_pipeline;
    } else if (gate_type == 21u && up_type == 18u) {
        pipeline = g_matvec_pair_iq3xxs_iq3s_swiglu_pipeline;
        type_a = 18u; type_b = 21u; off_a = up_offset; off_b = gate_offset; swap_gate = 1u;
    } else if (gate_type == 21u && up_type == 21u) {
        pipeline = g_matvec_pair_iq3s_iq3s_swiglu_pipeline;
    } else if (gate_type == 22u && up_type == 22u) {
        pipeline = g_matvec_pair_iq2s_iq2s_swiglu_pipeline;
    } else if (gate_type == 22u && up_type == 18u) {
        pipeline = g_matvec_pair_iq2s_iq3xxs_swiglu_pipeline;
    } else if (gate_type == 18u && up_type == 22u) {
        pipeline = g_matvec_pair_iq2s_iq3xxs_swiglu_pipeline;
        type_a = 22u; type_b = 18u; off_a = up_offset; off_b = gate_offset; swap_gate = 1u;
    } else if (gate_type == 22u && up_type == 21u) {
        pipeline = g_matvec_pair_iq2s_iq3s_swiglu_pipeline;
    } else if (gate_type == 21u && up_type == 22u) {
        pipeline = g_matvec_pair_iq2s_iq3s_swiglu_pipeline;
        type_a = 22u; type_b = 21u; off_a = up_offset; off_b = gate_offset; swap_gate = 1u;
    } else if (gate_type == 16u && up_type == 16u) {
        pipeline = g_matvec_pair_iq2xxs_iq2xxs_swiglu_pipeline;
    } else if (gate_type == 16u && up_type == 17u) {
        pipeline = g_matvec_pair_iq2xxs_iq2xs_swiglu_pipeline;
    } else if (gate_type == 17u && up_type == 16u) {
        pipeline = g_matvec_pair_iq2xxs_iq2xs_swiglu_pipeline;
        type_a = 16u; type_b = 17u; off_a = up_offset; off_b = gate_offset; swap_gate = 1u;
    } else if (gate_type == 16u && up_type == 22u) {
        pipeline = g_matvec_pair_iq2xxs_iq2s_swiglu_pipeline;
    } else if (gate_type == 22u && up_type == 16u) {
        pipeline = g_matvec_pair_iq2xxs_iq2s_swiglu_pipeline;
        type_a = 16u; type_b = 22u; off_a = up_offset; off_b = gate_offset; swap_gate = 1u;
    } else if (gate_type == 16u && up_type == 18u) {
        pipeline = g_matvec_pair_iq2xxs_iq3xxs_swiglu_pipeline;
    } else if (gate_type == 18u && up_type == 16u) {
        pipeline = g_matvec_pair_iq2xxs_iq3xxs_swiglu_pipeline;
        type_a = 16u; type_b = 18u; off_a = up_offset; off_b = gate_offset; swap_gate = 1u;
    } else if (gate_type == 17u && up_type == 17u) {
        pipeline = g_matvec_pair_iq2xs_iq2xs_swiglu_pipeline;
    } else if (gate_type == 17u && up_type == 22u) {
        pipeline = g_matvec_pair_iq2xs_iq2s_swiglu_pipeline;
    } else if (gate_type == 22u && up_type == 17u) {
        pipeline = g_matvec_pair_iq2xs_iq2s_swiglu_pipeline;
        type_a = 17u; type_b = 22u; off_a = up_offset; off_b = gate_offset; swap_gate = 1u;
    } else if (gate_type == 17u && up_type == 18u) {
        pipeline = g_matvec_pair_iq2xs_iq3xxs_swiglu_pipeline;
    } else if (gate_type == 18u && up_type == 17u) {
        pipeline = g_matvec_pair_iq2xs_iq3xxs_swiglu_pipeline;
        type_a = 17u; type_b = 18u; off_a = up_offset; off_b = gate_offset; swap_gate = 1u;
    }
    if (!pipeline) return 0;

    id<MTLBuffer> signs = nil;
    if (!qw3_metal_dense_iq_buffers(&signs, NULL, NULL, NULL)) return 0;
    id<MTLBuffer> grid_a = qw3_metal_iq_pair_grid_buffer(type_a);
    id<MTLBuffer> grid_b = qw3_metal_iq_pair_grid_buffer(type_b);
    if (!grid_a || !grid_b || !signs) return 0;

    const uint64_t row_bytes_a = (uint64_t)(n_in / 256u) * qw3_metal_iq_pair_block_bytes(type_a);
    const uint64_t row_bytes_b = (uint64_t)(n_in / 256u) * qw3_metal_iq_pair_block_bytes(type_b);
    if (!row_bytes_a || !row_bytes_b || row_bytes_a > UINT32_MAX || row_bytes_b > UINT32_MAX)
        return 0;
    uint64_t inner_a = 0, inner_b = 0;
    id<MTLBuffer> wa = qw3_metal_model_view_for(off_a, row_bytes_a * n_out, &inner_a);
    id<MTLBuffer> wb = qw3_metal_model_view_for(off_b, row_bytes_b * n_out, &inner_b);
    if (!wa || !wb) return 0;

    struct {
        uint32_t n_in, n_out_a, n_out_b, row_bytes_a, row_bytes_b;
        uint32_t out_a_offset, out_b_offset, swap_gate;
    } args = {
        n_in, n_out, n_out, (uint32_t)row_bytes_a, (uint32_t)row_bytes_b,
        0u, 0u, swap_gate
    };
    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    if (!cb) return 0;
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wa offset:(NSUInteger)inner_a atIndex:1];
    [enc setBuffer:wb offset:(NSUInteger)inner_b atIndex:2];
    [enc setBuffer:obj.x1 offset:0 atIndex:3];
    [enc setBuffer:obj.inner offset:0 atIndex:4];
    [enc setBuffer:grid_a offset:0 atIndex:5];
    [enc setBuffer:grid_b offset:0 atIndex:6];
    [enc setBuffer:signs offset:0 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake((n_out + 15u) / 16u, 1u, 1u)
         threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    qw3_metal_end_compute_encoder(cb, enc);
    return qw3_metal_finish_command_buffer(cb, owned, "dense IQ pair SwiGLU");
}

int qw3_metal_session_matvec_dense_pair_x1_to_scratch(
    qw3_metal_session *s,
    uint64_t w0_offset, uint32_t w0_type, uint32_t n_out0, uint32_t out0_offset,
    uint64_t w1_offset, uint32_t w1_type, uint32_t n_out1, uint32_t out1_offset,
    uint32_t n_in) {
    if (!s || !s->obj || !n_in || !n_out0 || !n_out1 || (n_in % 256u) != 0u) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;
    id<MTLComputePipelineState> pipeline = nil;
    uint32_t type_a = w0_type, type_b = w1_type;
    uint64_t off_a = w0_offset, off_b = w1_offset;
    uint32_t n_out_a = n_out0, n_out_b = n_out1;
    uint32_t out_a_off = out0_offset, out_b_off = out1_offset;
    if (w0_type == 18u && w1_type == 18u) {
        pipeline = g_matvec_pair_iq3xxs_iq3xxs_split_pipeline;
    } else if (w0_type == 18u && w1_type == 21u) {
        pipeline = g_matvec_pair_iq3xxs_iq3s_split_pipeline;
    } else if (w0_type == 21u && w1_type == 18u) {
        pipeline = g_matvec_pair_iq3xxs_iq3s_split_pipeline;
        type_a = 18u; type_b = 21u;
        off_a = w1_offset; off_b = w0_offset;
        n_out_a = n_out1; n_out_b = n_out0;
        out_a_off = out1_offset; out_b_off = out0_offset;
    } else if (w0_type == 21u && w1_type == 21u) {
        pipeline = g_matvec_pair_iq3s_iq3s_split_pipeline;
    } else if (w0_type == 22u && w1_type == 22u) {
        pipeline = g_matvec_pair_iq2s_iq2s_split_pipeline;
    } else if (w0_type == 22u && w1_type == 18u) {
        pipeline = g_matvec_pair_iq2s_iq3xxs_split_pipeline;
    } else if (w0_type == 18u && w1_type == 22u) {
        pipeline = g_matvec_pair_iq2s_iq3xxs_split_pipeline;
        type_a = 22u; type_b = 18u;
        off_a = w1_offset; off_b = w0_offset;
        n_out_a = n_out1; n_out_b = n_out0;
        out_a_off = out1_offset; out_b_off = out0_offset;
    } else if (w0_type == 22u && w1_type == 21u) {
        pipeline = g_matvec_pair_iq2s_iq3s_split_pipeline;
    } else if (w0_type == 21u && w1_type == 22u) {
        pipeline = g_matvec_pair_iq2s_iq3s_split_pipeline;
        type_a = 22u; type_b = 21u;
        off_a = w1_offset; off_b = w0_offset;
        n_out_a = n_out1; n_out_b = n_out0;
        out_a_off = out1_offset; out_b_off = out0_offset;
    } else if (w0_type == 16u && w1_type == 22u) {
        pipeline = g_matvec_pair_iq2xxs_iq2s_split_pipeline;
    } else if (w0_type == 22u && w1_type == 16u) {
        pipeline = g_matvec_pair_iq2xxs_iq2s_split_pipeline;
        type_a = 16u; type_b = 22u;
        off_a = w1_offset; off_b = w0_offset;
        n_out_a = n_out1; n_out_b = n_out0;
        out_a_off = out1_offset; out_b_off = out0_offset;
    } else if (w0_type == 16u && w1_type == 18u) {
        pipeline = g_matvec_pair_iq2xxs_iq3xxs_split_pipeline;
    } else if (w0_type == 18u && w1_type == 16u) {
        pipeline = g_matvec_pair_iq2xxs_iq3xxs_split_pipeline;
        type_a = 16u; type_b = 18u;
        off_a = w1_offset; off_b = w0_offset;
        n_out_a = n_out1; n_out_b = n_out0;
        out_a_off = out1_offset; out_b_off = out0_offset;
    }
    if (!pipeline) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t x_bytes = (uint64_t)n_in * sizeof(float);
    const uint64_t end0 = ((uint64_t)out0_offset + n_out0) * sizeof(float);
    const uint64_t end1 = ((uint64_t)out1_offset + n_out1) * sizeof(float);
    const uint64_t req_out = end0 > end1 ? end0 : end1;
    if (!obj.x1 || obj.x1.length < x_bytes ||
        !obj.scratch || obj.scratch.length < req_out) return 0;

    id<MTLBuffer> signs = nil;
    if (!qw3_metal_dense_iq_buffers(&signs, NULL, NULL, NULL)) return 0;
    id<MTLBuffer> grid_a = qw3_metal_iq_pair_grid_buffer(type_a);
    id<MTLBuffer> grid_b = qw3_metal_iq_pair_grid_buffer(type_b);
    if (!grid_a || !grid_b || !signs) return 0;

    const uint64_t row_bytes_a = (uint64_t)(n_in / 256u) * qw3_metal_iq_pair_block_bytes(type_a);
    const uint64_t row_bytes_b = (uint64_t)(n_in / 256u) * qw3_metal_iq_pair_block_bytes(type_b);
    if (!row_bytes_a || !row_bytes_b || row_bytes_a > UINT32_MAX || row_bytes_b > UINT32_MAX)
        return 0;
    uint64_t inner_a = 0, inner_b = 0;
    id<MTLBuffer> wa = qw3_metal_model_view_for(off_a, row_bytes_a * n_out_a, &inner_a);
    id<MTLBuffer> wb = qw3_metal_model_view_for(off_b, row_bytes_b * n_out_b, &inner_b);
    if (!wa || !wb) return 0;

    struct {
        uint32_t n_in, n_out_a, n_out_b, row_bytes_a, row_bytes_b;
        uint32_t out_a_offset, out_b_offset, swap_gate;
    } args = {
        n_in, n_out_a, n_out_b, (uint32_t)row_bytes_a, (uint32_t)row_bytes_b,
        out_a_off, out_b_off, 0u
    };
    const uint32_t max_out = n_out_a > n_out_b ? n_out_a : n_out_b;
    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    if (!cb) return 0;
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wa offset:(NSUInteger)inner_a atIndex:1];
    [enc setBuffer:wb offset:(NSUInteger)inner_b atIndex:2];
    [enc setBuffer:obj.x1 offset:0 atIndex:3];
    [enc setBuffer:obj.scratch offset:0 atIndex:4];
    [enc setBuffer:grid_a offset:0 atIndex:5];
    [enc setBuffer:grid_b offset:0 atIndex:6];
    [enc setBuffer:signs offset:0 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake((max_out + 15u) / 16u, 1u, 1u)
         threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    qw3_metal_end_compute_encoder(cb, enc);
    return qw3_metal_finish_command_buffer(cb, owned, "dense IQ split pair");
}

int qw3_metal_session_matvec_quant_x1_to_scratch(
        qw3_metal_session *s, uint64_t tensor_offset, uint32_t tensor_type,
        uint32_t n_in, uint32_t n_out, uint32_t out_offset, float *out) {
    if (tensor_type == 19u || tensor_type == 29u) {
        if (!g_initialized && !qw3_metal_init()) return 0;
        if (!qw3_metal_compile_kernels() ||
            !qw3_metal_dense_iq_buffers(NULL, NULL, NULL, NULL)) return 0;
        return qw3_metal_session_matvec_dense_iq(s, tensor_offset, n_in, n_out,
            out_offset, tensor_type == 19u ? 50u : 56u, g_matvec_iq1_pipeline,
            g_iq1_grid_buffer, 0, 0, "IQ1 matvec", out);
    }
    if (tensor_type == 8u) {
        return qw3_metal_session_matvec_q8_0_x1_to_scratch(
            s, tensor_offset, n_in, n_out, out_offset, out);
    }
    if (tensor_type == 23u) {
        return qw3_metal_session_matvec_iq4_xs_x1_to_scratch(
            s, tensor_offset, n_in, n_out, out_offset, out);
    }
    if (tensor_type == 16u) {
        return qw3_metal_session_matvec_iq2_xxs_x1_to_scratch(
            s, tensor_offset, n_in, n_out, out_offset, out);
    }
    if (tensor_type == 17u) {
        return qw3_metal_session_matvec_iq2_xs_x1_to_scratch(
            s, tensor_offset, n_in, n_out, out_offset, out);
    }
    if (tensor_type == 18u) {
        if (!g_initialized && !qw3_metal_init()) return 0;
        if (!qw3_metal_compile_kernels()) return 0;
        id<MTLBuffer> grid = nil;
        if (!qw3_metal_dense_iq_buffers(NULL, NULL, NULL, &grid)) return 0;
        return qw3_metal_session_matvec_dense_iq(
            s, tensor_offset, n_in, n_out, out_offset, 98,
            g_matvec_iq3_xxs_pipeline, grid, 0, 0, "iq3_xxs matvec", out);
    }
    if (tensor_type == 21u) {
        return qw3_metal_session_matvec_iq3_s_expert_x1_to_scratch(
            s, tensor_offset, 0, n_in, n_out, out_offset, out);
    }
    if (tensor_type == 22u) {
        return qw3_metal_session_matvec_iq2_s_x1_to_scratch(
            s, tensor_offset, n_in, n_out, out_offset, out);
    }
    if (!s || !s->obj || n_in == 0 || n_out == 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;
    uint32_t block_elems = 256u;
    uint32_t block_bytes = 0u;
    id<MTLComputePipelineState> pipeline = nil;
    switch (tensor_type) {
    case 10u: block_bytes = 84u; pipeline = g_matvec_q2_k_fast_pipeline ? g_matvec_q2_k_fast_pipeline : g_matvec_q2_k_pipeline; break;
    case 11u: block_bytes = 110u; pipeline = g_matvec_q3_k_pipeline; break;
    case 12u: block_bytes = 144u; pipeline = g_matvec_q4_k_pipeline; break;
    case 13u: block_bytes = 176u; pipeline = g_matvec_q5_k_pipeline; break;
    case 14u: block_bytes = 210u; pipeline = g_matvec_q6_k_pipeline; break;
    case 20u: block_elems = 32u; block_bytes = 18u;
              pipeline = g_matvec_iq4_nl_pipeline; break;
    default: return 0;
    }
    if ((n_in % block_elems) != 0u) return 0;
    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t x_bytes = (uint64_t)n_in * sizeof(float);
    const uint64_t out_bytes = (uint64_t)n_out * sizeof(float);
    const uint64_t out_offset_bytes = (uint64_t)out_offset * sizeof(float);
    if (!obj.x1 || !obj.scratch || obj.x1.length < x_bytes ||
        obj.scratch.length < out_offset_bytes ||
        obj.scratch.length - out_offset_bytes < out_bytes) return 0;
    const uint64_t row_bytes = (uint64_t)(n_in / block_elems) * block_bytes;
    const uint64_t tensor_bytes = row_bytes * (uint64_t)n_out;
    uint64_t model_offset = 0;
    id<MTLBuffer> wb = qw3_metal_model_view_for(
        tensor_offset, tensor_bytes, &model_offset);
    if (!wb) return 0;
    struct {
        uint32_t n_in;
        uint32_t n_out;
        uint32_t row_bytes;
    } args = { n_in, n_out, (uint32_t)row_bytes };
    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    pipeline = qw3_metal_dense_q4_pipeline(obj, pipeline, row_bytes, model_offset);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wb offset:(NSUInteger)model_offset atIndex:1];
    [enc setBuffer:obj.x1 offset:0 atIndex:2];
    [enc setBuffer:obj.scratch offset:(NSUInteger)out_offset_bytes atIndex:3];
    [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    // q6_K_fast packs four output rows into its two SIMD groups.
    const int packed_rows4 = pipeline == g_matvec_q3_k_pipeline ||
                             pipeline == g_matvec_q6_k_pipeline ||
                             pipeline == g_matvec_iq4_xs_pipeline;
    const int packed_rows8 = pipeline == g_matvec_q4_k_fast_pipeline ||
                             pipeline == g_matvec_q2_k_fast_pipeline;
    const int packed_rows2 = pipeline == g_matvec_q5_k_pipeline;
    NSUInteger threads = (packed_rows2 || packed_rows4 || packed_rows8) ? 64u :
        qw3_metal_matvec_threads(pipeline, n_in / block_elems);
    NSUInteger groups = packed_rows8 ? (n_out + 7u) / 8u :
        packed_rows4 ? (n_out + 3u) / 4u :
        packed_rows2 ? (n_out + 1u) / 2u : n_out;
    [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    id<MTLBuffer> readback = nil;
    if (out) {
        readback = [g_device newBufferWithLength:(NSUInteger)out_bytes
                                         options:MTLResourceStorageModeShared];
        if (!readback) return 0;
        qw3_metal_close_batch_encoder();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:obj.scratch sourceOffset:(NSUInteger)out_offset_bytes
                    toBuffer:readback destinationOffset:0
                        size:(NSUInteger)out_bytes];
        [blit endEncoding];
    }
    if (!qw3_metal_finish_command_buffer(cb, owned, "quant matvec")) return 0;
    if (cb.status == MTLCommandBufferStatusError) return 0;
    if (out) memcpy(out, readback.contents, (size_t)out_bytes);
    return 1;
}

int qw3_metal_session_matvec_q8_0_pair_x1_to_scratch(
    qw3_metal_session *s, uint64_t tensor_a_offset, uint64_t tensor_b_offset,
    uint32_t n_in, uint32_t n_out, uint32_t out_a_offset,
    uint32_t out_b_offset) {
    if (!s || !s->obj || n_in == 0 || n_out == 0 || (n_in % 32) != 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t x_bytes = (uint64_t)n_in * sizeof(float);
    const uint64_t out_bytes = (uint64_t)n_out * sizeof(float);
    const uint64_t out_a_offset_bytes = (uint64_t)out_a_offset * sizeof(float);
    const uint64_t out_b_offset_bytes = (uint64_t)out_b_offset * sizeof(float);
    if (!obj.x1 || !obj.scratch ||
        obj.x1.length < x_bytes ||
        obj.scratch.length < out_a_offset_bytes ||
        obj.scratch.length - out_a_offset_bytes < out_bytes ||
        obj.scratch.length < out_b_offset_bytes ||
        obj.scratch.length - out_b_offset_bytes < out_bytes) {
        return 0;
    }

    const uint64_t row_bytes = (uint64_t)(n_in / 32) * 34ull;
    const uint64_t tensor_bytes = row_bytes * (uint64_t)n_out;
    uint64_t inner_a = 0, inner_b = 0;
    id<MTLBuffer> wa = qw3_metal_model_view_for(tensor_a_offset, tensor_bytes, &inner_a);
    id<MTLBuffer> wb = qw3_metal_model_view_for(tensor_b_offset, tensor_bytes, &inner_b);
    if (!wa || !wb) {
        fprintf(stderr, "qw3: Metal session q8_0 pair tensor is outside mapped model views\n");
        return 0;
    }

    struct {
        uint32_t n_in;
        uint32_t n_out;
        uint32_t row_bytes;
        uint32_t out_a_offset;
        uint32_t out_b_offset;
    } args = { n_in, n_out, (uint32_t)row_bytes, out_a_offset, out_b_offset };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_matvec_q8_0_pair_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wa offset:(NSUInteger)inner_a atIndex:1];
    [enc setBuffer:wb offset:(NSUInteger)inner_b atIndex:2];
    [enc setBuffer:obj.x1 offset:0 atIndex:3];
    [enc setBuffer:obj.scratch offset:0 atIndex:4];
    [enc setThreadgroupMemoryLength:64 * sizeof(float) atIndex:0];
    NSUInteger threads = g_matvec_q8_0_pair_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    if (threads < 32) threads = 32;
    [enc dispatchThreadgroups:MTLSizeMake(n_out, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);

    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal session q8_0 pair command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    return 1;
}

int qw3_metal_session_matvec_q8_0_pair_silu_x1_to_inner(
    qw3_metal_session *s, uint64_t tensor_a_offset, uint64_t tensor_b_offset,
    uint32_t n_in, uint32_t n_out) {
    if (!s || !s->obj || n_in == 0 || n_out == 0 || (n_in % 32) != 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t x_bytes = (uint64_t)n_in * sizeof(float);
    const uint64_t out_bytes = (uint64_t)n_out * sizeof(float);
    if (!obj.x1 || !obj.inner ||
        obj.x1.length < x_bytes || obj.inner.length < out_bytes) {
        return 0;
    }

    const uint64_t row_bytes = (uint64_t)(n_in / 32) * 34ull;
    const uint64_t tensor_bytes = row_bytes * (uint64_t)n_out;
    uint64_t inner_a = 0, inner_b = 0;
    id<MTLBuffer> wa = qw3_metal_model_view_for(tensor_a_offset, tensor_bytes, &inner_a);
    id<MTLBuffer> wb = qw3_metal_model_view_for(tensor_b_offset, tensor_bytes, &inner_b);
    if (!wa || !wb) {
        fprintf(stderr, "qw3: Metal session q8_0 pair silu tensor is outside mapped model views\n");
        return 0;
    }

    struct {
        uint32_t n_in;
        uint32_t n_out;
        uint32_t row_bytes;
        uint32_t out_a_offset;
        uint32_t out_b_offset;
    } args = { n_in, n_out, (uint32_t)row_bytes, 0, 0 };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_matvec_q8_0_pair_silu_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wa offset:(NSUInteger)inner_a atIndex:1];
    [enc setBuffer:wb offset:(NSUInteger)inner_b atIndex:2];
    [enc setBuffer:obj.x1 offset:0 atIndex:3];
    [enc setBuffer:obj.inner offset:0 atIndex:4];
    [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake((n_out + 7u) / 8u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);

    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal session q8_0 pair silu command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    return 1;
}

int qw3_metal_session_shared_gate_up_silu_x1_to_inner(
    qw3_metal_session *s, uint64_t tensor_a_offset, uint64_t tensor_b_offset,
    uint64_t scalar_weight_offset, uint32_t n_in, uint32_t n_out,
    uint32_t scalar_offset) {
    if (!s || !s->obj || n_in == 0 || n_out == 0 || (n_in % 32) != 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t x_bytes = (uint64_t)n_in * sizeof(float);
    const uint64_t out_bytes = (uint64_t)n_out * sizeof(float);
    const uint64_t scalar_bytes = (uint64_t)scalar_offset * sizeof(float);
    if (!obj.x1 || !obj.inner || !obj.scratch ||
        obj.x1.length < x_bytes || obj.inner.length < out_bytes ||
        obj.scratch.length < scalar_bytes + sizeof(float)) {
        return 0;
    }

    const uint64_t row_bytes = (uint64_t)(n_in / 32) * 34ull;
    const uint64_t tensor_bytes = row_bytes * (uint64_t)n_out;
    const uint64_t scalar_weight_bytes = (uint64_t)n_in * sizeof(float);
    uint64_t inner_a = 0, inner_b = 0, inner_scalar = 0;
    id<MTLBuffer> wa = qw3_metal_model_view_for(tensor_a_offset, tensor_bytes, &inner_a);
    id<MTLBuffer> wb = qw3_metal_model_view_for(tensor_b_offset, tensor_bytes, &inner_b);
    id<MTLBuffer> ws = qw3_metal_model_view_for(scalar_weight_offset,
                                                scalar_weight_bytes,
                                                &inner_scalar);
    if (!wa || !wb || !ws) {
        fprintf(stderr, "qw3: Metal session shared gate/up tensor is outside mapped model views\n");
        return 0;
    }

    struct {
        uint32_t n_in;
        uint32_t n_out;
        uint32_t row_bytes;
        uint32_t scalar_offset;
    } args = { n_in, n_out, (uint32_t)row_bytes, scalar_offset };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_shared_gate_up_silu_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wa offset:(NSUInteger)inner_a atIndex:1];
    [enc setBuffer:wb offset:(NSUInteger)inner_b atIndex:2];
    [enc setBuffer:ws offset:(NSUInteger)inner_scalar atIndex:3];
    [enc setBuffer:obj.x1 offset:0 atIndex:4];
    [enc setBuffer:obj.inner offset:0 atIndex:5];
    [enc setBuffer:obj.scratch offset:0 atIndex:6];
    [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake((n_out + 7u) / 8u + 1u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);

    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal session shared gate/up command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    return 1;
}

int qw3_metal_session_conv1d_zero_from_scratch(qw3_metal_session *s,
                                               uint64_t weight_offset,
                                               uint32_t n_channels,
                                               float *out) {
    if (!s || !s->obj || n_channels == 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t bytes = (uint64_t)n_channels * sizeof(float);
    if (!obj.scratch || !obj.qkvConv ||
        obj.scratch.length < bytes || obj.qkvConv.length < bytes) {
        return 0;
    }

    const uint64_t weight_bytes = (uint64_t)n_channels * 4ull * sizeof(float);
    if (!g_model_map_ptr || weight_offset > g_model_map_size ||
        weight_bytes > g_model_map_size - weight_offset) {
        fprintf(stderr, "qw3: Metal session DeltaNet conv weight is outside mapped model\n");
        return 0;
    }
    uint64_t weight_inner = 0;
    id<MTLBuffer> wb = qw3_metal_model_view_for(weight_offset, weight_bytes, &weight_inner);
    if (!wb) return 0;

    struct {
        uint32_t n_channels;
    } args = { n_channels };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_deltanet_conv1d_zero_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wb offset:(NSUInteger)weight_inner atIndex:1];
    [enc setBuffer:obj.scratch offset:0 atIndex:2];
    [enc setBuffer:obj.qkvConv offset:0 atIndex:3];
    NSUInteger threads = g_deltanet_conv1d_zero_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    [enc dispatchThreads:MTLSizeMake(n_channels, 1, 1)
    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);

    id<MTLBuffer> readback = nil;
    if (out) {
        readback = [g_device newBufferWithLength:(NSUInteger)bytes
                                         options:MTLResourceStorageModeShared];
        if (!readback) return 0;
        qw3_metal_close_batch_encoder();
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:obj.qkvConv sourceOffset:0
                    toBuffer:readback destinationOffset:0
                        size:(NSUInteger)bytes];
        [blit endEncoding];
    }

    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal session DeltaNet conv command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    if (out) memcpy(out, readback.contents, (size_t)bytes);
    return 1;
}

int qw3_metal_session_conv1d_step_from_scratch(qw3_metal_session *s,
                                               uint64_t weight_offset,
                                               uint32_t layer_slot,
                                               uint32_t n_channels,
                                               float *out,
                                               float *state_out) {
    if (!s || !s->obj || n_channels == 0 ||
        !qw3_metal_session_linear_slot_valid(s, layer_slot)) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t qkv_bytes = (uint64_t)n_channels * sizeof(float);
    const uint64_t state_bytes = (uint64_t)n_channels * 3ull * sizeof(float);
    const uint64_t state_offset = (uint64_t)layer_slot * state_bytes;
    if (!obj.scratch || !obj.qkvConv || !obj.convState ||
        obj.scratch.length < qkv_bytes ||
        obj.qkvConv.length < qkv_bytes ||
        obj.convState.length < state_offset ||
        obj.convState.length - state_offset < state_bytes) {
        return 0;
    }

    const uint64_t weight_bytes = (uint64_t)n_channels * 4ull * sizeof(float);
    if (!g_model_map_ptr || weight_offset > g_model_map_size ||
        weight_bytes > g_model_map_size - weight_offset) {
        fprintf(stderr, "qw3: Metal session DeltaNet conv-step weight is outside mapped model\n");
        return 0;
    }
    uint64_t weight_inner = 0;
    id<MTLBuffer> wb = qw3_metal_model_view_for(weight_offset, weight_bytes, &weight_inner);
    if (!wb) return 0;

    struct {
        uint32_t n_channels;
    } args = { n_channels };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_deltanet_conv1d_step_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wb offset:(NSUInteger)weight_inner atIndex:1];
    [enc setBuffer:obj.scratch offset:0 atIndex:2];
    [enc setBuffer:obj.convState offset:(NSUInteger)state_offset atIndex:3];
    [enc setBuffer:obj.qkvConv offset:0 atIndex:4];
    /* Every thread owns one channel and consumes its old three values first. */
    [enc setBuffer:obj.convState offset:(NSUInteger)state_offset atIndex:5];
    NSUInteger threads = g_deltanet_conv1d_step_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    [enc dispatchThreads:MTLSizeMake(n_channels, 1, 1)
    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);

    id<MTLBuffer> out_readback = nil;
    id<MTLBuffer> state_readback = nil;
    if (out || state_out) {
        qw3_metal_close_batch_encoder();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        if (!blit) return 0;
        if (out) {
            out_readback = [g_device newBufferWithLength:(NSUInteger)qkv_bytes
                                                 options:MTLResourceStorageModeShared];
            if (!out_readback) return 0;
            [blit copyFromBuffer:obj.qkvConv sourceOffset:0
                        toBuffer:out_readback destinationOffset:0
                            size:(NSUInteger)qkv_bytes];
        }
        if (state_out) {
            state_readback = [g_device newBufferWithLength:(NSUInteger)state_bytes
                                                   options:MTLResourceStorageModeShared];
            if (!state_readback) return 0;
            [blit copyFromBuffer:obj.convState sourceOffset:(NSUInteger)state_offset
                        toBuffer:state_readback destinationOffset:0
                            size:(NSUInteger)state_bytes];
        }
        [blit endEncoding];
    }

    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal session DeltaNet conv-step command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    if (out) memcpy(out, out_readback.contents, (size_t)qkv_bytes);
    if (state_out) memcpy(state_out, state_readback.contents, (size_t)state_bytes);
    return 1;
}

static int qw3_metal_session_l2norm_one(id<MTLCommandBuffer> cb,
                                        id<MTLBuffer> in,
                                        NSUInteger in_offset,
                                        id<MTLBuffer> out,
                                        uint32_t n_heads,
                                        uint32_t head_dim,
                                        float eps) {
    struct {
        uint32_t head_dim;
        float eps;
    } args = { head_dim, eps };

    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    if (!enc) return 0;
    [enc setComputePipelineState:g_l2norm_heads_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:in offset:in_offset atIndex:1];
    [enc setBuffer:out offset:0 atIndex:2];
    [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    NSUInteger threads = g_l2norm_heads_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    if (threads < 32) threads = 32;
    [enc dispatchThreadgroups:MTLSizeMake(n_heads, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    return 1;
}

int qw3_metal_session_l2norm_qk_from_conv(qw3_metal_session *s,
                                          uint32_t n_heads,
                                          uint32_t head_dim, float eps,
                                          float *q_out, float *k_out) {
    if (!s || !s->obj || n_heads == 0 || head_dim == 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint32_t n = n_heads * head_dim;
    const uint64_t qk_bytes = (uint64_t)n * sizeof(float);
    const uint64_t k_offset = qk_bytes;
    if (!obj.qkvConv || !obj.qNorm || !obj.kNorm ||
        obj.qkvConv.length < k_offset + qk_bytes ||
        obj.qNorm.length < qk_bytes || obj.kNorm.length < qk_bytes) {
        return 0;
    }

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    if (!cb) return 0;
    if (g_l2norm_qk_decode_pipeline) {
        struct {
            uint32_t n_heads;
            uint32_t head_dim;
            float eps;
        } args = { n_heads, head_dim, eps };
        id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
        if (!enc) return 0;
        [enc setComputePipelineState:g_l2norm_qk_decode_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:obj.qkvConv offset:0 atIndex:1];
        [enc setBuffer:obj.qNorm offset:0 atIndex:2];
        [enc setBuffer:obj.kNorm offset:0 atIndex:3];
        [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
        NSUInteger threads = g_l2norm_qk_decode_pipeline.maxTotalThreadsPerThreadgroup;
        if (threads > 256) threads = 256;
        if (threads < 32) threads = 32;
        [enc dispatchThreadgroups:MTLSizeMake(n_heads * 2u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        qw3_metal_end_compute_encoder(cb, enc);
    } else if (!qw3_metal_session_l2norm_one(cb, obj.qkvConv, 0, obj.qNorm,
                                             n_heads, head_dim, eps) ||
               !qw3_metal_session_l2norm_one(cb, obj.qkvConv, (NSUInteger)k_offset,
                                             obj.kNorm, n_heads, head_dim, eps)) {
        return 0;
    }

    id<MTLBuffer> q_readback = nil;
    id<MTLBuffer> k_readback = nil;
    if (q_out || k_out) {
        qw3_metal_close_batch_encoder();
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        if (!blit) return 0;
        if (q_out) {
            q_readback = [g_device newBufferWithLength:(NSUInteger)qk_bytes
                                               options:MTLResourceStorageModeShared];
            if (!q_readback) return 0;
            [blit copyFromBuffer:obj.qNorm sourceOffset:0
                        toBuffer:q_readback destinationOffset:0
                            size:(NSUInteger)qk_bytes];
        }
        if (k_out) {
            k_readback = [g_device newBufferWithLength:(NSUInteger)qk_bytes
                                               options:MTLResourceStorageModeShared];
            if (!k_readback) return 0;
            [blit copyFromBuffer:obj.kNorm sourceOffset:0
                        toBuffer:k_readback destinationOffset:0
                            size:(NSUInteger)qk_bytes];
        }
        [blit endEncoding];
    }

    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal session L2Norm Q/K command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    if (q_out) memcpy(q_out, q_readback.contents, (size_t)qk_bytes);
    if (k_out) memcpy(k_out, k_readback.contents, (size_t)qk_bytes);
    return 1;
}

int qw3_metal_session_matvec_f32_x1_to_scratch(qw3_metal_session *s,
                                               uint64_t tensor_offset,
                                               uint32_t n_in,
                                               uint32_t n_out,
                                               uint32_t out_offset,
                                               float *out) {
    if (!s || !s->obj || n_in == 0 || n_out == 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t x_bytes = (uint64_t)n_in * sizeof(float);
    const uint64_t out_bytes = (uint64_t)n_out * sizeof(float);
    const uint64_t out_offset_bytes = (uint64_t)out_offset * sizeof(float);
    if (!obj.x1 || !obj.scratch ||
        obj.x1.length < x_bytes ||
        obj.scratch.length < out_offset_bytes ||
        obj.scratch.length - out_offset_bytes < out_bytes) {
        return 0;
    }

    const uint64_t tensor_bytes = (uint64_t)n_in * (uint64_t)n_out * sizeof(float);
    if (!g_model_map_ptr || tensor_offset > g_model_map_size ||
        tensor_bytes > g_model_map_size - tensor_offset) {
        fprintf(stderr, "qw3: Metal session f32 matvec tensor is outside mapped model\n");
        return 0;
    }
    uint64_t tensor_inner = 0;
    id<MTLBuffer> wb = qw3_metal_model_view_for(tensor_offset, tensor_bytes, &tensor_inner);
    if (!wb) return 0;

    struct {
        uint32_t n_in;
        uint32_t n_out;
    } args = { n_in, n_out };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    const int use_fast = getenv("QW3_METAL_ROUTER_F32_FAST") != NULL &&
                         n_in == QW3_METAL_N_EMBD && n_out == 256 && out == NULL;
    id<MTLComputePipelineState> pipeline =
        use_fast ? g_matvec_f32_fast_pipeline : g_matvec_f32_pipeline;
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wb offset:(NSUInteger)tensor_inner atIndex:1];
    [enc setBuffer:obj.x1 offset:0 atIndex:2];
    [enc setBuffer:obj.scratch offset:(NSUInteger)out_offset_bytes atIndex:3];
    [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    if (use_fast) {
        [enc dispatchThreadgroups:MTLSizeMake((n_out + 7u) / 8u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        NSUInteger threads = pipeline.maxTotalThreadsPerThreadgroup;
        if (threads > 256) threads = 256;
        if (threads < 32) threads = 32;
        [enc dispatchThreadgroups:MTLSizeMake(n_out, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    }
    qw3_metal_end_compute_encoder(cb, enc);

    id<MTLBuffer> readback = nil;
    if (out) {
        readback = [g_device newBufferWithLength:(NSUInteger)out_bytes
                                         options:MTLResourceStorageModeShared];
        if (!readback) return 0;
        qw3_metal_close_batch_encoder();
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:obj.scratch sourceOffset:(NSUInteger)out_offset_bytes
                    toBuffer:readback destinationOffset:0
                        size:(NSUInteger)out_bytes];
        [blit endEncoding];
    }

    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal session f32 matvec command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    if (out) memcpy(out, readback.contents, (size_t)out_bytes);
    return 1;
}

int qw3_metal_session_matvec_f32_pair_x1_to_scratch(
    qw3_metal_session *s, uint64_t tensor_a_offset, uint64_t tensor_b_offset,
    uint32_t n_in, uint32_t n_out, uint32_t out_a_offset,
    uint32_t out_b_offset) {
    if (!s || !s->obj || n_in == 0 || n_out == 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t x_bytes = (uint64_t)n_in * sizeof(float);
    const uint64_t out_bytes = (uint64_t)n_out * sizeof(float);
    const uint64_t out_a_offset_bytes = (uint64_t)out_a_offset * sizeof(float);
    const uint64_t out_b_offset_bytes = (uint64_t)out_b_offset * sizeof(float);
    if (!obj.x1 || !obj.scratch ||
        obj.x1.length < x_bytes ||
        obj.scratch.length < out_a_offset_bytes ||
        obj.scratch.length - out_a_offset_bytes < out_bytes ||
        obj.scratch.length < out_b_offset_bytes ||
        obj.scratch.length - out_b_offset_bytes < out_bytes) {
        return 0;
    }

    const uint64_t tensor_bytes =
        (uint64_t)n_in * (uint64_t)n_out * sizeof(float);
    uint64_t tensor_a_inner = 0, tensor_b_inner = 0;
    id<MTLBuffer> wa =
        qw3_metal_model_view_for(tensor_a_offset, tensor_bytes, &tensor_a_inner);
    id<MTLBuffer> wb =
        qw3_metal_model_view_for(tensor_b_offset, tensor_bytes, &tensor_b_inner);
    if (!wa || !wb) {
        fprintf(stderr, "qw3: Metal session f32 pair tensor is outside mapped model views\n");
        return 0;
    }

    struct {
        uint32_t n_in;
        uint32_t n_out;
        uint32_t out_a_offset;
        uint32_t out_b_offset;
    } args = { n_in, n_out, out_a_offset, out_b_offset };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_matvec_f32_pair_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wa offset:(NSUInteger)tensor_a_inner atIndex:1];
    [enc setBuffer:wb offset:(NSUInteger)tensor_b_inner atIndex:2];
    [enc setBuffer:obj.x1 offset:0 atIndex:3];
    [enc setBuffer:obj.scratch offset:0 atIndex:4];
    [enc setThreadgroupMemoryLength:64 * sizeof(float) atIndex:0];
    NSUInteger threads = g_matvec_f32_pair_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    if (threads < 32) threads = 32;
    [enc dispatchThreadgroups:MTLSizeMake(n_out, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);

    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal session f32 pair command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    return 1;
}

int qw3_metal_session_router_topk_from_scratch(qw3_metal_session *s,
                                               uint32_t router_offset,
                                               uint32_t n_router,
                                               uint32_t n_top,
                                               int *ids_out,
                                               float *weights_out) {
    if (!s || !s->obj || !ids_out || !weights_out ||
        n_router != 256 || n_top != 8) {
        return 0;
    }
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t router_offset_bytes = (uint64_t)router_offset * sizeof(float);
    if (!obj.scratch || !obj.routerIds || !obj.routerWeights ||
        obj.scratch.length < router_offset_bytes ||
        obj.scratch.length - router_offset_bytes < (uint64_t)n_router * sizeof(float) ||
        obj.routerIds.length < (uint64_t)n_top * sizeof(int32_t) ||
        obj.routerWeights.length < (uint64_t)n_top * sizeof(float)) {
        return 0;
    }

    id<MTLBuffer> ids_readback = [g_device newBufferWithLength:(NSUInteger)n_top * sizeof(int32_t)
                                                       options:MTLResourceStorageModeShared];
    id<MTLBuffer> weights_readback = [g_device newBufferWithLength:(NSUInteger)n_top * sizeof(float)
                                                           options:MTLResourceStorageModeShared];
    if (!ids_readback || !weights_readback) return 0;

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    if (!cb) return 0;
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_router_top8_pipeline];
    [enc setBuffer:obj.scratch offset:(NSUInteger)router_offset_bytes atIndex:0];
    [enc setBuffer:obj.routerIds offset:0 atIndex:1];
    [enc setBuffer:obj.routerWeights offset:0 atIndex:2];
    [enc dispatchThreads:MTLSizeMake(256, 1, 1)
    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);

    qw3_metal_close_batch_encoder();
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    if (!blit) return 0;
    [blit copyFromBuffer:obj.routerIds sourceOffset:0
                toBuffer:ids_readback destinationOffset:0
                    size:(NSUInteger)n_top * sizeof(int32_t)];
    [blit copyFromBuffer:obj.routerWeights sourceOffset:0
                toBuffer:weights_readback destinationOffset:0
                    size:(NSUInteger)n_top * sizeof(float)];
    [blit endEncoding];

    int ok = owned ? qw3_metal_finish_command_buffer(cb, owned, "operation")
                   : qw3_metal_end_commands();
    if (!ok) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal session router top-k command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    memcpy(ids_out, ids_readback.contents, (size_t)n_top * sizeof(int32_t));
    memcpy(weights_out, weights_readback.contents, (size_t)n_top * sizeof(float));
    return 1;
}

int qw3_metal_session_batch_router_topk_from_scratch(
    qw3_metal_session *s, uint32_t n_tokens, uint32_t router_offset,
    uint32_t stride, uint32_t n_router, uint32_t n_top,
    int *ids_out, float *weights_out) {
    if (!s || !s->obj || n_tokens == 0 || stride == 0 ||
        n_router != 256 || n_top != 8 ||
        router_offset > stride || n_router > stride - router_offset) {
        return 0;
    }
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t scratch_bytes = (uint64_t)n_tokens * stride * sizeof(float);
    if (!obj.prefillScratch || obj.prefillScratch.length < scratch_bytes ||
        !qw3_metal_session_ensure_router_buffers(obj, n_tokens * n_top)) {
        return 0;
    }

    struct {
        uint32_t n_tokens;
        uint32_t router_offset;
        uint32_t stride;
    } args = { n_tokens, router_offset, stride };

    id<MTLBuffer> ids_readback = nil;
    id<MTLBuffer> weights_readback = nil;
    const uint64_t ids_bytes = (uint64_t)n_tokens * n_top * sizeof(int32_t);
    const uint64_t weights_bytes = (uint64_t)n_tokens * n_top * sizeof(float);
    if (ids_out) {
        ids_readback = [g_device newBufferWithLength:(NSUInteger)ids_bytes
                                             options:MTLResourceStorageModeShared];
        if (!ids_readback) return 0;
    }
    if (weights_out) {
        weights_readback = [g_device newBufferWithLength:(NSUInteger)weights_bytes
                                                 options:MTLResourceStorageModeShared];
        if (!weights_readback) return 0;
    }

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    if (!cb) return 0;
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_router_top8_batch_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:obj.prefillScratch offset:0 atIndex:1];
    [enc setBuffer:obj.routerIds offset:0 atIndex:2];
    [enc setBuffer:obj.routerWeights offset:0 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(n_tokens, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);

    if (ids_readback || weights_readback) {
        qw3_metal_close_batch_encoder();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        if (!blit) return 0;
        if (ids_readback) {
            [blit copyFromBuffer:obj.routerIds sourceOffset:0
                        toBuffer:ids_readback destinationOffset:0
                            size:(NSUInteger)ids_bytes];
        }
        if (weights_readback) {
            [blit copyFromBuffer:obj.routerWeights sourceOffset:0
                        toBuffer:weights_readback destinationOffset:0
                            size:(NSUInteger)weights_bytes];
        }
        [blit endEncoding];
    }

    int ok = owned ? qw3_metal_finish_command_buffer(cb, owned, "operation")
                   : qw3_metal_end_commands();
    if (!ok) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal batch router top-k command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    if (ids_out) memcpy(ids_out, ids_readback.contents, (size_t)ids_bytes);
    if (weights_out) memcpy(weights_out, weights_readback.contents,
                            (size_t)weights_bytes);
    return 1;
}

int qw3_metal_session_deltanet_recur_zero_from_buffers(qw3_metal_session *s,
                                                       const float *beta,
                                                       uint32_t q_heads,
                                                       uint32_t v_heads,
                                                       uint32_t head_dim,
                                                       float *state_out,
                                                       float *core_out) {
    if (!s || !s->obj || !beta || q_heads == 0 || v_heads == 0 ||
        head_dim == 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t qk_bytes = (uint64_t)q_heads * head_dim * sizeof(float);
    const uint64_t v_bytes = (uint64_t)v_heads * head_dim * sizeof(float);
    const uint64_t state_bytes = (uint64_t)v_heads * head_dim * head_dim * sizeof(float);
    const uint64_t v_offset = 2 * qk_bytes;
    if (!obj.qNorm || !obj.kNorm || !obj.qkvConv || !obj.deltanetState ||
        !obj.core || obj.qNorm.length < qk_bytes ||
        obj.kNorm.length < qk_bytes || obj.qkvConv.length < v_offset + v_bytes ||
        obj.deltanetState.length < state_bytes || obj.core.length < v_bytes) {
        return 0;
    }

    id<MTLBuffer> bb = [g_device newBufferWithBytes:beta
                                             length:(NSUInteger)v_heads * sizeof(float)
                                            options:MTLResourceStorageModeShared];
    if (!bb) return 0;
    struct {
        uint32_t q_heads;
        uint32_t v_heads;
        uint32_t head_dim;
    } args = { q_heads, v_heads, head_dim };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_deltanet_recur_zero_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:obj.qNorm offset:0 atIndex:1];
    [enc setBuffer:obj.kNorm offset:0 atIndex:2];
    [enc setBuffer:obj.qkvConv offset:(NSUInteger)v_offset atIndex:3];
    [enc setBuffer:bb offset:0 atIndex:4];
    [enc setBuffer:obj.deltanetState offset:0 atIndex:5];
    [enc setBuffer:obj.core offset:0 atIndex:6];
    [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    NSUInteger threads = g_deltanet_recur_zero_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    if (threads < 32) threads = 32;
    [enc dispatchThreadgroups:MTLSizeMake(v_heads, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);

    id<MTLBuffer> state_readback = nil;
    id<MTLBuffer> core_readback = nil;
    if (state_out || core_out) {
        qw3_metal_close_batch_encoder();
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        if (!blit) return 0;
        if (state_out) {
            state_readback = [g_device newBufferWithLength:(NSUInteger)state_bytes
                                                   options:MTLResourceStorageModeShared];
            if (!state_readback) return 0;
            [blit copyFromBuffer:obj.deltanetState sourceOffset:0
                        toBuffer:state_readback destinationOffset:0
                            size:(NSUInteger)state_bytes];
        }
        if (core_out) {
            core_readback = [g_device newBufferWithLength:(NSUInteger)v_bytes
                                                  options:MTLResourceStorageModeShared];
            if (!core_readback) return 0;
            [blit copyFromBuffer:obj.core sourceOffset:0
                        toBuffer:core_readback destinationOffset:0
                            size:(NSUInteger)v_bytes];
        }
        [blit endEncoding];
    }

    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal session DeltaNet recurrence command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    if (state_out) memcpy(state_out, state_readback.contents, (size_t)state_bytes);
    if (core_out) memcpy(core_out, core_readback.contents, (size_t)v_bytes);
    return 1;
}

int qw3_metal_session_deltanet_recur_from_buffers(qw3_metal_session *s,
                                                  const float *beta,
                                                  const float *gamma,
                                                  uint32_t layer_slot,
                                                  uint32_t q_heads,
                                                  uint32_t v_heads,
                                                  uint32_t head_dim,
                                                  float *state_out,
                                                  float *core_out) {
    if (!s || !s->obj || !beta || !gamma || q_heads == 0 || v_heads == 0 ||
        head_dim == 0 ||
        !qw3_metal_session_linear_slot_valid(s, layer_slot)) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t qk_bytes = (uint64_t)q_heads * head_dim * sizeof(float);
    const uint64_t v_bytes = (uint64_t)v_heads * head_dim * sizeof(float);
    const uint64_t gates_bytes = (uint64_t)v_heads * sizeof(float);
    const uint64_t state_bytes = (uint64_t)v_heads * head_dim * head_dim * sizeof(float);
    const uint64_t state_offset = (uint64_t)layer_slot * state_bytes;
    const uint64_t v_offset = 2 * qk_bytes;
    if (!obj.qNorm || !obj.kNorm || !obj.qkvConv || !obj.deltanetState ||
        !obj.core || obj.qNorm.length < qk_bytes ||
        obj.kNorm.length < qk_bytes || obj.qkvConv.length < v_offset + v_bytes ||
        obj.deltanetState.length < state_offset ||
        obj.deltanetState.length - state_offset < state_bytes ||
        obj.core.length < v_bytes) {
        return 0;
    }

    id<MTLBuffer> bb = [g_device newBufferWithBytes:beta
                                             length:(NSUInteger)gates_bytes
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> gb = [g_device newBufferWithBytes:gamma
                                             length:(NSUInteger)gates_bytes
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> next_state = [g_device newBufferWithLength:(NSUInteger)state_bytes
                                                     options:MTLResourceStorageModePrivate];
    if (!bb || !gb || !next_state) return 0;

    struct {
        uint32_t q_heads;
        uint32_t v_heads;
        uint32_t head_dim;
    } args = { q_heads, v_heads, head_dim };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_deltanet_recur_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:obj.deltanetState offset:(NSUInteger)state_offset atIndex:1];
    [enc setBuffer:obj.qNorm offset:0 atIndex:2];
    [enc setBuffer:obj.kNorm offset:0 atIndex:3];
    [enc setBuffer:obj.qkvConv offset:(NSUInteger)v_offset atIndex:4];
    [enc setBuffer:bb offset:0 atIndex:5];
    [enc setBuffer:gb offset:0 atIndex:6];
    [enc setBuffer:next_state offset:0 atIndex:7];
    [enc setBuffer:obj.core offset:0 atIndex:8];
    NSUInteger threads = g_deltanet_recur_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 128) threads = 128;
    [enc dispatchThreads:MTLSizeMake(head_dim, v_heads, 1)
    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);

    qw3_metal_close_batch_encoder();
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    if (!blit) return 0;
    [blit copyFromBuffer:next_state sourceOffset:0
                toBuffer:obj.deltanetState destinationOffset:(NSUInteger)state_offset
                    size:(NSUInteger)state_bytes];
    id<MTLBuffer> state_readback = nil;
    id<MTLBuffer> core_readback = nil;
    if (state_out) {
        state_readback = [g_device newBufferWithLength:(NSUInteger)state_bytes
                                               options:MTLResourceStorageModeShared];
        if (!state_readback) return 0;
        [blit copyFromBuffer:next_state sourceOffset:0
                    toBuffer:state_readback destinationOffset:0
                        size:(NSUInteger)state_bytes];
    }
    if (core_out) {
        core_readback = [g_device newBufferWithLength:(NSUInteger)v_bytes
                                              options:MTLResourceStorageModeShared];
        if (!core_readback) return 0;
        [blit copyFromBuffer:obj.core sourceOffset:0
                    toBuffer:core_readback destinationOffset:0
                        size:(NSUInteger)v_bytes];
    }
    [blit endEncoding];

    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal session DeltaNet recurrent-step command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    if (state_out) memcpy(state_out, state_readback.contents, (size_t)state_bytes);
    if (core_out) memcpy(core_out, core_readback.contents, (size_t)v_bytes);
    return 1;
}

int qw3_metal_session_deltanet_recur_from_scratch_gates(qw3_metal_session *s,
                                                        uint64_t dt_bias_offset,
                                                        uint64_t a_offset,
                                                        uint32_t alpha_offset,
                                                        uint32_t beta_offset,
                                                        uint32_t layer_slot,
                                                        uint32_t q_heads,
                                                        uint32_t v_heads,
                                                        uint32_t head_dim,
                                                        float *state_out,
                                                        float *core_out) {
    if (!s || !s->obj || q_heads == 0 || v_heads == 0 ||
        head_dim == 0 ||
        !qw3_metal_session_linear_slot_valid(s, layer_slot)) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t qk_bytes = (uint64_t)q_heads * head_dim * sizeof(float);
    const uint64_t v_bytes = (uint64_t)v_heads * head_dim * sizeof(float);
    const uint64_t gates_bytes = (uint64_t)v_heads * sizeof(float);
    const uint64_t state_bytes = (uint64_t)v_heads * head_dim * head_dim * sizeof(float);
    const uint64_t state_offset = (uint64_t)layer_slot * state_bytes;
    const uint64_t v_offset = 2 * qk_bytes;
    const uint64_t alpha_bytes = (uint64_t)alpha_offset * sizeof(float);
    const uint64_t beta_bytes = (uint64_t)beta_offset * sizeof(float);
    if (!obj.qNorm || !obj.kNorm || !obj.qkvConv || !obj.deltanetState ||
        !obj.scratch || !obj.core || obj.qNorm.length < qk_bytes ||
        obj.kNorm.length < qk_bytes || obj.qkvConv.length < v_offset + v_bytes ||
        obj.deltanetState.length < state_offset ||
        obj.deltanetState.length - state_offset < state_bytes ||
        obj.scratch.length < alpha_bytes + gates_bytes ||
        obj.scratch.length < beta_bytes + gates_bytes ||
        obj.core.length < v_bytes) {
        return 0;
    }
    if (!g_model_map_ptr || dt_bias_offset > g_model_map_size ||
        a_offset > g_model_map_size ||
        gates_bytes > g_model_map_size - dt_bias_offset ||
        gates_bytes > g_model_map_size - a_offset) {
        fprintf(stderr, "qw3: Metal session DeltaNet gate weights are outside mapped model\n");
        return 0;
    }

    uint64_t dt_inner = 0;
    uint64_t a_inner = 0;
    id<MTLBuffer> dtb = qw3_metal_model_view_for(dt_bias_offset, gates_bytes, &dt_inner);
    id<MTLBuffer> ab = qw3_metal_model_view_for(a_offset, gates_bytes, &a_inner);
    id<MTLBuffer> next_state = [g_device newBufferWithLength:(NSUInteger)state_bytes
                                                     options:MTLResourceStorageModePrivate];
    if (!dtb || !ab || !next_state) return 0;

    struct {
        uint32_t q_heads;
        uint32_t v_heads;
        uint32_t head_dim;
        uint32_t alpha_offset;
        uint32_t beta_offset;
    } args = { q_heads, v_heads, head_dim, alpha_offset, beta_offset };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_deltanet_recur_scratch_gates_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:obj.deltanetState offset:(NSUInteger)state_offset atIndex:1];
    [enc setBuffer:obj.qNorm offset:0 atIndex:2];
    [enc setBuffer:obj.kNorm offset:0 atIndex:3];
    [enc setBuffer:obj.qkvConv offset:(NSUInteger)v_offset atIndex:4];
    [enc setBuffer:obj.scratch offset:0 atIndex:5];
    [enc setBuffer:dtb offset:(NSUInteger)dt_inner atIndex:6];
    [enc setBuffer:ab offset:(NSUInteger)a_inner atIndex:7];
    [enc setBuffer:next_state offset:0 atIndex:8];
    [enc setBuffer:obj.core offset:0 atIndex:9];
    NSUInteger threads = g_deltanet_recur_scratch_gates_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 128) threads = 128;
    [enc dispatchThreads:MTLSizeMake(head_dim, v_heads, 1)
    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);

    qw3_metal_close_batch_encoder();
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    if (!blit) return 0;
    [blit copyFromBuffer:next_state sourceOffset:0
                toBuffer:obj.deltanetState destinationOffset:(NSUInteger)state_offset
                    size:(NSUInteger)state_bytes];
    id<MTLBuffer> state_readback = nil;
    id<MTLBuffer> core_readback = nil;
    if (state_out) {
        state_readback = [g_device newBufferWithLength:(NSUInteger)state_bytes
                                               options:MTLResourceStorageModeShared];
        if (!state_readback) return 0;
        [blit copyFromBuffer:next_state sourceOffset:0
                    toBuffer:state_readback destinationOffset:0
                        size:(NSUInteger)state_bytes];
    }
    if (core_out) {
        core_readback = [g_device newBufferWithLength:(NSUInteger)v_bytes
                                              options:MTLResourceStorageModeShared];
        if (!core_readback) return 0;
        [blit copyFromBuffer:obj.core sourceOffset:0
                    toBuffer:core_readback destinationOffset:0
                        size:(NSUInteger)v_bytes];
    }
    [blit endEncoding];

    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal session DeltaNet scratch-gate recurrent command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    if (state_out) memcpy(state_out, state_readback.contents, (size_t)state_bytes);
    if (core_out) memcpy(core_out, core_readback.contents, (size_t)v_bytes);
    return 1;
}

int qw3_metal_session_deltanet_fused_gdn_from_scratch(
    qw3_metal_session *s, uint64_t dt_bias_offset, uint64_t a_offset,
    uint64_t norm_weight_offset, uint32_t z_offset, uint32_t alpha_offset,
    uint32_t beta_offset, uint32_t layer_slot, uint32_t q_heads,
    uint32_t v_heads, uint32_t head_dim, float eps) {
    if (!s || !s->obj || q_heads == 0 || v_heads == 0 || head_dim == 0 ||
        !qw3_metal_session_linear_slot_valid(s, layer_slot)) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t qk_bytes = (uint64_t)q_heads * head_dim * sizeof(float);
    const uint64_t inner_bytes = (uint64_t)v_heads * head_dim * sizeof(float);
    const uint64_t gates_bytes = (uint64_t)v_heads * sizeof(float);
    const uint64_t state_bytes =
        (uint64_t)v_heads * head_dim * head_dim * sizeof(float);
    const uint64_t state_offset = (uint64_t)layer_slot * state_bytes;
    const uint64_t v_offset = 2 * qk_bytes;
    const uint64_t z_bytes = (uint64_t)z_offset * sizeof(float);
    const uint64_t alpha_bytes = (uint64_t)alpha_offset * sizeof(float);
    const uint64_t beta_bytes = (uint64_t)beta_offset * sizeof(float);
    if (!obj.qNorm || !obj.kNorm || !obj.qkvConv || !obj.deltanetState ||
        !obj.scratch || !obj.inner || obj.qNorm.length < qk_bytes ||
        obj.kNorm.length < qk_bytes ||
        obj.qkvConv.length < v_offset + inner_bytes ||
        obj.deltanetState.length < state_offset ||
        obj.deltanetState.length - state_offset < state_bytes ||
        obj.scratch.length < z_bytes + inner_bytes ||
        obj.scratch.length < alpha_bytes + gates_bytes ||
        obj.scratch.length < beta_bytes + gates_bytes ||
        obj.inner.length < inner_bytes) {
        return 0;
    }

    const uint64_t weight_bytes = (uint64_t)head_dim * sizeof(float);
    if (!g_model_map_ptr || dt_bias_offset > g_model_map_size ||
        a_offset > g_model_map_size || norm_weight_offset > g_model_map_size ||
        gates_bytes > g_model_map_size - dt_bias_offset ||
        gates_bytes > g_model_map_size - a_offset ||
        weight_bytes > g_model_map_size - norm_weight_offset) {
        fprintf(stderr, "qw3: Metal fused Gated DeltaNet weights are outside mapped model\n");
        return 0;
    }

    uint64_t dt_inner = 0;
    uint64_t a_inner = 0;
    uint64_t weight_inner = 0;
    id<MTLBuffer> dtb = qw3_metal_model_view_for(dt_bias_offset, gates_bytes,
                                                  &dt_inner);
    id<MTLBuffer> ab = qw3_metal_model_view_for(a_offset, gates_bytes, &a_inner);
    id<MTLBuffer> wb = qw3_metal_model_view_for(norm_weight_offset, weight_bytes,
                                                &weight_inner);
    if (!dtb || !ab || !wb ||
        head_dim > g_deltanet_fused_gdn_scratch_pipeline.maxTotalThreadsPerThreadgroup) {
        return 0;
    }

    struct {
        uint32_t q_heads;
        uint32_t v_heads;
        uint32_t head_dim;
        uint32_t alpha_offset;
        uint32_t beta_offset;
        uint32_t z_offset;
        float eps;
    } args = { q_heads, v_heads, head_dim, alpha_offset, beta_offset,
               z_offset, eps };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    id<MTLComputePipelineState> selected_pipeline = g_deltanet_fused_gdn_scratch_pipeline;
    static int gdn_cache_init = 0;
    static int gdn_cache_en = 1;
    if (!gdn_cache_init) {
        const char *cache_env = getenv("QW3_METAL_DENSE_GDN_CACHE");
        gdn_cache_en = !cache_env || strcmp(cache_env, "0") != 0;
        gdn_cache_init = 1;
    }
    if (obj.densePrefill && head_dim == 128u &&
        g_deltanet_fused_gdn_cache64_pipeline && gdn_cache_en)
        selected_pipeline = g_deltanet_fused_gdn_cache64_pipeline;
    [enc setComputePipelineState:QW3_METAL_GDN_PIPELINE(selected_pipeline)];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:obj.deltanetState offset:(NSUInteger)state_offset atIndex:1];
    [enc setBuffer:obj.qNorm offset:0 atIndex:2];
    [enc setBuffer:obj.kNorm offset:0 atIndex:3];
    [enc setBuffer:obj.qkvConv offset:(NSUInteger)v_offset atIndex:4];
    [enc setBuffer:obj.scratch offset:0 atIndex:5];
    [enc setBuffer:dtb offset:(NSUInteger)dt_inner atIndex:6];
    [enc setBuffer:ab offset:(NSUInteger)a_inner atIndex:7];
    [enc setBuffer:wb offset:(NSUInteger)weight_inner atIndex:8];
    /* Columns are independent in autoregressive decode, so state can update in place. */
    [enc setBuffer:obj.deltanetState offset:(NSUInteger)state_offset atIndex:9];
    [enc setBuffer:obj.inner offset:0 atIndex:10];
    [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(v_heads, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(head_dim, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);

    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal fused Gated DeltaNet command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    return 1;
}

int qw3_metal_session_deltanet_tiled_gdn_from_scratch(
    qw3_metal_session *s, uint64_t dt_bias_offset, uint64_t a_offset,
    uint64_t norm_weight_offset, uint32_t z_offset, uint32_t alpha_offset,
    uint32_t beta_offset, uint32_t layer_slot, uint32_t q_heads,
    uint32_t v_heads, uint32_t head_dim, float eps) {
    if (!s || !s->obj || q_heads == 0 || v_heads == 0 || head_dim == 0 ||
        !qw3_metal_session_linear_slot_valid(s, layer_slot) ||
        head_dim % 4u != 0u) {
        return 0;
    }
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t qk_bytes = (uint64_t)q_heads * head_dim * sizeof(float);
    const uint64_t inner_bytes = (uint64_t)v_heads * head_dim * sizeof(float);
    const uint64_t gates_bytes = (uint64_t)v_heads * sizeof(float);
    const uint64_t state_bytes =
        (uint64_t)v_heads * head_dim * head_dim * sizeof(float);
    const uint64_t state_offset = (uint64_t)layer_slot * state_bytes;
    const uint64_t v_offset = 2 * qk_bytes;
    const uint64_t alpha_bytes = (uint64_t)alpha_offset * sizeof(float);
    const uint64_t beta_bytes = (uint64_t)beta_offset * sizeof(float);
    if (!obj.qNorm || !obj.kNorm || !obj.qkvConv || !obj.deltanetState ||
        !obj.scratch || !obj.core || obj.qNorm.length < qk_bytes ||
        obj.kNorm.length < qk_bytes ||
        obj.qkvConv.length < v_offset + inner_bytes ||
        obj.deltanetState.length < state_offset ||
        obj.deltanetState.length - state_offset < state_bytes ||
        obj.scratch.length < alpha_bytes + gates_bytes ||
        obj.scratch.length < beta_bytes + gates_bytes ||
        obj.core.length < inner_bytes) {
        return 0;
    }
    if (!g_model_map_ptr || dt_bias_offset > g_model_map_size ||
        a_offset > g_model_map_size ||
        gates_bytes > g_model_map_size - dt_bias_offset ||
        gates_bytes > g_model_map_size - a_offset) {
        fprintf(stderr, "qw3: Metal tiled Gated DeltaNet weights are outside mapped model\n");
        return 0;
    }

    uint64_t dt_inner = 0;
    uint64_t a_inner = 0;
    id<MTLBuffer> dtb = qw3_metal_model_view_for(dt_bias_offset, gates_bytes,
                                                  &dt_inner);
    id<MTLBuffer> ab = qw3_metal_model_view_for(a_offset, gates_bytes, &a_inner);
    if (!dtb || !ab ||
        128u > g_deltanet_recur_scratch_gates_tiled_pipeline.maxTotalThreadsPerThreadgroup) {
        return 0;
    }

    struct {
        uint32_t q_heads;
        uint32_t v_heads;
        uint32_t head_dim;
        uint32_t alpha_offset;
        uint32_t beta_offset;
    } args = { q_heads, v_heads, head_dim, alpha_offset, beta_offset };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_deltanet_prepare_scratch_gates_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:obj.scratch offset:0 atIndex:1];
    [enc setBuffer:dtb offset:(NSUInteger)dt_inner atIndex:2];
    [enc setBuffer:ab offset:(NSUInteger)a_inner atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((v_heads + 31u) / 32u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);

    enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_deltanet_recur_scratch_gates_tiled_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:obj.deltanetState offset:(NSUInteger)state_offset atIndex:1];
    [enc setBuffer:obj.qNorm offset:0 atIndex:2];
    [enc setBuffer:obj.kNorm offset:0 atIndex:3];
    [enc setBuffer:obj.qkvConv offset:(NSUInteger)v_offset atIndex:4];
    [enc setBuffer:obj.scratch offset:0 atIndex:5];
    [enc setBuffer:dtb offset:(NSUInteger)dt_inner atIndex:6];
    [enc setBuffer:ab offset:(NSUInteger)a_inner atIndex:7];
    [enc setBuffer:obj.deltanetState offset:(NSUInteger)state_offset atIndex:8];
    [enc setBuffer:obj.core offset:0 atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake((head_dim + 3u) / 4u, v_heads, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);

    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal tiled Gated DeltaNet command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    return qw3_metal_session_deltanet_gated_rmsnorm_from_buffers(
        s, norm_weight_offset, z_offset, v_heads, head_dim, eps, NULL);
}

int qw3_metal_session_deltanet_gated_rmsnorm_from_buffers(qw3_metal_session *s,
                                                          uint64_t norm_weight_offset,
                                                          uint32_t z_offset,
                                                          uint32_t v_heads,
                                                          uint32_t head_dim,
                                                          float eps,
                                                          float *out) {
    if (!s || !s->obj || v_heads == 0 || head_dim == 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t bytes = (uint64_t)v_heads * head_dim * sizeof(float);
    const uint64_t z_offset_bytes = (uint64_t)z_offset * sizeof(float);
    if (!obj.core || !obj.scratch || !obj.inner ||
        obj.core.length < bytes || obj.inner.length < bytes ||
        obj.scratch.length < z_offset_bytes ||
        obj.scratch.length - z_offset_bytes < bytes) {
        return 0;
    }

    const uint64_t weight_bytes = (uint64_t)head_dim * sizeof(float);
    if (!g_model_map_ptr || norm_weight_offset > g_model_map_size ||
        weight_bytes > g_model_map_size - norm_weight_offset) {
        fprintf(stderr, "qw3: Metal session DeltaNet norm weight is outside mapped model\n");
        return 0;
    }
    uint64_t weight_inner = 0;
    id<MTLBuffer> wb = qw3_metal_model_view_for(norm_weight_offset, weight_bytes, &weight_inner);
    if (!wb) return 0;
    struct {
        uint32_t v_heads;
        uint32_t head_dim;
        float eps;
    } args = { v_heads, head_dim, eps };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_deltanet_gated_rmsnorm_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wb offset:(NSUInteger)weight_inner atIndex:1];
    [enc setBuffer:obj.core offset:0 atIndex:2];
    [enc setBuffer:obj.scratch offset:(NSUInteger)z_offset_bytes atIndex:3];
    [enc setBuffer:obj.inner offset:0 atIndex:4];
    [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    NSUInteger threads = g_deltanet_gated_rmsnorm_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    if (threads > head_dim) threads = head_dim;
    if (threads < 32) threads = 32;
    [enc dispatchThreadgroups:MTLSizeMake(v_heads, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);

    id<MTLBuffer> readback = nil;
    if (out) {
        readback = [g_device newBufferWithLength:(NSUInteger)bytes
                                         options:MTLResourceStorageModeShared];
        if (!readback) return 0;
        qw3_metal_close_batch_encoder();
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:obj.inner sourceOffset:0
                    toBuffer:readback destinationOffset:0
                        size:(NSUInteger)bytes];
        [blit endEncoding];
    }

    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal session DeltaNet gated RMSNorm command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    if (out) memcpy(out, readback.contents, (size_t)bytes);
    return 1;
}

int qw3_metal_session_matvec_q8_0_inner_to_x1(qw3_metal_session *s,
                                              uint64_t tensor_offset,
                                              uint32_t n_in,
                                              uint32_t n_out,
                                              float *out) {
    if (!s || !s->obj || n_in == 0 || n_out == 0 || (n_in % 32) != 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t x_bytes = (uint64_t)n_in * sizeof(float);
    const uint64_t out_bytes = (uint64_t)n_out * sizeof(float);
    if (!obj.inner || !obj.x1 ||
        obj.inner.length < x_bytes || obj.x1.length < out_bytes) {
        return 0;
    }

    const uint64_t row_bytes = (uint64_t)(n_in / 32) * 34ull;
    const uint64_t tensor_bytes = row_bytes * (uint64_t)n_out;
    uint64_t inner = 0;
    id<MTLBuffer> wb = qw3_metal_model_view_for(tensor_offset, tensor_bytes, &inner);
    if (!wb) {
        fprintf(stderr, "qw3: Metal session inner q8_0 matvec tensor is outside mapped model views\n");
        return 0;
    }

    struct {
        uint32_t n_in;
        uint32_t n_out;
        uint32_t row_bytes;
    } args = { n_in, n_out, (uint32_t)row_bytes };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_matvec_q8_0_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wb offset:(NSUInteger)inner atIndex:1];
    [enc setBuffer:obj.inner offset:0 atIndex:2];
    [enc setBuffer:obj.x1 offset:0 atIndex:3];
    [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    NSUInteger threads = g_matvec_q8_0_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    if (threads < 32) threads = 32;
    [enc dispatchThreadgroups:MTLSizeMake(n_out, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);

    id<MTLBuffer> readback = nil;
    if (out) {
        readback = [g_device newBufferWithLength:(NSUInteger)out_bytes
                                         options:MTLResourceStorageModeShared];
        if (!readback) return 0;
        qw3_metal_close_batch_encoder();
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:obj.x1 sourceOffset:0
                    toBuffer:readback destinationOffset:0
                        size:(NSUInteger)out_bytes];
        [blit endEncoding];
    }

    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal session inner q8_0 matvec command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    if (out) memcpy(out, readback.contents, (size_t)out_bytes);
    return 1;
}

int qw3_metal_session_matvec_q8_0_inner_scale_add_x0(qw3_metal_session *s,
                                                     uint64_t tensor_offset,
                                                     uint32_t n_in,
                                                     uint32_t n_out,
                                                     uint32_t scalar_offset) {
    if (!s || !s->obj || n_in == 0 || n_out == 0 || (n_in % 32) != 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t x_bytes = (uint64_t)n_in * sizeof(float);
    const uint64_t out_bytes = (uint64_t)n_out * sizeof(float);
    const uint64_t scalar_bytes = (uint64_t)scalar_offset * sizeof(float);
    if (!obj.inner || !obj.x0 || !obj.scratch ||
        obj.inner.length < x_bytes || obj.x0.length < out_bytes ||
        obj.scratch.length < scalar_bytes + sizeof(float)) {
        return 0;
    }

    const uint64_t row_bytes = (uint64_t)(n_in / 32) * 34ull;
    const uint64_t tensor_bytes = row_bytes * (uint64_t)n_out;
    uint64_t inner = 0;
    id<MTLBuffer> wb = qw3_metal_model_view_for(tensor_offset, tensor_bytes, &inner);
    if (!wb) {
        fprintf(stderr, "qw3: Metal session shared q8_0 add tensor is outside mapped model views\n");
        return 0;
    }

    struct {
        uint32_t n_in;
        uint32_t n_out;
        uint32_t row_bytes;
        uint32_t scalar_offset;
    } args = { n_in, n_out, (uint32_t)row_bytes, scalar_offset };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_matvec_q8_0_inner_scale_add_x0_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wb offset:(NSUInteger)inner atIndex:1];
    [enc setBuffer:obj.inner offset:0 atIndex:2];
    [enc setBuffer:obj.scratch offset:0 atIndex:3];
    [enc setBuffer:obj.x0 offset:0 atIndex:4];
    [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake((n_out + 7u) / 8u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);

    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal session shared q8_0 add command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    return 1;
}

int qw3_metal_session_matvec_iq3_s_expert_x1_to_scratch(qw3_metal_session *s,
                                                        uint64_t tensor_offset,
                                                        uint32_t expert,
                                                        uint32_t n_in,
                                                        uint32_t n_out,
                                                        uint32_t out_offset,
                                                        float *out) {
    if (!s || !s->obj || n_in == 0 || n_out == 0 || (n_in % 256) != 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t x_bytes = (uint64_t)n_in * sizeof(float);
    const uint64_t out_bytes = (uint64_t)n_out * sizeof(float);
    const uint64_t out_offset_bytes = (uint64_t)out_offset * sizeof(float);
    if (!obj.x1 || !obj.scratch || obj.x1.length < x_bytes ||
        obj.scratch.length < out_offset_bytes ||
        obj.scratch.length - out_offset_bytes < out_bytes) {
        return 0;
    }

    const uint64_t row_bytes = (uint64_t)(n_in / 256) * 110ull;
    const uint64_t expert_bytes = row_bytes * (uint64_t)n_out;
    const uint64_t expert_offset = tensor_offset + (uint64_t)expert * expert_bytes;
    uint64_t inner = 0;
    id<MTLBuffer> wb = qw3_metal_model_view_for(expert_offset, expert_bytes, &inner);
    id<MTLBuffer> kgb = qw3_metal_iq3s_kgrid_buffer();
    if (!wb || !kgb) return 0;
    struct {
        uint32_t n_in;
        uint32_t n_out;
        uint32_t row_bytes;
    } args = { n_in, n_out, (uint32_t)row_bytes };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    const int use_sg8 = g_dense_iq2_simdgroups == 8u &&
        g_matvec_iq3_s_sg8_pipeline && n_in >= 4096u && n_out >= 4096u;
    [enc setComputePipelineState:use_sg8 ? g_matvec_iq3_s_sg8_pipeline : g_matvec_iq3_s_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wb offset:(NSUInteger)inner atIndex:1];
    [enc setBuffer:obj.x1 offset:0 atIndex:2];
    [enc setBuffer:obj.scratch offset:(NSUInteger)out_offset_bytes atIndex:3];
    [enc setBuffer:kgb offset:0 atIndex:4];
    [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(use_sg8 ? (n_out + 31u) / 32u : (n_out + 7u) / 8u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(use_sg8 ? 256u : 64u, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    id<MTLBuffer> readback = nil;
    if (out) {
        readback = [g_device newBufferWithLength:(NSUInteger)out_bytes
                                         options:MTLResourceStorageModeShared];
        if (!readback) return 0;
        qw3_metal_close_batch_encoder();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:obj.scratch sourceOffset:(NSUInteger)out_offset_bytes
                    toBuffer:readback destinationOffset:0
                        size:(NSUInteger)out_bytes];
        [blit endEncoding];
    }
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal session iq3_s expert matvec command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    if (out) memcpy(out, readback.contents, (size_t)out_bytes);
    return 1;
}

static int qw3_metal_session_matvec_k_expert_inner_to_x1(qw3_metal_session *s,
                                                         uint64_t tensor_offset,
                                                         uint32_t expert,
                                                         uint32_t n_in,
                                                         uint32_t n_out,
                                                         uint32_t block_elems,
                                                         uint64_t row_bytes,
                                                         id<MTLComputePipelineState> pipeline,
                                                         const char *name,
                                                         float *out) {
    if (!s || !s->obj || n_in == 0 || n_out == 0 || block_elems == 0 ||
        (n_in % block_elems) != 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t x_bytes = (uint64_t)n_in * sizeof(float);
    const uint64_t out_bytes = (uint64_t)n_out * sizeof(float);
    if (!obj.inner || !obj.x1 ||
        obj.inner.length < x_bytes || obj.x1.length < out_bytes) {
        return 0;
    }
    const uint64_t expert_bytes = row_bytes * (uint64_t)n_out;
    const uint64_t expert_offset = tensor_offset + (uint64_t)expert * expert_bytes;
    uint64_t inner = 0;
    id<MTLBuffer> wb = qw3_metal_model_view_for(expert_offset, expert_bytes, &inner);
    if (!wb) return 0;
    struct {
        uint32_t n_in;
        uint32_t n_out;
        uint32_t row_bytes;
    } args = { n_in, n_out, (uint32_t)row_bytes };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    pipeline = qw3_metal_dense_q4_pipeline(obj, pipeline, row_bytes, inner);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wb offset:(NSUInteger)inner atIndex:1];
    [enc setBuffer:obj.inner offset:0 atIndex:2];
    [enc setBuffer:obj.x1 offset:0 atIndex:3];
    [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    const int packed_rows4 = pipeline == g_matvec_q3_k_pipeline ||
                             pipeline == g_matvec_q6_k_pipeline ||
                             pipeline == g_matvec_iq4_xs_pipeline;
    const int packed_rows8 = pipeline == g_matvec_iq3_s_pipeline ||
                             pipeline == g_matvec_q4_k_fast_pipeline ||
                             pipeline == g_matvec_q2_k_fast_pipeline;
    const int packed_rows2 = pipeline == g_matvec_q5_k_pipeline;
    NSUInteger threads = (packed_rows2 || packed_rows4 || packed_rows8) ? 64u :
        qw3_metal_matvec_threads(pipeline, n_in / block_elems);
    NSUInteger groups = packed_rows8 ? (n_out + 7u) / 8u :
        packed_rows4 ? (n_out + 3u) / 4u :
        packed_rows2 ? (n_out + 1u) / 2u : n_out;
    [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);

    id<MTLBuffer> readback = nil;
    if (out) {
        readback = [g_device newBufferWithLength:(NSUInteger)out_bytes
                                         options:MTLResourceStorageModeShared];
        if (!readback) return 0;
        qw3_metal_close_batch_encoder();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:obj.x1 sourceOffset:0
                    toBuffer:readback destinationOffset:0
                        size:(NSUInteger)out_bytes];
        [blit endEncoding];
    }
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal session %s expert matvec command failed: %s\n",
                name, [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    if (out) memcpy(out, readback.contents, (size_t)out_bytes);
    return 1;
}

int qw3_metal_session_matvec_iq4_xs_expert_inner_to_x1(qw3_metal_session *s,
                                                       uint64_t tensor_offset,
                                                       uint32_t expert,
                                                       uint32_t n_in,
                                                       uint32_t n_out) {
    const uint64_t row_bytes = (uint64_t)(n_in / 256) * 136ull;
    return qw3_metal_session_matvec_k_expert_inner_to_x1(
        s, tensor_offset, expert, n_in, n_out, 256u, row_bytes,
        g_matvec_iq4_xs_pipeline, "iq4_xs", NULL);
}

int qw3_metal_session_matvec_q6_k_expert_inner_to_x1(qw3_metal_session *s,
                                                     uint64_t tensor_offset,
                                                     uint32_t expert,
                                                     uint32_t n_in,
                                                     uint32_t n_out) {
    const uint64_t row_bytes = (uint64_t)(n_in / 256) * 210ull;
    return qw3_metal_session_matvec_k_expert_inner_to_x1(
        s, tensor_offset, expert, n_in, n_out, 256u, row_bytes,
        g_matvec_q6_k_pipeline, "q6_K", NULL);
}

int qw3_metal_session_matvec_q5_k_inner_to_x1(qw3_metal_session *s,
                                               uint64_t tensor_offset,
                                               uint32_t n_in,
                                               uint32_t n_out,
                                               float *out) {
    const uint64_t row_bytes = (uint64_t)(n_in / 256) * 176ull;
    return qw3_metal_session_matvec_k_expert_inner_to_x1(
        s, tensor_offset, 0, n_in, n_out, 256u, row_bytes,
        g_matvec_q5_k_pipeline, "q5_K", out);
}

int qw3_metal_session_matvec_iq4_xs_inner_add_x0(
    qw3_metal_session *s, uint64_t tensor_offset,
    uint32_t n_in, uint32_t n_out) {
    if (!s || !s->obj || !n_in || !n_out || (n_in % 256u) != 0u)
        return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;
    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t in_bytes = (uint64_t)n_in * sizeof(float);
    const uint64_t out_bytes = (uint64_t)n_out * sizeof(float);
    const uint64_t row_bytes = (uint64_t)(n_in / 256u) * 136ull;
    const uint64_t tensor_bytes = row_bytes * n_out;
    if (!obj.inner || obj.inner.length < in_bytes ||
        !obj.x0 || obj.x0.length < out_bytes || row_bytes > UINT32_MAX)
        return 0;
    uint64_t model_offset = 0;
    id<MTLBuffer> wb = qw3_metal_model_view_for(
        tensor_offset, tensor_bytes, &model_offset);
    if (!wb) return 0;
    struct { uint32_t n_in, n_out, row_bytes; } args = {
        n_in, n_out, (uint32_t)row_bytes
    };
    const float scale = 1.0f;
    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    if (!cb) return 0;
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_matvec_iq4_xs_add_x0_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBytes:&scale length:sizeof(scale) atIndex:1];
    [enc setBuffer:wb offset:(NSUInteger)model_offset atIndex:2];
    [enc setBuffer:obj.inner offset:0 atIndex:3];
    [enc setBuffer:obj.x0 offset:0 atIndex:4];
    [enc setThreadgroupMemoryLength:32u * sizeof(float) atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake((n_out + 3u) / 4u, 1u, 1u)
         threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "dense IQ4_XS down add"))
        return 0;
    return cb.status != MTLCommandBufferStatusError;
}

int qw3_metal_session_matvec_quant_inner_add_x0(
    qw3_metal_session *s, uint64_t tensor_offset, uint32_t tensor_type,
    uint32_t n_in, uint32_t n_out) {
    if (tensor_type == 23u) {
        return qw3_metal_session_matvec_iq4_xs_inner_add_x0(
            s, tensor_offset, n_in, n_out);
    }
    if (!s || !s->obj || !n_in || !n_out || (n_in % 256u) != 0u) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    id<MTLComputePipelineState> pipeline = nil;
    uint32_t block_bytes = 0u;
    NSUInteger threads = 64u;
    uint32_t rows_per_tg = 8u;
    int bind_grid = 1;
    int bind_signs = 0;
    int bind_shmem = 1;
    if (tensor_type == 21u && g_matvec_iq3_s_add_x0_pipeline) {
        pipeline = g_matvec_iq3_s_add_x0_pipeline;
        block_bytes = 110u; threads = 256u; rows_per_tg = 32u; bind_signs = 0;
    } else if (tensor_type == 18u && g_matvec_iq3_xxs_add_x0_sg8_pipeline) {
        pipeline = g_matvec_iq3_xxs_add_x0_sg8_pipeline;
        block_bytes = 98u; threads = 256u; rows_per_tg = 32u; bind_signs = 1;
    } else if (tensor_type == 22u && g_matvec_iq2_s_add_x0_sg8_pipeline) {
        pipeline = g_matvec_iq2_s_add_x0_sg8_pipeline;
        block_bytes = 82u; threads = 256u; rows_per_tg = 32u; bind_signs = 1;
    } else if (tensor_type == 17u && g_matvec_iq2_xs_add_x0_sg8_pipeline) {
        pipeline = g_matvec_iq2_xs_add_x0_sg8_pipeline;
        block_bytes = 74u; threads = 256u; rows_per_tg = 32u; bind_signs = 1;
    } else if (tensor_type == 16u && g_matvec_iq2_xxs_add_x0_sg8_pipeline) {
        pipeline = g_matvec_iq2_xxs_add_x0_sg8_pipeline;
        block_bytes = 66u; threads = 256u; rows_per_tg = 32u; bind_signs = 1;
    } else if ((tensor_type == 19u || tensor_type == 29u) && g_matvec_iq1_add_x0_pipeline) {
        pipeline = g_matvec_iq1_add_x0_pipeline;
        block_bytes = tensor_type == 19u ? 50u : 56u;
        threads = 32u * g_iq1_decode_simdgroups;
        rows_per_tg = (uint32_t)g_iq1_decode_simdgroups;
        bind_signs = 0; bind_shmem = 0;
    } else if (tensor_type == 12u && g_matvec_q4_k_add_x0_fast_pipeline) {
        pipeline = g_matvec_q4_k_add_x0_fast_pipeline;
        block_bytes = 144u; threads = 64u; rows_per_tg = 8u; bind_grid = 0;
    } else if (tensor_type == 10u && g_matvec_q2_k_add_x0_fast_pipeline) {
        pipeline = g_matvec_q2_k_add_x0_fast_pipeline;
        block_bytes = 84u; threads = 64u; rows_per_tg = 8u; bind_grid = 0;
    } else {
        return 0;
    }

    id<MTLBuffer> signs = nil;
    id<MTLBuffer> grid = nil;
    if (bind_grid) {
        if (!qw3_metal_dense_iq_buffers(&signs, NULL, NULL, NULL)) return 0;
        grid = (tensor_type == 19u || tensor_type == 29u) ?
            g_iq1_grid_buffer : qw3_metal_iq_pair_grid_buffer(tensor_type);
        if (!grid || (bind_signs && !signs)) return 0;
    }

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t in_bytes = (uint64_t)n_in * sizeof(float);
    const uint64_t out_bytes = (uint64_t)n_out * sizeof(float);
    const uint64_t row_bytes = (uint64_t)(n_in / 256u) * block_bytes;
    const uint64_t tensor_bytes = row_bytes * n_out;
    if (!obj.inner || obj.inner.length < in_bytes ||
        !obj.x0 || obj.x0.length < out_bytes || row_bytes > UINT32_MAX)
        return 0;
    uint64_t model_offset = 0;
    id<MTLBuffer> wb = qw3_metal_model_view_for(
        tensor_offset, tensor_bytes, &model_offset);
    if (!wb) return 0;
    if (tensor_type == 12u && ((row_bytes | model_offset) & 3u) != 0u) return 0;
    struct { uint32_t n_in, n_out, row_bytes; } args = {
        n_in, n_out, (uint32_t)row_bytes
    };
    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    if (!cb) return 0;
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wb offset:(NSUInteger)model_offset atIndex:1];
    [enc setBuffer:obj.inner offset:0 atIndex:2];
    [enc setBuffer:obj.x0 offset:0 atIndex:3];
    if (bind_grid) [enc setBuffer:grid offset:0 atIndex:4];
    if (bind_signs) [enc setBuffer:signs offset:0 atIndex:5];
    if (bind_shmem) [enc setThreadgroupMemoryLength:32u * sizeof(float) atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake((n_out + rows_per_tg - 1u) / rows_per_tg, 1u, 1u)
         threadsPerThreadgroup:MTLSizeMake(threads, 1u, 1u)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "dense IQ down add"))
        return 0;
    return cb.status != MTLCommandBufferStatusError;
}

int qw3_metal_session_matvec_quant_inner_to_x1(
        qw3_metal_session *s, uint64_t tensor_offset, uint32_t tensor_type,
        uint32_t n_in, uint32_t n_out, float *out) {
    if (tensor_type == 8u) {
        return qw3_metal_session_matvec_q8_0_inner_to_x1(
            s, tensor_offset, n_in, n_out, out);
    }
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;
    if (tensor_type == 16u || tensor_type == 17u ||
        tensor_type == 19u || tensor_type == 29u ||
        tensor_type == 18u || tensor_type == 21u || tensor_type == 22u) {
        if (!qw3_metal_dense_iq_buffers(NULL, NULL, NULL, NULL)) return 0;
        id<MTLBuffer> grid = nil;
        id<MTLComputePipelineState> pipeline = nil;
        uint32_t block_bytes = 0;
        const char *name = NULL;
        switch (tensor_type) {
        case 19u: case 29u: grid = g_iq1_grid_buffer;
                  pipeline = g_matvec_iq1_pipeline;
                  block_bytes = tensor_type == 19u ? 50u : 56u; name = "IQ1"; break;
        case 16u: grid = g_iq2xxs_kgrid_buffer;
                  pipeline = g_matvec_iq2_xxs_pipeline;
                  block_bytes = 66u; name = "iq2_xxs"; break;
        case 17u: grid = g_iq2xs_kgrid_buffer;
                  pipeline = g_matvec_iq2_xs_pipeline;
                  block_bytes = 74u; name = "iq2_xs"; break;
        case 18u: grid = g_iq3xxs_kgrid_buffer;
                  pipeline = g_matvec_iq3_xxs_pipeline;
                  block_bytes = 98u; name = "iq3_xxs"; break;
        case 21u: grid = qw3_metal_iq3s_kgrid_buffer();
                  pipeline = g_matvec_iq3_s_pipeline;
                  block_bytes = 110u; name = "iq3_s"; break;
        case 22u: grid = g_iq2s_kgrid_buffer;
                  pipeline = g_matvec_iq2_s_pipeline;
                  block_bytes = 82u; name = "iq2_s"; break;
        }
        return qw3_metal_session_matvec_dense_iq(
            s, tensor_offset, n_in, n_out, 0, block_bytes,
            pipeline, grid, 1, 1, name, out);
    }
    uint32_t block_elems = 256u;
    uint32_t block_bytes = 0u;
    id<MTLComputePipelineState> pipeline = nil;
    const char *name = NULL;
    switch (tensor_type) {
    case 10u: block_bytes = 84u; pipeline = g_matvec_q2_k_fast_pipeline ? g_matvec_q2_k_fast_pipeline : g_matvec_q2_k_pipeline;
              name = "q2_K"; break;
    case 11u: block_bytes = 110u; pipeline = g_matvec_q3_k_pipeline;
              name = "q3_K"; break;
    case 12u: block_bytes = 144u; pipeline = g_matvec_q4_k_pipeline;
              name = "q4_K"; break;
    case 13u: block_bytes = 176u; pipeline = g_matvec_q5_k_pipeline;
              name = "q5_K"; break;
    case 14u: block_bytes = 210u; pipeline = g_matvec_q6_k_pipeline;
              name = "q6_K"; break;
    case 20u: block_elems = 32u; block_bytes = 18u;
              pipeline = g_matvec_iq4_nl_pipeline; name = "iq4_nl"; break;
    case 23u: block_bytes = 136u; pipeline = g_matvec_iq4_xs_pipeline;
              name = "iq4_xs"; break;
    default: return 0;
    }
    if (n_in == 0 || (n_in % block_elems) != 0u) return 0;
    const uint64_t row_bytes = (uint64_t)(n_in / block_elems) * block_bytes;
    return qw3_metal_session_matvec_k_expert_inner_to_x1(
        s, tensor_offset, 0, n_in, n_out, block_elems, row_bytes,
        pipeline, name, out);
}

static int qw3_metal_session_matvec_k_expert_inner_to_scratch(qw3_metal_session *s,
                                                              uint64_t tensor_offset,
                                                              uint32_t expert,
                                                              uint32_t n_in,
                                                              uint32_t n_out,
                                                              uint32_t out_offset,
                                                              uint64_t row_bytes,
                                                              id<MTLComputePipelineState> pipeline,
                                                              const char *name) {
    if (!s || !s->obj || n_in == 0 || n_out == 0 || (n_in % 256) != 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t x_bytes = (uint64_t)n_in * sizeof(float);
    const uint64_t out_bytes = (uint64_t)n_out * sizeof(float);
    const uint64_t out_offset_bytes = (uint64_t)out_offset * sizeof(float);
    if (!obj.inner || !obj.scratch ||
        obj.inner.length < x_bytes ||
        obj.scratch.length < out_offset_bytes ||
        obj.scratch.length - out_offset_bytes < out_bytes) {
        return 0;
    }
    const uint64_t expert_bytes = row_bytes * (uint64_t)n_out;
    const uint64_t expert_offset = tensor_offset + (uint64_t)expert * expert_bytes;
    uint64_t inner = 0;
    id<MTLBuffer> wb = qw3_metal_model_view_for(expert_offset, expert_bytes, &inner);
    if (!wb) return 0;
    struct {
        uint32_t n_in;
        uint32_t n_out;
        uint32_t row_bytes;
    } args = { n_in, n_out, (uint32_t)row_bytes };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    pipeline = qw3_metal_dense_q4_pipeline(obj, pipeline, row_bytes, inner);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wb offset:(NSUInteger)inner atIndex:1];
    [enc setBuffer:obj.inner offset:0 atIndex:2];
    [enc setBuffer:obj.scratch offset:(NSUInteger)out_offset_bytes atIndex:3];
    [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    const int packed_rows4 = pipeline == g_matvec_q3_k_pipeline ||
                             pipeline == g_matvec_q6_k_pipeline ||
                             pipeline == g_matvec_iq4_xs_pipeline;
    const int packed_rows8 = pipeline == g_matvec_iq3_s_pipeline ||
                             pipeline == g_matvec_q4_k_fast_pipeline ||
                             pipeline == g_matvec_q2_k_fast_pipeline;
    const int packed_rows2 = pipeline == g_matvec_q5_k_pipeline;
    NSUInteger threads = (packed_rows2 || packed_rows4 || packed_rows8) ? 64u :
        qw3_metal_matvec_threads(pipeline, n_in / 256);
    NSUInteger groups = packed_rows8 ? (n_out + 7u) / 8u :
        packed_rows4 ? (n_out + 3u) / 4u :
        packed_rows2 ? (n_out + 1u) / 2u : n_out;
    [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal session %s expert scratch matvec command failed: %s\n",
                name, [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    return 1;
}

int qw3_metal_session_matvec_iq4_xs_expert_inner_to_scratch(qw3_metal_session *s,
                                                            uint64_t tensor_offset,
                                                            uint32_t expert,
                                                            uint32_t n_in,
                                                            uint32_t n_out,
                                                            uint32_t out_offset) {
    const uint64_t row_bytes = (uint64_t)(n_in / 256) * 136ull;
    return qw3_metal_session_matvec_k_expert_inner_to_scratch(
        s, tensor_offset, expert, n_in, n_out, out_offset, row_bytes,
        g_matvec_iq4_xs_pipeline, "iq4_xs");
}

int qw3_metal_session_matvec_q6_k_expert_inner_to_scratch(qw3_metal_session *s,
                                                          uint64_t tensor_offset,
                                                          uint32_t expert,
                                                          uint32_t n_in,
                                                          uint32_t n_out,
                                                          uint32_t out_offset) {
    const uint64_t row_bytes = (uint64_t)(n_in / 256) * 210ull;
    return qw3_metal_session_matvec_k_expert_inner_to_scratch(
        s, tensor_offset, expert, n_in, n_out, out_offset, row_bytes,
        g_matvec_q6_k_pipeline, "q6_K");
}

static int qw3_metal_session_sparse_moe_topk_batch(qw3_metal_session *s,
                                                   uint64_t gate_offset,
                                                   uint64_t up_offset,
                                                   uint64_t down_offset,
                                                   uint32_t down_type,
                                                   const int *ids,
                                                   const float *weights,
                                                   id<MTLBuffer> ids_buffer,
                                                   id<MTLBuffer> weights_buffer,
                                                   uint32_t n_active,
                                                   uint32_t n_embd,
                                                   uint32_t n_ff) {
    if (!s || !s->obj || (!ids && !ids_buffer) ||
        (!weights && !weights_buffer) || n_active == 0 || n_active > 8 ||
        n_embd == 0 || n_ff == 0 || (n_embd % 256) != 0 ||
        (n_ff % 256) != 0) {
        return 0;
    }
    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t embd_bytes = (uint64_t)n_embd * sizeof(float);
    const uint64_t iq3_row_bytes = (uint64_t)(n_embd / 256) * 110ull;
    const uint64_t iq3_expert_bytes = iq3_row_bytes * (uint64_t)n_ff;
    const uint64_t iq4_row_bytes = (uint64_t)(n_ff / 256) * 136ull;
    const uint64_t q6_row_bytes = (uint64_t)(n_ff / 256) * 210ull;
    const uint64_t down_row_bytes = down_type == 23 ? iq4_row_bytes :
                                    down_type == 14 ? q6_row_bytes : 0;
    id<MTLComputePipelineState> down_batch_pipeline =
        down_type == 23 ? g_moe_down_iq4_xs_batch_pipeline :
        down_type == 14 ? g_moe_down_q6_k_batch_pipeline : nil;
    if (!down_row_bytes || !down_batch_pipeline) return 0;

    const uint64_t down_expert_bytes = down_row_bytes * (uint64_t)n_embd;
    const uint32_t gateup_base = 0;
    const uint32_t hidden_base = 2u * n_ff * n_active;
    const uint32_t down_base = hidden_base + n_ff * n_active;
    const uint64_t scratch_floats =
        (uint64_t)down_base + (uint64_t)n_active * (uint64_t)n_embd;
    const uint64_t scratch_bytes = scratch_floats * sizeof(float);
    if (!obj.x0 || !obj.x1 || !obj.scratch ||
        obj.x0.length < embd_bytes || obj.x1.length < embd_bytes ||
        obj.scratch.length < scratch_bytes) {
        return 0;
    }

    const uint64_t gate_tensor_bytes = iq3_expert_bytes * 256ull;
    const uint64_t up_tensor_bytes = iq3_expert_bytes * 256ull;
    const uint64_t down_tensor_bytes = down_expert_bytes * 256ull;
    uint64_t gate_inner = 0, up_inner = 0, down_inner = 0;
    id<MTLBuffer> gate_w = qw3_metal_model_view_for(
        gate_offset, gate_tensor_bytes, &gate_inner);
    id<MTLBuffer> up_w = qw3_metal_model_view_for(
        up_offset, up_tensor_bytes, &up_inner);
    id<MTLBuffer> down_w = qw3_metal_model_view_for(
        down_offset, down_tensor_bytes, &down_inner);
    if (!gate_w) {
        gate_w = qw3_metal_model_temp_buffer_for(
            gate_offset, gate_tensor_bytes, &gate_inner);
    }
    if (!up_w) {
        up_w = qw3_metal_model_temp_buffer_for(
            up_offset, up_tensor_bytes, &up_inner);
    }
    if (!down_w) {
        down_w = qw3_metal_model_temp_buffer_for(
            down_offset, down_tensor_bytes, &down_inner);
    }
    id<MTLBuffer> kgb = qw3_metal_iq3s_expanded_kgrid_buffer();
    if (!gate_w || !up_w || !down_w || !kgb) return 0;

    struct {
        uint32_t n_in;
        uint32_t n_ff;
        uint32_t n_embd;
        uint32_t n_active;
        uint32_t iq3_row_bytes;
        uint32_t iq3_expert_bytes;
        uint32_t down_row_bytes;
        uint32_t down_expert_bytes;
        uint32_t gateup_base;
        uint32_t hidden_base;
        uint32_t down_base;
    } args = {
        n_embd, n_ff, n_embd, n_active,
        (uint32_t)iq3_row_bytes, (uint32_t)iq3_expert_bytes,
        (uint32_t)down_row_bytes, (uint32_t)down_expert_bytes,
        gateup_base, hidden_base, down_base
    };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    if (!cb) return 0;
    const int profile_moe_sync =
        getenv("QW3_METAL_PROFILE_MOE_SYNC") != NULL && g_batch_cb != nil;
    double t_moe_sync = profile_moe_sync ? [NSDate timeIntervalSinceReferenceDate] : 0.0;

    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_moe_iq3_s_pair_batch_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:gate_w offset:(NSUInteger)gate_inner atIndex:1];
    [enc setBuffer:up_w offset:(NSUInteger)up_inner atIndex:2];
    [enc setBuffer:obj.x1 offset:0 atIndex:3];
    [enc setBuffer:obj.scratch offset:0 atIndex:4];
    [enc setBuffer:kgb offset:0 atIndex:5];
    if (ids_buffer) {
        [enc setBuffer:ids_buffer offset:0 atIndex:6];
    } else {
        [enc setBytes:ids length:(NSUInteger)n_active * sizeof(int) atIndex:6];
    }
    [enc setThreadgroupMemoryLength:64 * sizeof(float) atIndex:0];
    NSUInteger threads = 64;
    [enc dispatchThreadgroups:MTLSizeMake(((n_ff + 7u) / 8u) * n_active, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (profile_moe_sync) {
        if (!qw3_metal_synchronize()) return 0;
        fprintf(stderr, "qw3 metal moe profile down_type=%u gateup_swiglu_ms=%.3f\n",
                down_type, ([NSDate timeIntervalSinceReferenceDate] - t_moe_sync) * 1000.0);
        if (!qw3_metal_begin_commands()) return 0;
        cb = qw3_metal_command_buffer(&owned);
        if (!cb) return 0;
        t_moe_sync = [NSDate timeIntervalSinceReferenceDate];
    }

    enc = qw3_metal_compute_encoder(cb);
    const int fuse_down_reduce =
        down_type == 23 && getenv("QW3_METAL_FUSED_DOWN_REDUCE") != NULL;
    const int pair_down_reduce =
        down_type == 23 && !fuse_down_reduce &&
        getenv("QW3_METAL_LEGACY_PAIR_DOWN") == NULL;
    [enc setComputePipelineState:fuse_down_reduce ?
     g_moe_down_iq4_xs_batch_reduce_pipeline :
     pair_down_reduce ? g_moe_down_iq4_xs_pair_pipeline : down_batch_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:down_w offset:(NSUInteger)down_inner atIndex:1];
    [enc setBuffer:obj.scratch offset:0 atIndex:2];
    [enc setBuffer:fuse_down_reduce ? obj.x0 : obj.scratch offset:0 atIndex:3];
    if (ids_buffer) {
        [enc setBuffer:ids_buffer offset:0 atIndex:4];
    } else {
        [enc setBytes:ids length:(NSUInteger)n_active * sizeof(int) atIndex:4];
    }
    if (weights_buffer) {
        [enc setBuffer:weights_buffer offset:0 atIndex:5];
    } else {
        [enc setBytes:weights length:(NSUInteger)n_active * sizeof(float) atIndex:5];
    }
    [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    if (fuse_down_reduce) {
        [enc setThreadgroupMemoryLength:16 * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((n_embd + 1u) / 2u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else if (pair_down_reduce) {
        threads = 64;
        [enc dispatchThreadgroups:MTLSizeMake(((n_embd + 3u) / 4u) * ((n_active + 1u) / 2u), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    } else if (down_type == 23) {
        threads = 64;
        [enc dispatchThreadgroups:MTLSizeMake(((n_embd + 3u) / 4u) * n_active, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    } else {
        threads = 64;
        [enc dispatchThreadgroups:MTLSizeMake(((n_embd + 3u) / 4u) * n_active, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    }
    qw3_metal_end_compute_encoder(cb, enc);
    if (profile_moe_sync) {
        if (!qw3_metal_synchronize()) return 0;
        fprintf(stderr, "qw3 metal moe profile down_type=%u down_ms=%.3f\n",
                down_type, ([NSDate timeIntervalSinceReferenceDate] - t_moe_sync) * 1000.0);
        if (!qw3_metal_begin_commands()) return 0;
        cb = qw3_metal_command_buffer(&owned);
        if (!cb) return 0;
        t_moe_sync = [NSDate timeIntervalSinceReferenceDate];
    }

    if (!fuse_down_reduce) {
        __typeof__(args) reduce_args = args;
        if (pair_down_reduce) reduce_args.n_active = (n_active + 1u) / 2u;
        enc = qw3_metal_compute_encoder(cb);
        [enc setComputePipelineState:g_moe_reduce_batch_pipeline];
        [enc setBytes:&reduce_args length:sizeof(reduce_args) atIndex:0];
        [enc setBuffer:obj.scratch offset:0 atIndex:1];
        [enc setBuffer:obj.x0 offset:0 atIndex:2];
        threads = g_moe_reduce_batch_pipeline.maxTotalThreadsPerThreadgroup;
        if (threads > 256) threads = 256;
        [enc dispatchThreads:MTLSizeMake(n_embd / 4u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        qw3_metal_end_compute_encoder(cb, enc);
        if (profile_moe_sync) {
            if (!qw3_metal_synchronize()) return 0;
            fprintf(stderr, "qw3 metal moe profile down_type=%u reduce_ms=%.3f\n",
                    down_type, ([NSDate timeIntervalSinceReferenceDate] - t_moe_sync) * 1000.0);
            if (!qw3_metal_begin_commands()) return 0;
            cb = qw3_metal_command_buffer(&owned);
            if (!cb) return 0;
        }
    }

    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal session batch sparse MoE command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    return 1;
}

int qw3_metal_session_batch_sparse_moe_topk_from_router_scratch(
    qw3_metal_session *s, uint64_t gate_offset, uint64_t up_offset,
    uint64_t down_offset, uint32_t down_type, uint32_t n_tokens,
    uint32_t n_active, uint32_t n_embd, uint32_t n_ff,
    uint32_t router_offset, uint32_t hidden_offset, uint32_t stride) {
    if (!s || !s->obj || n_tokens == 0 || n_active == 0 || n_active > 8 ||
        n_embd == 0 || n_ff == 0 || (n_embd % 256) != 0 ||
        (n_ff % 256) != 0 || stride == 0 ||
        router_offset > stride || QW3_METAL_N_EXPERT > stride - router_offset ||
        hidden_offset > stride ||
        n_active > (stride - hidden_offset) / n_ff) {
        return 0;
    }
    if (down_type != 23 && down_type != 14) {
        return 0;
    }
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t x_bytes = (uint64_t)n_tokens * n_embd * sizeof(float);
    const uint64_t scratch_bytes = (uint64_t)n_tokens * stride * sizeof(float);
    const int use_mapped_gateup =
        n_tokens >= 32 && getenv("QW3_METAL_MOE_MAP_GATEUP_DISABLE") == NULL;
    const int use_mapped_mpp =
        g_metal4_tensor_api_enabled &&
        getenv("QW3_METAL_MOE_MPP_DISABLE") == NULL;
    const int use_mapped_gateup_pair_auto =
        use_mapped_gateup && use_mapped_mpp &&
        g_moe_iq3_s_prefill_pair_mapped_mpp_pipeline &&
        getenv("QW3_METAL_MOE_MPP_GATEUP_DISABLE") == NULL &&
        getenv("QW3_METAL_MOE_MPP_GATEUP_PAIR_DISABLE") == NULL;
    const int use_mapped_gateup_pair =
        use_mapped_gateup &&
        getenv("QW3_METAL_MOE_MAP_GATEUP_PAIR_DISABLE") == NULL &&
        (getenv("QW3_METAL_MOE_MAP_GATEUP_PAIR") != NULL ||
         use_mapped_gateup_pair_auto);
    const int use_mapped_gateup_mpp =
        use_mapped_gateup && !use_mapped_gateup_pair &&
        use_mapped_mpp && g_moe_iq3_s_prefill_mapped_mpp_pipeline &&
        getenv("QW3_METAL_MOE_MPP_GATEUP_DISABLE") == NULL;
    const int use_mapped_gateup_pair_mpp =
        use_mapped_gateup_pair && use_mapped_mpp &&
        g_moe_iq3_s_prefill_pair_mapped_mpp_pipeline &&
        getenv("QW3_METAL_MOE_MPP_GATEUP_DISABLE") == NULL &&
        getenv("QW3_METAL_MOE_MPP_GATEUP_PAIR_DISABLE") == NULL;
    const int use_mapped_down =
        (down_type == 23 || down_type == 14) && n_tokens >= 32 &&
        getenv("QW3_METAL_MOE_MAP_DOWN_DISABLE") == NULL;
    const int use_mapped_mid_f16 =
        down_type == 23 && use_mapped_gateup && use_mapped_down &&
        !use_mapped_gateup_pair &&
        getenv("QW3_METAL_MOE_MID_F16") != NULL &&
        getenv("QW3_METAL_MOE_MID_F16_DISABLE") == NULL;
    const int use_mapped_mid_f32 =
        down_type == 23 && use_mapped_gateup && use_mapped_down &&
        (!use_mapped_gateup_pair || use_mapped_gateup_pair_mpp) &&
        !use_mapped_mid_f16 &&
        getenv("QW3_METAL_MOE_MID_F32_DISABLE") == NULL;
    const int use_mapped_mid_f32_mpp =
        use_mapped_mid_f32 && use_mapped_mpp &&
        g_moe_down_iq4_xs_prefill_mapped_mid_f32_mpp_pipeline &&
        getenv("QW3_METAL_MOE_MPP_DOWN_DISABLE") == NULL;
    const int use_mapped_mid_f16_mpp =
        use_mapped_mid_f16 && use_mapped_mpp &&
        g_moe_down_iq4_xs_prefill_mapped_f16_mpp_pipeline &&
        getenv("QW3_METAL_MOE_MPP_DOWN_DISABLE") == NULL;
    const int use_mapped_q6_mpp =
        down_type == 14 && use_mapped_down && use_mapped_mpp &&
        g_moe_down_q6_k_prefill_mapped_mpp_pipeline &&
        getenv("QW3_METAL_MOE_MPP_DOWN_DISABLE") == NULL &&
        getenv("QW3_METAL_MOE_Q6_MPP_DISABLE") == NULL;
    const int use_mapped_moe = use_mapped_gateup || use_mapped_down;
    const int use_compact_moe_blocks =
        use_mapped_moe && getenv("QW3_METAL_MOE_BLOCKS_DISABLE") == NULL;
    const int use_mapped_mid_preweighted =
        use_mapped_gateup_pair_mpp && use_mapped_mid_f32_mpp;
    if (!obj.prefillX0 || !obj.prefillX1 || !obj.prefillScratch ||
        obj.prefillX0.length < x_bytes || obj.prefillX1.length < x_bytes ||
        obj.prefillScratch.length < scratch_bytes ||
        !qw3_metal_session_ensure_router_buffers(obj, n_tokens * n_active) ||
        (use_mapped_moe &&
         !qw3_metal_session_ensure_moe_map_buffers(
             obj, n_tokens, n_active, QW3_METAL_N_EXPERT, n_embd, n_ff,
             use_mapped_gateup, use_mapped_down, use_mapped_mid_f16))) {
        return 0;
    }

    if (!qw3_metal_session_batch_router_topk_from_scratch(
            s, n_tokens, router_offset, stride, QW3_METAL_N_EXPERT,
            n_active, NULL, NULL)) {
        return 0;
    }
    if (!qw3_metal_batch_barrier()) return 0;

    const uint64_t iq3_row_bytes = (uint64_t)(n_embd / 256u) * 110ull;
    const uint64_t iq3_expert_bytes = iq3_row_bytes * (uint64_t)n_ff;
    const uint64_t down_row_bytes = down_type == 23 ?
        (uint64_t)(n_ff / 256u) * 136ull :
        (uint64_t)(n_ff / 256u) * 210ull;
    const uint64_t down_expert_bytes = down_row_bytes * (uint64_t)n_embd;
    const uint64_t gate_tensor_bytes = iq3_expert_bytes * 256ull;
    const uint64_t up_tensor_bytes = iq3_expert_bytes * 256ull;
    const uint64_t down_tensor_bytes = down_expert_bytes * 256ull;
    uint64_t gate_inner = 0, up_inner = 0, down_inner = 0;
    id<MTLBuffer> gate_w =
        qw3_metal_model_view_for(gate_offset, gate_tensor_bytes, &gate_inner);
    id<MTLBuffer> up_w =
        qw3_metal_model_view_for(up_offset, up_tensor_bytes, &up_inner);
    id<MTLBuffer> down_w =
        qw3_metal_model_view_for(down_offset, down_tensor_bytes, &down_inner);
    if (!gate_w) {
        gate_w = qw3_metal_model_temp_buffer_for(
            gate_offset, gate_tensor_bytes, &gate_inner);
    }
    if (!up_w) {
        up_w = qw3_metal_model_temp_buffer_for(
            up_offset, up_tensor_bytes, &up_inner);
    }
    if (!down_w) {
        down_w = qw3_metal_model_temp_buffer_for(
            down_offset, down_tensor_bytes, &down_inner);
    }
    id<MTLBuffer> kgb = qw3_metal_iq3s_expanded_kgrid_buffer();
    if (!gate_w || !up_w || !down_w || !kgb) return 0;

    struct {
        uint32_t n_in;
        uint32_t n_ff;
        uint32_t n_embd;
        uint32_t n_tokens;
        uint32_t n_active;
        uint32_t iq3_row_bytes;
        uint32_t iq3_expert_bytes;
        uint32_t down_row_bytes;
        uint32_t down_expert_bytes;
        uint32_t stride;
        uint32_t hidden_offset;
        uint32_t compact_blocks;
        uint32_t mid_preweighted;
    } args = {
        n_embd, n_ff, n_embd, n_tokens, n_active,
        (uint32_t)iq3_row_bytes, (uint32_t)iq3_expert_bytes,
        (uint32_t)down_row_bytes, (uint32_t)down_expert_bytes,
        stride, hidden_offset, (uint32_t)use_compact_moe_blocks,
        (uint32_t)use_mapped_mid_preweighted
    };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    if (!cb) return 0;
    const int profile_prefill_moe =
        getenv("QW3_METAL_PROFILE_PREFILL_MOE_SYNC") != NULL;
    const int profile_prefill_moe_batched = g_batch_cb != nil;
    const int profile_prefill_moe_concurrent = g_batch_concurrent;
    double profile_prefill_moe_t0 =
        profile_prefill_moe ? [NSDate timeIntervalSinceReferenceDate] : 0.0;
#define QW3_PROFILE_PREFILL_MOE_STAGE(stage_name) do {                              \
        if (profile_prefill_moe) {                                                  \
            if (profile_prefill_moe_batched) {                                      \
                if (!qw3_metal_synchronize()) return 0;                             \
            } else if (!qw3_metal_finish_command_buffer(cb, owned,                  \
                                                        "prefill MoE profile")) {   \
                return 0;                                                           \
            }                                                                       \
            const double profile_prefill_moe_t1 = [NSDate timeIntervalSinceReferenceDate]; \
            fprintf(stderr,                                                         \
                    "qw3 metal prefill moe stage tokens=%u active=%u down_type=%u " \
                    "mapped=%u/%u pair=%u gate_mpp=%u mid=%s compact=%u "          \
                    "prew=%u stage=%s ms=%.3f\n",                                 \
                    n_tokens, n_active, down_type,                                  \
                    (uint32_t)use_mapped_gateup, (uint32_t)use_mapped_down,         \
                    (uint32_t)use_mapped_gateup_pair,                               \
                    (uint32_t)(use_mapped_gateup_mpp || use_mapped_gateup_pair_mpp), \
                    use_mapped_mid_f32_mpp ? "f32c_mpp" :                           \
                    use_mapped_mid_f16_mpp ? "f16_mpp" :                            \
                    use_mapped_mid_f16 ? "f16" :                                    \
                    (use_mapped_mid_f32 ? "f32c" : "f32"),                         \
                    (uint32_t)use_compact_moe_blocks,                               \
                    (uint32_t)use_mapped_mid_preweighted,                           \
                    (stage_name),                                                   \
                    (profile_prefill_moe_t1 - profile_prefill_moe_t0) * 1000.0);    \
            if (profile_prefill_moe_batched &&                                      \
                !(profile_prefill_moe_concurrent ?                                  \
                  qw3_metal_begin_commands_concurrent() :                           \
                  qw3_metal_begin_commands())) return 0;                            \
            cb = qw3_metal_command_buffer(&owned);                                  \
            if (!cb) return 0;                                                      \
            profile_prefill_moe_t0 = [NSDate timeIntervalSinceReferenceDate];        \
        }                                                                           \
    } while (0)
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    if (use_mapped_moe) {
        struct {
            uint32_t n_tokens;
            uint32_t n_active;
            uint32_t n_expert;
            uint32_t pair_capacity;
            uint32_t n_ff;
            uint32_t n_embd;
        } map_args = {
            n_tokens, n_active, QW3_METAL_N_EXPERT, n_tokens, n_ff, n_embd
        };
        [enc setComputePipelineState:g_moe_topk_expert_map_pipeline];
        [enc setBytes:&map_args length:sizeof(map_args) atIndex:0];
        [enc setBuffer:obj.routerIds offset:0 atIndex:1];
        [enc setBuffer:obj.moeExpertCounts offset:0 atIndex:2];
        [enc setBuffer:obj.moePairIds offset:0 atIndex:3];
        [enc setBuffer:obj.moeBlockCount offset:0 atIndex:4];
        [enc setBuffer:obj.moeBlockIds offset:0 atIndex:5];
        [enc setBuffer:obj.moeBlockDispatchFF offset:0 atIndex:6];
        [enc setBuffer:obj.moeBlockDispatchEmbd offset:0 atIndex:7];
        [enc dispatchThreads:MTLSizeMake(QW3_METAL_N_EXPERT, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(QW3_METAL_N_EXPERT, 1, 1)];
        if (use_compact_moe_blocks) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        qw3_metal_end_compute_encoder(cb, enc);
        if (!qw3_metal_batch_barrier()) return 0;
        QW3_PROFILE_PREFILL_MOE_STAGE("map");
        enc = qw3_metal_compute_encoder(cb);
    }
    if (use_mapped_gateup_pair) {
        [enc setComputePipelineState:use_mapped_gateup_pair_mpp ?
         g_moe_iq3_s_prefill_pair_mapped_mpp_pipeline :
         g_moe_iq3_s_prefill_pair_mapped_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:gate_w offset:(NSUInteger)gate_inner atIndex:1];
        [enc setBuffer:up_w offset:(NSUInteger)up_inner atIndex:2];
        [enc setBuffer:obj.prefillX1 offset:0 atIndex:3];
        [enc setBuffer:use_mapped_gateup_pair_mpp ? obj.prefillMoeGate :
         obj.prefillScratch offset:0 atIndex:4];
        [enc setBuffer:kgb offset:0 atIndex:5];
        [enc setBuffer:obj.moeExpertCounts offset:0 atIndex:6];
        [enc setBuffer:obj.moePairIds offset:0 atIndex:7];
        [enc setBuffer:obj.moeBlockIds offset:0 atIndex:8];
        if (use_mapped_gateup_pair_mpp) {
            [enc setBuffer:obj.routerWeights offset:0 atIndex:9];
        }
        [enc setThreadgroupMemoryLength:16384u atIndex:0];
        if (use_compact_moe_blocks) {
            [enc dispatchThreadgroupsWithIndirectBuffer:obj.moeBlockDispatchFF
                                   indirectBufferOffset:0
                                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc dispatchThreadgroups:MTLSizeMake((n_tokens + 31u) / 32u,
                                                  (n_ff + 63u) / 64u,
                                                  QW3_METAL_N_EXPERT)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        qw3_metal_end_compute_encoder(cb, enc);
        if (!qw3_metal_batch_barrier()) return 0;
        QW3_PROFILE_PREFILL_MOE_STAGE(use_mapped_gateup_pair_mpp ?
                                      "gate_up_pair_mpp" :
                                      "gate_up_pair");
    } else if (use_mapped_gateup) {
        [enc setComputePipelineState:use_mapped_gateup_mpp ?
         g_moe_iq3_s_prefill_mapped_mpp_pipeline :
         g_moe_iq3_s_prefill_mapped_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:gate_w offset:(NSUInteger)gate_inner atIndex:1];
        [enc setBuffer:obj.prefillX1 offset:0 atIndex:2];
        [enc setBuffer:obj.prefillMoeGate offset:0 atIndex:3];
        [enc setBuffer:kgb offset:0 atIndex:4];
        [enc setBuffer:obj.moeExpertCounts offset:0 atIndex:5];
        [enc setBuffer:obj.moePairIds offset:0 atIndex:6];
        [enc setBuffer:obj.moeBlockIds offset:0 atIndex:7];
        [enc setThreadgroupMemoryLength:8192u atIndex:0];
        if (use_compact_moe_blocks) {
            [enc dispatchThreadgroupsWithIndirectBuffer:obj.moeBlockDispatchFF
                                   indirectBufferOffset:0
                                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc dispatchThreadgroups:MTLSizeMake((n_tokens + 31u) / 32u,
                                                  (n_ff + 63u) / 64u,
                                                  QW3_METAL_N_EXPERT)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        qw3_metal_end_compute_encoder(cb, enc);
        QW3_PROFILE_PREFILL_MOE_STAGE(use_mapped_gateup_mpp ? "gate_mpp" : "gate");

        enc = qw3_metal_compute_encoder(cb);
        [enc setComputePipelineState:use_mapped_gateup_mpp ?
         g_moe_iq3_s_prefill_mapped_mpp_pipeline :
         g_moe_iq3_s_prefill_mapped_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:up_w offset:(NSUInteger)up_inner atIndex:1];
        [enc setBuffer:obj.prefillX1 offset:0 atIndex:2];
        [enc setBuffer:obj.prefillMoeUp offset:0 atIndex:3];
        [enc setBuffer:kgb offset:0 atIndex:4];
        [enc setBuffer:obj.moeExpertCounts offset:0 atIndex:5];
        [enc setBuffer:obj.moePairIds offset:0 atIndex:6];
        [enc setBuffer:obj.moeBlockIds offset:0 atIndex:7];
        [enc setThreadgroupMemoryLength:8192u atIndex:0];
        if (use_compact_moe_blocks) {
            [enc dispatchThreadgroupsWithIndirectBuffer:obj.moeBlockDispatchFF
                                   indirectBufferOffset:0
                                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc dispatchThreadgroups:MTLSizeMake((n_tokens + 31u) / 32u,
                                                  (n_ff + 63u) / 64u,
                                                  QW3_METAL_N_EXPERT)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        qw3_metal_end_compute_encoder(cb, enc);

        if (!qw3_metal_batch_barrier()) return 0;
        QW3_PROFILE_PREFILL_MOE_STAGE(use_mapped_gateup_mpp ? "up_mpp" : "up");

        enc = qw3_metal_compute_encoder(cb);
        [enc setComputePipelineState:use_mapped_mid_f16 ?
         g_moe_swiglu_slots_to_hidden_f16_pipeline :
         use_mapped_mid_f32 ?
         g_moe_swiglu_slots_to_mid_f32_pipeline :
         g_moe_swiglu_slots_to_hidden_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:obj.prefillMoeGate offset:0 atIndex:1];
        [enc setBuffer:obj.prefillMoeUp offset:0 atIndex:2];
        [enc setBuffer:use_mapped_mid_f16 ? obj.prefillMoeMidF16 :
         use_mapped_mid_f32 ? obj.prefillMoeGate : obj.prefillScratch
               offset:0 atIndex:3];
        NSUInteger threads = (use_mapped_mid_f16 ?
                              g_moe_swiglu_slots_to_hidden_f16_pipeline :
                              use_mapped_mid_f32 ?
                              g_moe_swiglu_slots_to_mid_f32_pipeline :
                              g_moe_swiglu_slots_to_hidden_pipeline).maxTotalThreadsPerThreadgroup;
        if (threads > 256) threads = 256;
        if (threads < 32) threads = 32;
        [enc dispatchThreads:MTLSizeMake(n_tokens * n_active * n_ff, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        qw3_metal_end_compute_encoder(cb, enc);
        if (!qw3_metal_batch_barrier()) return 0;
        QW3_PROFILE_PREFILL_MOE_STAGE("activation");
    } else {
        [enc setComputePipelineState:g_moe_iq3_s_prefill_batch_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:gate_w offset:(NSUInteger)gate_inner atIndex:1];
        [enc setBuffer:up_w offset:(NSUInteger)up_inner atIndex:2];
        [enc setBuffer:obj.prefillX1 offset:0 atIndex:3];
        [enc setBuffer:obj.prefillScratch offset:0 atIndex:4];
        [enc setBuffer:kgb offset:0 atIndex:5];
        [enc setBuffer:obj.routerIds offset:0 atIndex:6];
        [enc setThreadgroupMemoryLength:64 * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(((n_ff + 7u) / 8u) *
                                              n_active * n_tokens, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        qw3_metal_end_compute_encoder(cb, enc);
        if (!qw3_metal_batch_barrier()) return 0;
        QW3_PROFILE_PREFILL_MOE_STAGE("gate_up_legacy");
    }

    if (use_mapped_down) {
        enc = qw3_metal_compute_encoder(cb);
        [enc setComputePipelineState:down_type == 14 ?
         (use_mapped_q6_mpp ?
          g_moe_down_q6_k_prefill_mapped_mpp_pipeline :
          g_moe_down_q6_k_prefill_mapped_pipeline) :
         use_mapped_mid_f32_mpp ?
         g_moe_down_iq4_xs_prefill_mapped_mid_f32_mpp_pipeline :
         use_mapped_mid_f16_mpp ?
         g_moe_down_iq4_xs_prefill_mapped_f16_mpp_pipeline :
         use_mapped_mid_f16 ?
         g_moe_down_iq4_xs_prefill_mapped_f16_pipeline :
         use_mapped_mid_f32 ?
         g_moe_down_iq4_xs_prefill_mapped_mid_f32_pipeline :
         g_moe_down_iq4_xs_prefill_mapped_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:down_w offset:(NSUInteger)down_inner atIndex:1];
        [enc setBuffer:use_mapped_mid_f16 ? obj.prefillMoeMidF16 :
         use_mapped_mid_f32 ? obj.prefillMoeGate : obj.prefillScratch
               offset:0 atIndex:2];
        [enc setBuffer:obj.prefillMoeDown offset:0 atIndex:3];
        [enc setBuffer:obj.moeExpertCounts offset:0 atIndex:4];
        [enc setBuffer:obj.moePairIds offset:0 atIndex:5];
        [enc setBuffer:obj.routerWeights offset:0 atIndex:6];
        [enc setBuffer:obj.moeBlockIds offset:0 atIndex:7];
        [enc setThreadgroupMemoryLength:8192u atIndex:0];
        if (use_compact_moe_blocks) {
            [enc dispatchThreadgroupsWithIndirectBuffer:obj.moeBlockDispatchEmbd
                                   indirectBufferOffset:0
                                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc dispatchThreadgroups:MTLSizeMake((n_tokens + 31u) / 32u,
                                                  (n_embd + 63u) / 64u,
                                                  QW3_METAL_N_EXPERT)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        qw3_metal_end_compute_encoder(cb, enc);

        if (!qw3_metal_batch_barrier()) return 0;
        QW3_PROFILE_PREFILL_MOE_STAGE((use_mapped_mid_f32_mpp ||
                                       use_mapped_mid_f16_mpp ||
                                       use_mapped_q6_mpp) ? "down_mpp" : "down");

        struct {
            uint32_t n_tokens;
            uint32_t n_active;
            uint32_t n_embd;
        } reduce_args = { n_tokens, n_active, n_embd };
        enc = qw3_metal_compute_encoder(cb);
        [enc setComputePipelineState:g_moe_down_prefill_reduce_slots_pipeline];
        [enc setBytes:&reduce_args length:sizeof(reduce_args) atIndex:0];
        [enc setBuffer:obj.prefillMoeDown offset:0 atIndex:1];
        [enc setBuffer:obj.routerWeights offset:0 atIndex:2];
        [enc setBuffer:obj.prefillX0 offset:0 atIndex:3];
        NSUInteger threads = g_moe_down_prefill_reduce_slots_pipeline.maxTotalThreadsPerThreadgroup;
        if (threads > 256) threads = 256;
        if (threads < 32) threads = 32;
        [enc dispatchThreads:MTLSizeMake(n_tokens * n_embd, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        qw3_metal_end_compute_encoder(cb, enc);
        if (!qw3_metal_batch_barrier()) return 0;
        QW3_PROFILE_PREFILL_MOE_STAGE("reduce");
    } else {
        enc = qw3_metal_compute_encoder(cb);
        [enc setComputePipelineState:down_type == 23 ?
         g_moe_down_iq4_xs_prefill_reduce_pipeline :
         g_moe_down_q6_k_prefill_reduce_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:down_w offset:(NSUInteger)down_inner atIndex:1];
        [enc setBuffer:obj.prefillScratch offset:0 atIndex:2];
        [enc setBuffer:obj.prefillX0 offset:0 atIndex:3];
        [enc setBuffer:obj.routerIds offset:0 atIndex:4];
        [enc setBuffer:obj.routerWeights offset:0 atIndex:5];
        [enc setThreadgroupMemoryLength:16 * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(((n_embd + 1u) / 2u) * n_tokens,
                                              1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        qw3_metal_end_compute_encoder(cb, enc);
        if (!qw3_metal_batch_barrier()) return 0;
        QW3_PROFILE_PREFILL_MOE_STAGE("down_reduce_legacy");
    }

    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal batch sparse MoE prefill command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
#undef QW3_PROFILE_PREFILL_MOE_STAGE
    return 1;
}

int qw3_metal_session_sparse_moe_topk(qw3_metal_session *s,
                                      uint64_t gate_offset,
                                      uint64_t up_offset,
                                      uint64_t down_offset,
                                      uint32_t down_type,
                                      const int *ids,
                                      const float *weights,
                                      uint32_t n_active,
                                      uint32_t n_embd,
                                      uint32_t n_ff) {
    if (!s || !s->obj || !ids || !weights || n_active == 0 ||
        n_embd == 0 || n_ff == 0 || (n_embd % 256) != 0 ||
        (n_ff % 256) != 0) {
        return 0;
    }
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;
    if (getenv("QW3_METAL_BATCH_MOE") != NULL &&
        getenv("QW3_METAL_LEGACY_MOE") == NULL) {
        int ok = qw3_metal_session_sparse_moe_topk_batch(
            s, gate_offset, up_offset, down_offset, down_type,
            ids, weights, nil, nil, n_active, n_embd, n_ff);
        if (ok) return 1;
        if (getenv("QW3_METAL_REQUIRE_BATCH_MOE") != NULL) return 0;
    }

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t embd_bytes = (uint64_t)n_embd * sizeof(float);
    const uint64_t ff_bytes = (uint64_t)n_ff * sizeof(float);
    if (!obj.x0 || !obj.x1 || !obj.scratch || !obj.inner ||
        obj.x0.length < embd_bytes || obj.x1.length < embd_bytes ||
        obj.inner.length < ff_bytes || obj.scratch.length < 2ull * ff_bytes ||
        obj.scratch.length < embd_bytes) {
        return 0;
    }

    id<MTLBuffer> kgb = qw3_metal_iq3s_kgrid_buffer();
    if (!kgb) return 0;

    const uint64_t iq3_row_bytes = (uint64_t)(n_embd / 256) * 110ull;
    const uint64_t iq3_expert_bytes = iq3_row_bytes * (uint64_t)n_ff;
    const uint64_t iq4_row_bytes = (uint64_t)(n_ff / 256) * 136ull;
    const uint64_t q6_row_bytes = (uint64_t)(n_ff / 256) * 210ull;
    const uint64_t down_row_bytes = down_type == 23 ? iq4_row_bytes :
                                    down_type == 14 ? q6_row_bytes : 0;
    id<MTLComputePipelineState> down_pipeline =
        down_type == 23 ? g_matvec_iq4_xs_pipeline :
        down_type == 14 ? g_matvec_q6_k_pipeline : nil;
    id<MTLComputePipelineState> down_add_pipeline =
        down_type == 23 ? g_matvec_iq4_xs_add_x0_pipeline :
        down_type == 14 ? g_matvec_q6_k_add_x0_pipeline : nil;
    if (!down_row_bytes || !down_pipeline || !down_add_pipeline) return 0;
    const uint64_t down_expert_bytes = down_row_bytes * (uint64_t)n_embd;

    struct {
        uint32_t n_in;
        uint32_t n_out;
        uint32_t row_bytes;
    } iq3_args = { n_embd, n_ff, (uint32_t)iq3_row_bytes };
    struct {
        uint32_t n_in;
        uint32_t n_out;
        uint32_t row_bytes;
    } down_args = { n_ff, n_embd, (uint32_t)down_row_bytes };
    struct {
        uint32_t n;
        uint32_t a_offset;
        uint32_t b_offset;
    } silu_args = { n_ff, 0, n_ff };
    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    if (!cb) return 0;
    for (uint32_t kk = 0; kk < n_active; kk++) {
        const uint32_t expert = (uint32_t)ids[kk];
        const uint64_t gate_expert_offset = gate_offset + (uint64_t)expert * iq3_expert_bytes;
        const uint64_t up_expert_offset = up_offset + (uint64_t)expert * iq3_expert_bytes;
        const uint64_t down_expert_offset = down_offset + (uint64_t)expert * down_expert_bytes;
        uint64_t gate_inner = 0, up_inner = 0, down_inner = 0;
        id<MTLBuffer> gate_w = qw3_metal_model_view_for(gate_expert_offset,
                                                        iq3_expert_bytes,
                                                        &gate_inner);
        id<MTLBuffer> up_w = qw3_metal_model_view_for(up_expert_offset,
                                                      iq3_expert_bytes,
                                                      &up_inner);
        id<MTLBuffer> down_w = qw3_metal_model_view_for(down_expert_offset,
                                                        down_expert_bytes,
                                                        &down_inner);
        if (!gate_w || !up_w || !down_w) return 0;

        id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
        [enc setComputePipelineState:g_matvec_iq3_s_pair_pipeline];
        [enc setBytes:&iq3_args length:sizeof(iq3_args) atIndex:0];
        [enc setBuffer:gate_w offset:(NSUInteger)gate_inner atIndex:1];
        [enc setBuffer:up_w offset:(NSUInteger)up_inner atIndex:2];
        [enc setBuffer:obj.x1 offset:0 atIndex:3];
        [enc setBuffer:obj.scratch offset:0 atIndex:4];
        [enc setBuffer:kgb offset:0 atIndex:5];
        [enc setThreadgroupMemoryLength:64 * sizeof(float) atIndex:0];
        NSUInteger threads = 64;
        [enc dispatchThreadgroups:MTLSizeMake((n_ff + 7u) / 8u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        qw3_metal_end_compute_encoder(cb, enc);

        enc = qw3_metal_compute_encoder(cb);
        [enc setComputePipelineState:g_silu_mul_offsets_pipeline];
        [enc setBytes:&silu_args length:sizeof(silu_args) atIndex:0];
        [enc setBuffer:obj.scratch offset:0 atIndex:1];
        [enc setBuffer:obj.inner offset:0 atIndex:2];
        threads = g_silu_mul_offsets_pipeline.maxTotalThreadsPerThreadgroup;
        if (threads > 256) threads = 256;
        [enc dispatchThreads:MTLSizeMake(n_ff, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        qw3_metal_end_compute_encoder(cb, enc);

        float scale = weights[kk];
        enc = qw3_metal_compute_encoder(cb);
        [enc setComputePipelineState:down_add_pipeline];
        [enc setBytes:&down_args length:sizeof(down_args) atIndex:0];
        [enc setBytes:&scale length:sizeof(scale) atIndex:1];
        [enc setBuffer:down_w offset:(NSUInteger)down_inner atIndex:2];
        [enc setBuffer:obj.inner offset:0 atIndex:3];
        [enc setBuffer:obj.x0 offset:0 atIndex:4];
        [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
        if (down_type == 23) {
            threads = 64;
            [enc dispatchThreadgroups:MTLSizeMake((n_embd + 3u) / 4u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        } else {
            threads = down_add_pipeline.maxTotalThreadsPerThreadgroup;
            if (threads > 256) threads = 256;
            if (threads < 32) threads = 32;
            [enc dispatchThreadgroups:MTLSizeMake(n_embd, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        }
        qw3_metal_end_compute_encoder(cb, enc);
    }
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal session sparse MoE top-k command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    return 1;
}

int qw3_metal_session_sparse_moe_topk_from_router_scratch(qw3_metal_session *s,
                                                          uint64_t gate_offset,
                                                          uint64_t up_offset,
                                                          uint64_t down_offset,
                                                          uint32_t down_type,
                                                          uint32_t n_active,
                                                          uint32_t n_embd,
                                                          uint32_t n_ff) {
    if (!s || !s->obj || n_active == 0 || n_active > 8 ||
        n_embd == 0 || n_ff == 0 || (n_embd % 256) != 0 ||
        (n_ff % 256) != 0) {
        fprintf(stderr, "qw3: Metal dynamic sparse MoE invalid args\n");
        return 0;
    }
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t embd_bytes = (uint64_t)n_embd * sizeof(float);
    const uint64_t ff_bytes = (uint64_t)n_ff * sizeof(float);
    if (!obj.x0 || !obj.x1 || !obj.scratch || !obj.inner ||
        !obj.routerIds || !obj.routerWeights ||
        obj.x0.length < embd_bytes || obj.x1.length < embd_bytes ||
        obj.inner.length < ff_bytes || obj.scratch.length < 2ull * ff_bytes ||
        obj.scratch.length < embd_bytes ||
        obj.routerIds.length < 8ull * sizeof(int32_t) ||
        obj.routerWeights.length < 8ull * sizeof(float)) {
        fprintf(stderr, "qw3: Metal dynamic sparse MoE session buffers too small\n");
        return 0;
    }

    id<MTLBuffer> kgb = qw3_metal_iq3s_kgrid_buffer();
    if (!kgb) {
        fprintf(stderr, "qw3: Metal dynamic sparse MoE kgrid allocation failed\n");
        return 0;
    }

    const uint64_t iq3_row_bytes = (uint64_t)(n_embd / 256) * 110ull;
    const uint64_t iq3_expert_bytes = iq3_row_bytes * (uint64_t)n_ff;
    const uint64_t iq4_row_bytes = (uint64_t)(n_ff / 256) * 136ull;
    const uint64_t q6_row_bytes = (uint64_t)(n_ff / 256) * 210ull;
    const uint64_t down_row_bytes = down_type == 23 ? iq4_row_bytes :
                                    down_type == 14 ? q6_row_bytes : 0;
    id<MTLComputePipelineState> down_pipeline =
        down_type == 23 ? g_matvec_iq4_xs_expert_slot_pipeline :
        down_type == 14 ? g_matvec_q6_k_expert_slot_pipeline : nil;
    if (!down_row_bytes || !down_pipeline) {
        fprintf(stderr, "qw3: Metal dynamic sparse MoE unsupported down type %u\n", down_type);
        return 0;
    }
    const uint64_t down_expert_bytes = down_row_bytes * (uint64_t)n_embd;

    const uint64_t gate_tensor_bytes = iq3_expert_bytes * 256ull;
    const uint64_t up_tensor_bytes = iq3_expert_bytes * 256ull;
    const uint64_t down_tensor_bytes = down_expert_bytes * 256ull;
    uint64_t gate_inner = 0, up_inner = 0, down_inner = 0;
    id<MTLBuffer> gate_w = qw3_metal_model_view_for(
        gate_offset, gate_tensor_bytes, &gate_inner);
    id<MTLBuffer> up_w = qw3_metal_model_view_for(
        up_offset, up_tensor_bytes, &up_inner);
    id<MTLBuffer> down_w = qw3_metal_model_view_for(
        down_offset, down_tensor_bytes, &down_inner);
    if (!gate_w) {
        gate_w = qw3_metal_model_temp_buffer_for(
            gate_offset, gate_tensor_bytes, &gate_inner);
    }
    if (!up_w) {
        up_w = qw3_metal_model_temp_buffer_for(
            up_offset, up_tensor_bytes, &up_inner);
    }
    if (!down_w) {
        down_w = qw3_metal_model_temp_buffer_for(
            down_offset, down_tensor_bytes, &down_inner);
    }
    if (!gate_w || !up_w || !down_w) {
        fprintf(stderr,
                "qw3: Metal dynamic sparse MoE tensor view failed gate=%p up=%p down=%p sizes=%llu/%llu\n",
                gate_w, up_w, down_w,
                (unsigned long long)gate_tensor_bytes,
                (unsigned long long)down_tensor_bytes);
        return 0;
    }

    struct {
        uint32_t n_in;
        uint32_t n_out;
        uint32_t row_bytes;
        uint32_t expert_bytes;
        uint32_t slot;
    } iq3_args = { n_embd, n_ff, (uint32_t)iq3_row_bytes,
                   (uint32_t)iq3_expert_bytes, 0 };
    struct {
        uint32_t n_in;
        uint32_t n_out;
        uint32_t row_bytes;
        uint32_t expert_bytes;
        uint32_t slot;
    } down_args = { n_ff, n_embd, (uint32_t)down_row_bytes,
                    (uint32_t)down_expert_bytes, 0 };
    struct {
        uint32_t n;
        uint32_t a_offset;
        uint32_t b_offset;
    } silu_args = { n_ff, 0, n_ff };
    struct {
        uint32_t n;
        uint32_t a_offset;
        uint32_t b_offset;
    } add_args = { n_embd, 0, 0 };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    if (!cb) return 0;

    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_router_top8_pipeline];
    [enc setBuffer:obj.scratch offset:0 atIndex:0];
    [enc setBuffer:obj.routerIds offset:0 atIndex:1];
    [enc setBuffer:obj.routerWeights offset:0 atIndex:2];
    [enc dispatchThreads:MTLSizeMake(256, 1, 1)
    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);

    if (g_batch_cb && getenv("QW3_METAL_DYNAMIC_LEGACY_MOE") == NULL &&
        getenv("QW3_METAL_NO_BATCH_MOE") == NULL) {
        int ok = qw3_metal_session_sparse_moe_topk_batch(
            s, gate_offset, up_offset, down_offset, down_type,
            NULL, NULL, obj.routerIds, obj.routerWeights,
            n_active, n_embd, n_ff);
        if (ok) return 1;
        if (getenv("QW3_METAL_REQUIRE_BATCH_MOE") != NULL) return 0;
    }

    for (uint32_t kk = 0; kk < n_active; kk++) {
        iq3_args.slot = kk;
        down_args.slot = kk;

        enc = qw3_metal_compute_encoder(cb);
        [enc setComputePipelineState:g_matvec_iq3_s_expert_slot_pair_pipeline];
        [enc setBytes:&iq3_args length:sizeof(iq3_args) atIndex:0];
        [enc setBuffer:gate_w offset:(NSUInteger)gate_inner atIndex:1];
        [enc setBuffer:up_w offset:(NSUInteger)up_inner atIndex:2];
        [enc setBuffer:obj.x1 offset:0 atIndex:3];
        [enc setBuffer:obj.scratch offset:0 atIndex:4];
        [enc setBuffer:kgb offset:0 atIndex:5];
        [enc setBuffer:obj.routerIds offset:0 atIndex:6];
        [enc setThreadgroupMemoryLength:64 * sizeof(float) atIndex:0];
        NSUInteger threads = 64;
        [enc dispatchThreadgroups:MTLSizeMake((n_ff + 7u) / 8u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        qw3_metal_end_compute_encoder(cb, enc);

        enc = qw3_metal_compute_encoder(cb);
        [enc setComputePipelineState:g_silu_mul_offsets_pipeline];
        [enc setBytes:&silu_args length:sizeof(silu_args) atIndex:0];
        [enc setBuffer:obj.scratch offset:0 atIndex:1];
        [enc setBuffer:obj.inner offset:0 atIndex:2];
        threads = g_silu_mul_offsets_pipeline.maxTotalThreadsPerThreadgroup;
        if (threads > 256) threads = 256;
        [enc dispatchThreads:MTLSizeMake(n_ff, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        qw3_metal_end_compute_encoder(cb, enc);

        if (down_type == 23) {
            enc = qw3_metal_compute_encoder(cb);
            [enc setComputePipelineState:down_pipeline];
            [enc setBytes:&down_args length:sizeof(down_args) atIndex:0];
            [enc setBuffer:down_w offset:(NSUInteger)down_inner atIndex:1];
            [enc setBuffer:obj.inner offset:0 atIndex:2];
            [enc setBuffer:obj.x0 offset:0 atIndex:3];
            [enc setBuffer:obj.routerIds offset:0 atIndex:4];
            [enc setBuffer:obj.routerWeights offset:0 atIndex:5];
            [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
            threads = 64;
            [enc dispatchThreadgroups:MTLSizeMake((n_embd + 3u) / 4u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
            qw3_metal_end_compute_encoder(cb, enc);
        } else {
            enc = qw3_metal_compute_encoder(cb);
            [enc setComputePipelineState:down_pipeline];
            [enc setBytes:&down_args length:sizeof(down_args) atIndex:0];
            [enc setBuffer:down_w offset:(NSUInteger)down_inner atIndex:1];
            [enc setBuffer:obj.inner offset:0 atIndex:2];
            [enc setBuffer:obj.scratch offset:0 atIndex:3];
            [enc setBuffer:obj.routerIds offset:0 atIndex:4];
            [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
            threads = down_pipeline.maxTotalThreadsPerThreadgroup;
            if (threads > 256) threads = 256;
            if (threads < 32) threads = 32;
            [enc dispatchThreadgroups:MTLSizeMake(n_embd, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
            qw3_metal_end_compute_encoder(cb, enc);

            enc = qw3_metal_compute_encoder(cb);
            [enc setComputePipelineState:g_scale_scratch_add_x0_slot_pipeline];
            [enc setBytes:&add_args length:sizeof(add_args) atIndex:0];
            [enc setBytes:&kk length:sizeof(kk) atIndex:1];
            [enc setBuffer:obj.x0 offset:0 atIndex:2];
            [enc setBuffer:obj.scratch offset:0 atIndex:3];
            [enc setBuffer:obj.routerWeights offset:0 atIndex:4];
            threads = g_scale_scratch_add_x0_slot_pipeline.maxTotalThreadsPerThreadgroup;
            if (threads > 256) threads = 256;
            [enc dispatchThreads:MTLSizeMake(n_embd, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
            qw3_metal_end_compute_encoder(cb, enc);
        }
    }
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal session dynamic sparse MoE command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    return 1;
}

int qw3_metal_session_matvec_q8_0_x1_to_logits(qw3_metal_session *s,
                                               uint64_t tensor_offset,
                                               uint32_t n_in,
                                               uint32_t n_out,
                                               float *out) {
    if (!s || !s->obj || n_in == 0 || n_out == 0 || (n_in % 32) != 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t x_bytes = (uint64_t)n_in * sizeof(float);
    const uint64_t out_bytes = (uint64_t)n_out * sizeof(float);
    if (!obj.x1 || !obj.logits || obj.x1.length < x_bytes ||
        obj.logits.length < out_bytes) {
        return 0;
    }
    obj.argmaxCached = NO;

    const uint64_t row_bytes = (uint64_t)(n_in / 32) * 34ull;
    const uint64_t tensor_bytes = row_bytes * (uint64_t)n_out;
    uint64_t inner = 0;
    id<MTLBuffer> wb = qw3_metal_model_view_for(tensor_offset, tensor_bytes, &inner);
    if (!wb) {
        fprintf(stderr, "qw3: Metal session q8_0 logits matvec tensor is outside mapped model views\n");
        return 0;
    }

    struct {
        uint32_t n_in;
        uint32_t n_out;
        uint32_t row_bytes;
    } args = { n_in, n_out, (uint32_t)row_bytes };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_matvec_q8_0_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wb offset:(NSUInteger)inner atIndex:1];
    [enc setBuffer:obj.x1 offset:0 atIndex:2];
    [enc setBuffer:obj.logits offset:0 atIndex:3];
    [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    NSUInteger threads = g_matvec_q8_0_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    if (threads < 32) threads = 32;
    [enc dispatchThreadgroups:MTLSizeMake(n_out, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);

    id<MTLBuffer> readback = nil;
    if (out) {
        readback = [g_device newBufferWithLength:(NSUInteger)out_bytes
                                         options:MTLResourceStorageModeShared];
        if (!readback) return 0;
        qw3_metal_close_batch_encoder();
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:obj.logits sourceOffset:0
                    toBuffer:readback destinationOffset:0
                        size:(NSUInteger)out_bytes];
        [blit endEncoding];
    }

    if (out && !owned) {
        /* A CPU output must be ready even inside a caller-owned command batch. */
        if (!qw3_metal_synchronize()) return 0;
    } else if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) {
        return 0;
    }
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal session q8_0 logits matvec command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    if (out) memcpy(out, readback.contents, (size_t)out_bytes);
    return 1;
}

int qw3_metal_session_matvec_q6_k_x1_to_logits(qw3_metal_session *s,
                                               uint64_t tensor_offset,
                                               uint32_t n_in,
                                               uint32_t n_out,
                                               float *out) {
    if (!s || !s->obj || n_in == 0 || n_out == 0 || (n_in % 256) != 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t x_bytes = (uint64_t)n_in * sizeof(float);
    const uint64_t out_bytes = (uint64_t)n_out * sizeof(float);
    if (!obj.x1 || !obj.logits || obj.x1.length < x_bytes ||
        obj.logits.length < out_bytes) {
        return 0;
    }
    obj.argmaxCached = NO;

    const uint64_t row_bytes = (uint64_t)(n_in / 256) * 210ull;
    const uint64_t tensor_bytes = row_bytes * (uint64_t)n_out;
    uint64_t inner = 0;
    id<MTLBuffer> wb = qw3_metal_model_view_for(tensor_offset, tensor_bytes, &inner);
    if (!wb) {
        fprintf(stderr, "qw3: Metal session q6_K logits matvec tensor is outside mapped model views\n");
        return 0;
    }

    struct {
        uint32_t n_in;
        uint32_t n_out;
        uint32_t row_bytes;
    } args = { n_in, n_out, (uint32_t)row_bytes };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_matvec_q6_k_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wb offset:(NSUInteger)inner atIndex:1];
    [enc setBuffer:obj.x1 offset:0 atIndex:2];
    [enc setBuffer:obj.logits offset:0 atIndex:3];
    [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    NSUInteger threads = 64;
    [enc dispatchThreadgroups:MTLSizeMake((n_out + 3u) / 4u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);

    id<MTLBuffer> readback = nil;
    if (out) {
        readback = [g_device newBufferWithLength:(NSUInteger)out_bytes
                                         options:MTLResourceStorageModeShared];
        if (!readback) return 0;
        qw3_metal_close_batch_encoder();
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:obj.logits sourceOffset:0
                    toBuffer:readback destinationOffset:0
                        size:(NSUInteger)out_bytes];
        [blit endEncoding];
    }

    if (out && !owned) {
        if (!qw3_metal_synchronize()) return 0;
    } else if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) {
        return 0;
    }
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal session q6_K logits matvec command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    if (out) memcpy(out, readback.contents, (size_t)out_bytes);
    return 1;
}

int qw3_metal_session_matvec_k_x1_to_logits(qw3_metal_session *s, uint64_t tensor_offset,
        uint32_t type, uint32_t n_in, uint32_t n_out, float *out) {
    if (type != 12u && type != 13u) return 0;
    if (!s || !s->obj || n_in == 0 || n_out == 0 || (n_in % 256u) != 0u)
        return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t x_bytes = (uint64_t)n_in * sizeof(float);
    const uint64_t out_bytes = (uint64_t)n_out * sizeof(float);
    if (!obj.x1 || !obj.logits || obj.x1.length < x_bytes ||
        obj.logits.length < out_bytes) return 0;
    obj.argmaxCached = NO;

    const uint64_t row_bytes = (uint64_t)(n_in / 256u) * (type == 12u ? 144ull : 176ull);
    const uint64_t tensor_bytes = row_bytes * (uint64_t)n_out;
    uint64_t model_offset = 0;
    id<MTLBuffer> wb = qw3_metal_model_view_for(
        tensor_offset, tensor_bytes, &model_offset);
    if (!wb) return 0;
    struct {
        uint32_t n_in;
        uint32_t n_out;
        uint32_t row_bytes;
    } args = { n_in, n_out, (uint32_t)row_bytes };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    id<MTLComputePipelineState> pipeline = type == 12u ?
        qw3_metal_dense_q4_pipeline(obj, g_matvec_q4_k_pipeline, row_bytes, model_offset) :
        g_matvec_q5_k_pipeline;
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wb offset:(NSUInteger)model_offset atIndex:1];
    [enc setBuffer:obj.x1 offset:0 atIndex:2];
    [enc setBuffer:obj.logits offset:0 atIndex:3];
    [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    const int q4_fast = pipeline == g_matvec_q4_k_fast_pipeline;
    [enc dispatchThreadgroups:MTLSizeMake(q4_fast ? (n_out + 7u) / 8u : (type == 12u ? n_out : (n_out + 1u) / 2u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake((q4_fast || type != 12u) ? 64u : qw3_metal_matvec_threads(pipeline, n_in / 256u), 1u, 1u)];
    qw3_metal_end_compute_encoder(cb, enc);

    id<MTLBuffer> readback = nil;
    if (out) {
        if (!obj.logitsReadback || obj.logitsReadback.length < (NSUInteger)out_bytes) {
            obj.logitsReadback = [g_device newBufferWithLength:(NSUInteger)out_bytes
                                                       options:MTLResourceStorageModeShared];
        }
        readback = obj.logitsReadback;
        if (!readback) return 0;
        qw3_metal_close_batch_encoder();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:obj.logits sourceOffset:0
                    toBuffer:readback destinationOffset:0
                        size:(NSUInteger)out_bytes];
        [blit endEncoding];
    }
    if (out && !owned) {
        if (!qw3_metal_synchronize()) return 0;
    } else if (!qw3_metal_finish_command_buffer(cb, owned, "dense K logits")) {
        return 0;
    }
    if (cb.status == MTLCommandBufferStatusError) return 0;
    if (out) memcpy(out, readback.contents, (size_t)out_bytes);
    return 1;
}

int qw3_metal_session_matvec_q5_k_x1_to_logits(qw3_metal_session *s,
                                               uint64_t tensor_offset,
                                               uint32_t n_in,
                                               uint32_t n_out,
                                               float *out) {
    return qw3_metal_session_matvec_k_x1_to_logits(s, tensor_offset, 13u, n_in, n_out, out);
}

int qw3_metal_session_encode_argmax_logits(qw3_metal_session *s, uint32_t n) {
    if (!s || !s->obj || n == 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    if (!obj.logits || obj.logits.length < (NSUInteger)n * sizeof(float)) {
        return 0;
    }

    const uint32_t threads_u32 = 256;
    const uint32_t n_blocks = (n + threads_u32 - 1) / threads_u32;
    const NSUInteger vals_bytes = (NSUInteger)n_blocks * sizeof(float);
    const NSUInteger idxs_bytes = (NSUInteger)n_blocks * sizeof(uint32_t);
    if (!obj.argmaxVals || !obj.argmaxIdxs ||
        obj.argmaxVals.length < vals_bytes || obj.argmaxIdxs.length < idxs_bytes) {
        obj.argmaxVals = [g_device newBufferWithLength:vals_bytes
                                               options:MTLResourceStorageModeShared];
        obj.argmaxIdxs = [g_device newBufferWithLength:idxs_bytes
                                               options:MTLResourceStorageModeShared];
    }
    if (!obj.argmaxVals || !obj.argmaxIdxs) {
        return 0;
    }

    struct {
        uint32_t n;
    } args = { n };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_argmax_blocks_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:obj.logits offset:0 atIndex:1];
    [enc setBuffer:obj.argmaxVals offset:0 atIndex:2];
    [enc setBuffer:obj.argmaxIdxs offset:0 atIndex:3];
    [enc setThreadgroupMemoryLength:(NSUInteger)threads_u32 * sizeof(float)
                            atIndex:0];
    [enc setThreadgroupMemoryLength:(NSUInteger)threads_u32 * sizeof(uint32_t)
                            atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(n_blocks, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads_u32, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (owned && !qw3_metal_finish_command_buffer(cb, owned, "argmax encode")) {
        return 0;
    }
    obj.argmaxCached = YES;
    obj.argmaxCachedN = n;
    return 1;
}

int qw3_metal_session_argmax_logits(qw3_metal_session *s, uint32_t n,
                                    uint32_t *idx_out, float *val_out) {
    if (!s || !s->obj || !idx_out || !val_out || n == 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    if (!obj.logits || obj.logits.length < (NSUInteger)n * sizeof(float)) {
        return 0;
    }

    const uint32_t threads_u32 = 256;
    const uint32_t n_blocks = (n + threads_u32 - 1) / threads_u32;
    if (obj.argmaxCached && obj.argmaxCachedN == n &&
        obj.argmaxVals && obj.argmaxIdxs &&
        obj.argmaxVals.length >= (NSUInteger)n_blocks * sizeof(float) &&
        obj.argmaxIdxs.length >= (NSUInteger)n_blocks * sizeof(uint32_t)) {
        if (!qw3_metal_synchronize()) return 0;
        const float *vals = (const float *)obj.argmaxVals.contents;
        const uint32_t *idxs = (const uint32_t *)obj.argmaxIdxs.contents;
        uint32_t best_idx = idxs[0];
        float best_val = vals[0];
        for (uint32_t i = 1; i < n_blocks; i++) {
            uint32_t idx = idxs[i];
            float val = vals[i];
            if (val > best_val || (val == best_val && idx < best_idx)) {
                best_val = val;
                best_idx = idx;
            }
        }
        *idx_out = best_idx;
        *val_out = best_val;
        return 1;
    }
    const NSUInteger vals_bytes = (NSUInteger)n_blocks * sizeof(float);
    const NSUInteger idxs_bytes = (NSUInteger)n_blocks * sizeof(uint32_t);
    id<MTLBuffer> valsb = obj.argmaxVals;
    id<MTLBuffer> idxsb = obj.argmaxIdxs;
    if (!valsb || !idxsb || valsb.length < vals_bytes || idxsb.length < idxs_bytes) {
        valsb = [g_device newBufferWithLength:vals_bytes
                                      options:MTLResourceStorageModeShared];
        idxsb = [g_device newBufferWithLength:idxs_bytes
                                      options:MTLResourceStorageModeShared];
    }
    if (!valsb || !idxsb) {
        fprintf(stderr, "qw3: Metal session argmax buffer allocation failed\n");
        return 0;
    }

    struct {
        uint32_t n;
    } args = { n };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_argmax_blocks_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:obj.logits offset:0 atIndex:1];
    [enc setBuffer:valsb offset:0 atIndex:2];
    [enc setBuffer:idxsb offset:0 atIndex:3];
    [enc setThreadgroupMemoryLength:(NSUInteger)threads_u32 * sizeof(float)
                            atIndex:0];
    [enc setThreadgroupMemoryLength:(NSUInteger)threads_u32 * sizeof(uint32_t)
                            atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(n_blocks, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads_u32, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal session argmax command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }

    const float *vals = (const float *)valsb.contents;
    const uint32_t *idxs = (const uint32_t *)idxsb.contents;
    uint32_t best_idx = idxs[0];
    float best_val = vals[0];
    for (uint32_t i = 1; i < n_blocks; i++) {
        uint32_t idx = idxs[i];
        float val = vals[i];
        if (val > best_val || (val == best_val && idx < best_idx)) {
            best_val = val;
            best_idx = idx;
        }
    }
    *idx_out = best_idx;
    *val_out = best_val;
    return 1;
}

int qw3_metal_session_argmax_logits_repetition(qw3_metal_session *s,
                                               uint32_t n,
                                               const unsigned char *seen,
                                               float repeat_penalty,
                                               uint32_t *idx_out,
                                               float *val_out) {
    if (!seen || repeat_penalty <= 1.0f) {
        return qw3_metal_session_argmax_logits(s, n, idx_out, val_out);
    }
    if (!s || !s->obj || !idx_out || !val_out || n == 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    if (!obj.logits || obj.logits.length < (NSUInteger)n * sizeof(float)) {
        return 0;
    }

    const uint32_t threads_u32 = 256;
    const uint32_t n_blocks = (n + threads_u32 - 1) / threads_u32;
    const NSUInteger seen_bytes = (NSUInteger)n * sizeof(unsigned char);
    const NSUInteger vals_bytes = (NSUInteger)n_blocks * sizeof(float);
    const NSUInteger idxs_bytes = (NSUInteger)n_blocks * sizeof(uint32_t);
    id<MTLBuffer> seenb = obj.argmaxSeen;
    if (!seenb || seenb.length < seen_bytes) {
        seenb = [g_device newBufferWithLength:seen_bytes
                                      options:MTLResourceStorageModeShared];
        obj.argmaxSeen = seenb;
    }
    id<MTLBuffer> valsb = obj.argmaxVals;
    id<MTLBuffer> idxsb = obj.argmaxIdxs;
    if (!valsb || !idxsb || valsb.length < vals_bytes || idxsb.length < idxs_bytes) {
        valsb = [g_device newBufferWithLength:vals_bytes
                                      options:MTLResourceStorageModeShared];
        idxsb = [g_device newBufferWithLength:idxs_bytes
                                      options:MTLResourceStorageModeShared];
    }
    if (!seenb || !valsb || !idxsb) {
        fprintf(stderr, "qw3: Metal session penalized argmax buffer allocation failed\n");
        return 0;
    }
    memcpy(seenb.contents, seen, seen_bytes);

    struct {
        uint32_t n;
        float repeat_penalty;
    } args = { n, repeat_penalty };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_argmax_penalty_blocks_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:obj.logits offset:0 atIndex:1];
    [enc setBuffer:seenb offset:0 atIndex:2];
    [enc setBuffer:valsb offset:0 atIndex:3];
    [enc setBuffer:idxsb offset:0 atIndex:4];
    [enc setThreadgroupMemoryLength:(NSUInteger)threads_u32 * sizeof(float)
                            atIndex:0];
    [enc setThreadgroupMemoryLength:(NSUInteger)threads_u32 * sizeof(uint32_t)
                            atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(n_blocks, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads_u32, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal session penalized argmax command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }

    const float *vals = (const float *)valsb.contents;
    const uint32_t *idxs = (const uint32_t *)idxsb.contents;
    uint32_t best_idx = idxs[0];
    float best_val = vals[0];
    for (uint32_t i = 1; i < n_blocks; i++) {
        uint32_t idx = idxs[i];
        float val = vals[i];
        if (val > best_val || (val == best_val && idx < best_idx)) {
            best_val = val;
            best_idx = idx;
        }
    }
    *idx_out = best_idx;
    *val_out = best_val;
    return 1;
}

int qw3_metal_session_topk_logits_repetition(qw3_metal_session *s,
                                             uint32_t n, uint32_t k,
                                             const unsigned char *seen,
                                             float repeat_penalty,
                                             uint32_t *idx_out,
                                             float *val_out) {
    if (!s || !s->obj || !idx_out || !val_out || n == 0 || k == 0 || k > 64) {
        return 0;
    }
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    if (!obj.logits || obj.logits.length < (NSUInteger)n * sizeof(float)) {
        return 0;
    }

    const uint32_t n_blocks = (n + 255u) / 256u;
    const NSUInteger seen_bytes = (NSUInteger)n * sizeof(unsigned char);
    const NSUInteger vals_bytes = (NSUInteger)n_blocks * (NSUInteger)k * sizeof(float);
    const NSUInteger idxs_bytes = (NSUInteger)n_blocks * (NSUInteger)k * sizeof(uint32_t);
    const int apply_penalty = seen && repeat_penalty > 1.0f;
    id<MTLBuffer> seenb = obj.argmaxSeen;
    if (apply_penalty) {
        if (!seenb || seenb.length < seen_bytes) {
            seenb = [g_device newBufferWithLength:seen_bytes
                                          options:MTLResourceStorageModeShared];
            obj.argmaxSeen = seenb;
        }
        if (!seenb) {
            fprintf(stderr, "qw3: Metal session top-k seen buffer allocation failed\n");
            return 0;
        }
        memcpy(seenb.contents, seen, seen_bytes);
    } else if (!seenb) {
        seenb = [g_device newBufferWithLength:1 options:MTLResourceStorageModeShared];
        obj.argmaxSeen = seenb;
        if (!seenb) return 0;
        ((unsigned char *)seenb.contents)[0] = 0;
    }

    id<MTLBuffer> valsb = obj.argmaxVals;
    id<MTLBuffer> idxsb = obj.argmaxIdxs;
    if (!valsb || !idxsb || valsb.length < vals_bytes || idxsb.length < idxs_bytes) {
        valsb = [g_device newBufferWithLength:vals_bytes
                                      options:MTLResourceStorageModeShared];
        idxsb = [g_device newBufferWithLength:idxs_bytes
                                      options:MTLResourceStorageModeShared];
        obj.argmaxVals = valsb;
        obj.argmaxIdxs = idxsb;
    }
    if (!valsb || !idxsb) {
        fprintf(stderr, "qw3: Metal session top-k buffer allocation failed\n");
        return 0;
    }

    struct {
        uint32_t n;
        uint32_t k;
        float repeat_penalty;
        uint32_t apply_penalty;
    } args = { n, k, repeat_penalty, (uint32_t)apply_penalty };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_topk_penalty_blocks_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:obj.logits offset:0 atIndex:1];
    [enc setBuffer:seenb offset:0 atIndex:2];
    [enc setBuffer:valsb offset:0 atIndex:3];
    [enc setBuffer:idxsb offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(n_blocks, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal session top-k command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }

    const float *vals = (const float *)valsb.contents;
    const uint32_t *idxs = (const uint32_t *)idxsb.contents;
    for (uint32_t i = 0; i < k; i++) {
        val_out[i] = -FLT_MAX;
        idx_out[i] = UINT32_MAX;
    }
    const uint32_t n_candidates = n_blocks * k;
    for (uint32_t i = 0; i < n_candidates; i++) {
        uint32_t idx = idxs[i];
        float val = vals[i];
        if (idx >= n) continue;
        // GPU blocks are sorted by descending logit, then ascending token ID.
        // Once their best remaining entry loses, the entire suffix loses too.
        if (val < val_out[k - 1u] ||
            (val == val_out[k - 1u] && idx >= idx_out[k - 1u])) {
            i += k - 1u - i % k;
            continue;
        }
        for (uint32_t j = 0; j < k; j++) {
            if (val > val_out[j] || (val == val_out[j] && idx < idx_out[j])) {
                for (uint32_t m = k - 1u; m > j; m--) {
                    val_out[m] = val_out[m - 1u];
                    idx_out[m] = idx_out[m - 1u];
                }
                val_out[j] = val;
                idx_out[j] = idx;
                break;
            }
        }
    }
    return idx_out[0] != UINT32_MAX;
}

int qw3_metal_session_residual_rmsnorm_x0_x1(qw3_metal_session *s,
                                             uint64_t weight_offset,
                                             uint32_t n, float eps,
                                             float *out) {
    if (!s || !s->obj || n == 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t bytes = (uint64_t)n * sizeof(float);
    if (!obj.x0 || !obj.x1 || obj.x0.length < bytes || obj.x1.length < bytes) {
        return 0;
    }
    if (!g_model_map_ptr || weight_offset > g_model_map_size ||
        bytes > g_model_map_size - weight_offset) {
        fprintf(stderr, "qw3: Metal session residual RMSNorm weight is outside mapped model\n");
        return 0;
    }
    uint64_t weight_inner = 0;
    id<MTLBuffer> wb = qw3_metal_model_view_for(weight_offset, bytes, &weight_inner);
    if (!wb) return 0;
    struct {
        uint32_t n;
        float eps;
    } args = { n, eps };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_residual_rmsnorm_weight_f32_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:obj.x0 offset:0 atIndex:1];
    [enc setBuffer:obj.x1 offset:0 atIndex:2];
    [enc setBuffer:wb offset:(NSUInteger)weight_inner atIndex:3];
    [enc setBuffer:obj.x1 offset:0 atIndex:4];
    [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    NSUInteger threads = g_residual_rmsnorm_weight_f32_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    if (threads < 32) threads = 32;
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);

    id<MTLBuffer> readback = nil;
    if (out) {
        readback = [g_device newBufferWithLength:(NSUInteger)bytes
                                         options:MTLResourceStorageModeShared];
        if (!readback) return 0;
        qw3_metal_close_batch_encoder();
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:obj.x1 sourceOffset:0
                    toBuffer:readback destinationOffset:0
                        size:(NSUInteger)bytes];
        [blit endEncoding];
    }

    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal session residual RMSNorm command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    if (out) memcpy(out, readback.contents, (size_t)bytes);
    return 1;
}

int qw3_metal_session_residual_rmsnorm_update_x0_x1(qw3_metal_session *s,
                                                    uint64_t weight_offset,
                                                    uint32_t n, float eps,
                                                    float *out) {
    if (!s || !s->obj || n == 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t bytes = (uint64_t)n * sizeof(float);
    if (!obj.x0 || !obj.x1 || obj.x0.length < bytes || obj.x1.length < bytes) {
        return 0;
    }
    if (!g_model_map_ptr || weight_offset > g_model_map_size ||
        bytes > g_model_map_size - weight_offset) {
        fprintf(stderr, "qw3: Metal session residual update RMSNorm weight is outside mapped model\n");
        return 0;
    }
    uint64_t weight_inner = 0;
    id<MTLBuffer> wb = qw3_metal_model_view_for(weight_offset, bytes, &weight_inner);
    if (!wb) return 0;
    struct {
        uint32_t n;
        float eps;
    } args = { n, eps };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_residual_rmsnorm_update_x0_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:obj.x0 offset:0 atIndex:1];
    [enc setBuffer:obj.x1 offset:0 atIndex:2];
    [enc setBuffer:wb offset:(NSUInteger)weight_inner atIndex:3];
    [enc setBuffer:obj.x1 offset:0 atIndex:4];
    [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    NSUInteger threads = g_residual_rmsnorm_update_x0_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    if (threads < 32) threads = 32;
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);

    id<MTLBuffer> readback = nil;
    if (out) {
        readback = [g_device newBufferWithLength:(NSUInteger)bytes
                                         options:MTLResourceStorageModeShared];
        if (!readback) return 0;
        qw3_metal_close_batch_encoder();
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:obj.x1 sourceOffset:0
                    toBuffer:readback destinationOffset:0
                        size:(NSUInteger)bytes];
        [blit endEncoding];
    }

    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal session residual update RMSNorm command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    if (out) memcpy(out, readback.contents, (size_t)bytes);
    return 1;
}

static int qw3_metal_encode_rope_heads(id<MTLCommandBuffer> cb,
                                       id<MTLBuffer> x,
                                       id<MTLBuffer> out,
                                       uint32_t n_heads,
                                       uint32_t head_dim,
                                       uint32_t rope_dim,
                                       uint32_t pos,
                                       float theta) {
    struct {
        uint32_t n_heads;
        uint32_t head_dim;
        uint32_t rope_dim;
        int32_t pos;
        float theta;
    } args = { n_heads, head_dim, rope_dim, (int32_t)pos, theta };
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    if (!enc) return 0;
    [enc setComputePipelineState:g_rope_heads_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:x offset:0 atIndex:1];
    [enc setBuffer:out offset:0 atIndex:2];
    NSUInteger threads = g_rope_heads_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    [enc dispatchThreads:MTLSizeMake(n_heads * head_dim, 1, 1)
    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    return 1;
}

int qw3_metal_session_batch_gqa_norm_rope_from_scratch(
    qw3_metal_session *s, uint64_t q_norm_weight_offset,
    uint64_t k_norm_weight_offset, uint32_t n_tokens, uint32_t n_heads,
    uint32_t n_kv_heads, uint32_t head_dim, uint32_t rope_dim,
    uint32_t pos0, float rope_theta, float eps, uint32_t qg_offset,
    uint32_t k_offset, uint32_t q_tmp_offset, uint32_t k_tmp_offset,
    uint32_t q_rope_offset, uint32_t k_rope_offset, uint32_t gate_offset,
    uint32_t stride) {
    if (!s || !s->obj || n_tokens == 0 || n_heads == 0 ||
        n_kv_heads == 0 || head_dim == 0 || rope_dim == 0 ||
        rope_dim > head_dim || (rope_dim % 2u) != 0u || stride == 0) {
        return 0;
    }
    const uint32_t q_n = n_heads * head_dim;
    const uint32_t qg_n = 2u * q_n;
    const uint32_t kv_n = n_kv_heads * head_dim;
    if (qg_offset > stride || k_offset > stride ||
        q_tmp_offset > stride || k_tmp_offset > stride ||
        q_rope_offset > stride || k_rope_offset > stride ||
        gate_offset > stride ||
        qg_n > stride - qg_offset ||
        kv_n > stride - k_offset ||
        q_n > stride - q_tmp_offset ||
        kv_n > stride - k_tmp_offset ||
        q_n > stride - q_rope_offset ||
        kv_n > stride - k_rope_offset ||
        q_n > stride - gate_offset) {
        return 0;
    }
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t scratch_bytes = (uint64_t)n_tokens * stride * sizeof(float);
    if (!obj.prefillScratch || obj.prefillScratch.length < scratch_bytes) {
        return 0;
    }
    const uint64_t norm_weight_bytes = (uint64_t)head_dim * sizeof(float);
    uint64_t q_inner = 0, k_inner = 0;
    id<MTLBuffer> qw = qw3_metal_model_view_for(q_norm_weight_offset,
                                                norm_weight_bytes,
                                                &q_inner);
    id<MTLBuffer> kw = qw3_metal_model_view_for(k_norm_weight_offset,
                                                norm_weight_bytes,
                                                &k_inner);
    if (!qw || !kw) {
        fprintf(stderr, "qw3: Metal batch GQA norm weights are outside mapped model views\n");
        return 0;
    }

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    if (!cb) return 0;

    if (getenv("QW3_METAL_GQA_NORM_ROPE_SPLIT") == NULL) {
        struct {
            uint32_t n_tokens;
            uint32_t n_heads;
            uint32_t head_dim;
            uint32_t rope_dim;
            uint32_t pos0;
            uint32_t in_offset;
            uint32_t out_offset;
            uint32_t gate_offset;
            uint32_t stride;
            float theta;
            float eps;
        } q_fused_args = {
            n_tokens, n_heads, head_dim, rope_dim, pos0, qg_offset,
            q_rope_offset, gate_offset, stride, rope_theta, eps
        };
        id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
        if (!enc) return 0;
        [enc setComputePipelineState:g_gqa_q_norm_gate_rope_batch_pipeline];
        [enc setBytes:&q_fused_args length:sizeof(q_fused_args) atIndex:0];
        [enc setBuffer:obj.prefillScratch offset:0 atIndex:1];
        [enc setBuffer:qw offset:(NSUInteger)q_inner atIndex:2];
        [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
        NSUInteger threads =
            g_gqa_q_norm_gate_rope_batch_pipeline.maxTotalThreadsPerThreadgroup;
        if (threads > 256) threads = 256;
        if (threads < 32) threads = 32;
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_tokens * n_heads, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        qw3_metal_end_compute_encoder(cb, enc);

        __typeof__(q_fused_args) k_fused_args = {
            n_tokens, n_kv_heads, head_dim, rope_dim, pos0, k_offset,
            k_rope_offset, 0, stride, rope_theta, eps
        };
        enc = qw3_metal_compute_encoder(cb);
        if (!enc) return 0;
        [enc setComputePipelineState:g_gqa_k_norm_rope_batch_pipeline];
        [enc setBytes:&k_fused_args length:sizeof(k_fused_args) atIndex:0];
        [enc setBuffer:obj.prefillScratch offset:0 atIndex:1];
        [enc setBuffer:kw offset:(NSUInteger)k_inner atIndex:2];
        [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
        threads = g_gqa_k_norm_rope_batch_pipeline.maxTotalThreadsPerThreadgroup;
        if (threads > 256) threads = 256;
        if (threads < 32) threads = 32;
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_tokens * n_kv_heads, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        qw3_metal_end_compute_encoder(cb, enc);

        if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
        if (cb.status == MTLCommandBufferStatusError) {
            fprintf(stderr, "qw3: Metal batch fused GQA norm/RoPE command failed: %s\n",
                    [[cb.error localizedDescription] UTF8String]);
            return 0;
        }
        return 1;
    }

    struct {
        uint32_t n_tokens;
        uint32_t n_heads;
        uint32_t head_dim;
        uint32_t in_offset;
        uint32_t out_offset;
        uint32_t gate_offset;
        uint32_t stride;
        float eps;
    } q_args = {
        n_tokens, n_heads, head_dim, qg_offset, q_tmp_offset,
        gate_offset, stride, eps
    };
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    if (!enc) return 0;
    [enc setComputePipelineState:g_gqa_q_norm_gate_batch_pipeline];
    [enc setBytes:&q_args length:sizeof(q_args) atIndex:0];
    [enc setBuffer:obj.prefillScratch offset:0 atIndex:1];
    [enc setBuffer:qw offset:(NSUInteger)q_inner atIndex:2];
    [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    NSUInteger threads =
        g_gqa_q_norm_gate_batch_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    if (threads < 32) threads = 32;
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_tokens * n_heads, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);

    struct {
        uint32_t n_tokens;
        uint32_t n_heads;
        uint32_t head_dim;
        uint32_t in_offset;
        uint32_t out_offset;
        uint32_t gate_offset;
        uint32_t stride;
        float eps;
    } k_args = {
        n_tokens, n_kv_heads, head_dim, k_offset, k_tmp_offset,
        0, stride, eps
    };
    enc = qw3_metal_compute_encoder(cb);
    if (!enc) return 0;
    [enc setComputePipelineState:g_gqa_k_norm_batch_pipeline];
    [enc setBytes:&k_args length:sizeof(k_args) atIndex:0];
    [enc setBuffer:obj.prefillScratch offset:0 atIndex:1];
    [enc setBuffer:kw offset:(NSUInteger)k_inner atIndex:2];
    [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    threads = g_gqa_k_norm_batch_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    if (threads < 32) threads = 32;
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_tokens * n_kv_heads, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);

    if (!qw3_metal_batch_barrier()) return 0;

    struct {
        uint32_t n_tokens;
        uint32_t n_heads;
        uint32_t head_dim;
        uint32_t rope_dim;
        uint32_t pos0;
        uint32_t in_offset;
        uint32_t out_offset;
        uint32_t stride;
        float theta;
    } rq_args = {
        n_tokens, n_heads, head_dim, rope_dim, pos0, q_tmp_offset,
        q_rope_offset, stride, rope_theta
    };
    enc = qw3_metal_compute_encoder(cb);
    if (!enc) return 0;
    [enc setComputePipelineState:g_rope_heads_batch_pipeline];
    [enc setBytes:&rq_args length:sizeof(rq_args) atIndex:0];
    [enc setBuffer:obj.prefillScratch offset:0 atIndex:1];
    threads = g_rope_heads_batch_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    [enc dispatchThreads:MTLSizeMake((NSUInteger)n_tokens * q_n, 1, 1)
    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);

    struct {
        uint32_t n_tokens;
        uint32_t n_heads;
        uint32_t head_dim;
        uint32_t rope_dim;
        uint32_t pos0;
        uint32_t in_offset;
        uint32_t out_offset;
        uint32_t stride;
        float theta;
    } rk_args = {
        n_tokens, n_kv_heads, head_dim, rope_dim, pos0, k_tmp_offset,
        k_rope_offset, stride, rope_theta
    };
    enc = qw3_metal_compute_encoder(cb);
    if (!enc) return 0;
    [enc setComputePipelineState:g_rope_heads_batch_pipeline];
    [enc setBytes:&rk_args length:sizeof(rk_args) atIndex:0];
    [enc setBuffer:obj.prefillScratch offset:0 atIndex:1];
    threads = g_rope_heads_batch_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    [enc dispatchThreads:MTLSizeMake((NSUInteger)n_tokens * kv_n, 1, 1)
    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);

    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal batch GQA norm/RoPE command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    return 1;
}

int qw3_metal_session_batch_gqa_causal_attn_from_scratch(
    qw3_metal_session *s, uint32_t n_tokens, uint32_t n_heads,
    uint32_t n_kv_heads, uint32_t head_dim, uint32_t q_offset,
    uint32_t gate_offset, uint32_t k_offset, uint32_t v_offset,
    uint32_t out_offset, uint32_t stride) {
    if (!s || !s->obj || n_tokens == 0 || n_heads == 0 ||
        n_kv_heads == 0 || head_dim == 0 || stride == 0 ||
        (n_heads % n_kv_heads) != 0u) {
        return 0;
    }
    const uint32_t q_n = n_heads * head_dim;
    const uint32_t kv_n = n_kv_heads * head_dim;
    if (q_offset > stride || gate_offset > stride ||
        k_offset > stride || v_offset > stride || out_offset > stride ||
        q_n > stride - q_offset ||
        q_n > stride - gate_offset ||
        kv_n > stride - k_offset ||
        kv_n > stride - v_offset ||
        q_n > stride - out_offset) {
        return 0;
    }
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint64_t scratch_bytes = (uint64_t)n_tokens * stride * sizeof(float);
    if (!obj.prefillScratch || obj.prefillScratch.length < scratch_bytes) {
        return 0;
    }
    NSUInteger threads = ((NSUInteger)head_dim + 31u) & ~(NSUInteger)31u;
    if (threads < 32u) threads = 32u;
    if (threads > 256u ||
        threads > g_gqa_prefill_attend_inner_pipeline.maxTotalThreadsPerThreadgroup) {
        return 0;
    }

    struct {
        uint32_t n_tokens;
        uint32_t n_heads;
        uint32_t n_kv_heads;
        uint32_t head_dim;
        uint32_t q_offset;
        uint32_t gate_offset;
        uint32_t k_offset;
        uint32_t v_offset;
        uint32_t out_offset;
        uint32_t stride;
    } args = {
        n_tokens, n_heads, n_kv_heads, head_dim, q_offset, gate_offset,
        k_offset, v_offset, out_offset, stride
    };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    if (!enc) return 0;
    [enc setComputePipelineState:g_gqa_prefill_attend_inner_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:obj.prefillScratch offset:0 atIndex:1];
    [enc setThreadgroupMemoryLength:96u * sizeof(float) atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_tokens * n_kv_heads, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);

    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal batch GQA causal attention command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    return 1;
}

int qw3_metal_session_batch_gqa_write_cache_from_scratch(
    qw3_metal_session *s, uint32_t layer_slot, uint32_t pos0,
    uint32_t n_tokens, uint32_t n_kv_heads, uint32_t head_dim,
    uint32_t k_offset, uint32_t v_offset, uint32_t stride) {
    if (!s || !s->obj || n_tokens == 0 || n_kv_heads == 0 ||
        head_dim == 0 || stride == 0) {
        return 0;
    }
    const uint32_t kv_n = n_kv_heads * head_dim;
    if (k_offset > stride || v_offset > stride ||
        kv_n > stride - k_offset || kv_n > stride - v_offset) {
        return 0;
    }
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    if (obj.gqaKvQ8 || pos0 > obj.ctxSize ||
        n_tokens > obj.ctxSize - pos0) {
        return 0;
    }
    const uint64_t scratch_bytes = (uint64_t)n_tokens * stride * sizeof(float);
    const uint64_t cache_token_bytes =
        (uint64_t)kv_n * (obj.gqaKvF16 ? sizeof(uint16_t) : sizeof(float));
    const uint64_t cache_layer_bytes = (uint64_t)obj.ctxSize * cache_token_bytes;
    id<MTLBuffer> cache_k = nil;
    id<MTLBuffer> cache_v = nil;
    id<MTLBuffer> flash_tail =
        qw3_metal_gqa_flash_tail_buffer(obj, layer_slot);
    NSUInteger cache_offset = 0;
    if (!obj.prefillScratch || obj.prefillScratch.length < scratch_bytes ||
        (obj.gqaKvF16 && !flash_tail) ||
        !qw3_metal_gqa_layer_buffers(obj, layer_slot, cache_layer_bytes,
                                     &cache_k, &cache_v, &cache_offset)) {
        return 0;
    }

    struct {
        uint32_t n_tokens;
        uint32_t n_kv_heads;
        uint32_t head_dim;
        uint32_t pos0;
        uint32_t ctx_size;
        uint32_t k_offset;
        uint32_t v_offset;
        uint32_t stride;
        uint32_t kv_type;
    } args = {
        n_tokens, n_kv_heads, head_dim, pos0, obj.ctxSize,
        k_offset, v_offset, stride, obj.gqaKvF16 ? 1u : 0u
    };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    if (!enc) return 0;
    [enc setComputePipelineState:g_gqa_prefill_write_cache_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:obj.prefillScratch offset:0 atIndex:1];
    [enc setBuffer:cache_k offset:cache_offset atIndex:2];
    [enc setBuffer:cache_v offset:cache_offset atIndex:3];
    [enc setBuffer:cache_k offset:cache_offset atIndex:4];
    [enc setBuffer:cache_v offset:cache_offset atIndex:5];
    [enc setBuffer:flash_tail ?: cache_k offset:0 atIndex:6];
    NSUInteger threads = g_gqa_prefill_write_cache_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    [enc dispatchThreads:MTLSizeMake((NSUInteger)n_tokens * kv_n, 1, 1)
    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);

    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal batch GQA cache write command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    return 1;
}

static int qw3_metal_session_try_batch_gqa_flash_attn_from_scratch(
    qw3_metal_session *s, uint32_t layer_slot, uint32_t pos0,
    uint32_t n_tokens, uint32_t n_heads, uint32_t n_kv_heads,
    uint32_t head_dim, uint32_t q_offset, uint32_t gate_offset,
    uint32_t out_offset, uint32_t stride) {
    if (!s || !s->obj || n_tokens == 0 || n_heads == 0 ||
        n_kv_heads == 0 || head_dim == 0 || stride == 0 ||
        (n_heads % n_kv_heads) != 0u) {
        return -1;
    }
    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint32_t n_keys = pos0 + n_tokens;
    const uint32_t q_n = n_heads * head_dim;
    const uint32_t kv_n = n_kv_heads * head_dim;
    const uint32_t nqptg = 8u;
    const uint32_t ncpsg = 64u;
    const int has_kvpad = (n_keys % ncpsg) != 0u;
    const int bc_mask = (n_tokens % nqptg) != 0u;
    if (!obj.gqaKvF16 || obj.gqaKvQ8 || head_dim != 256u ||
        n_tokens < 8u || n_keys == 0 ||
        pos0 > obj.ctxSize || n_tokens > obj.ctxSize - pos0 ||
        q_offset > stride || gate_offset > stride || out_offset > stride ||
        q_n > stride - q_offset ||
        q_n > stride - gate_offset ||
        q_n > stride - out_offset) {
        return -1;
    }
    const uint64_t scratch_bytes = (uint64_t)n_tokens * stride * sizeof(float);
    const uint64_t cache_token_bytes = (uint64_t)kv_n * sizeof(uint16_t);
    const uint64_t cache_layer_bytes = (uint64_t)obj.ctxSize * cache_token_bytes;
    id<MTLBuffer> cache_k = nil;
    id<MTLBuffer> cache_v = nil;
    NSUInteger cache_offset = 0;
    if (!obj.prefillScratch || obj.prefillScratch.length < scratch_bytes ||
        !qw3_metal_gqa_layer_buffers(obj, layer_slot, cache_layer_bytes,
                                     &cache_k, &cache_v, &cache_offset)) {
        return 0;
    }
    if (cache_k.length < (uint64_t)cache_offset + (uint64_t)n_keys * cache_token_bytes ||
        cache_v.length < (uint64_t)cache_offset + (uint64_t)n_keys * cache_token_bytes) {
        return 0;
    }
    const int flash_mask_status =
        qw3_metal_session_ensure_flash_attn_buffers(obj, pos0, n_tokens,
                                                    n_keys, n_heads,
                                                    n_kv_heads, head_dim);
    if (!flash_mask_status) {
        return 0;
    }
    const int gpu_causal_mask = flash_mask_status == 2;

    id<MTLComputePipelineState> pad_pipeline =
        has_kvpad ? qw3_metal_gqa_flash_pad_pipeline() : nil;
    id<MTLComputePipelineState> blk_pipeline =
        qw3_metal_gqa_flash_blk_pipeline();
    id<MTLComputePipelineState> attn_pipeline =
        qw3_metal_gqa_flash_attn_pipeline(n_kv_heads * head_dim,
                                          has_kvpad, bc_mask);
    if ((has_kvpad && !pad_pipeline) || !blk_pipeline ||
        !attn_pipeline || !g_gqa_flash_gate_pipeline) return -1;

    qw3_metal_flash_attn_args args = {
        .ne01 = (int32_t)n_tokens,
        .ne02 = (int32_t)n_heads,
        .ne03 = 1,
        .nb01 = (uint64_t)stride * sizeof(float),
        .nb02 = (uint64_t)head_dim * sizeof(float),
        .nb03 = (uint64_t)n_tokens * stride * sizeof(float),
        .ne11 = (int32_t)n_keys,
        .ne_12_2 = (int32_t)n_kv_heads,
        .ne_12_3 = 1,
        .ns10 = (int32_t)(n_kv_heads * head_dim),
        .nb11 = (uint64_t)n_kv_heads * head_dim * sizeof(uint16_t),
        .nb12 = (uint64_t)head_dim * sizeof(uint16_t),
        .nb13 = (uint64_t)n_keys * n_kv_heads * head_dim * sizeof(uint16_t),
        .ns20 = (int32_t)(n_kv_heads * head_dim),
        .nb21 = (uint64_t)n_kv_heads * head_dim * sizeof(uint16_t),
        .nb22 = (uint64_t)head_dim * sizeof(uint16_t),
        .nb23 = (uint64_t)n_keys * n_kv_heads * head_dim * sizeof(uint16_t),
        .ne31 = (int32_t)n_tokens,
        .ne32 = 1,
        .ne33 = 1,
        .nb31 = (uint64_t)n_keys * sizeof(uint16_t),
        .nb32 = (uint64_t)n_tokens * n_keys * sizeof(uint16_t),
        .nb33 = (uint64_t)n_tokens * n_keys * sizeof(uint16_t),
        .ne1 = (int32_t)n_heads,
        .ne2 = (int32_t)n_tokens,
        .ne3 = 1,
        .scale = 1.0f / sqrtf((float)head_dim),
        .max_bias = 0.0f,
        .m0 = 0.0f,
        .m1 = 0.0f,
        .n_head_log2 = 0,
        .logit_softcap = 0.0f,
    };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    if (gpu_causal_mask) {
        struct {
            uint32_t n_tokens;
            uint32_t n_keys;
            uint32_t pos0;
            uint32_t n_q_blocks;
            uint32_t n_k_blocks;
        } mask_args = {
            n_tokens, n_keys, pos0,
            (n_tokens + nqptg - 1u) / nqptg,
            (n_keys + ncpsg - 1u) / ncpsg
        };
        id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
        if (!enc) return 0;
        [enc setComputePipelineState:g_gqa_flash_causal_mask_pipeline];
        [enc setBytes:&mask_args length:sizeof(mask_args) atIndex:0];
        [enc setBuffer:obj.flashAttnMask offset:0 atIndex:1];
        [enc setBuffer:obj.flashAttnBlock offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(mask_args.n_k_blocks,
                                              mask_args.n_q_blocks,
                                              1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        qw3_metal_end_compute_encoder(cb, enc);
        if (!qw3_metal_batch_barrier()) return 0;
    }
    if (has_kvpad) {
        qw3_metal_flash_attn_pad_args pad_args = {
            .ne11 = (int32_t)n_keys,
            .ne_12_2 = (int32_t)n_kv_heads,
            .ne_12_3 = 1,
            .nb11 = (uint64_t)n_kv_heads * head_dim * sizeof(uint16_t),
            .nb12 = (uint64_t)head_dim * sizeof(uint16_t),
            .nb13 = (uint64_t)n_keys * n_kv_heads * head_dim * sizeof(uint16_t),
            .nb21 = (uint64_t)n_kv_heads * head_dim * sizeof(uint16_t),
            .nb22 = (uint64_t)head_dim * sizeof(uint16_t),
            .nb23 = (uint64_t)n_keys * n_kv_heads * head_dim * sizeof(uint16_t),
            .ne31 = (int32_t)n_tokens,
            .ne32 = 1,
            .ne33 = 1,
            .nb31 = (uint64_t)n_keys * sizeof(uint16_t),
            .nb32 = (uint64_t)n_tokens * n_keys * sizeof(uint16_t),
            .nb33 = (uint64_t)n_tokens * n_keys * sizeof(uint16_t),
        };
        id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
        if (!enc) return 0;
        [enc setComputePipelineState:pad_pipeline];
        [enc setBytes:&pad_args length:sizeof(pad_args) atIndex:0];
        [enc setBuffer:cache_k offset:cache_offset atIndex:1];
        [enc setBuffer:cache_v offset:cache_offset atIndex:2];
        [enc setBuffer:obj.flashAttnMask offset:0 atIndex:3];
        [enc setBuffer:obj.flashAttnPad offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)ncpsg * n_kv_heads, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        qw3_metal_end_compute_encoder(cb, enc);
    }

    if (flash_mask_status == 1) {
        qw3_metal_flash_attn_blk_args blk_args = {
            .ne01 = (int32_t)n_tokens,
            .ne30 = (int32_t)n_keys,
            .ne31 = (int32_t)n_tokens,
            .ne32 = 1,
            .ne33 = 1,
            .nb31 = (uint64_t)n_keys * sizeof(uint16_t),
            .nb32 = (uint64_t)n_tokens * n_keys * sizeof(uint16_t),
            .nb33 = (uint64_t)n_tokens * n_keys * sizeof(uint16_t),
        };
        id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
        if (!enc) return 0;
        [enc setComputePipelineState:blk_pipeline];
        [enc setBytes:&blk_args length:sizeof(blk_args) atIndex:0];
        [enc setBuffer:obj.flashAttnMask offset:0 atIndex:1];
        [enc setBuffer:obj.flashAttnBlock offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n_keys + ncpsg - 1u) / ncpsg,
                                              ((NSUInteger)n_tokens + nqptg - 1u) / nqptg,
                                              1)
             threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        qw3_metal_end_compute_encoder(cb, enc);
    }
    if (has_kvpad || flash_mask_status == 1) {
        if (!qw3_metal_batch_barrier()) return 0;
    }

    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    if (!enc) return 0;
    const NSUInteger padded_v = ((NSUInteger)head_dim + 63u) & ~(NSUInteger)63u;
    const NSUInteger shared_elems = 8u *
        ((NSUInteger)head_dim + 2u * padded_v + 2u * (2u * 64u));
    const NSUInteger shared_bytes =
        ((shared_elems * sizeof(uint16_t)) + 15u) & ~(NSUInteger)15u;
    [enc setComputePipelineState:attn_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:obj.prefillScratch
             offset:(NSUInteger)q_offset * sizeof(float)
            atIndex:1];
    [enc setBuffer:cache_k offset:cache_offset atIndex:2];
    [enc setBuffer:cache_v offset:cache_offset atIndex:3];
    [enc setBuffer:obj.flashAttnMask offset:0 atIndex:4];
    [enc setBuffer:obj.prefillScratch offset:0 atIndex:5];
    [enc setBuffer:obj.flashAttnPad offset:0 atIndex:6];
    [enc setBuffer:obj.flashAttnBlock offset:0 atIndex:7];
    [enc setBuffer:obj.flashAttnOut offset:0 atIndex:8];
    [enc setThreadgroupMemoryLength:shared_bytes atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n_tokens + nqptg - 1u) / nqptg,
                                          n_heads, 1)
         threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    qw3_metal_end_compute_encoder(cb, enc);

    struct {
        uint32_t n_tokens;
        uint32_t n_heads;
        uint32_t head_dim;
        uint32_t gate_offset;
        uint32_t out_offset;
        uint32_t stride;
    } gate_args = {
        n_tokens, n_heads, head_dim, gate_offset, out_offset, stride
    };
    enc = qw3_metal_compute_encoder(cb);
    if (!enc) return 0;
    [enc setComputePipelineState:g_gqa_flash_gate_pipeline];
    [enc setBytes:&gate_args length:sizeof(gate_args) atIndex:0];
    [enc setBuffer:obj.flashAttnOut offset:0 atIndex:1];
    [enc setBuffer:obj.prefillScratch offset:0 atIndex:2];
    NSUInteger threads = g_gqa_flash_gate_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256u) threads = 256u;
    if (threads < 32u) threads = 32u;
    [enc dispatchThreads:MTLSizeMake((NSUInteger)n_tokens * n_heads * head_dim, 1, 1)
    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);

    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal FlashAttention GQA prefill command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    return 1;
}

int qw3_metal_session_batch_gqa_cached_attn_from_scratch(
    qw3_metal_session *s, uint32_t layer_slot, uint32_t pos0,
    uint32_t n_tokens, uint32_t n_heads, uint32_t n_kv_heads,
    uint32_t head_dim, uint32_t q_offset, uint32_t gate_offset,
    uint32_t out_offset, uint32_t stride) {
    if (!s || !s->obj || n_tokens == 0 || n_heads == 0 ||
        n_kv_heads == 0 || head_dim == 0 || stride == 0 ||
        (n_heads % n_kv_heads) != 0u) {
        return 0;
    }
    const uint32_t q_n = n_heads * head_dim;
    const uint32_t kv_n = n_kv_heads * head_dim;
    if (q_offset > stride || gate_offset > stride || out_offset > stride ||
        q_n > stride - q_offset ||
        q_n > stride - gate_offset ||
        q_n > stride - out_offset) {
        return 0;
    }
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const char *flash_attn_env = getenv("QW3_METAL_GQA_FLASH_ATTN");
    const int flash_attn_disabled =
        getenv("QW3_METAL_GQA_FLASH_ATTN_DISABLE") != NULL ||
        !g_gqa_flash_attn_external_enabled ||
        (flash_attn_env && flash_attn_env[0] &&
         strcmp(flash_attn_env, "0") == 0);
    if (!flash_attn_disabled) {
        int flash_status =
            qw3_metal_session_try_batch_gqa_flash_attn_from_scratch(
                s, layer_slot, pos0, n_tokens, n_heads, n_kv_heads,
                head_dim, q_offset, gate_offset, out_offset, stride);
        if (flash_status > 0) return 1;
        if (flash_status == 0) return 0;
    }
    if (obj.gqaKvQ8 || pos0 > obj.ctxSize ||
        n_tokens > obj.ctxSize - pos0) {
        return 0;
    }
    const uint64_t scratch_bytes = (uint64_t)n_tokens * stride * sizeof(float);
    const uint64_t cache_token_bytes =
        (uint64_t)kv_n * (obj.gqaKvF16 ? sizeof(uint16_t) : sizeof(float));
    const uint64_t cache_layer_bytes = (uint64_t)obj.ctxSize * cache_token_bytes;
    id<MTLBuffer> cache_k = nil;
    id<MTLBuffer> cache_v = nil;
    NSUInteger cache_offset = 0;
    if (!obj.prefillScratch || obj.prefillScratch.length < scratch_bytes ||
        !qw3_metal_gqa_layer_buffers(obj, layer_slot, cache_layer_bytes,
                                     &cache_k, &cache_v, &cache_offset)) {
        return 0;
    }
    const int force_block1 = getenv("QW3_METAL_GQA_ATTEND_BLOCK1") != NULL;
    const int force_block2 = getenv("QW3_METAL_GQA_ATTEND_BLOCK2") != NULL;
    const int force_block4 = getenv("QW3_METAL_GQA_ATTEND_BLOCK4") != NULL;
    const int use_src8 = !force_block1 && !force_block2 && !force_block4 && n_tokens >= 4u;
    const int use_block4 = !use_src8 && !force_block1 && !force_block2 && n_tokens >= 4u;
    const int use_block2 =
        !force_block1 && !use_block4 && n_tokens >= 2u;
    id<MTLComputePipelineState> attend_pipeline = use_src8 ?
        g_gqa_prefill_cached_attend_src8_pipeline : (use_block4 ?
        g_gqa_prefill_cached_attend_block4_pipeline :
        (use_block2 ? g_gqa_prefill_cached_attend_block2_pipeline :
         g_gqa_prefill_cached_attend_inner_pipeline));
    NSUInteger threads = ((NSUInteger)head_dim + 31u) & ~(NSUInteger)31u;
    if (threads < 32u) threads = 32u;
    if (threads > 256u ||
        threads > attend_pipeline.maxTotalThreadsPerThreadgroup) {
        return 0;
    }

    struct {
        uint32_t n_tokens;
        uint32_t n_heads;
        uint32_t n_kv_heads;
        uint32_t head_dim;
        uint32_t pos0;
        uint32_t ctx_size;
        uint32_t q_offset;
        uint32_t gate_offset;
        uint32_t out_offset;
        uint32_t stride;
        uint32_t kv_type;
    } args = {
        n_tokens, n_heads, n_kv_heads, head_dim, pos0, obj.ctxSize,
        q_offset, gate_offset, out_offset, stride, obj.gqaKvF16 ? 1u : 0u
    };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    if (!enc) return 0;
    [enc setComputePipelineState:attend_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:obj.prefillScratch offset:0 atIndex:1];
    [enc setBuffer:cache_k offset:cache_offset atIndex:2];
    [enc setBuffer:cache_v offset:cache_offset atIndex:3];
    [enc setBuffer:cache_k offset:cache_offset atIndex:4];
    [enc setBuffer:cache_v offset:cache_offset atIndex:5];
    [enc setThreadgroupMemoryLength:
        (use_src8 ? 2656u : (use_block4 ? 384u :
         (use_block2 ? 192u : 96u))) * sizeof(float)
                            atIndex:0];
    const NSUInteger query_groups = (use_src8 || use_block4) ?
        ((NSUInteger)n_tokens + 3u) / 4u :
        (use_block2 ? ((NSUInteger)n_tokens + 1u) / 2u :
         (NSUInteger)n_tokens);
    [enc dispatchThreadgroups:MTLSizeMake(query_groups * n_kv_heads, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);

    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal batch GQA cached attention command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    return 1;
}

static int qw3_metal_copy_dense_gqa_projection_row(
    QW3MetalSessionObj *obj, uint32_t row, uint32_t n,
    uint32_t scratch_offset, id<MTLBuffer> src) {
    if (!obj || !src || !n) return 0;
    const uint64_t bytes = (uint64_t)n * sizeof(float);
    const uint64_t src_offset = (uint64_t)row * bytes;
    const uint64_t dst_offset = (uint64_t)scratch_offset * sizeof(float);
    if (src.length < src_offset + bytes || !obj.scratch ||
        obj.scratch.length < dst_offset + bytes) return 0;
    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    if (!cb) return 0;
    qw3_metal_close_batch_encoder();
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:src sourceOffset:(NSUInteger)src_offset
                toBuffer:obj.scratch destinationOffset:(NSUInteger)dst_offset
                    size:(NSUInteger)bytes];
    [blit endEncoding];
    return qw3_metal_finish_command_buffer(cb, owned,
                                            "dense GQA projection row copy");
}

static int qw3_metal_session_gqa_project_cache_typed_impl(qw3_metal_session *s,
                                        uint64_t q_weight_offset,
                                        uint64_t k_weight_offset,
                                        uint64_t v_weight_offset,
                                        uint32_t q_weight_type,
                                        uint32_t k_weight_type,
                                        uint32_t v_weight_type,
                                        uint32_t n_embd,
                                        uint64_t q_norm_weight_offset,
                                        uint64_t k_norm_weight_offset,
                                        uint32_t qg_n, uint32_t q_n,
                                        uint32_t kv_n, uint32_t n_heads,
                                        uint32_t n_kv_heads,
                                        uint32_t head_dim,
                                        uint32_t rope_dim,
                                        uint32_t layer_slot,
                                        uint32_t pos,
                                        float rope_theta,
                                        float eps,
                                        float *q_out, float *k_out,
                                        float *v_out, float *gate_out,
                                        uint32_t batch_row,
                                        uint32_t batch_mask) {
    if (!s || !s->obj || qg_n == 0 || q_n == 0 || kv_n == 0 ||
        n_heads == 0 || n_kv_heads == 0 || head_dim == 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    if (obj.gqaKvQ8 && ((head_dim % 32u) != 0u || (kv_n % 32u) != 0u)) {
        return 0;
    }
    const uint32_t k_offset = qg_n;
    const uint32_t v_offset = qg_n + kv_n;
    const uint64_t q_bytes = (uint64_t)q_n * sizeof(float);
    const uint64_t kv_bytes = (uint64_t)kv_n * sizeof(float);
    const uint64_t cache_kv_bytes = obj.gqaKvQ8 ?
        (uint64_t)(kv_n / 32u) * 34ull :
        (obj.gqaKvF16 ? (uint64_t)kv_n * sizeof(uint16_t) : kv_bytes);
    const uint64_t scratch_needed = (uint64_t)(qg_n + 2u * kv_n) * sizeof(float);
    const uint64_t cache_layer_bytes = (uint64_t)obj.ctxSize * cache_kv_bytes;
    id<MTLBuffer> cache_k = nil;
    id<MTLBuffer> cache_v = nil;
    id<MTLBuffer> flash_tail =
        qw3_metal_gqa_flash_tail_buffer(obj, layer_slot);
    NSUInteger cache_layer_offset = 0;
    if (!qw3_metal_gqa_layer_buffers(obj, layer_slot, cache_layer_bytes,
                                     &cache_k, &cache_v, &cache_layer_offset)) {
        return 0;
    }
    const uint64_t cache_offset_u64 =
        (uint64_t)cache_layer_offset + (uint64_t)pos * cache_kv_bytes;
    if (cache_offset_u64 > (uint64_t)NSUIntegerMax) return 0;
    const NSUInteger cache_offset = (NSUInteger)cache_offset_u64;
    if (pos >= obj.ctxSize || obj.scratch.length < scratch_needed ||
        obj.gqaTmpQ.length < q_bytes || obj.gqaTokenQ.length < q_bytes ||
        obj.gqaTokenGate.length < q_bytes ||
        obj.gqaTmpK.length < kv_bytes || obj.gqaTokenK.length < kv_bytes ||
        obj.gqaTokenV.length < kv_bytes ||
        (obj.gqaKvF16 && !flash_tail) ||
        cache_k.length < cache_offset_u64 + cache_kv_bytes ||
        cache_v.length < cache_offset_u64 + cache_kv_bytes) {
        return 0;
    }

    if (!((batch_mask & 1u) ?
          qw3_metal_copy_dense_gqa_projection_row(
              obj, batch_row, qg_n, 0u, obj.denseBatchGqaQ) :
          qw3_metal_session_matvec_quant_x1_to_scratch(
              s, q_weight_offset, q_weight_type, n_embd, qg_n, 0, NULL)) ||
        !((batch_mask & 2u) ?
          qw3_metal_copy_dense_gqa_projection_row(
              obj, batch_row, kv_n, k_offset, obj.denseBatchGqaK) :
          qw3_metal_session_matvec_quant_x1_to_scratch(
              s, k_weight_offset, k_weight_type, n_embd, kv_n,
              k_offset, NULL)) ||
        !((batch_mask & 4u) ?
          qw3_metal_copy_dense_gqa_projection_row(
              obj, batch_row, kv_n, v_offset, obj.denseBatchGqaV) :
          qw3_metal_session_matvec_quant_x1_to_scratch(
              s, v_weight_offset, v_weight_type, n_embd, kv_n,
              v_offset, NULL))) {
        return 0;
    }

    const uint64_t norm_weight_bytes = (uint64_t)head_dim * sizeof(float);
    if (!g_model_map_ptr ||
        q_norm_weight_offset > g_model_map_size ||
        norm_weight_bytes > g_model_map_size - q_norm_weight_offset ||
        k_norm_weight_offset > g_model_map_size ||
        norm_weight_bytes > g_model_map_size - k_norm_weight_offset) {
        fprintf(stderr, "qw3: Metal session GQA norm weight is outside mapped model\n");
        return 0;
    }
    uint64_t q_norm_inner = 0;
    uint64_t k_norm_inner = 0;
    id<MTLBuffer> qw = qw3_metal_model_view_for(q_norm_weight_offset,
                                                norm_weight_bytes,
                                                &q_norm_inner);
    id<MTLBuffer> kw = qw3_metal_model_view_for(k_norm_weight_offset,
                                                norm_weight_bytes,
                                                &k_norm_inner);
    if (!qw || !kw) return 0;

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    if (!cb) return 0;

    if (obj.gqaKvF16 && !q_out && !k_out && !v_out && !gate_out && pos > 0u &&
        g_gqa_q_norm_gate_rope_decode_pipeline &&
        g_gqa_k_norm_rope_store_f16_decode_pipeline) {
        struct {
            uint32_t n_heads;
            uint32_t head_dim;
            uint32_t rope_dim;
            uint32_t pos;
            uint32_t tail_row;
            float theta;
            float eps;
        } q_prep_args = { n_heads, head_dim, rope_dim, pos, pos % 32u, rope_theta, eps };
        id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
        if (!enc) return 0;
        [enc setComputePipelineState:g_gqa_q_norm_gate_rope_decode_pipeline];
        [enc setBytes:&q_prep_args length:sizeof(q_prep_args) atIndex:0];
        [enc setBuffer:obj.scratch offset:0 atIndex:1];
        [enc setBuffer:qw offset:(NSUInteger)q_norm_inner atIndex:2];
        [enc setBuffer:obj.gqaTokenQ offset:0 atIndex:3];
        [enc setBuffer:obj.gqaTokenGate offset:0 atIndex:4];
        [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
        NSUInteger threads = g_gqa_q_norm_gate_rope_decode_pipeline.maxTotalThreadsPerThreadgroup;
        if (threads > 256) threads = 256;
        if (threads < 32) threads = 32;
        [enc dispatchThreadgroups:MTLSizeMake(n_heads, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        qw3_metal_end_compute_encoder(cb, enc);

        struct {
            uint32_t n_heads;
            uint32_t head_dim;
            uint32_t rope_dim;
            uint32_t pos;
            uint32_t tail_row;
            float theta;
            float eps;
        } k_prep_args = { n_kv_heads, head_dim, rope_dim, pos, pos % 32u, rope_theta, eps };
        enc = qw3_metal_compute_encoder(cb);
        if (!enc) return 0;
        [enc setComputePipelineState:g_gqa_k_norm_rope_store_f16_decode_pipeline];
        [enc setBytes:&k_prep_args length:sizeof(k_prep_args) atIndex:0];
        [enc setBuffer:obj.scratch offset:(NSUInteger)k_offset * sizeof(float) atIndex:1];
        [enc setBuffer:obj.scratch offset:(NSUInteger)v_offset * sizeof(float) atIndex:2];
        [enc setBuffer:kw offset:(NSUInteger)k_norm_inner atIndex:3];
        [enc setBuffer:cache_k offset:cache_offset atIndex:4];
        [enc setBuffer:cache_v offset:cache_offset atIndex:5];
        [enc setBuffer:flash_tail offset:0 atIndex:6];
        [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
        threads = g_gqa_k_norm_rope_store_f16_decode_pipeline.maxTotalThreadsPerThreadgroup;
        if (threads > 256) threads = 256;
        if (threads < 32) threads = 32;
        [enc dispatchThreadgroups:MTLSizeMake(n_kv_heads, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        qw3_metal_end_compute_encoder(cb, enc);

        if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
        if (cb.status == MTLCommandBufferStatusError) {
            fprintf(stderr, "qw3: Metal session GQA fused decode prep command failed: %s\n",
                    [[cb.error localizedDescription] UTF8String]);
            return 0;
        }
        return 1;
    }

    struct {
        uint32_t n_heads;
        uint32_t head_dim;
        float eps;
    } q_norm_args = { n_heads, head_dim, eps };
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    if (!enc) return 0;
    [enc setComputePipelineState:g_gqa_q_norm_gate_pipeline];
    [enc setBytes:&q_norm_args length:sizeof(q_norm_args) atIndex:0];
    [enc setBuffer:obj.scratch offset:0 atIndex:1];
    [enc setBuffer:qw offset:(NSUInteger)q_norm_inner atIndex:2];
    [enc setBuffer:obj.gqaTmpQ offset:0 atIndex:3];
    [enc setBuffer:obj.gqaTokenGate offset:0 atIndex:4];
    [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    NSUInteger threads = g_gqa_q_norm_gate_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    if (threads < 32) threads = 32;
    [enc dispatchThreadgroups:MTLSizeMake(n_heads, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);

    struct {
        uint32_t n_heads;
        uint32_t head_dim;
        float eps;
    } k_norm_args = { n_kv_heads, head_dim, eps };
    enc = qw3_metal_compute_encoder(cb);
    if (!enc) return 0;
    [enc setComputePipelineState:g_gqa_k_norm_pipeline];
    [enc setBytes:&k_norm_args length:sizeof(k_norm_args) atIndex:0];
    [enc setBuffer:obj.scratch offset:(NSUInteger)k_offset * sizeof(float) atIndex:1];
    [enc setBuffer:kw offset:(NSUInteger)k_norm_inner atIndex:2];
    [enc setBuffer:obj.gqaTmpK offset:0 atIndex:3];
    [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    threads = g_gqa_k_norm_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    if (threads < 32) threads = 32;
    [enc dispatchThreadgroups:MTLSizeMake(n_kv_heads, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);

    if (!qw3_metal_encode_rope_heads(cb, obj.gqaTmpQ, obj.gqaTokenQ,
                                     n_heads, head_dim, rope_dim, pos,
                                     rope_theta) ||
        !qw3_metal_encode_rope_heads(cb, obj.gqaTmpK, obj.gqaTokenK,
                                     n_kv_heads, head_dim, rope_dim, pos,
                                     rope_theta)) {
        return 0;
    }

    qw3_metal_close_batch_encoder();
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    if (!blit) return 0;
    [blit copyFromBuffer:obj.scratch sourceOffset:(NSUInteger)v_offset * sizeof(float)
                toBuffer:obj.gqaTokenV destinationOffset:0
                    size:(NSUInteger)kv_bytes];
    if (!obj.gqaKvQ8 && !obj.gqaKvF16) {
        [blit copyFromBuffer:obj.gqaTokenK sourceOffset:0
                    toBuffer:cache_k destinationOffset:cache_offset
                        size:(NSUInteger)kv_bytes];
        [blit copyFromBuffer:obj.gqaTokenV sourceOffset:0
                    toBuffer:cache_v destinationOffset:cache_offset
                        size:(NSUInteger)kv_bytes];
    }

    id<MTLBuffer> q_readback = nil, k_readback = nil, v_readback = nil, gate_readback = nil;
    if (q_out) {
        q_readback = [g_device newBufferWithLength:(NSUInteger)q_bytes
                                           options:MTLResourceStorageModeShared];
        if (!q_readback) return 0;
        [blit copyFromBuffer:obj.gqaTokenQ sourceOffset:0
                    toBuffer:q_readback destinationOffset:0
                        size:(NSUInteger)q_bytes];
    }
    if (k_out) {
        k_readback = [g_device newBufferWithLength:(NSUInteger)kv_bytes
                                           options:MTLResourceStorageModeShared];
        if (!k_readback) return 0;
        [blit copyFromBuffer:obj.gqaTokenK sourceOffset:0
                    toBuffer:k_readback destinationOffset:0
                        size:(NSUInteger)kv_bytes];
    }
    if (v_out) {
        v_readback = [g_device newBufferWithLength:(NSUInteger)kv_bytes
                                           options:MTLResourceStorageModeShared];
        if (!v_readback) return 0;
        [blit copyFromBuffer:obj.gqaTokenV sourceOffset:0
                    toBuffer:v_readback destinationOffset:0
                        size:(NSUInteger)kv_bytes];
    }
    if (gate_out) {
        gate_readback = [g_device newBufferWithLength:(NSUInteger)q_bytes
                                              options:MTLResourceStorageModeShared];
        if (!gate_readback) return 0;
        [blit copyFromBuffer:obj.gqaTokenGate sourceOffset:0
                    toBuffer:gate_readback destinationOffset:0
                        size:(NSUInteger)q_bytes];
    }
    [blit endEncoding];

    if (obj.gqaKvF16) {
        struct {
            uint32_t n;
            uint32_t n_kv_heads;
            uint32_t head_dim;
            uint32_t tail_row;
        } store_args = { kv_n, n_kv_heads, head_dim, pos % 32u };
        enc = qw3_metal_compute_encoder(cb);
        if (!enc) return 0;
        [enc setComputePipelineState:g_gqa_store_token_cache_f16_pipeline];
        [enc setBytes:&store_args length:sizeof(store_args) atIndex:0];
        [enc setBuffer:obj.gqaTokenK offset:0 atIndex:1];
        [enc setBuffer:obj.gqaTokenV offset:0 atIndex:2];
        [enc setBuffer:cache_k offset:cache_offset atIndex:3];
        [enc setBuffer:cache_v offset:cache_offset atIndex:4];
        [enc setBuffer:flash_tail offset:0 atIndex:5];
        NSUInteger threads = g_gqa_store_token_cache_f16_pipeline.maxTotalThreadsPerThreadgroup;
        if (threads > 256) threads = 256;
        [enc dispatchThreads:MTLSizeMake(kv_n, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        qw3_metal_end_compute_encoder(cb, enc);
    } else if (obj.gqaKvQ8) {
        struct {
            uint32_t n;
        } quant_args = { kv_n };
        enc = qw3_metal_compute_encoder(cb);
        if (!enc) return 0;
        [enc setComputePipelineState:g_gqa_kv_quant_q8_pipeline];
        [enc setBytes:&quant_args length:sizeof(quant_args) atIndex:0];
        [enc setBuffer:obj.gqaTokenK offset:0 atIndex:1];
        [enc setBuffer:obj.gqaTokenV offset:0 atIndex:2];
        [enc setBuffer:cache_k offset:cache_offset atIndex:3];
        [enc setBuffer:cache_v offset:cache_offset atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(kv_n / 32u, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        qw3_metal_end_compute_encoder(cb, enc);
    }

    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal session GQA project/cache command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    if (q_out) memcpy(q_out, q_readback.contents, (size_t)q_bytes);
    if (k_out) memcpy(k_out, k_readback.contents, (size_t)kv_bytes);
    if (v_out) memcpy(v_out, v_readback.contents, (size_t)kv_bytes);
    if (gate_out) memcpy(gate_out, gate_readback.contents, (size_t)q_bytes);
    return 1;
}

int qw3_metal_session_gqa_project_cache_typed(qw3_metal_session *s,
    uint64_t q_weight_offset, uint64_t k_weight_offset,
    uint64_t v_weight_offset, uint32_t q_weight_type,
    uint32_t k_weight_type, uint32_t v_weight_type, uint32_t n_embd,
    uint64_t q_norm_weight_offset, uint64_t k_norm_weight_offset,
    uint32_t qg_n, uint32_t q_n, uint32_t kv_n,
    uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
    uint32_t rope_dim, uint32_t layer_slot, uint32_t pos,
    float rope_theta, float eps,
    float *q_out, float *k_out, float *v_out, float *gate_out) {
    return qw3_metal_session_gqa_project_cache_typed_impl(
        s, q_weight_offset, k_weight_offset, v_weight_offset,
        q_weight_type, k_weight_type, v_weight_type, n_embd,
        q_norm_weight_offset, k_norm_weight_offset,
        qg_n, q_n, kv_n, n_heads, n_kv_heads, head_dim,
        rope_dim, layer_slot, pos, rope_theta, eps,
        q_out, k_out, v_out, gate_out, 0u, 0u);
}

int qw3_metal_session_gqa_project_cache_typed_prefill(qw3_metal_session *s,
    uint64_t q_weight_offset, uint64_t k_weight_offset,
    uint64_t v_weight_offset, uint32_t q_weight_type,
    uint32_t k_weight_type, uint32_t v_weight_type, uint32_t n_embd,
    uint64_t q_norm_weight_offset, uint64_t k_norm_weight_offset,
    uint32_t qg_n, uint32_t q_n, uint32_t kv_n,
    uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
    uint32_t rope_dim, uint32_t layer_slot, uint32_t pos,
    float rope_theta, float eps, uint32_t batch_row,
    uint32_t batch_mask) {
    if (!batch_mask || (batch_mask & ~7u)) return 0;
    return qw3_metal_session_gqa_project_cache_typed_impl(
        s, q_weight_offset, k_weight_offset, v_weight_offset,
        q_weight_type, k_weight_type, v_weight_type, n_embd,
        q_norm_weight_offset, k_norm_weight_offset,
        qg_n, q_n, kv_n, n_heads, n_kv_heads, head_dim,
        rope_dim, layer_slot, pos, rope_theta, eps,
        NULL, NULL, NULL, NULL, batch_row, batch_mask);
}

int qw3_metal_session_gqa_project_cache(qw3_metal_session *s,
                                        uint64_t q_weight_offset,
                                        uint64_t k_weight_offset,
                                        uint64_t v_weight_offset,
                                        uint64_t q_norm_weight_offset,
                                        uint64_t k_norm_weight_offset,
                                        uint32_t qg_n, uint32_t q_n,
                                        uint32_t kv_n, uint32_t n_heads,
                                        uint32_t n_kv_heads, uint32_t head_dim,
                                        uint32_t rope_dim, uint32_t layer_slot,
                                        uint32_t pos, float rope_theta, float eps,
                                        float *q_out, float *k_out,
                                        float *v_out, float *gate_out) {
    return qw3_metal_session_gqa_project_cache_typed(
        s, q_weight_offset, k_weight_offset, v_weight_offset,
        8u, 8u, 8u, QW3_METAL_N_EMBD,
        q_norm_weight_offset, k_norm_weight_offset,
        qg_n, q_n, kv_n, n_heads, n_kv_heads, head_dim,
        rope_dim, layer_slot, pos, rope_theta, eps,
        q_out, k_out, v_out, gate_out);
}

int qw3_metal_session_gqa_single_attn_out_typed(qw3_metal_session *s,
                                          uint64_t out_weight_offset,
                                          uint32_t out_weight_type,
                                          uint32_t n_heads,
                                          uint32_t n_kv_heads,
                                          uint32_t head_dim,
                                          uint32_t n_embd,
                                          float *out) {
    if (!s || !s->obj || n_heads == 0 || n_kv_heads == 0 ||
        head_dim == 0 || n_embd == 0 || (n_heads % n_kv_heads) != 0) {
        return 0;
    }
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    const uint32_t inner_n = n_heads * head_dim;
    const uint32_t kv_n = n_kv_heads * head_dim;
    const uint64_t inner_bytes = (uint64_t)inner_n * sizeof(float);
    const uint64_t kv_bytes = (uint64_t)kv_n * sizeof(float);
    if (!obj.gqaTokenGate || !obj.gqaTokenV || !obj.inner ||
        obj.gqaTokenGate.length < inner_bytes ||
        obj.gqaTokenV.length < kv_bytes ||
        obj.inner.length < inner_bytes) {
        return 0;
    }

    struct {
        uint32_t n_heads;
        uint32_t n_kv_heads;
        uint32_t head_dim;
    } args = { n_heads, n_kv_heads, head_dim };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    if (!enc) return 0;
    [enc setComputePipelineState:g_gqa_single_token_inner_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:obj.gqaTokenGate offset:0 atIndex:1];
    [enc setBuffer:obj.gqaTokenV offset:0 atIndex:2];
    [enc setBuffer:obj.inner offset:0 atIndex:3];
    NSUInteger threads = g_gqa_single_token_inner_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    [enc dispatchThreads:MTLSizeMake(inner_n, 1, 1)
    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal session GQA single-token inner command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }

    return qw3_metal_session_matvec_quant_inner_to_x1(
        s, out_weight_offset, out_weight_type, inner_n, n_embd, out);
}

int qw3_metal_session_gqa_single_attn_out(qw3_metal_session *s,
                                          uint64_t out_weight_offset,
                                          uint32_t n_heads,
                                          uint32_t n_kv_heads,
                                          uint32_t head_dim,
                                          uint32_t n_embd,
                                          float *out) {
    return qw3_metal_session_gqa_single_attn_out_typed(
        s, out_weight_offset, 8u,
        n_heads, n_kv_heads, head_dim, n_embd, out);
}

static int qw3_metal_session_try_gqa_grouped_flash_decode(
        QW3MetalSessionObj *obj, id<MTLBuffer> cache_k,
        id<MTLBuffer> cache_v, NSUInteger cache_offset,
        uint32_t n_ctx, uint32_t n_heads, uint32_t n_kv_heads,
        uint32_t head_dim) {
    static int s_grouped_env = -2;
    if (s_grouped_env == -2) {
        const char *env = getenv("QW3_METAL_GQA_FLASH_DECODE_GROUPED");
        if (env && env[0] && strcmp(env, "0") == 0) s_grouped_env = 0;
        else if (env && strcmp(env, "1") == 0) s_grouped_env = 1;
        else s_grouped_env = -1;
    }
    if (s_grouped_env == 0) return -1;
    if (!obj || !obj.gqaKvF16 || obj.gqaKvQ8 ||
        !g_gqa_flash_attn_external_enabled || n_ctx < 1024u ||
        head_dim != 256u || n_kv_heads == 0 ||
        n_heads % n_kv_heads != 0u || n_heads / n_kv_heads < 2u ||
        n_heads / n_kv_heads > 8u || !g_gqa_flash_group_reduce_pipeline) {
        return -1;
    }

    const uint32_t group_heads = n_heads / n_kv_heads;
    /* Sparse six-head tiles only repay grouped bulk work at long contexts.
     * Keep the existing decode path below 8K unless explicitly forced. */
    if (group_heads != 8u && n_ctx < 8192u && s_grouped_env != 1) return -1;
    const uint32_t chunk = 512u;
    const uint32_t n_bulk = n_ctx / chunk;
    const uint32_t tail_count = n_ctx - n_bulk * chunk;
    const uint32_t n_partials = n_bulk + (tail_count != 0u);
    const uint32_t kv_stride = n_kv_heads * head_dim;
    const uint32_t inner_n = n_heads * head_dim;
    const uint64_t partial_bytes =
        (uint64_t)n_partials * n_heads * (head_dim + 2u) * sizeof(float);
    if (n_bulk == 0 || n_partials > 256u ||
        !obj.gqaAttnPartial || obj.gqaAttnPartial.length < partial_bytes ||
        !obj.gqaTokenQ || !obj.gqaTokenGate || !obj.inner ||
        obj.gqaTokenQ.length < (uint64_t)inner_n * sizeof(float) ||
        obj.gqaTokenGate.length < (uint64_t)inner_n * sizeof(float) ||
        obj.inner.length < (uint64_t)inner_n * sizeof(float)) {
        return -1;
    }

    id<MTLComputePipelineState> bulk_pipeline =
        qw3_metal_gqa_flash_group_pipeline(kv_stride, 0);
    if (!bulk_pipeline || 128u > bulk_pipeline.maxTotalThreadsPerThreadgroup ||
        (tail_count != 0u &&
         256u > g_gqa_attend_n_split_partial_pipeline.maxTotalThreadsPerThreadgroup)) {
        return -1;
    }

    const NSUInteger padded_v = ((NSUInteger)head_dim + 63u) & ~(NSUInteger)63u;
    const NSUInteger shared_elems = 8u *
        ((NSUInteger)head_dim + 2u * padded_v + 2u * (2u * 64u));
    const NSUInteger shared_bytes =
        ((shared_elems * sizeof(uint16_t)) + 15u) & ~(NSUInteger)15u;

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    if (!cb) return 0;

    qw3_metal_flash_attn_args args = {
        .ne01 = (int32_t)group_heads,
        .ne02 = (int32_t)n_kv_heads,
        .ne03 = (int32_t)n_bulk,
        .nb01 = (uint64_t)head_dim * sizeof(float),
        .nb02 = (uint64_t)group_heads * head_dim * sizeof(float),
        .nb03 = 0,
        .ne11 = (int32_t)chunk,
        .ne_12_2 = (int32_t)n_kv_heads,
        .ne_12_3 = (int32_t)n_bulk,
        .ns10 = (int32_t)kv_stride,
        .nb11 = (uint64_t)kv_stride * sizeof(uint16_t),
        .nb12 = (uint64_t)head_dim * sizeof(uint16_t),
        .nb13 = (uint64_t)chunk * kv_stride * sizeof(uint16_t),
        .ns20 = (int32_t)kv_stride,
        .nb21 = (uint64_t)kv_stride * sizeof(uint16_t),
        .nb22 = (uint64_t)head_dim * sizeof(uint16_t),
        .nb23 = (uint64_t)chunk * kv_stride * sizeof(uint16_t),
        .ne31 = (int32_t)group_heads, .ne32 = 1, .ne33 = 1,
        .nb31 = sizeof(uint16_t),
        .nb32 = sizeof(uint16_t),
        .nb33 = sizeof(uint16_t),
        .ne1 = (int32_t)n_kv_heads,
        .ne2 = (int32_t)group_heads,
        .ne3 = (int32_t)n_bulk,
        .scale = 1.0f / sqrtf((float)head_dim),
        .max_bias = 0.0f, .m0 = 0.0f, .m1 = 0.0f,
        .n_head_log2 = 0, .logit_softcap = 0.0f,
    };

    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    if (!enc) return 0;
    [enc setComputePipelineState:bulk_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:obj.gqaTokenQ offset:0 atIndex:1];
    [enc setBuffer:cache_k offset:cache_offset atIndex:2];
    [enc setBuffer:cache_v offset:cache_offset atIndex:3];
    [enc setBuffer:obj.gqaTokenQ offset:0 atIndex:4];
    [enc setBuffer:obj.gqaTokenQ offset:0 atIndex:5];
    [enc setBuffer:obj.gqaTokenQ offset:0 atIndex:6];
    [enc setBuffer:obj.gqaTokenQ offset:0 atIndex:7];
    [enc setBuffer:obj.gqaAttnPartial offset:0 atIndex:8];
    [enc setThreadgroupMemoryLength:shared_bytes atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(1, n_kv_heads, n_bulk)
         threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    qw3_metal_end_compute_encoder(cb, enc);

    if (tail_count != 0u) {
        const uint64_t tail_cache_offset =
            (uint64_t)cache_offset +
            (uint64_t)n_bulk * chunk * kv_stride * sizeof(uint16_t);
        const uint64_t tail_output_offset =
            (uint64_t)n_bulk * n_heads * (head_dim + 2u) * sizeof(float);
        if (tail_cache_offset > (uint64_t)NSUIntegerMax ||
            tail_output_offset > (uint64_t)NSUIntegerMax) {
            return 0;
        }
        struct {
            uint32_t n_ctx;
            uint32_t n_heads;
            uint32_t n_kv_heads;
            uint32_t head_dim;
            uint32_t n_splits;
            uint32_t kv_type;
        } tail_args = {
            tail_count, n_heads, n_kv_heads, head_dim, 1u, 1u
        };

        enc = qw3_metal_compute_encoder(cb);
        if (!enc) return 0;
        [enc setComputePipelineState:g_gqa_attend_n_split_partial_pipeline];
        [enc setBytes:&tail_args length:sizeof(tail_args) atIndex:0];
        [enc setBuffer:obj.gqaTokenQ offset:0 atIndex:1];
        [enc setBuffer:cache_k offset:(NSUInteger)tail_cache_offset atIndex:2];
        [enc setBuffer:cache_v offset:(NSUInteger)tail_cache_offset atIndex:3];
        [enc setBuffer:obj.gqaAttnPartial
                 offset:(NSUInteger)tail_output_offset atIndex:4];
        [enc setBuffer:cache_k offset:(NSUInteger)tail_cache_offset atIndex:5];
        [enc setBuffer:cache_v offset:(NSUInteger)tail_cache_offset atIndex:6];
        [enc setThreadgroupMemoryLength:64u * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(n_kv_heads, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(head_dim, 1, 1)];
        qw3_metal_end_compute_encoder(cb, enc);
    }

    struct {
        uint32_t n_heads;
        uint32_t n_kv_heads;
        uint32_t head_dim;
        uint32_t n_partials;
        uint32_t n_bulk;
    } reduce_args = {
        n_heads, n_kv_heads, head_dim, n_partials, n_bulk
    };
    enc = qw3_metal_compute_encoder(cb);
    if (!enc) return 0;
    [enc setComputePipelineState:g_gqa_flash_group_reduce_pipeline];
    [enc setBytes:&reduce_args length:sizeof(reduce_args) atIndex:0];
    [enc setBuffer:obj.gqaAttnPartial offset:0 atIndex:1];
    [enc setBuffer:obj.gqaTokenGate offset:0 atIndex:2];
    [enc setBuffer:obj.inner offset:0 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(n_heads, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(head_dim, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);

    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    return 1;
}

static int qw3_metal_session_try_gqa_flash_decode(
        QW3MetalSessionObj *obj, id<MTLBuffer> cache_k,
        id<MTLBuffer> cache_v, id<MTLBuffer> flash_tail,
        NSUInteger cache_offset,
        uint32_t n_ctx, uint32_t n_heads, uint32_t n_kv_heads,
        uint32_t head_dim) {
    static int s_flash_decode_env = -1;
    if (s_flash_decode_env < 0) {
        const char *env = getenv("QW3_METAL_GQA_FLASH_DECODE");
        s_flash_decode_env = (env && env[0] && strcmp(env, "0") == 0) ? 0 : 1;
    }
    if (!obj || !obj.gqaKvF16 || obj.gqaKvQ8 ||
        !g_gqa_flash_attn_external_enabled || n_ctx < 1024u ||
        head_dim != 256u || n_heads == 0 || n_kv_heads == 0 ||
        (n_heads % n_kv_heads) != 0u || !s_flash_decode_env) {
        return -1;
    }

    const uint32_t ncpsg = 32u;
    const uint32_t nwg = n_ctx >= 8192u ? 16u : 32u;
    const uint32_t kv_stride = n_kv_heads * head_dim;
    const uint32_t inner_n = n_heads * head_dim;
    const int has_kvpad = (n_ctx % ncpsg) != 0u;
    int32_t nsg = 1;
    while (2u * nwg * (uint32_t)nsg * ncpsg < n_ctx && nsg < 4) nsg *= 2;

    id<MTLComputePipelineState> attn =
        qw3_metal_gqa_flash_decode_pipeline(kv_stride, has_kvpad, nsg, nwg);
    id<MTLComputePipelineState> reduce =
        qw3_metal_gqa_flash_decode_reduce_pipeline(nwg);
    if (!attn || !reduce || !g_gqa_flash_decode_gate_pipeline ||
        (has_kvpad && !flash_tail) ||
        (NSUInteger)nsg * 32u > attn.maxTotalThreadsPerThreadgroup ||
        1024u > reduce.maxTotalThreadsPerThreadgroup) {
        return -1;
    }

    const uint64_t temp_bytes =
        (uint64_t)n_heads * nwg * (head_dim + 2u) * sizeof(float);
    if (!obj.gqaAttnPartial || obj.gqaAttnPartial.length < temp_bytes ||
        !obj.inner || obj.inner.length < (uint64_t)inner_n * sizeof(float) ||
        !obj.gqaTokenQ || !obj.gqaTokenGate) {
        return 0;
    }

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    if (!cb) return 0;

    qw3_metal_flash_attn_args args = {
        .ne01 = 1,
        .ne02 = (int32_t)n_heads,
        .ne03 = 1,
        .nb01 = (uint64_t)inner_n * sizeof(float),
        .nb02 = (uint64_t)head_dim * sizeof(float),
        .nb03 = (uint64_t)inner_n * sizeof(float),
        .ne11 = (int32_t)n_ctx,
        .ne_12_2 = (int32_t)n_kv_heads,
        .ne_12_3 = 1,
        .ns10 = (int32_t)kv_stride,
        .nb11 = (uint64_t)kv_stride * sizeof(uint16_t),
        .nb12 = (uint64_t)head_dim * sizeof(uint16_t),
        .nb13 = (uint64_t)n_ctx * kv_stride * sizeof(uint16_t),
        .ns20 = (int32_t)kv_stride,
        .nb21 = (uint64_t)kv_stride * sizeof(uint16_t),
        .nb22 = (uint64_t)head_dim * sizeof(uint16_t),
        .nb23 = (uint64_t)n_ctx * kv_stride * sizeof(uint16_t),
        .ne31 = 1, .ne32 = 1, .ne33 = 1,
        .nb31 = sizeof(uint16_t),
        .nb32 = sizeof(uint16_t),
        .nb33 = sizeof(uint16_t),
        .ne1 = (int32_t)n_heads, .ne2 = 1, .ne3 = 1,
        .scale = 1.0f / sqrtf((float)head_dim),
        .max_bias = 0.0f, .m0 = 0.0f, .m1 = 0.0f,
        .n_head_log2 = 0, .logit_softcap = 0.0f,
    };
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    if (!enc) return 0;
    [enc setComputePipelineState:attn];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:obj.gqaTokenQ offset:0 atIndex:1];
    [enc setBuffer:cache_k offset:cache_offset atIndex:2];
    [enc setBuffer:cache_v offset:cache_offset atIndex:3];
    [enc setBuffer:obj.gqaTokenQ offset:0 atIndex:4];
    [enc setBuffer:obj.gqaTokenQ offset:0 atIndex:5];
    [enc setBuffer:has_kvpad ? flash_tail : obj.gqaTokenQ
             offset:0 atIndex:6];
    [enc setBuffer:obj.gqaAttnPartial offset:0 atIndex:7];
    const NSUInteger shared_half =
        ((NSUInteger)256u + 4u * ncpsg + 2u * 256u) * (NSUInteger)nsg;
    [enc setThreadgroupMemoryLength:shared_half * sizeof(uint16_t) atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(1, n_heads, nwg)
         threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
    qw3_metal_end_compute_encoder(cb, enc);

    struct { int32_t nrows; } reduce_args = { (int32_t)n_heads };
    enc = qw3_metal_compute_encoder(cb);
    if (!enc) return 0;
    [enc setComputePipelineState:reduce];
    [enc setBytes:&reduce_args length:sizeof(reduce_args) atIndex:0];
    [enc setBuffer:obj.gqaAttnPartial offset:0 atIndex:1];
    [enc setBuffer:obj.inner offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(n_heads, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(32, nwg, 1)];
    qw3_metal_end_compute_encoder(cb, enc);

    struct { uint32_t n; } gate_args = { inner_n };
    enc = qw3_metal_compute_encoder(cb);
    if (!enc) return 0;
    [enc setComputePipelineState:g_gqa_flash_decode_gate_pipeline];
    [enc setBytes:&gate_args length:sizeof(gate_args) atIndex:0];
    [enc setBuffer:obj.inner offset:0 atIndex:1];
    [enc setBuffer:obj.gqaTokenGate offset:0 atIndex:2];
    [enc dispatchThreads:MTLSizeMake(inner_n, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);

    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    return 1;
}

/* Preserve original kernels for every shape outside the validated 27B F16 path. */
static id<MTLComputePipelineState> qw3_metal_gqa_inner_pipeline(
        uint32_t kv_type, uint32_t n_heads, uint32_t n_kv_heads,
        uint32_t head_dim, NSUInteger *groups) {
    *groups = n_kv_heads;
    if (kv_type == 2u) return g_gqa_attend_n_q8_inner_pipeline;
    if (g_gqa_attend_n_inner_heads3_pipeline && kv_type == 1u &&
        n_heads == 24u && n_kv_heads == 4u && head_dim == 256u) {
        *groups = (NSUInteger)n_kv_heads * 2u;
        return g_gqa_attend_n_inner_heads3_pipeline;
    }
    return g_gqa_attend_n_inner_pipeline;
}

int qw3_metal_session_gqa_cached_attn_out_typed(qw3_metal_session *s,
                                          uint64_t out_weight_offset,
                                          uint32_t out_weight_type,
                                          uint32_t n_ctx,
                                          uint32_t layer_slot,
                                          uint32_t n_heads,
                                          uint32_t n_kv_heads,
                                          uint32_t head_dim,
                                          uint32_t n_embd,
                                          float *out) {
    if (!s || !s->obj || n_ctx == 0 || n_heads == 0 || n_kv_heads == 0 ||
        head_dim == 0 || n_embd == 0 || (n_heads % n_kv_heads) != 0) {
        return 0;
    }
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    QW3MetalSessionObj *obj = (__bridge QW3MetalSessionObj *)s->obj;
    if (n_ctx > obj.ctxSize) return 0;
    if (obj.gqaKvQ8 && (head_dim % 32u) != 0u) return 0;
    const uint32_t inner_n = n_heads * head_dim;
    const uint32_t kv_n = n_kv_heads * head_dim;
    const uint64_t inner_bytes = (uint64_t)inner_n * sizeof(float);
    const uint64_t kv_bytes = (uint64_t)kv_n * sizeof(float);
    const uint64_t cache_kv_bytes = obj.gqaKvQ8 ?
        (uint64_t)(kv_n / 32u) * 34ull :
        (obj.gqaKvF16 ? (uint64_t)kv_n * sizeof(uint16_t) : kv_bytes);
    const uint64_t cache_layer_bytes = (uint64_t)obj.ctxSize * cache_kv_bytes;
    const uint64_t cache_bytes = (uint64_t)n_ctx * cache_kv_bytes;
    id<MTLBuffer> cache_k = nil;
    id<MTLBuffer> cache_v = nil;
    NSUInteger cache_offset = 0;
    if (!obj.gqaTokenQ || !obj.gqaTokenGate ||
        !qw3_metal_gqa_layer_buffers(obj, layer_slot, cache_layer_bytes,
                                     &cache_k, &cache_v, &cache_offset) ||
        !obj.inner || obj.gqaTokenQ.length < inner_bytes ||
        obj.gqaTokenGate.length < inner_bytes ||
        cache_k.length < (uint64_t)cache_offset + cache_bytes ||
        cache_v.length < (uint64_t)cache_offset + cache_bytes ||
        obj.inner.length < inner_bytes) {
        return 0;
    }

    id<MTLBuffer> flash_tail =
        qw3_metal_gqa_flash_tail_buffer(obj, layer_slot);
    int flash_decode = qw3_metal_session_try_gqa_grouped_flash_decode(
        obj, cache_k, cache_v, cache_offset, n_ctx, n_heads,
        n_kv_heads, head_dim);
    if (flash_decode < 0) {
        flash_decode = qw3_metal_session_try_gqa_flash_decode(
            obj, cache_k, cache_v, flash_tail, cache_offset, n_ctx, n_heads,
            n_kv_heads, head_dim);
    }
    if (flash_decode == 0) return 0;

    struct {
        uint32_t n_ctx;
        uint32_t n_heads;
        uint32_t n_kv_heads;
        uint32_t head_dim;
        uint32_t kv_type;
    } args = { n_ctx, n_heads, n_kv_heads, head_dim, obj.gqaKvF16 ? 1u : 0u };

    int owned = 0;
    id<MTLCommandBuffer> cb = nil;
    if (flash_decode < 0) cb = qw3_metal_command_buffer(&owned);
    NSUInteger threads = ((NSUInteger)head_dim + 31u) & ~(NSUInteger)31u;
    if (threads < 32u) threads = 32u;
    if (threads > 256u) {
        return 0;
    }
    const BOOL split_attn = !obj.gqaKvQ8 && obj.gqaSplitAttn && n_ctx >= 1024u;
    const BOOL split_q8 = obj.gqaKvQ8 && obj.gqaSplitQ8 &&
        (n_ctx >= 256u || getenv("QW3_METAL_Q8_SPLIT_FORCE") != NULL);
    if (flash_decode > 0) {
        // The vector FlashAttention path has already produced gated obj.inner.
    } else if (split_attn) {
        uint32_t active_max_splits = obj.gqaMaxAttnSplits;
        if (active_max_splits > 32u && n_ctx < 2048u) {
            active_max_splits = 32u;
        } else if (active_max_splits > 64u && n_ctx < 4096u) {
            active_max_splits = 64u;
        } else if (active_max_splits > 128u && n_ctx < 16384u) {
            active_max_splits = 128u;
        }
        const uint32_t n_splits =
            n_ctx < active_max_splits ? n_ctx : active_max_splits;
        const uint64_t split_bytes =
            (uint64_t)n_splits * n_heads * (head_dim + 2u) * sizeof(float);
        if (!obj.gqaAttnPartial || obj.gqaAttnPartial.length < split_bytes ||
            threads > g_gqa_attend_n_split_partial_pipeline.maxTotalThreadsPerThreadgroup ||
            threads > g_gqa_attend_n_split_reduce_pipeline.maxTotalThreadsPerThreadgroup) {
            return 0;
        }
        struct {
            uint32_t n_ctx;
            uint32_t n_heads;
            uint32_t n_kv_heads;
            uint32_t head_dim;
            uint32_t n_splits;
            uint32_t kv_type;
        } split_args = {
            n_ctx, n_heads, n_kv_heads, head_dim, n_splits,
            obj.gqaKvF16 ? 1u : 0u
        };
        id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
        if (!enc) return 0;
        [enc setComputePipelineState:g_gqa_attend_n_split_partial_pipeline];
        [enc setBytes:&split_args length:sizeof(split_args) atIndex:0];
        [enc setBuffer:obj.gqaTokenQ offset:0 atIndex:1];
        [enc setBuffer:cache_k offset:cache_offset atIndex:2];
        [enc setBuffer:cache_v offset:cache_offset atIndex:3];
        [enc setBuffer:obj.gqaAttnPartial offset:0 atIndex:4];
        [enc setBuffer:cache_k offset:cache_offset atIndex:5];
        [enc setBuffer:cache_v offset:cache_offset atIndex:6];
        [enc setThreadgroupMemoryLength:64u * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(n_kv_heads * n_splits, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        qw3_metal_end_compute_encoder(cb, enc);

        enc = qw3_metal_compute_encoder(cb);
        if (!enc) return 0;
        [enc setComputePipelineState:g_gqa_attend_n_split_reduce_pipeline];
        [enc setBytes:&split_args length:sizeof(split_args) atIndex:0];
        [enc setBuffer:obj.gqaTokenGate offset:0 atIndex:1];
        [enc setBuffer:obj.gqaAttnPartial offset:0 atIndex:2];
        [enc setBuffer:obj.inner offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(n_heads, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        qw3_metal_end_compute_encoder(cb, enc);
    } else if (split_q8) {
        uint32_t active_max_splits = obj.gqaMaxQ8Splits;
        if (active_max_splits > 32u && n_ctx < 2048u) {
            active_max_splits = 32u;
        } else if (active_max_splits > 64u && n_ctx < 4096u) {
            active_max_splits = 64u;
        } else if (active_max_splits > 128u && n_ctx < 16384u) {
            active_max_splits = 128u;
        }
        const uint32_t n_splits =
            n_ctx < active_max_splits ? n_ctx : active_max_splits;
        const uint64_t split_bytes =
            (uint64_t)n_splits * n_heads * (head_dim + 2u) * sizeof(float);
        if (!obj.gqaAttnPartial || obj.gqaAttnPartial.length < split_bytes ||
            threads > g_gqa_attend_n_q8_split_partial_pipeline.maxTotalThreadsPerThreadgroup ||
            threads > g_gqa_attend_n_q8_split_reduce_pipeline.maxTotalThreadsPerThreadgroup) {
            return 0;
        }
        struct {
            uint32_t n_ctx;
            uint32_t n_heads;
            uint32_t n_kv_heads;
            uint32_t head_dim;
            uint32_t n_splits;
        } split_args = { n_ctx, n_heads, n_kv_heads, head_dim, n_splits };
        id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
        if (!enc) return 0;
        [enc setComputePipelineState:g_gqa_attend_n_q8_split_partial_pipeline];
        [enc setBytes:&split_args length:sizeof(split_args) atIndex:0];
        [enc setBuffer:obj.gqaTokenQ offset:0 atIndex:1];
        [enc setBuffer:cache_k offset:cache_offset atIndex:2];
        [enc setBuffer:cache_v offset:cache_offset atIndex:3];
        [enc setBuffer:obj.gqaAttnPartial offset:0 atIndex:4];
        [enc setThreadgroupMemoryLength:64u * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(n_kv_heads * n_splits, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        qw3_metal_end_compute_encoder(cb, enc);

        enc = qw3_metal_compute_encoder(cb);
        if (!enc) return 0;
        [enc setComputePipelineState:g_gqa_attend_n_q8_split_reduce_pipeline];
        [enc setBytes:&split_args length:sizeof(split_args) atIndex:0];
        [enc setBuffer:obj.gqaTokenGate offset:0 atIndex:1];
        [enc setBuffer:obj.gqaAttnPartial offset:0 atIndex:2];
        [enc setBuffer:obj.inner offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(n_heads, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        qw3_metal_end_compute_encoder(cb, enc);
    } else {
        id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
        if (!enc) return 0;
        NSUInteger groups = 0;
        id<MTLComputePipelineState> pipeline = qw3_metal_gqa_inner_pipeline(
            obj.gqaKvQ8 ? 2u : obj.gqaKvF16 ? 1u : 0u,
            n_heads, n_kv_heads, head_dim, &groups);
        if (threads > pipeline.maxTotalThreadsPerThreadgroup) {
            qw3_metal_end_compute_encoder(cb, enc);
            return 0;
        }
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:obj.gqaTokenQ offset:0 atIndex:1];
        [enc setBuffer:obj.gqaTokenGate offset:0 atIndex:2];
        [enc setBuffer:cache_k offset:cache_offset atIndex:3];
        [enc setBuffer:cache_v offset:cache_offset atIndex:4];
        [enc setBuffer:obj.inner offset:0 atIndex:5];
        if (!obj.gqaKvQ8) {
            [enc setBuffer:cache_k offset:cache_offset atIndex:6];
            [enc setBuffer:cache_v offset:cache_offset atIndex:7];
        }
        [enc setThreadgroupMemoryLength:64u * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        qw3_metal_end_compute_encoder(cb, enc);
    }
    if (flash_decode < 0 &&
        !qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (flash_decode < 0 && cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal session GQA cached attention command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }

    return qw3_metal_session_matvec_quant_inner_to_x1(
        s, out_weight_offset, out_weight_type, inner_n, n_embd, out);
}

int qw3_metal_session_gqa_cached_attn_out(qw3_metal_session *s,
                                          uint64_t out_weight_offset,
                                          uint32_t n_ctx,
                                          uint32_t layer_slot,
                                          uint32_t n_heads,
                                          uint32_t n_kv_heads,
                                          uint32_t head_dim,
                                          uint32_t n_embd,
                                          float *out) {
    return qw3_metal_session_gqa_cached_attn_out_typed(
        s, out_weight_offset, 8u, n_ctx, layer_slot,
        n_heads, n_kv_heads, head_dim, n_embd, out);
}

int qw3_metal_init(void) {
    if (g_initialized) return 1;

    g_device = MTLCreateSystemDefaultDevice();
    if (!g_device) {
        NSArray<id<MTLDevice>> *devices = MTLCopyAllDevices();
        if (devices.count > 0) {
            g_device = devices[0];
            fprintf(stderr,
                    "qw3: Metal default device unavailable, using first listed device (%lu total)\n",
                    (unsigned long)devices.count);
        }
    }
    if (!g_device) {
        fprintf(stderr, "qw3: Metal device unavailable\n");
        return 0;
    }

    const char *name = g_device.name ? [g_device.name UTF8String] : "unknown Metal device";
    snprintf(g_device_name, sizeof(g_device_name), "%s", name);
    fprintf(stderr, "qw3: Metal device %s\n", qw3_metal_device_name());
    qw3_metal_detect_metal4_features();

    g_queue = [g_device newCommandQueue];
    if (!g_queue) {
        fprintf(stderr, "qw3: Metal command queue creation failed\n");
        g_device = nil;
        return 0;
    }
    g_model_buffers = [[NSMutableArray alloc] init];
    g_pending_cbs = [[NSMutableArray alloc] init];
    if (!qw3_metal_compile_kernels()) {
        g_model_buffers = nil;
        g_pending_cbs = nil;
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    g_initialized = 1;
    if (g_metal4_tensor_api_enabled) {
        fprintf(stderr, "qw3: Metal 4 tensor API available for Tensor kernels\n");
    }
    return 1;
}

void qw3_metal_cleanup(void) {
    if (g_batch_cb) {
        qw3_metal_close_batch_encoder();
        [g_batch_cb commit];
        [g_batch_cb waitUntilCompleted];
        g_batch_cb = nil;
    }
    (void)qw3_metal_wait_pending_command_buffers("cleanup");
    g_pending_cbs = nil;
    [g_model_buffers removeAllObjects];
    g_model_buffers = nil;
    [g_model_temp_buffers removeAllObjects];
    g_model_temp_buffers = nil;
    g_iq3s_kgrid_buffer = nil;
    g_iq3s_expanded_kgrid_buffer = nil;
    g_iq_signs_buffer = nil;
    g_iq1_grid_buffer = nil;
    g_matvec_iq1_pipeline = nil;
    g_matvec_iq1_add_x0_pipeline = nil;
    g_matmul_iq1_mpp_pipeline = nil;
    g_matmul_iq1_mpp_staged128_pipeline = nil;
    g_iq2xxs_kgrid_buffer = nil;
    g_iq2xs_kgrid_buffer = nil;
    g_iq2s_kgrid_buffer = nil;
    g_iq3xxs_kgrid_buffer = nil;
    g_rmsnorm_plain_pipeline = nil;
    g_rmsnorm_weight_f32_pipeline = nil;
    g_rmsnorm_weight_f32_rows_pipeline = nil;
    g_rmsnorm_weight_f32_rows_to_out_pipeline = nil;
    g_embed_q8_0_pipeline = nil;
    g_embed_q8_0_batch_pipeline = nil;
    g_embed_q3_k_pipeline = nil;
    g_embed_q3_k_batch_pipeline = nil;
    g_matvec_q8_0_pipeline = nil;
    g_matmul_q8_0_batch4_pipeline = nil;
    g_matmul_q8_0_mm_pipeline = nil;
    g_matmul_q8_0_mm_bc_pipeline = nil;
    g_matmul_q8_0_nax_pipeline = nil;
    g_matmul_q8_0_nax_n64_pipeline = nil;
    g_matmul_q8_0_nax_n128_pipeline = nil;
    g_matvec_q8_0_pair_pipeline = nil;
    g_matvec_q8_0_pair_silu_pipeline = nil;
    g_shared_gate_up_silu_pipeline = nil;
    g_matvec_q8_0_inner_scale_add_x0_pipeline = nil;
    g_matvec_iq4_xs_pipeline = nil;
    g_matvec_iq4_xs_pair_pipeline = nil;
    g_matvec_q5_k_pipeline = nil;
    g_matvec_q2_k_pipeline = nil;
    g_matvec_q2_k_fast_pipeline = nil;
    g_matvec_q2_k_add_x0_fast_pipeline = nil;
    g_matmul_q2_k_batch4_pipeline = nil;
    g_matmul_q2_k_mpp_pipeline = nil;
    g_matmul_q2_k_mpp_staged128_pipeline = nil;
    g_matvec_q4_k_pipeline = nil;
    g_matvec_q4_k_words_pipeline = nil;
    g_matvec_q4_k_fast_pipeline = nil;
    g_matvec_q4_k_add_x0_fast_pipeline = nil;
    g_dense_q4_words = 0;
    g_matvec_q3_k_pipeline = nil;
    g_matmul_q3_k_batch4_pipeline = nil;
    g_matmul_q3_k_mpp_pipeline = nil;
    g_matmul_q3_k_mpp_staged128_pipeline = nil;
    g_matmul_q4_q5_k_mpp_pipeline = nil;
    g_matmul_q4_q5_k_mpp_staged128_pipeline = nil;
    g_matvec_iq4_nl_pipeline = nil;
    g_matmul_iq4_nl_mpp_pipeline = nil;
    g_matvec_iq2_xs_pipeline = nil;
    g_matvec_iq2_xs_sg8_pipeline = nil;
    g_matvec_iq2_xs_add_x0_sg8_pipeline = nil;
    g_matvec_iq2_s_sg8_pipeline = nil;
    g_matvec_iq2_s_add_x0_sg8_pipeline = nil;
    g_dense_iq2_simdgroups = 2u;
    g_matvec_iq2_xxs_pipeline = nil;
    g_matvec_iq2_xxs_sg8_pipeline = nil;
    g_matvec_iq2_xxs_add_x0_sg8_pipeline = nil;
    g_matmul_iq2_xs_mpp_pipeline = nil;
    g_matmul_iq2_xs_mpp_staged128_pipeline = nil;
    g_matmul_iq2_xxs_mpp_pipeline = nil;
    g_matmul_iq2_xxs_mpp_staged128_pipeline = nil;
    g_matvec_iq2_s_pipeline = nil;
    g_matmul_iq2_s_batch4_pipeline = nil;
    g_matmul_iq2_s_mpp_pipeline = nil;
    g_matmul_iq2_s_mpp_staged128_pipeline = nil;
    g_matvec_iq3_xxs_pipeline = nil;
    g_matvec_iq3_xxs_sg8_pipeline = nil;
    g_matvec_iq3_xxs_add_x0_sg8_pipeline = nil;
    g_matmul_iq3_xxs_batch4_pipeline = nil;
    g_matmul_iq3_xxs_short_pipeline = nil;
    g_matmul_iq2_s_short_pipeline = nil;
    g_matmul_iq3_xxs_mpp_pipeline = nil;
    g_matmul_iq3_xxs_mpp_staged128_pipeline = nil;
    g_matvec_q6_k_pipeline = nil;
    g_matmul_q6_k_mpp_pipeline = nil;
    g_matmul_q6_k_mpp_staged128_pipeline = nil;
    g_matvec_iq4_xs_pair_swiglu_pipeline = nil;
    g_matvec_iq4_xs_add_x0_pipeline = nil;
    g_matvec_q6_k_add_x0_pipeline = nil;
    g_matvec_iq4_xs_swiglu_add_x0_pipeline = nil;
    g_matvec_q6_k_swiglu_add_x0_pipeline = nil;
    g_matvec_iq3_s_pipeline = nil;
    g_matvec_iq3_s_sg8_pipeline = nil;
    g_matvec_iq3_s_add_x0_pipeline = nil;
    g_matvec_iq3_s_pair_pipeline = nil;
    g_matvec_pair_iq3xxs_iq3xxs_swiglu_pipeline = nil;
    g_matvec_pair_iq3xxs_iq3xxs_split_pipeline = nil;
    g_matvec_pair_iq3xxs_iq3s_swiglu_pipeline = nil;
    g_matvec_pair_iq3xxs_iq3s_split_pipeline = nil;
    g_matvec_pair_iq3s_iq3s_swiglu_pipeline = nil;
    g_matvec_pair_iq3s_iq3s_split_pipeline = nil;
    g_matvec_pair_iq2s_iq2s_swiglu_pipeline = nil;
    g_matvec_pair_iq2s_iq2s_split_pipeline = nil;
    g_matvec_pair_iq2s_iq3xxs_swiglu_pipeline = nil;
    g_matvec_pair_iq2s_iq3xxs_split_pipeline = nil;
    g_matvec_pair_iq2s_iq3s_swiglu_pipeline = nil;
    g_matvec_pair_iq2s_iq3s_split_pipeline = nil;
    g_matvec_pair_iq2xxs_iq2xxs_swiglu_pipeline = nil;
    g_matvec_pair_iq2xxs_iq2xs_swiglu_pipeline = nil;
    g_matvec_pair_iq2xxs_iq2s_swiglu_pipeline = nil;
    g_matvec_pair_iq2xxs_iq2s_split_pipeline = nil;
    g_matvec_pair_iq2xxs_iq3xxs_swiglu_pipeline = nil;
    g_matvec_pair_iq2xxs_iq3xxs_split_pipeline = nil;
    g_matvec_pair_iq2xs_iq2xs_swiglu_pipeline = nil;
    g_matvec_pair_iq2xs_iq2s_swiglu_pipeline = nil;
    g_matvec_pair_iq2xs_iq3xxs_swiglu_pipeline = nil;
    g_matmul_iq3_s_mpp_pipeline = nil;
    g_matmul_iq4_xs_mpp_pipeline = nil;
    g_matmul_iq3_s_mpp_staged128_pipeline = nil;
    g_matmul_iq3_s_mpp_staged128_k64_pipeline = nil;
    g_matmul_iq4_xs_mpp_staged128_pipeline = nil;
    g_rmsnorm_weight_f32_rows_to_f16_pipeline = nil;
    g_residual_rmsnorm_batch_update_x0_f16_pipeline = nil;
    g_silu_mul_to_f16_pipeline = nil;
    g_matmul_q8_0_nax_f16_pipeline = nil;
    g_matmul_q8_0_nax_n64_f16_pipeline = nil;
    g_matmul_q8_0_nax_n128_f16_pipeline = nil;
    g_matmul_q2_k_mpp_staged128_f16_pipeline = nil;
    g_matmul_q3_k_mpp_staged128_f16_pipeline = nil;
    g_matmul_q4_q5_k_mpp_staged128_f16_pipeline = nil;
    g_matmul_q6_k_mpp_staged128_f16_pipeline = nil;
    g_matmul_iq1_mpp_staged128_f16_pipeline = nil;
    g_matmul_iq2_xxs_mpp_staged128_f16_pipeline = nil;
    g_matmul_iq2_xs_mpp_staged128_f16_pipeline = nil;
    g_matmul_iq2_s_mpp_staged128_f16_pipeline = nil;
    g_matmul_iq3_xxs_mpp_staged128_f16_pipeline = nil;
    g_matmul_iq3_s_mpp_staged128_k64_f16_pipeline = nil;
    g_matmul_iq4_xs_mpp_staged128_f16_pipeline = nil;
    g_iq3xxs_expanded_kgrid_buffer = nil;
    g_moe_iq3_s_pair_batch_pipeline = nil;
    g_moe_down_iq4_xs_batch_pipeline = nil;
    g_moe_down_iq4_xs_pair_pipeline = nil;
    g_moe_down_iq4_xs_batch_reduce_pipeline = nil;
    g_moe_down_q6_k_batch_pipeline = nil;
    g_moe_reduce_batch_pipeline = nil;
    g_moe_iq3_s_prefill_batch_pipeline = nil;
    g_moe_down_iq4_xs_prefill_reduce_pipeline = nil;
    g_moe_down_q6_k_prefill_reduce_pipeline = nil;
    g_moe_topk_expert_map_pipeline = nil;
    g_moe_iq3_s_prefill_mapped_pipeline = nil;
    g_moe_iq3_s_prefill_mapped_mpp_pipeline = nil;
    g_moe_iq3_s_prefill_pair_mapped_pipeline = nil;
    g_moe_iq3_s_prefill_pair_mapped_mpp_pipeline = nil;
    g_moe_swiglu_slots_to_hidden_pipeline = nil;
    g_moe_swiglu_slots_to_mid_f32_pipeline = nil;
    g_moe_swiglu_slots_to_hidden_f16_pipeline = nil;
    g_moe_down_iq4_xs_prefill_mapped_pipeline = nil;
    g_moe_down_iq4_xs_prefill_mapped_mid_f32_pipeline = nil;
    g_moe_down_iq4_xs_prefill_mapped_mid_f32_mpp_pipeline = nil;
    g_moe_down_iq4_xs_prefill_mapped_f16_pipeline = nil;
    g_moe_down_iq4_xs_prefill_mapped_f16_mpp_pipeline = nil;
    g_moe_down_q6_k_prefill_mapped_pipeline = nil;
    g_moe_down_q6_k_prefill_mapped_mpp_pipeline = nil;
    g_moe_down_prefill_reduce_slots_pipeline = nil;
    g_matvec_f32_pipeline = nil;
    g_matvec_f32_pair_pipeline = nil;
    g_matvec_f32_fast_pipeline = nil;
    g_matmul_f32_batch4_pipeline = nil;
    g_matmul_f32_pair_batch4_pipeline = nil;
    g_deltanet_conv1d_zero_pipeline = nil;
    g_deltanet_conv1d_step_pipeline = nil;
    g_deltanet_conv1d_batch_pipeline = nil;
    g_deltanet_conv1d_batch_state_pipeline = nil;
    g_l2norm_heads_pipeline = nil;
    g_l2norm_qk_decode_pipeline = nil;
    g_l2norm_qk_batch_pipeline = nil;
    g_gqa_q_norm_gate_pipeline = nil;
    g_gqa_k_norm_pipeline = nil;
    g_gqa_q_norm_gate_rope_decode_pipeline = nil;
    g_gqa_k_norm_rope_store_f16_decode_pipeline = nil;
    g_gqa_q_norm_gate_batch_pipeline = nil;
    g_gqa_k_norm_batch_pipeline = nil;
    g_gqa_q_norm_gate_rope_batch_pipeline = nil;
    g_gqa_k_norm_rope_batch_pipeline = nil;
    g_rope_heads_pipeline = nil;
    g_rope_heads_batch_pipeline = nil;
    g_gqa_single_token_inner_pipeline = nil;
    g_gqa_attend2_inner_pipeline = nil;
    g_gqa_attend_n_inner_pipeline = nil;
    g_gqa_attend_n_inner_heads3_pipeline = nil;
    g_gqa_prefill_attend_inner_pipeline = nil;
    g_gqa_prefill_write_cache_pipeline = nil;
    g_gqa_prefill_cached_attend_inner_pipeline = nil;
    g_gqa_prefill_cached_attend_block2_pipeline = nil;
    g_gqa_prefill_cached_attend_block4_pipeline = nil;
    g_gqa_prefill_cached_attend_src8_pipeline = nil;
    g_gqa_flash_gate_pipeline = nil;
    g_gqa_flash_causal_mask_pipeline = nil;
    g_gqa_flash_pad_pipeline = nil;
    g_gqa_flash_blk_pipeline = nil;
    g_gqa_flash_attn_pipeline = nil;
    g_gqa_flash_decode_pad_pipeline = nil;
    g_gqa_flash_decode_gate_pipeline = nil;
    g_gqa_flash_group_reduce_pipeline = nil;
    for (int pad = 0; pad < 2; pad++) {
        g_gqa_flash_group_pipelines[pad] = nil;
        g_gqa_flash_group_pipeline_strides[pad] = 0;
        g_gqa_flash_group_pipeline_unavailable[pad] = 0;
    }
    for (int pad = 0; pad < 2; pad++) {
        for (int nsg = 0; nsg < 3; nsg++) {
            for (int nwg = 0; nwg < 2; nwg++) {
                g_gqa_flash_decode_pipelines[pad][nsg][nwg] = nil;
                g_gqa_flash_decode_pipeline_strides[pad][nsg][nwg] = 0;
                g_gqa_flash_decode_pipeline_unavailable[pad][nsg][nwg] = 0;
            }
        }
    }
    g_gqa_flash_decode_reduce_pipelines[0] = nil;
    g_gqa_flash_decode_reduce_pipelines[1] = nil;
    g_gqa_store_token_cache_f16_pipeline = nil;
    g_gqa_kv_quant_q8_pipeline = nil;
    g_gqa_attend_n_q8_inner_pipeline = nil;
    g_gqa_attend_n_split_partial_pipeline = nil;
    g_gqa_attend_n_split_reduce_pipeline = nil;
    g_gqa_attend_n_q8_split_partial_pipeline = nil;
    g_gqa_attend_n_q8_split_reduce_pipeline = nil;
    g_deltanet_recur_zero_pipeline = nil;
    g_deltanet_recur_pipeline = nil;
    g_deltanet_recur_scratch_gates_pipeline = nil;
    g_deltanet_prepare_scratch_gates_pipeline = nil;
    g_deltanet_recur_scratch_gates_tiled_pipeline = nil;
    g_deltanet_fused_gdn_scratch_pipeline = nil;
    g_deltanet_fused_gdn_cache64_pipeline = nil;
    g_deltanet_batch_fused_gdn_pipeline = nil;
    g_deltanet_batch_recur_tiled_pipeline = nil;
    g_deltanet_batch_recur_packed8_pipeline = nil;
    g_deltanet_batch_prep_gates_pipeline = nil;
    g_deltanet_batch_recur_packed8_precomp_pipeline = nil;
    g_deltanet_batch_recur_wy32_pipeline = nil;
    g_dense_ffn_gu_pipelines = nil;
    g_deltanet_batch_recur_tiled2_pipeline = nil;
    g_deltanet_batch_recur_tiled4_pipeline = nil;
    g_deltanet_batch_gated_rmsnorm_pipeline = nil;
    g_deltanet_gated_rmsnorm_pipeline = nil;
    g_residual_rmsnorm_weight_f32_pipeline = nil;
    g_residual_rmsnorm_update_x0_pipeline = nil;
    g_residual_rmsnorm_batch_update_x0_pipeline = nil;
    g_silu_mul_pipeline = nil;
    g_round_f16_inplace_pipeline = nil;
    g_scale_pipeline = nil;
    g_argmax_blocks_pipeline = nil;
    g_argmax_penalty_blocks_pipeline = nil;
    g_topk_penalty_blocks_pipeline = nil;
    g_add_moe_to_x0_pipeline = nil;
    g_silu_mul_offsets_pipeline = nil;
    g_silu_mul_rows_offsets_pipeline = nil;
    g_scale_x1_scalar_add_x0_pipeline = nil;
    g_scale_x1_add_x0_pipeline = nil;
    g_scale_scratch_add_x0_pipeline = nil;
    g_sigmoid_scale_scratch_add_x0_rows_pipeline = nil;
    g_router_top8_pipeline = nil;
    g_router_top8_batch_pipeline = nil;
    g_matvec_iq3_s_expert_slot_pipeline = nil;
    g_matvec_iq3_s_expert_slot_pair_pipeline = nil;
    g_matvec_iq4_xs_expert_slot_pipeline = nil;
    g_matvec_q6_k_expert_slot_pipeline = nil;
    g_scale_scratch_add_x0_slot_pipeline = nil;
    g_library = nil;
    g_queue = nil;
    g_device = nil;
    g_batch_enc = nil;
    g_model_map_ptr = NULL;
    g_model_map_size = 0;
    g_model_offset = 0;
    g_model_size = 0;
    g_model_view_count = 0;
    memset(g_model_view_ptrs, 0, sizeof(g_model_view_ptrs));
    memset(g_model_view_offsets, 0, sizeof(g_model_view_offsets));
    memset(g_model_view_sizes, 0, sizeof(g_model_view_sizes));
    g_device_name[0] = '\0';
    g_metal4_runtime_available = 0;
    g_metal4_family_supported = 0;
    g_metal4_queue_supported = 0;
    g_metal4_m5_neural_accelerators_hint = 0;
    g_metal4_tensor_api_enabled = 0;
    g_metal4_tensor_api_compile_supported = 0;
    g_initialized = 0;
}

int qw3_metal_release_model_views(void) {
    @autoreleasepool {
        if (!g_initialized) return 1;
        if (!qw3_metal_synchronize()) return 0;
        [g_model_buffers removeAllObjects];
        [g_model_temp_buffers removeAllObjects];
        g_model_view_count = 0;
        g_model_map_ptr = NULL;
        g_model_map_size = 0;
        g_model_offset = 0;
        g_model_size = 0;
        memset(g_model_view_ptrs, 0, sizeof(g_model_view_ptrs));
        memset(g_model_view_offsets, 0, sizeof(g_model_view_offsets));
        memset(g_model_view_sizes, 0, sizeof(g_model_view_sizes));
        return 1;
    }
}

int qw3_metal_set_model_map_range(const void *model_map, uint64_t model_size,
                                  uint64_t map_offset, uint64_t map_size) {
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!model_map || map_offset > model_size || map_size > model_size - map_offset) {
        fprintf(stderr, "qw3: invalid Metal model map range\n");
        return 0;
    }

    const uint64_t page = (uint64_t)getpagesize();
    const uintptr_t base = (uintptr_t)model_map;
    if ((base & (uintptr_t)(page - 1)) != 0) {
        fprintf(stderr, "qw3: Metal model mmap base is not page aligned\n");
        return 0;
    }

    const uint64_t page_offset = map_offset & ~(page - 1);
    const uint64_t leading = map_offset - page_offset;
    const uint64_t mapped_size = round_up_u64(leading + map_size, page);
    uint64_t max_buffer = (uint64_t)[g_device maxBufferLength] & ~(page - 1);
    if (max_buffer < page) {
        fprintf(stderr, "qw3: Metal maxBufferLength is too small\n");
        return 0;
    }

    [g_model_buffers removeAllObjects];
    [g_model_temp_buffers removeAllObjects];
    uint64_t done = 0;
    uint32_t n_views = 0;
    while (done < mapped_size) {
        uint64_t view_size = mapped_size - done;
        if (view_size > max_buffer) view_size = max_buffer;

        id<MTLBuffer> buffer = [g_device newBufferWithBytesNoCopy:(void *)(base + page_offset + done)
                                                           length:(NSUInteger)view_size
                                                          options:MTLResourceStorageModeShared
                                                      deallocator:nil];
        if (!buffer) {
            fprintf(stderr,
                    "qw3: Metal could not wrap GGUF view %u at %.2f GiB size %.2f GiB\n",
                    n_views,
                    (double)(page_offset + done) / (1024.0 * 1024.0 * 1024.0),
                    (double)view_size / (1024.0 * 1024.0 * 1024.0));
            [g_model_buffers removeAllObjects];
            return 0;
        }
        buffer.label = [NSString stringWithFormat:@"qw3_model_view_%u", n_views];
        [g_model_buffers addObject:buffer];
        if (n_views < 32) {
            g_model_view_ptrs[n_views] = (const uint8_t *)(base + page_offset + done);
            g_model_view_offsets[n_views] = page_offset + done;
            g_model_view_sizes[n_views] = view_size;
        }
        done += view_size;
        n_views++;
    }
    g_model_map_ptr = model_map;
    g_model_map_size = model_size;
    g_model_offset = page_offset;
    g_model_size = mapped_size;
    g_model_view_count = n_views > 32 ? 32 : n_views;

    fprintf(stderr,
            "qw3: Metal model mapped %.2f MiB from GGUF offset %.2f MiB in %u view(s)\n",
            (double)g_model_size / (1024.0 * 1024.0),
            (double)g_model_offset / (1024.0 * 1024.0),
            n_views);
    return 1;
}

int qw3_metal_rmsnorm_plain(const float *x, float *out, uint32_t n, float eps) {
    if (!x || !out || n == 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    const NSUInteger bytes = (NSUInteger)n * sizeof(float);
    id<MTLBuffer> xb = [g_device newBufferWithBytes:x
                                             length:bytes
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> yb = [g_device newBufferWithLength:bytes
                                             options:MTLResourceStorageModeShared];
    if (!xb || !yb) {
        fprintf(stderr, "qw3: Metal rmsnorm buffer allocation failed\n");
        return 0;
    }

    struct {
        uint32_t n;
        float eps;
    } args = { n, eps };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_rmsnorm_plain_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:xb offset:0 atIndex:1];
    [enc setBuffer:yb offset:0 atIndex:2];
    [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    NSUInteger threads = g_rmsnorm_plain_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    if (threads < 32) threads = 32;
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal rmsnorm command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }

    memcpy(out, yb.contents, bytes);
    return 1;
}

int qw3_metal_rmsnorm_weight_f32(const float *x, uint64_t weight_offset,
                                 float *out, uint32_t n, float eps) {
    if (!x || !out || n == 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    const uint64_t weight_bytes = (uint64_t)n * sizeof(float);
    if (!g_model_map_ptr || weight_offset > g_model_map_size ||
        weight_bytes > g_model_map_size - weight_offset) {
        fprintf(stderr, "qw3: Metal RMSNorm weight is outside mapped model\n");
        return 0;
    }
    id<MTLBuffer> wb = [g_device newBufferWithBytes:(const uint8_t *)g_model_map_ptr + weight_offset
                                             length:(NSUInteger)weight_bytes
                                            options:MTLResourceStorageModeShared];

    const NSUInteger bytes = (NSUInteger)n * sizeof(float);
    id<MTLBuffer> xb = [g_device newBufferWithBytes:x
                                             length:bytes
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> yb = [g_device newBufferWithLength:bytes
                                             options:MTLResourceStorageModeShared];
    if (!xb || !yb) {
        fprintf(stderr, "qw3: Metal weighted RMSNorm buffer allocation failed\n");
        return 0;
    }

    struct {
        uint32_t n;
        float eps;
    } args = { n, eps };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_rmsnorm_weight_f32_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:xb offset:0 atIndex:1];
    [enc setBuffer:wb offset:0 atIndex:2];
    [enc setBuffer:yb offset:0 atIndex:3];
    [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    NSUInteger threads = g_rmsnorm_weight_f32_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    if (threads < 32) threads = 32;
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal weighted RMSNorm command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }

    memcpy(out, yb.contents, bytes);
    return 1;
}

int qw3_metal_embed_q8_0(uint64_t tensor_offset, uint32_t token,
                         uint32_t n_embd, float *out) {
    if (!out || n_embd == 0 || (n_embd % 32) != 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    const uint64_t row_bytes = (uint64_t)(n_embd / 32) * 34ull;
    const uint64_t row_offset = tensor_offset + (uint64_t)token * row_bytes;
    uint64_t inner = 0;
    id<MTLBuffer> wb = qw3_metal_model_view_for(row_offset, row_bytes, &inner);
    if (!wb) {
        fprintf(stderr, "qw3: Metal embedding row is outside mapped model views\n");
        return 0;
    }

    id<MTLBuffer> outb = [g_device newBufferWithLength:(NSUInteger)n_embd * sizeof(float)
                                               options:MTLResourceStorageModeShared];
    if (!outb) {
        fprintf(stderr, "qw3: Metal embedding output allocation failed\n");
        return 0;
    }
    struct {
        uint32_t n_embd;
        uint32_t row_bytes;
    } args = { n_embd, (uint32_t)row_bytes };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_embed_q8_0_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wb offset:(NSUInteger)inner atIndex:1];
    [enc setBuffer:outb offset:0 atIndex:2];
    NSUInteger threads = g_embed_q8_0_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    [enc dispatchThreads:MTLSizeMake(n_embd, 1, 1)
    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal embedding command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    memcpy(out, outb.contents, (size_t)n_embd * sizeof(float));
    return 1;
}

int qw3_metal_matvec_q8_0(uint64_t tensor_offset, const float *x,
                          uint32_t n_in, uint32_t n_out, float *out) {
    if (!x || !out || n_in == 0 || n_out == 0 || (n_in % 32) != 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    const uint64_t row_bytes = (uint64_t)(n_in / 32) * 34ull;
    const uint64_t tensor_bytes = row_bytes * (uint64_t)n_out;
    if (!g_model_map_ptr || tensor_offset > g_model_map_size ||
        tensor_bytes > g_model_map_size - tensor_offset) {
        fprintf(stderr, "qw3: Metal q8_0 matvec tensor is outside mapped model\n");
        return 0;
    }
    id<MTLBuffer> wb = [g_device newBufferWithBytes:(const uint8_t *)g_model_map_ptr + tensor_offset
                                             length:(NSUInteger)tensor_bytes
                                            options:MTLResourceStorageModeShared];

    id<MTLBuffer> xb = [g_device newBufferWithBytes:x
                                             length:(NSUInteger)n_in * sizeof(float)
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> outb = [g_device newBufferWithLength:(NSUInteger)n_out * sizeof(float)
                                               options:MTLResourceStorageModeShared];
    if (!xb || !outb) {
        fprintf(stderr, "qw3: Metal q8_0 matvec buffer allocation failed\n");
        return 0;
    }
    struct {
        uint32_t n_in;
        uint32_t n_out;
        uint32_t row_bytes;
    } args = { n_in, n_out, (uint32_t)row_bytes };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_matvec_q8_0_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wb offset:0 atIndex:1];
    [enc setBuffer:xb offset:0 atIndex:2];
    [enc setBuffer:outb offset:0 atIndex:3];
    [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    NSUInteger threads = g_matvec_q8_0_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    if (threads < 32) threads = 32;
    [enc dispatchThreadgroups:MTLSizeMake(n_out, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal q8_0 matvec command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    memcpy(out, outb.contents, (size_t)n_out * sizeof(float));
    return 1;
}

int qw3_metal_matvec_iq4_xs_expert(uint64_t tensor_offset, uint32_t expert,
                                   const float *x, uint32_t n_in,
                                   uint32_t n_out, float *out) {
    if (!x || !out || n_in == 0 || n_out == 0 || (n_in % 256) != 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    const uint64_t row_bytes = (uint64_t)(n_in / 256) * 136ull;
    const uint64_t expert_bytes = row_bytes * (uint64_t)n_out;
    const uint64_t expert_offset = tensor_offset + (uint64_t)expert * expert_bytes;
    if (!g_model_map_ptr || expert_offset > g_model_map_size ||
        expert_bytes > g_model_map_size - expert_offset) {
        fprintf(stderr, "qw3: Metal iq4_xs expert tensor is outside mapped model\n");
        return 0;
    }
    uint64_t expert_inner = 0;
    id<MTLBuffer> wb = qw3_metal_model_view_for(expert_offset,
                                                expert_bytes,
                                                &expert_inner);

    id<MTLBuffer> xb = [g_device newBufferWithBytes:x
                                             length:(NSUInteger)n_in * sizeof(float)
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> outb = [g_device newBufferWithLength:(NSUInteger)n_out * sizeof(float)
                                               options:MTLResourceStorageModeShared];
    if (!wb || !xb || !outb) {
        fprintf(stderr, "qw3: Metal iq4_xs expert buffer allocation failed\n");
        return 0;
    }
    struct {
        uint32_t n_in;
        uint32_t n_out;
        uint32_t row_bytes;
    } args = { n_in, n_out, (uint32_t)row_bytes };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_matvec_iq4_xs_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wb offset:(NSUInteger)expert_inner atIndex:1];
    [enc setBuffer:xb offset:0 atIndex:2];
    [enc setBuffer:outb offset:0 atIndex:3];
    [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake((n_out + 3u) / 4u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal iq4_xs expert command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    memcpy(out, outb.contents, (size_t)n_out * sizeof(float));
    return 1;
}

int qw3_metal_matvec_q6_k(uint64_t tensor_offset, const float *x,
                          uint32_t n_in, uint32_t n_out, float *out) {
    if (!x || !out || n_in == 0 || n_out == 0 || (n_in % 256) != 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    const uint64_t row_bytes = (uint64_t)(n_in / 256) * 210ull;
    const uint64_t tensor_bytes = row_bytes * (uint64_t)n_out;
    if (!g_model_map_ptr || tensor_offset > g_model_map_size ||
        tensor_bytes > g_model_map_size - tensor_offset) {
        fprintf(stderr, "qw3: Metal q6_K matvec tensor is outside mapped model\n");
        return 0;
    }
    id<MTLBuffer> wb = [g_device newBufferWithBytes:(const uint8_t *)g_model_map_ptr + tensor_offset
                                             length:(NSUInteger)tensor_bytes
                                            options:MTLResourceStorageModeShared];

    id<MTLBuffer> xb = [g_device newBufferWithBytes:x
                                             length:(NSUInteger)n_in * sizeof(float)
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> outb = [g_device newBufferWithLength:(NSUInteger)n_out * sizeof(float)
                                               options:MTLResourceStorageModeShared];
    if (!wb || !xb || !outb) {
        fprintf(stderr, "qw3: Metal q6_K matvec buffer allocation failed\n");
        return 0;
    }
    struct {
        uint32_t n_in;
        uint32_t n_out;
        uint32_t row_bytes;
    } args = { n_in, n_out, (uint32_t)row_bytes };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_matvec_q6_k_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wb offset:0 atIndex:1];
    [enc setBuffer:xb offset:0 atIndex:2];
    [enc setBuffer:outb offset:0 atIndex:3];
    [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    NSUInteger threads = 64;
    [enc dispatchThreadgroups:MTLSizeMake((n_out + 3u) / 4u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal q6_K matvec command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    memcpy(out, outb.contents, (size_t)n_out * sizeof(float));
    return 1;
}

int qw3_metal_matvec_q6_k_expert(uint64_t tensor_offset, uint32_t expert,
                                 const float *x, uint32_t n_in,
                                 uint32_t n_out, float *out) {
    if (!x || !out || n_in == 0 || n_out == 0 || (n_in % 256) != 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    const uint64_t row_bytes = (uint64_t)(n_in / 256) * 210ull;
    const uint64_t expert_bytes = row_bytes * (uint64_t)n_out;
    const uint64_t expert_offset = tensor_offset + (uint64_t)expert * expert_bytes;
    if (!g_model_map_ptr || expert_offset > g_model_map_size ||
        expert_bytes > g_model_map_size - expert_offset) {
        fprintf(stderr, "qw3: Metal q6_K expert tensor is outside mapped model\n");
        return 0;
    }
    uint64_t expert_inner = 0;
    id<MTLBuffer> wb = qw3_metal_model_view_for(expert_offset,
                                                expert_bytes,
                                                &expert_inner);

    id<MTLBuffer> xb = [g_device newBufferWithBytes:x
                                             length:(NSUInteger)n_in * sizeof(float)
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> outb = [g_device newBufferWithLength:(NSUInteger)n_out * sizeof(float)
                                               options:MTLResourceStorageModeShared];
    if (!wb || !xb || !outb) {
        fprintf(stderr, "qw3: Metal q6_K expert buffer allocation failed\n");
        return 0;
    }
    struct {
        uint32_t n_in;
        uint32_t n_out;
        uint32_t row_bytes;
    } args = { n_in, n_out, (uint32_t)row_bytes };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_matvec_q6_k_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wb offset:(NSUInteger)expert_inner atIndex:1];
    [enc setBuffer:xb offset:0 atIndex:2];
    [enc setBuffer:outb offset:0 atIndex:3];
    [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    NSUInteger threads = 64;
    [enc dispatchThreadgroups:MTLSizeMake((n_out + 3u) / 4u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal q6_K expert command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    memcpy(out, outb.contents, (size_t)n_out * sizeof(float));
    return 1;
}

int qw3_metal_matvec_iq3_s_expert(uint64_t tensor_offset, uint32_t expert,
                                  const float *x, uint32_t n_in,
                                  uint32_t n_out, float *out) {
    if (!x || !out || n_in == 0 || n_out == 0 || (n_in % 256) != 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    const uint64_t row_bytes = (uint64_t)(n_in / 256) * 110ull;
    const uint64_t expert_bytes = row_bytes * (uint64_t)n_out;
    const uint64_t expert_offset = tensor_offset + (uint64_t)expert * expert_bytes;
    if (!g_model_map_ptr || expert_offset > g_model_map_size ||
        expert_bytes > g_model_map_size - expert_offset) {
        fprintf(stderr, "qw3: Metal iq3_s expert tensor is outside mapped model\n");
        return 0;
    }
    uint64_t expert_inner = 0;
    id<MTLBuffer> wb = qw3_metal_model_view_for(expert_offset,
                                                expert_bytes,
                                                &expert_inner);

    id<MTLBuffer> xb = [g_device newBufferWithBytes:x
                                             length:(NSUInteger)n_in * sizeof(float)
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> outb = [g_device newBufferWithLength:(NSUInteger)n_out * sizeof(float)
                                               options:MTLResourceStorageModeShared];
    id<MTLBuffer> kgb = qw3_metal_iq3s_kgrid_buffer();
    if (!wb || !xb || !outb || !kgb) {
        fprintf(stderr, "qw3: Metal iq3_s expert buffer allocation failed\n");
        return 0;
    }
    struct {
        uint32_t n_in;
        uint32_t n_out;
        uint32_t row_bytes;
    } args = { n_in, n_out, (uint32_t)row_bytes };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_matvec_iq3_s_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wb offset:(NSUInteger)expert_inner atIndex:1];
    [enc setBuffer:xb offset:0 atIndex:2];
    [enc setBuffer:outb offset:0 atIndex:3];
    [enc setBuffer:kgb offset:0 atIndex:4];
    [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    NSUInteger threads = 64u;
    [enc dispatchThreadgroups:MTLSizeMake((n_out + 7u) / 8u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal iq3_s expert command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    memcpy(out, outb.contents, (size_t)n_out * sizeof(float));
    return 1;
}

int qw3_metal_matvec_f32(uint64_t tensor_offset, const float *x,
                         uint32_t n_in, uint32_t n_out, float *out) {
    if (!x || !out || n_in == 0 || n_out == 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    const uint64_t tensor_bytes = (uint64_t)n_in * (uint64_t)n_out * sizeof(float);
    if (!g_model_map_ptr || tensor_offset > g_model_map_size ||
        tensor_bytes > g_model_map_size - tensor_offset) {
        fprintf(stderr, "qw3: Metal f32 matvec tensor is outside mapped model\n");
        return 0;
    }
    id<MTLBuffer> wb = [g_device newBufferWithBytes:(const uint8_t *)g_model_map_ptr + tensor_offset
                                             length:(NSUInteger)tensor_bytes
                                            options:MTLResourceStorageModeShared];

    id<MTLBuffer> xb = [g_device newBufferWithBytes:x
                                             length:(NSUInteger)n_in * sizeof(float)
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> outb = [g_device newBufferWithLength:(NSUInteger)n_out * sizeof(float)
                                               options:MTLResourceStorageModeShared];
    if (!xb || !outb) {
        fprintf(stderr, "qw3: Metal f32 matvec buffer allocation failed\n");
        return 0;
    }
    struct {
        uint32_t n_in;
        uint32_t n_out;
    } args = { n_in, n_out };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_matvec_f32_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wb offset:0 atIndex:1];
    [enc setBuffer:xb offset:0 atIndex:2];
    [enc setBuffer:outb offset:0 atIndex:3];
    [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    NSUInteger threads = g_matvec_q8_0_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    if (threads < 32) threads = 32;
    [enc dispatchThreadgroups:MTLSizeMake(n_out, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal f32 matvec command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    memcpy(out, outb.contents, (size_t)n_out * sizeof(float));
    return 1;
}

int qw3_metal_deltanet_conv1d_zero(uint64_t weight_offset, const float *qkv,
                                   uint32_t n_channels, float *out) {
    if (!qkv || !out || n_channels == 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    const uint64_t weight_bytes = (uint64_t)n_channels * 4ull * sizeof(float);
    if (!g_model_map_ptr || weight_offset > g_model_map_size ||
        weight_bytes > g_model_map_size - weight_offset) {
        fprintf(stderr, "qw3: Metal DeltaNet conv weight is outside mapped model\n");
        return 0;
    }
    id<MTLBuffer> wb = [g_device newBufferWithBytes:(const uint8_t *)g_model_map_ptr + weight_offset
                                             length:(NSUInteger)weight_bytes
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> qkvb = [g_device newBufferWithBytes:qkv
                                                length:(NSUInteger)n_channels * sizeof(float)
                                               options:MTLResourceStorageModeShared];
    id<MTLBuffer> outb = [g_device newBufferWithLength:(NSUInteger)n_channels * sizeof(float)
                                               options:MTLResourceStorageModeShared];
    if (!qkvb || !outb) {
        fprintf(stderr, "qw3: Metal DeltaNet conv buffer allocation failed\n");
        return 0;
    }
    struct {
        uint32_t n_channels;
    } args = { n_channels };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_deltanet_conv1d_zero_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wb offset:0 atIndex:1];
    [enc setBuffer:qkvb offset:0 atIndex:2];
    [enc setBuffer:outb offset:0 atIndex:3];
    NSUInteger threads = g_deltanet_conv1d_zero_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    [enc dispatchThreads:MTLSizeMake(n_channels, 1, 1)
    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal DeltaNet conv command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    memcpy(out, outb.contents, (size_t)n_channels * sizeof(float));
    return 1;
}

int qw3_metal_deltanet_conv1d_step(uint64_t weight_offset, const float *qkv,
                                   const float *state_in, uint32_t n_channels,
                                   float *out, float *state_out) {
    if (!qkv || !state_in || !out || !state_out || n_channels == 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    const uint32_t state_n = n_channels * 3u;
    const uint64_t weight_bytes = (uint64_t)n_channels * 4ull * sizeof(float);
    if (!g_model_map_ptr || weight_offset > g_model_map_size ||
        weight_bytes > g_model_map_size - weight_offset) {
        fprintf(stderr, "qw3: Metal DeltaNet conv-step weight is outside mapped model\n");
        return 0;
    }
    id<MTLBuffer> wb = [g_device newBufferWithBytes:(const uint8_t *)g_model_map_ptr + weight_offset
                                             length:(NSUInteger)weight_bytes
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> qkvb = [g_device newBufferWithBytes:qkv
                                                length:(NSUInteger)n_channels * sizeof(float)
                                               options:MTLResourceStorageModeShared];
    id<MTLBuffer> sb = [g_device newBufferWithBytes:state_in
                                             length:(NSUInteger)state_n * sizeof(float)
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> outb = [g_device newBufferWithLength:(NSUInteger)n_channels * sizeof(float)
                                               options:MTLResourceStorageModeShared];
    id<MTLBuffer> soutb = [g_device newBufferWithLength:(NSUInteger)state_n * sizeof(float)
                                                options:MTLResourceStorageModeShared];
    if (!qkvb || !sb || !outb || !soutb) {
        fprintf(stderr, "qw3: Metal DeltaNet conv-step buffer allocation failed\n");
        return 0;
    }
    struct {
        uint32_t n_channels;
    } args = { n_channels };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_deltanet_conv1d_step_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wb offset:0 atIndex:1];
    [enc setBuffer:qkvb offset:0 atIndex:2];
    [enc setBuffer:sb offset:0 atIndex:3];
    [enc setBuffer:outb offset:0 atIndex:4];
    [enc setBuffer:soutb offset:0 atIndex:5];
    NSUInteger threads = g_deltanet_conv1d_step_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    [enc dispatchThreads:MTLSizeMake(n_channels, 1, 1)
    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal DeltaNet conv-step command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    memcpy(out, outb.contents, (size_t)n_channels * sizeof(float));
    memcpy(state_out, soutb.contents, (size_t)state_n * sizeof(float));
    return 1;
}

int qw3_metal_l2norm_heads(const float *x, uint32_t n_heads,
                           uint32_t head_dim, float eps, float *out) {
    if (!x || !out || n_heads == 0 || head_dim == 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    const uint32_t n = n_heads * head_dim;
    id<MTLBuffer> xb = [g_device newBufferWithBytes:x
                                             length:(NSUInteger)n * sizeof(float)
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> outb = [g_device newBufferWithLength:(NSUInteger)n * sizeof(float)
                                               options:MTLResourceStorageModeShared];
    if (!xb || !outb) {
        fprintf(stderr, "qw3: Metal L2Norm heads buffer allocation failed\n");
        return 0;
    }
    struct {
        uint32_t head_dim;
        float eps;
    } args = { head_dim, eps };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_l2norm_heads_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:xb offset:0 atIndex:1];
    [enc setBuffer:outb offset:0 atIndex:2];
    [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    NSUInteger threads = g_l2norm_heads_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    if (threads < 32) threads = 32;
    [enc dispatchThreadgroups:MTLSizeMake(n_heads, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal L2Norm heads command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    memcpy(out, outb.contents, (size_t)n * sizeof(float));
    return 1;
}

int qw3_metal_rope_heads(const float *x, uint32_t n_heads, uint32_t head_dim,
                         uint32_t rope_dim, int32_t pos, float theta,
                         float *out) {
    if (!x || !out || n_heads == 0 || head_dim == 0 || rope_dim == 0 ||
        rope_dim > head_dim || (rope_dim % 2) != 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    const uint32_t n = n_heads * head_dim;
    id<MTLBuffer> xb = [g_device newBufferWithBytes:x
                                             length:(NSUInteger)n * sizeof(float)
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> outb = [g_device newBufferWithLength:(NSUInteger)n * sizeof(float)
                                               options:MTLResourceStorageModeShared];
    if (!xb || !outb) {
        fprintf(stderr, "qw3: Metal RoPE heads buffer allocation failed\n");
        return 0;
    }
    struct {
        uint32_t n_heads;
        uint32_t head_dim;
        uint32_t rope_dim;
        int32_t pos;
        float theta;
    } args = { n_heads, head_dim, rope_dim, pos, theta };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_rope_heads_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:xb offset:0 atIndex:1];
    [enc setBuffer:outb offset:0 atIndex:2];
    NSUInteger threads = g_rope_heads_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    [enc dispatchThreads:MTLSizeMake(n, 1, 1)
    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal RoPE heads command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    memcpy(out, outb.contents, (size_t)n * sizeof(float));
    return 1;
}

int qw3_metal_gqa_single_token_inner(const float *gate, const float *v,
                                     uint32_t n_heads, uint32_t n_kv_heads,
                                     uint32_t head_dim, float *out) {
    if (!gate || !v || !out || n_heads == 0 || n_kv_heads == 0 ||
        head_dim == 0 || (n_heads % n_kv_heads) != 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    const uint32_t gate_n = n_heads * head_dim;
    const uint32_t v_n = n_kv_heads * head_dim;
    id<MTLBuffer> gb = [g_device newBufferWithBytes:gate
                                             length:(NSUInteger)gate_n * sizeof(float)
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> vb = [g_device newBufferWithBytes:v
                                             length:(NSUInteger)v_n * sizeof(float)
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> outb = [g_device newBufferWithLength:(NSUInteger)gate_n * sizeof(float)
                                               options:MTLResourceStorageModeShared];
    if (!gb || !vb || !outb) {
        fprintf(stderr, "qw3: Metal GQA single-token inner buffer allocation failed\n");
        return 0;
    }
    struct {
        uint32_t n_heads;
        uint32_t n_kv_heads;
        uint32_t head_dim;
    } args = { n_heads, n_kv_heads, head_dim };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_gqa_single_token_inner_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:gb offset:0 atIndex:1];
    [enc setBuffer:vb offset:0 atIndex:2];
    [enc setBuffer:outb offset:0 atIndex:3];
    NSUInteger threads = g_gqa_single_token_inner_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    [enc dispatchThreads:MTLSizeMake(gate_n, 1, 1)
    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal GQA single-token inner command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    memcpy(out, outb.contents, (size_t)gate_n * sizeof(float));
    return 1;
}

int qw3_metal_gqa_attend2_inner(const float *q, const float *gate,
                                const float *k_cache, const float *v_cache,
                                uint32_t n_heads, uint32_t n_kv_heads,
                                uint32_t head_dim, float *out) {
    if (!q || !gate || !k_cache || !v_cache || !out || n_heads == 0 ||
        n_kv_heads == 0 || head_dim == 0 || (n_heads % n_kv_heads) != 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    const uint32_t q_n = n_heads * head_dim;
    const uint32_t kv_n = 2u * n_kv_heads * head_dim;
    id<MTLBuffer> qb = [g_device newBufferWithBytes:q
                                             length:(NSUInteger)q_n * sizeof(float)
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> gb = [g_device newBufferWithBytes:gate
                                             length:(NSUInteger)q_n * sizeof(float)
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> kb = [g_device newBufferWithBytes:k_cache
                                             length:(NSUInteger)kv_n * sizeof(float)
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> vb = [g_device newBufferWithBytes:v_cache
                                             length:(NSUInteger)kv_n * sizeof(float)
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> outb = [g_device newBufferWithLength:(NSUInteger)q_n * sizeof(float)
                                               options:MTLResourceStorageModeShared];
    if (!qb || !gb || !kb || !vb || !outb) {
        fprintf(stderr, "qw3: Metal GQA attend2 inner buffer allocation failed\n");
        return 0;
    }
    struct {
        uint32_t n_heads;
        uint32_t n_kv_heads;
        uint32_t head_dim;
    } args = { n_heads, n_kv_heads, head_dim };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_gqa_attend2_inner_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:qb offset:0 atIndex:1];
    [enc setBuffer:gb offset:0 atIndex:2];
    [enc setBuffer:kb offset:0 atIndex:3];
    [enc setBuffer:vb offset:0 atIndex:4];
    [enc setBuffer:outb offset:0 atIndex:5];
    NSUInteger threads = g_gqa_attend2_inner_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    [enc dispatchThreads:MTLSizeMake(q_n, 1, 1)
    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal GQA attend2 inner command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    memcpy(out, outb.contents, (size_t)q_n * sizeof(float));
    return 1;
}

int qw3_metal_gqa_attend_n_inner(const float *q, const float *gate,
                                 const float *k_cache, const float *v_cache,
                                 uint32_t n_ctx, uint32_t n_heads,
                                 uint32_t n_kv_heads, uint32_t head_dim,
                                 float *out) {
    if (!q || !gate || !k_cache || !v_cache || !out || n_ctx == 0 ||
        n_heads == 0 || n_kv_heads == 0 || head_dim == 0 ||
        (n_heads % n_kv_heads) != 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    const uint32_t q_n = n_heads * head_dim;
    const uint32_t kv_n = n_ctx * n_kv_heads * head_dim;
    id<MTLBuffer> qb = [g_device newBufferWithBytes:q
                                             length:(NSUInteger)q_n * sizeof(float)
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> gb = [g_device newBufferWithBytes:gate
                                             length:(NSUInteger)q_n * sizeof(float)
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> kb = [g_device newBufferWithBytes:k_cache
                                             length:(NSUInteger)kv_n * sizeof(float)
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> vb = [g_device newBufferWithBytes:v_cache
                                             length:(NSUInteger)kv_n * sizeof(float)
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> outb = [g_device newBufferWithLength:(NSUInteger)q_n * sizeof(float)
                                               options:MTLResourceStorageModeShared];
    if (!qb || !gb || !kb || !vb || !outb) {
        fprintf(stderr, "qw3: Metal GQA attend-n inner buffer allocation failed\n");
        return 0;
    }
    struct {
        uint32_t n_ctx;
        uint32_t n_heads;
        uint32_t n_kv_heads;
        uint32_t head_dim;
        uint32_t kv_type;
    } args = { n_ctx, n_heads, n_kv_heads, head_dim, 0u };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_gqa_attend_n_inner_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:qb offset:0 atIndex:1];
    [enc setBuffer:gb offset:0 atIndex:2];
    [enc setBuffer:kb offset:0 atIndex:3];
    [enc setBuffer:vb offset:0 atIndex:4];
    [enc setBuffer:outb offset:0 atIndex:5];
    [enc setBuffer:kb offset:0 atIndex:6];
    [enc setBuffer:vb offset:0 atIndex:7];
    NSUInteger threads = ((NSUInteger)head_dim + 31u) & ~(NSUInteger)31u;
    if (threads < 32u) threads = 32u;
    if (threads > 256u ||
        threads > g_gqa_attend_n_inner_pipeline.maxTotalThreadsPerThreadgroup) {
        qw3_metal_end_compute_encoder(cb, enc);
        return 0;
    }
    [enc setThreadgroupMemoryLength:64u * sizeof(float) atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(n_kv_heads, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal GQA attend-n inner command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    memcpy(out, outb.contents, (size_t)q_n * sizeof(float));
    return 1;
}

int qw3_metal_deltanet_recur_zero(const float *q, const float *k,
                                  const float *v, const float *beta,
                                  uint32_t q_heads, uint32_t v_heads,
                                  uint32_t head_dim, float *state_out,
                                  float *core_out) {
    if (!q || !k || !v || !beta || !state_out || !core_out ||
        q_heads == 0 || v_heads == 0 || head_dim == 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    const NSUInteger qk_bytes = (NSUInteger)q_heads * head_dim * sizeof(float);
    const NSUInteger v_bytes = (NSUInteger)v_heads * head_dim * sizeof(float);
    const NSUInteger beta_bytes = (NSUInteger)v_heads * sizeof(float);
    const NSUInteger state_bytes = (NSUInteger)v_heads * head_dim * head_dim * sizeof(float);
    id<MTLBuffer> qb = [g_device newBufferWithBytes:q
                                             length:qk_bytes
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> kb = [g_device newBufferWithBytes:k
                                             length:qk_bytes
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> vb = [g_device newBufferWithBytes:v
                                             length:v_bytes
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> bb = [g_device newBufferWithBytes:beta
                                             length:beta_bytes
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> sb = [g_device newBufferWithLength:state_bytes
                                             options:MTLResourceStorageModeShared];
    id<MTLBuffer> cb_out = [g_device newBufferWithLength:v_bytes
                                                 options:MTLResourceStorageModeShared];
    if (!qb || !kb || !vb || !bb || !sb || !cb_out) {
        fprintf(stderr, "qw3: Metal DeltaNet recurrence buffer allocation failed\n");
        return 0;
    }
    struct {
        uint32_t q_heads;
        uint32_t v_heads;
        uint32_t head_dim;
    } args = { q_heads, v_heads, head_dim };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_deltanet_recur_zero_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:qb offset:0 atIndex:1];
    [enc setBuffer:kb offset:0 atIndex:2];
    [enc setBuffer:vb offset:0 atIndex:3];
    [enc setBuffer:bb offset:0 atIndex:4];
    [enc setBuffer:sb offset:0 atIndex:5];
    [enc setBuffer:cb_out offset:0 atIndex:6];
    [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    NSUInteger threads = g_deltanet_recur_zero_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    if (threads < 32) threads = 32;
    [enc dispatchThreadgroups:MTLSizeMake(v_heads, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal DeltaNet recurrence command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    memcpy(state_out, sb.contents, state_bytes);
    memcpy(core_out, cb_out.contents, v_bytes);
    return 1;
}

int qw3_metal_deltanet_recur(const float *state_in, const float *q,
                             const float *k, const float *v,
                             const float *beta, const float *gamma,
                             uint32_t q_heads, uint32_t v_heads,
                             uint32_t head_dim, float *state_out,
                             float *core_out) {
    if (!state_in || !q || !k || !v || !beta || !gamma ||
        !state_out || !core_out || q_heads == 0 || v_heads == 0 ||
        head_dim == 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    const NSUInteger qk_bytes = (NSUInteger)q_heads * head_dim * sizeof(float);
    const NSUInteger v_bytes = (NSUInteger)v_heads * head_dim * sizeof(float);
    const NSUInteger gates_bytes = (NSUInteger)v_heads * sizeof(float);
    const NSUInteger state_bytes = (NSUInteger)v_heads * head_dim * head_dim * sizeof(float);
    id<MTLBuffer> sib = [g_device newBufferWithBytes:state_in
                                              length:state_bytes
                                             options:MTLResourceStorageModeShared];
    id<MTLBuffer> qb = [g_device newBufferWithBytes:q
                                             length:qk_bytes
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> kb = [g_device newBufferWithBytes:k
                                             length:qk_bytes
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> vb = [g_device newBufferWithBytes:v
                                             length:v_bytes
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> bb = [g_device newBufferWithBytes:beta
                                             length:gates_bytes
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> gb = [g_device newBufferWithBytes:gamma
                                             length:gates_bytes
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> sob = [g_device newBufferWithLength:state_bytes
                                              options:MTLResourceStorageModeShared];
    id<MTLBuffer> cb_out = [g_device newBufferWithLength:v_bytes
                                                 options:MTLResourceStorageModeShared];
    if (!sib || !qb || !kb || !vb || !bb || !gb || !sob || !cb_out) {
        fprintf(stderr, "qw3: Metal DeltaNet recurrent buffer allocation failed\n");
        return 0;
    }
    struct {
        uint32_t q_heads;
        uint32_t v_heads;
        uint32_t head_dim;
    } args = { q_heads, v_heads, head_dim };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_deltanet_recur_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:sib offset:0 atIndex:1];
    [enc setBuffer:qb offset:0 atIndex:2];
    [enc setBuffer:kb offset:0 atIndex:3];
    [enc setBuffer:vb offset:0 atIndex:4];
    [enc setBuffer:bb offset:0 atIndex:5];
    [enc setBuffer:gb offset:0 atIndex:6];
    [enc setBuffer:sob offset:0 atIndex:7];
    [enc setBuffer:cb_out offset:0 atIndex:8];
    NSUInteger threads = g_deltanet_recur_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 128) threads = 128;
    [enc dispatchThreads:MTLSizeMake(head_dim, v_heads, 1)
    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal DeltaNet recurrent command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    memcpy(state_out, sob.contents, state_bytes);
    memcpy(core_out, cb_out.contents, v_bytes);
    return 1;
}

int qw3_metal_deltanet_gated_rmsnorm(uint64_t norm_weight_offset,
                                     const float *core, const float *z,
                                     uint32_t v_heads, uint32_t head_dim,
                                     float eps, float *out) {
    if (!core || !z || !out || v_heads == 0 || head_dim == 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    const uint64_t weight_bytes = (uint64_t)head_dim * sizeof(float);
    if (!g_model_map_ptr || norm_weight_offset > g_model_map_size ||
        weight_bytes > g_model_map_size - norm_weight_offset) {
        fprintf(stderr, "qw3: Metal DeltaNet norm weight is outside mapped model\n");
        return 0;
    }
    id<MTLBuffer> wb = [g_device newBufferWithBytes:(const uint8_t *)g_model_map_ptr + norm_weight_offset
                                             length:(NSUInteger)weight_bytes
                                            options:MTLResourceStorageModeShared];
    const NSUInteger bytes = (NSUInteger)v_heads * head_dim * sizeof(float);
    id<MTLBuffer> cb = [g_device newBufferWithBytes:core
                                             length:bytes
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> zb = [g_device newBufferWithBytes:z
                                             length:bytes
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> outb = [g_device newBufferWithLength:bytes
                                               options:MTLResourceStorageModeShared];
    if (!cb || !zb || !outb) {
        fprintf(stderr, "qw3: Metal DeltaNet gated RMSNorm buffer allocation failed\n");
        return 0;
    }
    struct {
        uint32_t v_heads;
        uint32_t head_dim;
        float eps;
    } args = { v_heads, head_dim, eps };

    int owned = 0;
    id<MTLCommandBuffer> cmd = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cmd);
    [enc setComputePipelineState:g_deltanet_gated_rmsnorm_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wb offset:0 atIndex:1];
    [enc setBuffer:cb offset:0 atIndex:2];
    [enc setBuffer:zb offset:0 atIndex:3];
    [enc setBuffer:outb offset:0 atIndex:4];
    [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    NSUInteger threads = g_deltanet_gated_rmsnorm_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    if (threads < 32) threads = 32;
    [enc dispatchThreadgroups:MTLSizeMake(v_heads, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cmd, enc);
    if (!qw3_metal_finish_command_buffer(cmd, owned, "operation")) return 0;
    if (cmd.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal DeltaNet gated RMSNorm command failed: %s\n",
                [[cmd.error localizedDescription] UTF8String]);
        return 0;
    }
    memcpy(out, outb.contents, bytes);
    return 1;
}

int qw3_metal_residual_rmsnorm_weight_f32(const float *x, const float *residual,
                                          uint64_t weight_offset, float *out,
                                          uint32_t n, float eps) {
    if (!x || !residual || !out || n == 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    const uint64_t weight_bytes = (uint64_t)n * sizeof(float);
    if (!g_model_map_ptr || weight_offset > g_model_map_size ||
        weight_bytes > g_model_map_size - weight_offset) {
        fprintf(stderr, "qw3: Metal residual RMSNorm weight is outside mapped model\n");
        return 0;
    }
    id<MTLBuffer> wb = [g_device newBufferWithBytes:(const uint8_t *)g_model_map_ptr + weight_offset
                                             length:(NSUInteger)weight_bytes
                                            options:MTLResourceStorageModeShared];

    const NSUInteger bytes = (NSUInteger)n * sizeof(float);
    id<MTLBuffer> xb = [g_device newBufferWithBytes:x
                                             length:bytes
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> rb = [g_device newBufferWithBytes:residual
                                             length:bytes
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> yb = [g_device newBufferWithLength:bytes
                                             options:MTLResourceStorageModeShared];
    if (!xb || !rb || !yb) {
        fprintf(stderr, "qw3: Metal residual RMSNorm buffer allocation failed\n");
        return 0;
    }
    struct {
        uint32_t n;
        float eps;
    } args = { n, eps };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_residual_rmsnorm_weight_f32_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:xb offset:0 atIndex:1];
    [enc setBuffer:rb offset:0 atIndex:2];
    [enc setBuffer:wb offset:0 atIndex:3];
    [enc setBuffer:yb offset:0 atIndex:4];
    [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    NSUInteger threads = g_residual_rmsnorm_weight_f32_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    if (threads < 32) threads = 32;
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal residual RMSNorm command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    memcpy(out, yb.contents, bytes);
    return 1;
}

int qw3_metal_silu_mul(const float *a, const float *b, uint32_t n, float *out) {
    if (!a || !b || !out || n == 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    const NSUInteger bytes = (NSUInteger)n * sizeof(float);
    id<MTLBuffer> ab = [g_device newBufferWithBytes:a
                                             length:bytes
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> bb = [g_device newBufferWithBytes:b
                                             length:bytes
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> ob = [g_device newBufferWithLength:bytes
                                             options:MTLResourceStorageModeShared];
    if (!ab || !bb || !ob) {
        fprintf(stderr, "qw3: Metal silu_mul buffer allocation failed\n");
        return 0;
    }
    struct {
        uint32_t n;
        float scale;
    } args = { n, 1.0f };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_silu_mul_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:ab offset:0 atIndex:1];
    [enc setBuffer:bb offset:0 atIndex:2];
    [enc setBuffer:ob offset:0 atIndex:3];
    NSUInteger threads = g_silu_mul_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    [enc dispatchThreads:MTLSizeMake(n, 1, 1)
    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal silu_mul command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    memcpy(out, ob.contents, bytes);
    return 1;
}

int qw3_metal_scale(const float *x, uint32_t n, float scale, float *out) {
    if (!x || !out || n == 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    const NSUInteger bytes = (NSUInteger)n * sizeof(float);
    id<MTLBuffer> xb = [g_device newBufferWithBytes:x
                                             length:bytes
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> ob = [g_device newBufferWithLength:bytes
                                             options:MTLResourceStorageModeShared];
    if (!xb || !ob) {
        fprintf(stderr, "qw3: Metal scale buffer allocation failed\n");
        return 0;
    }
    struct {
        uint32_t n;
        float scale;
    } args = { n, scale };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_scale_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:xb offset:0 atIndex:1];
    [enc setBuffer:ob offset:0 atIndex:2];
    NSUInteger threads = g_scale_pipeline.maxTotalThreadsPerThreadgroup;
    if (threads > 256) threads = 256;
    [enc dispatchThreads:MTLSizeMake(n, 1, 1)
    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal scale command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }
    memcpy(out, ob.contents, bytes);
    return 1;
}

int qw3_metal_argmax(const float *x, uint32_t n, uint32_t *idx_out,
                     float *val_out) {
    if (!x || !idx_out || !val_out || n == 0) return 0;
    if (!g_initialized && !qw3_metal_init()) return 0;
    if (!qw3_metal_compile_kernels()) return 0;

    const uint32_t threads_u32 = 256;
    const uint32_t n_blocks = (n + threads_u32 - 1) / threads_u32;
    const NSUInteger input_bytes = (NSUInteger)n * sizeof(float);
    const NSUInteger vals_bytes = (NSUInteger)n_blocks * sizeof(float);
    const NSUInteger idxs_bytes = (NSUInteger)n_blocks * sizeof(uint32_t);

    id<MTLBuffer> xb = [g_device newBufferWithBytes:x
                                             length:input_bytes
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> valsb = [g_device newBufferWithLength:vals_bytes
                                                options:MTLResourceStorageModeShared];
    id<MTLBuffer> idxsb = [g_device newBufferWithLength:idxs_bytes
                                                options:MTLResourceStorageModeShared];
    if (!xb || !valsb || !idxsb) {
        fprintf(stderr, "qw3: Metal argmax buffer allocation failed\n");
        return 0;
    }
    struct {
        uint32_t n;
    } args = { n };

    int owned = 0;
    id<MTLCommandBuffer> cb = qw3_metal_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = qw3_metal_compute_encoder(cb);
    [enc setComputePipelineState:g_argmax_blocks_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:xb offset:0 atIndex:1];
    [enc setBuffer:valsb offset:0 atIndex:2];
    [enc setBuffer:idxsb offset:0 atIndex:3];
    [enc setThreadgroupMemoryLength:(NSUInteger)threads_u32 * sizeof(float)
                            atIndex:0];
    [enc setThreadgroupMemoryLength:(NSUInteger)threads_u32 * sizeof(uint32_t)
                            atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(n_blocks, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads_u32, 1, 1)];
    qw3_metal_end_compute_encoder(cb, enc);
    if (!qw3_metal_finish_command_buffer(cb, owned, "operation")) return 0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "qw3: Metal argmax command failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }

    const float *vals = (const float *)valsb.contents;
    const uint32_t *idxs = (const uint32_t *)idxsb.contents;
    uint32_t best_idx = idxs[0];
    float best_val = vals[0];
    for (uint32_t i = 1; i < n_blocks; i++) {
        uint32_t idx = idxs[i];
        float val = vals[i];
        if (val > best_val || (val == best_val && idx < best_idx)) {
            best_val = val;
            best_idx = idx;
        }
    }
    *idx_out = best_idx;
    *val_out = best_val;
    return 1;
}
