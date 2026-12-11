#ifndef QW3_METAL_H
#define QW3_METAL_H

#include <stdbool.h>
#include <stdint.h>

/* Narrow Objective-C/Metal boundary.
 *
 * qw3.c owns model semantics and scheduling.  This bridge only owns Metal
 * device setup and shared GGUF model mapping until real Qwen kernels are added.
 */

int qw3_metal_init(void);
/* Identity of compiled kernels and execution configuration. */
void qw3_metal_kernel_fingerprint(unsigned char out[32]);
void qw3_metal_cleanup(void);
int qw3_metal_begin_commands(void);
int qw3_metal_begin_dense_layer_commands(void);
int qw3_metal_begin_commands_concurrent(void);
int qw3_metal_batch_barrier(void);
int qw3_metal_flush_commands(void);
int qw3_metal_commit_commands(void);
int qw3_metal_end_commands(void);
int qw3_metal_synchronize(void);
/* Synchronize, then release only GPU weight views. Session state is retained. */
int qw3_metal_release_model_views(void);
/* Q3_K batch is worthwhile by default only with the Metal 4 tensor kernel. */
int qw3_metal_dense_q3_k_batch_enabled(uint32_t n_tokens);
int qw3_metal_dense_q4_q5_k_batch_enabled(uint32_t n_tokens);

/* Inkling encodes the per-token graph into one workspace. Activations and
 * per-visit state are private; only expert indices and final logits cross to
 * the host. Vector indices name contiguous embedding-width slots. */
typedef struct qw3_metal_inkling_session qw3_metal_inkling_session;
enum { QW3_INKLING_VECTOR_SLOTS = 24 };
typedef struct {
    uint64_t tensor_offset;
    uint32_t type, n_in, n_out, row_bytes;
} qw3_metal_projection;
qw3_metal_inkling_session *qw3_metal_inkling_session_create(
    const uint32_t *visit_capacities, uint32_t visit_count);
void qw3_metal_inkling_session_free(qw3_metal_inkling_session *workspace);
void qw3_metal_inkling_discard(qw3_metal_inkling_session *workspace);
int qw3_metal_inkling_embed(qw3_metal_inkling_session *workspace,
                            const qw3_metal_projection *embedding, uint32_t token, uint32_t dst);
int qw3_metal_inkling_norm(qw3_metal_inkling_session *workspace,
                           uint32_t vector, uint64_t weights);
int qw3_metal_inkling_vector_op(qw3_metal_inkling_session *workspace,
                                uint32_t dst, uint32_t src, uint32_t count, bool add);
int qw3_metal_inkling_mix(qw3_metal_inkling_session *workspace,
                          uint32_t dst, uint32_t src, uint32_t history, uint32_t banks,
                          uint64_t query);
int qw3_metal_inkling_mix_norm(qw3_metal_inkling_session *workspace,
                               uint32_t dst, uint32_t src, uint32_t history, uint32_t banks,
                               uint64_t query, uint64_t norm_weights);
int qw3_metal_inkling_mix4(qw3_metal_inkling_session *workspace,
                           uint32_t dst_base, uint32_t src, uint32_t history, uint32_t banks,
                           uint64_t q_attn, uint64_t q_kv);

typedef struct {
    uint64_t down_offset, gain_offset, forget_offset;
} qw3_metal_inkling_control;
int qw3_metal_inkling_apply_control(qw3_metal_inkling_session *workspace,
                                    const qw3_metal_inkling_control *control,
                                    uint32_t state, uint32_t message);
int qw3_metal_inkling_apply_control_from(qw3_metal_inkling_session *workspace,
                                         const qw3_metal_inkling_control *control,
                                         uint32_t src_state, uint32_t dst_state, uint32_t message);

typedef struct {
    qw3_metal_projection gate_up, down;
} qw3_metal_inkling_expert;
typedef struct {
    qw3_metal_projection matrix;
    uint64_t bias, gate_scale, down_scale;
    float scale;
} qw3_metal_inkling_router;
typedef struct {
    qw3_metal_projection gate_up, down;
    uint32_t gate_up_expert_bytes, down_expert_bytes;
} qw3_metal_inkling_moe_weights;
int qw3_metal_inkling_route(qw3_metal_inkling_session *workspace,
                            const qw3_metal_inkling_router *router, uint32_t src,
                            uint32_t ids[8]);
int qw3_metal_inkling_experts(qw3_metal_inkling_session *workspace,
                             const qw3_metal_inkling_expert experts[8], uint32_t src, uint32_t dst,
                             float beta, float limit, uint32_t visit, uint32_t pos,
                             uint64_t post_conv);
int qw3_metal_inkling_ffn(qw3_metal_inkling_session *workspace,
                          const qw3_metal_inkling_router *router,
                          const qw3_metal_inkling_moe_weights *moe,
                          uint32_t src, uint32_t cur_dst,
                          float beta, float limit,
                          uint32_t visit, uint32_t pos,
                          uint64_t post_conv);

typedef struct {
    qw3_metal_projection q, k, v, gate, relative, sink, k_taps, v_taps, output;
    uint64_t k_conv, v_conv, q_clip, relative_clip, relative_bias, post_conv;
    float qk_limit, relative_limit, tau;
    uint32_t relative_extent;
    bool sliding;
    bool shared_qkv;
    bool add_dst;
} qw3_metal_inkling_attention;
int qw3_metal_inkling_attend(qw3_metal_inkling_session *workspace,
                            const qw3_metal_inkling_attention *attention,
                            uint32_t src, uint32_t dst, uint32_t visit, uint32_t pos);
int qw3_metal_inkling_logits(qw3_metal_inkling_session *workspace,
                             const qw3_metal_projection *output, uint32_t src, float cap,
                             float *logits);

/* Batched Inkling prefill API: processes n_tokens in lockstep per visit on
 * GPU, computing final logits only when logits != NULL (for the last token). */
int qw3_metal_inkling_upload_embd(qw3_metal_inkling_session *workspace,
                                  const float *embd, uint32_t dst);
int qw3_metal_inkling_batch_begin(qw3_metal_inkling_session *workspace, uint32_t n_tokens);
int qw3_metal_inkling_batch_embed(qw3_metal_inkling_session *workspace,
                                  const qw3_metal_projection *embedding,
                                  const int *tokens, uint32_t n_tokens, uint32_t dst);
int qw3_metal_inkling_batch_upload_embd(qw3_metal_inkling_session *workspace,
                                        const float *embd, uint32_t n_tokens,
                                        uint32_t dst);
int qw3_metal_inkling_batch_norm(qw3_metal_inkling_session *workspace,
                                 uint32_t vector, uint64_t weights, uint32_t n_tokens);
int qw3_metal_inkling_batch_vector_op(qw3_metal_inkling_session *workspace,
                                      uint32_t dst, uint32_t src, uint32_t count,
                                      uint32_t n_tokens, bool add);
int qw3_metal_inkling_batch_mix(qw3_metal_inkling_session *workspace,
                                uint32_t dst, uint32_t src, uint32_t history, uint32_t banks,
                                uint64_t query, uint32_t n_tokens);
int qw3_metal_inkling_batch_mix_norm(qw3_metal_inkling_session *workspace,
                                     uint32_t dst, uint32_t src, uint32_t history, uint32_t banks,
                                     uint64_t query, uint64_t norm_weights, uint32_t n_tokens);
int qw3_metal_inkling_batch_mix4(qw3_metal_inkling_session *workspace,
                                 uint32_t dst_base, uint32_t src, uint32_t history, uint32_t banks,
                                 uint64_t q_attn, uint64_t q_kv, uint32_t n_tokens);
int qw3_metal_inkling_batch_apply_control(qw3_metal_inkling_session *workspace,
                                          const qw3_metal_inkling_control *control,
                                          uint32_t state, uint32_t message, uint32_t n_tokens);
int qw3_metal_inkling_batch_apply_control_from(qw3_metal_inkling_session *workspace,
                                               const qw3_metal_inkling_control *control,
                                               uint32_t src_state, uint32_t dst_state,
                                               uint32_t message, uint32_t n_tokens);
int qw3_metal_inkling_batch_attend(qw3_metal_inkling_session *workspace,
                                   const qw3_metal_inkling_attention *attention,
                                   uint32_t src, uint32_t dst, uint32_t visit,
                                   uint32_t pos0, uint32_t n_tokens,
                                   float log_alpha, float log_floor);
int qw3_metal_inkling_batch_ffn(qw3_metal_inkling_session *workspace,
                                const qw3_metal_inkling_router *router,
                                const qw3_metal_inkling_moe_weights *moe,
                                uint32_t src, uint32_t dst,
                                float beta, float limit,
                                uint32_t visit, uint32_t pos0, uint32_t n_tokens,
                                uint64_t post_conv);
int qw3_metal_inkling_batch_finish(qw3_metal_inkling_session *workspace,
                                   const qw3_metal_projection *output,
                                   uint32_t src, uint32_t n_tokens,
                                   float cap, float *logits);

typedef struct qw3_metal_session qw3_metal_session;

typedef struct {
  uint32_t n_layer;
  uint32_t n_embd;
  uint32_t vocab_size;
  uint32_t n_head;
  uint32_t n_head_kv;
  uint32_t n_head_dim;
  uint32_t n_linear_qk_heads;
  uint32_t n_linear_v_heads;
  uint32_t n_linear_head_dim;
  uint32_t n_linear_qkv;
  uint32_t n_linear_inner;
  uint32_t n_linear_conv_k;
  uint32_t n_ff_dense;
  uint32_t n_expert;
  uint32_t full_attn_interval;
} qw3_metal_model_config;

typedef struct {
  uint64_t total_bytes;
  uint64_t gqa_kv_bytes;
  uint64_t deltanet_state_bytes;
  uint64_t conv_state_bytes;
  uint64_t logits_bytes;
  uint64_t scratch_bytes;
} qw3_metal_session_info;

typedef enum {
  QW3_METAL_STATE_GQA_K = 1,
  QW3_METAL_STATE_GQA_V = 2,
  QW3_METAL_STATE_GQA_FLASH_TAIL = 3,
  QW3_METAL_STATE_DELTANET = 4,
  QW3_METAL_STATE_CONV = 5,
  QW3_METAL_STATE_LOGITS = 6,
} qw3_metal_state_buffer;

typedef struct {
  uint32_t ctx_size;
  uint32_t vocab_size;
  uint32_t kv_type; /* 0=f32, 1=f16, 2=q8_0 */
  uint32_t n_full_layers;
  uint32_t n_linear_layers;
  uint32_t reserved;
  uint64_t kv_row_bytes;
  uint64_t flash_tail_layer_bytes;
  uint64_t deltanet_bytes;
  uint64_t conv_bytes;
  uint64_t logits_bytes;
} qw3_metal_state_info;

qw3_metal_session *qw3_metal_session_create(
    uint32_t ctx_size, const qw3_metal_model_config *config);
void qw3_metal_session_free(qw3_metal_session *s);
int qw3_metal_session_clear(qw3_metal_session *s);
qw3_metal_session_info qw3_metal_session_get_info(qw3_metal_session *s);
int qw3_metal_session_get_state_info(qw3_metal_session *s,
                                     qw3_metal_state_info *info);
int qw3_metal_session_read_state(qw3_metal_session *s,
                                 qw3_metal_state_buffer kind,
                                 uint32_t layer_slot, uint64_t offset,
                                 void *out, uint64_t bytes);
int qw3_metal_session_write_state(qw3_metal_session *s,
                                  qw3_metal_state_buffer kind,
                                  uint32_t layer_slot, uint64_t offset,
                                  const void *src, uint64_t bytes);
int qw3_metal_session_embed_q8_0(qw3_metal_session *s, uint64_t tensor_offset,
                                 uint32_t token, uint32_t n_embd, float *out);
int qw3_metal_session_embed_k(qw3_metal_session *s, uint64_t tensor_offset,
        uint32_t type, uint32_t token, uint32_t n_embd, float *out);
int qw3_metal_session_embed_q3_k(qw3_metal_session *s, uint64_t tensor_offset,
                                uint32_t token, uint32_t n_embd, float *out);
int qw3_metal_session_batch_embed_q8_0(qw3_metal_session *s,
                                       uint64_t tensor_offset,
                                       const uint32_t *tokens,
                                       uint32_t n_tokens,
                                       uint32_t n_embd);
int qw3_metal_session_batch_embed_k(qw3_metal_session *s, uint64_t tensor_offset,
        uint32_t type, const uint32_t *tokens, uint32_t n_tokens, uint32_t n_embd);
int qw3_metal_session_batch_embed_q3_k(qw3_metal_session *s,
                                      uint64_t tensor_offset,
                                      const uint32_t *tokens,
                                      uint32_t n_tokens,
                                      uint32_t n_embd);
int qw3_metal_session_batch_matmul_quant_x1_to_scratch(
    qw3_metal_session *s, uint64_t tensor_offset, uint32_t tensor_type,
    uint32_t n_tokens, uint32_t n_in, uint32_t n_out);
int qw3_metal_dense_quant_batch_available(uint32_t type, uint32_t n_tokens);
int qw3_metal_session_batch_dense_ffn(qw3_metal_session *s,
    uint64_t gate_offset, uint32_t gate_type,
    uint64_t up_offset, uint32_t up_type,
    uint64_t down_offset, uint32_t down_type,
    uint32_t n_tokens, uint32_t n_embd, uint32_t n_ff);
int qw3_metal_session_prepare_dense_ffn_batch(qw3_metal_session *s,
    uint32_t n_tokens, uint32_t n_embd, uint32_t n_ff);
int qw3_metal_session_copy_scratch_to_dense_ffn_row(qw3_metal_session *s,
    uint32_t row, uint32_t n_ff, int up);
int qw3_metal_session_copy_dense_hidden_to_inner(qw3_metal_session *s,
    uint32_t row, uint32_t n_ff);
int qw3_metal_session_batch_dense_ffn_mixed(qw3_metal_session *s,
    uint64_t gate_offset, uint32_t gate_type,
    uint64_t up_offset, uint32_t up_type,
    uint64_t down_offset, uint32_t down_type,
    uint32_t n_tokens, uint32_t n_embd, uint32_t n_ff);
int qw3_metal_session_batch_dense_ffn_mixed_next_norm(qw3_metal_session *s,
    uint64_t gate_offset, uint32_t gate_type,
    uint64_t up_offset, uint32_t up_type,
    uint64_t down_offset, uint32_t down_type,
    uint32_t n_tokens, uint32_t n_embd, uint32_t n_ff,
    uint64_t next_norm_offset, float eps, int next_write_f32);
int qw3_metal_session_batch_rmsnorm_weight_f32_x0_to_x1_ex(
    qw3_metal_session *s, uint64_t weight_offset, uint32_t n_tokens,
    uint32_t n, float eps, int write_f32);
/* M5 dense prefill policy and direct strided-kernel availability. */
int qw3_metal_dense_prefill_fast_enabled(uint32_t n_tokens);
int qw3_metal_dense_prefill_strided_enabled(uint32_t type, uint32_t n_tokens);
int qw3_metal_session_batch_dense_deltanet_projections(
    qw3_metal_session *s,
    uint64_t qkv_offset, uint32_t qkv_type,
    uint64_t z_offset, uint32_t z_type,
    uint32_t n_tokens, uint32_t n_embd,
    uint32_t n_qkv, uint32_t n_z);
int qw3_metal_session_batch_dense_deltanet_projections_layout(
    qw3_metal_session *s,
    uint64_t qkv_offset, uint32_t qkv_type,
    uint64_t z_offset, uint32_t z_type,
    uint32_t n_tokens, uint32_t n_embd,
    uint32_t n_qkv, uint32_t n_z,
    uint32_t scratch_qkv_offset, uint32_t scratch_z_offset, uint32_t scratch_stride);
int qw3_metal_session_batch_dense_gqa_projections(
    qw3_metal_session *s,
    uint64_t q_offset, uint32_t q_type,
    uint64_t k_offset, uint32_t k_type,
    uint64_t v_offset, uint32_t v_type,
    uint32_t n_tokens, uint32_t n_embd,
    uint32_t qg_n, uint32_t kv_n, uint32_t batch_mask);
int qw3_metal_session_batch_dense_gqa_projections_layout(
    qw3_metal_session *s,
    uint64_t q_offset, uint32_t q_type,
    uint64_t k_offset, uint32_t k_type,
    uint64_t v_offset, uint32_t v_type,
    uint32_t n_tokens, uint32_t n_embd,
    uint32_t qg_n, uint32_t kv_n, uint32_t batch_mask,
    uint32_t scratch_q_offset, uint32_t scratch_k_offset, uint32_t scratch_v_offset, uint32_t scratch_stride);
int qw3_metal_session_stage_dense_gqa_projections(
    qw3_metal_session *s, uint32_t n_tokens,
    uint32_t qg_n, uint32_t kv_n,
    uint32_t q_offset, uint32_t k_offset, uint32_t v_offset,
    uint32_t stride);
int qw3_metal_session_stage_dense_deltanet_projections(
    qw3_metal_session *s, uint32_t n_tokens,
    uint32_t n_qkv, uint32_t n_z,
    uint32_t qkv_offset, uint32_t z_offset, uint32_t stride);
int qw3_metal_session_copy_batch_scratch_to_x1(
    qw3_metal_session *s, uint32_t n_tokens, uint32_t n,
    uint32_t src_offset, uint32_t stride);
int qw3_metal_session_batch_dense_gqa_output_add(
    qw3_metal_session *s, uint64_t weight_offset, uint32_t weight_type,
    uint32_t n_tokens, uint32_t n_in, uint32_t n_embd);
int qw3_metal_session_batch_dense_gqa_output_add_layout(
    qw3_metal_session *s, uint64_t weight_offset, uint32_t weight_type,
    uint32_t n_tokens, uint32_t n_in, uint32_t n_embd,
    uint32_t input_offset, uint32_t input_stride);
int qw3_metal_session_batch_dense_gqa_output_residual_rmsnorm_layout(
    qw3_metal_session *s, uint64_t weight_offset, uint32_t weight_type,
    uint32_t n_tokens, uint32_t n_in, uint32_t n_embd,
    uint32_t input_offset, uint32_t input_stride,
    uint64_t norm_weight_offset, float eps, int write_f32);
int qw3_metal_session_matvec_iq3_s_pair_x1_to_scratch(
    qw3_metal_session *s, uint64_t gate_offset, uint64_t up_offset,
    uint32_t n_in, uint32_t n_out);
int qw3_metal_session_matvec_iq4_xs_pair_x1_to_scratch(
    qw3_metal_session *s, uint64_t gate_offset, uint64_t up_offset,
    uint32_t n_in, uint32_t n_out);
int qw3_metal_session_matvec_dense_pair_swiglu_x1_to_inner(
    qw3_metal_session *s,
    uint64_t gate_offset, uint32_t gate_type,
    uint64_t up_offset, uint32_t up_type,
    uint32_t n_in, uint32_t n_out);
int qw3_metal_session_matvec_dense_pair_x1_to_scratch(
    qw3_metal_session *s,
    uint64_t w0_offset, uint32_t w0_type, uint32_t n_out0, uint32_t out0_offset,
    uint64_t w1_offset, uint32_t w1_type, uint32_t n_out1, uint32_t out1_offset,
    uint32_t n_in);
int qw3_metal_session_matvec_quant_inner_add_x0(
    qw3_metal_session *s, uint64_t tensor_offset, uint32_t tensor_type,
    uint32_t n_in, uint32_t n_out);
int qw3_metal_session_gqa_project_cache_typed_prefill(
    qw3_metal_session *s,
    uint64_t q_weight_offset, uint64_t k_weight_offset,
    uint64_t v_weight_offset,
    uint32_t q_weight_type, uint32_t k_weight_type,
    uint32_t v_weight_type, uint32_t n_embd,
    uint64_t q_norm_weight_offset, uint64_t k_norm_weight_offset,
    uint32_t qg_n, uint32_t q_n, uint32_t kv_n,
    uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
    uint32_t rope_dim, uint32_t layer_slot, uint32_t pos,
    float rope_theta, float eps, uint32_t batch_row,
    uint32_t batch_mask);
int qw3_metal_session_copy_dense_attention_row_to_scratch(
    qw3_metal_session *s, uint32_t row, uint32_t n,
    uint32_t scratch_offset, int z_projection);
int qw3_metal_session_batch_rmsnorm_weight_f32_x0_inplace(
    qw3_metal_session *s, uint64_t weight_offset, uint32_t n_tokens,
    uint32_t n, float eps);
int qw3_metal_session_batch_rmsnorm_weight_f32_x0_to_x1(
    qw3_metal_session *s, uint64_t weight_offset, uint32_t n_tokens,
    uint32_t n, float eps);
int qw3_metal_session_batch_matmul_q8_0_x0_to_x1(qw3_metal_session *s,
                                                 uint64_t tensor_offset,
                                                 uint32_t n_tokens,
                                                 uint32_t n_in,
                                                 uint32_t n_out);
int qw3_metal_session_batch_matmul_q8_0_x1_to_scratch(
    qw3_metal_session *s, uint64_t tensor_offset, uint32_t n_tokens,
    uint32_t n_in, uint32_t n_out, uint32_t out_offset,
    uint32_t out_stride);
int qw3_metal_session_batch_matmul_q8_0_scratch_to_scratch(
    qw3_metal_session *s, uint64_t tensor_offset, uint32_t n_tokens,
    uint32_t n_in, uint32_t n_out, uint32_t in_offset,
    uint32_t out_offset, uint32_t stride);
int qw3_metal_session_batch_matmul_q8_0_scratch_to_x1(
    qw3_metal_session *s, uint64_t tensor_offset, uint32_t n_tokens,
    uint32_t n_in, uint32_t n_out, uint32_t in_offset, uint32_t in_stride);
int qw3_metal_session_batch_matmul_quant_x1_to_scratch_strided(
    qw3_metal_session *s, uint64_t tensor_offset, uint32_t tensor_type,
    uint32_t n_tokens, uint32_t n_in, uint32_t n_out, uint32_t out_offset,
    uint32_t out_stride);
int qw3_metal_session_batch_matmul_quant_scratch_to_x1_strided(
    qw3_metal_session *s, uint64_t tensor_offset, uint32_t tensor_type,
    uint32_t n_tokens, uint32_t n_in, uint32_t n_out, uint32_t in_offset,
    uint32_t in_stride);
int qw3_metal_session_batch_matmul_f32_x0_to_x1(qw3_metal_session *s,
                                                uint64_t tensor_offset,
                                                uint32_t n_tokens,
                                                uint32_t n_in,
                                                uint32_t n_out);
int qw3_metal_session_batch_matmul_f32_x1_to_scratch(
    qw3_metal_session *s, uint64_t tensor_offset, uint32_t n_tokens,
    uint32_t n_in, uint32_t n_out, uint32_t out_offset,
    uint32_t out_stride);
int qw3_metal_session_batch_matmul_f32_pair_x0_to_x1(
    qw3_metal_session *s, uint64_t tensor_a_offset, uint64_t tensor_b_offset,
    uint32_t n_tokens, uint32_t n_in, uint32_t n_out,
    uint32_t out_a_offset, uint32_t out_b_offset, uint32_t out_stride);
int qw3_metal_session_batch_matmul_f32_pair_x1_to_scratch(
    qw3_metal_session *s, uint64_t tensor_a_offset, uint64_t tensor_b_offset,
    uint32_t n_tokens, uint32_t n_in, uint32_t n_out,
    uint32_t out_a_offset, uint32_t out_b_offset, uint32_t out_stride);
int qw3_metal_session_batch_conv1d_step_from_scratch(
    qw3_metal_session *s, uint64_t weight_offset, uint32_t layer_slot,
    uint32_t n_tokens, uint32_t n_channels, uint32_t qkv_offset,
    uint32_t conv_offset, uint32_t stride);
int qw3_metal_session_batch_l2norm_qk_from_scratch(
    qw3_metal_session *s, uint32_t n_tokens, uint32_t conv_offset,
    uint32_t stride, uint32_t n_qk_heads, uint32_t head_dim, float eps);
int qw3_metal_session_batch_deltanet_fused_gdn_from_scratch(
    qw3_metal_session *s, uint64_t dt_bias_offset, uint64_t a_offset,
    uint64_t norm_weight_offset, uint32_t layer_slot, uint32_t n_tokens,
    uint32_t conv_offset, uint32_t z_offset, uint32_t alpha_offset,
    uint32_t beta_offset, uint32_t inner_offset, uint32_t stride,
    uint32_t q_heads, uint32_t v_heads, uint32_t head_dim, float eps);
int qw3_metal_session_batch_residual_rmsnorm_update_x0_from_scratch(
    qw3_metal_session *s, uint64_t weight_offset, uint32_t n_tokens,
    uint32_t n, uint32_t residual_offset, uint32_t residual_stride,
    float eps);
int qw3_metal_session_batch_gqa_norm_rope_from_scratch(
    qw3_metal_session *s, uint64_t q_norm_weight_offset,
    uint64_t k_norm_weight_offset, uint32_t n_tokens, uint32_t n_heads,
    uint32_t n_kv_heads, uint32_t head_dim, uint32_t rope_dim,
    uint32_t pos0, float rope_theta, float eps, uint32_t qg_offset,
    uint32_t k_offset, uint32_t q_tmp_offset, uint32_t k_tmp_offset,
    uint32_t q_rope_offset, uint32_t k_rope_offset, uint32_t gate_offset,
    uint32_t stride);
int qw3_metal_session_batch_gqa_causal_attn_from_scratch(
    qw3_metal_session *s, uint32_t n_tokens, uint32_t n_heads,
    uint32_t n_kv_heads, uint32_t head_dim, uint32_t q_offset,
    uint32_t gate_offset, uint32_t k_offset, uint32_t v_offset,
    uint32_t out_offset, uint32_t stride);
int qw3_metal_session_batch_gqa_write_cache_from_scratch(
    qw3_metal_session *s, uint32_t layer_slot, uint32_t pos0,
    uint32_t n_tokens, uint32_t n_kv_heads, uint32_t head_dim,
    uint32_t k_offset, uint32_t v_offset, uint32_t stride);
int qw3_metal_session_batch_gqa_cached_attn_from_scratch(
    qw3_metal_session *s, uint32_t layer_slot, uint32_t pos0,
    uint32_t n_tokens, uint32_t n_heads, uint32_t n_kv_heads,
    uint32_t head_dim, uint32_t q_offset, uint32_t gate_offset,
    uint32_t out_offset, uint32_t stride);
int qw3_metal_session_batch_router_topk_from_scratch(
    qw3_metal_session *s, uint32_t n_tokens, uint32_t router_offset,
    uint32_t stride, uint32_t n_router, uint32_t n_top,
    int *ids_out, float *weights_out);
int qw3_metal_session_batch_sparse_moe_topk_from_router_scratch(
    qw3_metal_session *s, uint64_t gate_offset, uint64_t up_offset,
    uint64_t down_offset, uint32_t down_type, uint32_t n_tokens,
    uint32_t n_active, uint32_t n_embd, uint32_t n_ff,
    uint32_t router_offset, uint32_t hidden_offset, uint32_t stride);
int qw3_metal_session_batch_silu_mul_scratch_to_scratch(
    qw3_metal_session *s, uint32_t n_tokens, uint32_t n,
    uint32_t a_offset, uint32_t b_offset, uint32_t out_offset,
    uint32_t stride);
int qw3_metal_session_batch_sigmoid_scale_scratch_add_x0(
    qw3_metal_session *s, uint32_t n_tokens, uint32_t n,
    uint32_t src_offset, uint32_t scalar_offset, uint32_t stride);
int qw3_metal_session_read_batch_x0(qw3_metal_session *s, float *out,
                                    uint32_t n_tokens, uint32_t n_out);
int qw3_metal_session_read_batch_x1(qw3_metal_session *s, float *out,
                                    uint32_t n_tokens, uint32_t n_out);
int qw3_metal_session_read_batch_scratch(qw3_metal_session *s, float *out,
                                         uint32_t n_tokens,
                                         uint32_t n_out);
int qw3_metal_session_prepare_dense_prefill_buffers(
    qw3_metal_session *s, uint32_t n_tokens, uint32_t n_embd);
int qw3_metal_session_copy_x0_x1_to_batch(qw3_metal_session *s,
    uint32_t row, uint32_t n, int copy_x1);
int qw3_metal_session_copy_batch_x1_to_x1(qw3_metal_session *s,
    uint32_t row, uint32_t n);
int qw3_metal_session_read_conv_state(qw3_metal_session *s,
                                      uint32_t layer_slot,
                                      uint32_t n_channels, float *out);
int qw3_metal_session_read_deltanet_state(qw3_metal_session *s,
                                          uint32_t layer_slot,
                                          uint32_t v_heads,
                                          uint32_t head_dim, float *out);
int qw3_metal_session_copy_batch_x0_to_x0(qw3_metal_session *s,
                                          uint32_t row, uint32_t n);
int qw3_metal_session_write_x0(qw3_metal_session *s, const float *x,
                               uint32_t n);
int qw3_metal_session_read_x0(qw3_metal_session *s, float *out, uint32_t n);
int qw3_metal_session_read_scratch(qw3_metal_session *s, float *out,
                                    uint32_t offset, uint32_t n);
int qw3_metal_session_add_moe_to_x0(qw3_metal_session *s, const float *moe,
                                    uint32_t n);
int qw3_metal_session_silu_mul_scratch_to_inner(qw3_metal_session *s,
                                                uint32_t a_offset,
                                                uint32_t b_offset, uint32_t n);
int qw3_metal_session_scale_x1_by_scratch_scalar_add_x0(qw3_metal_session *s,
                                                        uint32_t scalar_offset,
                                                        uint32_t n);
int qw3_metal_session_scale_x1_add_x0(qw3_metal_session *s, float scale,
                                      uint32_t n);
int qw3_metal_session_scale_scratch_add_x0(qw3_metal_session *s,
                                           uint32_t scratch_offset, float scale,
                                           uint32_t n);
int qw3_metal_session_rmsnorm_weight_f32(qw3_metal_session *s,
                                         uint64_t weight_offset, uint32_t n,
                                         float eps, float *out);
int qw3_metal_session_matvec_q8_0_x1(qw3_metal_session *s,
                                     uint64_t tensor_offset, uint32_t n_in,
                                     uint32_t n_out, float *out);
int qw3_metal_session_matvec_q8_0_x1_to_scratch(qw3_metal_session *s,
                                                uint64_t tensor_offset,
                                                uint32_t n_in, uint32_t n_out,
                                                uint32_t out_offset,
                                                float *out);
int qw3_metal_session_matvec_iq4_xs_x1_to_scratch(qw3_metal_session *s,
                                                   uint64_t tensor_offset,
                                                   uint32_t n_in,
                                                   uint32_t n_out,
                                                   uint32_t out_offset,
                                                   float *out);
int qw3_metal_session_matvec_iq2_xs_x1_to_scratch(qw3_metal_session *s,
                                                   uint64_t tensor_offset,
                                                   uint32_t n_in,
                                                   uint32_t n_out,
                                                   uint32_t out_offset,
                                                   float *out);
int qw3_metal_session_matvec_iq2_s_x1_to_scratch(qw3_metal_session *s,
                                                  uint64_t tensor_offset,
                                                  uint32_t n_in,
                                                  uint32_t n_out,
                                                  uint32_t out_offset,
                                                  float *out);
int qw3_metal_session_matvec_iq3_xxs_inner_to_x1(qw3_metal_session *s,
                                                  uint64_t tensor_offset,
                                                  uint32_t n_in,
                                                  uint32_t n_out,
                                                  float *out);
int qw3_metal_session_matvec_quant_x1_to_scratch(qw3_metal_session *s,
                                                  uint64_t tensor_offset,
                                                  uint32_t tensor_type,
                                                  uint32_t n_in,
                                                  uint32_t n_out,
                                                  uint32_t out_offset,
                                                  float *out);
int qw3_metal_session_matvec_quant_inner_to_x1(qw3_metal_session *s,
                                                uint64_t tensor_offset,
                                                uint32_t tensor_type,
                                                uint32_t n_in,
                                                uint32_t n_out,
                                                float *out);
int qw3_metal_session_matvec_q8_0_pair_x1_to_scratch(
    qw3_metal_session *s, uint64_t tensor_a_offset, uint64_t tensor_b_offset,
    uint32_t n_in, uint32_t n_out, uint32_t out_a_offset,
    uint32_t out_b_offset);
int qw3_metal_session_matvec_q8_0_pair_silu_x1_to_inner(
    qw3_metal_session *s, uint64_t tensor_a_offset, uint64_t tensor_b_offset,
    uint32_t n_in, uint32_t n_out);
int qw3_metal_session_shared_gate_up_silu_x1_to_inner(
    qw3_metal_session *s, uint64_t tensor_a_offset, uint64_t tensor_b_offset,
    uint64_t scalar_weight_offset, uint32_t n_in, uint32_t n_out,
    uint32_t scalar_offset);
int qw3_metal_session_conv1d_zero_from_scratch(qw3_metal_session *s,
                                               uint64_t weight_offset,
                                               uint32_t n_channels, float *out);
int qw3_metal_session_conv1d_step_from_scratch(qw3_metal_session *s,
                                               uint64_t weight_offset,
                                               uint32_t layer_slot,
                                               uint32_t n_channels, float *out,
                                               float *state_out);
int qw3_metal_session_l2norm_qk_from_conv(qw3_metal_session *s,
                                          uint32_t n_heads, uint32_t head_dim,
                                          float eps, float *q_out,
                                          float *k_out);
int qw3_metal_session_matvec_f32_x1_to_scratch(qw3_metal_session *s,
                                               uint64_t tensor_offset,
                                               uint32_t n_in, uint32_t n_out,
                                               uint32_t out_offset, float *out);
int qw3_metal_session_matvec_f32_pair_x1_to_scratch(
    qw3_metal_session *s, uint64_t tensor_a_offset, uint64_t tensor_b_offset,
    uint32_t n_in, uint32_t n_out, uint32_t out_a_offset,
    uint32_t out_b_offset);
int qw3_metal_session_router_topk_from_scratch(qw3_metal_session *s,
                                               uint32_t router_offset,
                                               uint32_t n_router,
                                               uint32_t n_top,
                                               int *ids_out,
                                               float *weights_out);
int qw3_metal_session_deltanet_recur_zero_from_buffers(
    qw3_metal_session *s, const float *beta, uint32_t q_heads, uint32_t v_heads,
    uint32_t head_dim, float *state_out, float *core_out);
int qw3_metal_session_deltanet_recur_from_buffers(
    qw3_metal_session *s, const float *beta, const float *gamma,
    uint32_t layer_slot, uint32_t q_heads, uint32_t v_heads, uint32_t head_dim,
    float *state_out, float *core_out);
int qw3_metal_session_deltanet_recur_from_scratch_gates(
    qw3_metal_session *s, uint64_t dt_bias_offset, uint64_t a_offset,
    uint32_t alpha_offset, uint32_t beta_offset, uint32_t layer_slot,
    uint32_t q_heads, uint32_t v_heads, uint32_t head_dim, float *state_out,
    float *core_out);
int qw3_metal_session_deltanet_fused_gdn_from_scratch(
    qw3_metal_session *s, uint64_t dt_bias_offset, uint64_t a_offset,
    uint64_t norm_weight_offset, uint32_t z_offset, uint32_t alpha_offset,
    uint32_t beta_offset, uint32_t layer_slot, uint32_t q_heads,
    uint32_t v_heads, uint32_t head_dim, float eps);
int qw3_metal_session_deltanet_tiled_gdn_from_scratch(
    qw3_metal_session *s, uint64_t dt_bias_offset, uint64_t a_offset,
    uint64_t norm_weight_offset, uint32_t z_offset, uint32_t alpha_offset,
    uint32_t beta_offset, uint32_t layer_slot, uint32_t q_heads,
    uint32_t v_heads, uint32_t head_dim, float eps);
int qw3_metal_session_deltanet_gated_rmsnorm_from_buffers(
    qw3_metal_session *s, uint64_t norm_weight_offset, uint32_t z_offset,
    uint32_t v_heads, uint32_t head_dim, float eps, float *out);
int qw3_metal_session_matvec_q8_0_inner_to_x1(qw3_metal_session *s,
                                              uint64_t tensor_offset,
                                              uint32_t n_in, uint32_t n_out,
                                              float *out);
int qw3_metal_session_matvec_q5_k_inner_to_x1(qw3_metal_session *s,
                                              uint64_t tensor_offset,
                                              uint32_t n_in, uint32_t n_out,
                                              float *out);
int qw3_metal_session_matvec_iq4_xs_inner_add_x0(
    qw3_metal_session *s, uint64_t tensor_offset,
    uint32_t n_in, uint32_t n_out);
int qw3_metal_session_matvec_q8_0_inner_scale_add_x0(qw3_metal_session *s,
                                                     uint64_t tensor_offset,
                                                     uint32_t n_in,
                                                     uint32_t n_out,
                                                     uint32_t scalar_offset);
int qw3_metal_session_matvec_iq3_s_expert_x1_to_scratch(
    qw3_metal_session *s, uint64_t tensor_offset, uint32_t expert,
    uint32_t n_in, uint32_t n_out, uint32_t out_offset, float *out);
int qw3_metal_session_matvec_iq4_xs_expert_inner_to_x1(qw3_metal_session *s,
                                                       uint64_t tensor_offset,
                                                       uint32_t expert,
                                                       uint32_t n_in,
                                                       uint32_t n_out);
int qw3_metal_session_matvec_q6_k_expert_inner_to_x1(qw3_metal_session *s,
                                                     uint64_t tensor_offset,
                                                     uint32_t expert,
                                                     uint32_t n_in,
                                                     uint32_t n_out);
int qw3_metal_session_matvec_iq4_xs_expert_inner_to_scratch(
    qw3_metal_session *s, uint64_t tensor_offset, uint32_t expert,
    uint32_t n_in, uint32_t n_out, uint32_t out_offset);
int qw3_metal_session_matvec_q6_k_expert_inner_to_scratch(
    qw3_metal_session *s, uint64_t tensor_offset, uint32_t expert,
    uint32_t n_in, uint32_t n_out, uint32_t out_offset);
int qw3_metal_session_sparse_moe_topk(qw3_metal_session *s,
                                      uint64_t gate_offset,
                                      uint64_t up_offset,
                                      uint64_t down_offset,
                                      uint32_t down_type,
                                      const int *ids,
                                      const float *weights,
                                      uint32_t n_active,
                                      uint32_t n_embd,
                                      uint32_t n_ff);
int qw3_metal_session_sparse_moe_topk_from_router_scratch(qw3_metal_session *s,
                                                          uint64_t gate_offset,
                                                          uint64_t up_offset,
                                                          uint64_t down_offset,
                                                          uint32_t down_type,
                                                          uint32_t n_active,
                                                          uint32_t n_embd,
                                                          uint32_t n_ff);
int qw3_metal_session_matvec_q8_0_x1_to_logits(qw3_metal_session *s,
                                               uint64_t tensor_offset,
                                               uint32_t n_in, uint32_t n_out,
                                               float *out);
int qw3_metal_session_matvec_q6_k_x1_to_logits(qw3_metal_session *s,
                                               uint64_t tensor_offset,
                                               uint32_t n_in, uint32_t n_out,
                                               float *out);
int qw3_metal_session_matvec_k_x1_to_logits(qw3_metal_session *s, uint64_t tensor_offset,
        uint32_t type, uint32_t n_in, uint32_t n_out, float *out);
int qw3_metal_session_matvec_q5_k_x1_to_logits(qw3_metal_session *s,
                                               uint64_t tensor_offset,
                                               uint32_t n_in, uint32_t n_out,
                                               float *out);
int qw3_metal_session_encode_argmax_logits(qw3_metal_session *s, uint32_t n);
int qw3_metal_session_argmax_logits(qw3_metal_session *s, uint32_t n,
                                    uint32_t *idx_out, float *val_out);
int qw3_metal_session_argmax_logits_repetition(qw3_metal_session *s,
                                               uint32_t n,
                                               const unsigned char *seen,
                                               float repeat_penalty,
                                               uint32_t *idx_out,
                                               float *val_out);
int qw3_metal_session_topk_logits_repetition(qw3_metal_session *s,
                                             uint32_t n, uint32_t k,
                                             const unsigned char *seen,
                                             float repeat_penalty,
                                             uint32_t *idx_out,
                                             float *val_out);
int qw3_metal_session_residual_rmsnorm_x0_x1(qw3_metal_session *s,
                                             uint64_t weight_offset, uint32_t n,
                                             float eps, float *out);
int qw3_metal_session_residual_rmsnorm_update_x0_x1(qw3_metal_session *s,
                                                    uint64_t weight_offset,
                                                    uint32_t n, float eps,
                                                    float *out);
int qw3_metal_session_gqa_project_cache(
    qw3_metal_session *s, uint64_t q_weight_offset, uint64_t k_weight_offset,
    uint64_t v_weight_offset, uint64_t q_norm_weight_offset,
    uint64_t k_norm_weight_offset, uint32_t qg_n, uint32_t q_n, uint32_t kv_n,
    uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim, uint32_t rope_dim,
    uint32_t layer_slot, uint32_t pos, float rope_theta, float eps,
    float *q_out, float *k_out, float *v_out, float *gate_out);
int qw3_metal_session_gqa_project_cache_typed(
    qw3_metal_session *s, uint64_t q_weight_offset,
    uint64_t k_weight_offset, uint64_t v_weight_offset,
    uint32_t q_weight_type, uint32_t k_weight_type,
    uint32_t v_weight_type, uint32_t n_embd,
    uint64_t q_norm_weight_offset, uint64_t k_norm_weight_offset,
    uint32_t qg_n, uint32_t q_n, uint32_t kv_n,
    uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
    uint32_t rope_dim, uint32_t layer_slot, uint32_t pos,
    float rope_theta, float eps,
    float *q_out, float *k_out, float *v_out, float *gate_out);
int qw3_metal_session_gqa_single_attn_out(qw3_metal_session *s,
                                          uint64_t out_weight_offset,
                                          uint32_t n_heads, uint32_t n_kv_heads,
                                          uint32_t head_dim, uint32_t n_embd,
                                          float *out);
int qw3_metal_session_gqa_single_attn_out_typed(qw3_metal_session *s,
                                                 uint64_t out_weight_offset,
                                                 uint32_t out_weight_type,
                                                 uint32_t n_heads,
                                                 uint32_t n_kv_heads,
                                                 uint32_t head_dim,
                                                 uint32_t n_embd,
                                                 float *out);
int qw3_metal_session_gqa_cached_attn_out(qw3_metal_session *s,
                                          uint64_t out_weight_offset,
                                          uint32_t n_ctx, uint32_t layer_slot,
                                          uint32_t n_heads, uint32_t n_kv_heads,
                                          uint32_t head_dim, uint32_t n_embd,
                                          float *out);
int qw3_metal_session_gqa_cached_attn_out_typed(qw3_metal_session *s,
                                                 uint64_t out_weight_offset,
                                                 uint32_t out_weight_type,
                                                 uint32_t n_ctx,
                                                 uint32_t layer_slot,
                                                 uint32_t n_heads,
                                                 uint32_t n_kv_heads,
                                                 uint32_t head_dim,
                                                 uint32_t n_embd,
                                                 float *out);

int qw3_metal_set_model_map_range(const void *model_map, uint64_t model_size,
                                  uint64_t map_offset, uint64_t map_size);
const char *qw3_metal_device_name(void);
int qw3_metal_rmsnorm_plain(const float *x, float *out, uint32_t n, float eps);
int qw3_metal_rmsnorm_weight_f32(const float *x, uint64_t weight_offset,
                                 float *out, uint32_t n, float eps);
int qw3_metal_embed_q8_0(uint64_t tensor_offset, uint32_t token,
                         uint32_t n_embd, float *out);
int qw3_metal_matvec_q8_0(uint64_t tensor_offset, const float *x, uint32_t n_in,
                          uint32_t n_out, float *out);
int qw3_metal_matvec_q6_k(uint64_t tensor_offset, const float *x, uint32_t n_in,
                          uint32_t n_out, float *out);
int qw3_metal_matvec_iq4_xs_expert(uint64_t tensor_offset, uint32_t expert,
                                   const float *x, uint32_t n_in,
                                   uint32_t n_out, float *out);
int qw3_metal_matvec_q6_k_expert(uint64_t tensor_offset, uint32_t expert,
                                 const float *x, uint32_t n_in, uint32_t n_out,
                                 float *out);
int qw3_metal_matvec_iq3_s_expert(uint64_t tensor_offset, uint32_t expert,
                                  const float *x, uint32_t n_in, uint32_t n_out,
                                  float *out);
int qw3_metal_matvec_f32(uint64_t tensor_offset, const float *x, uint32_t n_in,
                         uint32_t n_out, float *out);
int qw3_metal_deltanet_conv1d_zero(uint64_t weight_offset, const float *qkv,
                                   uint32_t n_channels, float *out);
int qw3_metal_deltanet_conv1d_step(uint64_t weight_offset, const float *qkv,
                                   const float *state_in, uint32_t n_channels,
                                   float *out, float *state_out);
int qw3_metal_l2norm_heads(const float *x, uint32_t n_heads, uint32_t head_dim,
                           float eps, float *out);
int qw3_metal_rope_heads(const float *x, uint32_t n_heads, uint32_t head_dim,
                         uint32_t rope_dim, int32_t pos, float theta,
                         float *out);
int qw3_metal_gqa_single_token_inner(const float *gate, const float *v,
                                     uint32_t n_heads, uint32_t n_kv_heads,
                                     uint32_t head_dim, float *out);
int qw3_metal_gqa_attend2_inner(const float *q, const float *gate,
                                const float *k_cache, const float *v_cache,
                                uint32_t n_heads, uint32_t n_kv_heads,
                                uint32_t head_dim, float *out);
int qw3_metal_gqa_attend_n_inner(const float *q, const float *gate,
                                 const float *k_cache, const float *v_cache,
                                 uint32_t n_ctx, uint32_t n_heads,
                                 uint32_t n_kv_heads, uint32_t head_dim,
                                 float *out);
int qw3_metal_deltanet_recur_zero(const float *q, const float *k,
                                  const float *v, const float *beta,
                                  uint32_t q_heads, uint32_t v_heads,
                                  uint32_t head_dim, float *state_out,
                                  float *core_out);
int qw3_metal_deltanet_recur(const float *state_in, const float *q,
                             const float *k, const float *v, const float *beta,
                             const float *gamma, uint32_t q_heads,
                             uint32_t v_heads, uint32_t head_dim,
                             float *state_out, float *core_out);
int qw3_metal_deltanet_gated_rmsnorm(uint64_t norm_weight_offset,
                                     const float *core, const float *z,
                                     uint32_t v_heads, uint32_t head_dim,
                                     float eps, float *out);
int qw3_metal_residual_rmsnorm_weight_f32(const float *x, const float *residual,
                                          uint64_t weight_offset, float *out,
                                          uint32_t n, float eps);
int qw3_metal_silu_mul(const float *a, const float *b, uint32_t n, float *out);
int qw3_metal_scale(const float *x, uint32_t n, float scale, float *out);
int qw3_metal_argmax(const float *x, uint32_t n, uint32_t *idx_out,
                     float *val_out);

/* Qwen4-Exp (Hyper-Connections, PLE, sigmoid-gated DeltaNet, IQ4_XS/Q4_K MoE). */
int qw3_metal_session_q4_prepare(qw3_metal_session *s, uint32_t n_tokens,
                                 uint32_t n_embd, uint32_t hc, uint32_t hc_lr,
                                 uint32_t ple_conv_hist, uint32_t prefill_stride);
int qw3_metal_session_q4_hc_init_from_host(qw3_metal_session *s,
                                           const float *emb_host,
                                           uint32_t n_tokens, uint32_t n_embd,
                                           uint32_t hc);
int qw3_metal_session_q4_ple_layer(qw3_metal_session *s,
                                   const float *ple_emb_host,
                                   uint64_t key_offset, uint64_t val_offset,
                                   uint64_t norm_key_offset,
                                   uint64_t norm_query_offset,
                                   uint64_t norm_conv_offset,
                                   uint64_t conv_w_offset,
                                   int conv_is_bf16,
                                   uint32_t n_tokens, uint32_t n_embd,
                                   uint32_t hc, uint32_t conv_k,
                                   uint32_t dilation, float eps);
int qw3_metal_session_q4_hc_mix_ex(qw3_metal_session *s,
                                   uint64_t norm_offset,
                                   uint64_t down_inject_offset,
                                   uint64_t down_offset,
                                   uint64_t inject_offset,
                                   uint64_t up_offset,
                                   int has_down_inject,
                                   int has_inject,
                                   int weights_bf16,
                                   int skip_norm,
                                   uint32_t n_tokens, uint32_t n_embd,
                                   uint32_t hc, uint32_t hc_lr, float eps,
                                   int to_batch_x1);
int qw3_metal_session_q4_hc_mix(qw3_metal_session *s,
                                uint64_t norm_offset,
                                uint64_t down_inject_offset,
                                uint64_t down_offset,
                                uint64_t inject_offset,
                                uint64_t up_offset,
                                int has_down_inject,
                                int has_inject,
                                uint32_t n_tokens, uint32_t n_embd,
                                uint32_t hc, uint32_t hc_lr, float eps,
                                int to_batch_x1);
int qw3_metal_session_q4_hc_mix_prenormed(qw3_metal_session *s,
                                          uint64_t down_inject_offset,
                                          uint64_t down_offset,
                                          uint64_t inject_offset,
                                          uint64_t up_offset,
                                          int has_down_inject,
                                          int has_inject,
                                          uint32_t n_tokens, uint32_t n_embd,
                                          uint32_t hc, uint32_t hc_lr, float eps,
                                          int to_batch_x1);
int qw3_metal_session_q4_hc_combine(qw3_metal_session *s, uint32_t n_tokens,
                                    uint32_t n_embd, uint32_t hc,
                                    int src_kind);
int qw3_metal_session_q4_hc_combine_norm(qw3_metal_session *s,
                                         uint64_t norm_offset,
                                         uint32_t n_tokens, uint32_t n_embd,
                                         uint32_t hc, float eps, int src_kind);
int qw3_metal_session_q4_zero_x0(qw3_metal_session *s, uint32_t n_tokens,
                                 uint32_t n_embd, int is_batch);
int qw3_metal_session_deltanet_tiled_gdn_sigmoid_from_scratch(
    qw3_metal_session *s, uint64_t dt_bias_offset, uint64_t a_offset,
    uint64_t norm_weight_offset, uint32_t z_offset, uint32_t alpha_offset,
    uint32_t beta_offset, uint32_t layer_slot, uint32_t q_heads,
    uint32_t v_heads, uint32_t head_dim, float eps);
int qw3_metal_session_batch_deltanet_fused_gdn_sigmoid_from_scratch(
    qw3_metal_session *s, uint64_t dt_bias_offset, uint64_t a_offset,
    uint64_t norm_weight_offset, uint32_t layer_slot, uint32_t n_tokens,
    uint32_t conv_offset, uint32_t z_offset, uint32_t alpha_offset,
    uint32_t beta_offset, uint32_t inner_offset, uint32_t stride,
    uint32_t q_heads, uint32_t v_heads, uint32_t head_dim, float eps);
int qw3_metal_session_q4_sparse_moe_topk_from_router_scratch(
    qw3_metal_session *s, uint64_t gate_offset, uint64_t up_offset,
    uint32_t gate_type, uint64_t down_offset, uint32_t down_type,
    uint32_t n_active, uint32_t n_embd, uint32_t n_ff);
int qw3_metal_session_q4_batch_sparse_moe_topk_from_router_scratch(
    qw3_metal_session *s, uint64_t gate_offset, uint64_t up_offset,
    uint32_t gate_type, uint64_t down_offset, uint32_t down_type,
    uint32_t n_tokens, uint32_t n_active, uint32_t n_embd, uint32_t n_ff,
    uint32_t router_offset, uint32_t hidden_offset, uint32_t stride);
int qw3_metal_session_q4_qsa_update_kpool(
    qw3_metal_session *s, uint64_t k_proj_offset, uint64_t k_norm_offset,
    uint32_t full_slot, uint32_t n_full_layers, uint32_t pos0,
    uint32_t n_tokens, uint32_t n_embd, uint32_t kpool, uint32_t idx_dim,
    uint32_t rope_dim, float rope_theta, float eps, int is_batch);
int qw3_metal_session_q4_qsa_sparse_attend(
    qw3_metal_session *s, uint64_t q_proj_offset, uint64_t q_norm_offset,
    uint32_t full_slot, uint32_t pos0, uint32_t n_tokens, uint32_t n_embd,
    uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
    uint32_t kpool, uint32_t idx_qh, uint32_t idx_dim, uint32_t budget_blocks,
    uint32_t rope_dim, float rope_theta, float eps, int is_batch,
    uint32_t q_offset, uint32_t gate_offset, uint32_t inner_offset,
    uint32_t stride);

typedef struct {
    uint64_t offset;
    uint64_t size;
} qw3_metal_map_range;

uint64_t qw3_metal_recommended_working_set_bytes(void);
int qw3_metal_set_model_map_ranges(const void *model_map, uint64_t model_size,
                                   const qw3_metal_map_range *ranges,
                                   uint32_t n_ranges);
int qw3_metal_session_q4_read_moe_inputs(
    qw3_metal_session *s, uint32_t n_tokens, uint32_t n_embd,
    uint32_t n_active, uint32_t router_offset, uint32_t stride,
    float *x1_out, int32_t *ids_out, float *weights_out);
int qw3_metal_session_q4_write_moe_output(
    qw3_metal_session *s, uint32_t n_tokens, uint32_t n_embd,
    const float *x0_in);
int qw3_metal_session_q4_add_moe_output(
    qw3_metal_session *s, uint32_t n_tokens, uint32_t n_embd,
    const float *x0_add);

#endif
