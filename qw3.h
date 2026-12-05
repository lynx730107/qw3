#ifndef QW3_H
#define QW3_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

/* Public engine boundary.
 *
 * qw3.c is a minimalist inference engine for the supported Qwen3 hybrid
 * profiles, including Qwen3.6-35B-A3B MoE and Qwen3.8-27B dense, following
 * the ds4.c philosophy: a small explicit model set, zero frameworks, vertical
 * code.
 *
 * Both validated profiles use hybrid Gated-DeltaNet / GQA attention. The
 * Qwen3.6 profile has sparse MoE feed-forward layers; Qwen3.8 has dense FFN
 * layers and a 64-layer trunk.
 *
 * Callers treat qw3_engine as the loaded model and qw3_session as one mutable
 * inference timeline.  A session owns the live KV cache (for GQA layers),
 * the DeltaNet recurrent state (for linear layers), and logits. */

typedef enum {
    QW3_BACKEND_METAL,
    QW3_BACKEND_CPU,
} qw3_backend;

typedef enum {
    QW3_THINK_NONE,
    QW3_THINK_ON,
    QW3_THINK_HIGH,
} qw3_think_mode;

/* Default sampling parameters. */
#define QW3_DEFAULT_TOP_P 1.0f
#define QW3_DEFAULT_MIN_P 0.05f

/* Downgrade THINK_HIGH to THINK_ON or THINK_NONE based on context size. */
qw3_think_mode qw3_think_mode_for_context(qw3_think_mode mode, int ctx_size);

typedef enum {
    QW3_LOG_DEFAULT,
    QW3_LOG_PREFILL,
    QW3_LOG_GENERATION,
    QW3_LOG_KVCACHE,
    QW3_LOG_TOOL,
    QW3_LOG_WARNING,
    QW3_LOG_TIMING,
    QW3_LOG_OK,
    QW3_LOG_ERROR,
} qw3_log_type;

typedef struct {
    int *v;
    int len;
    int cap;
} qw3_tokens;

typedef struct {
    int id;
    float logit;
    float logprob;
} qw3_token_score;

typedef struct qw3_engine qw3_engine;
typedef struct qw3_session qw3_session;

typedef void (*qw3_session_progress_fn)(void *ud, const char *event,
                                        int current, int total);
typedef bool (*qw3_session_interrupt_fn)(void *ud);

typedef struct {
    const char *model_path;
    qw3_backend backend;
    int n_threads;
    bool warm_weights;
    bool enable_inkling;
} qw3_engine_options;

typedef void (*qw3_token_emit_fn)(void *ud, int token);
typedef void (*qw3_generation_done_fn)(void *ud);

typedef struct {
    uint64_t total_bytes;
    uint64_t gqa_kv_bytes;       /* KV cache for the 10 full-attention layers */
    uint64_t deltanet_state_bytes; /* recurrent state for the 30 linear layers */
    uint64_t scratch_bytes;
} qw3_context_memory;

/* Engine lifecycle. */
int qw3_engine_open(qw3_engine **out, const qw3_engine_options *opt);
void qw3_engine_close(qw3_engine *e);
/* Yield/rebind Metal weight views between inference calls, preserving session
 * state and the CPU mmap. CPU is a no-op. No inference may run while inactive.
 * Returns 0 on success, -1 on failure. Useful when sharing RAM with audio. */
int qw3_engine_set_weights_active(qw3_engine *e, bool active);
int qw3_engine_layer_count(qw3_engine *e);
int qw3_engine_embd_dim(qw3_engine *e);
bool qw3_engine_is_dense(qw3_engine *e);
bool qw3_engine_is_inkling(qw3_engine *e);
bool qw3_engine_is_qwen4(qw3_engine *e);
bool qw3_inkling_encode_prompt(qw3_engine *e, const char *system, const char *text,
                               qw3_think_mode think, qw3_tokens *out);
bool qw3_inkling_encode_prompt_effort(qw3_engine *e, const char *system, const char *text,
                                      float effort, qw3_tokens *out);
void qw3_inkling_chat_append_effort(qw3_engine *e, qw3_tokens *out,
                                    qw3_think_mode think);
void qw3_inkling_chat_append_effort_level(qw3_engine *e, qw3_tokens *out,
                                          float effort);
int qw3_inkling_chat_control_id(qw3_engine *e, const char *text);
void qw3_engine_summary(qw3_engine *e);
/* Inspect an Inkling file without opening an inference session. Returns
 * false for other GGUF architectures. */
bool qw3_inspect_inkling_file(const char *path, FILE *fp);
void qw3_engine_inspect(qw3_engine *e, FILE *fp);
void qw3_engine_layer_types(qw3_engine *e, int layer, FILE *fp);
void qw3_engine_probe_token(qw3_engine *e, int token, FILE *fp);
int qw3_engine_trace_prompt(qw3_engine *e, const qw3_tokens *prompt,
                            int ctx_size, FILE *fp);
int qw3_engine_trace_prompt_json(qw3_engine *e, const qw3_tokens *prompt,
                                 int ctx_size, FILE *fp);
int qw3_engine_metal_rmsnorm_test(qw3_engine *e, FILE *fp);
int qw3_engine_metal_rmsnorm_weight_test(qw3_engine *e, int token, FILE *fp);
int qw3_engine_metal_embed_test(qw3_engine *e, int token, FILE *fp);
int qw3_engine_metal_matvec_q8_0_test(qw3_engine *e, int token, FILE *fp);
int qw3_engine_metal_deltanet_proj_test(qw3_engine *e, int token, FILE *fp);
int qw3_engine_metal_deltanet_conv_test(qw3_engine *e, int token, FILE *fp);
int qw3_engine_metal_deltanet_conv_step_test(qw3_engine *e, int token, FILE *fp);
int qw3_engine_metal_deltanet_l2norm_test(qw3_engine *e, int token, FILE *fp);
int qw3_engine_metal_deltanet_gates_test(qw3_engine *e, int token, FILE *fp);
int qw3_engine_metal_deltanet_recur_zero_test(qw3_engine *e, int token, FILE *fp);
int qw3_engine_metal_deltanet_recur_test(qw3_engine *e, int token, FILE *fp);
int qw3_engine_metal_deltanet_recur_step_test(qw3_engine *e, int token, FILE *fp);
int qw3_engine_metal_deltanet_gated_norm_test(qw3_engine *e, int token, FILE *fp);
int qw3_engine_metal_deltanet_out_test(qw3_engine *e, int token, FILE *fp);
int qw3_engine_metal_deltanet_branch_step_test(qw3_engine *e, int token, FILE *fp);
int qw3_engine_metal_deltanet_layer_step_test(qw3_engine *e, int token, FILE *fp);
int qw3_engine_metal_deltanet_layer2_test(qw3_engine *e, int token, FILE *fp);
int qw3_engine_metal_deltanet_layer4_test(qw3_engine *e, int token, FILE *fp);
int qw3_engine_metal_deltanet_layer8_test(qw3_engine *e, int token, FILE *fp);
int qw3_engine_metal_deltanet_branch_test(qw3_engine *e, int token, FILE *fp);
int qw3_engine_metal_deltanet_residual_norm_test(qw3_engine *e, int token, FILE *fp);
int qw3_engine_metal_moe_router_test(qw3_engine *e, int token, FILE *fp);
int qw3_engine_metal_moe_shared_test(qw3_engine *e, int token, FILE *fp);
int qw3_engine_metal_moe_iq4_down_test(qw3_engine *e, int token, FILE *fp);
int qw3_engine_metal_moe_q6_down_test(qw3_engine *e, int expert, FILE *fp);
int qw3_engine_metal_moe_iq3_test(qw3_engine *e, int token, FILE *fp);
int qw3_engine_metal_moe_sparse_top1_test(qw3_engine *e, int token, FILE *fp);
int qw3_engine_metal_moe_sparse_top8_test(qw3_engine *e, int token, FILE *fp);
int qw3_engine_metal_moe_layer_test(qw3_engine *e, int token, FILE *fp);
int qw3_engine_metal_moe_real_layer_test(qw3_engine *e, int token, FILE *fp);
int qw3_engine_metal_deltanet3_test(qw3_engine *e, int token, FILE *fp);
int qw3_engine_metal_mixed4_test(qw3_engine *e, int token, FILE *fp);
int qw3_engine_metal_mixed8_test(qw3_engine *e, int token, FILE *fp);
int qw3_engine_metal_mixed16_test(qw3_engine *e, int token, FILE *fp);
int qw3_engine_metal_mixed32_test(qw3_engine *e, int token, FILE *fp);
int qw3_engine_metal_mixed33_test(qw3_engine *e, int token, FILE *fp);
int qw3_engine_metal_mixed34_test(qw3_engine *e, int token, FILE *fp);
int qw3_engine_metal_mixed35_test(qw3_engine *e, int token, FILE *fp);
int qw3_engine_metal_mixed36_test(qw3_engine *e, int token, FILE *fp);
int qw3_engine_metal_mixed40_test(qw3_engine *e, int token, FILE *fp);
int qw3_engine_metal_logits_test(qw3_engine *e, int token, FILE *fp);
int qw3_engine_metal_decode_test(qw3_engine *e, const qw3_tokens *prompt,
                                 int ctx_size, FILE *fp);
int qw3_engine_metal_session_decode_test(qw3_engine *e,
                                         const qw3_tokens *prompt,
                                         int ctx_size, FILE *fp);
int qw3_engine_metal_session_test(qw3_engine *e, int ctx_size, FILE *fp);
int qw3_engine_metal_session_embed_test(qw3_engine *e, int token,
                                        int ctx_size, FILE *fp);
int qw3_engine_metal_session_rmsnorm_test(qw3_engine *e, int token,
                                          int ctx_size, FILE *fp);
int qw3_engine_metal_session_qkv_test(qw3_engine *e, int token,
                                      int ctx_size, FILE *fp);
int qw3_engine_metal_session_prefill_q8_batch_test(qw3_engine *e, int token,
                                                   int ctx_size, FILE *fp);
int qw3_engine_metal_session_gqa_prefill_batch_test(qw3_engine *e, int token,
                                                    int ctx_size, FILE *fp);
int qw3_engine_metal_session_z_test(qw3_engine *e, int token,
                                    int ctx_size, FILE *fp);
int qw3_engine_metal_session_conv_test(qw3_engine *e, int token,
                                       int ctx_size, FILE *fp);
int qw3_engine_metal_session_l2norm_test(qw3_engine *e, int token,
                                         int ctx_size, FILE *fp);
int qw3_engine_metal_session_gates_test(qw3_engine *e, int token,
                                        int ctx_size, FILE *fp);
int qw3_engine_metal_session_recur_zero_test(qw3_engine *e, int token,
                                             int ctx_size, FILE *fp);
int qw3_engine_metal_session_recur_step_test(qw3_engine *e, int token,
                                             int ctx_size, FILE *fp);
int qw3_engine_metal_session_gated_rmsnorm_test(qw3_engine *e, int token,
                                                int ctx_size, FILE *fp);
int qw3_engine_metal_session_attn_out_test(qw3_engine *e, int token,
                                           int ctx_size, FILE *fp);
int qw3_engine_metal_session_ffn_norm_test(qw3_engine *e, int token,
                                           int ctx_size, FILE *fp);
int qw3_engine_metal_session_gqa_project_test(qw3_engine *e, int token,
                                              int ctx_size, FILE *fp);
int qw3_engine_metal_session_gqa_single_test(qw3_engine *e, int token,
                                             int ctx_size, FILE *fp);
int qw3_engine_metal_session_gqa_cached2_test(qw3_engine *e, int token,
                                              int ctx_size, FILE *fp);
int qw3_engine_metal_session_quant_types_test(qw3_engine *e, int token,
                                             int ctx_size, FILE *fp);
int qw3_engine_metal_dense_logits_test(qw3_engine *e, int token,
                                      int ctx_size, FILE *fp);
int qw3_engine_metal_dense_greedy_test(qw3_engine *e, int token,
                                      int n_steps, int ctx_size, FILE *fp);
int qw3_engine_metal_session_gqa_cached_bench(qw3_engine *e, int token,
                                              int n_ctx, int ctx_size,
                                              FILE *fp);
int qw3_engine_metal_session_layer0_test(qw3_engine *e, int token,
                                         int ctx_size, FILE *fp);
int qw3_engine_metal_greedy_test(qw3_engine *e, const qw3_tokens *prompt,
                                 int ctx_size, int n_steps, FILE *fp);
int qw3_engine_metal_greedy_run(qw3_engine *e, const qw3_tokens *prompt,
                                int ctx_size, int n_steps, int quiet,
                                FILE *fp);
int qw3_engine_metal_gqa_project_test(qw3_engine *e, int token, FILE *fp);
int qw3_engine_metal_gqa_single_test(qw3_engine *e, int token, FILE *fp);
int qw3_engine_metal_gqa_attend2_test(qw3_engine *e, int token, FILE *fp);
int qw3_engine_metal_gqa_attend4_test(qw3_engine *e, int token, FILE *fp);
int qw3_engine_metal_gqa_branch4_test(qw3_engine *e, int token, FILE *fp);
int qw3_engine_metal_gqa_layer4_test(qw3_engine *e, int token, FILE *fp);
int qw3_engine_metal_gqa_real_layer_test(qw3_engine *e, int token, FILE *fp);
const char *qw3_backend_name(qw3_backend backend);
bool qw3_backend_supported(qw3_backend backend);

/* Thinking mode helpers. */
bool qw3_think_mode_enabled(qw3_think_mode mode);
const char *qw3_think_mode_name(qw3_think_mode mode);

/* Memory estimation. */
qw3_context_memory qw3_context_memory_estimate(qw3_backend backend,
                                                int ctx_size);
qw3_context_memory qw3_engine_context_memory_estimate(qw3_engine *e,
                                                       int ctx_size);

/* Logging. */
bool qw3_log_is_tty(FILE *fp);
void qw3_log(FILE *fp, qw3_log_type type, const char *fmt, ...);

/* Simple one-shot generation (CLI). */
int qw3_engine_generate_argmax(qw3_engine *e, const qw3_tokens *prompt,
                               int n_predict, int ctx_size,
                               qw3_token_emit_fn emit,
                               qw3_generation_done_fn done,
                               void *emit_ud,
                               qw3_session_progress_fn progress,
                               void *progress_ud);
int qw3_engine_metal_generate_argmax(qw3_engine *e, const qw3_tokens *prompt,
                                     int n_predict, int ctx_size,
                                     qw3_token_emit_fn emit,
                                     qw3_generation_done_fn done,
                                     void *emit_ud);
int qw3_engine_metal_generate_argmax_repetition(qw3_engine *e,
                                                const qw3_tokens *prompt,
                                                int n_predict, int ctx_size,
                                                int repeat_last_n,
                                                float repeat_penalty,
                                                qw3_token_emit_fn emit,
                                                qw3_generation_done_fn done,
                                                void *emit_ud);
int qw3_engine_metal_generate_sample(qw3_engine *e, const qw3_tokens *prompt,
                                     int n_predict, int ctx_size,
                                     float temperature, int top_k,
                                     float top_p, float min_p,
                                     uint64_t *rng,
                                     qw3_token_emit_fn emit,
                                     qw3_generation_done_fn done,
                                     void *emit_ud);

/* Token vector helpers. */
void qw3_tokens_push(qw3_tokens *tv, int token);
void qw3_tokens_free(qw3_tokens *tv);
void qw3_tokens_copy(qw3_tokens *dst, const qw3_tokens *src);
bool qw3_tokens_starts_with(const qw3_tokens *tokens,
                             const qw3_tokens *prefix);

/* Tokenizer. */
void qw3_tokenize_text(qw3_engine *e, const char *text, qw3_tokens *out);
void qw3_tokenize_rendered_chat(qw3_engine *e, const char *text,
                                qw3_tokens *out);

/* Chat template rendering (ChatML-style). */
void qw3_encode_chat_prompt(qw3_engine *e,
                            const char *system,
                            const char *prompt,
                            qw3_think_mode think_mode,
                            qw3_tokens *out);
void qw3_chat_append_message(qw3_engine *e, qw3_tokens *tokens,
                             const char *role, const char *content);
void qw3_chat_append_assistant_prefix(qw3_engine *e, qw3_tokens *tokens,
                                      qw3_think_mode think_mode);
void qw3_chat_append_assistant_end(qw3_engine *e, qw3_tokens *tokens);

/* Token text. */
char *qw3_token_text(qw3_engine *e, int token, size_t *len);
int qw3_token_id(qw3_engine *e, const char *text);
int qw3_vocab_size(qw3_engine *e);
int qw3_token_eos(qw3_engine *e);

/* Session: one mutable inference timeline with KV + DeltaNet state. */
int qw3_session_create(qw3_session **out, qw3_engine *e, int ctx_size);
void qw3_session_free(qw3_session *s);
void qw3_session_set_progress(qw3_session *s, qw3_session_progress_fn fn,
                              void *ud);

/* Synchronize the session to a full prompt token prefix. */
int qw3_session_sync(qw3_session *s, const qw3_tokens *prompt,
                     char *err, size_t errlen);
/* Check interruption before each prefill batch/token. Returns -2 on an
 * interrupt, after draining submitted Metal work; the evaluated prefix stays
 * valid for a later sync. Does not allocate another session or data buffer. */
int qw3_session_sync_interruptible(qw3_session *s, const qw3_tokens *prompt,
                                   qw3_session_interrupt_fn should_interrupt,
                                   void *ud, char *err, size_t errlen);
/* Append additional tokens to the current session state (using batched Metal
 * prefill when available). Computes logits only when compute_logits is true. */
int qw3_session_prefill_tokens_interruptible(qw3_session *s,
                                             const int *tokens, int n_tokens,
                                             bool compute_logits,
                                             qw3_session_interrupt_fn should_interrupt,
                                             void *ud, char *err, size_t errlen);
/* Append raw input embeddings (e.g. from vision encoder) directly into the
 * session at its current position, bypassing token embedding lookup and norm.
 * sentinel_tokens (optional, length n_tokens) stores negative sentinel IDs in
 * s->tokens so subsequent multi-turn prefix checks reuse KV cache across images. */
int qw3_session_eval_embeddings_interruptible(qw3_session *s,
                                              const float *embd, int n_tokens,
                                              int embd_dim,
                                              const int *sentinel_tokens,
                                              bool compute_logits,
                                              qw3_session_interrupt_fn should_interrupt,
                                              void *ud, char *err, size_t errlen);
int qw3_session_common_prefix(qw3_session *s, const qw3_tokens *prompt);

/* Sampling. */
int qw3_session_argmax(qw3_session *s);
int qw3_session_sample(qw3_session *s, float temperature, int top_k,
                       float top_p, float min_p, uint64_t *rng);
int qw3_session_sample_repetition(qw3_session *s, float temperature, int top_k,
                                  float top_p, float min_p, uint64_t *rng,
                                  const int *recent_tokens,
                                  int n_recent_tokens,
                                  float repeat_penalty);
int qw3_session_top_logprobs(qw3_session *s, qw3_token_score *out, int k);
int qw3_session_copy_logits(qw3_session *s, float *out, int cap);

/* Single-token eval. */
int qw3_session_eval(qw3_session *s, int token, char *err, size_t errlen);
/* Keep output logits on Metal when the session can sample there directly. */
int qw3_session_eval_gpu_logits(qw3_session *s, int token,
                                char *err, size_t errlen);

/* State management. */
void qw3_session_invalidate(qw3_session *s);
void qw3_session_rewind(qw3_session *s, int pos);
int qw3_session_pos(qw3_session *s);
int qw3_session_ctx(qw3_session *s);
const qw3_tokens *qw3_session_tokens(qw3_session *s);

/* Disk cache payload helpers. */
uint64_t qw3_session_payload_bytes(qw3_session *s);
int qw3_session_save_payload(qw3_session *s, FILE *fp,
                             char *err, size_t errlen);
int qw3_session_load_payload(qw3_session *s, FILE *fp,
                             uint64_t payload_bytes,
                             char *err, size_t errlen);

#endif
