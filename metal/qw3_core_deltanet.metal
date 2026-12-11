struct qw3_recur_zero_args { uint q_heads; uint v_heads; uint head_dim; };
kernel void qw3_deltanet_recur_zero(constant qw3_recur_zero_args &args,
                                     device const float *q,
                                     device const float *k,
                                     device const float *v,
                                     device const float *beta,
                                     device float *state_out,
                                     device float *core_out,
                                     threadgroup float *sh,
                                     uint hv [[threadgroup_position_in_grid]],
                                     ushort tid [[thread_index_in_threadgroup]],
                                     ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                     ushort lane [[thread_index_in_simdgroup]],
                                     ushort nt [[threads_per_threadgroup]]) {
    if (hv >= args.v_heads) return;
    uint hk = hv % args.q_heads;
    device const float *qh = q + uint64_t(hk) * args.head_dim;
    device const float *kh = k + uint64_t(hk) * args.head_dim;
    device const float *vh = v + uint64_t(hv) * args.head_dim;
    float dot = 0.0f;
    for (uint i = tid; i < args.head_dim; i += nt) dot += qh[i] * kh[i];
    dot = simd_sum(dot);
    if (lane == 0) sh[simd_idx] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dot = lane < 32 ? sh[lane] : 0.0f;
    dot = simd_sum(dot);
    float b = beta[hv];
    float scale = dot * rsqrt(float(args.head_dim)) * b;
    for (uint j = tid; j < args.head_dim; j += nt) core_out[uint64_t(hv) * args.head_dim + j] = scale * vh[j];
    uint state_n = args.head_dim * args.head_dim;
    device float *shv = state_out + uint64_t(hv) * state_n;
    for (uint idx = tid; idx < state_n; idx += nt) {
        uint i = idx / args.head_dim;
        uint j = idx - i * args.head_dim;
        shv[idx] = kh[i] * b * vh[j];
    }
}
kernel void qw3_deltanet_recur(constant qw3_recur_zero_args &args,
                                device const float *state_in,
                                device const float *q,
                                device const float *k,
                                device const float *v,
                                device const float *beta,
                                device const float *gamma,
                                device float *state_out,
                                device float *core_out,
                                uint2 pos [[thread_position_in_grid]]) {
    uint j = pos.x;
    uint hv = pos.y;
    if (hv >= args.v_heads || j >= args.head_dim) return;
    uint hk = hv % args.q_heads;
    uint state_n = args.head_dim * args.head_dim;
    device const float *qh = q + uint64_t(hk) * args.head_dim;
    device const float *kh = k + uint64_t(hk) * args.head_dim;
    device const float *vh = v + uint64_t(hv) * args.head_dim;
    device const float *sin = state_in + uint64_t(hv) * state_n;
    device float *sout = state_out + uint64_t(hv) * state_n;
    float g = gamma[hv];
    float sk = 0.0f;
    for (uint i = 0; i < args.head_dim; i++) sk += sin[i * args.head_dim + j] * g * kh[i];
    float d = beta[hv] * (vh[j] - sk);
    float out = 0.0f;
    for (uint i = 0; i < args.head_dim; i++) {
        uint idx = i * args.head_dim + j;
        float sv = sin[idx] * g + kh[i] * d;
        sout[idx] = sv;
        out += sv * qh[i];
    }
    core_out[uint64_t(hv) * args.head_dim + j] = out * rsqrt(float(args.head_dim));
}
struct qw3_recur_scratch_args { uint q_heads; uint v_heads; uint head_dim; uint alpha_offset; uint beta_offset; };
kernel void qw3_deltanet_recur_scratch_gates(constant qw3_recur_scratch_args &args,
                                             device const float *state_in,
                                             device const float *q,
                                             device const float *k,
                                             device const float *v,
                                             device const float *scratch,
                                             device const float *dt_bias,
                                             device const float *a,
                                             device float *state_out,
                                             device float *core_out,
                                             uint2 pos [[thread_position_in_grid]]) {
    uint j = pos.x;
    uint hv = pos.y;
    if (hv >= args.v_heads || j >= args.head_dim) return;
    uint hk = hv % args.q_heads;
    uint state_n = args.head_dim * args.head_dim;
    device const float *qh = q + uint64_t(hk) * args.head_dim;
    device const float *kh = k + uint64_t(hk) * args.head_dim;
    device const float *vh = v + uint64_t(hv) * args.head_dim;
    device const float *sin = state_in + uint64_t(hv) * state_n;
    device float *sout = state_out + uint64_t(hv) * state_n;
    float beta_raw = scratch[args.beta_offset + hv];
    float b = 1.0f / (1.0f + exp(-beta_raw));
    float alpha_raw = scratch[args.alpha_offset + hv] + dt_bias[hv];
    float sp = alpha_raw > 20.0f ? alpha_raw : (alpha_raw < -20.0f ? exp(alpha_raw) : log(1.0f + exp(alpha_raw)));
    float g = exp(sp * a[hv]);
    float sk = 0.0f;
    for (uint i = 0; i < args.head_dim; i++) sk += sin[i * args.head_dim + j] * g * kh[i];
    float d = b * (vh[j] - sk);
    float out = 0.0f;
    for (uint i = 0; i < args.head_dim; i++) {
        uint idx = i * args.head_dim + j;
        float sv = sin[idx] * g + kh[i] * d;
        sout[idx] = sv;
        out += sv * qh[i];
    }
    core_out[uint64_t(hv) * args.head_dim + j] = out * rsqrt(float(args.head_dim));
}
kernel void qw3_deltanet_prepare_scratch_gates(constant qw3_recur_scratch_args &args,
                                                device float *scratch,
                                                device const float *dt_bias,
                                                device const float *a,
                                                uint hv [[thread_position_in_grid]]) {
    if (hv >= args.v_heads) return;
    float beta_raw = scratch[args.beta_offset + hv];
    scratch[args.beta_offset + hv] = 1.0f / (1.0f + exp(-beta_raw));
    float alpha_raw = scratch[args.alpha_offset + hv] + dt_bias[hv];
    float sp = alpha_raw > 20.0f ? alpha_raw : (alpha_raw < -20.0f ? exp(alpha_raw) : log(1.0f + exp(alpha_raw)));
    scratch[args.alpha_offset + hv] = exp(sp * a[hv]);
}
kernel void qw3_deltanet_recur_scratch_gates_tiled(constant qw3_recur_scratch_args &args,
                                                   device const float *state_in,
                                                   device const float *q,
                                                   device const float *k,
                                                   device const float *v,
                                                   device const float *scratch,
                                                   device const float *dt_bias,
                                                   device const float *a,
                                                   device float *state_out,
                                                   device float *core_out,
                                                   uint2 group [[threadgroup_position_in_grid]],
                                                   ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                                   ushort lane [[thread_index_in_simdgroup]]) {
    uint hv = group.y;
    uint j = group.x * 4u + uint(simd_idx);
    if (hv >= args.v_heads || j >= args.head_dim) return;
    uint hk = hv % args.q_heads;
    uint state_n = args.head_dim * args.head_dim;
    device const float *qh = q + uint64_t(hk) * args.head_dim;
    device const float *kh = k + uint64_t(hk) * args.head_dim;
    device const float *vh = v + uint64_t(hv) * args.head_dim;
    device const float *sin = state_in + uint64_t(hv) * state_n;
    device float *sout = state_out + uint64_t(hv) * state_n;
    float b = 0.0f;
    float g = 0.0f;
    if (lane == 0) {
        b = scratch[args.beta_offset + hv];
        g = scratch[args.alpha_offset + hv];
    }
    b = simd_broadcast(b, 0);
    g = simd_broadcast(g, 0);
    uint i0 = uint(lane) * 4u;
    float4 sv = float4(sin[(i0 + 0u) * args.head_dim + j],
                       sin[(i0 + 1u) * args.head_dim + j],
                       sin[(i0 + 2u) * args.head_dim + j],
                       sin[(i0 + 3u) * args.head_dim + j]);
    float4 kv = *((device const float4 *)(kh + i0));
    float sk = simd_sum(dot(sv, kv));
    float d = b * (vh[j] - sk * g);
    sv = sv * g + kv * d;
    sout[(i0 + 0u) * args.head_dim + j] = sv.x;
    sout[(i0 + 1u) * args.head_dim + j] = sv.y;
    sout[(i0 + 2u) * args.head_dim + j] = sv.z;
    sout[(i0 + 3u) * args.head_dim + j] = sv.w;
    float4 qv = *((device const float4 *)(qh + i0));
    float out = simd_sum(dot(sv, qv));
    if (lane == 0) core_out[uint64_t(hv) * args.head_dim + j] = out * rsqrt(float(args.head_dim));
}
struct qw3_fused_gdn_args { uint q_heads; uint v_heads; uint head_dim; uint alpha_offset; uint beta_offset; uint z_offset; float eps; };
kernel void qw3_deltanet_fused_gdn_scratch(constant qw3_fused_gdn_args &args,
                                            device const float *state_in,
                                            device const float *q,
                                            device const float *k,
                                            device const float *v,
                                            device const float *scratch,
                                            device const float *dt_bias,
                                            device const float *a,
                                            device const float *w,
                                            device float *state_out,
                                            device float *inner_out,
                                            threadgroup float *sh,
                                            uint hv [[threadgroup_position_in_grid]],
                                            ushort j [[thread_index_in_threadgroup]],
                                            ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                            ushort lane [[thread_index_in_simdgroup]]) {
    if (hv >= args.v_heads || j >= args.head_dim) return;
    uint hk = hv % args.q_heads;
    uint state_n = args.head_dim * args.head_dim;
    device const float *qh = q + uint64_t(hk) * args.head_dim;
    device const float *kh = k + uint64_t(hk) * args.head_dim;
    device const float *vh = v + uint64_t(hv) * args.head_dim;
    device const float *sin = state_in + uint64_t(hv) * state_n;
    device float *sout = state_out + uint64_t(hv) * state_n;
    if (j == 0) {
        float beta_raw = scratch[args.beta_offset + hv];
        sh[0] = 1.0f / (1.0f + exp(-beta_raw));
        float alpha_raw = scratch[args.alpha_offset + hv] + dt_bias[hv];
        float sp = alpha_raw > 20.0f ? alpha_raw : (alpha_raw < -20.0f ? exp(alpha_raw) : log(1.0f + exp(alpha_raw)));
        sh[1] = exp(sp * a[hv]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float b = sh[0];
    float g = sh[1];
    float sk = 0.0f;
    for (uint i = 0; i < args.head_dim; i++) sk += sin[i * args.head_dim + j] * kh[i];
    float d = b * (vh[j] - sk * g);
    float sum = 0.0f;
    for (uint i = 0; i < args.head_dim; i++) {
        uint idx = i * args.head_dim + j;
        float sv = sin[idx] * g + kh[i] * d;
        sout[idx] = sv;
        sum += sv * qh[i];
    }
    float core = sum * rsqrt(float(args.head_dim));
    float ss = simd_sum(core * core);
    if (lane == 0) sh[simd_idx] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = lane < ((args.head_dim + 31u) / 32u) ? sh[lane] : 0.0f;
    ss = simd_sum(ss);
    float scale = rsqrt(ss / float(args.head_dim) + args.eps);
    float zi = scratch[args.z_offset + uint64_t(hv) * args.head_dim + j];
    float gate = zi / (1.0f + exp(-zi));
    inner_out[uint64_t(hv) * args.head_dim + j] = core * scale * w[j] * gate;
}
/* M5 dense decode: reuse the first 64 state values; preserve each column's
 * native FP32 accumulation order. No persistent state or weight conversion. */
kernel void qw3_deltanet_fused_gdn_cache64(constant qw3_fused_gdn_args &args,
                                            device const float *state_in,
                                            device const float *q,
                                            device const float *k,
                                            device const float *v,
                                            device const float *scratch,
                                            device const float *dt_bias,
                                            device const float *a,
                                            device const float *w,
                                            device float *state_out,
                                            device float *inner_out,
                                            threadgroup float *sh,
                                            uint hv [[threadgroup_position_in_grid]],
                                            ushort j [[thread_index_in_threadgroup]],
                                            ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                            ushort lane [[thread_index_in_simdgroup]]) {
    if (hv >= args.v_heads || j >= args.head_dim || args.head_dim != 128u) return;
    uint hk = hv % args.q_heads;
    uint state_n = args.head_dim * args.head_dim;
    device const float *qh = q + uint64_t(hk) * args.head_dim;
    device const float *kh = k + uint64_t(hk) * args.head_dim;
    device const float *vh = v + uint64_t(hv) * args.head_dim;
    device const float *sin = state_in + uint64_t(hv) * state_n;
    device float *sout = state_out + uint64_t(hv) * state_n;
    threadgroup float sh_k[128];
    threadgroup float sh_q[128];
    sh_k[j] = kh[j];
    sh_q[j] = qh[j];
    if (j == 0) {
        float beta_raw = scratch[args.beta_offset + hv];
        sh[0] = 1.0f / (1.0f + exp(-beta_raw));
        float alpha_raw = scratch[args.alpha_offset + hv] + dt_bias[hv];
        float sp = alpha_raw > 20.0f ? alpha_raw : (alpha_raw < -20.0f ? exp(alpha_raw) : log(1.0f + exp(alpha_raw)));
        sh[1] = exp(sp * a[hv]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float b = sh[0];
    float g = sh[1];
    constexpr uint CACHE_N = 64u;
    float cached[CACHE_N];
    float sk = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 128u; i++) {
        const float prior = sin[i * args.head_dim + j];
        if (i < CACHE_N) cached[i] = prior;
        sk += prior * sh_k[i];
    }
    float d = b * (vh[j] - sk * g);
    float sum = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 128u; i++) {
        uint idx = i * args.head_dim + j;
        float sv = (i < CACHE_N ? cached[i] : sin[idx]) * g + sh_k[i] * d;
        sout[idx] = sv;
        sum += sv * sh_q[i];
    }
    float core = sum * rsqrt(float(args.head_dim));
    float ss = simd_sum(core * core);
    if (lane == 0) sh[simd_idx] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = lane < ((args.head_dim + 31u) / 32u) ? sh[lane] : 0.0f;
    ss = simd_sum(ss);
    float scale = rsqrt(ss / float(args.head_dim) + args.eps);
    float zi = scratch[args.z_offset + uint64_t(hv) * args.head_dim + j];
    float gate = zi / (1.0f + exp(-zi));
    inner_out[uint64_t(hv) * args.head_dim + j] = core * scale * w[j] * gate;
}
struct qw3_batch_gdn_args { uint q_heads; uint v_heads; uint head_dim; uint n_tokens; uint conv_offset; uint z_offset; uint alpha_offset; uint beta_offset; uint inner_offset; uint stride; float eps; };
kernel void qw3_deltanet_batch_fused_gdn(constant qw3_batch_gdn_args &args,
                                        device float *state,
                                        device float *scratch,
                                        device const float *dt_bias,
                                        device const float *a,
                                        device const float *w,
                                        threadgroup float *sh,
                                        uint hv [[threadgroup_position_in_grid]],
                                        ushort j [[thread_index_in_threadgroup]],
                                        ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                        ushort lane [[thread_index_in_simdgroup]]) {
    if (hv >= args.v_heads || j >= args.head_dim) return;
    uint hk = hv % args.q_heads;
    uint qk_n = args.q_heads * args.head_dim;
    uint state_n = args.head_dim * args.head_dim;
    device float *st = state + uint64_t(hv) * state_n;
    for (uint t = 0; t < args.n_tokens; t++) {
        uint64_t base = uint64_t(t) * args.stride;
        device const float *qh = scratch + base + args.conv_offset + uint64_t(hk) * args.head_dim;
        device const float *kh = scratch + base + args.conv_offset + qk_n + uint64_t(hk) * args.head_dim;
        device const float *vh = scratch + base + args.conv_offset + 2u * qk_n + uint64_t(hv) * args.head_dim;
        if (j == 0) {
            float beta_raw = scratch[base + args.beta_offset + hv];
            sh[0] = 1.0f / (1.0f + exp(-beta_raw));
            float alpha_raw = scratch[base + args.alpha_offset + hv] + dt_bias[hv];
            float sp = alpha_raw > 20.0f ? alpha_raw : (alpha_raw < -20.0f ? exp(alpha_raw) : log(1.0f + exp(alpha_raw)));
            sh[1] = exp(sp * a[hv]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float b = sh[0];
        float g = sh[1];
        float sk = 0.0f;
        for (uint i = 0; i < args.head_dim; i++) sk += st[i * args.head_dim + j] * kh[i];
        float d = b * (vh[j] - sk * g);
        float sum = 0.0f;
        for (uint i = 0; i < args.head_dim; i++) {
            uint idx = i * args.head_dim + j;
            float sv = st[idx] * g + kh[i] * d;
            st[idx] = sv;
            sum += sv * qh[i];
        }
        float core = sum * rsqrt(float(args.head_dim));
        float ss = simd_sum(core * core);
        if (lane == 0) sh[2u + simd_idx] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ss = lane < 32 ? sh[2u + lane] : 0.0f;
        ss = simd_sum(ss);
        float scale = rsqrt(ss / float(args.head_dim) + args.eps);
        float zi = scratch[base + args.z_offset + uint64_t(hv) * args.head_dim + j];
        float gate = zi / (1.0f + exp(-zi));
        scratch[base + args.inner_offset + uint64_t(hv) * args.head_dim + j] = core * scale * w[j] * gate;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
kernel void qw3_deltanet_batch_recur_tiled(constant qw3_batch_gdn_args &args,
                                           device float *state,
                                           device float *scratch,
                                           device const float *dt_bias,
                                           device const float *a,
                                           uint2 group [[threadgroup_position_in_grid]],
                                           ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                           ushort lane [[thread_index_in_simdgroup]]) {
    uint hv = group.y;
    uint j = group.x * 4u + uint(simd_idx);
    if (hv >= args.v_heads || j >= args.head_dim) return;
    uint hk = hv % args.q_heads;
    uint qk_n = args.q_heads * args.head_dim;
    uint state_n = args.head_dim * args.head_dim;
    device float *st = state + uint64_t(hv) * state_n;
    uint i0 = uint(lane) * 4u;
    float a_hv = a[hv];
    float dt_hv = dt_bias[hv];
    float norm_scale = rsqrt(float(args.head_dim));
    for (uint t = 0; t < args.n_tokens; t++) {
        uint64_t base = uint64_t(t) * args.stride;
        device const float *qh = scratch + base + args.conv_offset + uint64_t(hk) * args.head_dim;
        device const float *kh = scratch + base + args.conv_offset + qk_n + uint64_t(hk) * args.head_dim;
        device const float *vh = scratch + base + args.conv_offset + 2u * qk_n + uint64_t(hv) * args.head_dim;
        float b = 0.0f;
        float g = 0.0f;
        if (lane == 0) {
            float beta_raw = scratch[base + args.beta_offset + hv];
            b = 1.0f / (1.0f + exp(-beta_raw));
            float alpha_raw = scratch[base + args.alpha_offset + hv] + dt_hv;
            float sp = alpha_raw > 20.0f ? alpha_raw : (alpha_raw < -20.0f ? exp(alpha_raw) : log(1.0f + exp(alpha_raw)));
            g = exp(sp * a_hv);
        }
        b = simd_broadcast(b, 0);
        g = simd_broadcast(g, 0);
        float4 sv = float4(st[(i0 + 0u) * args.head_dim + j],
                           st[(i0 + 1u) * args.head_dim + j],
                           st[(i0 + 2u) * args.head_dim + j],
                           st[(i0 + 3u) * args.head_dim + j]);
        float4 kv = *((device const float4 *)(kh + i0));
        float sk = simd_sum(dot(sv, kv));
        float d = b * (vh[j] - sk * g);
        sv = sv * g + kv * d;
        st[(i0 + 0u) * args.head_dim + j] = sv.x;
        st[(i0 + 1u) * args.head_dim + j] = sv.y;
        st[(i0 + 2u) * args.head_dim + j] = sv.z;
        st[(i0 + 3u) * args.head_dim + j] = sv.w;
        float4 qv = *((device const float4 *)(qh + i0));
        float out = simd_sum(dot(sv, qv));
        if (lane == 0) scratch[base + args.inner_offset + uint64_t(hv) * args.head_dim + j] = out * norm_scale;
    }
}
kernel void qw3_deltanet_batch_recur_tiled2(constant qw3_batch_gdn_args &args,
                                            device float *state,
                                            device float *scratch,
                                            device const float *dt_bias,
                                            device const float *a,
                                            uint2 group [[threadgroup_position_in_grid]],
                                            ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                            ushort lane [[thread_index_in_simdgroup]]) {
    uint hv = group.y;
    uint j0 = group.x * 8u + uint(simd_idx) * 2u;
    uint j1 = j0 + 1u;
    if (hv >= args.v_heads || j0 >= args.head_dim) return;
    uint hk = hv % args.q_heads;
    uint qk_n = args.q_heads * args.head_dim;
    uint state_n = args.head_dim * args.head_dim;
    device float *st = state + uint64_t(hv) * state_n;
    uint i0 = uint(lane) * 4u;
    float a_hv = a[hv];
    float dt_hv = dt_bias[hv];
    float norm_scale = rsqrt(float(args.head_dim));
    /* Each SIMD owns two independent state columns for the entire chunk.
     * Keep them in FP32 registers; no other group consumes intermediate
     * state. Only the per-token core output and the final state are shared. */
    float4 sv0 = float4(st[(i0 + 0u) * args.head_dim + j0],
                       st[(i0 + 1u) * args.head_dim + j0],
                       st[(i0 + 2u) * args.head_dim + j0],
                       st[(i0 + 3u) * args.head_dim + j0]);
    float4 sv1 = float4(st[(i0 + 0u) * args.head_dim + j1],
                       st[(i0 + 1u) * args.head_dim + j1],
                       st[(i0 + 2u) * args.head_dim + j1],
                       st[(i0 + 3u) * args.head_dim + j1]);
    for (uint t = 0; t < args.n_tokens; t++) {
        uint64_t base = uint64_t(t) * args.stride;
        device const float *qh = scratch + base + args.conv_offset + uint64_t(hk) * args.head_dim;
        device const float *kh = scratch + base + args.conv_offset + qk_n + uint64_t(hk) * args.head_dim;
        device const float *vh = scratch + base + args.conv_offset + 2u * qk_n + uint64_t(hv) * args.head_dim;
        float b = 0.0f;
        float g = 0.0f;
        if (lane == 0) {
            float beta_raw = scratch[base + args.beta_offset + hv];
            b = 1.0f / (1.0f + exp(-beta_raw));
            float alpha_raw = scratch[base + args.alpha_offset + hv] + dt_hv;
            float sp = alpha_raw > 20.0f ? alpha_raw : (alpha_raw < -20.0f ? exp(alpha_raw) : log(1.0f + exp(alpha_raw)));
            g = exp(sp * a_hv);
        }
        b = simd_broadcast(b, 0);
        g = simd_broadcast(g, 0);
        float4 kv = *((device const float4 *)(kh + i0));
        float4 qv = *((device const float4 *)(qh + i0));
        float sk0 = simd_sum(dot(sv0, kv));
        float d0 = b * (vh[j0] - sk0 * g);
        sv0 = sv0 * g + kv * d0;
        float out0 = simd_sum(dot(sv0, qv));
        if (lane == 0) scratch[base + args.inner_offset + uint64_t(hv) * args.head_dim + j0] = out0 * norm_scale;
        float sk1 = simd_sum(dot(sv1, kv));
        float d1 = b * (vh[j1] - sk1 * g);
        sv1 = sv1 * g + kv * d1;
        float out1 = simd_sum(dot(sv1, qv));
        if (lane == 0) scratch[base + args.inner_offset + uint64_t(hv) * args.head_dim + j1] = out1 * norm_scale;
    }
    st[(i0 + 0u) * args.head_dim + j0] = sv0.x;
    st[(i0 + 1u) * args.head_dim + j0] = sv0.y;
    st[(i0 + 2u) * args.head_dim + j0] = sv0.z;
    st[(i0 + 3u) * args.head_dim + j0] = sv0.w;
    st[(i0 + 0u) * args.head_dim + j1] = sv1.x;
    st[(i0 + 1u) * args.head_dim + j1] = sv1.y;
    st[(i0 + 2u) * args.head_dim + j1] = sv1.z;
    st[(i0 + 3u) * args.head_dim + j1] = sv1.w;
}
kernel void qw3_deltanet_batch_recur_tiled4(constant qw3_batch_gdn_args &args,
                                            device float *state,
                                            device float *scratch,
                                            device const float *dt_bias,
                                            device const float *a,
                                            uint2 group [[threadgroup_position_in_grid]],
                                            ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                            ushort lane [[thread_index_in_simdgroup]]) {
    uint hv = group.y;
    uint j0 = group.x * 16u + uint(simd_idx) * 4u;
    uint j1 = j0 + 1u;
    uint j2 = j0 + 2u;
    uint j3 = j0 + 3u;
    if (hv >= args.v_heads || j0 >= args.head_dim) return;
    uint hk = hv % args.q_heads;
    uint qk_n = args.q_heads * args.head_dim;
    uint state_n = args.head_dim * args.head_dim;
    device float *st = state + uint64_t(hv) * state_n;
    uint i0 = uint(lane) * 4u;
    for (uint t = 0; t < args.n_tokens; t++) {
        uint64_t base = uint64_t(t) * args.stride;
        device const float *qh = scratch + base + args.conv_offset + uint64_t(hk) * args.head_dim;
        device const float *kh = scratch + base + args.conv_offset + qk_n + uint64_t(hk) * args.head_dim;
        device const float *vh = scratch + base + args.conv_offset + 2u * qk_n + uint64_t(hv) * args.head_dim;
        float b = 0.0f;
        float g = 0.0f;
        if (lane == 0) {
            float beta_raw = scratch[base + args.beta_offset + hv];
            b = 1.0f / (1.0f + exp(-beta_raw));
            float alpha_raw = scratch[base + args.alpha_offset + hv] + dt_bias[hv];
            float sp = alpha_raw > 20.0f ? alpha_raw : (alpha_raw < -20.0f ? exp(alpha_raw) : log(1.0f + exp(alpha_raw)));
            g = exp(sp * a[hv]);
        }
        b = simd_broadcast(b, 0);
        g = simd_broadcast(g, 0);
        float4 kv = *((device const float4 *)(kh + i0));
        float4 qv = *((device const float4 *)(qh + i0));
        float4 sv0 = float4(st[(i0 + 0u) * args.head_dim + j0],
                            st[(i0 + 1u) * args.head_dim + j0],
                            st[(i0 + 2u) * args.head_dim + j0],
                            st[(i0 + 3u) * args.head_dim + j0]);
        float sk0 = simd_sum(dot(sv0, kv));
        float d0 = b * (vh[j0] - sk0 * g);
        sv0 = sv0 * g + kv * d0;
        st[(i0 + 0u) * args.head_dim + j0] = sv0.x;
        st[(i0 + 1u) * args.head_dim + j0] = sv0.y;
        st[(i0 + 2u) * args.head_dim + j0] = sv0.z;
        st[(i0 + 3u) * args.head_dim + j0] = sv0.w;
        float out0 = simd_sum(dot(sv0, qv));
        if (lane == 0) scratch[base + args.inner_offset + uint64_t(hv) * args.head_dim + j0] = out0 * rsqrt(float(args.head_dim));
        if (j1 < args.head_dim) {
            float4 sv1 = float4(st[(i0 + 0u) * args.head_dim + j1],
                                st[(i0 + 1u) * args.head_dim + j1],
                                st[(i0 + 2u) * args.head_dim + j1],
                                st[(i0 + 3u) * args.head_dim + j1]);
            float sk1 = simd_sum(dot(sv1, kv));
            float d1 = b * (vh[j1] - sk1 * g);
            sv1 = sv1 * g + kv * d1;
            st[(i0 + 0u) * args.head_dim + j1] = sv1.x;
            st[(i0 + 1u) * args.head_dim + j1] = sv1.y;
            st[(i0 + 2u) * args.head_dim + j1] = sv1.z;
            st[(i0 + 3u) * args.head_dim + j1] = sv1.w;
            float out1 = simd_sum(dot(sv1, qv));
            if (lane == 0) scratch[base + args.inner_offset + uint64_t(hv) * args.head_dim + j1] = out1 * rsqrt(float(args.head_dim));
        }
        if (j2 < args.head_dim) {
            float4 sv2 = float4(st[(i0 + 0u) * args.head_dim + j2],
                                st[(i0 + 1u) * args.head_dim + j2],
                                st[(i0 + 2u) * args.head_dim + j2],
                                st[(i0 + 3u) * args.head_dim + j2]);
            float sk2 = simd_sum(dot(sv2, kv));
            float d2 = b * (vh[j2] - sk2 * g);
            sv2 = sv2 * g + kv * d2;
            st[(i0 + 0u) * args.head_dim + j2] = sv2.x;
            st[(i0 + 1u) * args.head_dim + j2] = sv2.y;
            st[(i0 + 2u) * args.head_dim + j2] = sv2.z;
            st[(i0 + 3u) * args.head_dim + j2] = sv2.w;
            float out2 = simd_sum(dot(sv2, qv));
            if (lane == 0) scratch[base + args.inner_offset + uint64_t(hv) * args.head_dim + j2] = out2 * rsqrt(float(args.head_dim));
        }
        if (j3 < args.head_dim) {
            float4 sv3 = float4(st[(i0 + 0u) * args.head_dim + j3],
                                st[(i0 + 1u) * args.head_dim + j3],
                                st[(i0 + 2u) * args.head_dim + j3],
                                st[(i0 + 3u) * args.head_dim + j3]);
            float sk3 = simd_sum(dot(sv3, kv));
            float d3 = b * (vh[j3] - sk3 * g);
            sv3 = sv3 * g + kv * d3;
            st[(i0 + 0u) * args.head_dim + j3] = sv3.x;
            st[(i0 + 1u) * args.head_dim + j3] = sv3.y;
            st[(i0 + 2u) * args.head_dim + j3] = sv3.z;
            st[(i0 + 3u) * args.head_dim + j3] = sv3.w;
            float out3 = simd_sum(dot(sv3, qv));
            if (lane == 0) scratch[base + args.inner_offset + uint64_t(hv) * args.head_dim + j3] = out3 * rsqrt(float(args.head_dim));
        }
    }
}
kernel void qw3_deltanet_batch_gated_rmsnorm(constant qw3_batch_gdn_args &args,
                                             device float *scratch,
                                             device const float *w,
                                             threadgroup float *sh,
                                             uint group [[threadgroup_position_in_grid]],
                                             ushort tid [[thread_index_in_threadgroup]],
                                             ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                             ushort lane [[thread_index_in_simdgroup]],
                                             ushort nt [[threads_per_threadgroup]]) {
    uint t = group / args.v_heads;
    uint hv = group - t * args.v_heads;
    if (t >= args.n_tokens || hv >= args.v_heads) return;
    uint64_t base = uint64_t(t) * args.stride;
    device float *core = scratch + base + args.inner_offset + uint64_t(hv) * args.head_dim;
    device const float *z = scratch + base + args.z_offset + uint64_t(hv) * args.head_dim;
    float ss = 0.0f;
    for (uint i = tid; i < args.head_dim; i += nt) ss += core[i] * core[i];
    ss = simd_sum(ss);
    if (lane == 0) sh[simd_idx] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = lane < 32 ? sh[lane] : 0.0f;
    ss = simd_sum(ss);
    float scale = rsqrt(ss / float(args.head_dim) + args.eps);
    for (uint i = tid; i < args.head_dim; i += nt) {
        float zi = z[i];
        float gate = zi / (1.0f + exp(-zi));
        core[i] = core[i] * scale * w[i] * gate;
    }
}
struct qw3_gated_rmsnorm_args { uint v_heads; uint head_dim; float eps; };
kernel void qw3_deltanet_gated_rmsnorm(constant qw3_gated_rmsnorm_args &args,
                                      device const float *w,
                                      device const float *core,
                                      device const float *z,
                                      device float *out,
                                      threadgroup float *sh,
                                      uint hv [[threadgroup_position_in_grid]],
                                      ushort tid [[thread_index_in_threadgroup]],
                                      ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                      ushort lane [[thread_index_in_simdgroup]],
                                      ushort nt [[threads_per_threadgroup]]) {
    if (hv >= args.v_heads) return;
    device const float *src = core + uint64_t(hv) * args.head_dim;
    device const float *zg = z + uint64_t(hv) * args.head_dim;
    device float *dst = out + uint64_t(hv) * args.head_dim;
    float ss = 0.0f;
    for (uint i = tid; i < args.head_dim; i += nt) ss += src[i] * src[i];
    ss = simd_sum(ss);
    if (lane == 0) sh[simd_idx] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = lane < 32 ? sh[lane] : 0.0f;
    ss = simd_sum(ss);
    float scale = rsqrt(ss / float(args.head_dim) + args.eps);
    for (uint i = tid; i < args.head_dim; i += nt) {
        float zi = zg[i];
        float gate = zi / (1.0f + exp(-zi));
        dst[i] = src[i] * scale * w[i] * gate;
    }
}
kernel void qw3_residual_rmsnorm_weight_f32(constant qw3_rmsnorm_args &args,
                                           device const float *x,
                                           device const float *residual,
                                           device const float *w,
                                           device float *y,
                                           threadgroup float *sh,
                                           ushort tid [[thread_index_in_threadgroup]],
                                           ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                           ushort lane [[thread_index_in_simdgroup]],
                                           ushort nt [[threads_per_threadgroup]]) {
    float ss = 0.0f;
    for (uint i = tid; i < args.n; i += nt) {
        float v = x[i] + residual[i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0) sh[simd_idx] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = lane < 32 ? sh[lane] : 0.0f;
    ss = simd_sum(ss);
    float scale = rsqrt(ss / float(args.n) + args.eps);
    for (uint i = tid; i < args.n; i += nt) y[i] = (x[i] + residual[i]) * scale * w[i];
}
kernel void qw3_residual_rmsnorm_update_x0(constant qw3_rmsnorm_args &args,
                                           device float *x0,
                                           device const float *residual,
                                           device const float *w,
                                           device float *y,
                                           threadgroup float *sh,
                                           ushort tid [[thread_index_in_threadgroup]],
                                           ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                           ushort lane [[thread_index_in_simdgroup]],
                                           ushort nt [[threads_per_threadgroup]]) {
    float ss = 0.0f;
    for (uint i = tid; i < args.n; i += nt) {
        float v = x0[i] + residual[i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0) sh[simd_idx] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = lane < 32 ? sh[lane] : 0.0f;
    ss = simd_sum(ss);
    float scale = rsqrt(ss / float(args.n) + args.eps);
    for (uint i = tid; i < args.n; i += nt) {
        float v = x0[i] + residual[i];
        x0[i] = v;
        y[i] = v * scale * w[i];
    }
}
struct qw3_residual_batch_args { uint n; float eps; uint n_tokens; uint residual_offset; uint residual_stride; };
kernel void qw3_residual_rmsnorm_batch_update_x0(constant qw3_residual_batch_args &args,
                                                 device float *x0,
                                                 device const float *residual,
                                                 device const float *w,
                                                 device float *y,
                                                 threadgroup float *sh,
                                                 uint row [[threadgroup_position_in_grid]],
                                                 ushort tid [[thread_index_in_threadgroup]],
                                                 ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                                 ushort lane [[thread_index_in_simdgroup]],
                                                 ushort nt [[threads_per_threadgroup]]) {
    if (row >= args.n_tokens) return;
    device float *xr = x0 + uint64_t(row) * args.n;
    device const float *rr = residual + uint64_t(row) * args.residual_stride + args.residual_offset;
    device float *yr = y + uint64_t(row) * args.n;
    float ss = 0.0f;
    for (uint i = tid; i < args.n; i += nt) { float v = xr[i] + rr[i]; ss += v * v; }
    ss = simd_sum(ss);
    if (lane == 0) sh[simd_idx] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = lane < 32 ? sh[lane] : 0.0f;
    ss = simd_sum(ss);
    float scale = rsqrt(ss / float(args.n) + args.eps);
    for (uint i = tid; i < args.n; i += nt) { float v = xr[i] + rr[i]; xr[i] = v; yr[i] = v * scale * w[i]; }
}
struct qw3_residual_batch_f16_args { uint n; float eps; uint n_tokens; uint residual_offset; uint residual_stride; uint write_f32; };
kernel void qw3_residual_rmsnorm_batch_update_x0_f16(constant qw3_residual_batch_f16_args &args,
                                                     device float *x0,
                                                     device const float *residual,
                                                     device const float *w,
                                                     device float *y_f32,
                                                     device half *y_f16,
                                                     threadgroup float *sh,
                                                     uint row [[threadgroup_position_in_grid]],
                                                     ushort tid [[thread_index_in_threadgroup]],
                                                     ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                                     ushort lane [[thread_index_in_simdgroup]],
                                                     ushort nt [[threads_per_threadgroup]]) {
    if (row >= args.n_tokens) return;
    device float *xr = x0 + uint64_t(row) * args.n;
    device const float *rr = residual + uint64_t(row) * args.residual_stride + args.residual_offset;
    device float *yr = y_f32 + uint64_t(row) * args.n;
    device half *yf16 = y_f16 + uint64_t(row) * args.n;
    float ss = 0.0f;
    for (uint i = tid; i < args.n; i += nt) { float v = xr[i] + rr[i]; ss += v * v; }
    ss = simd_sum(ss);
    if (lane == 0) sh[simd_idx] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = lane < 32 ? sh[lane] : 0.0f;
    ss = simd_sum(ss);
    float scale = rsqrt(ss / float(args.n) + args.eps);
    if (args.write_f32) {
        for (uint i = tid; i < args.n; i += nt) {
            float v = xr[i] + rr[i];
            xr[i] = v;
            float yn = v * scale * w[i];
            yr[i] = yn;
            yf16[i] = half(yn);
        }
    } else {
        for (uint i = tid; i < args.n; i += nt) {
            float v = xr[i] + rr[i];
            xr[i] = v;
            yf16[i] = half(v * scale * w[i]);
        }
    }
}
struct qw3_unary_args { uint n; float scale; };
kernel void qw3_round_f16_inplace(constant uint &n,
                                 device float *x,
                                 uint gid [[thread_position_in_grid]]) {
    if (gid < n) x[gid] = float(half(x[gid]));
}
kernel void qw3_silu_mul(constant qw3_unary_args &args,
                         device const float *a,
                         device const float *b,
                         device float *out,
                         uint gid [[thread_position_in_grid]]) {
    if (gid >= args.n) return;
    float x = a[gid];
    out[gid] = (x / (1.0f + exp(-x))) * b[gid];
}
kernel void qw3_silu_mul_to_f16(constant qw3_unary_args &args,
                                device const float *a,
                                device const float *b,
                                device half *out_f16,
                                uint gid [[thread_position_in_grid]]) {
    if (gid >= args.n) return;
    float x = a[gid];
    out_f16[gid] = half((x / (1.0f + exp(-x))) * b[gid]);
}
kernel void qw3_scale(constant qw3_unary_args &args,
                       device const float *x,
                       device float *out,
                       uint gid [[thread_position_in_grid]]) {
    if (gid >= args.n) return;
    out[gid] = x[gid] * args.scale;
}
struct qw3_offset_args { uint n; uint a_offset; uint b_offset; };
kernel void qw3_add_moe_to_x0(constant qw3_unary_args &args,
                              device float *x0,
                              device const float *x1,
                              device const float *moe,
                              uint gid [[thread_position_in_grid]]) {
    if (gid >= args.n) return;
    x0[gid] = x0[gid] + moe[gid];
}
kernel void qw3_silu_mul_offsets(constant qw3_offset_args &args,
                                  device const float *scratch,
                                  device float *out,
                                  uint gid [[thread_position_in_grid]]) {
    if (gid >= args.n) return;
    float x = scratch[args.a_offset + gid];
    float y = scratch[args.b_offset + gid];
    out[gid] = (x / (1.0f + exp(-x))) * y;
}
struct qw3_rows_offset_args { uint n; uint n_rows; uint stride; uint a_offset; uint b_offset; uint out_offset; };
kernel void qw3_silu_mul_rows_offsets(constant qw3_rows_offset_args &args,
                                       device const float *scratch,
                                       device float *out,
                                       uint gid [[thread_position_in_grid]]) {
    uint total = args.n * args.n_rows;
    if (gid >= total) return;
    uint row = gid / args.n;
    uint col = gid - row * args.n;
    uint base = row * args.stride;
    float x = scratch[base + args.a_offset + col];
    float y = scratch[base + args.b_offset + col];
    out[base + args.out_offset + col] = (x / (1.0f + exp(-x))) * y;
}
kernel void qw3_scale_x1_scalar_add_x0(constant qw3_offset_args &args,
                                      device float *x0,
                                      device const float *x1,
                                      device const float *scratch,
                                      uint gid [[thread_position_in_grid]]) {
    if (gid >= args.n) return;
    float raw = scratch[args.a_offset];
    float scale = 1.0f / (1.0f + exp(-raw));
    x0[gid] = x0[gid] + x1[gid] * scale;
}
kernel void qw3_scale_x1_add_x0(constant qw3_unary_args &args,
                                device float *x0,
                                device const float *x1,
                                uint gid [[thread_position_in_grid]]) {
    if (gid >= args.n) return;
    x0[gid] = x0[gid] + x1[gid] * args.scale;
}
kernel void qw3_scale_scratch_add_x0(constant qw3_offset_args &args,
                                     constant float &scale,
                                     device float *x0,
                                     device const float *scratch,
                                     uint gid [[thread_position_in_grid]]) {
    if (gid >= args.n) return;
    x0[gid] = x0[gid] + scratch[args.a_offset + gid] * scale;
}
kernel void qw3_sigmoid_scale_scratch_add_x0_rows(constant qw3_rows_offset_args &args,
                                                 device float *x0,
                                                 device const float *scratch,
                                                 uint gid [[thread_position_in_grid]]) {
    uint total = args.n * args.n_rows;
    if (gid >= total) return;
    uint row = gid / args.n;
    uint col = gid - row * args.n;
    uint base = row * args.stride;
    float raw = scratch[base + args.b_offset];
    float scale = 1.0f / (1.0f + exp(-raw));
    x0[row * args.n + col] = x0[row * args.n + col] + scratch[base + args.a_offset + col] * scale;
}
kernel void qw3_scale_scratch_add_x0_slot(constant qw3_offset_args &args,
                                          constant uint &slot,
                                          device float *x0,
                                          device const float *scratch,
                                          device const float *weights,
                                          uint gid [[thread_position_in_grid]]) {
    if (gid >= args.n) return;
    x0[gid] = x0[gid] + scratch[args.a_offset + gid] * weights[slot];
}
kernel void qw3_router_top8(device const float *router,
                            device int *ids,
                            device float *weights,
                            uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float vals[256];
    threadgroup int best[256];
    threadgroup float selected[8];
    threadgroup int selected_ids[8];
    for (uint rank = 0; rank < 8u; rank++) {
        float v = router[tid];
        for (uint k = 0; k < rank; k++) if (selected_ids[k] == int(tid)) v = -INFINITY;
        vals[tid] = v;
        best[tid] = int(tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                float rv = vals[tid + stride];
                int ri = best[tid + stride];
                if (rv > vals[tid] || (rv == vals[tid] && ri < best[tid])) {
                    vals[tid] = rv;
                    best[tid] = ri;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0) { ids[rank] = best[0]; selected_ids[rank] = best[0]; selected[rank] = vals[0]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        float sum = 0.0f;
        for (uint k = 0; k < 8u; k++) { weights[k] = exp(selected[k] - selected[0]); sum += weights[k]; }
        for (uint k = 0; k < 8u; k++) weights[k] /= sum;
    }
}
struct qw3_router_batch_args { uint n_tokens; uint router_offset; uint stride; };
kernel void qw3_router_top8_batch(constant qw3_router_batch_args &args,
                                  device const float *scratch,
                                  device int *ids,
                                  device float *weights,
                                  uint token [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    if (token >= args.n_tokens) return;
    threadgroup float vals[256];
    threadgroup int best[256];
    threadgroup float selected[8];
    threadgroup int selected_ids[8];
    device const float *router = scratch + uint64_t(token) * uint64_t(args.stride) + uint64_t(args.router_offset);
    device int *row_ids = ids + uint64_t(token) * 8ull;
    device float *row_weights = weights + uint64_t(token) * 8ull;
    for (uint rank = 0; rank < 8u; rank++) {
        float v = router[tid];
        for (uint k = 0; k < rank; k++) if (selected_ids[k] == int(tid)) v = -INFINITY;
        vals[tid] = v;
        best[tid] = int(tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                float rv = vals[tid + stride];
                int ri = best[tid + stride];
                if (rv > vals[tid] || (rv == vals[tid] && ri < best[tid])) {
                    vals[tid] = rv;
                    best[tid] = ri;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0) { row_ids[rank] = best[0]; selected_ids[rank] = best[0]; selected[rank] = vals[0]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        float sum = 0.0f;
        for (uint k = 0; k < 8u; k++) { row_weights[k] = exp(selected[k] - selected[0]); sum += row_weights[k]; }
        for (uint k = 0; k < 8u; k++) row_weights[k] /= sum;
    }
}

/* Eight lanes per state column; preserve tiled2 reduction ordering.
 * Fixed head_dim=128, selected only for validated M5 dense chunks. */
inline float qw3_gdn_packed_tree4(thread const float *p) {
#pragma clang fp reassociate(off)
    return (p[0]+p[1])+(p[2]+p[3]);
}
/* Precompute b and g in-place into beta_offset and alpha_offset once per (t, hv),
 * eliminating 32x redundant exp/log across the 8 TGs x 4 simdgroups in packed8. */
kernel void qw3_deltanet_batch_prep_gates(constant qw3_batch_gdn_args &args,
    device float *scratch, device const float *dt_bias,
    device const float *a, uint2 gid [[thread_position_in_grid]]) {
    const uint hv = gid.x;
    const uint t = gid.y;
    if (hv >= args.v_heads || t >= args.n_tokens) return;
    const uint64_t base = uint64_t(t) * args.stride;
    const float beta_raw = scratch[base + args.beta_offset + hv];
    const float b = 1.0f / (1.0f + exp(-beta_raw));
    const float alpha_raw = scratch[base + args.alpha_offset + hv] + dt_bias[hv];
    const float sp = alpha_raw > 20.0f ? alpha_raw :
        (alpha_raw < -20.0f ? exp(alpha_raw) : log(1.0f + exp(alpha_raw)));
    const float g = exp(sp * a[hv]);
    scratch[base + args.beta_offset + hv] = b;
    scratch[base + args.alpha_offset + hv] = g;
}

kernel void qw3_deltanet_batch_recur_packed8_precomp(constant qw3_batch_gdn_args &args,
    device float *state, device float *scratch,
    uint2 group [[threadgroup_position_in_grid]],
    ushort simd_idx [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    const uint hv = group.y;
    const uint j = group.x * 16u + uint(simd_idx) * 4u + uint(lane) / 8u;
    const uint row_lane = uint(lane) % 8u;
    if (hv >= args.v_heads || j >= args.head_dim) return;
    const uint hk = hv % args.q_heads;
    const uint qk_n = args.q_heads * args.head_dim;
    device float *st = state + uint64_t(hv) * args.head_dim * args.head_dim;
    const uint i0 = row_lane * 16u;
    const float norm_scale = rsqrt(float(args.head_dim));
    float4 sv[4];
    #pragma unroll
    for (uint p = 0; p < 4u; p++) {
        uint i = i0 + p * 4u;
        sv[p] = float4(st[(i+0u)*args.head_dim+j],st[(i+1u)*args.head_dim+j],
                       st[(i+2u)*args.head_dim+j],st[(i+3u)*args.head_dim+j]);
    }
    for (uint t = 0; t < args.n_tokens; t++) {
        uint64_t base = uint64_t(t) * args.stride;
        device const float *qh = scratch + base + args.conv_offset + uint64_t(hk)*args.head_dim;
        device const float *kh = qh + qk_n;
        device const float *vh = scratch + base + args.conv_offset + 2u*qk_n + uint64_t(hv)*args.head_dim;
        const float b = scratch[base + args.beta_offset + hv];
        const float g = scratch[base + args.alpha_offset + hv];
        const float vj = vh[j];
        float4 kv[4], qv[4];
        float part[4];
        #pragma unroll
        for (uint p = 0; p < 4u; p++) {
            kv[p] = *((device const float4 *)(kh + i0 + p*4u));
            qv[p] = *((device const float4 *)(qh + i0 + p*4u));
            part[p] = dot(sv[p], kv[p]);
        }
        float sk = qw3_gdn_packed_tree4(part);
        sk += simd_shuffle_xor(sk, 1);
        sk += simd_shuffle_xor(sk, 2);
        sk += simd_shuffle_xor(sk, 4);
        float d = b * (vj - sk*g);
        #pragma unroll
        for (uint p = 0; p < 4u; p++) {
            sv[p] = sv[p]*g + kv[p]*d;
            part[p] = dot(sv[p], qv[p]);
        }
        float value = qw3_gdn_packed_tree4(part);
        value += simd_shuffle_xor(value, 1);
        value += simd_shuffle_xor(value, 2);
        value += simd_shuffle_xor(value, 4);
        if (row_lane == 0) scratch[base+args.inner_offset+uint64_t(hv)*args.head_dim+j] = value*norm_scale;
    }
    #pragma unroll
    for (uint p = 0; p < 4u; p++) {
        uint i = i0 + p*4u;
        st[(i+0u)*args.head_dim+j] = sv[p].x; st[(i+1u)*args.head_dim+j] = sv[p].y;
        st[(i+2u)*args.head_dim+j] = sv[p].z; st[(i+3u)*args.head_dim+j] = sv[p].w;
    }
}

kernel void qw3_deltanet_batch_recur_packed8(constant qw3_batch_gdn_args &args,
    device float *state, device float *scratch, device const float *dt_bias,
    device const float *a, uint2 group [[threadgroup_position_in_grid]],
    ushort simd_idx [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    const uint hv = group.y;
    const uint j = group.x * 16u + uint(simd_idx) * 4u + uint(lane) / 8u;
    const uint row_lane = uint(lane) % 8u;
    if (hv >= args.v_heads || j >= args.head_dim) return;
    const uint hk = hv % args.q_heads;
    const uint qk_n = args.q_heads * args.head_dim;
    device float *st = state + uint64_t(hv) * args.head_dim * args.head_dim;
    const uint i0 = row_lane * 16u;
    const float norm_scale = rsqrt(float(args.head_dim));
    const float dt_hv = dt_bias[hv], a_hv = a[hv];
    float4 sv[4];
    #pragma unroll
    for (uint p = 0; p < 4u; p++) {
        uint i = i0 + p * 4u;
        sv[p] = float4(st[(i+0u)*args.head_dim+j],st[(i+1u)*args.head_dim+j],
                       st[(i+2u)*args.head_dim+j],st[(i+3u)*args.head_dim+j]);
    }
    for (uint t = 0; t < args.n_tokens; t++) {
        uint64_t base = uint64_t(t) * args.stride;
        device const float *qh = scratch + base + args.conv_offset + uint64_t(hk)*args.head_dim;
        device const float *kh = qh + qk_n;
        device const float *vh = scratch + base + args.conv_offset + 2u*qk_n + uint64_t(hv)*args.head_dim;
        float b = 0.0f, g = 0.0f;
        if (lane == 0) {
            float beta_raw = scratch[base + args.beta_offset + hv];
            b = 1.0f / (1.0f + exp(-beta_raw));
            float alpha_raw = scratch[base + args.alpha_offset + hv] + dt_hv;
            float sp = alpha_raw > 20.0f ? alpha_raw : (alpha_raw < -20.0f ? exp(alpha_raw) : log(1.0f + exp(alpha_raw)));
            g = exp(sp * a_hv);
        }
        b = simd_broadcast(b, 0); g = simd_broadcast(g, 0);
        float4 kv[4], qv[4];
        float part[4];
        #pragma unroll
        for (uint p = 0; p < 4u; p++) {
            kv[p] = *((device const float4 *)(kh + i0 + p*4u));
            qv[p] = *((device const float4 *)(qh + i0 + p*4u));
            part[p] = dot(sv[p], kv[p]);
        }
        float sk = qw3_gdn_packed_tree4(part);
        sk += simd_shuffle_xor(sk, 1);
        sk += simd_shuffle_xor(sk, 2);
        sk += simd_shuffle_xor(sk, 4);
        float d = b * (vh[j] - sk*g);
        #pragma unroll
        for (uint p = 0; p < 4u; p++) {
            sv[p] = sv[p]*g + kv[p]*d;
            part[p] = dot(sv[p], qv[p]);
        }
        float value = qw3_gdn_packed_tree4(part);
        value += simd_shuffle_xor(value, 1);
        value += simd_shuffle_xor(value, 2);
        value += simd_shuffle_xor(value, 4);
        if (row_lane == 0) scratch[base+args.inner_offset+uint64_t(hv)*args.head_dim+j] = value*norm_scale;
    }
    #pragma unroll
    for (uint p = 0; p < 4u; p++) {
        uint i = i0 + p*4u;
        st[(i+0u)*args.head_dim+j] = sv[p].x; st[(i+1u)*args.head_dim+j] = sv[p].y;
        st[(i+2u)*args.head_dim+j] = sv[p].z; st[(i+3u)*args.head_dim+j] = sv[p].w;
    }
}

#ifdef QW3_METAL_HAS_TENSOR
/* Chunkwise parallel WY recurrence (C=32, head_dim=128) in FP32 using NAX matmul2d.
 * Grid: (4, v_heads, 1), threadsPerThreadgroup: (128, 1, 1), shmem: 28672 bytes.
 * Each TG owns 32 columns of state S[128, 32] in threadgroup memory for the full chunk. */
kernel void qw3_deltanet_batch_recur_wy32(constant qw3_batch_gdn_args &args,
    device float *state, device float *scratch, device const float *dt_bias,
    device const float *a,
    threadgroup char *shmem [[threadgroup(0)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    const uint hv = group.y;
    const uint j0 = group.x * 32u;
    if (hv >= args.v_heads || j0 >= args.head_dim) return;
    const uint hk = hv % args.q_heads;
    const uint qk_n = args.q_heads * args.head_dim;
    device float *st = state + uint64_t(hv) * 16384ull;
    const float norm_scale = rsqrt(128.0f);
    const float dt_hv = dt_bias[hv];
    const float a_hv = a[hv];

    threadgroup float *S_sh = (threadgroup float *)shmem;              /* 128 x 32 = 16384 B */
    threadgroup float *U_sh = (threadgroup float *)(shmem + 16384u);   /*  32 x 32 =  4096 B */
    threadgroup float *M_sh = (threadgroup float *)(shmem + 20480u);   /*  32 x 32 =  4096 B */
    threadgroup float *T_sh = (threadgroup float *)(shmem + 24576u);   /*  32 x 32 =  4096 B */
    threadgroup float b_sh[32];
    threadgroup float lg_sh[32];

    /* Load S[:, j0..j0+31] into S_sh[128][32] */
    {
        const uint col4 = (uint(tid) & 7u) * 4u;
        const uint row0 = uint(tid) >> 3u;
        for (uint r = row0; r < 128u; r += 16u) {
            *((threadgroup float4 *)(S_sh + r * 32u + col4)) =
                *((device const float4 *)(st + r * 128u + j0 + col4));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tS = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
        S_sh, dextents<int32_t, 2>(32, 128));
    auto tU = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
        U_sh, dextents<int32_t, 2>(32, 32));
    auto tM = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
        M_sh, dextents<int32_t, 2>(32, 32));
    auto tT = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
        T_sh, dextents<int32_t, 2>(32, 32));

    matmul2d<matmul2d_descriptor(32, 32, 32, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm_nn;
    matmul2d<matmul2d_descriptor(32, 32, 32, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm_nt;
    matmul2d<matmul2d_descriptor(32, 32, 32, true, false, false,
        matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm_tn;

    const uint load_col4 = (uint(tid) & 7u) * 4u;
    const uint load_row0 = uint(tid) >> 3u;

    for (uint t0 = 0u; t0 < args.n_tokens; t0 += 32u) {
        const uint nc = min(32u, args.n_tokens - t0);

        /* 1. Compute b[0..nc-1] and inclusive prefix sum lg[0..nc-1] */
        if (sgitg == 0u) {
            float bv = 0.0f, lg = 0.0f;
            if (uint(lane) < nc) {
                const uint64_t base = uint64_t(t0 + uint(lane)) * args.stride;
                const float beta_raw = scratch[base + args.beta_offset + hv];
                bv = 1.0f / (1.0f + exp(-beta_raw));
                const float alpha_raw = scratch[base + args.alpha_offset + hv] + dt_hv;
                const float sp = alpha_raw > 20.0f ? alpha_raw :
                    (alpha_raw < -20.0f ? exp(alpha_raw) : log(1.0f + exp(alpha_raw)));
                lg = sp * a_hv;
            }
            const float cum_lg = simd_prefix_inclusive_sum(lg);
            b_sh[lane] = bv;
            lg_sh[lane] = cum_lg;
        }

        /* 2. Accumulate cKS = K @ S_0 and cKK = K @ K^T over 4 tiles of 32 */
        auto cKS = mm_nn.template get_destination_cooperative_tensor<decltype(tT), decltype(tS), float>();
        auto cKK = mm_nt.template get_destination_cooperative_tensor<decltype(tT), decltype(tT), float>();
        for (uint16_t i = 0; i < cKS.get_capacity(); i++)
            if (cKS.is_valid_element(i)) cKS[i] = 0.0f;
        for (uint16_t i = 0; i < cKK.get_capacity(); i++)
            if (cKK.is_valid_element(i)) cKK[i] = 0.0f;

        for (uint kt = 0u; kt < 128u; kt += 32u) {
            for (uint r = load_row0; r < 32u; r += 16u) {
                float4 kv = float4(0.0f);
                if (r < nc) {
                    const uint64_t base = uint64_t(t0 + r) * args.stride;
                    device const float *kh = scratch + base + args.conv_offset +
                                             qk_n + uint64_t(hk) * 128ull + kt;
                    kv = *((device const float4 *)(kh + load_col4));
                }
                *((threadgroup float4 *)(T_sh + r * 32u + load_col4)) = kv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto mS = tS.slice(0, int(kt));
            mm_nn.run(tT, mS, cKS);
            mm_nt.run(tT, tT, cKK);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        cKS.store(tU.slice(0, 0));
        cKK.store(tM.slice(0, 0));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* 3. Form RHS in U_sh and strictly lower-triangular A in M_sh */
        for (uint idx = uint(tid); idx < 1024u; idx += 128u) {
            const uint r = idx >> 5u;
            const uint c = idx & 31u;
            if (r < nc) {
                const uint64_t base = uint64_t(t0 + r) * args.stride;
                const float vv = scratch[base + args.conv_offset + 2u * qk_n +
                                         uint64_t(hv) * 128ull + j0 + c];
                const float G_r = exp(lg_sh[r]);
                U_sh[idx] = b_sh[r] * (vv - G_r * U_sh[idx]);
                M_sh[idx] = (c < r) ? (b_sh[r] * exp(lg_sh[r] - lg_sh[c]) * M_sh[idx]) : 0.0f;
            } else {
                U_sh[idx] = 0.0f;
                M_sh[idx] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* 4. Solve (I + A) U = RHS in-place in U_sh (32 lanes = 32 columns) */
        if (sgitg == 0u) {
            for (uint t = 1u; t < nc; t++) {
                float sum = U_sh[t * 32u + uint(lane)];
                for (uint s = 0u; s < t; s++) {
                    sum -= M_sh[t * 32u + s] * U_sh[s * 32u + uint(lane)];
                }
                U_sh[t * 32u + uint(lane)] = sum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* 5. Accumulate cQS = Q @ S_0, cQK = Q @ K^T, and update S_sh = G_end * S_0 + K_tilde^T @ U */
        const float lg_end = lg_sh[nc - 1u];
        const float G_end = exp(lg_end);
        auto cQS = mm_nn.template get_destination_cooperative_tensor<decltype(tT), decltype(tS), float>();
        auto cQK = mm_nt.template get_destination_cooperative_tensor<decltype(tT), decltype(tM), float>();
        for (uint16_t i = 0; i < cQS.get_capacity(); i++)
            if (cQS.is_valid_element(i)) cQS[i] = 0.0f;
        for (uint16_t i = 0; i < cQK.get_capacity(); i++)
            if (cQK.is_valid_element(i)) cQK[i] = 0.0f;

        for (uint kt = 0u; kt < 128u; kt += 32u) {
            for (uint r = load_row0; r < 32u; r += 16u) {
                float4 qv = float4(0.0f);
                float4 kv = float4(0.0f);
                if (r < nc) {
                    const uint64_t base = uint64_t(t0 + r) * args.stride;
                    device const float *qh = scratch + base + args.conv_offset +
                                             uint64_t(hk) * 128ull + kt;
                    device const float *kh = qh + qk_n;
                    qv = *((device const float4 *)(qh + load_col4));
                    kv = *((device const float4 *)(kh + load_col4));
                }
                *((threadgroup float4 *)(T_sh + r * 32u + load_col4)) = qv;
                *((threadgroup float4 *)(M_sh + r * 32u + load_col4)) = kv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto mS = tS.slice(0, int(kt));
            mm_nn.run(tT, mS, cQS);
            mm_nt.run(tT, tM, cQK);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            /* Scale M_sh rows by exp(lg_end - lg[r]) to form K_tilde_tile */
            for (uint idx = uint(tid); idx < 1024u; idx += 128u) {
                const uint r = idx >> 5u;
                M_sh[idx] = (r < nc) ? (M_sh[idx] * exp(lg_end - lg_sh[r])) : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto cUpd = mm_tn.template get_destination_cooperative_tensor<decltype(tM), decltype(tU), float>();
            for (uint16_t i = 0; i < cUpd.get_capacity(); i++)
                if (cUpd.is_valid_element(i)) cUpd[i] = 0.0f;
            mm_tn.run(tM, tU, cUpd);
            cUpd.store(tT.slice(0, 0));
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint idx = uint(tid); idx < 1024u; idx += 128u) {
                const uint r = idx >> 5u;
                const uint c = idx & 31u;
                S_sh[(kt + r) * 32u + c] = G_end * S_sh[(kt + r) * 32u + c] + T_sh[idx];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        /* 6. Output = (G * (Q @ S_0) + L_QK @ U) * norm_scale */
        cQK.store(tM.slice(0, 0));
        cQS.store(tT.slice(0, 0));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = uint(tid); idx < 1024u; idx += 128u) {
            const uint r = idx >> 5u;
            const uint c = idx & 31u;
            M_sh[idx] = (r < nc && c <= r) ? (M_sh[idx] * exp(lg_sh[r] - lg_sh[c])) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cLU = mm_nn.template get_destination_cooperative_tensor<decltype(tM), decltype(tU), float>();
        for (uint16_t i = 0; i < cLU.get_capacity(); i++)
            if (cLU.is_valid_element(i)) cLU[i] = 0.0f;
        mm_nn.run(tM, tU, cLU);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cLU.store(tM.slice(0, 0));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = uint(tid); idx < 1024u; idx += 128u) {
            const uint r = idx >> 5u;
            const uint c = idx & 31u;
            if (r < nc) {
                const float val = (exp(lg_sh[r]) * T_sh[idx] + M_sh[idx]) * norm_scale;
                const uint64_t base = uint64_t(t0 + r) * args.stride;
                scratch[base + args.inner_offset + uint64_t(hv) * 128ull + j0 + c] = val;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* Store updated S_sh back to state */
    {
        const uint col4 = (uint(tid) & 7u) * 4u;
        const uint row0 = uint(tid) >> 3u;
        for (uint r = row0; r < 128u; r += 16u) {
            *((device float4 *)(st + r * 128u + j0 + col4)) =
                *((threadgroup const float4 *)(S_sh + r * 32u + col4));
        }
    }
}
#endif

/* =========================================================================
 * Qwen4-Exp kernels: sigmoid-gated GDN RMSNorm, Hyper-Connections, PLE, BF16.
 * ========================================================================= */

kernel void qw3_deltanet_gated_rmsnorm_sigmoid(constant qw3_gated_rmsnorm_args &args,
                                               device const float *w,
                                               device const float *core,
                                               device const float *z,
                                               device float *out,
                                               threadgroup float *sh,
                                               uint hv [[threadgroup_position_in_grid]],
                                               ushort tid [[thread_index_in_threadgroup]],
                                               ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                               ushort lane [[thread_index_in_simdgroup]],
                                               ushort nt [[threads_per_threadgroup]]) {
    if (hv >= args.v_heads) return;
    device const float *src = core + uint64_t(hv) * args.head_dim;
    device const float *zg = z + uint64_t(hv) * args.head_dim;
    device float *dst = out + uint64_t(hv) * args.head_dim;
    float ss = 0.0f;
    for (uint i = tid; i < args.head_dim; i += nt) ss += src[i] * src[i];
    ss = simd_sum(ss);
    if (lane == 0) sh[simd_idx] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = lane < 32 ? sh[lane] : 0.0f;
    ss = simd_sum(ss);
    float scale = rsqrt(ss / float(args.head_dim) + args.eps);
    for (uint i = tid; i < args.head_dim; i += nt) {
        float gate = 1.0f / (1.0f + exp(-zg[i]));
        dst[i] = src[i] * scale * w[i] * gate;
    }
}

kernel void qw3_deltanet_batch_gated_rmsnorm_sigmoid(constant qw3_batch_gdn_args &args,
                                                     device float *scratch,
                                                     device const float *w,
                                                     threadgroup float *sh,
                                                     uint group [[threadgroup_position_in_grid]],
                                                     ushort tid [[thread_index_in_threadgroup]],
                                                     ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                                     ushort lane [[thread_index_in_simdgroup]],
                                                     ushort nt [[threads_per_threadgroup]]) {
    uint t = group / args.v_heads;
    uint hv = group - t * args.v_heads;
    if (t >= args.n_tokens || hv >= args.v_heads) return;
    uint64_t base = uint64_t(t) * args.stride;
    device float *core = scratch + base + args.inner_offset + uint64_t(hv) * args.head_dim;
    device const float *z = scratch + base + args.z_offset + uint64_t(hv) * args.head_dim;
    float ss = 0.0f;
    for (uint i = tid; i < args.head_dim; i += nt) ss += core[i] * core[i];
    ss = simd_sum(ss);
    if (lane == 0) sh[simd_idx] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = lane < 32 ? sh[lane] : 0.0f;
    ss = simd_sum(ss);
    float scale = rsqrt(ss / float(args.head_dim) + args.eps);
    for (uint i = tid; i < args.head_dim; i += nt) {
        float gate = 1.0f / (1.0f + exp(-z[i]));
        core[i] = core[i] * scale * w[i] * gate;
    }
}

kernel void qw3_zero_f32(constant uint &n,
                         device float *dst,
                         uint gid [[thread_position_in_grid]]) {
    if (gid < n) dst[gid] = 0.0f;
}

struct qw3_q4_hc_args {
    uint n_tokens;
    uint n_embd;
    uint hc;
    uint hc_lr;
    uint stride_in;
    uint stride_out;
    uint out_offset;
    float eps;
};

kernel void qw3_q4_hc_init(constant qw3_q4_hc_args &args,
                           device const float *emb,
                           device float *res_hc,
                           uint gid [[thread_position_in_grid]]) {
    uint hc_dim = args.hc * args.n_embd;
    uint total = args.n_tokens * hc_dim;
    if (gid >= total) return;
    uint t = gid / hc_dim;
    uint r = gid - t * hc_dim;
    uint j = r % args.n_embd;
    res_hc[gid] = emb[uint64_t(t) * uint64_t(args.n_embd) + uint64_t(j)];
}

kernel void qw3_q4_grouped_rmsnorm(constant qw3_q4_hc_args &args,
                                   device const float *src,
                                   device const float *weight,
                                   device float *dst,
                                   threadgroup float *sh,
                                   uint group [[threadgroup_position_in_grid]],
                                   ushort tid [[thread_index_in_threadgroup]],
                                   ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                   ushort lane [[thread_index_in_simdgroup]],
                                   ushort nt [[threads_per_threadgroup]]) {
    uint t = group / args.hc;
    uint c = group - t * args.hc;
    if (t >= args.n_tokens || c >= args.hc) return;
    uint64_t off_in = uint64_t(t) * uint64_t(args.stride_in) + uint64_t(c) * uint64_t(args.n_embd);
    uint64_t off_out = uint64_t(t) * uint64_t(args.stride_out) + uint64_t(args.out_offset) + uint64_t(c) * uint64_t(args.n_embd);
    uint64_t w_off = uint64_t(c) * uint64_t(args.n_embd);
    float ss = 0.0f;
    for (uint i = tid; i < args.n_embd; i += nt) {
        float v = src[off_in + i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0) sh[simd_idx] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nsg = (uint(nt) + 31u) / 32u;
    ss = lane < nsg ? sh[lane] : 0.0f;
    ss = simd_sum(ss);
    float scale = rsqrt(ss / float(args.n_embd) + args.eps);
    for (uint i = tid; i < args.n_embd; i += nt) {
        dst[off_out + i] = src[off_in + i] * scale * weight[w_off + i];
    }
}

kernel void qw3_q4_hc_scale_silu_split(constant qw3_q4_hc_args &args,
                                       device const float *lo_inj,
                                       device float *lo_out,
                                       device float *inj_out,
                                       uint gid [[thread_position_in_grid]]) {
    uint has_inj = (args.out_offset != 0u) ? 1u : 0u;
    uint cols = has_inj ? (args.hc_lr + args.hc) : args.hc_lr;
    uint total = args.n_tokens * cols;
    if (gid >= total) return;
    uint t = gid / cols;
    uint j = gid - t * cols;
    float v = lo_inj[uint64_t(t) * uint64_t(args.stride_in) + uint64_t(j)] / float(args.hc);
    if (j < args.hc_lr) {
        lo_out[uint64_t(t) * uint64_t(args.stride_out) + uint64_t(j)] = v / (1.0f + exp(-v));
    } else if (has_inj) {
        inj_out[uint64_t(t) * uint64_t(args.hc) + uint64_t(j - args.hc_lr)] = v;
    }
}

kernel void qw3_q4_hc_gate_collapse(constant qw3_q4_hc_args &args,
                                    device const float *xn,
                                    device const float *gate,
                                    device float *mixed_out,
                                    uint gid [[thread_position_in_grid]]) {
    uint total = args.n_tokens * args.n_embd;
    if (gid >= total) return;
    uint t = gid / args.n_embd;
    uint j = gid - t * args.n_embd;
    uint64_t base_x = uint64_t(t) * uint64_t(args.stride_in);
    uint64_t base_g = uint64_t(t) * uint64_t(args.stride_out);
    float acc = 0.0f;
    for (uint c = 0u; c < args.hc; c++) {
        uint64_t idx = uint64_t(c) * uint64_t(args.n_embd) + uint64_t(j);
        float gv = gate[base_g + idx];
        acc += xn[base_x + idx] * (1.0f / (1.0f + exp(-gv)));
    }
    mixed_out[uint64_t(t) * uint64_t(args.n_embd) + uint64_t(j)] = acc / float(args.hc);
}

kernel void qw3_q4_hc_combine(constant qw3_q4_hc_args &args,
                              device const float *blk_out,
                              device const float *inj,
                              device float *res_hc,
                              uint gid [[thread_position_in_grid]]) {
    uint hc_dim = args.hc * args.n_embd;
    uint total = args.n_tokens * hc_dim;
    if (gid >= total) return;
    uint t = gid / hc_dim;
    uint r = gid - t * hc_dim;
    uint c = r / args.n_embd;
    uint j = r - c * args.n_embd;
    float w = 2.0f / (1.0f + exp(-inj[uint64_t(t) * uint64_t(args.hc) + uint64_t(c)]));
    res_hc[gid] += w * blk_out[uint64_t(t) * uint64_t(args.stride_in) + uint64_t(j)];
}

struct qw3_bf16_mm_args {
    uint n_tokens;
    uint n_in;
    uint n_out;
    uint in_stride;
    uint out_stride;
    uint out_offset;
};

kernel void qw3_matvec_bf16_rows(constant qw3_bf16_mm_args &args,
                                 device const ushort *weights,
                                 device const float *x,
                                 device float *out,
                                 uint2 gid [[threadgroup_position_in_grid]],
                                 ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
    uint t = gid.y;
    uint row = gid.x * 2u + uint(simd_idx);
    if (t >= args.n_tokens || row >= args.n_out) return;
    device const ushort *wr = weights + uint64_t(row) * uint64_t(args.n_in);
    device const float *xt = x + uint64_t(t) * uint64_t(args.in_stride);
    float sum = 0.0f;
    if ((args.n_in & 3u) == 0u && (args.in_stride & 3u) == 0u) {
        uint n4 = args.n_in >> 2u;
        device const packed_ushort4 *wr4 = (device const packed_ushort4 *)wr;
        device const float4 *xt4 = (device const float4 *)xt;
        float4 acc = float4(0.0f);
        for (uint i = uint(lane); i < n4; i += 32u) {
            ushort4 bw = ushort4(wr4[i]);
            float4 w = as_type<float4>(uint4(bw) << 16u);
            acc = fma(w, xt4[i], acc);
        }
        sum = (acc.x + acc.y) + (acc.z + acc.w);
    } else {
        for (uint i = uint(lane); i < args.n_in; i += 32u) {
            float w = as_type<float>(uint(wr[i]) << 16u);
            sum += w * xt[i];
        }
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        out[uint64_t(t) * uint64_t(args.out_stride) + uint64_t(args.out_offset) + uint64_t(row)] = sum;
    }
}

struct qw3_q4_ple_args {
    uint n_tokens;
    uint n_embd;
    uint hc;
    uint conv_k;
    uint dilation;
    uint stride_key;
    uint stride_val;
    uint stride_gated;
    float eps;
    uint conv_bf16;
};

kernel void qw3_q4_ple_gate_value(constant qw3_q4_ple_args &args,
                                  device const float *key_normed,
                                  device const float *query_normed,
                                  device const float *value,
                                  device float *gated_out,
                                  threadgroup float *sh,
                                  uint group [[threadgroup_position_in_grid]],
                                  ushort tid [[thread_index_in_threadgroup]],
                                  ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]],
                                  ushort nt [[threads_per_threadgroup]]) {
    uint t = group / args.hc;
    uint c = group - t * args.hc;
    if (t >= args.n_tokens || c >= args.hc) return;
    uint64_t k_off = uint64_t(t) * uint64_t(args.stride_key) + uint64_t(c) * uint64_t(args.n_embd);
    uint64_t q_off = uint64_t(t) * uint64_t(args.hc * args.n_embd) + uint64_t(c) * uint64_t(args.n_embd);
    uint64_t v_off = uint64_t(t) * uint64_t(args.stride_val);
    uint64_t g_off = uint64_t(t) * uint64_t(args.stride_gated) + uint64_t(c) * uint64_t(args.n_embd);
    float dot = 0.0f;
    for (uint i = tid; i < args.n_embd; i += nt) {
        dot += key_normed[k_off + i] * query_normed[q_off + i];
    }
    dot = simd_sum(dot);
    if (lane == 0) sh[simd_idx] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nsg = (uint(nt) + 31u) / 32u;
    dot = lane < nsg ? sh[lane] : 0.0f;
    dot = simd_sum(dot);
    float s = dot * rsqrt(float(args.n_embd));
    float mag = sqrt(max(fabs(s), 1.0e-6f));
    float sgn = s > 0.0f ? 1.0f : (s < 0.0f ? -1.0f : 0.0f);
    float g = 1.0f / (1.0f + exp(-(sgn * mag)));
    for (uint i = tid; i < args.n_embd; i += nt) {
        gated_out[g_off + i] = g * value[v_off + i];
    }
}

kernel void qw3_q4_ple_conv1d_add(constant qw3_q4_ple_args &args,
                                  device const ushort *conv_w,
                                  device const float *gated,
                                  device const float *norm_conv,
                                  device float *conv_state,
                                  device float *res_hc,
                                  uint ch [[thread_position_in_grid]]) {
    uint hc_dim = args.hc * args.n_embd;
    if (ch >= hc_dim) return;
    uint K = args.conv_k;
    uint dil = args.dilation;
    uint hist = (K - 1u) * dil;
    device float *st = conv_state + uint64_t(ch) * uint64_t(hist);
    device const ushort *wc = conv_w + uint64_t(ch) * uint64_t(K);
    const bool is_bf16 = args.conv_bf16 != 0u;
    float w0 = is_bf16 ? as_type<float>(uint(wc[0]) << 16u) : float(as_type<half>(wc[0]));
    float w1 = (K > 1u) ? (is_bf16 ? as_type<float>(uint(wc[1]) << 16u) : float(as_type<half>(wc[1]))) : 0.0f;
    float w2 = (K > 2u) ? (is_bf16 ? as_type<float>(uint(wc[2]) << 16u) : float(as_type<half>(wc[2]))) : 0.0f;
    float w3 = (K > 3u) ? (is_bf16 ? as_type<float>(uint(wc[3]) << 16u) : float(as_type<half>(wc[3]))) : 0.0f;
    for (uint t = 0u; t < args.n_tokens; t++) {
        float xcur = norm_conv[uint64_t(t) * uint64_t(args.stride_gated) + uint64_t(ch)];
        float wlast = (K == 4u) ? w3 : (is_bf16 ? as_type<float>(uint(wc[K - 1u]) << 16u) : float(as_type<half>(wc[K - 1u])));
        float sum = xcur * wlast;
        if (K == 4u) {
            sum += st[0u] * w0 + st[dil] * w1 + st[2u * dil] * w2;
        } else {
            for (uint k = 0u; k + 1u < K; k++) {
                float wk = is_bf16 ? as_type<float>(uint(wc[k]) << 16u) : float(as_type<half>(wc[k]));
                sum += st[k * dil] * wk;
            }
        }
        for (uint i = 0u; i + 1u < hist; i++) st[i] = st[i + 1u];
        if (hist > 0u) st[hist - 1u] = xcur;
        float cv = sum / (1.0f + exp(-sum));
        uint64_t ridx = uint64_t(t) * uint64_t(hc_dim) + uint64_t(ch);
        res_hc[ridx] += gated[uint64_t(t) * uint64_t(args.stride_gated) + uint64_t(ch)] + cv;
    }
}

/* =========================================================================
 * Qwen4-Exp fused DeltaNet decode & Hyper-Connections (HC) kernels.
 * ========================================================================= */

/* Coalesced single-pass fused DeltaNet decode (head_dim == 128) with Qwen4
 * sigmoid(zi) output gate. Caches the first 64 state rows in registers and
 * updates state_in -> state_out in place with contiguous column access. */
kernel void qw3_deltanet_fused_gdn_cache64_sigmoid(constant qw3_fused_gdn_args &args,
                                                   device const float *state_in,
                                                   device const float *q,
                                                   device const float *k,
                                                   device const float *v,
                                                   device const float *scratch,
                                                   device const float *dt_bias,
                                                   device const float *a,
                                                   device const float *w,
                                                   device float *state_out,
                                                   device float *inner_out,
                                                   threadgroup float *sh,
                                                   uint hv [[threadgroup_position_in_grid]],
                                                   ushort j [[thread_index_in_threadgroup]],
                                                   ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                                   ushort lane [[thread_index_in_simdgroup]]) {
    if (hv >= args.v_heads || j >= args.head_dim || args.head_dim != 128u) return;
    uint hk = hv % args.q_heads;
    uint state_n = args.head_dim * args.head_dim;
    device const float *qh = q + uint64_t(hk) * args.head_dim;
    device const float *kh = k + uint64_t(hk) * args.head_dim;
    device const float *vh = v + uint64_t(hv) * args.head_dim;
    device const float *sin = state_in + uint64_t(hv) * state_n;
    device float *sout = state_out + uint64_t(hv) * state_n;
    threadgroup float sh_k[128];
    threadgroup float sh_q[128];
    sh_k[j] = kh[j];
    sh_q[j] = qh[j];
    if (j == 0) {
        float beta_raw = scratch[args.beta_offset + hv];
        sh[0] = 1.0f / (1.0f + exp(-beta_raw));
        float alpha_raw = scratch[args.alpha_offset + hv] + dt_bias[hv];
        float sp = alpha_raw > 20.0f ? alpha_raw : (alpha_raw < -20.0f ? exp(alpha_raw) : log(1.0f + exp(alpha_raw)));
        sh[1] = exp(sp * a[hv]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float b = sh[0];
    float g = sh[1];
    constexpr uint CACHE_N = 64u;
    float cached[CACHE_N];
    float sk = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 128u; i++) {
        const float prior = sin[i * args.head_dim + j];
        if (i < CACHE_N) cached[i] = prior;
        sk += prior * sh_k[i];
    }
    float d = b * (vh[j] - sk * g);
    float sum = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 128u; i++) {
        uint idx = i * args.head_dim + j;
        float sv = (i < CACHE_N ? cached[i] : sin[idx]) * g + sh_k[i] * d;
        sout[idx] = sv;
        sum += sv * sh_q[i];
    }
    float core = sum * rsqrt(float(args.head_dim));
    float ss = simd_sum(core * core);
    if (lane == 0) sh[simd_idx] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = lane < ((args.head_dim + 31u) / 32u) ? sh[lane] : 0.0f;
    ss = simd_sum(ss);
    float scale = rsqrt(ss / float(args.head_dim) + args.eps);
    float zi = scratch[args.z_offset + uint64_t(hv) * args.head_dim + j];
    float gate = 1.0f / (1.0f + exp(-zi));
    inner_out[uint64_t(hv) * args.head_dim + j] = core * scale * w[j] * gate;
}

/* Fused HC combine (updating res_hc in-place) + next grouped RMSNorm -> norm_out.
 * Works for both decode (n_tokens == 1) and prefill (n_tokens > 1).
 * Grid: (n_tokens * hc, 1, 1) threadgroups, (256, 1, 1) threads, 32*sizeof(float) shmem. */
kernel void qw3_q4_hc_combine_grouped_rmsnorm(constant qw3_q4_hc_args &args,
                                              device const float *blk_out,
                                              device const float *inj,
                                              device float *res_hc,
                                              device const float *norm_weight,
                                              device float *norm_out,
                                              threadgroup float *sh,
                                              uint group [[threadgroup_position_in_grid]],
                                              ushort tid [[thread_index_in_threadgroup]],
                                              ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                              ushort lane [[thread_index_in_simdgroup]],
                                              ushort nt [[threads_per_threadgroup]]) {
    uint t = group / args.hc;
    uint c = group - t * args.hc;
    if (t >= args.n_tokens || c >= args.hc) return;
    uint64_t off_res = uint64_t(t) * uint64_t(args.hc) * uint64_t(args.n_embd) + uint64_t(c) * uint64_t(args.n_embd);
    uint64_t off_blk = uint64_t(t) * uint64_t(args.stride_in);
    uint64_t off_out = uint64_t(t) * uint64_t(args.stride_out) + uint64_t(args.out_offset) + uint64_t(c) * uint64_t(args.n_embd);
    uint64_t w_off = uint64_t(c) * uint64_t(args.n_embd);
    float inj_w = 2.0f / (1.0f + exp(-inj[uint64_t(t) * uint64_t(args.hc) + uint64_t(c)]));
    float ss = 0.0f;
    uint n4 = args.n_embd >> 2u;
    bool fast_vec = ((args.n_embd & 3u) == 0u) && ((args.stride_in & 3u) == 0u) &&
                    ((args.stride_out & 3u) == 0u) && ((args.out_offset & 3u) == 0u) &&
                    (n4 <= uint(nt) * 4u);
    if (fast_vec) {
        device const float4 *b4 = (device const float4 *)(blk_out + off_blk);
        device float4 *r4 = (device float4 *)(res_hc + off_res);
        device const float4 *w4 = (device const float4 *)(norm_weight + w_off);
        device float4 *o4 = (device float4 *)(norm_out + off_out);
        float4 vals[4];
        uint k = 0u;
        for (uint i = uint(tid); i < n4; i += uint(nt)) {
            float4 v = fma(float4(inj_w), b4[i], r4[i]);
            r4[i] = v;
            vals[k++] = v;
            ss += dot(v, v);
        }
        ss = simd_sum(ss);
        if (lane == 0) sh[simd_idx] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint nsg = (uint(nt) + 31u) / 32u;
        ss = lane < nsg ? sh[lane] : 0.0f;
        ss = simd_sum(ss);
        float scale = rsqrt(ss / float(args.n_embd) + args.eps);
        k = 0u;
        for (uint i = uint(tid); i < n4; i += uint(nt)) {
            o4[i] = vals[k++] * (scale * w4[i]);
        }
    } else {
        for (uint i = uint(tid); i < args.n_embd; i += uint(nt)) {
            float v = fma(inj_w, blk_out[off_blk + i], res_hc[off_res + i]);
            res_hc[off_res + i] = v;
            ss += v * v;
        }
        ss = simd_sum(ss);
        if (lane == 0) sh[simd_idx] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint nsg = (uint(nt) + 31u) / 32u;
        ss = lane < nsg ? sh[lane] : 0.0f;
        ss = simd_sum(ss);
        float scale = rsqrt(ss / float(args.n_embd) + args.eps);
        for (uint i = uint(tid); i < args.n_embd; i += uint(nt)) {
            norm_out[off_out + i] = res_hc[off_res + i] * scale * norm_weight[w_off + i];
        }
    }
}

/* Optional FP16 (or dual FP32+FP16 when args.hc_lr != 0) variant of fused
 * HC combine + grouped RMSNorm for prefill FP16 NAX paths. */
kernel void qw3_q4_hc_combine_grouped_rmsnorm_f16(constant qw3_q4_hc_args &args,
                                                  device const float *blk_out,
                                                  device const float *inj,
                                                  device float *res_hc,
                                                  device const float *norm_weight,
                                                  device float *norm_out_f32,
                                                  device half *norm_out_f16,
                                                  threadgroup float *sh,
                                                  uint group [[threadgroup_position_in_grid]],
                                                  ushort tid [[thread_index_in_threadgroup]],
                                                  ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                                  ushort lane [[thread_index_in_simdgroup]],
                                                  ushort nt [[threads_per_threadgroup]]) {
    uint t = group / args.hc;
    uint c = group - t * args.hc;
    if (t >= args.n_tokens || c >= args.hc) return;
    uint64_t off_res = uint64_t(t) * uint64_t(args.hc) * uint64_t(args.n_embd) + uint64_t(c) * uint64_t(args.n_embd);
    uint64_t off_blk = uint64_t(t) * uint64_t(args.stride_in);
    uint64_t off_out = uint64_t(t) * uint64_t(args.stride_out) + uint64_t(args.out_offset) + uint64_t(c) * uint64_t(args.n_embd);
    uint64_t w_off = uint64_t(c) * uint64_t(args.n_embd);
    float inj_w = 2.0f / (1.0f + exp(-inj[uint64_t(t) * uint64_t(args.hc) + uint64_t(c)]));
    bool write_f32 = (args.hc_lr != 0u);
    float ss = 0.0f;
    uint n4 = args.n_embd >> 2u;
    bool fast_vec = ((args.n_embd & 3u) == 0u) && ((args.stride_in & 3u) == 0u) &&
                    ((args.stride_out & 3u) == 0u) && ((args.out_offset & 3u) == 0u) &&
                    (n4 <= uint(nt) * 4u);
    if (fast_vec) {
        device const float4 *b4 = (device const float4 *)(blk_out + off_blk);
        device float4 *r4 = (device float4 *)(res_hc + off_res);
        device const float4 *w4 = (device const float4 *)(norm_weight + w_off);
        device float4 *of4 = (device float4 *)(norm_out_f32 + off_out);
        device half4 *oh4 = (device half4 *)(norm_out_f16 + off_out);
        float4 vals[4];
        uint k = 0u;
        for (uint i = uint(tid); i < n4; i += uint(nt)) {
            float4 v = fma(float4(inj_w), b4[i], r4[i]);
            r4[i] = v;
            vals[k++] = v;
            ss += dot(v, v);
        }
        ss = simd_sum(ss);
        if (lane == 0) sh[simd_idx] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint nsg = (uint(nt) + 31u) / 32u;
        ss = lane < nsg ? sh[lane] : 0.0f;
        ss = simd_sum(ss);
        float scale = rsqrt(ss / float(args.n_embd) + args.eps);
        k = 0u;
        for (uint i = uint(tid); i < n4; i += uint(nt)) {
            float4 nv = vals[k++] * (scale * w4[i]);
            oh4[i] = half4(nv);
            if (write_f32) of4[i] = nv;
        }
    } else {
        for (uint i = uint(tid); i < args.n_embd; i += uint(nt)) {
            float v = fma(inj_w, blk_out[off_blk + i], res_hc[off_res + i]);
            res_hc[off_res + i] = v;
            ss += v * v;
        }
        ss = simd_sum(ss);
        if (lane == 0) sh[simd_idx] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint nsg = (uint(nt) + 31u) / 32u;
        ss = lane < nsg ? sh[lane] : 0.0f;
        ss = simd_sum(ss);
        float scale = rsqrt(ss / float(args.n_embd) + args.eps);
        for (uint i = uint(tid); i < args.n_embd; i += uint(nt)) {
            float nv = res_hc[off_res + i] * scale * norm_weight[w_off + i];
            norm_out_f16[off_out + i] = half(nv);
            if (write_f32) norm_out_f32[off_out + i] = nv;
        }
    }
}

static inline float qw3_q4_hc_q8_dot8(device const uchar *blk, uint sub, float4 x0, float4 x1) {
    const float d = float(*(device const half *)blk);
    const ushort4 raw = ushort4(*(device const packed_ushort4 *)(blk + 2u + sub * 8u));
    const char4 c0 = as_type<char4>(raw.xy);
    const char4 c1 = as_type<char4>(raw.zw);
    return d * (dot(float4(c0), x0) + dot(float4(c1), x1));
}

struct qw3_q4_hc_down_inject_args {
    uint n_in;
    uint hc;
    uint hc_lr;
    uint has_inj;
    uint row_bytes;
};

/* Decode (n_tokens == 1) fused Q8_0 hc_down_inject [8192 -> 256+4] (or hc_down
 * [8192 -> 256] when has_inj == 0) + scale(1/hc) + SiLU -> lo_out (+ inj_out).
 * 4 lanes/block ushort4+float4 SIMD-only matvec, 1 row/simdgroup, 4 simdgroups/TG.
 * Grid: ((n_out + 3) / 4, 1, 1) threadgroups, (128, 1, 1) threads. */
kernel void qw3_q4_hc_down_inject_silu_decode(constant qw3_q4_hc_down_inject_args &args [[buffer(0)]],
                                              device const uchar *weights [[buffer(1)]],
                                              device const float *xn [[buffer(2)]],
                                              device float *lo_out [[buffer(3)]],
                                              device float *inj_out [[buffer(4)]],
                                              uint group [[threadgroup_position_in_grid]],
                                              ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                              ushort lane [[thread_index_in_simdgroup]]) {
    const uint n_out = args.has_inj != 0u ? (args.hc_lr + args.hc) : args.hc_lr;
    const uint row = group * 4u + uint(simd_idx);
    if (row >= n_out) return;
    device const uchar *wr = weights + uint64_t(row) * uint64_t(args.row_bytes);
    const uint n_blocks = args.n_in / 32u;
    const uint blk_lane = uint(lane) >> 2u;
    const uint sub = uint(lane) & 3u;
    float sum = 0.0f;
    for (uint b = blk_lane; b < n_blocks; b += 8u) {
        const uint x_off = b * 32u + sub * 8u;
        const float4 x0 = *(device const float4 *)(xn + x_off);
        const float4 x1 = *(device const float4 *)(xn + x_off + 4u);
        sum += qw3_q4_hc_q8_dot8(wr + uint64_t(b) * 34ull, sub, x0, x1);
    }
    sum = simd_sum(sum);
    if (lane == 0u) {
        float v = sum / float(args.hc);
        if (row < args.hc_lr) {
            lo_out[row] = v / (1.0f + exp(-v));
        } else {
            inj_out[row - args.hc_lr] = v;
        }
    }
}

struct qw3_q4_hc_up_collapse_args {
    uint n_embd;
    uint hc;
    uint hc_lr;
    uint row_bytes;
};

/* Decode (n_tokens == 1) fused Q8_0 hc_up [256 -> 8192] + sigmoid(gate) * q4HcNorm
 * -> mean across hc streams into mixed_out (x1). Eliminates q4HcGate traffic.
 * 4 lanes/block ushort4+float4 SIMD-only matvec, 1 col j/simdgroup, 4 simdgroups/TG.
 * Grid: ((n_embd + 3) / 4, 1, 1) threadgroups, (128, 1, 1) threads. */
kernel void qw3_q4_hc_up_gate_collapse_decode(constant qw3_q4_hc_up_collapse_args &args [[buffer(0)]],
                                              device const uchar *up_weights [[buffer(1)]],
                                              device const float *lo [[buffer(2)]],
                                              device const float *xn [[buffer(3)]],
                                              device float *mixed_out [[buffer(4)]],
                                              uint group [[threadgroup_position_in_grid]],
                                              ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                              ushort lane [[thread_index_in_simdgroup]]) {
    const uint j = group * 4u + uint(simd_idx);
    if (j >= args.n_embd) return;
    const uint n_blocks = args.hc_lr / 32u;
    const uint blk_lane = uint(lane) >> 2u;
    const uint sub = uint(lane) & 3u;
    if (args.hc == 4u && n_blocks == 8u) {
        const uint x_off = blk_lane * 32u + sub * 8u;
        const float4 x0 = *(device const float4 *)(lo + x_off);
        const float4 x1 = *(device const float4 *)(lo + x_off + 4u);
        const uint64_t row_stride = uint64_t(args.n_embd) * uint64_t(args.row_bytes);
        device const uchar *w0 = up_weights + uint64_t(j) * uint64_t(args.row_bytes) + uint64_t(blk_lane) * 34ull;
        float g0 = qw3_q4_hc_q8_dot8(w0, sub, x0, x1);
        float g1 = qw3_q4_hc_q8_dot8(w0 + row_stride, sub, x0, x1);
        float g2 = qw3_q4_hc_q8_dot8(w0 + 2ull * row_stride, sub, x0, x1);
        float g3 = qw3_q4_hc_q8_dot8(w0 + 3ull * row_stride, sub, x0, x1);
        g0 = simd_sum(g0);
        g1 = simd_sum(g1);
        g2 = simd_sum(g2);
        g3 = simd_sum(g3);
        if (lane == 0u) {
            const uint64_t ne = uint64_t(args.n_embd);
            float acc = xn[uint64_t(j)] / (1.0f + exp(-g0))
                      + xn[ne + uint64_t(j)] / (1.0f + exp(-g1))
                      + xn[2ull * ne + uint64_t(j)] / (1.0f + exp(-g2))
                      + xn[3ull * ne + uint64_t(j)] / (1.0f + exp(-g3));
            mixed_out[j] = acc * 0.25f;
        }
    } else {
        float acc = 0.0f;
        for (uint c = 0u; c < args.hc; c++) {
            const uint64_t row = uint64_t(c) * uint64_t(args.n_embd) + uint64_t(j);
            device const uchar *wr = up_weights + row * uint64_t(args.row_bytes);
            float g = 0.0f;
            for (uint b = blk_lane; b < n_blocks; b += 8u) {
                const uint x_off = b * 32u + sub * 8u;
                const float4 x0 = *(device const float4 *)(lo + x_off);
                const float4 x1 = *(device const float4 *)(lo + x_off + 4u);
                g += qw3_q4_hc_q8_dot8(wr + uint64_t(b) * 34ull, sub, x0, x1);
            }
            g = simd_sum(g);
            if (lane == 0u) {
                acc += xn[row] / (1.0f + exp(-g));
            }
        }
        if (lane == 0u) {
            mixed_out[j] = acc / float(args.hc);
        }
    }
}
