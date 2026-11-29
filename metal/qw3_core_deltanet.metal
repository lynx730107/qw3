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
