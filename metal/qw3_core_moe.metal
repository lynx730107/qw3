struct qw3_expert_slot_args { uint n_in; uint n_out; uint row_bytes; uint expert_bytes; uint slot; };
inline float qw3_iq3s_dot_row(device const uchar *wr,
                              device const float *x,
                              device const ushort *kgrid,
                              uint n_in,
                              ushort tid,
                              ushort nt) {
    float sum = 0.0f;
    uint n_blocks = n_in / 256u;
    for (uint b = tid; b < n_blocks; b += nt) {
        device const uchar *blk = wr + uint64_t(b) * 110ull;
        half d = *((device const half *)blk);
        device const uchar *qs = blk + 2;
        device const uchar *qh = qs + 64;
        device const uchar *signs = qh + 8;
        device const uchar *scales = signs + 32;
        device const float *xx = x + uint64_t(b) * 256ull;
        uint xo = 0;
        for (uint ib32 = 0; ib32 < 8u; ib32 += 2u) {
            float db1 = float(d) * float(1u + 2u * (uint(scales[ib32 / 2u]) & 15u));
            float db2 = float(d) * float(1u + 2u * (uint(scales[ib32 / 2u]) >> 4u));
            uchar qh0 = qh[0]; uchar qh1 = qh[1];
            for (uint l = 0; l < 4u; l++) {
                uint idx1 = uint(qs[2u * l + 0u]) | ((uint(qh0) << (8u - 2u * l)) & 256u);
                uint idx2 = uint(qs[2u * l + 1u]) | ((uint(qh0) << (7u - 2u * l)) & 256u);
                uchar s = signs[l];
                for (uint j = 0; j < 4u; j++) {
                    float sign1 = (uint(s) & (1u << j)) ? -1.0f : 1.0f;
                    float sign2 = (uint(s) & (1u << (j + 4u))) ? -1.0f : 1.0f;
                    sum += db1 * qw3_iq3s_grid_val(kgrid, idx1, j) * sign1 * xx[xo + j + 0u];
                    sum += db1 * qw3_iq3s_grid_val(kgrid, idx2, j) * sign2 * xx[xo + j + 4u];
                }
                xo += 8u;
            }
            qs += 8; signs += 4;
            for (uint l = 0; l < 4u; l++) {
                uint idx1 = uint(qs[2u * l + 0u]) | ((uint(qh1) << (8u - 2u * l)) & 256u);
                uint idx2 = uint(qs[2u * l + 1u]) | ((uint(qh1) << (7u - 2u * l)) & 256u);
                uchar s = signs[l];
                for (uint j = 0; j < 4u; j++) {
                    float sign1 = (uint(s) & (1u << j)) ? -1.0f : 1.0f;
                    float sign2 = (uint(s) & (1u << (j + 4u))) ? -1.0f : 1.0f;
                    sum += db2 * qw3_iq3s_grid_val(kgrid, idx1, j) * sign1 * xx[xo + j + 0u];
                    sum += db2 * qw3_iq3s_grid_val(kgrid, idx2, j) * sign2 * xx[xo + j + 4u];
                }
                xo += 8u;
            }
            qh += 2; qs += 8; signs += 4;
        }
    }
    return sum;
}
inline float qw3_iq3s_dot32(device const uchar *blk,
                           device const float *xx,
                           device const ushort *kgrid,
                           uint ib) {
    half d = *((device const half *)blk);
    device const uchar *qs = blk + 2;
    device const uchar *qh = qs + 64;
    device const uchar *signs = qh + 8;
    device const uchar *scales = signs + 32;
    float db = float(d) * float(1u + 2u * ((uint(scales[ib / 2u]) >> (4u * (ib & 1u))) & 15u));
    uchar qhb = qh[ib];
    qs += ib * 8u;
    signs += ib * 4u;
    float sum = 0.0f;
    for (uint l = 0; l < 4u; l++) {
        uint idx1 = uint(qs[2u * l + 0u]) | ((uint(qhb) << (8u - 2u * l)) & 256u);
        uint idx2 = uint(qs[2u * l + 1u]) | ((uint(qhb) << (7u - 2u * l)) & 256u);
        uchar s = signs[l];
        for (uint j = 0; j < 4u; j++) {
            float sign1 = (uint(s) & (1u << j)) ? -1.0f : 1.0f;
            float sign2 = (uint(s) & (1u << (j + 4u))) ? -1.0f : 1.0f;
            sum += db * qw3_iq3s_grid_val(kgrid, idx1, j) * sign1 * xx[8u * l + j + 0u];
            sum += db * qw3_iq3s_grid_val(kgrid, idx2, j) * sign2 * xx[8u * l + j + 4u];
        }
    }
    return sum;
}
inline float4 qw3_moe_sign_xor_f4(float4 v, uint s4) {
    uint4 mask = uint4((s4 & 1u) << 31u,
                       (s4 & 2u) << 30u,
                       (s4 & 4u) << 29u,
                       (s4 & 8u) << 28u);
    return as_type<float4>(as_type<uint4>(v) ^ mask);
}
inline float2 qw3_iq3s_dot32_pair_x4(device const uchar *gate_blk,
                                     device const uchar *up_blk,
                                     thread const float4 *xv,
                                     device const uchar4 *kgrid4,
                                     uint ib) {
    const float gate_d = float(*((device const half *)gate_blk));
    device const uchar *gate_qs = gate_blk + 2u;
    device const uchar *gate_qh = gate_qs + 64u;
    device const uchar *gate_signs = gate_qh + 8u;
    device const uchar *gate_scales = gate_signs + 32u;
    const float gate_db = gate_d * float(1u + 2u * ((uint(gate_scales[ib >> 1u]) >> (4u * (ib & 1u))) & 15u));
    const uint gate_qhb = uint(gate_qh[ib]);
    gate_qs += ib * 8u;
    gate_signs += ib * 4u;

    const float up_d = float(*((device const half *)up_blk));
    device const uchar *up_qs = up_blk + 2u;
    device const uchar *up_qh = up_qs + 64u;
    device const uchar *up_signs = up_qh + 8u;
    device const uchar *up_scales = up_signs + 32u;
    const float up_db = up_d * float(1u + 2u * ((uint(up_scales[ib >> 1u]) >> (4u * (ib & 1u))) & 15u));
    const uint up_qhb = uint(up_qh[ib]);
    up_qs += ib * 8u;
    up_signs += ib * 4u;

    const ushort4 gq = ushort4(*((device const packed_ushort4 *)gate_qs));
    const ushort2 gs = ushort2(*((device const packed_ushort2 *)gate_signs));
    const ushort4 uq = ushort4(*((device const packed_ushort4 *)up_qs));
    const ushort2 us = ushort2(*((device const packed_ushort2 *)up_signs));

    float gacc = 0.0f;
    float uacc = 0.0f;
    for (uint l = 0u; l < 4u; l++) {
        const uint gpair = uint(gq[l]);
        const uint upair = uint(uq[l]);
        const uint gate_idx1 = (gpair & 255u) | ((gate_qhb << (8u - 2u * l)) & 256u);
        const uint gate_idx2 = (gpair >> 8u)  | ((gate_qhb << (7u - 2u * l)) & 256u);
        const uint up_idx1   = (upair & 255u) | ((up_qhb   << (8u - 2u * l)) & 256u);
        const uint up_idx2   = (upair >> 8u)  | ((up_qhb   << (7u - 2u * l)) & 256u);
        const uint gate_s = (uint(gs[l >> 1u]) >> (8u * (l & 1u))) & 255u;
        const uint up_s   = (uint(us[l >> 1u]) >> (8u * (l & 1u))) & 255u;
        const float4 x1 = xv[2u * l + 0u];
        const float4 x2 = xv[2u * l + 1u];
        gacc += dot(qw3_moe_sign_xor_f4(float4(kgrid4[gate_idx1]), gate_s), x1);
        gacc += dot(qw3_moe_sign_xor_f4(float4(kgrid4[gate_idx2]), gate_s >> 4u), x2);
        uacc += dot(qw3_moe_sign_xor_f4(float4(kgrid4[up_idx1]), up_s), x1);
        uacc += dot(qw3_moe_sign_xor_f4(float4(kgrid4[up_idx2]), up_s >> 4u), x2);
    }
    return float2(gate_db * gacc, up_db * uacc);
}
inline float2 qw3_iq3s_dot32_pair(device const uchar *gate_blk,
                                  device const uchar *up_blk,
                                  device const float *xx,
                                  device const uchar *kgrid,
                                  uint ib) {
    device const float4 *x4 = (device const float4 *)xx;
    const float4 xv[8] = { x4[0], x4[1], x4[2], x4[3], x4[4], x4[5], x4[6], x4[7] };
    return qw3_iq3s_dot32_pair_x4(gate_blk, up_blk, xv, (device const uchar4 *)kgrid, ib);
}
kernel void qw3_matvec_iq3_s_pair(constant qw3_matvec_q8_0_args &args,
                                  device const uchar *gate_weights,
                                  device const uchar *up_weights,
                                  device const float *x,
                                  device float *out,
                                  device const ushort *kgrid,
                                  threadgroup float *sh,
                                  uint row [[threadgroup_position_in_grid]],
                                  ushort tid [[thread_index_in_threadgroup]],
                                  ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]],
                                  ushort nt [[threads_per_threadgroup]]) {
    if (row >= args.n_out) return;
    device const uchar *gate_wr = gate_weights + uint64_t(row) * uint64_t(args.row_bytes);
    device const uchar *up_wr = up_weights + uint64_t(row) * uint64_t(args.row_bytes);
    float gate_sum = qw3_iq3s_dot_row(gate_wr, x, kgrid, args.n_in, tid, nt);
    float up_sum = qw3_iq3s_dot_row(up_wr, x, kgrid, args.n_in, tid, nt);
    gate_sum = simd_sum(gate_sum);
    up_sum = simd_sum(up_sum);
    if (lane == 0) { sh[simd_idx] = gate_sum; sh[32u + simd_idx] = up_sum; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nsg = (uint(nt) + 31u) / 32u;
    gate_sum = lane < nsg ? sh[lane] : 0.0f;
    up_sum = lane < nsg ? sh[32u + lane] : 0.0f;
    gate_sum = simd_sum(gate_sum);
    up_sum = simd_sum(up_sum);
    if (tid == 0) { out[row] = gate_sum; out[args.n_out + row] = up_sum; }
}
inline float4 qw3_iq3s_float_grid(ushort packed) {
    const uint g = uint(packed);
    return float4(2u * (g & 7u) + 1u,
                  2u * ((g >> 3u) & 7u) + 1u,
                  2u * ((g >> 6u) & 7u) + 1u,
                  2u * ((g >> 9u) & 7u) + 1u);
}
inline float qw3_iq3s_grid_value(ushort packed, uint j) {
    return float(2u * ((uint(packed) >> (3u * j)) & 7u) + 1u);
}
inline float qw3_iq3s_grid_value(float4 magnitudes, uint j) {
    return magnitudes[j];
}
/* Scalar-order helper: single matvec retains the smaller packed grid.
 * Paired decode uses the vector helper below instead. */
template<typename Grid>
inline float qw3_iq3s_dot32_shared(device const uchar *blk,
                                  thread const float *xx,
                                  threadgroup const Grid *grid,
                                  uint ib) {
    const half d = *((device const half *)blk);
    device const uchar *qs = blk + 2 + ib * 8u;
    const uchar qhb = blk[66u + ib];
    device const uchar *signs = blk + 74 + ib * 4u;
    const uint scale = uint(blk[106u + ib / 2u]);
    const float db = float(d) * float(1u + 2u * ((scale >> (4u * (ib & 1u))) & 15u));
    float sum = 0.0f;
    for (uint l = 0; l < 4u; l++) {
        const uint idx1 = uint(qs[2u * l]) | ((uint(qhb) << (8u - 2u * l)) & 256u);
        const uint idx2 = uint(qs[2u * l + 1u]) | ((uint(qhb) << (7u - 2u * l)) & 256u);
        const Grid g1 = grid[idx1], g2 = grid[idx2];
        const uchar s = signs[l];
        for (uint j = 0; j < 4u; j++) {
            const float sign1 = (uint(s) & (1u << j)) ? -1.0f : 1.0f;
            const float sign2 = (uint(s) & (1u << (j + 4u))) ? -1.0f : 1.0f;
#ifdef QW3_ENABLE_IQ3_NIBBLE
            const float v1 = float((uint(g1) >> (4u*j)) & 15u);
            const float v2 = float((uint(g2) >> (4u*j)) & 15u);
#else
            const float v1 = qw3_iq3s_grid_value(g1, j);
            const float v2 = qw3_iq3s_grid_value(g2, j);
#endif
            sum += db * v1 * sign1 * xx[8u * l + j];
            sum += db * v2 * sign2 * xx[8u * l + j + 4u];
        }
    }
    return sum;
}
/* Exact IQ3_S grid/sign expansion with FP32 vector products and pre-expanded
 * float4 lookup cache (zero inner-loop half/byte-to-float unpack overhead). */
inline float qw3_iq3s_dot32_vector(device const uchar *blk,
                                  thread const float4 *xx,
                                  threadgroup const float4 *grid, uint ib) {
    const float d = float(*((device const half *)blk));
    device const ushort *qs16 = (device const ushort *)(blk + 2u + ib * 8u);
    const uint qhb = uint(blk[66u + ib]);
    device const ushort *sg16 = (device const ushort *)(blk + 74u + ib * 4u);
    const uint sp = uint(sg16[0]) | (uint(sg16[1]) << 16u);
    const uint scales = uint(blk[106u + ib / 2u]);
    const float db = d * float(1u + 2u * ((scales >> (4u * (ib & 1u))) & 15u));
    float sum = 0.0f;
    for (uint l = 0; l < 4u; l++) {
        const uint qpair = uint(qs16[l]);
        const uint idx1 = (qpair & 255u) | ((qhb << (8u - 2u * l)) & 256u);
        const uint idx2 = (qpair >> 8u) | ((qhb << (7u - 2u * l)) & 256u);
        const uint s = (sp >> (8u * l)) & 255u;
        const float4 g1 = grid[idx1];
        const float4 g2 = grid[idx2];
        sum += dot(select(g1, -g1, (uint4(s) & uint4(1u, 2u, 4u, 8u)) != 0u), xx[2u * l]) +
               dot(select(g2, -g2, (uint4(s) & uint4(16u, 32u, 64u, 128u)) != 0u), xx[2u * l + 1u]);
    }
    return db * sum;
}
template<ushort Simdgroups = 2, ushort RowsPerSg = 4, bool AddX0 = false>
kernel void qw3_matvec_iq3_s_fast_tpl(constant qw3_matvec_q8_0_args &args,
                                      device const uchar *weights,
                                      device const float *x,
                                      device float *out,
                                      device const ushort *kgrid,
                                      threadgroup float *sh,
                                      uint group [[threadgroup_position_in_grid]],
                                      ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                      ushort lane [[thread_index_in_simdgroup]]) {
    (void)sh;
    threadgroup float4 grid[512];
    const uint tid = uint(simd_idx) * 32u + uint(lane);
    for (uint i = tid; i < 512u; i += Simdgroups * 32u) grid[i] = qw3_iq3s_float_grid(kgrid[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint first_row = (group * Simdgroups + uint(simd_idx)) * RowsPerSg;
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    uint nb32 = (args.n_in / 256u) * 8u;
    for (uint ib32 = uint(lane); ib32 < nb32; ib32 += 32u) {
        uint ibl = ib32 / 8u;
        uint ib = ib32 - ibl * 8u;
        float4 xx[8];
        device const float4 *x4 = (device const float4 *)(x + uint64_t(ib32) * 32ull);
        for (uint j = 0; j < 8u; j++) xx[j] = x4[j];
        uint64_t block_off = uint64_t(ibl) * 110ull;
        uint row = first_row;
        if (row < args.n_out)
            sum0 += qw3_iq3s_dot32_vector(weights +
                uint64_t(row) * uint64_t(args.row_bytes) + block_off,
                xx, grid, ib);
        row = first_row + 1u;
        if (row < args.n_out)
            sum1 += qw3_iq3s_dot32_vector(weights +
                uint64_t(row) * uint64_t(args.row_bytes) + block_off,
                xx, grid, ib);
        if (RowsPerSg > 2u) {
            row = first_row + 2u;
            if (row < args.n_out)
                sum2 += qw3_iq3s_dot32_vector(weights +
                    uint64_t(row) * uint64_t(args.row_bytes) + block_off,
                    xx, grid, ib);
            row = first_row + 3u;
            if (row < args.n_out)
                sum3 += qw3_iq3s_dot32_vector(weights +
                    uint64_t(row) * uint64_t(args.row_bytes) + block_off,
                    xx, grid, ib);
        }
    }
    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    if (RowsPerSg > 2u) {
        sum2 = simd_sum(sum2);
        sum3 = simd_sum(sum3);
    }
    if (lane == 0) {
        uint row = first_row;
        if (row < args.n_out) out[row] = AddX0 ? (out[row] + sum0) : sum0;
        row = first_row + 1u;
        if (row < args.n_out) out[row] = AddX0 ? (out[row] + sum1) : sum1;
        if (RowsPerSg > 2u) {
            row = first_row + 2u;
            if (row < args.n_out) out[row] = AddX0 ? (out[row] + sum2) : sum2;
            row = first_row + 3u;
            if (row < args.n_out) out[row] = AddX0 ? (out[row] + sum3) : sum3;
        }
    }
}
typedef decltype(qw3_matvec_iq3_s_fast_tpl<2, 4, false>) qw3_matvec_iq3_s_fast_t;
template [[host_name("qw3_matvec_iq3_s_fast")]] kernel qw3_matvec_iq3_s_fast_t qw3_matvec_iq3_s_fast_tpl<2, 4, false>;
template [[host_name("qw3_matvec_iq3_s_sg8")]] kernel qw3_matvec_iq3_s_fast_t qw3_matvec_iq3_s_fast_tpl<8, 4, false>;
template [[host_name("qw3_matvec_iq3_s_add_x0_fast")]] kernel qw3_matvec_iq3_s_fast_t qw3_matvec_iq3_s_fast_tpl<8, 4, true>;

kernel void qw3_matvec_iq3_s_pair_fast(constant qw3_matvec_q8_0_args &args,
                                       device const uchar *gate_weights,
                                       device const uchar *up_weights,
                                       device const float *x,
                                       device float *out,
                                       device const ushort *kgrid,
                                       threadgroup float *sh,
                                       uint group [[threadgroup_position_in_grid]],
                                       ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                       ushort lane [[thread_index_in_simdgroup]]) {
    (void)sh;
    threadgroup float4 grid[512];
    const uint tid = uint(simd_idx) * 32u + uint(lane);
    for (uint i = tid; i < 512u; i += 64u) grid[i] = qw3_iq3s_float_grid(kgrid[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint nr0 = 4u;
    const uint nsg = 2u;
    uint first_row = (group * nsg + uint(simd_idx)) * nr0;
    float gate_sum0 = 0.0f, gate_sum1 = 0.0f, gate_sum2 = 0.0f, gate_sum3 = 0.0f;
    float up_sum0 = 0.0f, up_sum1 = 0.0f, up_sum2 = 0.0f, up_sum3 = 0.0f;
    uint nb32 = (args.n_in / 256u) * 8u;
    for (uint ib32 = uint(lane); ib32 < nb32; ib32 += 32u) {
        uint ibl = ib32 / 8u;
        uint ib = ib32 - ibl * 8u;
        float4 xx[8];
        device const float4 *x4 = (device const float4 *)(x + uint64_t(ib32) * 32ull);
        for (uint j = 0; j < 8u; j++) xx[j] = x4[j];
        uint row = first_row;
        if (row < args.n_out) {
            uint64_t off = uint64_t(row) * uint64_t(args.row_bytes) + uint64_t(ibl) * 110ull;
            gate_sum0 += qw3_iq3s_dot32_vector(gate_weights + off, xx, grid, ib);
            up_sum0 += qw3_iq3s_dot32_vector(up_weights + off, xx, grid, ib);
        }
        row = first_row + 1u;
        if (row < args.n_out) {
            uint64_t off = uint64_t(row) * uint64_t(args.row_bytes) + uint64_t(ibl) * 110ull;
            gate_sum1 += qw3_iq3s_dot32_vector(gate_weights + off, xx, grid, ib);
            up_sum1 += qw3_iq3s_dot32_vector(up_weights + off, xx, grid, ib);
        }
        row = first_row + 2u;
        if (row < args.n_out) {
            uint64_t off = uint64_t(row) * uint64_t(args.row_bytes) + uint64_t(ibl) * 110ull;
            gate_sum2 += qw3_iq3s_dot32_vector(gate_weights + off, xx, grid, ib);
            up_sum2 += qw3_iq3s_dot32_vector(up_weights + off, xx, grid, ib);
        }
        row = first_row + 3u;
        if (row < args.n_out) {
            uint64_t off = uint64_t(row) * uint64_t(args.row_bytes) + uint64_t(ibl) * 110ull;
            gate_sum3 += qw3_iq3s_dot32_vector(gate_weights + off, xx, grid, ib);
            up_sum3 += qw3_iq3s_dot32_vector(up_weights + off, xx, grid, ib);
        }
    }
    gate_sum0 = simd_sum(gate_sum0); up_sum0 = simd_sum(up_sum0);
    gate_sum1 = simd_sum(gate_sum1); up_sum1 = simd_sum(up_sum1);
    gate_sum2 = simd_sum(gate_sum2); up_sum2 = simd_sum(up_sum2);
    gate_sum3 = simd_sum(gate_sum3); up_sum3 = simd_sum(up_sum3);
    if (lane == 0) {
        uint row = first_row;
        if (row < args.n_out) { out[row] = gate_sum0; out[args.n_out + row] = up_sum0; }
        row = first_row + 1u;
        if (row < args.n_out) { out[row] = gate_sum1; out[args.n_out + row] = up_sum1; }
        row = first_row + 2u;
        if (row < args.n_out) { out[row] = gate_sum2; out[args.n_out + row] = up_sum2; }
        row = first_row + 3u;
        if (row < args.n_out) { out[row] = gate_sum3; out[args.n_out + row] = up_sum3; }
    }
}

/* Unified dense pair decode kernel for same-type and mixed-type IQ2/IQ3 pairs.
 * Supports both fused FFN gate+up+SwiGLU (writing directly to inner) and
 * split projections such as DeltaNet (qkv, z) sharing x1.
 * Quant codes: 16 = IQ2_XXS, 17 = IQ2_XS, 18 = IQ3_XXS, 21 = IQ3_S, 22 = IQ2_S. */
struct qw3_matvec_pair_args {
    uint n_in;
    uint n_out_a;
    uint n_out_b;
    uint row_bytes_a;
    uint row_bytes_b;
    uint out_a_offset;
    uint out_b_offset;
    uint swap_gate;
};
template<ushort TypeA, ushort TypeB, ushort Simdgroups, bool SwiGLU>
kernel void qw3_matvec_dense_pair_tpl(
    constant qw3_matvec_pair_args &args,
    device const uchar *w_a,
    device const uchar *w_b,
    device const float *x,
    device float *out,
    device const ushort *grid_a_src,
    device const ushort *grid_b_src,
    device const uchar *sign_table,
    uint group [[threadgroup_position_in_grid]],
    ushort simd_idx [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    constexpr uint NGA_F4 = TypeA == 18u ? 256u : TypeA == 21u ? 512u : 1u;
    constexpr uint NGA_U4 = TypeA == 16u ? 512u : TypeA == 17u ? 1024u : TypeA == 22u ? 2048u : 1u;
    constexpr uint NGB_F4 = (TypeB == TypeA) ? 1u :
                            (TypeB == 18u ? 256u : TypeB == 21u ? 512u : 1u);
    constexpr uint NGB_U4 = (TypeB == TypeA) ? 1u :
                            (TypeB == 16u ? 512u : TypeB == 17u ? 1024u : TypeB == 22u ? 2048u : 1u);
    constexpr uint NBA = TypeA == 16u ? 66u : TypeA == 17u ? 74u : TypeA == 18u ? 98u : TypeA == 21u ? 110u : 82u;
    constexpr uint NBB = TypeB == 16u ? 66u : TypeB == 17u ? 74u : TypeB == 18u ? 98u : TypeB == 21u ? 110u : 82u;
    constexpr bool NEED_SIGNS = (TypeA == 16u || TypeA == 17u || TypeA == 18u ||
                                 TypeB == 16u || TypeB == 17u || TypeB == 18u);
    threadgroup float4 grid_a_f4[NGA_F4];
    threadgroup uchar4 grid_a_u4[NGA_U4];
    threadgroup float4 grid_b_f4[NGB_F4];
    threadgroup uchar4 grid_b_u4[NGB_U4];
    threadgroup uchar signs[NEED_SIGNS ? 128 : 1];
    const uint tid = uint(simd_idx) * 32u + uint(lane);
    constexpr uint NT = Simdgroups * 32u;
    if (TypeA == 18u) {
        for (uint i = tid; i < 256u; i += NT)
            grid_a_f4[i] = qw3_iq3xxs_float_grid(grid_a_src[i]);
    } else if (TypeA == 21u) {
        for (uint i = tid; i < 512u; i += NT)
            grid_a_f4[i] = qw3_iq3s_float_grid(grid_a_src[i]);
    } else {
        constexpr uint NG = TypeA == 16u ? 256u : TypeA == 17u ? 512u : 1024u;
        for (uint i = tid; i < NG; i += NT) {
            const ushort p = grid_a_src[i];
            grid_a_u4[2u * i] = uchar4(qw3_iq2_grid_value(p, 0u),
                                       qw3_iq2_grid_value(p, 1u),
                                       qw3_iq2_grid_value(p, 2u),
                                       qw3_iq2_grid_value(p, 3u));
            grid_a_u4[2u * i + 1u] = uchar4(qw3_iq2_grid_value(p, 4u),
                                            qw3_iq2_grid_value(p, 5u),
                                            qw3_iq2_grid_value(p, 6u),
                                            qw3_iq2_grid_value(p, 7u));
        }
    }
    if (TypeB != TypeA) {
        if (TypeB == 18u) {
            for (uint i = tid; i < 256u; i += NT)
                grid_b_f4[i] = qw3_iq3xxs_float_grid(grid_b_src[i]);
        } else if (TypeB == 21u) {
            for (uint i = tid; i < 512u; i += NT)
                grid_b_f4[i] = qw3_iq3s_float_grid(grid_b_src[i]);
        } else {
            constexpr uint NG = TypeB == 16u ? 256u : TypeB == 17u ? 512u : 1024u;
            for (uint i = tid; i < NG; i += NT) {
                const ushort p = grid_b_src[i];
                grid_b_u4[2u * i] = uchar4(qw3_iq2_grid_value(p, 0u),
                                           qw3_iq2_grid_value(p, 1u),
                                           qw3_iq2_grid_value(p, 2u),
                                           qw3_iq2_grid_value(p, 3u));
                grid_b_u4[2u * i + 1u] = uchar4(qw3_iq2_grid_value(p, 4u),
                                                qw3_iq2_grid_value(p, 5u),
                                                qw3_iq2_grid_value(p, 6u),
                                                qw3_iq2_grid_value(p, 7u));
            }
        }
    }
    if (NEED_SIGNS) {
        for (uint i = tid; i < 128u; i += NT) signs[i] = sign_table[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row0 = (group * Simdgroups + uint(simd_idx)) * 2u;
    const uint row1 = row0 + 1u;
    const bool va0 = row0 < args.n_out_a;
    const bool va1 = row1 < args.n_out_a;
    const bool vb0 = row0 < args.n_out_b;
    const bool vb1 = row1 < args.n_out_b;
    float sa0 = 0.0f, sa1 = 0.0f, sb0 = 0.0f, sb1 = 0.0f;
    const uint nb32 = args.n_in / 32u;
    for (uint b32 = uint(lane); b32 < nb32; b32 += 32u) {
        const uint b = b32 / 8u;
        const uint ib = b32 & 7u;
        device const float4 *x4 = (device const float4 *)(x + uint64_t(b32) * 32ull);
        float4 xx[8];
        for (uint j = 0; j < 8u; j++) xx[j] = x4[j];
        if (va0) {
            device const uchar *blk = w_a + uint64_t(row0) * uint64_t(args.row_bytes_a) +
                                      uint64_t(b) * uint64_t(NBA);
            if (TypeA == 18u) sa0 += qw3_iq3xxs_dot32_vector(blk, xx, grid_a_f4, signs, ib);
            else if (TypeA == 21u) sa0 += qw3_iq3s_dot32_vector(blk, xx, grid_a_f4, ib);
            else if (TypeA == 16u) sa0 += qw3_iq2_dot32_vector<0>(blk, xx, grid_a_u4, signs, ib);
            else if (TypeA == 17u) sa0 += qw3_iq2_dot32_vector<1>(blk, xx, grid_a_u4, signs, ib);
            else sa0 += qw3_iq2_dot32_vector<2>(blk, xx, grid_a_u4, signs, ib);
        }
        if (vb0) {
            device const uchar *blk = w_b + uint64_t(row0) * uint64_t(args.row_bytes_b) +
                                      uint64_t(b) * uint64_t(NBB);
            if (TypeB == 18u) sb0 += qw3_iq3xxs_dot32_vector(blk, xx, (TypeB == TypeA) ? grid_a_f4 : grid_b_f4, signs, ib);
            else if (TypeB == 21u) sb0 += qw3_iq3s_dot32_vector(blk, xx, (TypeB == TypeA) ? grid_a_f4 : grid_b_f4, ib);
            else if (TypeB == 16u) sb0 += qw3_iq2_dot32_vector<0>(blk, xx, (TypeB == TypeA) ? grid_a_u4 : grid_b_u4, signs, ib);
            else if (TypeB == 17u) sb0 += qw3_iq2_dot32_vector<1>(blk, xx, (TypeB == TypeA) ? grid_a_u4 : grid_b_u4, signs, ib);
            else sb0 += qw3_iq2_dot32_vector<2>(blk, xx, (TypeB == TypeA) ? grid_a_u4 : grid_b_u4, signs, ib);
        }
        if (va1) {
            device const uchar *blk = w_a + uint64_t(row1) * uint64_t(args.row_bytes_a) +
                                      uint64_t(b) * uint64_t(NBA);
            if (TypeA == 18u) sa1 += qw3_iq3xxs_dot32_vector(blk, xx, grid_a_f4, signs, ib);
            else if (TypeA == 21u) sa1 += qw3_iq3s_dot32_vector(blk, xx, grid_a_f4, ib);
            else if (TypeA == 16u) sa1 += qw3_iq2_dot32_vector<0>(blk, xx, grid_a_u4, signs, ib);
            else if (TypeA == 17u) sa1 += qw3_iq2_dot32_vector<1>(blk, xx, grid_a_u4, signs, ib);
            else sa1 += qw3_iq2_dot32_vector<2>(blk, xx, grid_a_u4, signs, ib);
        }
        if (vb1) {
            device const uchar *blk = w_b + uint64_t(row1) * uint64_t(args.row_bytes_b) +
                                      uint64_t(b) * uint64_t(NBB);
            if (TypeB == 18u) sb1 += qw3_iq3xxs_dot32_vector(blk, xx, (TypeB == TypeA) ? grid_a_f4 : grid_b_f4, signs, ib);
            else if (TypeB == 21u) sb1 += qw3_iq3s_dot32_vector(blk, xx, (TypeB == TypeA) ? grid_a_f4 : grid_b_f4, ib);
            else if (TypeB == 16u) sb1 += qw3_iq2_dot32_vector<0>(blk, xx, (TypeB == TypeA) ? grid_a_u4 : grid_b_u4, signs, ib);
            else if (TypeB == 17u) sb1 += qw3_iq2_dot32_vector<1>(blk, xx, (TypeB == TypeA) ? grid_a_u4 : grid_b_u4, signs, ib);
            else sb1 += qw3_iq2_dot32_vector<2>(blk, xx, (TypeB == TypeA) ? grid_a_u4 : grid_b_u4, signs, ib);
        }
    }
    sa0 = simd_sum(sa0); sa1 = simd_sum(sa1);
    sb0 = simd_sum(sb0); sb1 = simd_sum(sb1);
    if (lane == 0u) {
        if (SwiGLU) {
            if (va0) {
                const float g = args.swap_gate ? sb0 : sa0;
                const float u = args.swap_gate ? sa0 : sb0;
                out[row0] = (g / (1.0f + exp(-g))) * u;
            }
            if (va1) {
                const float g = args.swap_gate ? sb1 : sa1;
                const float u = args.swap_gate ? sa1 : sb1;
                out[row1] = (g / (1.0f + exp(-g))) * u;
            }
        } else {
            if (va0) out[args.out_a_offset + row0] = sa0;
            if (vb0) out[args.out_b_offset + row0] = sb0;
            if (va1) out[args.out_a_offset + row1] = sa1;
            if (vb1) out[args.out_b_offset + row1] = sb1;
        }
    }
}
typedef decltype(qw3_matvec_dense_pair_tpl<18, 18, 8, true>) qw3_matvec_dense_pair_t;
template [[host_name("qw3_matvec_pair_iq3xxs_iq3xxs_swiglu")]] kernel qw3_matvec_dense_pair_t qw3_matvec_dense_pair_tpl<18, 18, 8, true>;
template [[host_name("qw3_matvec_pair_iq3xxs_iq3xxs_split")]]  kernel qw3_matvec_dense_pair_t qw3_matvec_dense_pair_tpl<18, 18, 8, false>;
template [[host_name("qw3_matvec_pair_iq3xxs_iq3s_swiglu")]]   kernel qw3_matvec_dense_pair_t qw3_matvec_dense_pair_tpl<18, 21, 8, true>;
template [[host_name("qw3_matvec_pair_iq3xxs_iq3s_split")]]    kernel qw3_matvec_dense_pair_t qw3_matvec_dense_pair_tpl<18, 21, 8, false>;
template [[host_name("qw3_matvec_pair_iq3s_iq3s_swiglu")]]     kernel qw3_matvec_dense_pair_t qw3_matvec_dense_pair_tpl<21, 21, 8, true>;
template [[host_name("qw3_matvec_pair_iq3s_iq3s_split")]]      kernel qw3_matvec_dense_pair_t qw3_matvec_dense_pair_tpl<21, 21, 8, false>;
template [[host_name("qw3_matvec_pair_iq2s_iq2s_swiglu")]]     kernel qw3_matvec_dense_pair_t qw3_matvec_dense_pair_tpl<22, 22, 8, true>;
template [[host_name("qw3_matvec_pair_iq2s_iq2s_split")]]      kernel qw3_matvec_dense_pair_t qw3_matvec_dense_pair_tpl<22, 22, 8, false>;
template [[host_name("qw3_matvec_pair_iq2s_iq3xxs_swiglu")]]   kernel qw3_matvec_dense_pair_t qw3_matvec_dense_pair_tpl<22, 18, 8, true>;
template [[host_name("qw3_matvec_pair_iq2s_iq3xxs_split")]]    kernel qw3_matvec_dense_pair_t qw3_matvec_dense_pair_tpl<22, 18, 8, false>;
template [[host_name("qw3_matvec_pair_iq2s_iq3s_swiglu")]]     kernel qw3_matvec_dense_pair_t qw3_matvec_dense_pair_tpl<22, 21, 8, true>;
template [[host_name("qw3_matvec_pair_iq2s_iq3s_split")]]      kernel qw3_matvec_dense_pair_t qw3_matvec_dense_pair_tpl<22, 21, 8, false>;
template [[host_name("qw3_matvec_pair_iq2xxs_iq2xxs_swiglu")]] kernel qw3_matvec_dense_pair_t qw3_matvec_dense_pair_tpl<16, 16, 8, true>;
template [[host_name("qw3_matvec_pair_iq2xxs_iq2xs_swiglu")]]  kernel qw3_matvec_dense_pair_t qw3_matvec_dense_pair_tpl<16, 17, 8, true>;
template [[host_name("qw3_matvec_pair_iq2xxs_iq2s_swiglu")]]   kernel qw3_matvec_dense_pair_t qw3_matvec_dense_pair_tpl<16, 22, 8, true>;
template [[host_name("qw3_matvec_pair_iq2xxs_iq2s_split")]]    kernel qw3_matvec_dense_pair_t qw3_matvec_dense_pair_tpl<16, 22, 8, false>;
template [[host_name("qw3_matvec_pair_iq2xxs_iq3xxs_swiglu")]] kernel qw3_matvec_dense_pair_t qw3_matvec_dense_pair_tpl<16, 18, 8, true>;
template [[host_name("qw3_matvec_pair_iq2xxs_iq3xxs_split")]]  kernel qw3_matvec_dense_pair_t qw3_matvec_dense_pair_tpl<16, 18, 8, false>;
template [[host_name("qw3_matvec_pair_iq2xs_iq2xs_swiglu")]]   kernel qw3_matvec_dense_pair_t qw3_matvec_dense_pair_tpl<17, 17, 8, true>;
template [[host_name("qw3_matvec_pair_iq2xs_iq2s_swiglu")]]    kernel qw3_matvec_dense_pair_t qw3_matvec_dense_pair_tpl<17, 22, 8, true>;
template [[host_name("qw3_matvec_pair_iq2xs_iq3xxs_swiglu")]]  kernel qw3_matvec_dense_pair_t qw3_matvec_dense_pair_tpl<17, 18, 8, true>;
kernel void qw3_matvec_iq3_s_expert_slot_pair(constant qw3_expert_slot_args &args,
                                              device const uchar *gate_weights,
                                              device const uchar *up_weights,
                                              device const float *x,
                                              device float *out,
                                              device const ushort *kgrid,
                                              device const int *ids,
                                              threadgroup float *sh,
                                              uint row [[threadgroup_position_in_grid]],
                                              ushort tid [[thread_index_in_threadgroup]],
                                              ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                              ushort lane [[thread_index_in_simdgroup]],
                                              ushort nt [[threads_per_threadgroup]]) {
    if (row >= args.n_out) return;
    uint expert = uint(ids[args.slot]);
    uint64_t off = uint64_t(expert) * uint64_t(args.expert_bytes) + uint64_t(row) * uint64_t(args.row_bytes);
    float gate_sum = qw3_iq3s_dot_row(gate_weights + off, x, kgrid, args.n_in, tid, nt);
    float up_sum = qw3_iq3s_dot_row(up_weights + off, x, kgrid, args.n_in, tid, nt);
    gate_sum = simd_sum(gate_sum);
    up_sum = simd_sum(up_sum);
    if (lane == 0) { sh[simd_idx] = gate_sum; sh[32u + simd_idx] = up_sum; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    gate_sum = lane < 32 ? sh[lane] : 0.0f;
    up_sum = lane < 32 ? sh[32u + lane] : 0.0f;
    gate_sum = simd_sum(gate_sum);
    up_sum = simd_sum(up_sum);
    if (tid == 0) { out[row] = gate_sum; out[args.n_out + row] = up_sum; }
}
kernel void qw3_matvec_iq3_s_expert_slot_pair_fast(constant qw3_expert_slot_args &args,
                                                   device const uchar *gate_weights,
                                                   device const uchar *up_weights,
                                                   device const float *x,
                                                   device float *out,
                                                   device const ushort *kgrid,
                                                   device const int *ids,
                                                   threadgroup float *sh,
                                                   uint group [[threadgroup_position_in_grid]],
                                                   ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                                   ushort lane [[thread_index_in_simdgroup]]) {
    (void)sh;
    const uint nr0 = 4u;
    const uint nsg = 2u;
    uint first_row = (group * nsg + uint(simd_idx)) * nr0;
    uint expert = uint(ids[args.slot]);
    uint64_t expert_off = uint64_t(expert) * uint64_t(args.expert_bytes);
    float gate_sum0 = 0.0f, gate_sum1 = 0.0f, gate_sum2 = 0.0f, gate_sum3 = 0.0f;
    float up_sum0 = 0.0f, up_sum1 = 0.0f, up_sum2 = 0.0f, up_sum3 = 0.0f;
    uint nb32 = (args.n_in / 256u) * 8u;
    for (uint ib32 = uint(lane); ib32 < nb32; ib32 += 32u) {
        uint ibl = ib32 / 8u;
        uint ib = ib32 - ibl * 8u;
        device const float *xx = x + uint64_t(ib32) * 32ull;
        uint row = first_row;
        if (row < args.n_out) {
            uint64_t off = expert_off + uint64_t(row) * uint64_t(args.row_bytes) + uint64_t(ibl) * 110ull;
            gate_sum0 += qw3_iq3s_dot32(gate_weights + off, xx, kgrid, ib);
            up_sum0 += qw3_iq3s_dot32(up_weights + off, xx, kgrid, ib);
        }
        row = first_row + 1u;
        if (row < args.n_out) {
            uint64_t off = expert_off + uint64_t(row) * uint64_t(args.row_bytes) + uint64_t(ibl) * 110ull;
            gate_sum1 += qw3_iq3s_dot32(gate_weights + off, xx, kgrid, ib);
            up_sum1 += qw3_iq3s_dot32(up_weights + off, xx, kgrid, ib);
        }
        row = first_row + 2u;
        if (row < args.n_out) {
            uint64_t off = expert_off + uint64_t(row) * uint64_t(args.row_bytes) + uint64_t(ibl) * 110ull;
            gate_sum2 += qw3_iq3s_dot32(gate_weights + off, xx, kgrid, ib);
            up_sum2 += qw3_iq3s_dot32(up_weights + off, xx, kgrid, ib);
        }
        row = first_row + 3u;
        if (row < args.n_out) {
            uint64_t off = expert_off + uint64_t(row) * uint64_t(args.row_bytes) + uint64_t(ibl) * 110ull;
            gate_sum3 += qw3_iq3s_dot32(gate_weights + off, xx, kgrid, ib);
            up_sum3 += qw3_iq3s_dot32(up_weights + off, xx, kgrid, ib);
        }
    }
    gate_sum0 = simd_sum(gate_sum0); up_sum0 = simd_sum(up_sum0);
    gate_sum1 = simd_sum(gate_sum1); up_sum1 = simd_sum(up_sum1);
    gate_sum2 = simd_sum(gate_sum2); up_sum2 = simd_sum(up_sum2);
    gate_sum3 = simd_sum(gate_sum3); up_sum3 = simd_sum(up_sum3);
    if (lane == 0) {
        uint row = first_row;
        if (row < args.n_out) { out[row] = gate_sum0; out[args.n_out + row] = up_sum0; }
        row = first_row + 1u;
        if (row < args.n_out) { out[row] = gate_sum1; out[args.n_out + row] = up_sum1; }
        row = first_row + 2u;
        if (row < args.n_out) { out[row] = gate_sum2; out[args.n_out + row] = up_sum2; }
        row = first_row + 3u;
        if (row < args.n_out) { out[row] = gate_sum3; out[args.n_out + row] = up_sum3; }
    }
}
struct qw3_moe_batch_args { uint n_in; uint n_ff; uint n_embd; uint n_active; uint iq3_row_bytes; uint iq3_expert_bytes; uint down_row_bytes; uint down_expert_bytes; uint gateup_base; uint hidden_base; uint down_base; };
kernel void qw3_moe_iq3_s_pair_batch(constant qw3_moe_batch_args &args,
                                      device const uchar *gate_weights,
                                      device const uchar *up_weights,
                                      device const float *x,
                                      device float *scratch,
                                      device const ushort *kgrid,
                                      constant int *ids,
                                      threadgroup float *sh,
                                      uint group [[threadgroup_position_in_grid]],
                                      ushort tid [[thread_index_in_threadgroup]],
                                      ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                      ushort lane [[thread_index_in_simdgroup]],
                                      ushort nt [[threads_per_threadgroup]]) {
    uint slot = group / args.n_ff;
    uint row = group - slot * args.n_ff;
    if (row >= args.n_ff || slot >= args.n_active) return;
    uint expert = uint(ids[slot]);
    uint64_t off = uint64_t(expert) * uint64_t(args.iq3_expert_bytes) + uint64_t(row) * uint64_t(args.iq3_row_bytes);
    float gate_sum = qw3_iq3s_dot_row(gate_weights + off, x, kgrid, args.n_in, tid, nt);
    float up_sum = qw3_iq3s_dot_row(up_weights + off, x, kgrid, args.n_in, tid, nt);
    gate_sum = simd_sum(gate_sum);
    up_sum = simd_sum(up_sum);
    if (lane == 0) { sh[simd_idx] = gate_sum; sh[32u + simd_idx] = up_sum; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    gate_sum = lane < 32 ? sh[lane] : 0.0f;
    up_sum = lane < 32 ? sh[32u + lane] : 0.0f;
    gate_sum = simd_sum(gate_sum);
    up_sum = simd_sum(up_sum);
    if (tid == 0) {
        uint base = args.gateup_base + slot * (2u * args.n_ff);
        scratch[base + row] = gate_sum;
        scratch[base + args.n_ff + row] = up_sum;
    }
}
kernel void qw3_moe_down_iq4_xs_batch(constant qw3_moe_batch_args &args,
                                      device const uchar *weights,
                                      device const float *scratch,
                                      device float *out,
                                      constant int *ids,
                                      constant float *router_weights,
                                      threadgroup float *sh,
                                      uint group [[threadgroup_position_in_grid]],
                                      ushort tid [[thread_index_in_threadgroup]],
                                      ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                      ushort lane [[thread_index_in_simdgroup]],
                                      ushort nt [[threads_per_threadgroup]]) {
    uint slot = group / args.n_embd;
    uint row = group - slot * args.n_embd;
    if (row >= args.n_embd || slot >= args.n_active) return;
    uint expert = uint(ids[slot]);
    device const uchar *wr = weights + uint64_t(expert) * uint64_t(args.down_expert_bytes) + uint64_t(row) * uint64_t(args.down_row_bytes);
    device const float *x = scratch + args.hidden_base + slot * args.n_ff;
    float sum = 0.0f;
    uint n_blocks = args.n_ff / 256u;
    for (uint b = tid; b < n_blocks; b += nt) {
        device const uchar *blk = wr + uint64_t(b) * 136ull;
        half d = *((device const half *)blk);
        ushort scales_h = *((device const ushort *)(blk + 2));
        device const uchar *scales_l = blk + 4;
        device const uchar *qs = scales_l + 4;
        device const float *xx = x + uint64_t(b) * 256ull;
        for (uint ib = 0; ib < 8u; ib++) {
            uint ls = ((uint(scales_l[ib / 2u]) >> (4u * (ib & 1u))) & 15u) | (((uint(scales_h) >> (2u * ib)) & 3u) << 4u);
            float dl = float(d) * float(int(ls) - 32);
            device const uchar *q = qs + ib * 16u;
            device const float *xg = xx + ib * 32u;
            for (uint j = 0; j < 16u; j++) { uchar v = q[j]; sum += dl * qw3_iq4nl_val(uint(v) & 15u) * xg[j]; sum += dl * qw3_iq4nl_val(uint(v) >> 4u) * xg[j + 16u]; }
        }
    }
    sum = simd_sum(sum); if (lane == 0) sh[simd_idx] = sum; threadgroup_barrier(mem_flags::mem_threadgroup); uint nsg = (uint(nt) + 31u) / 32u; sum = lane < nsg ? sh[lane] : 0.0f; sum = simd_sum(sum);
    if (tid == 0) out[args.down_base + slot * args.n_embd + row] = sum * router_weights[slot];
}
kernel void qw3_moe_iq3_s_swiglu_batch_fast(constant qw3_moe_batch_args &args,
                                           device const uchar *gate_weights,
                                           device const uchar *up_weights,
                                           device const float *x,
                                           device float *scratch,
                                           device const uchar *kgrid,
                                           constant int *ids,
                                           threadgroup float *sh,
                                           uint group [[threadgroup_position_in_grid]],
                                           ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                           ushort lane [[thread_index_in_simdgroup]]) {
    (void)sh;
    const uint nr0 = 4u;
    const uint nsg = 2u;
    uint groups_per_slot = (args.n_ff + 7u) / 8u;
    uint slot = group / groups_per_slot;
    uint row_group = group - slot * groups_per_slot;
    if (slot >= args.n_active) return;
    uint first_row = (row_group * nsg + uint(simd_idx)) * nr0;
    uint expert = uint(ids[slot]);
    uint64_t expert_off = uint64_t(expert) * uint64_t(args.iq3_expert_bytes);
    float gate_sum0 = 0.0f, gate_sum1 = 0.0f, gate_sum2 = 0.0f, gate_sum3 = 0.0f;
    float up_sum0 = 0.0f, up_sum1 = 0.0f, up_sum2 = 0.0f, up_sum3 = 0.0f;
    uint nb32 = (args.n_in / 256u) * 8u;
    device const uchar4 *kgrid4 = (device const uchar4 *)kgrid;
    for (uint ib32 = uint(lane); ib32 < nb32; ib32 += 32u) {
        uint ibl = ib32 >> 3u;
        uint ib = ib32 & 7u;
        device const float4 *x4 = (device const float4 *)(x + uint64_t(ib32) * 32ull);
        const float4 xv[8] = { x4[0], x4[1], x4[2], x4[3], x4[4], x4[5], x4[6], x4[7] };
        uint64_t boff = uint64_t(ibl) * 110ull;
        uint row = first_row;
        if (row < args.n_ff) {
            uint64_t off = expert_off + uint64_t(row) * uint64_t(args.iq3_row_bytes) + boff;
            float2 pair_sum = qw3_iq3s_dot32_pair_x4(gate_weights + off, up_weights + off, xv, kgrid4, ib);
            gate_sum0 += pair_sum.x; up_sum0 += pair_sum.y;
        }
        row = first_row + 1u;
        if (row < args.n_ff) {
            uint64_t off = expert_off + uint64_t(row) * uint64_t(args.iq3_row_bytes) + boff;
            float2 pair_sum = qw3_iq3s_dot32_pair_x4(gate_weights + off, up_weights + off, xv, kgrid4, ib);
            gate_sum1 += pair_sum.x; up_sum1 += pair_sum.y;
        }
        row = first_row + 2u;
        if (row < args.n_ff) {
            uint64_t off = expert_off + uint64_t(row) * uint64_t(args.iq3_row_bytes) + boff;
            float2 pair_sum = qw3_iq3s_dot32_pair_x4(gate_weights + off, up_weights + off, xv, kgrid4, ib);
            gate_sum2 += pair_sum.x; up_sum2 += pair_sum.y;
        }
        row = first_row + 3u;
        if (row < args.n_ff) {
            uint64_t off = expert_off + uint64_t(row) * uint64_t(args.iq3_row_bytes) + boff;
            float2 pair_sum = qw3_iq3s_dot32_pair_x4(gate_weights + off, up_weights + off, xv, kgrid4, ib);
            gate_sum3 += pair_sum.x; up_sum3 += pair_sum.y;
        }
    }
    gate_sum0 = simd_sum(gate_sum0); up_sum0 = simd_sum(up_sum0);
    gate_sum1 = simd_sum(gate_sum1); up_sum1 = simd_sum(up_sum1);
    gate_sum2 = simd_sum(gate_sum2); up_sum2 = simd_sum(up_sum2);
    gate_sum3 = simd_sum(gate_sum3); up_sum3 = simd_sum(up_sum3);
    if (lane == 0) {
        uint base = args.hidden_base + slot * args.n_ff;
        uint row = first_row;
        if (row < args.n_ff) scratch[base + row] = (gate_sum0 / (1.0f + exp(-gate_sum0))) * up_sum0;
        row = first_row + 1u;
        if (row < args.n_ff) scratch[base + row] = (gate_sum1 / (1.0f + exp(-gate_sum1))) * up_sum1;
        row = first_row + 2u;
        if (row < args.n_ff) scratch[base + row] = (gate_sum2 / (1.0f + exp(-gate_sum2))) * up_sum2;
        row = first_row + 3u;
        if (row < args.n_ff) scratch[base + row] = (gate_sum3 / (1.0f + exp(-gate_sum3))) * up_sum3;
    }
}
kernel void qw3_moe_down_iq4_xs_batch_fast(constant qw3_moe_batch_args &args,
                                          device const uchar *weights,
                                          device const float *scratch,
                                          device float *out,
                                          constant int *ids,
                                          constant float *router_weights,
                                          threadgroup float *sh,
                                          uint group [[threadgroup_position_in_grid]],
                                          ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                          ushort lane [[thread_index_in_simdgroup]]) {
    (void)sh;
    const uint nr0 = 2u;
    const uint nsg = 2u;
    uint groups_per_slot = (args.n_embd + 3u) / 4u;
    uint slot = group / groups_per_slot;
    uint row_group = group - slot * groups_per_slot;
    if (slot >= args.n_active) return;
    uint first_row = (row_group * nsg + uint(simd_idx)) * nr0;
    uint expert = uint(ids[slot]);
    uint64_t expert_off = uint64_t(expert) * uint64_t(args.down_expert_bytes);
    device const float *x = scratch + args.hidden_base + slot * args.n_ff;
    uint ix = uint(lane) >> 4u;
    uint it = uint(lane) & 15u;
    uint ib = it >> 1u;
    uint il = it & 1u;
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    uint n_blocks = args.n_ff / 256u;
    for (uint b = ix; b < n_blocks; b += 2u) {
        device const float *xg = x + uint64_t(b) * 256ull + uint64_t(ib) * 32ull + uint64_t(il) * 8ull;
        uint row = first_row;
        if (row < args.n_embd) {
            device const uchar *blk = weights + expert_off + uint64_t(row) * uint64_t(args.down_row_bytes) + uint64_t(b) * 136ull;
            half d = *((device const half *)blk);
            ushort scales_h = *((device const ushort *)(blk + 2));
            device const uchar *scales_l = blk + 4;
            device const uchar *qs = scales_l + 4 + ib * 16u + il * 8u;
            uint ls = ((uint(scales_l[ib / 2u]) >> (4u * (ib & 1u))) & 15u) | (((uint(scales_h) >> (2u * ib)) & 3u) << 4u);
            float dl = float(d) * float(int(ls) - 32);
            float acc = 0.0f;
            for (uint j = 0; j < 8u; j++) { uchar v = qs[j]; acc += qw3_iq4nl_val(uint(v) & 15u) * xg[j]; acc += qw3_iq4nl_val(uint(v) >> 4u) * xg[j + 16u]; }
            sum0 += dl * acc;
        }
        row = first_row + 1u;
        if (row < args.n_embd) {
            device const uchar *blk = weights + expert_off + uint64_t(row) * uint64_t(args.down_row_bytes) + uint64_t(b) * 136ull;
            half d = *((device const half *)blk);
            ushort scales_h = *((device const ushort *)(blk + 2));
            device const uchar *scales_l = blk + 4;
            device const uchar *qs = scales_l + 4 + ib * 16u + il * 8u;
            uint ls = ((uint(scales_l[ib / 2u]) >> (4u * (ib & 1u))) & 15u) | (((uint(scales_h) >> (2u * ib)) & 3u) << 4u);
            float dl = float(d) * float(int(ls) - 32);
            float acc = 0.0f;
            for (uint j = 0; j < 8u; j++) { uchar v = qs[j]; acc += qw3_iq4nl_val(uint(v) & 15u) * xg[j]; acc += qw3_iq4nl_val(uint(v) >> 4u) * xg[j + 16u]; }
            sum1 += dl * acc;
        }
    }
    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    float scale = router_weights[slot];
    if (lane == 0) {
        uint base = args.down_base + slot * args.n_embd;
        uint row = first_row;
        if (row < args.n_embd) out[base + row] = sum0 * scale;
        row = first_row + 1u;
        if (row < args.n_embd) out[base + row] = sum1 * scale;
    }
}
kernel void qw3_moe_down_iq4_xs_pair_fast(constant qw3_moe_batch_args &args,
                                         device const uchar *weights,
                                         device const float *scratch,
                                         device float *out,
                                         constant int *ids,
                                         constant float *router_weights,
                                         threadgroup float *sh,
                                         uint group [[threadgroup_position_in_grid]],
                                         ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                         ushort lane [[thread_index_in_simdgroup]]) {
    if (lane < 16u) sh[lane] = qw3_iq4nl_val(uint(lane));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint nr0 = 2u;
    const uint nsg = 2u;
    uint groups_per_pair = (args.n_embd + 3u) / 4u;
    uint pair = group / groups_per_pair;
    uint row_group = group - pair * groups_per_pair;
    uint slot0 = pair * 2u;
    uint slot1 = slot0 + 1u;
    if (slot0 >= args.n_active) return;
    uint first_row = (row_group * nsg + uint(simd_idx)) * nr0;
    uint expert0 = uint(ids[slot0]);
    uint expert1 = slot1 < args.n_active ? uint(ids[slot1]) : expert0;
    uint64_t expert_off0 = uint64_t(expert0) * uint64_t(args.down_expert_bytes);
    uint64_t expert_off1 = uint64_t(expert1) * uint64_t(args.down_expert_bytes);
    device const float *x0 = scratch + args.hidden_base + slot0 * args.n_ff;
    device const float *x1 = scratch + args.hidden_base + (slot1 < args.n_active ? slot1 : slot0) * args.n_ff;
    uint ix = uint(lane) >> 4u;
    uint it = uint(lane) & 15u;
    uint ib = it >> 1u;
    uint il = it & 1u;
    float sum00 = 0.0f, sum01 = 0.0f, sum10 = 0.0f, sum11 = 0.0f;
    uint n_blocks = args.n_ff / 256u;
    for (uint b = ix; b < n_blocks; b += 2u) {
        device const float *xg0 = x0 + uint64_t(b) * 256ull + uint64_t(ib) * 32ull + uint64_t(il) * 8ull;
        device const float *xg1 = x1 + uint64_t(b) * 256ull + uint64_t(ib) * 32ull + uint64_t(il) * 8ull;
        uint row = first_row;
        if (row < args.n_embd) {
            device const uchar *ba = weights + expert_off0 + uint64_t(row) * uint64_t(args.down_row_bytes) + uint64_t(b) * 136ull;
            device const uchar *bb = weights + expert_off1 + uint64_t(row) * uint64_t(args.down_row_bytes) + uint64_t(b) * 136ull;
            half da = *((device const half *)ba); half db = *((device const half *)bb);
            ushort sha = *((device const ushort *)(ba + 2)); ushort shb = *((device const ushort *)(bb + 2));
            device const uchar *sla = ba + 4; device const uchar *slb = bb + 4;
            device const uchar *qsa = sla + 4 + ib * 16u + il * 8u; device const uchar *qsb = slb + 4 + ib * 16u + il * 8u;
            uint lsa = ((uint(sla[ib / 2u]) >> (4u * (ib & 1u))) & 15u) | (((uint(sha) >> (2u * ib)) & 3u) << 4u);
            uint lsb = ((uint(slb[ib / 2u]) >> (4u * (ib & 1u))) & 15u) | (((uint(shb) >> (2u * ib)) & 3u) << 4u);
            float aca = 0.0f, acb = 0.0f;
            for (uint j = 0; j < 8u; j++) { uchar va = qsa[j]; uchar vb = qsb[j]; aca += sh[uint(va) & 15u] * xg0[j] + sh[uint(va) >> 4u] * xg0[j + 16u]; acb += sh[uint(vb) & 15u] * xg1[j] + sh[uint(vb) >> 4u] * xg1[j + 16u]; }
            sum00 += float(da) * float(int(lsa) - 32) * aca; sum10 += float(db) * float(int(lsb) - 32) * acb;
        }
        row = first_row + 1u;
        if (row < args.n_embd) {
            device const uchar *ba = weights + expert_off0 + uint64_t(row) * uint64_t(args.down_row_bytes) + uint64_t(b) * 136ull;
            device const uchar *bb = weights + expert_off1 + uint64_t(row) * uint64_t(args.down_row_bytes) + uint64_t(b) * 136ull;
            half da = *((device const half *)ba); half db = *((device const half *)bb);
            ushort sha = *((device const ushort *)(ba + 2)); ushort shb = *((device const ushort *)(bb + 2));
            device const uchar *sla = ba + 4; device const uchar *slb = bb + 4;
            device const uchar *qsa = sla + 4 + ib * 16u + il * 8u; device const uchar *qsb = slb + 4 + ib * 16u + il * 8u;
            uint lsa = ((uint(sla[ib / 2u]) >> (4u * (ib & 1u))) & 15u) | (((uint(sha) >> (2u * ib)) & 3u) << 4u);
            uint lsb = ((uint(slb[ib / 2u]) >> (4u * (ib & 1u))) & 15u) | (((uint(shb) >> (2u * ib)) & 3u) << 4u);
            float aca = 0.0f, acb = 0.0f;
            for (uint j = 0; j < 8u; j++) { uchar va = qsa[j]; uchar vb = qsb[j]; aca += sh[uint(va) & 15u] * xg0[j] + sh[uint(va) >> 4u] * xg0[j + 16u]; acb += sh[uint(vb) & 15u] * xg1[j] + sh[uint(vb) >> 4u] * xg1[j + 16u]; }
            sum01 += float(da) * float(int(lsa) - 32) * aca; sum11 += float(db) * float(int(lsb) - 32) * acb;
        }
    }
    sum00 = simd_sum(sum00); sum01 = simd_sum(sum01);
    sum10 = simd_sum(sum10); sum11 = simd_sum(sum11);
    if (lane == 0) {
        float scale0 = router_weights[slot0];
        float scale1 = slot1 < args.n_active ? router_weights[slot1] : 0.0f;
        uint base = args.down_base + pair * args.n_embd;
        uint row = first_row;
        if (row < args.n_embd) out[base + row] = sum00 * scale0 + sum10 * scale1;
        row = first_row + 1u;
        if (row < args.n_embd) out[base + row] = sum01 * scale0 + sum11 * scale1;
    }
}
kernel void qw3_moe_down_iq4_xs_batch_reduce_fast(constant qw3_moe_batch_args &args,
                                                 device const uchar *weights,
                                                 device const float *scratch,
                                                 device float *x0,
                                                 constant int *ids,
                                                 constant float *router_weights,
                                                 threadgroup float *sh,
                                                 uint group [[threadgroup_position_in_grid]],
                                                 ushort tid [[thread_index_in_threadgroup]],
                                                 ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                                 ushort lane [[thread_index_in_simdgroup]]) {
    uint slot = uint(simd_idx);
    uint row0 = group * 2u;
    uint row1 = row0 + 1u;
    bool active = slot < args.n_active;
    uint expert = active ? uint(ids[slot]) : 0u;
    uint64_t expert_off = uint64_t(expert) * uint64_t(args.down_expert_bytes);
    device const float *x = scratch + args.hidden_base + slot * args.n_ff;
    uint ix = uint(lane) >> 4u;
    uint it = uint(lane) & 15u;
    uint ib = it >> 1u;
    uint il = it & 1u;
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    uint n_blocks = args.n_ff / 256u;
    if (active) {
        for (uint b = ix; b < n_blocks; b += 2u) {
            device const float *xg = x + uint64_t(b) * 256ull + uint64_t(ib) * 32ull + uint64_t(il) * 8ull;
            if (row0 < args.n_embd) {
                device const uchar *blk = weights + expert_off + uint64_t(row0) * uint64_t(args.down_row_bytes) + uint64_t(b) * 136ull;
                half d = *((device const half *)blk);
                ushort scales_h = *((device const ushort *)(blk + 2));
                device const uchar *scales_l = blk + 4;
                device const uchar *qs = scales_l + 4 + ib * 16u + il * 8u;
                uint ls = ((uint(scales_l[ib / 2u]) >> (4u * (ib & 1u))) & 15u) | (((uint(scales_h) >> (2u * ib)) & 3u) << 4u);
                float dl = float(d) * float(int(ls) - 32);
                float acc = 0.0f;
                for (uint j = 0; j < 8u; j++) { uchar v = qs[j]; acc += qw3_iq4nl_val(uint(v) & 15u) * xg[j]; acc += qw3_iq4nl_val(uint(v) >> 4u) * xg[j + 16u]; }
                sum0 += dl * acc;
            }
            if (row1 < args.n_embd) {
                device const uchar *blk = weights + expert_off + uint64_t(row1) * uint64_t(args.down_row_bytes) + uint64_t(b) * 136ull;
                half d = *((device const half *)blk);
                ushort scales_h = *((device const ushort *)(blk + 2));
                device const uchar *scales_l = blk + 4;
                device const uchar *qs = scales_l + 4 + ib * 16u + il * 8u;
                uint ls = ((uint(scales_l[ib / 2u]) >> (4u * (ib & 1u))) & 15u) | (((uint(scales_h) >> (2u * ib)) & 3u) << 4u);
                float dl = float(d) * float(int(ls) - 32);
                float acc = 0.0f;
                for (uint j = 0; j < 8u; j++) { uchar v = qs[j]; acc += qw3_iq4nl_val(uint(v) & 15u) * xg[j]; acc += qw3_iq4nl_val(uint(v) >> 4u) * xg[j + 16u]; }
                sum1 += dl * acc;
            }
        }
    }
    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    float scale = active ? router_weights[slot] : 0.0f;
    if (lane == 0) { sh[slot] = sum0 * scale; sh[8u + slot] = sum1 * scale; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total0 = 0.0f;
        float total1 = 0.0f;
        for (uint s = 0; s < args.n_active; s++) { total0 += sh[s]; total1 += sh[8u + s]; }
        if (row0 < args.n_embd) x0[row0] += total0;
        if (row1 < args.n_embd) x0[row1] += total1;
    }
}
kernel void qw3_moe_down_q6_k_batch(constant qw3_moe_batch_args &args,
                                    device const uchar *weights,
                                    device const float *scratch,
                                    device float *out,
                                    constant int *ids,
                                    constant float *router_weights,
                                    threadgroup float *sh,
                                    uint group [[threadgroup_position_in_grid]],
                                    ushort tid [[thread_index_in_threadgroup]],
                                    ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]],
                                    ushort nt [[threads_per_threadgroup]]) {
    uint slot = group / args.n_embd;
    uint row = group - slot * args.n_embd;
    if (row >= args.n_embd || slot >= args.n_active) return;
    uint expert = uint(ids[slot]);
    device const uchar *wr = weights + uint64_t(expert) * uint64_t(args.down_expert_bytes) + uint64_t(row) * uint64_t(args.down_row_bytes);
    device const float *x = scratch + args.hidden_base + slot * args.n_ff;
    float sum = 0.0f;
    uint n_blocks = args.n_ff / 256u;
    for (uint b = tid; b < n_blocks; b += nt) {
        device const uchar *blk = wr + uint64_t(b) * 210ull;
        device const uchar *ql = blk; device const uchar *qh = ql + 128u; device const uchar *scb = qh + 64u; device const char *sc = (device const char *)scb;
        ushort dbits = ushort(scb[16u]) | (ushort(scb[17u]) << 8u); float d = qw3_f16_to_f32(dbits); device const float *xx = x + uint64_t(b) * 256ull;
        for (uint n = 0; n < 256u; n += 128u) {
            for (uint l = 0; l < 32u; l++) {
                uint is = l / 16u;
                int q1 = int((uint(ql[l +  0u]) & 15u) | (((uint(qh[l]) >> 0u) & 3u) << 4u)) - 32;
                int q2 = int((uint(ql[l + 32u]) & 15u) | (((uint(qh[l]) >> 2u) & 3u) << 4u)) - 32;
                int q3 = int((uint(ql[l +  0u]) >> 4u) | (((uint(qh[l]) >> 4u) & 3u) << 4u)) - 32;
                int q4 = int((uint(ql[l + 32u]) >> 4u) | (((uint(qh[l]) >> 6u) & 3u) << 4u)) - 32;
                sum += d * float(sc[is + 0u]) * float(q1) * xx[n + l +  0u]; sum += d * float(sc[is + 2u]) * float(q2) * xx[n + l + 32u]; sum += d * float(sc[is + 4u]) * float(q3) * xx[n + l + 64u]; sum += d * float(sc[is + 6u]) * float(q4) * xx[n + l + 96u];
            }
            ql += 64u; qh += 32u; sc += 8u;
        }
    }
    sum = simd_sum(sum); if (lane == 0) sh[simd_idx] = sum; threadgroup_barrier(mem_flags::mem_threadgroup); uint nsg = (uint(nt) + 31u) / 32u; sum = lane < nsg ? sh[lane] : 0.0f; sum = simd_sum(sum);
    if (tid == 0) out[args.down_base + slot * args.n_embd + row] = sum * router_weights[slot];
}
kernel void qw3_moe_down_q6_k_batch_fast(constant qw3_moe_batch_args &args,
                                        device const uchar *weights,
                                        device const float *scratch,
                                        device float *out,
                                        constant int *ids,
                                        constant float *router_weights,
                                        threadgroup float *sh,
                                        uint group [[threadgroup_position_in_grid]],
                                        ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                        ushort lane [[thread_index_in_simdgroup]]) {
    (void)sh;
    const uint nr0 = 2u;
    const uint nsg = 2u;
    uint groups_per_slot = (args.n_embd + 3u) / 4u;
    uint slot = group / groups_per_slot;
    uint row_group = group - slot * groups_per_slot;
    if (slot >= args.n_active) return;
    uint first_row = (row_group * nsg + uint(simd_idx)) * nr0;
    uint expert = uint(ids[slot]);
    uint64_t expert_off = uint64_t(expert) * uint64_t(args.down_expert_bytes);
    device const float *x = scratch + args.hidden_base + slot * args.n_ff;
    uint tid = uint(lane) >> 1u;
    uint ix = uint(lane) & 1u;
    uint ip = tid >> 3u;
    uint il = tid & 7u;
    uint l0 = 4u * il;
    uint is = 8u * ip + l0 / 16u;
    uint y_offset = 128u * ip + l0;
    uint q_offset_l = 64u * ip + l0;
    uint q_offset_h = 32u * ip + l0;
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    uint n_blocks = args.n_ff / 256u;
    for (uint b = ix; b < n_blocks; b += 2u) {
        device const float *yy = x + uint64_t(b) * 256ull + y_offset;
        uint row = first_row;
        if (row < args.n_embd) {
            device const uchar *blk = weights + expert_off + uint64_t(row) * uint64_t(args.down_row_bytes) + uint64_t(b) * 210ull;
            device const uchar *q1 = blk + q_offset_l;
            device const uchar *q2 = q1 + 32u;
            device const uchar *qh = blk + 128u + q_offset_h;
            device const char *sc = (device const char *)(blk + 192u + is);
            ushort dbits = ushort(blk[208u]) | (ushort(blk[209u]) << 8u);
            float d = qw3_f16_to_f32(dbits);
            float acc = 0.0f;
            for (uint l = 0; l < 4u; l++) {
                int qv1 = int((uint(q1[l]) & 15u) | (((uint(qh[l]) >> 0u) & 3u) << 4u)) - 32;
                int qv2 = int((uint(q2[l]) & 15u) | (((uint(qh[l]) >> 2u) & 3u) << 4u)) - 32;
                int qv3 = int((uint(q1[l]) >> 4u) | (((uint(qh[l]) >> 4u) & 3u) << 4u)) - 32;
                int qv4 = int((uint(q2[l]) >> 4u) | (((uint(qh[l]) >> 6u) & 3u) << 4u)) - 32;
                acc += float(sc[0]) * float(qv1) * yy[l + 0u];
                acc += float(sc[2]) * float(qv2) * yy[l + 32u];
                acc += float(sc[4]) * float(qv3) * yy[l + 64u];
                acc += float(sc[6]) * float(qv4) * yy[l + 96u];
            }
            sum0 += d * acc;
        }
        row = first_row + 1u;
        if (row < args.n_embd) {
            device const uchar *blk = weights + expert_off + uint64_t(row) * uint64_t(args.down_row_bytes) + uint64_t(b) * 210ull;
            device const uchar *q1 = blk + q_offset_l;
            device const uchar *q2 = q1 + 32u;
            device const uchar *qh = blk + 128u + q_offset_h;
            device const char *sc = (device const char *)(blk + 192u + is);
            ushort dbits = ushort(blk[208u]) | (ushort(blk[209u]) << 8u);
            float d = qw3_f16_to_f32(dbits);
            float acc = 0.0f;
            for (uint l = 0; l < 4u; l++) {
                int qv1 = int((uint(q1[l]) & 15u) | (((uint(qh[l]) >> 0u) & 3u) << 4u)) - 32;
                int qv2 = int((uint(q2[l]) & 15u) | (((uint(qh[l]) >> 2u) & 3u) << 4u)) - 32;
                int qv3 = int((uint(q1[l]) >> 4u) | (((uint(qh[l]) >> 4u) & 3u) << 4u)) - 32;
                int qv4 = int((uint(q2[l]) >> 4u) | (((uint(qh[l]) >> 6u) & 3u) << 4u)) - 32;
                acc += float(sc[0]) * float(qv1) * yy[l + 0u];
                acc += float(sc[2]) * float(qv2) * yy[l + 32u];
                acc += float(sc[4]) * float(qv3) * yy[l + 64u];
                acc += float(sc[6]) * float(qv4) * yy[l + 96u];
            }
            sum1 += d * acc;
        }
    }
    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    float scale = router_weights[slot];
    if (lane == 0) {
        uint base = args.down_base + slot * args.n_embd;
        uint row = first_row;
        if (row < args.n_embd) out[base + row] = sum0 * scale;
        row = first_row + 1u;
        if (row < args.n_embd) out[base + row] = sum1 * scale;
    }
}
kernel void qw3_moe_reduce_batch(constant qw3_moe_batch_args &args,
                                  device const float *scratch,
                                  device float *x0,
                                  uint gid [[thread_position_in_grid]]) {
    uint n4 = args.n_embd / 4u;
    if (gid >= n4) return;
    float4 sum = float4(0.0f);
    for (uint slot = 0; slot < args.n_active; slot++) {
        device const float4 *src4 = (device const float4 *)(scratch + args.down_base + slot * args.n_embd);
        sum += src4[gid];
    }
    device float4 *x04 = (device float4 *)x0;
    x04[gid] += sum;
}
struct qw3_moe_prefill_batch_args { uint n_in; uint n_ff; uint n_embd; uint n_tokens; uint n_active; uint iq3_row_bytes; uint iq3_expert_bytes; uint down_row_bytes; uint down_expert_bytes; uint stride; uint hidden_offset; uint compact_blocks; uint mid_preweighted; };
kernel void qw3_moe_iq3_s_swiglu_prefill_batch_fast(constant qw3_moe_prefill_batch_args &args,
                                                   device const uchar *gate_weights,
                                                   device const uchar *up_weights,
                                                   device const float *x1,
                                                   device float *scratch,
                                                   device const uchar *kgrid,
                                                   constant int *ids,
                                                   threadgroup float *sh,
                                                   uint group [[threadgroup_position_in_grid]],
                                                   ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                                   ushort lane [[thread_index_in_simdgroup]]) {
    (void)sh;
    const uint nr0 = 4u;
    const uint nsg = 2u;
    uint groups_per_pair = (args.n_ff + 7u) / 8u;
    uint pair = group / groups_per_pair;
    uint row_group = group - pair * groups_per_pair;
    uint token = pair / args.n_active;
    uint slot = pair - token * args.n_active;
    if (token >= args.n_tokens || slot >= args.n_active) return;
    uint first_row = (row_group * nsg + uint(simd_idx)) * nr0;
    uint expert = uint(ids[pair]);
    uint64_t expert_off = uint64_t(expert) * uint64_t(args.iq3_expert_bytes);
    device const float *x = x1 + uint64_t(token) * uint64_t(args.n_in);
    float gate_sum0 = 0.0f, gate_sum1 = 0.0f, gate_sum2 = 0.0f, gate_sum3 = 0.0f;
    float up_sum0 = 0.0f, up_sum1 = 0.0f, up_sum2 = 0.0f, up_sum3 = 0.0f;
    uint nb32 = (args.n_in / 256u) * 8u;
    device const uchar4 *kgrid4 = (device const uchar4 *)kgrid;
    for (uint ib32 = uint(lane); ib32 < nb32; ib32 += 32u) {
        uint ibl = ib32 >> 3u;
        uint ib = ib32 & 7u;
        device const float4 *x4 = (device const float4 *)(x + uint64_t(ib32) * 32ull);
        const float4 xv[8] = { x4[0], x4[1], x4[2], x4[3], x4[4], x4[5], x4[6], x4[7] };
        uint64_t boff = uint64_t(ibl) * 110ull;
        uint row = first_row;
        if (row < args.n_ff) {
            uint64_t off = expert_off + uint64_t(row) * uint64_t(args.iq3_row_bytes) + boff;
            float2 pair_sum = qw3_iq3s_dot32_pair_x4(gate_weights + off, up_weights + off, xv, kgrid4, ib);
            gate_sum0 += pair_sum.x; up_sum0 += pair_sum.y;
        }
        row = first_row + 1u;
        if (row < args.n_ff) {
            uint64_t off = expert_off + uint64_t(row) * uint64_t(args.iq3_row_bytes) + boff;
            float2 pair_sum = qw3_iq3s_dot32_pair_x4(gate_weights + off, up_weights + off, xv, kgrid4, ib);
            gate_sum1 += pair_sum.x; up_sum1 += pair_sum.y;
        }
        row = first_row + 2u;
        if (row < args.n_ff) {
            uint64_t off = expert_off + uint64_t(row) * uint64_t(args.iq3_row_bytes) + boff;
            float2 pair_sum = qw3_iq3s_dot32_pair_x4(gate_weights + off, up_weights + off, xv, kgrid4, ib);
            gate_sum2 += pair_sum.x; up_sum2 += pair_sum.y;
        }
        row = first_row + 3u;
        if (row < args.n_ff) {
            uint64_t off = expert_off + uint64_t(row) * uint64_t(args.iq3_row_bytes) + boff;
            float2 pair_sum = qw3_iq3s_dot32_pair_x4(gate_weights + off, up_weights + off, xv, kgrid4, ib);
            gate_sum3 += pair_sum.x; up_sum3 += pair_sum.y;
        }
    }
    gate_sum0 = simd_sum(gate_sum0); up_sum0 = simd_sum(up_sum0);
    gate_sum1 = simd_sum(gate_sum1); up_sum1 = simd_sum(up_sum1);
    gate_sum2 = simd_sum(gate_sum2); up_sum2 = simd_sum(up_sum2);
    gate_sum3 = simd_sum(gate_sum3); up_sum3 = simd_sum(up_sum3);
    if (lane == 0) {
        uint base = token * args.stride + args.hidden_offset + slot * args.n_ff;
        uint row = first_row;
        if (row < args.n_ff) scratch[base + row] = (gate_sum0 / (1.0f + exp(-gate_sum0))) * up_sum0;
        row = first_row + 1u;
        if (row < args.n_ff) scratch[base + row] = (gate_sum1 / (1.0f + exp(-gate_sum1))) * up_sum1;
        row = first_row + 2u;
        if (row < args.n_ff) scratch[base + row] = (gate_sum2 / (1.0f + exp(-gate_sum2))) * up_sum2;
        row = first_row + 3u;
        if (row < args.n_ff) scratch[base + row] = (gate_sum3 / (1.0f + exp(-gate_sum3))) * up_sum3;
    }
}
kernel void qw3_moe_down_iq4_xs_prefill_batch_reduce_fast(constant qw3_moe_prefill_batch_args &args,
                                                         device const uchar *weights,
                                                         device const float *scratch,
                                                         device float *x0,
                                                         constant int *ids,
                                                         constant float *router_weights,
                                                         threadgroup float *sh,
                                                         uint group [[threadgroup_position_in_grid]],
                                                         ushort tid [[thread_index_in_threadgroup]],
                                                         ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                                         ushort lane [[thread_index_in_simdgroup]]) {
    uint row_pair_count = (args.n_embd + 1u) / 2u;
    uint token = group / row_pair_count;
    uint row0 = (group - token * row_pair_count) * 2u;
    uint row1 = row0 + 1u;
    uint slot = uint(simd_idx);
    bool active = token < args.n_tokens && slot < args.n_active;
    uint pair = token * args.n_active + slot;
    uint expert = active ? uint(ids[pair]) : 0u;
    uint64_t expert_off = uint64_t(expert) * uint64_t(args.down_expert_bytes);
    device const float *x = scratch + uint64_t(token) * uint64_t(args.stride) + uint64_t(args.hidden_offset) + uint64_t(slot) * uint64_t(args.n_ff);
    uint ix = uint(lane) >> 4u;
    uint it = uint(lane) & 15u;
    uint ib = it >> 1u;
    uint il = it & 1u;
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    uint n_blocks = args.n_ff / 256u;
    if (active) {
        for (uint b = ix; b < n_blocks; b += 2u) {
            device const float *xg = x + uint64_t(b) * 256ull + uint64_t(ib) * 32ull + uint64_t(il) * 8ull;
            if (row0 < args.n_embd) {
                device const uchar *blk = weights + expert_off + uint64_t(row0) * uint64_t(args.down_row_bytes) + uint64_t(b) * 136ull;
                half d = *((device const half *)blk);
                ushort scales_h = *((device const ushort *)(blk + 2));
                device const uchar *scales_l = blk + 4;
                device const uchar *qs = scales_l + 4 + ib * 16u + il * 8u;
                uint ls = ((uint(scales_l[ib / 2u]) >> (4u * (ib & 1u))) & 15u) | (((uint(scales_h) >> (2u * ib)) & 3u) << 4u);
                float dl = float(d) * float(int(ls) - 32);
                float acc = 0.0f;
                for (uint j = 0; j < 8u; j++) { uchar v = qs[j]; acc += qw3_iq4nl_val(uint(v) & 15u) * xg[j]; acc += qw3_iq4nl_val(uint(v) >> 4u) * xg[j + 16u]; }
                sum0 += dl * acc;
            }
            if (row1 < args.n_embd) {
                device const uchar *blk = weights + expert_off + uint64_t(row1) * uint64_t(args.down_row_bytes) + uint64_t(b) * 136ull;
                half d = *((device const half *)blk);
                ushort scales_h = *((device const ushort *)(blk + 2));
                device const uchar *scales_l = blk + 4;
                device const uchar *qs = scales_l + 4 + ib * 16u + il * 8u;
                uint ls = ((uint(scales_l[ib / 2u]) >> (4u * (ib & 1u))) & 15u) | (((uint(scales_h) >> (2u * ib)) & 3u) << 4u);
                float dl = float(d) * float(int(ls) - 32);
                float acc = 0.0f;
                for (uint j = 0; j < 8u; j++) { uchar v = qs[j]; acc += qw3_iq4nl_val(uint(v) & 15u) * xg[j]; acc += qw3_iq4nl_val(uint(v) >> 4u) * xg[j + 16u]; }
                sum1 += dl * acc;
            }
        }
    }
    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    float scale = active ? router_weights[pair] : 0.0f;
    if (lane == 0) { sh[slot] = sum0 * scale; sh[8u + slot] = sum1 * scale; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0 && token < args.n_tokens) {
        float total0 = 0.0f;
        float total1 = 0.0f;
        for (uint s = 0; s < args.n_active; s++) { total0 += sh[s]; total1 += sh[8u + s]; }
        device float *row = x0 + uint64_t(token) * uint64_t(args.n_embd);
        if (row0 < args.n_embd) row[row0] += total0;
        if (row1 < args.n_embd) row[row1] += total1;
    }
}


kernel void qw3_moe_down_q6_k_prefill_batch_reduce_fast(constant qw3_moe_prefill_batch_args &args,
                                                       device const uchar *weights,
                                                       device const float *scratch,
                                                       device float *x0,
                                                       constant int *ids,
                                                       constant float *router_weights,
                                                       threadgroup float *sh,
                                                       uint group [[threadgroup_position_in_grid]],
                                                       ushort tidx [[thread_index_in_threadgroup]],
                                                       ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                                       ushort lane [[thread_index_in_simdgroup]]) {
    uint row_pair_count = (args.n_embd + 1u) / 2u;
    uint token = group / row_pair_count;
    uint row0 = (group - token * row_pair_count) * 2u;
    uint row1 = row0 + 1u;
    uint slot = uint(simd_idx);
    bool active = token < args.n_tokens && slot < args.n_active;
    uint pair = token * args.n_active + slot;
    uint expert = active ? uint(ids[pair]) : 0u;
    uint64_t expert_off = uint64_t(expert) * uint64_t(args.down_expert_bytes);
    device const float *x = scratch + uint64_t(token) * uint64_t(args.stride) + uint64_t(args.hidden_offset) + uint64_t(slot) * uint64_t(args.n_ff);
    uint tid = uint(lane) >> 1u;
    uint ix = uint(lane) & 1u;
    uint ip = tid >> 3u;
    uint il = tid & 7u;
    uint l0 = 4u * il;
    uint is = 8u * ip + l0 / 16u;
    uint y_offset = 128u * ip + l0;
    uint q_offset_l = 64u * ip + l0;
    uint q_offset_h = 32u * ip + l0;
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    uint n_blocks = args.n_ff / 256u;
    if (active) {
        for (uint b = ix; b < n_blocks; b += 2u) {
            device const float *yy = x + uint64_t(b) * 256ull + y_offset;
            if (row0 < args.n_embd) {
                device const uchar *blk = weights + expert_off + uint64_t(row0) * uint64_t(args.down_row_bytes) + uint64_t(b) * 210ull;
                device const uchar *q1 = blk + q_offset_l;
                device const uchar *q2 = q1 + 32u;
                device const uchar *qh = blk + 128u + q_offset_h;
                device const char *sc = (device const char *)(blk + 192u + is);
                ushort dbits = ushort(blk[208u]) | (ushort(blk[209u]) << 8u);
                float d = qw3_f16_to_f32(dbits);
                float acc = 0.0f;
                for (uint l = 0; l < 4u; l++) {
                    int qv1 = int((uint(q1[l]) & 15u) | (((uint(qh[l]) >> 0u) & 3u) << 4u)) - 32;
                    int qv2 = int((uint(q2[l]) & 15u) | (((uint(qh[l]) >> 2u) & 3u) << 4u)) - 32;
                    int qv3 = int((uint(q1[l]) >> 4u) | (((uint(qh[l]) >> 4u) & 3u) << 4u)) - 32;
                    int qv4 = int((uint(q2[l]) >> 4u) | (((uint(qh[l]) >> 6u) & 3u) << 4u)) - 32;
                    acc += float(sc[0]) * float(qv1) * yy[l + 0u];
                    acc += float(sc[2]) * float(qv2) * yy[l + 32u];
                    acc += float(sc[4]) * float(qv3) * yy[l + 64u];
                    acc += float(sc[6]) * float(qv4) * yy[l + 96u];
                }
                sum0 += d * acc;
            }
            if (row1 < args.n_embd) {
                device const uchar *blk = weights + expert_off + uint64_t(row1) * uint64_t(args.down_row_bytes) + uint64_t(b) * 210ull;
                device const uchar *q1 = blk + q_offset_l;
                device const uchar *q2 = q1 + 32u;
                device const uchar *qh = blk + 128u + q_offset_h;
                device const char *sc = (device const char *)(blk + 192u + is);
                ushort dbits = ushort(blk[208u]) | (ushort(blk[209u]) << 8u);
                float d = qw3_f16_to_f32(dbits);
                float acc = 0.0f;
                for (uint l = 0; l < 4u; l++) {
                    int qv1 = int((uint(q1[l]) & 15u) | (((uint(qh[l]) >> 0u) & 3u) << 4u)) - 32;
                    int qv2 = int((uint(q2[l]) & 15u) | (((uint(qh[l]) >> 2u) & 3u) << 4u)) - 32;
                    int qv3 = int((uint(q1[l]) >> 4u) | (((uint(qh[l]) >> 4u) & 3u) << 4u)) - 32;
                    int qv4 = int((uint(q2[l]) >> 4u) | (((uint(qh[l]) >> 6u) & 3u) << 4u)) - 32;
                    acc += float(sc[0]) * float(qv1) * yy[l + 0u];
                    acc += float(sc[2]) * float(qv2) * yy[l + 32u];
                    acc += float(sc[4]) * float(qv3) * yy[l + 64u];
                    acc += float(sc[6]) * float(qv4) * yy[l + 96u];
                }
                sum1 += d * acc;
            }
        }
    }
    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    float scale = active ? router_weights[pair] : 0.0f;
    if (lane == 0) { sh[slot] = sum0 * scale; sh[8u + slot] = sum1 * scale; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tidx == 0 && token < args.n_tokens) {
        float total0 = 0.0f;
        float total1 = 0.0f;
        for (uint s = 0; s < args.n_active; s++) { total0 += sh[s]; total1 += sh[8u + s]; }
        device float *row = x0 + uint64_t(token) * uint64_t(args.n_embd);
        if (row0 < args.n_embd) row[row0] += total0;
        if (row1 < args.n_embd) row[row1] += total1;
    }
}


struct qw3_moe_expert_map_args { uint n_tokens; uint n_active; uint n_expert; uint pair_capacity; uint n_ff; uint n_embd; };
kernel void qw3_moe_topk_expert_map(constant qw3_moe_expert_map_args &args,
                                    device const int *ids,
                                    device uint *counts,
                                    device int *pair_ids,
                                    device atomic_uint *block_count,
                                    device uint *block_ids,
                                    device uint *dispatch_ff,
                                    device uint *dispatch_embd,
                                    uint expert [[thread_position_in_grid]]) {
    if (expert >= args.n_expert) return;
    if (expert == 0u) {
        atomic_store_explicit(block_count, 0u, memory_order_relaxed);
        dispatch_ff[1] = (args.n_ff + 63u) / 64u;
        dispatch_ff[2] = 1u;
        dispatch_embd[1] = (args.n_embd + 63u) / 64u;
        dispatch_embd[2] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_device);
    uint n = 0u;
    for (uint t = 0u; t < args.n_tokens; t++) {
        int found = -1;
        for (uint slot = 0u; slot < args.n_active; slot++) {
            int eid = ids[t * args.n_active + slot];
            if (eid == int(expert)) { found = int(slot); break; }
        }
        if (found >= 0 && n < args.pair_capacity) {
            pair_ids[expert * args.pair_capacity + n] = int(t * args.n_active + uint(found));
            n++;
        }
    }
    counts[expert] = n;
    for (uint r1u = 0u; r1u < n; r1u += 32u) {
        uint dst = atomic_fetch_add_explicit(block_count, 1u, memory_order_relaxed);
        block_ids[dst] = expert | (r1u << 8u);
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (expert == 0u) {
        uint n_blocks = atomic_load_explicit(block_count, memory_order_relaxed);
        dispatch_ff[0] = n_blocks;
        dispatch_embd[0] = n_blocks;
    }
}
kernel void qw3_moe_topk_expert_map_n16(constant qw3_moe_expert_map_args &args,
                                        device const int *ids,
                                        device uint *counts,
                                        device int *pair_ids,
                                        device atomic_uint *block_count,
                                        device uint *block_ids,
                                        device uint *dispatch_ff,
                                        device uint *dispatch_embd,
                                        uint expert [[thread_position_in_grid]]) {
    if (expert >= args.n_expert) return;
    if (expert == 0u) {
        atomic_store_explicit(block_count, 0u, memory_order_relaxed);
        dispatch_ff[1] = (args.n_ff + 63u) / 64u;
        dispatch_ff[2] = 1u;
        dispatch_embd[1] = (args.n_embd + 63u) / 64u;
        dispatch_embd[2] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_device);
    uint n = 0u;
    for (uint t = 0u; t < args.n_tokens; t++) {
        int found = -1;
        for (uint slot = 0u; slot < args.n_active; slot++) {
            int eid = ids[t * args.n_active + slot];
            if (eid == int(expert)) { found = int(slot); break; }
        }
        if (found >= 0 && n < args.pair_capacity) {
            pair_ids[expert * args.pair_capacity + n] = int(t * args.n_active + uint(found));
            n++;
        }
    }
    counts[expert] = n;
    for (uint r1u = 0u; r1u < n; r1u += 16u) {
        uint dst = atomic_fetch_add_explicit(block_count, 1u, memory_order_relaxed);
        block_ids[dst] = expert | (r1u << 8u);
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (expert == 0u) {
        uint n_blocks = atomic_load_explicit(block_count, memory_order_relaxed);
        dispatch_ff[0] = n_blocks;
        dispatch_embd[0] = n_blocks;
    }
}
kernel void qw3_moe_topk_expert_map_n64(constant qw3_moe_expert_map_args &args,
                                        device const int *ids,
                                        device uint *counts,
                                        device int *pair_ids,
                                        device atomic_uint *block_count,
                                        device uint *block_ids,
                                        device uint *dispatch_ff,
                                        device uint *dispatch_embd,
                                        uint expert [[thread_position_in_grid]]) {
    if (expert >= args.n_expert) return;
    if (expert == 0u) {
        atomic_store_explicit(block_count, 0u, memory_order_relaxed);
        dispatch_ff[1] = (args.n_ff + 63u) / 64u;
        dispatch_ff[2] = 1u;
        dispatch_embd[1] = (args.n_embd + 63u) / 64u;
        dispatch_embd[2] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_device);
    uint n = 0u;
    for (uint t = 0u; t < args.n_tokens; t++) {
        int found = -1;
        for (uint slot = 0u; slot < args.n_active; slot++) {
            int eid = ids[t * args.n_active + slot];
            if (eid == int(expert)) { found = int(slot); break; }
        }
        if (found >= 0 && n < args.pair_capacity) {
            pair_ids[expert * args.pair_capacity + n] = int(t * args.n_active + uint(found));
            n++;
        }
    }
    counts[expert] = n;
    for (uint r1u = 0u; r1u < n; r1u += 64u) {
        uint dst = atomic_fetch_add_explicit(block_count, 1u, memory_order_relaxed);
        block_ids[dst] = expert | (r1u << 8u);
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (expert == 0u) {
        uint n_blocks = atomic_load_explicit(block_count, memory_order_relaxed);
        dispatch_ff[0] = n_blocks;
        dispatch_embd[0] = n_blocks;
    }
}
struct qw3_inkling_moe_map_hybrid_args {
    uint n_tokens;
    uint n_active;
    uint n_expert;
    uint pair_capacity;
    uint n_ff_tiles;
    uint n_embd_tiles;
    uint max_blocks_per_bucket;
};
kernel void qw3_inkling_moe_topk_map_hybrid(constant qw3_inkling_moe_map_hybrid_args &args,
                                            device const int *ids,
                                            device uint *counts,
                                            device int *pair_ids,
                                            device atomic_uint *bucket_counts,
                                            device uint *block_ids,
                                            device uint *dispatch_gate,
                                            device uint *dispatch_down,
                                            uint expert [[thread_position_in_grid]]) {
    threadgroup int4 sh_ids[512];
    if (expert < 4u) {
        atomic_store_explicit(bucket_counts + expert, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_device);
    uint n = 0u;
    const int e = int(expert);
    if (args.n_active == 8u) {
        device const int4 *ids4 = (device const int4 *)ids;
        for (uint t0 = 0u; t0 < args.n_tokens; t0 += 256u) {
            const uint chunk = min(256u, args.n_tokens - t0);
            const uint n_vec4 = chunk * 2u;
            for (uint i = expert; i < n_vec4; i += 128u) {
                sh_ids[i] = ids4[t0 * 2u + i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (expert < args.n_expert) {
                for (uint c = 0u; c < chunk; c++) {
                    const int4 v0 = sh_ids[2u * c];
                    const int4 v1 = sh_ids[2u * c + 1u];
                    int found = -1;
                    if (v0.x == e) found = 0;
                    else if (v0.y == e) found = 1;
                    else if (v0.z == e) found = 2;
                    else if (v0.w == e) found = 3;
                    else if (v1.x == e) found = 4;
                    else if (v1.y == e) found = 5;
                    else if (v1.z == e) found = 6;
                    else if (v1.w == e) found = 7;
                    if (found >= 0 && n < args.pair_capacity) {
                        pair_ids[expert * args.pair_capacity + n] = int((t0 + c) * 8u + uint(found));
                        n++;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else if (expert < args.n_expert) {
        for (uint t = 0u; t < args.n_tokens; t++) {
            int found = -1;
            for (uint slot = 0u; slot < args.n_active; slot++) {
                if (ids[t * args.n_active + slot] == e) { found = int(slot); break; }
            }
            if (found >= 0 && n < args.pair_capacity) {
                pair_ids[expert * args.pair_capacity + n] = int(t * args.n_active + uint(found));
                n++;
            }
        }
    }
    threadgroup uint sg_tot[4];
    const uint n_valid = (expert < args.n_expert) ? n : 0u;
    const uint sg_scan = simd_prefix_exclusive_sum(n_valid);
    if ((expert & 31u) == 31u) sg_tot[expert >> 5u] = sg_scan + n_valid;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base_off = sg_scan;
    for (uint s = 0u; s < (expert >> 5u); s++) base_off += sg_tot[s];
    if (expert < args.n_expert) {
        counts[expert] = n;
        counts[128u + expert] = base_off;
        for (uint k = 0u; k < n; k++) {
            pair_ids[128u * args.pair_capacity + base_off + k] = pair_ids[expert * args.pair_capacity + k];
        }
        uint r1u = 0u;
        while (r1u < n) {
            const uint rem = n - r1u;
            uint b, step;
            if (rem > 64u) { b = 3u; step = 128u; }
            else if (rem > 32u) { b = 2u; step = 64u; }
            else if (rem > 16u) { b = 1u; step = 32u; }
            else { b = 0u; step = 16u; }
            uint dst = atomic_fetch_add_explicit(bucket_counts + b, 1u, memory_order_relaxed);
            block_ids[b * args.max_blocks_per_bucket + dst] = expert | (r1u << 8u);
            r1u += step;
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (expert < 4u) {
        uint nb = atomic_load_explicit(bucket_counts + expert, memory_order_relaxed);
        dispatch_gate[4u * expert + 0u] = nb > 0u ? args.n_ff_tiles : 0u;
        dispatch_gate[4u * expert + 1u] = nb;
        dispatch_gate[4u * expert + 2u] = 1u;
        dispatch_gate[4u * expert + 3u] = 0u;
        dispatch_down[4u * expert + 0u] = nb > 0u ? args.n_embd_tiles : 0u;
        dispatch_down[4u * expert + 1u] = nb;
        dispatch_down[4u * expert + 2u] = 1u;
        dispatch_down[4u * expert + 3u] = 0u;
    }
}
inline half qw3_iq3s_dequant_k_expanded(device const uchar *row, device const uchar *kgrid, uint k) {
    uint block = k >> 8u;
    uint local = k & 255u;
    uint ib = local >> 5u;
    uint within = local & 31u;
    uint l = within >> 3u;
    uint j = within & 3u;
    bool second = (within & 4u) != 0u;
    device const uchar *blk = row + uint64_t(block) * 110ull;
    float d = float(*((device const half *)blk));
    device const uchar *qs = blk + 2u;
    device const uchar *qh = qs + 64u;
    device const uchar *signs = qh + 8u;
    device const uchar *scales = signs + 32u;
    float db = d * float(1u + 2u * ((uint(scales[ib >> 1u]) >> (4u * (ib & 1u))) & 15u));
    uchar qhb = qh[ib];
    uchar qsb = qs[ib * 8u + 2u * l + (second ? 1u : 0u)];
    uint idx = uint(qsb) | ((uint(qhb) << ((second ? 7u : 8u) - 2u * l)) & 256u);
    uchar s = signs[ib * 4u + l];
    float sign = (uint(s) & (1u << (j + (second ? 4u : 0u)))) ? -1.0f : 1.0f;
    return half(db * float(kgrid[(idx & 511u) * 4u + j]) * sign);
}
inline half qw3_iq3s_dequant16_expanded(float dl, device const uchar *qs16, uchar qh16, device const uchar *signs16, device const uchar *kgrid, uint i) {
    uint qn = i >> 2u;
    uint j = i & 3u;
    uint idx = uint(qs16[qn]) | ((uint(qh16) << (8u - qn)) & 256u);
    uchar sb = signs16[qn >> 1u];
    float sign = (uint(sb) & (1u << (j + 4u * (qn & 1u)))) ? -1.0f : 1.0f;
    return half(dl * float(kgrid[(idx & 511u) * 4u + j]) * sign);
}
inline half4x4 qw3_iq3s_dequant4x4_expanded(float dl, device const uchar *qs16, uchar qh16, device const uchar *signs16, device const uchar *kgrid) {
    half4x4 reg;
    uint idx0 = uint(qs16[0]) | ((uint(qh16) << 8u) & 256u);
    uint idx1 = uint(qs16[1]) | ((uint(qh16) << 7u) & 256u);
    uint idx2 = uint(qs16[2]) | ((uint(qh16) << 6u) & 256u);
    uint idx3 = uint(qs16[3]) | ((uint(qh16) << 5u) & 256u);
    device const uchar *g0 = kgrid + (idx0 & 511u) * 4u;
    device const uchar *g1 = kgrid + (idx1 & 511u) * 4u;
    device const uchar *g2 = kgrid + (idx2 & 511u) * 4u;
    device const uchar *g3 = kgrid + (idx3 & 511u) * 4u;
    uchar s0 = signs16[0];
    uchar s1 = signs16[1];
    reg[0][0] = half(dl * float(g0[0]) * ((uint(s0) & 1u) ? -1.0f : 1.0f));
    reg[0][1] = half(dl * float(g0[1]) * ((uint(s0) & 2u) ? -1.0f : 1.0f));
    reg[0][2] = half(dl * float(g0[2]) * ((uint(s0) & 4u) ? -1.0f : 1.0f));
    reg[0][3] = half(dl * float(g0[3]) * ((uint(s0) & 8u) ? -1.0f : 1.0f));
    reg[1][0] = half(dl * float(g1[0]) * ((uint(s0) & 16u) ? -1.0f : 1.0f));
    reg[1][1] = half(dl * float(g1[1]) * ((uint(s0) & 32u) ? -1.0f : 1.0f));
    reg[1][2] = half(dl * float(g1[2]) * ((uint(s0) & 64u) ? -1.0f : 1.0f));
    reg[1][3] = half(dl * float(g1[3]) * ((uint(s0) & 128u) ? -1.0f : 1.0f));
    reg[2][0] = half(dl * float(g2[0]) * ((uint(s1) & 1u) ? -1.0f : 1.0f));
    reg[2][1] = half(dl * float(g2[1]) * ((uint(s1) & 2u) ? -1.0f : 1.0f));
    reg[2][2] = half(dl * float(g2[2]) * ((uint(s1) & 4u) ? -1.0f : 1.0f));
    reg[2][3] = half(dl * float(g2[3]) * ((uint(s1) & 8u) ? -1.0f : 1.0f));
    reg[3][0] = half(dl * float(g3[0]) * ((uint(s1) & 16u) ? -1.0f : 1.0f));
    reg[3][1] = half(dl * float(g3[1]) * ((uint(s1) & 32u) ? -1.0f : 1.0f));
    reg[3][2] = half(dl * float(g3[2]) * ((uint(s1) & 64u) ? -1.0f : 1.0f));
    reg[3][3] = half(dl * float(g3[3]) * ((uint(s1) & 128u) ? -1.0f : 1.0f));
    return reg;
}
#ifdef QW3_METAL_HAS_TENSOR
#ifdef QW3_ENABLE_PARTIAL_TILES
#define QW3_PARTIAL_IQ_TILE(row, count) ((row) < int(count))
#else
#define QW3_PARTIAL_IQ_TILE(row, count) true
#endif
kernel void qw3_matmul_iq3_s_mpp_direct(
    constant qw3_matmul_q8_0_batch_args &args,
    device const uchar *weights,
    device const float *x,
    device float *out,
    device const uchar *kgrid,
    threadgroup char *shmem [[threadgroup(0)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int NR0 = 64;
    constexpr int NR1 = 64;
    constexpr int NK = 32;
    const int r0 = int(group.y) * NR0;
    const int r1 = int(group.x) * NR1;
    if (r0 >= int(args.n_out) || r1 >= int(args.n_tokens)) return;
    threadgroup half *sa = (threadgroup half *)shmem;
    auto tA = tensor(sa, dextents<int32_t, 2>(NK, NR0));
    device float *ptrB = (device float *)x + args.in_offset;
    auto tB = tensor(ptrB,
                    dextents<int32_t, 2>(int(args.n_in), int(args.n_tokens)),
                    array<int, 2>({1, int(args.in_stride)}));
    matmul2d<matmul2d_descriptor(NR1, NR0, NK, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<
        decltype(tB), decltype(tA), float>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i)
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    for (uint loop_k = 0u; loop_k < args.n_in; loop_k += NK) {
        const int row = int(tid) / 2;
        const int half_k = int(tid) & 1;
        if (r0 + row < int(args.n_out)) {
            const uint k0 = loop_k + uint(half_k * 16);
            device const uchar *wrow = weights +
                uint64_t(r0 + row) * args.row_bytes;
            device const uchar *blk =
                wrow + uint64_t(k0 >> 8u) * 110ull;
            const uint il = (k0 & 255u) >> 4u;
            const uint ib32 = il >> 1u;
            const uint half_il = il & 1u;
            const float d = float(*((device const half *)blk));
            device const uchar *qs = blk + 2u;
            device const uchar *qh = qs + 64u;
            device const uchar *signs = qh + 8u;
            device const uchar *scales = signs + 32u;
            const float dl = d * float(1u + 2u *
                ((uint(scales[ib32 >> 1u]) >>
                  (4u * (ib32 & 1u))) & 15u));
            device const uchar *qs16 =
                qs + 8u * ib32 + 4u * half_il;
            device const uchar *signs16 =
                signs + 4u * ib32 + 2u * half_il;
            const uchar qh16 =
                uchar(uint(qh[ib32]) >> (4u * half_il));
            const half4x4 values = qw3_iq3s_dequant4x4_expanded(
                dl, qs16, qh16, signs16, kgrid);
#pragma unroll
            for (int i = 0; i < 16; ++i)
                sa[row * NK + half_k * 16 + i] =
                    values[i / 4][i & 3];
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i)
                sa[row * NK + half_k * 16 + i] = half(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice(0, 0);
        auto mB = tB.slice(int(loop_k), r1);
        mm.run(mB, mA, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto tD = tensor(out + args.out_offset,
                    dextents<int32_t, 2>(int(args.n_out),
                                         int(args.n_tokens)),
                    array<int, 2>({1, int(args.out_stride)}));
    cT.store(tD.slice(r0, r1));
}

kernel void qw3_matmul_iq3_s_mpp_staged128(
    constant qw3_matmul_q8_0_batch_args &args,
    device const uchar *weights,
    device const float *x,
    device float *out,
    device const uchar *kgrid,
    threadgroup char *shmem [[threadgroup(0)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd_group [[simdgroup_index_in_threadgroup]]) {
    constexpr int NR0 = 64;
    constexpr int ROWS_PER_SG = 32;
    constexpr int NK = 32;
    const int r0 = int(group.y) * NR0;
    const int r1 = int(group.x) * (4 * ROWS_PER_SG);
    if (r0 >= int(args.n_out) || r1 >= int(args.n_tokens)) return;
    const int token0 = r1 + int(simd_group) * ROWS_PER_SG;
    const bool token_group_active = QW3_PARTIAL_IQ_TILE(token0, args.n_tokens);
    threadgroup half *sa = (threadgroup half *)shmem;
    auto tA = tensor(sa, dextents<int32_t, 2>(NK, NR0));
    device float *ptrB = (device float *)x + args.in_offset;
    auto tB = tensor(ptrB,
                    dextents<int32_t, 2>(int(args.n_in), int(args.n_tokens)),
                    array<int, 2>({1, int(args.in_stride)}));
    matmul2d<matmul2d_descriptor(ROWS_PER_SG, NR0, NK, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<1>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<
        decltype(tB), decltype(tA), float>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i)
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    for (uint loop_k = 0u; loop_k < args.n_in; loop_k += NK) {
        const int row = int(tid) / 2;
        const int half_k = int(tid) & 1;
        if (r0 + row < int(args.n_out)) {
            const uint k0 = loop_k + uint(half_k * 16);
            device const uchar *wrow = weights +
                uint64_t(r0 + row) * args.row_bytes;
            device const uchar *blk =
                wrow + uint64_t(k0 >> 8u) * 110ull;
            const uint il = (k0 & 255u) >> 4u;
            const uint ib32 = il >> 1u;
            const uint half_il = il & 1u;
            const float d = float(*((device const half *)blk));
            device const uchar *qs = blk + 2u;
            device const uchar *qh = qs + 64u;
            device const uchar *signs = qh + 8u;
            device const uchar *scales = signs + 32u;
            const float dl = d * float(1u + 2u *
                ((uint(scales[ib32 >> 1u]) >>
                  (4u * (ib32 & 1u))) & 15u));
            device const uchar *qs16 =
                qs + 8u * ib32 + 4u * half_il;
            device const uchar *signs16 =
                signs + 4u * ib32 + 2u * half_il;
            const uchar qh16 =
                uchar(uint(qh[ib32]) >> (4u * half_il));
            const half4x4 values = qw3_iq3s_dequant4x4_expanded(
                dl, qs16, qh16, signs16, kgrid);
#pragma unroll
            for (int i = 0; i < 16; ++i)
                sa[row * NK + half_k * 16 + i] =
                    values[i / 4][i & 3];
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i)
                sa[row * NK + half_k * 16 + i] = half(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice(0, 0);
        if (token_group_active) {
            auto mB = tB.slice(int(loop_k), token0);
            mm.run(mB, mA, cT);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto tD = tensor(out + args.out_offset,
                    dextents<int32_t, 2>(int(args.n_out),
                                         int(args.n_tokens)),
                    array<int, 2>({1, int(args.out_stride)}));
    if (token_group_active) cT.store(tD.slice(r0, token0));
}
#endif
#ifdef QW3_METAL_HAS_TENSOR
/* Stage two K=32 weight tiles in 8 KiB; preserve each native matmul step. */
inline half4 qw3_moe_sign_xor_h4(half4 v, uint s4) {
    ushort4 mask = ushort4((s4 & 1u) << 15u,
                           (s4 & 2u) << 14u,
                           (s4 & 4u) << 13u,
                           (s4 & 8u) << 12u);
    return as_type<half4>(as_type<ushort4>(v) ^ mask);
}
template <typename SrcT>
kernel void qw3_matmul_iq3_s_mpp_staged128_k64_tpl(
    constant qw3_matmul_q8_0_batch_args &args,
    device const uchar *weights,
    device const SrcT *x,
    device float *out,
    device const uchar *kgrid,
    threadgroup char *shmem [[threadgroup(0)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd_group [[simdgroup_index_in_threadgroup]]) {
    constexpr int NR0 = 64;
    constexpr int ROWS_PER_SG = 32;
    constexpr int NK = 32;
    constexpr int STAGE_K = 64;
    const int r0 = int(group.y) * NR0;
    const int r1 = int(group.x) * (4 * ROWS_PER_SG);
    if (r0 >= int(args.n_out) || r1 >= int(args.n_tokens)) return;
    const int token0 = r1 + int(simd_group) * ROWS_PER_SG;
    const bool token_group_active = QW3_PARTIAL_IQ_TILE(token0, args.n_tokens);
    threadgroup half *sa = (threadgroup half *)shmem;
    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
        sa, dextents<int32_t, 2>(STAGE_K, NR0));
    device SrcT *ptrB = (device SrcT *)x + args.in_offset;
    auto tB = tensor(ptrB,
                    dextents<int32_t, 2>(int(args.n_in), int(args.n_tokens)),
                    array<int, 2>({1, int(args.in_stride)}));
    matmul2d<matmul2d_descriptor(ROWS_PER_SG, NR0, NK, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<1>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<
        decltype(tB), decltype(tA), float>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i)
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    const int row = int(tid) >> 1;
    const int half_k = int(tid) & 1;
    const bool valid_row = r0 + row < int(args.n_out);
    device const uchar *wrow = weights + uint64_t(valid_row ? (r0 + row) : 0) * args.row_bytes;
    device const uchar4 *kgrid4 = (device const uchar4 *)kgrid;
    threadgroup half4 *sa4_base = (threadgroup half4 *)(sa + row * STAGE_K + half_k * 16);
    for (uint stage_k = 0u; stage_k < args.n_in; stage_k += STAGE_K) {
        if (valid_row) {
            device const uchar *blk = wrow + uint64_t(stage_k >> 8u) * 110ull;
            const float d = float(*((device const half *)blk));
            device const uchar *qs = blk + 2u;
            device const uchar *qh = qs + 64u;
            device const uchar *signs = qh + 8u;
            device const uchar *scales = signs + 32u;
            const uint ib0 = (stage_k & 255u) >> 5u;
            for (uint sub = 0u; sub < 2u; ++sub) {
                const uint ib32 = ib0 + sub;
                const float dl = d * float(1u + 2u *
                    ((uint(scales[ib32 >> 1u]) >>
                      (4u * (ib32 & 1u))) & 15u));
                device const uchar *qs16 = qs + 8u * ib32 + 4u * uint(half_k);
                device const uchar *signs16 = signs + 4u * ib32 + 2u * uint(half_k);
                const uint qh16 = uint(qh[ib32]) >> (4u * uint(half_k));
                const uint idx0 = (uint(qs16[0]) | ((qh16 << 8u) & 256u)) & 511u;
                const uint idx1 = (uint(qs16[1]) | ((qh16 << 7u) & 256u)) & 511u;
                const uint idx2 = (uint(qs16[2]) | ((qh16 << 6u) & 256u)) & 511u;
                const uint idx3 = (uint(qs16[3]) | ((qh16 << 5u) & 256u)) & 511u;
                const uint s0 = uint(signs16[0]);
                const uint s1 = uint(signs16[1]);
                threadgroup half4 *sa4 = sa4_base + sub * 8u;
                sa4[0] = qw3_moe_sign_xor_h4(half4(float4(kgrid4[idx0]) * dl), s0);
                sa4[1] = qw3_moe_sign_xor_h4(half4(float4(kgrid4[idx1]) * dl), s0 >> 4u);
                sa4[2] = qw3_moe_sign_xor_h4(half4(float4(kgrid4[idx2]) * dl), s1);
                sa4[3] = qw3_moe_sign_xor_h4(half4(float4(kgrid4[idx3]) * dl), s1 >> 4u);
            }
        } else {
            for (uint sub = 0u; sub < 2u; ++sub) {
                threadgroup half4 *sa4 = sa4_base + sub * 8u;
                sa4[0] = half4(0.0f); sa4[1] = half4(0.0f);
                sa4[2] = half4(0.0f); sa4[3] = half4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint sub_k = 0u; sub_k < STAGE_K; sub_k += NK) {
            auto mA = tA.slice(int(sub_k), 0);
            if (token_group_active) {
                auto mB = tB.slice(int(stage_k + sub_k), token0);
                mm.run(mB, mA, cT);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto tD = tensor(out + args.out_offset,
                    dextents<int32_t, 2>(int(args.n_out),
                                         int(args.n_tokens)),
                    array<int, 2>({1, int(args.out_stride)}));
    if (token_group_active) cT.store(tD.slice(r0, token0));
}
typedef decltype(qw3_matmul_iq3_s_mpp_staged128_k64_tpl<float>) qw3_matmul_iq3_s_mpp_staged128_k64_f32_t;
typedef decltype(qw3_matmul_iq3_s_mpp_staged128_k64_tpl<half>) qw3_matmul_iq3_s_mpp_staged128_k64_f16_t;
template [[host_name("qw3_matmul_iq3_s_mpp_staged128_k64")]] kernel qw3_matmul_iq3_s_mpp_staged128_k64_f32_t qw3_matmul_iq3_s_mpp_staged128_k64_tpl<float>;
template [[host_name("qw3_matmul_iq3_s_mpp_staged128_k64_f16")]] kernel qw3_matmul_iq3_s_mpp_staged128_k64_f16_t qw3_matmul_iq3_s_mpp_staged128_k64_tpl<half>;
#endif
kernel void qw3_moe_iq3_s_prefill_mapped(constant qw3_moe_prefill_batch_args &args,
                                         device const uchar *weights,
                                         device const float *x1,
                                         device float *out_slots,
                                         device const uchar *kgrid,
                                         device const uint *counts,
                                         device const int *pair_ids,
                                         device const uint *block_ids,
                                         threadgroup char *shmem [[threadgroup(0)]],
                                         uint3 group [[threadgroup_position_in_grid]],
                                         ushort tid [[thread_index_in_threadgroup]],
                                         ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half *sa = (threadgroup half *)shmem;
    threadgroup half *sb = (threadgroup half *)(shmem + 4096);
    constexpr int NR0 = 64;
    constexpr int NR1 = 32;
    constexpr int NK = 32;
    constexpr int NL0 = NK / 16;
    constexpr int NL1 = NK / 8;
    uint r0u = group.y * NR0;
    uint expert = group.z;
    uint r1u = group.x * NR1;
    if (args.compact_blocks != 0u) {
        uint block = block_ids[group.x];
        expert = block & 255u;
        r1u = block >> 8u;
    }
    uint count = counts[expert];
    if (r0u >= args.n_ff || r1u >= count) return;
    int nr0 = int(min(uint(NR0), args.n_ff - r0u));
    int nr1 = int(min(uint(NR1), count - r1u));
    int lr0 = min(int(tid) / NL0, nr0 - 1);
    int lr1 = min(int(tid) / NL1, nr1 - 1);
    short il0 = short(tid % NL0);
    uint row = r0u + uint(lr0);
    uint map_base = expert * args.n_tokens + r1u;
    simdgroup_half8x8 ma[4];
    simdgroup_half8x8 mb[2];
    simdgroup_float8x8 mc[8];
    for (short i = 0; i < 8; i++) mc[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    for (uint loop_k = 0u; loop_k < args.n_in; loop_k += NK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const uchar *wrow = weights + uint64_t(expert) * uint64_t(args.iq3_expert_bytes) + uint64_t(row) * uint64_t(args.iq3_row_bytes);
        uint il_base = (loop_k & 255u) >> 4u;
        uint block_k = loop_k >> 8u;
        device const uchar *blk = wrow + uint64_t(block_k) * 110ull;
        float d = float(*((device const half *)blk));
        device const uchar *qs = blk + 2u;
        device const uchar *qh = qs + 64u;
        device const uchar *signs = qh + 8u;
        device const uchar *scales = signs + 32u;
        uint il = il_base + uint(il0);
        uint ib32 = il >> 1u;
        uint half_il = il & 1u;
        float dl = d * float(1u + 2u * ((uint(scales[ib32 >> 1u]) >> (4u * (ib32 & 1u))) & 15u));
        device const uchar *qs16 = qs + 8u * ib32 + 4u * half_il;
        device const uchar *signs16 = signs + 4u * ib32 + 2u * half_il;
        uchar qh16 = uchar(uint(qh[ib32]) >> (4u * half_il));
        for (short i = 0; i < 16; i++) {
            uint k = loop_k + uint(16 * il0 + i);
            const short sx = short(2 * il0 + i / 8);
            const short sy = short((tid / NL0) / 8);
            const short lx = short((tid / NL0) % 8);
            const short ly = short(i % 8);
            const short ib = short(8 * sx + sy);
            *(sa + 64 * ib + 8 * ly + lx) = k < args.n_in ? qw3_iq3s_dequant16_expanded(dl, qs16, qh16, signs16, kgrid, uint(i)) : half(0.0f);
        }
        int pid = pair_ids[map_base + uint(lr1)];
        uint token = uint(pid) / args.n_active;
        device const float *x = x1 + uint64_t(token) * uint64_t(args.n_embd) + uint64_t(loop_k);
        for (short i = 0; i < 8; i++) {
            const short sx = short(tid % NL1);
            const short sy = short((tid / NL1) / 8);
            const short lx = i;
            const short ly = short((tid / NL1) % 8);
            const short ib = short(4 * sx + sy);
            uint kk = uint(8 * sx + i);
            *(sb + 64 * ib + 8 * ly + lx) = (uint(lr1) < uint(nr1) && loop_k + kk < args.n_in) ? half(x[kk]) : half(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half *lsma = sa + 4 * 64 * (sgitg % 2);
        threadgroup const half *lsmb = sb + 2 * 64 * (sgitg / 2);
        for (short ik = 0; ik < NK / 8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);
            for (short i = 0; i < 4; i++) simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            for (short i = 0; i < 2; i++) simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            for (short i = 0; i < 8; i++) simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4], mc[i]);
            lsma += 8 * 64;
            lsmb += 4 * 64;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *tmp = ((threadgroup float *)shmem) + 32 * (sgitg & 1) + (16 * (sgitg >> 1)) * NR0;
    for (short i = 0; i < 8; i++) simdgroup_store(mc[i], tmp + 8 * (i % 4) + 8 * NR0 * (i / 4), NR0, 0, false);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short j = short(sgitg); j < nr1; j += 4) {
        int pid = pair_ids[map_base + uint(j)];
        device float *dst = out_slots + uint64_t(uint(pid)) * uint64_t(args.n_ff) + uint64_t(r0u);
        threadgroup float *src = ((threadgroup float *)shmem) + int(j) * NR0;
        int i = int(tid & 31u);
        device float4 *dst4 = (device float4 *)dst;
        threadgroup float4 *src4 = (threadgroup float4 *)src;
        for (; i < nr0 / 4; i += 32) dst4[i] = src4[i];
        i = 4 * (nr0 / 4) + int(tid & 31u);
        for (; i < nr0; i += 32) dst[i] = src[i];
    }
}
#ifdef QW3_METAL_HAS_TENSOR
kernel void qw3_moe_iq3_s_prefill_mapped_mpp(constant qw3_moe_prefill_batch_args &args,
                                             device const uchar *weights,
                                             device const float *x1,
                                             device float *out_slots,
                                             device const uchar *kgrid,
                                             device const uint *counts,
                                             device const int *pair_ids,
                                             device const uint *block_ids,
                                             threadgroup char *shmem [[threadgroup(0)]],
                                             uint3 group [[threadgroup_position_in_grid]],
                                             ushort tid [[thread_index_in_threadgroup]],
                                             ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half *sa = (threadgroup half *)shmem;
    threadgroup half *sb = (threadgroup half *)(shmem + 4096);
    threadgroup float *sc = (threadgroup float *)shmem;
    constexpr int NR0 = 64;
    constexpr int NR1 = 32;
    constexpr int NK = 32;
    constexpr int NL0 = NK / 16;
    constexpr int NL1 = NK / 8;
    uint r0u = group.y * NR0;
    uint expert = group.z;
    uint r1u = group.x * NR1;
    if (args.compact_blocks != 0u) {
        uint block = block_ids[group.x];
        expert = block & 255u;
        r1u = block >> 8u;
    }
    uint count = counts[expert];
    if (r0u >= args.n_ff || r1u >= count) return;
    int nr0 = int(min(uint(NR0), args.n_ff - r0u));
    int nr1 = int(min(uint(NR1), count - r1u));
    int lr0 = min(int(tid) / NL0, nr0 - 1);
    int lr1 = min(int(tid) / NL1, nr1 - 1);
    short il0 = short(tid % NL0);
    uint row = r0u + uint(lr0);
    uint map_base = expert * args.n_tokens + r1u;
    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa, dextents<int32_t, 2>(NK, NR0));
    auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sb, dextents<int32_t, 2>(NR1, NK));
    matmul2d<matmul2d_descriptor(NR1, NR0, NK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> mm;
    auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    for (uint loop_k = 0u; loop_k < args.n_in; loop_k += NK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const uchar *wrow = weights + uint64_t(expert) * uint64_t(args.iq3_expert_bytes) + uint64_t(row) * uint64_t(args.iq3_row_bytes);
        uint il_base = (loop_k & 255u) >> 4u;
        uint block_k = loop_k >> 8u;
        device const uchar *blk = wrow + uint64_t(block_k) * 110ull;
        float d = float(*((device const half *)blk));
        device const uchar *qs = blk + 2u;
        device const uchar *qh = qs + 64u;
        device const uchar *signs = qh + 8u;
        device const uchar *scales = signs + 32u;
        uint il = il_base + uint(il0);
        uint ib32 = il >> 1u;
        uint half_il = il & 1u;
        float dl = d * float(1u + 2u * ((uint(scales[ib32 >> 1u]) >> (4u * (ib32 & 1u))) & 15u));
        device const uchar *qs16 = qs + 8u * ib32 + 4u * half_il;
        device const uchar *signs16 = signs + 4u * ib32 + 2u * half_il;
        uchar qh16 = uchar(uint(qh[ib32]) >> (4u * half_il));
        for (short i = 0; i < 16; i++) {
            uint k = loop_k + uint(16 * il0 + i);
            const short sx = short(2 * il0 + i / 8);
            const short sy = short((tid / NL0) / 8);
            const short lx = short(i % 8);
            const short ly = short((tid / NL0) % 8);
            *(sa + NK * (8 * sy + ly) + 8 * sx + lx) = k < args.n_in ? qw3_iq3s_dequant16_expanded(dl, qs16, qh16, signs16, kgrid, uint(i)) : half(0.0f);
        }
        int pid = pair_ids[map_base + uint(lr1)];
        uint token = uint(pid) / args.n_active;
        device const float *x = x1 + uint64_t(token) * uint64_t(args.n_embd) + uint64_t(loop_k);
        for (short i = 0; i < 8; i++) {
            const short sx = short(tid % NL1);
            const short sy = short((tid / NL1) / 8);
            const short lx = i;
            const short ly = short((tid / NL1) % 8);
            uint kk = uint(8 * sx + i);
            *(sb + NK * (8 * sy + ly) + 8 * sx + lx) = (uint(lr1) < uint(nr1) && loop_k + kk < args.n_in) ? half(x[kk]) : half(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(0, 0);
        auto sB = tB.slice(0, 0);
        mm.run(sB, sA, cT);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc, dextents<int32_t, 2>(NR0, NR1));
    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short j = short(sgitg); j < nr1; j += 4) {
        int pid = pair_ids[map_base + uint(j)];
        device float *dst = out_slots + uint64_t(uint(pid)) * uint64_t(args.n_ff) + uint64_t(r0u);
        threadgroup float *src = sc + int(j) * NR0;
        int i = int(tid & 31u);
        device float4 *dst4 = (device float4 *)dst;
        threadgroup float4 *src4 = (threadgroup float4 *)src;
        for (; i < nr0 / 4; i += 32) dst4[i] = src4[i];
        i = 4 * (nr0 / 4) + int(tid & 31u);
        for (; i < nr0; i += 32) dst[i] = src[i];
    }
}
#endif
kernel void qw3_moe_iq3_s_swiglu_prefill_pair_mapped(constant qw3_moe_prefill_batch_args &args,
                                                       device const uchar *gate_weights,
                                                       device const uchar *up_weights,
                                                       device const float *x1,
                                                       device float *scratch,
                                                       device const uchar *kgrid,
                                                       device const uint *counts,
                                                       device const int *pair_ids,
                                                       device const uint *block_ids,
                                                       threadgroup char *shmem [[threadgroup(0)]],
                                                       uint3 group [[threadgroup_position_in_grid]],
                                                       ushort tid [[thread_index_in_threadgroup]],
                                                       ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half *sa = (threadgroup half *)shmem;
    threadgroup half *sb = (threadgroup half *)(shmem + 4096);
    constexpr int NR0 = 64;
    constexpr int NR1 = 32;
    constexpr int NK = 32;
    constexpr int NL0 = NK / 16;
    constexpr int NL1 = NK / 8;
    uint r0u = group.y * NR0;
    uint expert = group.z;
    uint r1u = group.x * NR1;
    if (args.compact_blocks != 0u) {
        uint block = block_ids[group.x];
        expert = block & 255u;
        r1u = block >> 8u;
    }
    uint count = counts[expert];
    if (r0u >= args.n_ff || r1u >= count) return;
    int nr0 = int(min(uint(NR0), args.n_ff - r0u));
    int nr1 = int(min(uint(NR1), count - r1u));
    int lr0 = min(int(tid) / NL0, nr0 - 1);
    int lr1 = min(int(tid) / NL1, nr1 - 1);
    short il0 = short(tid % NL0);
    uint row = r0u + uint(lr0);
    uint map_base = expert * args.n_tokens + r1u;
    simdgroup_half8x8 ma[4];
    simdgroup_half8x8 mb[2];
    simdgroup_float8x8 mc_gate[8];
    simdgroup_float8x8 mc_up[8];
    for (short i = 0; i < 8; i++) {
        mc_gate[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        mc_up[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    for (uint loop_k = 0u; loop_k < args.n_in; loop_k += NK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const uchar *wrow_gate = gate_weights + uint64_t(expert) * uint64_t(args.iq3_expert_bytes) + uint64_t(row) * uint64_t(args.iq3_row_bytes);
        uint il_base = (loop_k & 255u) >> 4u;
        uint block_k = loop_k >> 8u;
        uint il = il_base + uint(il0);
        uint ib32 = il >> 1u;
        uint half_il = il & 1u;
        device const uchar *blk_gate = wrow_gate + uint64_t(block_k) * 110ull;
        float d_gate = float(*((device const half *)blk_gate));
        device const uchar *qs_gate = blk_gate + 2u;
        device const uchar *qh_gate = qs_gate + 64u;
        device const uchar *signs_gate = qh_gate + 8u;
        device const uchar *scales_gate = signs_gate + 32u;
        float dl_gate = d_gate * float(1u + 2u * ((uint(scales_gate[ib32 >> 1u]) >> (4u * (ib32 & 1u))) & 15u));
        device const uchar *qs16_gate = qs_gate + 8u * ib32 + 4u * half_il;
        device const uchar *signs16_gate = signs_gate + 4u * ib32 + 2u * half_il;
        uchar qh16_gate = uchar(uint(qh_gate[ib32]) >> (4u * half_il));
        for (short i = 0; i < 16; i++) {
            uint k = loop_k + uint(16 * il0 + i);
            const short sx = short(2 * il0 + i / 8);
            const short sy = short((tid / NL0) / 8);
            const short lx = short((tid / NL0) % 8);
            const short ly = short(i % 8);
            const short ib = short(8 * sx + sy);
            *(sa + 64 * ib + 8 * ly + lx) = k < args.n_in ? qw3_iq3s_dequant16_expanded(dl_gate, qs16_gate, qh16_gate, signs16_gate, kgrid, uint(i)) : half(0.0f);
        }
        int pid = pair_ids[map_base + uint(lr1)];
        uint token = uint(pid) / args.n_active;
        device const float *x = x1 + uint64_t(token) * uint64_t(args.n_embd) + uint64_t(loop_k);
        for (short i = 0; i < 8; i++) {
            const short sx = short(tid % NL1);
            const short sy = short((tid / NL1) / 8);
            const short lx = i;
            const short ly = short((tid / NL1) % 8);
            const short ib = short(4 * sx + sy);
            uint kk = uint(8 * sx + i);
            *(sb + 64 * ib + 8 * ly + lx) = (uint(lr1) < uint(nr1) && loop_k + kk < args.n_in) ? half(x[kk]) : half(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half *lsma = sa + 4 * 64 * (sgitg % 2);
        threadgroup const half *lsmb = sb + 2 * 64 * (sgitg / 2);
        for (short ik = 0; ik < NK / 8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);
            for (short i = 0; i < 4; i++) simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            for (short i = 0; i < 2; i++) simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            for (short i = 0; i < 8; i++) simdgroup_multiply_accumulate(mc_gate[i], mb[i / 4], ma[i % 4], mc_gate[i]);
            lsma += 8 * 64;
            lsmb += 4 * 64;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const uchar *wrow_up = up_weights + uint64_t(expert) * uint64_t(args.iq3_expert_bytes) + uint64_t(row) * uint64_t(args.iq3_row_bytes);
        device const uchar *blk_up = wrow_up + uint64_t(block_k) * 110ull;
        float d_up = float(*((device const half *)blk_up));
        device const uchar *qs_up = blk_up + 2u;
        device const uchar *qh_up = qs_up + 64u;
        device const uchar *signs_up = qh_up + 8u;
        device const uchar *scales_up = signs_up + 32u;
        float dl_up = d_up * float(1u + 2u * ((uint(scales_up[ib32 >> 1u]) >> (4u * (ib32 & 1u))) & 15u));
        device const uchar *qs16_up = qs_up + 8u * ib32 + 4u * half_il;
        device const uchar *signs16_up = signs_up + 4u * ib32 + 2u * half_il;
        uchar qh16_up = uchar(uint(qh_up[ib32]) >> (4u * half_il));
        for (short i = 0; i < 16; i++) {
            uint k = loop_k + uint(16 * il0 + i);
            const short sx = short(2 * il0 + i / 8);
            const short sy = short((tid / NL0) / 8);
            const short lx = short((tid / NL0) % 8);
            const short ly = short(i % 8);
            const short ib = short(8 * sx + sy);
            *(sa + 64 * ib + 8 * ly + lx) = k < args.n_in ? qw3_iq3s_dequant16_expanded(dl_up, qs16_up, qh16_up, signs16_up, kgrid, uint(i)) : half(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        lsma = sa + 4 * 64 * (sgitg % 2);
        lsmb = sb + 2 * 64 * (sgitg / 2);
        for (short ik = 0; ik < NK / 8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);
            for (short i = 0; i < 4; i++) simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            for (short i = 0; i < 2; i++) simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            for (short i = 0; i < 8; i++) simdgroup_multiply_accumulate(mc_up[i], mb[i / 4], ma[i % 4], mc_up[i]);
            lsma += 8 * 64;
            lsmb += 4 * 64;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *tmp_gate = (threadgroup float *)shmem;
    threadgroup float *tmp_up = tmp_gate + NR0 * NR1;
    threadgroup float *gate_dst = tmp_gate + 32 * (sgitg & 1) + (16 * (sgitg >> 1)) * NR0;
    threadgroup float *up_dst = tmp_up + 32 * (sgitg & 1) + (16 * (sgitg >> 1)) * NR0;
    for (short i = 0; i < 8; i++) {
        simdgroup_store(mc_gate[i], gate_dst + 8 * (i % 4) + 8 * NR0 * (i / 4), NR0, 0, false);
        simdgroup_store(mc_up[i], up_dst + 8 * (i % 4) + 8 * NR0 * (i / 4), NR0, 0, false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short j = short(sgitg); j < nr1; j += 4) {
        int pid = pair_ids[map_base + uint(j)];
        uint token = uint(pid) / args.n_active;
        uint slot = uint(pid) - token * args.n_active;
        device float *dst = scratch + uint64_t(token) * uint64_t(args.stride) + uint64_t(args.hidden_offset) + uint64_t(slot) * uint64_t(args.n_ff) + uint64_t(r0u);
        threadgroup float *src_gate = tmp_gate + int(j) * NR0;
        threadgroup float *src_up = tmp_up + int(j) * NR0;
        int i = int(tid & 31u);
        device float4 *dst4 = (device float4 *)dst;
        threadgroup float4 *gate4 = (threadgroup float4 *)src_gate;
        threadgroup float4 *up4 = (threadgroup float4 *)src_up;
        for (; i < nr0 / 4; i += 32) {
            float4 g = gate4[i];
            dst4[i] = (g / (float4(1.0f) + exp(-g))) * up4[i];
        }
        i = 4 * (nr0 / 4) + int(tid & 31u);
        for (; i < nr0; i += 32) {
            float g = src_gate[i];
            dst[i] = (g / (1.0f + exp(-g))) * src_up[i];
        }
    }
}
#ifdef QW3_METAL_HAS_TENSOR
kernel void qw3_moe_iq3_s_swiglu_prefill_pair_mapped_mpp(constant qw3_moe_prefill_batch_args &args,
                                                           device const uchar *gate_weights,
                                                           device const uchar *up_weights,
                                                           device const float *x1,
                                                           device float *scratch,
                                                           device const uchar *kgrid,
                                                           device const uint *counts,
                                                           device const int *pair_ids,
                                                           device const uint *block_ids,
                                                           device const float *router_weights,
                                                           threadgroup char *shmem [[threadgroup(0)]],
                                                           uint3 group [[threadgroup_position_in_grid]],
                                                           ushort tid [[thread_index_in_threadgroup]],
                                                           ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half *sa = (threadgroup half *)shmem;
    threadgroup half *sb = (threadgroup half *)(shmem + 4096);
    threadgroup float *sc = (threadgroup float *)shmem;
    constexpr int NR0 = 64;
    constexpr int NR1 = 32;
    constexpr int NK = 32;
    constexpr int NL0 = NK / 16;
    constexpr int NL1 = NK / 8;
    uint r0u = group.y * NR0;
    uint expert = group.z;
    uint r1u = group.x * NR1;
    if (args.compact_blocks != 0u) {
        uint block = block_ids[group.x];
        expert = block & 255u;
        r1u = block >> 8u;
    }
    uint count = counts[expert];
    if (r0u >= args.n_ff || r1u >= count) return;
    int nr0 = int(min(uint(NR0), args.n_ff - r0u));
    int nr1 = int(min(uint(NR1), count - r1u));
    int lr0 = min(int(tid) / NL0, nr0 - 1);
    int lr1 = min(int(tid) / NL1, nr1 - 1);
    short il0 = short(tid % NL0);
    uint row = r0u + uint(lr0);
    uint map_base = expert * args.n_tokens + r1u;
    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa, dextents<int32_t, 2>(NK, NR0));
    auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sb, dextents<int32_t, 2>(NR1, NK));
    matmul2d<matmul2d_descriptor(NR1, NR0, NK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> mm;
    auto cGate = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    auto cUp = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    for (uint loop_k = 0u; loop_k < args.n_in; loop_k += NK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint il_base = (loop_k & 255u) >> 4u;
        uint block_k = loop_k >> 8u;
        uint il = il_base + uint(il0);
        uint ib32 = il >> 1u;
        uint half_il = il & 1u;
        device const uchar *wrow_gate = gate_weights + uint64_t(expert) * uint64_t(args.iq3_expert_bytes) + uint64_t(row) * uint64_t(args.iq3_row_bytes);
        device const uchar *blk_gate = wrow_gate + uint64_t(block_k) * 110ull;
        float d_gate = float(*((device const half *)blk_gate));
        device const uchar *qs_gate = blk_gate + 2u;
        device const uchar *qh_gate = qs_gate + 64u;
        device const uchar *signs_gate = qh_gate + 8u;
        device const uchar *scales_gate = signs_gate + 32u;
        float dl_gate = d_gate * float(1u + 2u * ((uint(scales_gate[ib32 >> 1u]) >> (4u * (ib32 & 1u))) & 15u));
        device const uchar *qs16_gate = qs_gate + 8u * ib32 + 4u * half_il;
        device const uchar *signs16_gate = signs_gate + 4u * ib32 + 2u * half_il;
        uchar qh16_gate = uchar(uint(qh_gate[ib32]) >> (4u * half_il));
        const short sy_a = short((tid / NL0) / 8);
        const short ly_a = short((tid / NL0) % 8);
        half4x4 gate4 = qw3_iq3s_dequant4x4_expanded(dl_gate, qs16_gate, qh16_gate, signs16_gate, kgrid);
        for (short i = 0; i < 16; i++) {
            const short sx = short(2 * il0 + i / 8);
            const short lx = short(i % 8);
            *(sa + NK * (8 * sy_a + ly_a) + 8 * sx + lx) = gate4[i / 4][i & 3];
        }
        int pid = pair_ids[map_base + uint(lr1)];
        uint token = uint(pid) / args.n_active;
        device const float *x = x1 + uint64_t(token) * uint64_t(args.n_embd) + uint64_t(loop_k);
        for (short i = 0; i < 8; i++) {
            const short sx = short(tid % NL1);
            const short sy = short((tid / NL1) / 8);
            const short lx = i;
            const short ly = short((tid / NL1) % 8);
            uint kk = uint(8 * sx + i);
            *(sb + NK * (8 * sy + ly) + 8 * sx + lx) = half(x[kk]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(0, 0);
        auto sB = tB.slice(0, 0);
        mm.run(sB, sA, cGate);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const uchar *wrow_up = up_weights + uint64_t(expert) * uint64_t(args.iq3_expert_bytes) + uint64_t(row) * uint64_t(args.iq3_row_bytes);
        device const uchar *blk_up = wrow_up + uint64_t(block_k) * 110ull;
        float d_up = float(*((device const half *)blk_up));
        device const uchar *qs_up = blk_up + 2u;
        device const uchar *qh_up = qs_up + 64u;
        device const uchar *signs_up = qh_up + 8u;
        device const uchar *scales_up = signs_up + 32u;
        float dl_up = d_up * float(1u + 2u * ((uint(scales_up[ib32 >> 1u]) >> (4u * (ib32 & 1u))) & 15u));
        device const uchar *qs16_up = qs_up + 8u * ib32 + 4u * half_il;
        device const uchar *signs16_up = signs_up + 4u * ib32 + 2u * half_il;
        uchar qh16_up = uchar(uint(qh_up[ib32]) >> (4u * half_il));
        half4x4 up4 = qw3_iq3s_dequant4x4_expanded(dl_up, qs16_up, qh16_up, signs16_up, kgrid);
        for (short i = 0; i < 16; i++) {
            const short sx = short(2 * il0 + i / 8);
            const short lx = short(i % 8);
            *(sa + NK * (8 * sy_a + ly_a) + 8 * sx + lx) = up4[i / 4][i & 3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sA = tA.slice(0, 0);
        sB = tB.slice(0, 0);
        mm.run(sB, sA, cUp);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tGate = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc, dextents<int32_t, 2>(NR0, NR1));
    auto tUp = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc + NR0 * NR1, dextents<int32_t, 2>(NR0, NR1));
    cGate.store(tGate);
    cUp.store(tUp);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short j = short(sgitg); j < nr1; j += 4) {
        int pid = pair_ids[map_base + uint(j)];
        device float *dst = scratch + uint64_t(uint(pid)) * uint64_t(args.n_ff) + uint64_t(r0u);
        threadgroup float *src_gate = sc + int(j) * NR0;
        threadgroup float *src_up = sc + NR0 * NR1 + int(j) * NR0;
        float scale = args.mid_preweighted != 0u ? router_weights[uint(pid)] : 1.0f;
        int i = int(tid & 31u);
        device float4 *dst4 = (device float4 *)dst;
        threadgroup float4 *gate4 = (threadgroup float4 *)src_gate;
        threadgroup float4 *up4 = (threadgroup float4 *)src_up;
        for (; i < nr0 / 4; i += 32) {
            float4 g = gate4[i];
            dst4[i] = ((g / (float4(1.0f) + exp(-g))) * up4[i]) * scale;
        }
        i = 4 * (nr0 / 4) + int(tid & 31u);
        for (; i < nr0; i += 32) {
            float g = src_gate[i];
            dst[i] = ((g / (1.0f + exp(-g))) * src_up[i]) * scale;
        }
    }
}
#endif
kernel void qw3_moe_swiglu_slots_to_hidden(constant qw3_moe_prefill_batch_args &args,
                                          device const float *gate_slots,
                                          device const float *up_slots,
                                          device float *scratch,
                                          uint gid [[thread_position_in_grid]]) {
    uint total = args.n_tokens * args.n_active * args.n_ff;
    if (gid >= total) return;
    uint row = gid % args.n_ff;
    uint pair = gid / args.n_ff;
    uint token = pair / args.n_active;
    uint slot = pair - token * args.n_active;
    float g = gate_slots[gid];
    scratch[uint64_t(token) * uint64_t(args.stride) + uint64_t(args.hidden_offset) + uint64_t(slot) * uint64_t(args.n_ff) + row] = (g / (1.0f + exp(-g))) * up_slots[gid];
}
kernel void qw3_moe_swiglu_slots_to_mid_f32(constant qw3_moe_prefill_batch_args &args,
                                           device const float *gate_slots,
                                           device const float *up_slots,
                                           device float *mid,
                                           uint gid [[thread_position_in_grid]]) {
    uint total = args.n_tokens * args.n_active * args.n_ff;
    if (gid >= total) return;
    float g = gate_slots[gid];
    mid[gid] = (g / (1.0f + exp(-g))) * up_slots[gid];
}
kernel void qw3_moe_swiglu_slots_to_hidden_f16(constant qw3_moe_prefill_batch_args &args,
                                              device const float *gate_slots,
                                              device const float *up_slots,
                                              device half *mid,
                                              uint gid [[thread_position_in_grid]]) {
    uint total = args.n_tokens * args.n_active * args.n_ff;
    if (gid >= total) return;
    float g = gate_slots[gid];
    mid[gid] = half((g / (1.0f + exp(-g))) * up_slots[gid]);
}
inline half qw3_iq4xs_dequant_k(device const uchar *row, uint k) {
    uint block = k >> 8u;
    uint local = k & 255u;
    uint ib = local >> 5u;
    uint within = local & 31u;
    uint il = (within & 15u) >> 3u;
    uint j = within & 7u;
    bool hi = within >= 16u;
    device const uchar *blk = row + uint64_t(block) * 136ull;
    float d = float(*((device const half *)blk));
    ushort scales_h = *((device const ushort *)(blk + 2u));
    device const uchar *scales_l = blk + 4u;
    uint ls = ((uint(scales_l[ib >> 1u]) >> (4u * (ib & 1u))) & 15u) | (((uint(scales_h) >> (2u * ib)) & 3u) << 4u);
    uchar packed = *(scales_l + 4u + ib * 16u + il * 8u + j);
    uint q = hi ? (uint(packed) >> 4u) : (uint(packed) & 15u);
    return half(d * float(int(ls) - 32) * qw3_iq4nl_val(q));
}
inline half qw3_iq4xs_dequant16(float dl, device const uchar *q16, bool hi, uint i) {
    uchar packed = q16[8u * (i >> 3u) + (i & 7u)];
    uint q = hi ? (uint(packed) >> 4u) : (uint(packed) & 15u);
    return half(dl * qw3_iq4nl_val(q));
}
inline half4x4 qw3_iq4xs_dequant4x4(float dl, device const uchar *q16, bool hi) {
    half4x4 reg;
    for (uint i = 0u; i < 16u; i++) {
        uchar packed = q16[8u * (i >> 3u) + (i & 7u)];
        uint q = hi ? (uint(packed) >> 4u) : (uint(packed) & 15u);
        reg[i >> 2u][i & 3u] = half(dl * qw3_iq4nl_val(q));
    }
    return reg;
}

#ifdef QW3_METAL_HAS_TENSOR
kernel void qw3_matmul_iq4_xs_mpp_direct(
    constant qw3_matmul_q8_0_batch_args &args,
    device const uchar *weights,
    device const float *x,
    device float *out,
    threadgroup char *shmem [[threadgroup(0)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int NR0 = 64;
    constexpr int NR1 = 64;
    constexpr int NK = 32;
    const int r0 = int(group.y) * NR0;
    const int r1 = int(group.x) * NR1;
    if (r0 >= int(args.n_out) || r1 >= int(args.n_tokens)) return;
    threadgroup half *sa = (threadgroup half *)shmem;
    auto tA = tensor(sa, dextents<int32_t, 2>(NK, NR0));
    device float *ptrB = (device float *)x + args.in_offset;
    auto tB = tensor(ptrB,
                    dextents<int32_t, 2>(int(args.n_in), int(args.n_tokens)),
                    array<int, 2>({1, int(args.in_stride)}));
    matmul2d<matmul2d_descriptor(NR1, NR0, NK, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<
        decltype(tB), decltype(tA), float>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i)
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    for (uint loop_k = 0u; loop_k < args.n_in; loop_k += NK) {
        const int row = int(tid) / 2;
        const int half_k = int(tid) & 1;
        if (r0 + row < int(args.n_out)) {
            const uint k0 = loop_k + uint(half_k * 16);
            device const uchar *wrow = weights +
                uint64_t(r0 + row) * args.row_bytes;
            device const uchar *blk =
                wrow + uint64_t(k0 >> 8u) * 136ull;
            const float d = float(*((device const half *)blk));
            const ushort scales_h =
                *((device const ushort *)(blk + 2u));
            device const uchar *scales_l = blk + 4u;
            const uint il = (k0 & 255u) >> 4u;
            const uint ib32 = il >> 1u;
            const bool hi = (il & 1u) != 0u;
            const uint ls =
                ((uint(scales_l[ib32 >> 1u]) >>
                  (4u * (ib32 & 1u))) & 15u) |
                (((uint(scales_h) >> (2u * ib32)) & 3u) << 4u);
            const float dl = d * float(int(ls) - 32);
            device const uchar *q16 = scales_l + 4u + ib32 * 16u;
            const half4x4 values = qw3_iq4xs_dequant4x4(dl, q16, hi);
#pragma unroll
            for (int i = 0; i < 16; ++i)
                sa[row * NK + half_k * 16 + i] =
                    values[i / 4][i & 3];
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i)
                sa[row * NK + half_k * 16 + i] = half(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice(0, 0);
        auto mB = tB.slice(int(loop_k), r1);
        mm.run(mB, mA, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto tD = tensor(out + args.out_offset,
                    dextents<int32_t, 2>(int(args.n_out),
                                         int(args.n_tokens)),
                    array<int, 2>({1, int(args.out_stride)}));
    cT.store(tD.slice(r0, r1));
}

template <typename SrcT>
kernel void qw3_matmul_iq4_xs_mpp_staged128_tpl(
    constant qw3_matmul_q8_0_batch_args &args,
    device const uchar *weights,
    device const SrcT *x,
    device float *out,
    threadgroup char *shmem [[threadgroup(0)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd_group [[simdgroup_index_in_threadgroup]]) {
    constexpr int NR0 = 64;
    constexpr int ROWS_PER_SG = 32;
    constexpr int NK = 32;
    constexpr int STAGE_K = 64;
    const int r0 = int(group.y) * NR0;
    const int r1 = int(group.x) * (4 * ROWS_PER_SG);
    if (r0 >= int(args.n_out) || r1 >= int(args.n_tokens)) return;
    const int token0 = r1 + int(simd_group) * ROWS_PER_SG;
    const bool token_group_active = QW3_PARTIAL_IQ_TILE(token0, args.n_tokens);
    threadgroup half *sa = (threadgroup half *)shmem;
    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
        sa, dextents<int32_t, 2>(STAGE_K, NR0));
    device SrcT *ptrB = (device SrcT *)x + args.in_offset;
    auto tB = tensor(ptrB,
                    dextents<int32_t, 2>(int(args.n_in), int(args.n_tokens)),
                    array<int, 2>({1, int(args.in_stride)}));
    matmul2d<matmul2d_descriptor(ROWS_PER_SG, NR0, NK, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<1>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<
        decltype(tB), decltype(tA), float>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i)
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    const int row = int(tid) >> 1;
    const int half_k = int(tid) & 1;
    const bool valid_row = r0 + row < int(args.n_out);
    device const uchar *wrow = weights + uint64_t(valid_row ? (r0 + row) : 0) * args.row_bytes;
    threadgroup half4 *sa4_base = (threadgroup half4 *)(sa + row * STAGE_K + half_k * 16);
    for (uint stage_k = 0u; stage_k < args.n_in; stage_k += STAGE_K) {
        if (valid_row) {
            device const uchar *blk = wrow + uint64_t(stage_k >> 8u) * 136ull;
            const float d = float(*((device const half *)blk));
            const ushort scales_h = *((device const ushort *)(blk + 2u));
            device const uchar *scales_l = blk + 4u;
            const uint ib0 = (stage_k & 255u) >> 5u;
            const bool hi = half_k != 0;
            for (uint sub = 0u; sub < 2u; ++sub) {
                const uint ib32 = ib0 + sub;
                const uint ls =
                    ((uint(scales_l[ib32 >> 1u]) >>
                      (4u * (ib32 & 1u))) & 15u) |
                    (((uint(scales_h) >> (2u * ib32)) & 3u) << 4u);
                const float dl = d * float(int(ls) - 32);
                device const uchar *q16 = scales_l + 4u + ib32 * 16u;
                const half4x4 values = qw3_iq4xs_dequant4x4(dl, q16, hi);
                threadgroup half4 *sa4 = sa4_base + sub * 8u;
                sa4[0] = values[0];
                sa4[1] = values[1];
                sa4[2] = values[2];
                sa4[3] = values[3];
            }
        } else {
            for (uint sub = 0u; sub < 2u; ++sub) {
                threadgroup half4 *sa4 = sa4_base + sub * 8u;
                sa4[0] = half4(0.0f); sa4[1] = half4(0.0f);
                sa4[2] = half4(0.0f); sa4[3] = half4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint sub_k = 0u; sub_k < STAGE_K; sub_k += NK) {
            auto mA = tA.slice(int(sub_k), 0);
            if (token_group_active) {
                auto mB = tB.slice(int(stage_k + sub_k), token0);
                mm.run(mB, mA, cT);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto tD = tensor(out + args.out_offset,
                    dextents<int32_t, 2>(int(args.n_out),
                                         int(args.n_tokens)),
                    array<int, 2>({1, int(args.out_stride)}));
    if (token_group_active) cT.store(tD.slice(r0, token0));
}
typedef decltype(qw3_matmul_iq4_xs_mpp_staged128_tpl<float>) qw3_matmul_iq4_xs_mpp_staged128_f32_t;
typedef decltype(qw3_matmul_iq4_xs_mpp_staged128_tpl<half>) qw3_matmul_iq4_xs_mpp_staged128_f16_t;
template [[host_name("qw3_matmul_iq4_xs_mpp_staged128")]] kernel qw3_matmul_iq4_xs_mpp_staged128_f32_t qw3_matmul_iq4_xs_mpp_staged128_tpl<float>;
template [[host_name("qw3_matmul_iq4_xs_mpp_staged128_f16")]] kernel qw3_matmul_iq4_xs_mpp_staged128_f16_t qw3_matmul_iq4_xs_mpp_staged128_tpl<half>;
#endif
kernel void qw3_moe_down_iq4_xs_prefill_mapped(constant qw3_moe_prefill_batch_args &args,
                                                 device const uchar *weights,
                                                 device const float *scratch,
                                                 device float *down_slots,
                                                 device const uint *counts,
                                                 device const int *pair_ids,
                                                 device const float *router_weights,
                                                 device const uint *block_ids,
                                                 threadgroup char *shmem [[threadgroup(0)]],
                                                 uint3 group [[threadgroup_position_in_grid]],
                                                 ushort tid [[thread_index_in_threadgroup]],
                                                 ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half *sa = (threadgroup half *)shmem;
    threadgroup half *sb = (threadgroup half *)(shmem + 4096);
    constexpr int NR0 = 64;
    constexpr int NR1 = 32;
    constexpr int NK = 32;
    constexpr int NL0 = NK / 16;
    constexpr int NL1 = NK / 8;
    uint r0u = group.y * NR0;
    uint expert = group.z;
    uint r1u = group.x * NR1;
    if (args.compact_blocks != 0u) {
        uint block = block_ids[group.x];
        expert = block & 255u;
        r1u = block >> 8u;
    }
    uint count = counts[expert];
    if (r0u >= args.n_embd || r1u >= count) return;
    int nr0 = int(min(uint(NR0), args.n_embd - r0u));
    int nr1 = int(min(uint(NR1), count - r1u));
    int lr0 = min(int(tid) / NL0, nr0 - 1);
    int lr1 = min(int(tid) / NL1, nr1 - 1);
    short il0 = short(tid % NL0);
    uint row = r0u + uint(lr0);
    uint map_base = expert * args.n_tokens + r1u;
    simdgroup_half8x8 ma[4];
    simdgroup_half8x8 mb[2];
    simdgroup_float8x8 mc[8];
    for (short i = 0; i < 8; i++) mc[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    for (uint loop_k = 0u; loop_k < args.n_ff; loop_k += NK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const uchar *wrow = weights + uint64_t(expert) * uint64_t(args.down_expert_bytes) + uint64_t(row) * uint64_t(args.down_row_bytes);
        uint il_base = (loop_k & 255u) >> 4u;
        uint block_k = loop_k >> 8u;
        device const uchar *blk = wrow + uint64_t(block_k) * 136ull;
        float d = float(*((device const half *)blk));
        ushort scales_h = *((device const ushort *)(blk + 2u));
        device const uchar *scales_l = blk + 4u;
        uint il = il_base + uint(il0);
        uint ib32 = il >> 1u;
        uint half_il = il & 1u;
        uint ls = ((uint(scales_l[ib32 >> 1u]) >> (4u * (ib32 & 1u))) & 15u) | (((uint(scales_h) >> (2u * ib32)) & 3u) << 4u);
        float dl = d * float(int(ls) - 32);
        device const uchar *q16 = scales_l + 4u + ib32 * 16u;
        bool hi = half_il != 0u;
        for (short i = 0; i < 16; i++) {
            uint k = loop_k + uint(16 * il0 + i);
            const short sx = short(2 * il0 + i / 8);
            const short sy = short((tid / NL0) / 8);
            const short lx = short((tid / NL0) % 8);
            const short ly = short(i % 8);
            const short ib = short(8 * sx + sy);
            *(sa + 64 * ib + 8 * ly + lx) = k < args.n_ff ? qw3_iq4xs_dequant16(dl, q16, hi, uint(i)) : half(0.0f);
        }
        int pid = pair_ids[map_base + uint(lr1)];
        uint token = uint(pid) / args.n_active;
        uint slot = uint(pid) - token * args.n_active;
        device const float *hidden = scratch + uint64_t(token) * uint64_t(args.stride) + uint64_t(args.hidden_offset) + uint64_t(slot) * uint64_t(args.n_ff) + uint64_t(loop_k);
        for (short i = 0; i < 8; i++) {
            const short sx = short(tid % NL1);
            const short sy = short((tid / NL1) / 8);
            const short lx = i;
            const short ly = short((tid / NL1) % 8);
            const short ib = short(4 * sx + sy);
            uint kk = uint(8 * sx + i);
            *(sb + 64 * ib + 8 * ly + lx) = (uint(lr1) < uint(nr1) && loop_k + kk < args.n_ff) ? half(hidden[kk]) : half(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half *lsma = sa + 4 * 64 * (sgitg % 2);
        threadgroup const half *lsmb = sb + 2 * 64 * (sgitg / 2);
        for (short ik = 0; ik < NK / 8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);
            for (short i = 0; i < 4; i++) simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            for (short i = 0; i < 2; i++) simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            for (short i = 0; i < 8; i++) simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4], mc[i]);
            lsma += 8 * 64;
            lsmb += 4 * 64;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *tmp = ((threadgroup float *)shmem) + 32 * (sgitg & 1) + (16 * (sgitg >> 1)) * NR0;
    for (short i = 0; i < 8; i++) simdgroup_store(mc[i], tmp + 8 * (i % 4) + 8 * NR0 * (i / 4), NR0, 0, false);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short j = short(sgitg); j < nr1; j += 4) {
        int pid = pair_ids[map_base + uint(j)];
        device float *dst = down_slots + uint64_t(uint(pid)) * uint64_t(args.n_embd) + uint64_t(r0u);
        threadgroup float *src = ((threadgroup float *)shmem) + int(j) * NR0;
        float scale = args.mid_preweighted != 0u ? 1.0f : router_weights[uint(pid)];
        int i = int(tid & 31u);
        device float4 *dst4 = (device float4 *)dst;
        threadgroup float4 *src4 = (threadgroup float4 *)src;
        for (; i < nr0 / 4; i += 32) dst4[i] = src4[i] * scale;
        i = 4 * (nr0 / 4) + int(tid & 31u);
        for (; i < nr0; i += 32) dst[i] = src[i] * scale;
    }
}
kernel void qw3_moe_down_iq4_xs_prefill_mapped_mid_f32(constant qw3_moe_prefill_batch_args &args,
                                                         device const uchar *weights,
                                                         device const float *mid,
                                                         device float *down_slots,
                                                         device const uint *counts,
                                                         device const int *pair_ids,
                                                         device const float *router_weights,
                                                         device const uint *block_ids,
                                                         threadgroup char *shmem [[threadgroup(0)]],
                                                         uint3 group [[threadgroup_position_in_grid]],
                                                         ushort tid [[thread_index_in_threadgroup]],
                                                         ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half *sa = (threadgroup half *)shmem;
    threadgroup half *sb = (threadgroup half *)(shmem + 4096);
    constexpr int NR0 = 64;
    constexpr int NR1 = 32;
    constexpr int NK = 32;
    constexpr int NL0 = NK / 16;
    constexpr int NL1 = NK / 8;
    uint r0u = group.y * NR0;
    uint expert = group.z;
    uint r1u = group.x * NR1;
    if (args.compact_blocks != 0u) {
        uint block = block_ids[group.x];
        expert = block & 255u;
        r1u = block >> 8u;
    }
    uint count = counts[expert];
    if (r0u >= args.n_embd || r1u >= count) return;
    int nr0 = int(min(uint(NR0), args.n_embd - r0u));
    int nr1 = int(min(uint(NR1), count - r1u));
    int lr0 = min(int(tid) / NL0, nr0 - 1);
    int lr1 = min(int(tid) / NL1, nr1 - 1);
    short il0 = short(tid % NL0);
    uint row = r0u + uint(lr0);
    uint map_base = expert * args.n_tokens + r1u;
    simdgroup_half8x8 ma[4];
    simdgroup_half8x8 mb[2];
    simdgroup_float8x8 mc[8];
    for (short i = 0; i < 8; i++) mc[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    for (uint loop_k = 0u; loop_k < args.n_ff; loop_k += NK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const uchar *wrow = weights + uint64_t(expert) * uint64_t(args.down_expert_bytes) + uint64_t(row) * uint64_t(args.down_row_bytes);
        uint il_base = (loop_k & 255u) >> 4u;
        uint block_k = loop_k >> 8u;
        device const uchar *blk = wrow + uint64_t(block_k) * 136ull;
        float d = float(*((device const half *)blk));
        ushort scales_h = *((device const ushort *)(blk + 2u));
        device const uchar *scales_l = blk + 4u;
        uint il = il_base + uint(il0);
        uint ib32 = il >> 1u;
        uint half_il = il & 1u;
        uint ls = ((uint(scales_l[ib32 >> 1u]) >> (4u * (ib32 & 1u))) & 15u) | (((uint(scales_h) >> (2u * ib32)) & 3u) << 4u);
        float dl = d * float(int(ls) - 32);
        device const uchar *q16 = scales_l + 4u + ib32 * 16u;
        bool hi = half_il != 0u;
        for (short i = 0; i < 16; i++) {
            uint k = loop_k + uint(16 * il0 + i);
            const short sx = short(2 * il0 + i / 8);
            const short sy = short((tid / NL0) / 8);
            const short lx = short((tid / NL0) % 8);
            const short ly = short(i % 8);
            const short ib = short(8 * sx + sy);
            *(sa + 64 * ib + 8 * ly + lx) = k < args.n_ff ? qw3_iq4xs_dequant16(dl, q16, hi, uint(i)) : half(0.0f);
        }
        int pid = pair_ids[map_base + uint(lr1)];
        device const float *hidden = mid + uint64_t(uint(pid)) * uint64_t(args.n_ff) + uint64_t(loop_k);
        for (short i = 0; i < 8; i++) {
            const short sx = short(tid % NL1);
            const short sy = short((tid / NL1) / 8);
            const short lx = i;
            const short ly = short((tid / NL1) % 8);
            const short ib = short(4 * sx + sy);
            uint kk = uint(8 * sx + i);
            *(sb + 64 * ib + 8 * ly + lx) = (uint(lr1) < uint(nr1) && loop_k + kk < args.n_ff) ? half(hidden[kk]) : half(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half *lsma = sa + 4 * 64 * (sgitg % 2);
        threadgroup const half *lsmb = sb + 2 * 64 * (sgitg / 2);
        for (short ik = 0; ik < NK / 8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);
            for (short i = 0; i < 4; i++) simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            for (short i = 0; i < 2; i++) simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            for (short i = 0; i < 8; i++) simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4], mc[i]);
            lsma += 8 * 64;
            lsmb += 4 * 64;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *tmp = ((threadgroup float *)shmem) + 32 * (sgitg & 1) + (16 * (sgitg >> 1)) * NR0;
    for (short i = 0; i < 8; i++) simdgroup_store(mc[i], tmp + 8 * (i % 4) + 8 * NR0 * (i / 4), NR0, 0, false);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short j = short(sgitg); j < nr1; j += 4) {
        int pid = pair_ids[map_base + uint(j)];
        device float *dst = down_slots + uint64_t(uint(pid)) * uint64_t(args.n_embd) + uint64_t(r0u);
        threadgroup float *src = ((threadgroup float *)shmem) + int(j) * NR0;
        float scale = router_weights[uint(pid)];
        int i = int(tid & 31u);
        device float4 *dst4 = (device float4 *)dst;
        threadgroup float4 *src4 = (threadgroup float4 *)src;
        for (; i < nr0 / 4; i += 32) dst4[i] = src4[i] * scale;
        i = 4 * (nr0 / 4) + int(tid & 31u);
        for (; i < nr0; i += 32) dst[i] = src[i] * scale;
    }
}
#ifdef QW3_METAL_HAS_TENSOR
kernel void qw3_moe_down_iq4_xs_prefill_mapped_mid_f32_mpp(constant qw3_moe_prefill_batch_args &args,
                                                             device const uchar *weights,
                                                             device const float *mid,
                                                             device float *down_slots,
                                                             device const uint *counts,
                                                             device const int *pair_ids,
                                                             device const float *router_weights,
                                                             device const uint *block_ids,
                                                             threadgroup char *shmem [[threadgroup(0)]],
                                                             uint3 group [[threadgroup_position_in_grid]],
                                                             ushort tid [[thread_index_in_threadgroup]],
                                                             ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half *sa = (threadgroup half *)shmem;
    threadgroup half *sb = (threadgroup half *)(shmem + 4096);
    threadgroup float *sc = (threadgroup float *)shmem;
    constexpr int NR0 = 64;
    constexpr int NR1 = 32;
    constexpr int NK = 32;
    constexpr int NL0 = NK / 16;
    constexpr int NL1 = NK / 8;
    uint r0u = group.y * NR0;
    uint expert = group.z;
    uint r1u = group.x * NR1;
    if (args.compact_blocks != 0u) {
        uint block = block_ids[group.x];
        expert = block & 255u;
        r1u = block >> 8u;
    }
    uint count = counts[expert];
    if (r0u >= args.n_embd || r1u >= count) return;
    int nr0 = int(min(uint(NR0), args.n_embd - r0u));
    int nr1 = int(min(uint(NR1), count - r1u));
    int lr0 = min(int(tid) / NL0, nr0 - 1);
    int lr1 = min(int(tid) / NL1, nr1 - 1);
    short il0 = short(tid % NL0);
    uint row = r0u + uint(lr0);
    uint map_base = expert * args.n_tokens + r1u;
    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa, dextents<int32_t, 2>(NK, NR0));
    auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sb, dextents<int32_t, 2>(NR1, NK));
    matmul2d<matmul2d_descriptor(NR1, NR0, NK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> mm;
    auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    for (uint loop_k = 0u; loop_k < args.n_ff; loop_k += NK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const uchar *wrow = weights + uint64_t(expert) * uint64_t(args.down_expert_bytes) + uint64_t(row) * uint64_t(args.down_row_bytes);
        uint il_base = (loop_k & 255u) >> 4u;
        uint block_k = loop_k >> 8u;
        device const uchar *blk = wrow + uint64_t(block_k) * 136ull;
        float d = float(*((device const half *)blk));
        ushort scales_h = *((device const ushort *)(blk + 2u));
        device const uchar *scales_l = blk + 4u;
        uint il = il_base + uint(il0);
        uint ib32 = il >> 1u;
        uint half_il = il & 1u;
        uint ls = ((uint(scales_l[ib32 >> 1u]) >> (4u * (ib32 & 1u))) & 15u) | (((uint(scales_h) >> (2u * ib32)) & 3u) << 4u);
        float dl = d * float(int(ls) - 32);
        device const uchar *q16 = scales_l + 4u + ib32 * 16u;
        bool hi = half_il != 0u;
        half4x4 w4 = qw3_iq4xs_dequant4x4(dl, q16, hi);
        for (short i = 0; i < 16; i++) {
            const short sx = short(2 * il0 + i / 8);
            const short sy = short((tid / NL0) / 8);
            const short lx = short(i % 8);
            const short ly = short((tid / NL0) % 8);
            *(sa + NK * (8 * sy + ly) + 8 * sx + lx) = w4[i / 4][i & 3];
        }
        int pid = pair_ids[map_base + uint(lr1)];
        device const float *hidden = mid + uint64_t(uint(pid)) * uint64_t(args.n_ff) + uint64_t(loop_k);
        for (short i = 0; i < 8; i++) {
            const short sx = short(tid % NL1);
            const short sy = short((tid / NL1) / 8);
            const short lx = i;
            const short ly = short((tid / NL1) % 8);
            uint kk = uint(8 * sx + i);
            *(sb + NK * (8 * sy + ly) + 8 * sx + lx) = half(hidden[kk]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(0, 0);
        auto sB = tB.slice(0, 0);
        mm.run(sB, sA, cT);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc, dextents<int32_t, 2>(NR0, NR1));
    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short j = short(sgitg); j < nr1; j += 4) {
        int pid = pair_ids[map_base + uint(j)];
        device float *dst = down_slots + uint64_t(uint(pid)) * uint64_t(args.n_embd) + uint64_t(r0u);
        threadgroup float *src = sc + int(j) * NR0;
        float scale = args.mid_preweighted != 0u ? 1.0f : router_weights[uint(pid)];
        int i = int(tid & 31u);
        device float4 *dst4 = (device float4 *)dst;
        threadgroup float4 *src4 = (threadgroup float4 *)src;
        for (; i < nr0 / 4; i += 32) dst4[i] = src4[i] * scale;
        i = 4 * (nr0 / 4) + int(tid & 31u);
        for (; i < nr0; i += 32) dst[i] = src[i] * scale;
    }
}
#endif
#ifdef QW3_METAL_HAS_TENSOR
kernel void qw3_moe_down_iq4_xs_prefill_mapped_f16_mpp(constant qw3_moe_prefill_batch_args &args,
                                                         device const uchar *weights,
                                                         device const half *mid,
                                                         device float *down_slots,
                                                         device const uint *counts,
                                                         device const int *pair_ids,
                                                         device const float *router_weights,
                                                         device const uint *block_ids,
                                                         threadgroup char *shmem [[threadgroup(0)]],
                                                         uint3 group [[threadgroup_position_in_grid]],
                                                         ushort tid [[thread_index_in_threadgroup]],
                                                         ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half *sa = (threadgroup half *)shmem;
    threadgroup half *sb = (threadgroup half *)(shmem + 4096);
    threadgroup float *sc = (threadgroup float *)shmem;
    constexpr int NR0 = 64;
    constexpr int NR1 = 32;
    constexpr int NK = 32;
    constexpr int NL0 = NK / 16;
    constexpr int NL1 = NK / 8;
    uint r0u = group.y * NR0;
    uint expert = group.z;
    uint r1u = group.x * NR1;
    if (args.compact_blocks != 0u) {
        uint block = block_ids[group.x];
        expert = block & 255u;
        r1u = block >> 8u;
    }
    uint count = counts[expert];
    if (r0u >= args.n_embd || r1u >= count) return;
    int nr0 = int(min(uint(NR0), args.n_embd - r0u));
    int nr1 = int(min(uint(NR1), count - r1u));
    int lr0 = min(int(tid) / NL0, nr0 - 1);
    int lr1 = min(int(tid) / NL1, nr1 - 1);
    short il0 = short(tid % NL0);
    uint row = r0u + uint(lr0);
    uint map_base = expert * args.n_tokens + r1u;
    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa, dextents<int32_t, 2>(NK, NR0));
    auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sb, dextents<int32_t, 2>(NR1, NK));
    matmul2d<matmul2d_descriptor(NR1, NR0, NK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> mm;
    auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    for (uint loop_k = 0u; loop_k < args.n_ff; loop_k += NK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const uchar *wrow = weights + uint64_t(expert) * uint64_t(args.down_expert_bytes) + uint64_t(row) * uint64_t(args.down_row_bytes);
        uint il_base = (loop_k & 255u) >> 4u;
        uint block_k = loop_k >> 8u;
        device const uchar *blk = wrow + uint64_t(block_k) * 136ull;
        float d = float(*((device const half *)blk));
        ushort scales_h = *((device const ushort *)(blk + 2u));
        device const uchar *scales_l = blk + 4u;
        uint il = il_base + uint(il0);
        uint ib32 = il >> 1u;
        uint half_il = il & 1u;
        uint ls = ((uint(scales_l[ib32 >> 1u]) >> (4u * (ib32 & 1u))) & 15u) | (((uint(scales_h) >> (2u * ib32)) & 3u) << 4u);
        float dl = d * float(int(ls) - 32);
        device const uchar *q16 = scales_l + 4u + ib32 * 16u;
        bool hi = half_il != 0u;
        for (short i = 0; i < 16; i++) {
            const short sx = short(2 * il0 + i / 8);
            const short sy = short((tid / NL0) / 8);
            const short lx = short(i % 8);
            const short ly = short((tid / NL0) % 8);
            *(sa + NK * (8 * sy + ly) + 8 * sx + lx) = qw3_iq4xs_dequant16(dl, q16, hi, uint(i));
        }
        int pid = pair_ids[map_base + uint(lr1)];
        device const half *hidden = mid + uint64_t(uint(pid)) * uint64_t(args.n_ff) + uint64_t(loop_k);
        for (short i = 0; i < 8; i++) {
            const short sx = short(tid % NL1);
            const short sy = short((tid / NL1) / 8);
            const short lx = i;
            const short ly = short((tid / NL1) % 8);
            uint kk = uint(8 * sx + i);
            *(sb + NK * (8 * sy + ly) + 8 * sx + lx) = hidden[kk];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(0, 0);
        auto sB = tB.slice(0, 0);
        mm.run(sB, sA, cT);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc, dextents<int32_t, 2>(NR0, NR1));
    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short j = short(sgitg); j < nr1; j += 4) {
        int pid = pair_ids[map_base + uint(j)];
        device float *dst = down_slots + uint64_t(uint(pid)) * uint64_t(args.n_embd) + uint64_t(r0u);
        threadgroup float *src = sc + int(j) * NR0;
        float scale = router_weights[uint(pid)];
        int i = int(tid & 31u);
        device float4 *dst4 = (device float4 *)dst;
        threadgroup float4 *src4 = (threadgroup float4 *)src;
        for (; i < nr0 / 4; i += 32) dst4[i] = src4[i] * scale;
        i = 4 * (nr0 / 4) + int(tid & 31u);
        for (; i < nr0; i += 32) dst[i] = src[i] * scale;
    }
}
#endif
kernel void qw3_moe_down_iq4_xs_prefill_mapped_f16(constant qw3_moe_prefill_batch_args &args,
                                                     device const uchar *weights,
                                                     device const half *mid,
                                                     device float *down_slots,
                                                     device const uint *counts,
                                                     device const int *pair_ids,
                                                     device const float *router_weights,
                                                     device const uint *block_ids,
                                                     threadgroup char *shmem [[threadgroup(0)]],
                                                     uint3 group [[threadgroup_position_in_grid]],
                                                     ushort tid [[thread_index_in_threadgroup]],
                                                     ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half *sa = (threadgroup half *)shmem;
    threadgroup half *sb = (threadgroup half *)(shmem + 4096);
    constexpr int NR0 = 64;
    constexpr int NR1 = 32;
    constexpr int NK = 32;
    constexpr int NL0 = NK / 16;
    constexpr int NL1 = NK / 8;
    uint r0u = group.y * NR0;
    uint expert = group.z;
    uint r1u = group.x * NR1;
    if (args.compact_blocks != 0u) {
        uint block = block_ids[group.x];
        expert = block & 255u;
        r1u = block >> 8u;
    }
    uint count = counts[expert];
    if (r0u >= args.n_embd || r1u >= count) return;
    int nr0 = int(min(uint(NR0), args.n_embd - r0u));
    int nr1 = int(min(uint(NR1), count - r1u));
    int lr0 = min(int(tid) / NL0, nr0 - 1);
    int lr1 = min(int(tid) / NL1, nr1 - 1);
    short il0 = short(tid % NL0);
    uint row = r0u + uint(lr0);
    uint map_base = expert * args.n_tokens + r1u;
    simdgroup_half8x8 ma[4];
    simdgroup_half8x8 mb[2];
    simdgroup_float8x8 mc[8];
    for (short i = 0; i < 8; i++) mc[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    for (uint loop_k = 0u; loop_k < args.n_ff; loop_k += NK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const uchar *wrow = weights + uint64_t(expert) * uint64_t(args.down_expert_bytes) + uint64_t(row) * uint64_t(args.down_row_bytes);
        uint il_base = (loop_k & 255u) >> 4u;
        uint block_k = loop_k >> 8u;
        device const uchar *blk = wrow + uint64_t(block_k) * 136ull;
        float d = float(*((device const half *)blk));
        ushort scales_h = *((device const ushort *)(blk + 2u));
        device const uchar *scales_l = blk + 4u;
        uint il = il_base + uint(il0);
        uint ib32 = il >> 1u;
        uint half_il = il & 1u;
        uint ls = ((uint(scales_l[ib32 >> 1u]) >> (4u * (ib32 & 1u))) & 15u) | (((uint(scales_h) >> (2u * ib32)) & 3u) << 4u);
        float dl = d * float(int(ls) - 32);
        device const uchar *q16 = scales_l + 4u + ib32 * 16u;
        bool hi = half_il != 0u;
        for (short i = 0; i < 16; i++) {
            uint k = loop_k + uint(16 * il0 + i);
            const short sx = short(2 * il0 + i / 8);
            const short sy = short((tid / NL0) / 8);
            const short lx = short((tid / NL0) % 8);
            const short ly = short(i % 8);
            const short ib = short(8 * sx + sy);
            *(sa + 64 * ib + 8 * ly + lx) = k < args.n_ff ? qw3_iq4xs_dequant16(dl, q16, hi, uint(i)) : half(0.0f);
        }
        int pid = pair_ids[map_base + uint(lr1)];
        device const half *hidden = mid + uint64_t(uint(pid)) * uint64_t(args.n_ff) + uint64_t(loop_k);
        for (short i = 0; i < 8; i++) {
            const short sx = short(tid % NL1);
            const short sy = short((tid / NL1) / 8);
            const short lx = i;
            const short ly = short((tid / NL1) % 8);
            const short ib = short(4 * sx + sy);
            uint kk = uint(8 * sx + i);
            *(sb + 64 * ib + 8 * ly + lx) = (uint(lr1) < uint(nr1) && loop_k + kk < args.n_ff) ? hidden[kk] : half(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half *lsma = sa + 4 * 64 * (sgitg % 2);
        threadgroup const half *lsmb = sb + 2 * 64 * (sgitg / 2);
        for (short ik = 0; ik < NK / 8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);
            for (short i = 0; i < 4; i++) simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            for (short i = 0; i < 2; i++) simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            for (short i = 0; i < 8; i++) simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4], mc[i]);
            lsma += 8 * 64;
            lsmb += 4 * 64;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *tmp = ((threadgroup float *)shmem) + 32 * (sgitg & 1) + (16 * (sgitg >> 1)) * NR0;
    for (short i = 0; i < 8; i++) simdgroup_store(mc[i], tmp + 8 * (i % 4) + 8 * NR0 * (i / 4), NR0, 0, false);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short j = short(sgitg); j < nr1; j += 4) {
        int pid = pair_ids[map_base + uint(j)];
        device float *dst = down_slots + uint64_t(uint(pid)) * uint64_t(args.n_embd) + uint64_t(r0u);
        threadgroup float *src = ((threadgroup float *)shmem) + int(j) * NR0;
        float scale = router_weights[uint(pid)];
        int i = int(tid & 31u);
        device float4 *dst4 = (device float4 *)dst;
        threadgroup float4 *src4 = (threadgroup float4 *)src;
        for (; i < nr0 / 4; i += 32) dst4[i] = src4[i] * scale;
        i = 4 * (nr0 / 4) + int(tid & 31u);
        for (; i < nr0; i += 32) dst[i] = src[i] * scale;
    }
}
inline half qw3_q6k_dequant_k(device const uchar *row, uint k) {
    uint block = k >> 8u;
    uint local = k & 255u;
    device const uchar *blk = row + uint64_t(block) * 210ull;
    uint half_block = local >> 7u;
    uint rem = local & 127u;
    uint seg = rem >> 5u;
    uint l = rem & 31u;
    device const uchar *ql = blk + half_block * 64u;
    device const uchar *qh = blk + 128u + half_block * 32u;
    device const char *sc = (device const char *)(blk + 192u + half_block * 8u);
    ushort dbits = ushort(blk[208u]) | (ushort(blk[209u]) << 8u);
    float d = qw3_f16_to_f32(dbits);
    uint is = l >> 4u;
    int q = 0;
    int s = 0;
    if (seg == 0u) {
        q = int((uint(ql[l]) & 15u) | (((uint(qh[l]) >> 0u) & 3u) << 4u)) - 32;
        s = int(sc[is + 0u]);
    } else if (seg == 1u) {
        q = int((uint(ql[l + 32u]) & 15u) | (((uint(qh[l]) >> 2u) & 3u) << 4u)) - 32;
        s = int(sc[is + 2u]);
    } else if (seg == 2u) {
        q = int((uint(ql[l]) >> 4u) | (((uint(qh[l]) >> 4u) & 3u) << 4u)) - 32;
        s = int(sc[is + 4u]);
    } else {
        q = int((uint(ql[l + 32u]) >> 4u) | (((uint(qh[l]) >> 6u) & 3u) << 4u)) - 32;
        s = int(sc[is + 6u]);
    }
    return half(d * float(s) * float(q));
}
#ifdef QW3_METAL_HAS_TENSOR
kernel void qw3_moe_down_q6_k_prefill_mapped_mpp(constant qw3_moe_prefill_batch_args &args,
                                                     device const uchar *weights,
                                                     device const float *scratch,
                                                     device float *down_slots,
                                                     device const uint *counts,
                                                     device const int *pair_ids,
                                                     device const float *router_weights,
                                                     device const uint *block_ids,
                                                     threadgroup char *shmem [[threadgroup(0)]],
                                                     uint3 group [[threadgroup_position_in_grid]],
                                                     ushort tid [[thread_index_in_threadgroup]],
                                                     ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half *sa = (threadgroup half *)shmem;
    threadgroup half *sb = (threadgroup half *)(shmem + 4096);
    threadgroup float *sc = (threadgroup float *)shmem;
    constexpr int NR0 = 64;
    constexpr int NR1 = 32;
    constexpr int NK = 32;
    constexpr int NL0 = NK / 16;
    constexpr int NL1 = NK / 8;
    uint r0u = group.y * NR0;
    uint expert = group.z;
    uint r1u = group.x * NR1;
    if (args.compact_blocks != 0u) {
        uint block = block_ids[group.x];
        expert = block & 255u;
        r1u = block >> 8u;
    }
    uint count = counts[expert];
    if (r0u >= args.n_embd || r1u >= count) return;
    int nr0 = int(min(uint(NR0), args.n_embd - r0u));
    int nr1 = int(min(uint(NR1), count - r1u));
    int lr0 = min(int(tid) / NL0, nr0 - 1);
    int lr1 = min(int(tid) / NL1, nr1 - 1);
    short il0 = short(tid % NL0);
    uint row = r0u + uint(lr0);
    uint map_base = expert * args.n_tokens + r1u;
    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa, dextents<int32_t, 2>(NK, NR0));
    auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sb, dextents<int32_t, 2>(NR1, NK));
    matmul2d<matmul2d_descriptor(NR1, NR0, NK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> mm;
    auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    for (uint loop_k = 0u; loop_k < args.n_ff; loop_k += NK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const uchar *wrow = weights + uint64_t(expert) * uint64_t(args.down_expert_bytes) + uint64_t(row) * uint64_t(args.down_row_bytes);
        uint k_base = loop_k + uint(16 * il0);
        const short sy_a = short((tid / NL0) / 8);
        const short ly_a = short((tid / NL0) % 8);
        uint block = k_base >> 8u;
        uint local_base = k_base & 255u;
        device const uchar *blk = wrow + uint64_t(block) * 210ull;
        uint half_block = local_base >> 7u;
        uint rem_base = local_base & 127u;
        uint seg = rem_base >> 5u;
        uint l_base = rem_base & 31u;
        device const uchar *ql = blk + half_block * 64u;
        device const uchar *qh = blk + 128u + half_block * 32u;
        device const char *qsc = (device const char *)(blk + 192u + half_block * 8u);
        ushort dbits = ushort(blk[208u]) | (ushort(blk[209u]) << 8u);
        float dscale = qw3_f16_to_f32(dbits);
        uint is = l_base >> 4u;
        int scale = int(qsc[is + 2u * seg]);
        for (short i = 0; i < 16; i++) {
            uint l = l_base + uint(i);
            int q;
            if (seg == 0u) {
                q = int((uint(ql[l]) & 15u) | (((uint(qh[l]) >> 0u) & 3u) << 4u)) - 32;
            } else if (seg == 1u) {
                q = int((uint(ql[l + 32u]) & 15u) | (((uint(qh[l]) >> 2u) & 3u) << 4u)) - 32;
            } else if (seg == 2u) {
                q = int((uint(ql[l]) >> 4u) | (((uint(qh[l]) >> 4u) & 3u) << 4u)) - 32;
            } else {
                q = int((uint(ql[l + 32u]) >> 4u) | (((uint(qh[l]) >> 6u) & 3u) << 4u)) - 32;
            }
            const short sx = short(2 * il0 + i / 8);
            const short lx = short(i % 8);
            *(sa + NK * (8 * sy_a + ly_a) + 8 * sx + lx) = half(dscale * float(scale) * float(q));
        }
        int pid = pair_ids[map_base + uint(lr1)];
        uint token = uint(pid) / args.n_active;
        uint slot = uint(pid) - token * args.n_active;
        device const float *hidden = scratch + uint64_t(token) * uint64_t(args.stride) + uint64_t(args.hidden_offset) + uint64_t(slot) * uint64_t(args.n_ff) + uint64_t(loop_k);
        for (short i = 0; i < 8; i++) {
            const short sx = short(tid % NL1);
            const short sy = short((tid / NL1) / 8);
            const short lx = i;
            const short ly = short((tid / NL1) % 8);
            uint kk = uint(8 * sx + i);
            *(sb + NK * (8 * sy + ly) + 8 * sx + lx) = half(hidden[kk]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(0, 0);
        auto sB = tB.slice(0, 0);
        mm.run(sB, sA, cT);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc, dextents<int32_t, 2>(NR0, NR1));
    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short j = short(sgitg); j < nr1; j += 4) {
        int pid = pair_ids[map_base + uint(j)];
        device float *dst = down_slots + uint64_t(uint(pid)) * uint64_t(args.n_embd) + uint64_t(r0u);
        threadgroup float *src = sc + int(j) * NR0;
        float scale = router_weights[uint(pid)];
        int i = int(tid & 31u);
        device float4 *dst4 = (device float4 *)dst;
        threadgroup float4 *src4 = (threadgroup float4 *)src;
        for (; i < nr0 / 4; i += 32) dst4[i] = src4[i] * scale;
        i = 4 * (nr0 / 4) + int(tid & 31u);
        for (; i < nr0; i += 32) dst[i] = src[i] * scale;
    }
}
#endif
kernel void qw3_moe_down_q6_k_prefill_mapped(constant qw3_moe_prefill_batch_args &args,
                                                device const uchar *weights,
                                                device const float *scratch,
                                                device float *down_slots,
                                                device const uint *counts,
                                                device const int *pair_ids,
                                                device const float *router_weights,
                                                device const uint *block_ids,
                                                threadgroup char *shmem [[threadgroup(0)]],
                                                uint3 group [[threadgroup_position_in_grid]],
                                                ushort tid [[thread_index_in_threadgroup]],
                                                ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half *sa = (threadgroup half *)shmem;
    threadgroup half *sb = (threadgroup half *)(shmem + 4096);
    constexpr int NR0 = 64;
    constexpr int NR1 = 32;
    constexpr int NK = 32;
    constexpr int NL0 = NK / 16;
    constexpr int NL1 = NK / 8;
    uint r0u = group.y * NR0;
    uint expert = group.z;
    uint r1u = group.x * NR1;
    if (args.compact_blocks != 0u) {
        uint block = block_ids[group.x];
        expert = block & 255u;
        r1u = block >> 8u;
    }
    uint count = counts[expert];
    if (r0u >= args.n_embd || r1u >= count) return;
    int nr0 = int(min(uint(NR0), args.n_embd - r0u));
    int nr1 = int(min(uint(NR1), count - r1u));
    int lr0 = min(int(tid) / NL0, nr0 - 1);
    int lr1 = min(int(tid) / NL1, nr1 - 1);
    short il0 = short(tid % NL0);
    uint row = r0u + uint(lr0);
    uint map_base = expert * args.n_tokens + r1u;
    simdgroup_half8x8 ma[4];
    simdgroup_half8x8 mb[2];
    simdgroup_float8x8 mc[8];
    for (short i = 0; i < 8; i++) mc[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    for (uint loop_k = 0u; loop_k < args.n_ff; loop_k += NK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const uchar *wrow = weights + uint64_t(expert) * uint64_t(args.down_expert_bytes) + uint64_t(row) * uint64_t(args.down_row_bytes);
        for (short i = 0; i < 16; i++) {
            uint k = loop_k + uint(16 * il0 + i);
            const short sx = short(2 * il0 + i / 8);
            const short sy = short((tid / NL0) / 8);
            const short lx = short((tid / NL0) % 8);
            const short ly = short(i % 8);
            const short ib = short(8 * sx + sy);
            *(sa + 64 * ib + 8 * ly + lx) = k < args.n_ff ? qw3_q6k_dequant_k(wrow, k) : half(0.0f);
        }
        int pid = pair_ids[map_base + uint(lr1)];
        uint token = uint(pid) / args.n_active;
        uint slot = uint(pid) - token * args.n_active;
        device const float *hidden = scratch + uint64_t(token) * uint64_t(args.stride) + uint64_t(args.hidden_offset) + uint64_t(slot) * uint64_t(args.n_ff) + uint64_t(loop_k);
        for (short i = 0; i < 8; i++) {
            const short sx = short(tid % NL1);
            const short sy = short((tid / NL1) / 8);
            const short lx = i;
            const short ly = short((tid / NL1) % 8);
            const short ib = short(4 * sx + sy);
            uint kk = uint(8 * sx + i);
            *(sb + 64 * ib + 8 * ly + lx) = (uint(lr1) < uint(nr1) && loop_k + kk < args.n_ff) ? half(hidden[kk]) : half(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half *lsma = sa + 4 * 64 * (sgitg % 2);
        threadgroup const half *lsmb = sb + 2 * 64 * (sgitg / 2);
        for (short ik = 0; ik < NK / 8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);
            for (short i = 0; i < 4; i++) simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            for (short i = 0; i < 2; i++) simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            for (short i = 0; i < 8; i++) simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4], mc[i]);
            lsma += 8 * 64;
            lsmb += 4 * 64;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *tmp = ((threadgroup float *)shmem) + 32 * (sgitg & 1) + (16 * (sgitg >> 1)) * NR0;
    for (short i = 0; i < 8; i++) simdgroup_store(mc[i], tmp + 8 * (i % 4) + 8 * NR0 * (i / 4), NR0, 0, false);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short j = short(sgitg); j < nr1; j += 4) {
        int pid = pair_ids[map_base + uint(j)];
        device float *dst = down_slots + uint64_t(uint(pid)) * uint64_t(args.n_embd) + uint64_t(r0u);
        threadgroup float *src = ((threadgroup float *)shmem) + int(j) * NR0;
        float scale = router_weights[uint(pid)];
        int i = int(tid & 31u);
        device float4 *dst4 = (device float4 *)dst;
        threadgroup float4 *src4 = (threadgroup float4 *)src;
        for (; i < nr0 / 4; i += 32) dst4[i] = src4[i] * scale;
        i = 4 * (nr0 / 4) + int(tid & 31u);
        for (; i < nr0; i += 32) dst[i] = src[i] * scale;
    }
}
struct qw3_moe_down_slot_reduce_args { uint n_tokens; uint n_active; uint n_embd; };
kernel void qw3_moe_down_prefill_reduce_slots(constant qw3_moe_down_slot_reduce_args &args,
                                             device const float *down_slots,
                                             device const float *router_weights,
                                             device float *x0,
                                             uint gid [[thread_position_in_grid]]) {
    uint total = args.n_tokens * args.n_embd;
    if (gid >= total) return;
    uint token = gid / args.n_embd;
    uint row = gid - token * args.n_embd;
    float sum = 0.0f;
    for (uint slot = 0u; slot < args.n_active; slot++) {
        uint pair = token * args.n_active + slot;
        sum += down_slots[uint64_t(pair) * uint64_t(args.n_embd) + row];
    }
    x0[uint64_t(token) * uint64_t(args.n_embd) + row] += sum;
}
kernel void qw3_matvec_iq3_s_expert_slot(constant qw3_expert_slot_args &args,
                                         device const uchar *weights,
                                         device const float *x,
                                         device float *out,
                                         device const ushort *kgrid,
                                         device const int *ids,
                                         threadgroup float *sh,
                                         uint row [[threadgroup_position_in_grid]],
                                         ushort tid [[thread_index_in_threadgroup]],
                                         ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                         ushort lane [[thread_index_in_simdgroup]],
                                         ushort nt [[threads_per_threadgroup]]) {
    if (row >= args.n_out) return;
    uint expert = uint(ids[args.slot]);
    device const uchar *wr = weights + uint64_t(expert) * uint64_t(args.expert_bytes) + uint64_t(row) * uint64_t(args.row_bytes);
    float sum = 0.0f;
    uint n_blocks = args.n_in / 256u;
    for (uint b = tid; b < n_blocks; b += nt) {
        device const uchar *blk = wr + uint64_t(b) * 110ull;
        half d = *((device const half *)blk);
        device const uchar *qs = blk + 2;
        device const uchar *qh = qs + 64;
        device const uchar *signs = qh + 8;
        device const uchar *scales = signs + 32;
        device const float *xx = x + uint64_t(b) * 256ull;
        uint xo = 0;
        for (uint ib32 = 0; ib32 < 8u; ib32 += 2u) {
            float db1 = float(d) * float(1u + 2u * (uint(scales[ib32 / 2u]) & 15u));
            float db2 = float(d) * float(1u + 2u * (uint(scales[ib32 / 2u]) >> 4u));
            uchar qh0 = qh[0]; uchar qh1 = qh[1];
            for (uint l = 0; l < 4u; l++) {
                uint idx1 = uint(qs[2u * l + 0u]) | ((uint(qh0) << (8u - 2u * l)) & 256u);
                uint idx2 = uint(qs[2u * l + 1u]) | ((uint(qh0) << (7u - 2u * l)) & 256u);
                uchar s = signs[l];
                for (uint j = 0; j < 4u; j++) {
                    float sign1 = (uint(s) & (1u << j)) ? -1.0f : 1.0f;
                    float sign2 = (uint(s) & (1u << (j + 4u))) ? -1.0f : 1.0f;
                    sum += db1 * qw3_iq3s_grid_val(kgrid, idx1, j) * sign1 * xx[xo + j + 0u];
                    sum += db1 * qw3_iq3s_grid_val(kgrid, idx2, j) * sign2 * xx[xo + j + 4u];
                }
                xo += 8u;
            }
            qs += 8; signs += 4;
            for (uint l = 0; l < 4u; l++) {
                uint idx1 = uint(qs[2u * l + 0u]) | ((uint(qh1) << (8u - 2u * l)) & 256u);
                uint idx2 = uint(qs[2u * l + 1u]) | ((uint(qh1) << (7u - 2u * l)) & 256u);
                uchar s = signs[l];
                for (uint j = 0; j < 4u; j++) {
                    float sign1 = (uint(s) & (1u << j)) ? -1.0f : 1.0f;
                    float sign2 = (uint(s) & (1u << (j + 4u))) ? -1.0f : 1.0f;
                    sum += db2 * qw3_iq3s_grid_val(kgrid, idx1, j) * sign1 * xx[xo + j + 0u];
                    sum += db2 * qw3_iq3s_grid_val(kgrid, idx2, j) * sign2 * xx[xo + j + 4u];
                }
                xo += 8u;
            }
            qh += 2; qs += 8; signs += 4;
        }
    }
    sum = simd_sum(sum);
    if (lane == 0) sh[simd_idx] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = lane < 32 ? sh[lane] : 0.0f;
    sum = simd_sum(sum);
    if (tid == 0) out[row] = sum;
}
kernel void qw3_matvec_iq4_xs_expert_slot(constant qw3_expert_slot_args &args,
                                           device const uchar *weights,
                                           device const float *x,
                                           device float *out,
                                           device const int *ids,
                                           threadgroup float *sh,
                                           uint row [[threadgroup_position_in_grid]],
                                           ushort tid [[thread_index_in_threadgroup]],
                                           ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                           ushort lane [[thread_index_in_simdgroup]],
                                           ushort nt [[threads_per_threadgroup]]) {
    if (row >= args.n_out) return;
    uint expert = uint(ids[args.slot]);
    device const uchar *wr = weights + uint64_t(expert) * uint64_t(args.expert_bytes) + uint64_t(row) * uint64_t(args.row_bytes);
    float sum = 0.0f;
    uint n_blocks = args.n_in / 256u;
    for (uint b = tid; b < n_blocks; b += nt) {
        device const uchar *blk = wr + uint64_t(b) * 136ull;
        half d = *((device const half *)blk);
        ushort scales_h = *((device const ushort *)(blk + 2));
        device const uchar *scales_l = blk + 4;
        device const uchar *qs = scales_l + 4;
        device const float *xx = x + uint64_t(b) * 256ull;
        for (uint ib = 0; ib < 8u; ib++) {
            uint ls = ((uint(scales_l[ib / 2u]) >> (4u * (ib & 1u))) & 15u) | (((uint(scales_h) >> (2u * ib)) & 3u) << 4u);
            float dl = float(d) * float(int(ls) - 32);
            device const uchar *q = qs + ib * 16u;
            device const float *xg = xx + ib * 32u;
            for (uint j = 0; j < 16u; j++) { uchar v = q[j]; sum += dl * qw3_iq4nl_val(uint(v) & 15u) * xg[j]; sum += dl * qw3_iq4nl_val(uint(v) >> 4u) * xg[j + 16u]; }
        }
    }
    sum = simd_sum(sum); if (lane == 0) sh[simd_idx] = sum; threadgroup_barrier(mem_flags::mem_threadgroup); sum = lane < 32 ? sh[lane] : 0.0f; sum = simd_sum(sum); if (tid == 0) out[row] = sum;
}
kernel void qw3_matvec_iq4_xs_expert_slot_fast(constant qw3_expert_slot_args &args,
                                                device const uchar *weights,
                                                device const float *x,
                                                device float *out,
                                                device const int *ids,
                                                threadgroup float *sh,
                                                uint group [[threadgroup_position_in_grid]],
                                                ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                                ushort lane [[thread_index_in_simdgroup]]) {
    (void)sh;
    const uint nr0 = 2u;
    const uint nsg = 2u;
    uint first_row = (group * nsg + uint(simd_idx)) * nr0;
    uint expert = uint(ids[args.slot]);
    uint64_t expert_off = uint64_t(expert) * uint64_t(args.expert_bytes);
    uint ix = uint(lane) >> 4u;
    uint it = uint(lane) & 15u;
    uint ib = it >> 1u;
    uint il = it & 1u;
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    uint n_blocks = args.n_in / 256u;
    for (uint b = ix; b < n_blocks; b += 2u) {
        device const float *xg = x + uint64_t(b) * 256ull + uint64_t(ib) * 32ull + uint64_t(il) * 8ull;
        uint row = first_row;
        if (row < args.n_out) {
            device const uchar *blk = weights + expert_off + uint64_t(row) * uint64_t(args.row_bytes) + uint64_t(b) * 136ull;
            half d = *((device const half *)blk);
            ushort scales_h = *((device const ushort *)(blk + 2));
            device const uchar *scales_l = blk + 4;
            device const uchar *qs = scales_l + 4 + ib * 16u + il * 8u;
            uint ls = ((uint(scales_l[ib / 2u]) >> (4u * (ib & 1u))) & 15u) | (((uint(scales_h) >> (2u * ib)) & 3u) << 4u);
            float dl = float(d) * float(int(ls) - 32);
            float acc = 0.0f;
            for (uint j = 0; j < 8u; j++) { uchar v = qs[j]; acc += qw3_iq4nl_val(uint(v) & 15u) * xg[j]; acc += qw3_iq4nl_val(uint(v) >> 4u) * xg[j + 16u]; }
            sum0 += dl * acc;
        }
        row = first_row + 1u;
        if (row < args.n_out) {
            device const uchar *blk = weights + expert_off + uint64_t(row) * uint64_t(args.row_bytes) + uint64_t(b) * 136ull;
            half d = *((device const half *)blk);
            ushort scales_h = *((device const ushort *)(blk + 2));
            device const uchar *scales_l = blk + 4;
            device const uchar *qs = scales_l + 4 + ib * 16u + il * 8u;
            uint ls = ((uint(scales_l[ib / 2u]) >> (4u * (ib & 1u))) & 15u) | (((uint(scales_h) >> (2u * ib)) & 3u) << 4u);
            float dl = float(d) * float(int(ls) - 32);
            float acc = 0.0f;
            for (uint j = 0; j < 8u; j++) { uchar v = qs[j]; acc += qw3_iq4nl_val(uint(v) & 15u) * xg[j]; acc += qw3_iq4nl_val(uint(v) >> 4u) * xg[j + 16u]; }
            sum1 += dl * acc;
        }
    }
    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    if (lane == 0) {
        uint row = first_row;
        if (row < args.n_out) out[row] = sum0;
        row = first_row + 1u;
        if (row < args.n_out) out[row] = sum1;
    }
}
kernel void qw3_matvec_iq4_xs_expert_slot_add_x0_fast(constant qw3_expert_slot_args &args,
                                                       device const uchar *weights,
                                                       device const float *x,
                                                       device float *x0,
                                                       device const int *ids,
                                                       device const float *router_weights,
                                                       threadgroup float *sh,
                                                       uint group [[threadgroup_position_in_grid]],
                                                       ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                                       ushort lane [[thread_index_in_simdgroup]]) {
    (void)sh;
    const uint nr0 = 2u;
    const uint nsg = 2u;
    uint first_row = (group * nsg + uint(simd_idx)) * nr0;
    uint expert = uint(ids[args.slot]);
    uint64_t expert_off = uint64_t(expert) * uint64_t(args.expert_bytes);
    uint ix = uint(lane) >> 4u;
    uint it = uint(lane) & 15u;
    uint ib = it >> 1u;
    uint il = it & 1u;
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    uint n_blocks = args.n_in / 256u;
    for (uint b = ix; b < n_blocks; b += 2u) {
        device const float *xg = x + uint64_t(b) * 256ull + uint64_t(ib) * 32ull + uint64_t(il) * 8ull;
        uint row = first_row;
        if (row < args.n_out) {
            device const uchar *blk = weights + expert_off + uint64_t(row) * uint64_t(args.row_bytes) + uint64_t(b) * 136ull;
            half d = *((device const half *)blk);
            ushort scales_h = *((device const ushort *)(blk + 2));
            device const uchar *scales_l = blk + 4;
            device const uchar *qs = scales_l + 4 + ib * 16u + il * 8u;
            uint ls = ((uint(scales_l[ib / 2u]) >> (4u * (ib & 1u))) & 15u) | (((uint(scales_h) >> (2u * ib)) & 3u) << 4u);
            float dl = float(d) * float(int(ls) - 32);
            float acc = 0.0f;
            for (uint j = 0; j < 8u; j++) { uchar v = qs[j]; acc += qw3_iq4nl_val(uint(v) & 15u) * xg[j]; acc += qw3_iq4nl_val(uint(v) >> 4u) * xg[j + 16u]; }
            sum0 += dl * acc;
        }
        row = first_row + 1u;
        if (row < args.n_out) {
            device const uchar *blk = weights + expert_off + uint64_t(row) * uint64_t(args.row_bytes) + uint64_t(b) * 136ull;
            half d = *((device const half *)blk);
            ushort scales_h = *((device const ushort *)(blk + 2));
            device const uchar *scales_l = blk + 4;
            device const uchar *qs = scales_l + 4 + ib * 16u + il * 8u;
            uint ls = ((uint(scales_l[ib / 2u]) >> (4u * (ib & 1u))) & 15u) | (((uint(scales_h) >> (2u * ib)) & 3u) << 4u);
            float dl = float(d) * float(int(ls) - 32);
            float acc = 0.0f;
            for (uint j = 0; j < 8u; j++) { uchar v = qs[j]; acc += qw3_iq4nl_val(uint(v) & 15u) * xg[j]; acc += qw3_iq4nl_val(uint(v) >> 4u) * xg[j + 16u]; }
            sum1 += dl * acc;
        }
    }
    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    float scale = router_weights[args.slot];
    if (lane == 0) {
        uint row = first_row;
        if (row < args.n_out) x0[row] = x0[row] + sum0 * scale;
        row = first_row + 1u;
        if (row < args.n_out) x0[row] = x0[row] + sum1 * scale;
    }
}
kernel void qw3_matvec_q6_k_expert_slot(constant qw3_expert_slot_args &args,
                                         device const uchar *weights,
                                         device const float *x,
                                         device float *out,
                                         device const int *ids,
                                         threadgroup float *sh,
                                         uint row [[threadgroup_position_in_grid]],
                                         ushort tid [[thread_index_in_threadgroup]],
                                         ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                         ushort lane [[thread_index_in_simdgroup]],
                                         ushort nt [[threads_per_threadgroup]]) {
    if (row >= args.n_out) return;
    uint expert = uint(ids[args.slot]);
    device const uchar *wr = weights + uint64_t(expert) * uint64_t(args.expert_bytes) + uint64_t(row) * uint64_t(args.row_bytes);
    float sum = 0.0f;
    uint n_blocks = args.n_in / 256u;
    for (uint b = tid; b < n_blocks; b += nt) {
        device const uchar *blk = wr + uint64_t(b) * 210ull;
        device const uchar *ql = blk; device const uchar *qh = ql + 128u; device const uchar *scb = qh + 64u; device const char *sc = (device const char *)scb;
        ushort dbits = ushort(scb[16u]) | (ushort(scb[17u]) << 8u); float d = qw3_f16_to_f32(dbits); device const float *xx = x + uint64_t(b) * 256ull;
        for (uint n = 0; n < 256u; n += 128u) {
            for (uint l = 0; l < 32u; l++) {
                uint is = l / 16u;
                int q1 = int((uint(ql[l +  0u]) & 15u) | (((uint(qh[l]) >> 0u) & 3u) << 4u)) - 32;
                int q2 = int((uint(ql[l + 32u]) & 15u) | (((uint(qh[l]) >> 2u) & 3u) << 4u)) - 32;
                int q3 = int((uint(ql[l +  0u]) >> 4u) | (((uint(qh[l]) >> 4u) & 3u) << 4u)) - 32;
                int q4 = int((uint(ql[l + 32u]) >> 4u) | (((uint(qh[l]) >> 6u) & 3u) << 4u)) - 32;
                sum += d * float(sc[is + 0u]) * float(q1) * xx[n + l +  0u]; sum += d * float(sc[is + 2u]) * float(q2) * xx[n + l + 32u]; sum += d * float(sc[is + 4u]) * float(q3) * xx[n + l + 64u]; sum += d * float(sc[is + 6u]) * float(q4) * xx[n + l + 96u];
            }
            ql += 64u; qh += 32u; sc += 8u;
        }
    }
    sum = simd_sum(sum); if (lane == 0) sh[simd_idx] = sum; threadgroup_barrier(mem_flags::mem_threadgroup); sum = lane < 32 ? sh[lane] : 0.0f; sum = simd_sum(sum); if (tid == 0) out[row] = sum;
}

/* =========================================================================
 * Qwen4-Exp MoE kernels: IQ4_XS gate+up+SwiGLU & Q4_K down+reduce (decode & prefill).
 * ========================================================================= */

inline float qw3_iq4_xs_dot32_x4(device const uchar *blk,
                                 uint ib,
                                 float4 xlo0, float4 xlo1, float4 xlo2, float4 xlo3,
                                 float4 xhi0, float4 xhi1, float4 xhi2, float4 xhi3) {
    const float d = float(*((device const half *)blk));
    const ushort scales_h = *((device const ushort *)(blk + 2u));
    device const uchar *scales_l = blk + 4u;
    const uint ls = ((uint(scales_l[ib >> 1u]) >> (4u * (ib & 1u))) & 15u) |
                    (((uint(scales_h) >> (2u * ib)) & 3u) << 4u);
    const float dl = d * float(int(ls) - 32);
    const uint4 qw = uint4(*((device const packed_uint4 *)(blk + 8u + ib * 16u)));
    float acc = 0.0f;
    {
        const uint w = qw.x;
        const float4 ql = float4(qw3_iq4nl_table[w & 15u], qw3_iq4nl_table[(w >> 8u) & 15u],
                                 qw3_iq4nl_table[(w >> 16u) & 15u], qw3_iq4nl_table[(w >> 24u) & 15u]);
        const float4 qh = float4(qw3_iq4nl_table[(w >> 4u) & 15u], qw3_iq4nl_table[(w >> 12u) & 15u],
                                 qw3_iq4nl_table[(w >> 20u) & 15u], qw3_iq4nl_table[(w >> 28u) & 15u]);
        acc += dot(ql, xlo0) + dot(qh, xhi0);
    }
    {
        const uint w = qw.y;
        const float4 ql = float4(qw3_iq4nl_table[w & 15u], qw3_iq4nl_table[(w >> 8u) & 15u],
                                 qw3_iq4nl_table[(w >> 16u) & 15u], qw3_iq4nl_table[(w >> 24u) & 15u]);
        const float4 qh = float4(qw3_iq4nl_table[(w >> 4u) & 15u], qw3_iq4nl_table[(w >> 12u) & 15u],
                                 qw3_iq4nl_table[(w >> 20u) & 15u], qw3_iq4nl_table[(w >> 28u) & 15u]);
        acc += dot(ql, xlo1) + dot(qh, xhi1);
    }
    {
        const uint w = qw.z;
        const float4 ql = float4(qw3_iq4nl_table[w & 15u], qw3_iq4nl_table[(w >> 8u) & 15u],
                                 qw3_iq4nl_table[(w >> 16u) & 15u], qw3_iq4nl_table[(w >> 24u) & 15u]);
        const float4 qh = float4(qw3_iq4nl_table[(w >> 4u) & 15u], qw3_iq4nl_table[(w >> 12u) & 15u],
                                 qw3_iq4nl_table[(w >> 20u) & 15u], qw3_iq4nl_table[(w >> 28u) & 15u]);
        acc += dot(ql, xlo2) + dot(qh, xhi2);
    }
    {
        const uint w = qw.w;
        const float4 ql = float4(qw3_iq4nl_table[w & 15u], qw3_iq4nl_table[(w >> 8u) & 15u],
                                 qw3_iq4nl_table[(w >> 16u) & 15u], qw3_iq4nl_table[(w >> 24u) & 15u]);
        const float4 qh = float4(qw3_iq4nl_table[(w >> 4u) & 15u], qw3_iq4nl_table[(w >> 12u) & 15u],
                                 qw3_iq4nl_table[(w >> 20u) & 15u], qw3_iq4nl_table[(w >> 28u) & 15u]);
        acc += dot(ql, xlo3) + dot(qh, xhi3);
    }
    return dl * acc;
}

inline float qw3_iq4_xs_dot32_blk(device const uchar *blk,
                                  device const float *xx,
                                  uint ib) {
    device const float4 *x4 = (device const float4 *)xx;
    return qw3_iq4_xs_dot32_x4(blk, ib,
                               x4[0], x4[1], x4[2], x4[3],
                               x4[4], x4[5], x4[6], x4[7]);
}

kernel void qw3_moe_iq4_xs_swiglu_batch_fast(constant qw3_moe_batch_args &args,
                                             device const uchar *gate_weights,
                                             device const uchar *up_weights,
                                             device const float *x,
                                             device float *scratch,
                                             constant int *ids,
                                             uint group [[threadgroup_position_in_grid]],
                                             ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                             ushort lane [[thread_index_in_simdgroup]]) {
    const uint nr0 = 4u;
    const uint nsg = 2u;
    uint groups_per_slot = (args.n_ff + 7u) / 8u;
    uint slot = group / groups_per_slot;
    uint row_group = group - slot * groups_per_slot;
    if (slot >= args.n_active) return;
    uint first_row = (row_group * nsg + uint(simd_idx)) * nr0;
    uint expert = uint(ids[slot]);
    uint64_t expert_off = uint64_t(expert) * uint64_t(args.iq3_expert_bytes);
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    uint nb32 = (args.n_in / 256u) * 8u;
    for (uint ib32 = uint(lane); ib32 < nb32; ib32 += 32u) {
        uint ibl = ib32 >> 3u;
        uint ib = ib32 & 7u;
        device const float4 *x4 = (device const float4 *)(x + uint64_t(ib32) * 32ull);
        const float4 xlo0 = x4[0], xlo1 = x4[1], xlo2 = x4[2], xlo3 = x4[3];
        const float4 xhi0 = x4[4], xhi1 = x4[5], xhi2 = x4[6], xhi3 = x4[7];
        uint64_t boff = uint64_t(ibl) * 136ull;
        if (first_row < args.n_ff) {
            uint64_t off = expert_off + uint64_t(first_row) * uint64_t(args.iq3_row_bytes) + boff;
            g0 += qw3_iq4_xs_dot32_x4(gate_weights + off, ib, xlo0, xlo1, xlo2, xlo3, xhi0, xhi1, xhi2, xhi3);
            u0 += qw3_iq4_xs_dot32_x4(up_weights + off, ib, xlo0, xlo1, xlo2, xlo3, xhi0, xhi1, xhi2, xhi3);
        }
        if (first_row + 1u < args.n_ff) {
            uint64_t off = expert_off + uint64_t(first_row + 1u) * uint64_t(args.iq3_row_bytes) + boff;
            g1 += qw3_iq4_xs_dot32_x4(gate_weights + off, ib, xlo0, xlo1, xlo2, xlo3, xhi0, xhi1, xhi2, xhi3);
            u1 += qw3_iq4_xs_dot32_x4(up_weights + off, ib, xlo0, xlo1, xlo2, xlo3, xhi0, xhi1, xhi2, xhi3);
        }
        if (first_row + 2u < args.n_ff) {
            uint64_t off = expert_off + uint64_t(first_row + 2u) * uint64_t(args.iq3_row_bytes) + boff;
            g2 += qw3_iq4_xs_dot32_x4(gate_weights + off, ib, xlo0, xlo1, xlo2, xlo3, xhi0, xhi1, xhi2, xhi3);
            u2 += qw3_iq4_xs_dot32_x4(up_weights + off, ib, xlo0, xlo1, xlo2, xlo3, xhi0, xhi1, xhi2, xhi3);
        }
        if (first_row + 3u < args.n_ff) {
            uint64_t off = expert_off + uint64_t(first_row + 3u) * uint64_t(args.iq3_row_bytes) + boff;
            g3 += qw3_iq4_xs_dot32_x4(gate_weights + off, ib, xlo0, xlo1, xlo2, xlo3, xhi0, xhi1, xhi2, xhi3);
            u3 += qw3_iq4_xs_dot32_x4(up_weights + off, ib, xlo0, xlo1, xlo2, xlo3, xhi0, xhi1, xhi2, xhi3);
        }
    }
    g0 = simd_sum(g0); u0 = simd_sum(u0);
    g1 = simd_sum(g1); u1 = simd_sum(u1);
    g2 = simd_sum(g2); u2 = simd_sum(u2);
    g3 = simd_sum(g3); u3 = simd_sum(u3);
    if (lane == 0) {
        uint base = args.hidden_base + slot * args.n_ff;
        if (first_row < args.n_ff) scratch[base + first_row] = (g0 / (1.0f + exp(-g0))) * u0;
        if (first_row + 1u < args.n_ff) scratch[base + first_row + 1u] = (g1 / (1.0f + exp(-g1))) * u1;
        if (first_row + 2u < args.n_ff) scratch[base + first_row + 2u] = (g2 / (1.0f + exp(-g2))) * u2;
        if (first_row + 3u < args.n_ff) scratch[base + first_row + 3u] = (g3 / (1.0f + exp(-g3))) * u3;
    }
}

kernel void qw3_moe_iq4_xs_swiglu_prefill_batch_fast(constant qw3_moe_prefill_batch_args &args,
                                                     device const uchar *gate_weights,
                                                     device const uchar *up_weights,
                                                     device const float *x1,
                                                     device float *scratch,
                                                     constant int *ids,
                                                     uint group [[threadgroup_position_in_grid]],
                                                     ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                                     ushort lane [[thread_index_in_simdgroup]]) {
    const uint nr0 = 4u;
    const uint nsg = 2u;
    uint groups_per_pair = (args.n_ff + 7u) / 8u;
    uint pair = group / groups_per_pair;
    uint row_group = group - pair * groups_per_pair;
    uint token = pair / args.n_active;
    uint slot = pair - token * args.n_active;
    if (token >= args.n_tokens || slot >= args.n_active) return;
    uint first_row = (row_group * nsg + uint(simd_idx)) * nr0;
    uint expert = uint(ids[pair]);
    uint64_t expert_off = uint64_t(expert) * uint64_t(args.iq3_expert_bytes);
    device const float *x = x1 + uint64_t(token) * uint64_t(args.n_in);
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    uint nb32 = (args.n_in / 256u) * 8u;
    for (uint ib32 = uint(lane); ib32 < nb32; ib32 += 32u) {
        uint ibl = ib32 >> 3u;
        uint ib = ib32 & 7u;
        device const float4 *x4 = (device const float4 *)(x + uint64_t(ib32) * 32ull);
        const float4 xlo0 = x4[0], xlo1 = x4[1], xlo2 = x4[2], xlo3 = x4[3];
        const float4 xhi0 = x4[4], xhi1 = x4[5], xhi2 = x4[6], xhi3 = x4[7];
        uint64_t boff = uint64_t(ibl) * 136ull;
        if (first_row < args.n_ff) {
            uint64_t off = expert_off + uint64_t(first_row) * uint64_t(args.iq3_row_bytes) + boff;
            g0 += qw3_iq4_xs_dot32_x4(gate_weights + off, ib, xlo0, xlo1, xlo2, xlo3, xhi0, xhi1, xhi2, xhi3);
            u0 += qw3_iq4_xs_dot32_x4(up_weights + off, ib, xlo0, xlo1, xlo2, xlo3, xhi0, xhi1, xhi2, xhi3);
        }
        if (first_row + 1u < args.n_ff) {
            uint64_t off = expert_off + uint64_t(first_row + 1u) * uint64_t(args.iq3_row_bytes) + boff;
            g1 += qw3_iq4_xs_dot32_x4(gate_weights + off, ib, xlo0, xlo1, xlo2, xlo3, xhi0, xhi1, xhi2, xhi3);
            u1 += qw3_iq4_xs_dot32_x4(up_weights + off, ib, xlo0, xlo1, xlo2, xlo3, xhi0, xhi1, xhi2, xhi3);
        }
        if (first_row + 2u < args.n_ff) {
            uint64_t off = expert_off + uint64_t(first_row + 2u) * uint64_t(args.iq3_row_bytes) + boff;
            g2 += qw3_iq4_xs_dot32_x4(gate_weights + off, ib, xlo0, xlo1, xlo2, xlo3, xhi0, xhi1, xhi2, xhi3);
            u2 += qw3_iq4_xs_dot32_x4(up_weights + off, ib, xlo0, xlo1, xlo2, xlo3, xhi0, xhi1, xhi2, xhi3);
        }
        if (first_row + 3u < args.n_ff) {
            uint64_t off = expert_off + uint64_t(first_row + 3u) * uint64_t(args.iq3_row_bytes) + boff;
            g3 += qw3_iq4_xs_dot32_x4(gate_weights + off, ib, xlo0, xlo1, xlo2, xlo3, xhi0, xhi1, xhi2, xhi3);
            u3 += qw3_iq4_xs_dot32_x4(up_weights + off, ib, xlo0, xlo1, xlo2, xlo3, xhi0, xhi1, xhi2, xhi3);
        }
    }
    g0 = simd_sum(g0); u0 = simd_sum(u0);
    g1 = simd_sum(g1); u1 = simd_sum(u1);
    g2 = simd_sum(g2); u2 = simd_sum(u2);
    g3 = simd_sum(g3); u3 = simd_sum(u3);
    if (lane == 0) {
        uint64_t base = uint64_t(token) * uint64_t(args.stride) + uint64_t(args.hidden_offset) + uint64_t(slot) * uint64_t(args.n_ff);
        if (first_row < args.n_ff) scratch[base + first_row] = (g0 / (1.0f + exp(-g0))) * u0;
        if (first_row + 1u < args.n_ff) scratch[base + first_row + 1u] = (g1 / (1.0f + exp(-g1))) * u1;
        if (first_row + 2u < args.n_ff) scratch[base + first_row + 2u] = (g2 / (1.0f + exp(-g2))) * u2;
        if (first_row + 3u < args.n_ff) scratch[base + first_row + 3u] = (g3 / (1.0f + exp(-g3))) * u3;
    }
}

kernel void qw3_moe_down_q4_k_batch_reduce_fast(constant qw3_moe_batch_args &args,
                                                device const uchar *weights,
                                                device const float *scratch,
                                                device float *x0,
                                                constant int *ids,
                                                constant float *router_weights,
                                                threadgroup float *sh,
                                                uint group [[threadgroup_position_in_grid]],
                                                ushort tid [[thread_index_in_threadgroup]],
                                                ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                                ushort lane [[thread_index_in_simdgroup]]) {
    uint slot = uint(simd_idx);
    uint row0 = group * 2u;
    uint row1 = row0 + 1u;
    bool active = slot < args.n_active;
    uint expert = active ? uint(ids[slot]) : 0u;
    uint64_t expert_off = uint64_t(expert) * uint64_t(args.down_expert_bytes);
    device const float *x = scratch + args.hidden_base + slot * args.n_ff;
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    uint nb32 = (args.n_ff / 256u) * 8u;
    if (active) {
        for (uint ib32 = uint(lane); ib32 < nb32; ib32 += 32u) {
            uint b = ib32 >> 3u;
            uint c = (ib32 >> 1u) & 3u;
            uint h = ib32 & 1u;
            uint64_t xbase = uint64_t(b) * 256ull + uint64_t(c) * 64ull + uint64_t(h) * 16ull;
            device const float4 *x4_lo = (device const float4 *)(x + xbase);
            device const float4 *x4_hi = (device const float4 *)(x + xbase + 32ull);
            float4 xlo[4] = { x4_lo[0], x4_lo[1], x4_lo[2], x4_lo[3] };
            float4 xhi[4] = { x4_hi[0], x4_hi[1], x4_hi[2], x4_hi[3] };
            float4 sl = (xlo[0] + xlo[1]) + (xlo[2] + xlo[3]);
            float4 shv = (xhi[0] + xhi[1]) + (xhi[2] + xhi[3]);
            float sum_xlo = (sl.x + sl.y) + (sl.z + sl.w);
            float sum_xhi = (shv.x + shv.y) + (shv.z + shv.w);
            uint64_t blk_off = uint64_t(b) * 144ull;
            if (row0 < args.n_embd) {
                sum0 += qw3_q4_k_dot32_pair(weights + expert_off + uint64_t(row0) * uint64_t(args.down_row_bytes) + blk_off,
                                            xlo, xhi, sum_xlo, sum_xhi, c, h);
            }
            if (row1 < args.n_embd) {
                sum1 += qw3_q4_k_dot32_pair(weights + expert_off + uint64_t(row1) * uint64_t(args.down_row_bytes) + blk_off,
                                            xlo, xhi, sum_xlo, sum_xhi, c, h);
            }
        }
    }
    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    float scale = active ? router_weights[slot] : 0.0f;
    if (lane == 0) { sh[slot] = sum0 * scale; sh[8u + slot] = sum1 * scale; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total0 = 0.0f;
        float total1 = 0.0f;
        for (uint s = 0u; s < args.n_active; s++) { total0 += sh[s]; total1 += sh[8u + s]; }
        if (row0 < args.n_embd) x0[row0] += total0;
        if (row1 < args.n_embd) x0[row1] += total1;
    }
}

/* Full-SIMD Q4_K decode down+reduce that OVERWRITES x0[row] = total directly
 * (eliminating qw3_metal_session_q4_zero_x0). Packs 4 rows/TG (2 row-pairs per
 * simdgroup on n_ff == 512 / nb32 == 16 for 100% SIMD utilization, and 4 rows
 * per simdgroup on n_ff == 256 / nb32 == 8).
 * Grid: ((n_embd + 3) / 4, 1, 1) TGs, (256, 1, 1) threads, 32*sizeof(float) shmem. */
kernel void qw3_moe_down_q4_k_batch_reduce_overwrite(constant qw3_moe_batch_args &args,
                                                     device const uchar *weights,
                                                     device const float *scratch,
                                                     device float *x0,
                                                     constant int *ids,
                                                     constant float *router_weights,
                                                     threadgroup float *sh,
                                                     uint group [[threadgroup_position_in_grid]],
                                                     ushort tid [[thread_index_in_threadgroup]],
                                                     ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                                     ushort lane [[thread_index_in_simdgroup]]) {
    const uint slot = uint(simd_idx);
    const uint base_row = group * 4u;
    const bool active = slot < args.n_active;
    const uint expert = active ? uint(ids[slot]) : 0u;
    const uint64_t expert_off = uint64_t(expert) * uint64_t(args.down_expert_bytes);
    device const float *x = scratch + args.hidden_base + slot * args.n_ff;
    const float scale = active ? router_weights[slot] : 0.0f;
    const uint nb32 = (args.n_ff / 256u) * 8u;

    if (nb32 == 16u) {
        const uint half_sg = uint(lane) >> 4u;
        const uint ib32 = uint(lane) & 15u;
        const uint row_a = base_row + half_sg * 2u;
        const uint row_b = row_a + 1u;
        float sum_a = 0.0f;
        float sum_b = 0.0f;
        if (active) {
            const uint b = ib32 >> 3u;
            const uint c = (ib32 >> 1u) & 3u;
            const uint h = ib32 & 1u;
            const uint64_t xbase = uint64_t(b) * 256ull + uint64_t(c) * 64ull + uint64_t(h) * 16ull;
            device const float4 *x4_lo = (device const float4 *)(x + xbase);
            device const float4 *x4_hi = (device const float4 *)(x + xbase + 32ull);
            const float4 xlo[4] = { x4_lo[0], x4_lo[1], x4_lo[2], x4_lo[3] };
            const float4 xhi[4] = { x4_hi[0], x4_hi[1], x4_hi[2], x4_hi[3] };
            const float4 sl = (xlo[0] + xlo[1]) + (xlo[2] + xlo[3]);
            const float4 shv = (xhi[0] + xhi[1]) + (xhi[2] + xhi[3]);
            const float sum_xlo = (sl.x + sl.y) + (sl.z + sl.w);
            const float sum_xhi = (shv.x + shv.y) + (shv.z + shv.w);
            const uint64_t blk_off = uint64_t(b) * 144ull;
            if (row_a < args.n_embd) {
                sum_a = qw3_q4_k_dot32_pair(weights + expert_off + uint64_t(row_a) * uint64_t(args.down_row_bytes) + blk_off,
                                            xlo, xhi, sum_xlo, sum_xhi, c, h);
            }
            if (row_b < args.n_embd) {
                sum_b = qw3_q4_k_dot32_pair(weights + expert_off + uint64_t(row_b) * uint64_t(args.down_row_bytes) + blk_off,
                                            xlo, xhi, sum_xlo, sum_xhi, c, h);
            }
        }
        sum_a += simd_shuffle_xor(sum_a, 8u);
        sum_a += simd_shuffle_xor(sum_a, 4u);
        sum_a += simd_shuffle_xor(sum_a, 2u);
        sum_a += simd_shuffle_xor(sum_a, 1u);
        sum_b += simd_shuffle_xor(sum_b, 8u);
        sum_b += simd_shuffle_xor(sum_b, 4u);
        sum_b += simd_shuffle_xor(sum_b, 2u);
        sum_b += simd_shuffle_xor(sum_b, 1u);
        if ((uint(lane) & 15u) == 0u) {
            sh[(half_sg * 2u) * 8u + slot] = sum_a * scale;
            sh[(half_sg * 2u + 1u) * 8u + slot] = sum_b * scale;
        }
    } else if (nb32 == 8u) {
        const uint r_loc = uint(lane) >> 3u;
        const uint ib32 = uint(lane) & 7u;
        const uint row_r = base_row + r_loc;
        float sum_r = 0.0f;
        if (active && row_r < args.n_embd) {
            const uint c = (ib32 >> 1u) & 3u;
            const uint h = ib32 & 1u;
            const uint64_t xbase = uint64_t(c) * 64ull + uint64_t(h) * 16ull;
            device const float4 *x4_lo = (device const float4 *)(x + xbase);
            device const float4 *x4_hi = (device const float4 *)(x + xbase + 32ull);
            const float4 xlo[4] = { x4_lo[0], x4_lo[1], x4_lo[2], x4_lo[3] };
            const float4 xhi[4] = { x4_hi[0], x4_hi[1], x4_hi[2], x4_hi[3] };
            const float4 sl = (xlo[0] + xlo[1]) + (xlo[2] + xlo[3]);
            const float4 shv = (xhi[0] + xhi[1]) + (xhi[2] + xhi[3]);
            const float sum_xlo = (sl.x + sl.y) + (sl.z + sl.w);
            const float sum_xhi = (shv.x + shv.y) + (shv.z + shv.w);
            sum_r = qw3_q4_k_dot32_pair(weights + expert_off + uint64_t(row_r) * uint64_t(args.down_row_bytes),
                                        xlo, xhi, sum_xlo, sum_xhi, c, h);
        }
        sum_r += simd_shuffle_xor(sum_r, 4u);
        sum_r += simd_shuffle_xor(sum_r, 2u);
        sum_r += simd_shuffle_xor(sum_r, 1u);
        if ((uint(lane) & 7u) == 0u) {
            sh[r_loc * 8u + slot] = sum_r * scale;
        }
    } else {
        float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
        if (active) {
            for (uint ib32 = uint(lane); ib32 < nb32; ib32 += 32u) {
                const uint b = ib32 >> 3u;
                const uint c = (ib32 >> 1u) & 3u;
                const uint h = ib32 & 1u;
                const uint64_t xbase = uint64_t(b) * 256ull + uint64_t(c) * 64ull + uint64_t(h) * 16ull;
                device const float4 *x4_lo = (device const float4 *)(x + xbase);
                device const float4 *x4_hi = (device const float4 *)(x + xbase + 32ull);
                const float4 xlo[4] = { x4_lo[0], x4_lo[1], x4_lo[2], x4_lo[3] };
                const float4 xhi[4] = { x4_hi[0], x4_hi[1], x4_hi[2], x4_hi[3] };
                const float4 sl = (xlo[0] + xlo[1]) + (xlo[2] + xlo[3]);
                const float4 shv = (xhi[0] + xhi[1]) + (xhi[2] + xhi[3]);
                const float sum_xlo = (sl.x + sl.y) + (sl.z + sl.w);
                const float sum_xhi = (shv.x + shv.y) + (shv.z + shv.w);
                const uint64_t blk_off = uint64_t(b) * 144ull;
                if (base_row + 0u < args.n_embd) {
                    sum0 += qw3_q4_k_dot32_pair(weights + expert_off + uint64_t(base_row + 0u) * uint64_t(args.down_row_bytes) + blk_off,
                                                xlo, xhi, sum_xlo, sum_xhi, c, h);
                }
                if (base_row + 1u < args.n_embd) {
                    sum1 += qw3_q4_k_dot32_pair(weights + expert_off + uint64_t(base_row + 1u) * uint64_t(args.down_row_bytes) + blk_off,
                                                xlo, xhi, sum_xlo, sum_xhi, c, h);
                }
                if (base_row + 2u < args.n_embd) {
                    sum2 += qw3_q4_k_dot32_pair(weights + expert_off + uint64_t(base_row + 2u) * uint64_t(args.down_row_bytes) + blk_off,
                                                xlo, xhi, sum_xlo, sum_xhi, c, h);
                }
                if (base_row + 3u < args.n_embd) {
                    sum3 += qw3_q4_k_dot32_pair(weights + expert_off + uint64_t(base_row + 3u) * uint64_t(args.down_row_bytes) + blk_off,
                                                xlo, xhi, sum_xlo, sum_xhi, c, h);
                }
            }
        }
        sum0 = simd_sum(sum0);
        sum1 = simd_sum(sum1);
        sum2 = simd_sum(sum2);
        sum3 = simd_sum(sum3);
        if (lane == 0u) {
            sh[0u * 8u + slot] = sum0 * scale;
            sh[1u * 8u + slot] = sum1 * scale;
            sh[2u * 8u + slot] = sum2 * scale;
            sh[3u * 8u + slot] = sum3 * scale;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 4u) {
        const uint out_row = base_row + uint(tid);
        if (out_row < args.n_embd) {
            float total = 0.0f;
            const uint sh_base = uint(tid) * 8u;
            for (uint s = 0u; s < args.n_active; s++) total += sh[sh_base + s];
            x0[out_row] = total;
        }
    }
}

kernel void qw3_moe_down_q4_k_prefill_batch_reduce_fast(constant qw3_moe_prefill_batch_args &args,
                                                        device const uchar *weights,
                                                        device const float *scratch,
                                                        device float *x0,
                                                        constant int *ids,
                                                        constant float *router_weights,
                                                        threadgroup float *sh,
                                                        uint group [[threadgroup_position_in_grid]],
                                                        ushort tid [[thread_index_in_threadgroup]],
                                                        ushort simd_idx [[simdgroup_index_in_threadgroup]],
                                                        ushort lane [[thread_index_in_simdgroup]]) {
    uint row_pair_count = (args.n_embd + 1u) / 2u;
    uint token = group / row_pair_count;
    uint row0 = (group - token * row_pair_count) * 2u;
    uint row1 = row0 + 1u;
    uint slot = uint(simd_idx);
    bool active = token < args.n_tokens && slot < args.n_active;
    uint pair = token * args.n_active + slot;
    uint expert = active ? uint(ids[pair]) : 0u;
    uint64_t expert_off = uint64_t(expert) * uint64_t(args.down_expert_bytes);
    device const float *x = scratch + uint64_t(token) * uint64_t(args.stride) + uint64_t(args.hidden_offset) + uint64_t(slot) * uint64_t(args.n_ff);
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    uint nb32 = (args.n_ff / 256u) * 8u;
    if (active) {
        for (uint ib32 = uint(lane); ib32 < nb32; ib32 += 32u) {
            uint b = ib32 >> 3u;
            uint c = (ib32 >> 1u) & 3u;
            uint h = ib32 & 1u;
            uint64_t xbase = uint64_t(b) * 256ull + uint64_t(c) * 64ull + uint64_t(h) * 16ull;
            device const float4 *x4_lo = (device const float4 *)(x + xbase);
            device const float4 *x4_hi = (device const float4 *)(x + xbase + 32ull);
            float4 xlo[4] = { x4_lo[0], x4_lo[1], x4_lo[2], x4_lo[3] };
            float4 xhi[4] = { x4_hi[0], x4_hi[1], x4_hi[2], x4_hi[3] };
            float4 sl = (xlo[0] + xlo[1]) + (xlo[2] + xlo[3]);
            float4 shv = (xhi[0] + xhi[1]) + (xhi[2] + xhi[3]);
            float sum_xlo = (sl.x + sl.y) + (sl.z + sl.w);
            float sum_xhi = (shv.x + shv.y) + (shv.z + shv.w);
            uint64_t blk_off = uint64_t(b) * 144ull;
            if (row0 < args.n_embd) {
                sum0 += qw3_q4_k_dot32_pair(weights + expert_off + uint64_t(row0) * uint64_t(args.down_row_bytes) + blk_off,
                                            xlo, xhi, sum_xlo, sum_xhi, c, h);
            }
            if (row1 < args.n_embd) {
                sum1 += qw3_q4_k_dot32_pair(weights + expert_off + uint64_t(row1) * uint64_t(args.down_row_bytes) + blk_off,
                                            xlo, xhi, sum_xlo, sum_xhi, c, h);
            }
        }
    }
    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    float scale = active ? router_weights[pair] : 0.0f;
    if (lane == 0) { sh[slot] = sum0 * scale; sh[8u + slot] = sum1 * scale; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0 && token < args.n_tokens) {
        float total0 = 0.0f;
        float total1 = 0.0f;
        for (uint s = 0u; s < args.n_active; s++) { total0 += sh[s]; total1 += sh[8u + s]; }
        device float *row = x0 + uint64_t(token) * uint64_t(args.n_embd);
        if (row0 < args.n_embd) row[row0] += total0;
        if (row1 < args.n_embd) row[row1] += total1;
    }
}

#ifdef QW3_METAL_HAS_TENSOR
inline void qw3_iq4xs_dequant_to_half4(float dl, device const uchar *q16, bool hi, threadgroup half4 *sa4) {
    device const uchar4 *q4 = (device const uchar4 *)q16;
    if (hi) {
        for (uint k = 0u; k < 4u; k++) {
            const uchar4 v = q4[k] >> 4u;
            sa4[k] = half4(float4(qw3_iq4nl_table[v.x], qw3_iq4nl_table[v.y],
                                  qw3_iq4nl_table[v.z], qw3_iq4nl_table[v.w]) * dl);
        }
    } else {
        for (uint k = 0u; k < 4u; k++) {
            const uchar4 v = q4[k] & uchar4(15u);
            sa4[k] = half4(float4(qw3_iq4nl_table[v.x], qw3_iq4nl_table[v.y],
                                  qw3_iq4nl_table[v.z], qw3_iq4nl_table[v.w]) * dl);
        }
    }
}

kernel void qw3_moe_iq4_xs_swiglu_prefill_pair_mapped_mpp(constant qw3_moe_prefill_batch_args &args,
                                                          device const uchar *gate_weights,
                                                          device const uchar *up_weights,
                                                          device const float *x1,
                                                          device float *scratch,
                                                          device const uint *counts,
                                                          device const int *pair_ids,
                                                          device const uint *block_ids,
                                                          device const float *router_weights,
                                                          threadgroup char *shmem [[threadgroup(0)]],
                                                          uint3 group [[threadgroup_position_in_grid]],
                                                          ushort tid [[thread_index_in_threadgroup]],
                                                          ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half *sa = (threadgroup half *)shmem;
    threadgroup half *sb = (threadgroup half *)(shmem + 4096);
    threadgroup float *sc = (threadgroup float *)shmem;
    constexpr int NR0 = 64;
    constexpr int NR1 = 32;
    constexpr int NK = 32;
    constexpr int NL0 = NK / 16;
    constexpr int NL1 = NK / 8;
    uint r0u = group.y * NR0;
    uint expert = group.z;
    uint r1u = group.x * NR1;
    if (args.compact_blocks != 0u) {
        uint block = block_ids[group.x];
        expert = block & 255u;
        r1u = block >> 8u;
    }
    uint count = counts[expert];
    if (r0u >= args.n_ff || r1u >= count) return;
    int nr0 = int(min(uint(NR0), args.n_ff - r0u));
    int nr1 = int(min(uint(NR1), count - r1u));
    int lr0 = min(int(tid) / NL0, nr0 - 1);
    int lr1 = min(int(tid) / NL1, nr1 - 1);
    short il0 = short(tid & 1u);
    uint row = r0u + uint(lr0);
    uint map_base = expert * args.n_tokens + r1u;
    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa, dextents<int32_t, 2>(NK, NR0));
    auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sb, dextents<int32_t, 2>(NR1, NK));
    matmul2d<matmul2d_descriptor(NR1, NR0, NK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> mm;
    auto cGate = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    auto cUp = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    const uint64_t expert_row_off = uint64_t(expert) * uint64_t(args.iq3_expert_bytes)
                                  + uint64_t(row) * uint64_t(args.iq3_row_bytes);
    device const uchar *wrow_g = gate_weights + expert_row_off;
    device const uchar *wrow_u = up_weights + expert_row_off;
    const int pid_b = pair_ids[map_base + uint(lr1)];
    const uint token_b = uint(pid_b) / args.n_active;
    device const float *x_base = x1 + uint64_t(token_b) * uint64_t(args.n_embd) + uint64_t((uint(tid) & 3u) * 8u);
    threadgroup half4 *sa4 = (threadgroup half4 *)(sa + NK * (int(tid) >> 1) + 16 * int(il0));
    threadgroup half4 *sb4 = (threadgroup half4 *)(sb + NK * (int(tid) >> 2) + 8 * (int(tid) & 3));
    for (uint loop_k = 0u; loop_k < args.n_in; loop_k += NK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint il_base = (loop_k & 255u) >> 4u;
        uint block_k = loop_k >> 8u;
        uint il = il_base + uint(il0);
        uint ib32 = il >> 1u;
        bool hi = (il & 1u) != 0u;
        const uint64_t blk_off = uint64_t(block_k) * 136ull;
        device const uchar *blk_g = wrow_g + blk_off;
        float dg = float(*((device const half *)blk_g));
        ushort sh_g = *((device const ushort *)(blk_g + 2u));
        device const uchar *sl_g = blk_g + 4u;
        uint ls_g = ((uint(sl_g[ib32 >> 1u]) >> (4u * (ib32 & 1u))) & 15u) | (((uint(sh_g) >> (2u * ib32)) & 3u) << 4u);
        qw3_iq4xs_dequant_to_half4(dg * float(int(ls_g) - 32), sl_g + 4u + ib32 * 16u, hi, sa4);
        device const float4 *x4 = (device const float4 *)(x_base + uint64_t(loop_k));
        sb4[0] = half4(x4[0]);
        sb4[1] = half4(x4[1]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(0, 0);
        auto sB = tB.slice(0, 0);
        mm.run(sB, sA, cGate);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const uchar *blk_u = wrow_u + blk_off;
        float du = float(*((device const half *)blk_u));
        ushort sh_u = *((device const ushort *)(blk_u + 2u));
        device const uchar *sl_u = blk_u + 4u;
        uint ls_u = ((uint(sl_u[ib32 >> 1u]) >> (4u * (ib32 & 1u))) & 15u) | (((uint(sh_u) >> (2u * ib32)) & 3u) << 4u);
        qw3_iq4xs_dequant_to_half4(du * float(int(ls_u) - 32), sl_u + 4u + ib32 * 16u, hi, sa4);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sA = tA.slice(0, 0);
        sB = tB.slice(0, 0);
        mm.run(sB, sA, cUp);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tGate = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc, dextents<int32_t, 2>(NR0, NR1));
    auto tUp = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc + NR0 * NR1, dextents<int32_t, 2>(NR0, NR1));
    cGate.store(tGate);
    cUp.store(tUp);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short j = short(sgitg); j < nr1; j += 4) {
        int pid = pair_ids[map_base + uint(j)];
        device float *dst = scratch + uint64_t(uint(pid)) * uint64_t(args.n_ff) + uint64_t(r0u);
        threadgroup float *src_gate = sc + int(j) * NR0;
        threadgroup float *src_up = sc + NR0 * NR1 + int(j) * NR0;
        float scale = args.mid_preweighted != 0u ? router_weights[uint(pid)] : 1.0f;
        int i = int(tid & 31u);
        device float4 *dst4 = (device float4 *)dst;
        threadgroup float4 *gate4 = (threadgroup float4 *)src_gate;
        threadgroup float4 *up4 = (threadgroup float4 *)src_up;
        for (; i < nr0 / 4; i += 32) {
            float4 g = gate4[i];
            dst4[i] = ((g / (float4(1.0f) + exp(-g))) * up4[i]) * scale;
        }
        i = 4 * (nr0 / 4) + int(tid & 31u);
        for (; i < nr0; i += 32) {
            float g = src_gate[i];
            dst[i] = ((g / (1.0f + exp(-g))) * src_up[i]) * scale;
        }
    }
}

kernel void qw3_moe_down_q4_k_prefill_mapped_mid_f32_mpp(constant qw3_moe_prefill_batch_args &args,
                                                         device const uchar *weights,
                                                         device const float *mid,
                                                         device float *down_slots,
                                                         device const uint *counts,
                                                         device const int *pair_ids,
                                                         device const float *router_weights,
                                                         device const uint *block_ids,
                                                         threadgroup char *shmem [[threadgroup(0)]],
                                                         uint3 group [[threadgroup_position_in_grid]],
                                                         ushort tid [[thread_index_in_threadgroup]],
                                                         ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half *sa = (threadgroup half *)shmem;
    threadgroup half *sb = (threadgroup half *)(shmem + 4096);
    threadgroup float *sc = (threadgroup float *)shmem;
    constexpr int NR0 = 64;
    constexpr int NR1 = 32;
    constexpr int NK = 32;
    constexpr int NL0 = NK / 16;
    constexpr int NL1 = NK / 8;
    uint r0u = group.y * NR0;
    uint expert = group.z;
    uint r1u = group.x * NR1;
    if (args.compact_blocks != 0u) {
        uint block = block_ids[group.x];
        expert = block & 255u;
        r1u = block >> 8u;
    }
    uint count = counts[expert];
    if (r0u >= args.n_embd || r1u >= count) return;
    int nr0 = int(min(uint(NR0), args.n_embd - r0u));
    int nr1 = int(min(uint(NR1), count - r1u));
    int lr0 = min(int(tid) / NL0, nr0 - 1);
    int lr1 = min(int(tid) / NL1, nr1 - 1);
    short il0 = short(tid & 1u);
    uint row = r0u + uint(lr0);
    uint map_base = expert * args.n_tokens + r1u;
    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa, dextents<int32_t, 2>(NK, NR0));
    auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sb, dextents<int32_t, 2>(NR1, NK));
    matmul2d<matmul2d_descriptor(NR1, NR0, NK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> mm;
    auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    device const uchar *wrow = weights + uint64_t(expert) * uint64_t(args.down_expert_bytes)
                             + uint64_t(row) * uint64_t(args.down_row_bytes);
    const int pid_b = pair_ids[map_base + uint(lr1)];
    device const float *hidden_base = mid + uint64_t(uint(pid_b)) * uint64_t(args.n_ff) + uint64_t((uint(tid) & 3u) * 8u);
    threadgroup half4 *sa4 = (threadgroup half4 *)(sa + NK * (int(tid) >> 1) + 16 * int(il0));
    threadgroup half4 *sb4 = (threadgroup half4 *)(sb + NK * (int(tid) >> 2) + 8 * (int(tid) & 3));
    for (uint loop_k = 0u; loop_k < args.n_ff; loop_k += NK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint il_base = (loop_k & 255u) >> 4u;
        uint block_k = loop_k >> 8u;
        uint il = il_base + uint(il0);
        uint sub64 = il >> 2u;
        uint is_hi = (il >> 1u) & 1u;
        uint sub16 = il & 1u;
        uint sc_idx = sub64 * 2u + is_hi;
        device const uchar *blk = wrow + uint64_t(block_k) * 144ull;
        float d = float(*((device const half *)blk));
        float dmin = float(*((device const half *)(blk + 2u)));
        device const uchar *scales = blk + 4u;
        uint sc_v = (sc_idx < 4u)
            ? (uint(scales[sc_idx]) & 63u)
            : ((uint(scales[sc_idx + 4u]) & 15u) | ((uint(scales[sc_idx - 4u]) >> 6u) << 4u));
        uint mn_v = (sc_idx < 4u)
            ? (uint(scales[sc_idx + 4u]) & 63u)
            : ((uint(scales[sc_idx + 4u]) >> 4u) | ((uint(scales[sc_idx]) >> 6u) << 4u));
        float dl = d * float(sc_v);
        float ml = -dmin * float(mn_v);
        device const uchar4 *q4 = (device const uchar4 *)(blk + 16u + sub64 * 32u + sub16 * 16u);
        if (is_hi) {
            sa4[0] = half4(fma(float4(q4[0] >> 4u), dl, ml));
            sa4[1] = half4(fma(float4(q4[1] >> 4u), dl, ml));
            sa4[2] = half4(fma(float4(q4[2] >> 4u), dl, ml));
            sa4[3] = half4(fma(float4(q4[3] >> 4u), dl, ml));
        } else {
            const uchar4 mask15 = uchar4(15u);
            sa4[0] = half4(fma(float4(q4[0] & mask15), dl, ml));
            sa4[1] = half4(fma(float4(q4[1] & mask15), dl, ml));
            sa4[2] = half4(fma(float4(q4[2] & mask15), dl, ml));
            sa4[3] = half4(fma(float4(q4[3] & mask15), dl, ml));
        }
        device const float4 *h4 = (device const float4 *)(hidden_base + uint64_t(loop_k));
        sb4[0] = half4(h4[0]);
        sb4[1] = half4(h4[1]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(0, 0);
        auto sB = tB.slice(0, 0);
        mm.run(sB, sA, cT);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc, dextents<int32_t, 2>(NR0, NR1));
    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short j = short(sgitg); j < nr1; j += 4) {
        int pid = pair_ids[map_base + uint(j)];
        device float *dst = down_slots + uint64_t(uint(pid)) * uint64_t(args.n_embd) + uint64_t(r0u);
        threadgroup float *src = sc + int(j) * NR0;
        float scale = args.mid_preweighted != 0u ? 1.0f : router_weights[uint(pid)];
        int i = int(tid & 31u);
        device float4 *dst4 = (device float4 *)dst;
        threadgroup float4 *src4 = (threadgroup float4 *)src;
        for (; i < nr0 / 4; i += 32) dst4[i] = src4[i] * scale;
        i = 4 * (nr0 / 4) + int(tid & 31u);
        for (; i < nr0; i += 32) dst[i] = src[i] * scale;
    }
}
#endif

/* =========================================================================
 * Qwen4-Exp Multi-Quant MoE kernels (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S,
 * IQ3_XXS, IQ3_S) — supports GSQ-RCO mixed-precision GGUFs on Metal 4.
 * ========================================================================= */

static inline float qw3_iq2xxs_dot8_f32(device const uchar *blk, uint ib32, uint q8,
        float4 x0, float4 x1, device const ushort *grid16, device const uchar *signs) {
    const float d = float(*(device const half *)blk);
    device const uchar *q = blk + 2u + 8u * ib32;
    const uint packed = uint(*(device const ushort *)(q + 4u)) |
                        (uint(*(device const ushort *)(q + 6u)) << 16u);
    const float db = d * (0.5f + float(packed >> 28u)) * 0.25f;
    const ushort g = grid16[uint(q[q8])];
    const uint sg = uint(signs[(packed >> (7u * q8)) & 127u]);
    const float4 v0 = float4(
        qw3_iq2_grid_value(g, 0u) * ((sg & 1u) ? -1.0f : 1.0f),
        qw3_iq2_grid_value(g, 1u) * ((sg & 2u) ? -1.0f : 1.0f),
        qw3_iq2_grid_value(g, 2u) * ((sg & 4u) ? -1.0f : 1.0f),
        qw3_iq2_grid_value(g, 3u) * ((sg & 8u) ? -1.0f : 1.0f));
    const float4 v1 = float4(
        qw3_iq2_grid_value(g, 4u) * ((sg & 16u) ? -1.0f : 1.0f),
        qw3_iq2_grid_value(g, 5u) * ((sg & 32u) ? -1.0f : 1.0f),
        qw3_iq2_grid_value(g, 6u) * ((sg & 64u) ? -1.0f : 1.0f),
        qw3_iq2_grid_value(g, 7u) * ((sg & 128u) ? -1.0f : 1.0f));
    return db * (dot(v0, x0) + dot(v1, x1));
}

template<uint TYPE>
static inline float qw3_iq1_dot8_f32(device const uchar *blk, uint ib32, uint q8,
        float4 x0, float4 x1, device const ushort *iq1_grid) {
    const uint block_bytes = (TYPE == 19u) ? 50u : 56u;
    const uint lane32 = ib32 * 4u + q8;
    qw3_iq1_group vals = qw3_unpack_iq1_group(blk, block_bytes, lane32, iq1_grid);
    const float4 v0 = float4(qw3_iq1_weight(vals, 0u), qw3_iq1_weight(vals, 1u),
                             qw3_iq1_weight(vals, 2u), qw3_iq1_weight(vals, 3u));
    const float4 v1 = float4(qw3_iq1_weight(vals, 4u), qw3_iq1_weight(vals, 5u),
                             qw3_iq1_weight(vals, 6u), qw3_iq1_weight(vals, 7u));
    return dot(v0, x0) + dot(v1, x1);
}

template<uint TYPE>
static inline uint64_t qw3_q4_iq_block_bytes() {
    if (TYPE == 16u) return 66ull;
    if (TYPE == 17u) return 74ull;
    if (TYPE == 18u) return 98ull;
    if (TYPE == 19u) return 50ull;
    if (TYPE == 21u) return 110ull;
    if (TYPE == 22u) return 82ull;
    return 56ull; /* TYPE == 29u (IQ1_M) */
}

template<uint TYPE>
static inline float qw3_q4_iq_dot8_f32(device const uchar *blk, uint ib32, uint q8,
        float4 x0, float4 x1, device const ushort *grid16,
        device const uchar *signs, device const uchar *iq3s_kgrid) {
    if (TYPE == 16u) return qw3_iq2xxs_dot8_f32(blk, ib32, q8, x0, x1, grid16, signs);
    if (TYPE == 17u) return qw3_iq2xs_dot8_f32(blk, ib32, q8, x0, x1, grid16, signs);
    if (TYPE == 18u) return qw3_iq3xxs_dot8_f32(blk, ib32, q8, x0, x1, grid16, signs);
    if (TYPE == 21u) return qw3_iq3s_dot8_f32(blk, ib32, q8, x0, x1, iq3s_kgrid);
    if (TYPE == 22u) return qw3_iq2s_dot8_f32(blk, ib32, q8, x0, x1, grid16);
    return qw3_iq1_dot8_f32<TYPE>(blk, ib32, q8, x0, x1, grid16);
}

template<uint TYPE>
static inline void qw3_q4_dequant_32_sa4(
        device const uchar *wrow, uint k0,
        device const ushort *grid16, device const uchar *signs,
        device const uchar *iq3s_kgrid, threadgroup half4 *sa4) {
    if (TYPE == 16u) {
        device const uchar *blk = wrow + uint64_t(k0 >> 8u) * 66ull;
        const float d = float(*(device const half *)blk);
        const uint ib32 = (k0 & 255u) >> 5u;
        device const uchar *q = blk + 2u + 8u * ib32;
        const uint packed = uint(*(device const ushort *)(q + 4u)) |
                            (uint(*(device const ushort *)(q + 6u)) << 16u);
        const float db = d * (0.5f + float(packed >> 28u)) * 0.25f;
        for (uint q8 = 0u; q8 < 4u; q8++) {
            const ushort g = grid16[uint(q[q8])];
            const uint sg = uint(signs[(packed >> (7u * q8)) & 127u]);
            sa4[2u * q8] = half4(float4(
                qw3_iq2_grid_value(g, 0u) * ((sg & 1u) ? -db : db),
                qw3_iq2_grid_value(g, 1u) * ((sg & 2u) ? -db : db),
                qw3_iq2_grid_value(g, 2u) * ((sg & 4u) ? -db : db),
                qw3_iq2_grid_value(g, 3u) * ((sg & 8u) ? -db : db)));
            sa4[2u * q8 + 1u] = half4(float4(
                qw3_iq2_grid_value(g, 4u) * ((sg & 16u) ? -db : db),
                qw3_iq2_grid_value(g, 5u) * ((sg & 32u) ? -db : db),
                qw3_iq2_grid_value(g, 6u) * ((sg & 64u) ? -db : db),
                qw3_iq2_grid_value(g, 7u) * ((sg & 128u) ? -db : db)));
        }
        return;
    }
    if (TYPE == 19u || TYPE == 29u) {
        const uint block_bytes = (TYPE == 19u) ? 50u : 56u;
        device const uchar *blk = wrow + uint64_t(k0 >> 8u) * uint64_t(block_bytes);
        const uint ib32 = (k0 & 255u) >> 5u;
        for (uint q8 = 0u; q8 < 4u; q8++) {
            qw3_iq1_group vals = qw3_unpack_iq1_group(blk, block_bytes, ib32 * 4u + q8, grid16);
            sa4[2u * q8] = half4(float4(
                qw3_iq1_weight(vals, 0u), qw3_iq1_weight(vals, 1u),
                qw3_iq1_weight(vals, 2u), qw3_iq1_weight(vals, 3u)));
            sa4[2u * q8 + 1u] = half4(float4(
                qw3_iq1_weight(vals, 4u), qw3_iq1_weight(vals, 5u),
                qw3_iq1_weight(vals, 6u), qw3_iq1_weight(vals, 7u)));
        }
        return;
    }
    qw3_inkling_dequant_32_sa4<TYPE>(wrow, k0, grid16, signs, iq3s_kgrid, sa4);
}

/* Decode gate+up+SwiGLU: grid = (n_active * ((n_ff + 3) / 4), 1, 1), threads = (128, 1, 1) */
template<uint TYPE>
kernel void qw3_q4_moe_gate_up_swiglu_id(
    constant qw3_moe_batch_args &args [[buffer(0)]],
    device const uchar *gate_weights [[buffer(1)]],
    device const uchar *up_weights [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device float *scratch [[buffer(4)]],
    constant int *ids [[buffer(5)]],
    device const ushort *grid16 [[buffer(6)]],
    device const uchar *signs [[buffer(7)]],
    device const uchar *iq3s_kgrid [[buffer(8)]],
    uint group [[threadgroup_position_in_grid]],
    ushort simd_idx [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    const uint groups_per_slot = (args.n_ff + 3u) / 4u;
    const uint slot = group / groups_per_slot;
    const uint row_group = group - slot * groups_per_slot;
    if (slot >= args.n_active) return;
    const uint row = row_group * 4u + uint(simd_idx);
    if (row >= args.n_ff) return;
    const uint expert = uint(ids[slot]);
    const uint64_t row_off = uint64_t(expert) * uint64_t(args.iq3_expert_bytes)
                           + uint64_t(row) * uint64_t(args.iq3_row_bytes);
    device const uchar *wg = gate_weights + row_off;
    device const uchar *wu = up_weights + row_off;
    const uint nb = args.n_in >> 8u;
    const uint ib32 = uint(lane) >> 2u;
    const uint q8 = uint(lane) & 3u;
    const uint x_lane_off = ib32 * 32u + q8 * 8u;
    const uint64_t bsize = qw3_q4_iq_block_bytes<TYPE>();
    float g = 0.0f, u = 0.0f;
    for (uint ib = 0u; ib < nb; ib++) {
        const uint xb = ib * 256u + x_lane_off;
        const float4 x0 = *(device const float4 *)(x + xb);
        const float4 x1 = *(device const float4 *)(x + xb + 4u);
        const uint64_t boff = uint64_t(ib) * bsize;
        g += qw3_q4_iq_dot8_f32<TYPE>(wg + boff, ib32, q8, x0, x1, grid16, signs, iq3s_kgrid);
        u += qw3_q4_iq_dot8_f32<TYPE>(wu + boff, ib32, q8, x0, x1, grid16, signs, iq3s_kgrid);
    }
    g = simd_sum(g);
    u = simd_sum(u);
    if (lane == 0u) {
        scratch[args.hidden_base + slot * args.n_ff + row] = (g / (1.0f + exp(-g))) * u;
    }
}

/* Decode down+reduce (direct OVERWRITE of x0): grid = ((n_embd + 3) / 4, 1, 1), threads = (256, 1, 1), shmem = 32*4 B */
template<uint TYPE>
kernel void qw3_q4_moe_down_reduce_id(
    constant qw3_moe_batch_args &args [[buffer(0)]],
    device const uchar *weights [[buffer(1)]],
    device const float *scratch [[buffer(2)]],
    device float *x0 [[buffer(3)]],
    constant int *ids [[buffer(4)]],
    constant float *router_weights [[buffer(5)]],
    device const ushort *grid16 [[buffer(6)]],
    device const uchar *signs [[buffer(7)]],
    device const uchar *iq3s_kgrid [[buffer(8)]],
    threadgroup float *sh [[threadgroup(0)]],
    uint group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd_idx [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    const uint slot = uint(simd_idx);
    const uint base_row = group * 4u;
    const bool active = slot < args.n_active;
    const uint expert = active ? uint(ids[slot]) : 0u;
    const uint64_t exp_off = uint64_t(expert) * uint64_t(args.down_expert_bytes);
    device const float *x = scratch + args.hidden_base + slot * args.n_ff;
    const uint nb = args.n_ff >> 8u;
    const uint ib32 = uint(lane) >> 2u;
    const uint q8 = uint(lane) & 3u;
    const uint x_lane_off = ib32 * 32u + q8 * 8u;
    const uint64_t bsize = qw3_q4_iq_block_bytes<TYPE>();
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    if (active) {
        for (uint ib = 0u; ib < nb; ib++) {
            const uint xb = ib * 256u + x_lane_off;
            const float4 x_0 = *(device const float4 *)(x + xb);
            const float4 x_1 = *(device const float4 *)(x + xb + 4u);
            const uint64_t boff = uint64_t(ib) * bsize;
            if (base_row < args.n_embd)
                s0 += qw3_q4_iq_dot8_f32<TYPE>(weights + exp_off + uint64_t(base_row) * args.down_row_bytes + boff, ib32, q8, x_0, x_1, grid16, signs, iq3s_kgrid);
            if (base_row + 1u < args.n_embd)
                s1 += qw3_q4_iq_dot8_f32<TYPE>(weights + exp_off + uint64_t(base_row + 1u) * args.down_row_bytes + boff, ib32, q8, x_0, x_1, grid16, signs, iq3s_kgrid);
            if (base_row + 2u < args.n_embd)
                s2 += qw3_q4_iq_dot8_f32<TYPE>(weights + exp_off + uint64_t(base_row + 2u) * args.down_row_bytes + boff, ib32, q8, x_0, x_1, grid16, signs, iq3s_kgrid);
            if (base_row + 3u < args.n_embd)
                s3 += qw3_q4_iq_dot8_f32<TYPE>(weights + exp_off + uint64_t(base_row + 3u) * args.down_row_bytes + boff, ib32, q8, x_0, x_1, grid16, signs, iq3s_kgrid);
        }
    }
    s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
    const float sc = active ? router_weights[slot] : 0.0f;
    if (lane == 0u) {
        sh[slot]       = s0 * sc;
        sh[8u + slot]  = s1 * sc;
        sh[16u + slot] = s2 * sc;
        sh[24u + slot] = s3 * sc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 4u) {
        const uint r = base_row + uint(tid);
        if (r < args.n_embd) {
            float tot = 0.0f;
            for (uint s = 0u; s < args.n_active; s++) tot += sh[uint(tid) * 8u + s];
            x0[r] = tot;
        }
    }
}

/* Small-N prefill gate+up+SwiGLU: grid = (n_tokens * n_active * ((n_ff + 3) / 4), 1, 1), threads = (128, 1, 1) */
template<uint TYPE>
kernel void qw3_q4_moe_gate_up_swiglu_prefill_id(
    constant qw3_moe_prefill_batch_args &args [[buffer(0)]],
    device const uchar *gate_weights [[buffer(1)]],
    device const uchar *up_weights [[buffer(2)]],
    device const float *x1 [[buffer(3)]],
    device float *scratch [[buffer(4)]],
    constant int *ids [[buffer(5)]],
    device const ushort *grid16 [[buffer(6)]],
    device const uchar *signs [[buffer(7)]],
    device const uchar *iq3s_kgrid [[buffer(8)]],
    uint group [[threadgroup_position_in_grid]],
    ushort simd_idx [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    const uint groups_per_pair = (args.n_ff + 3u) / 4u;
    const uint pair = group / groups_per_pair;
    const uint row_group = group - pair * groups_per_pair;
    const uint token = pair / args.n_active;
    const uint slot = pair - token * args.n_active;
    if (token >= args.n_tokens || slot >= args.n_active) return;
    const uint row = row_group * 4u + uint(simd_idx);
    if (row >= args.n_ff) return;
    const uint expert = uint(ids[pair]);
    const uint64_t row_off = uint64_t(expert) * uint64_t(args.iq3_expert_bytes)
                           + uint64_t(row) * uint64_t(args.iq3_row_bytes);
    device const uchar *wg = gate_weights + row_off;
    device const uchar *wu = up_weights + row_off;
    device const float *x = x1 + uint64_t(token) * uint64_t(args.n_in);
    const uint nb = args.n_in >> 8u;
    const uint ib32 = uint(lane) >> 2u;
    const uint q8 = uint(lane) & 3u;
    const uint x_lane_off = ib32 * 32u + q8 * 8u;
    const uint64_t bsize = qw3_q4_iq_block_bytes<TYPE>();
    float g = 0.0f, u = 0.0f;
    for (uint ib = 0u; ib < nb; ib++) {
        const uint xb = ib * 256u + x_lane_off;
        const float4 x0 = *(device const float4 *)(x + xb);
        const float4 x1v = *(device const float4 *)(x + xb + 4u);
        const uint64_t boff = uint64_t(ib) * bsize;
        g += qw3_q4_iq_dot8_f32<TYPE>(wg + boff, ib32, q8, x0, x1v, grid16, signs, iq3s_kgrid);
        u += qw3_q4_iq_dot8_f32<TYPE>(wu + boff, ib32, q8, x0, x1v, grid16, signs, iq3s_kgrid);
    }
    g = simd_sum(g);
    u = simd_sum(u);
    if (lane == 0u) {
        const uint64_t base = uint64_t(token) * uint64_t(args.stride)
                            + uint64_t(args.hidden_offset)
                            + uint64_t(slot) * uint64_t(args.n_ff);
        scratch[base + row] = (g / (1.0f + exp(-g))) * u;
    }
}

/* Small-N prefill down+reduce (adds into zeroed prefillX0): grid = (n_tokens * ((n_embd + 3) / 4), 1, 1), threads = (256, 1, 1), shmem = 32*4 B */
template<uint TYPE>
kernel void qw3_q4_moe_down_prefill_reduce_id(
    constant qw3_moe_prefill_batch_args &args [[buffer(0)]],
    device const uchar *weights [[buffer(1)]],
    device const float *scratch [[buffer(2)]],
    device float *x0 [[buffer(3)]],
    constant int *ids [[buffer(4)]],
    constant float *router_weights [[buffer(5)]],
    device const ushort *grid16 [[buffer(6)]],
    device const uchar *signs [[buffer(7)]],
    device const uchar *iq3s_kgrid [[buffer(8)]],
    threadgroup float *sh [[threadgroup(0)]],
    uint group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd_idx [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    const uint groups_per_tok = (args.n_embd + 3u) / 4u;
    const uint token = group / groups_per_tok;
    const uint row_group = group - token * groups_per_tok;
    if (token >= args.n_tokens) return;
    const uint slot = uint(simd_idx);
    const uint base_row = row_group * 4u;
    const bool active = slot < args.n_active;
    const uint pair = token * args.n_active + slot;
    const uint expert = active ? uint(ids[pair]) : 0u;
    const uint64_t exp_off = uint64_t(expert) * uint64_t(args.down_expert_bytes);
    device const float *x = scratch + uint64_t(token) * uint64_t(args.stride)
                          + uint64_t(args.hidden_offset) + uint64_t(slot) * uint64_t(args.n_ff);
    const uint nb = args.n_ff >> 8u;
    const uint ib32 = uint(lane) >> 2u;
    const uint q8 = uint(lane) & 3u;
    const uint x_lane_off = ib32 * 32u + q8 * 8u;
    const uint64_t bsize = qw3_q4_iq_block_bytes<TYPE>();
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    if (active) {
        for (uint ib = 0u; ib < nb; ib++) {
            const uint xb = ib * 256u + x_lane_off;
            const float4 x_0 = *(device const float4 *)(x + xb);
            const float4 x_1 = *(device const float4 *)(x + xb + 4u);
            const uint64_t boff = uint64_t(ib) * bsize;
            if (base_row < args.n_embd)
                s0 += qw3_q4_iq_dot8_f32<TYPE>(weights + exp_off + uint64_t(base_row) * args.down_row_bytes + boff, ib32, q8, x_0, x_1, grid16, signs, iq3s_kgrid);
            if (base_row + 1u < args.n_embd)
                s1 += qw3_q4_iq_dot8_f32<TYPE>(weights + exp_off + uint64_t(base_row + 1u) * args.down_row_bytes + boff, ib32, q8, x_0, x_1, grid16, signs, iq3s_kgrid);
            if (base_row + 2u < args.n_embd)
                s2 += qw3_q4_iq_dot8_f32<TYPE>(weights + exp_off + uint64_t(base_row + 2u) * args.down_row_bytes + boff, ib32, q8, x_0, x_1, grid16, signs, iq3s_kgrid);
            if (base_row + 3u < args.n_embd)
                s3 += qw3_q4_iq_dot8_f32<TYPE>(weights + exp_off + uint64_t(base_row + 3u) * args.down_row_bytes + boff, ib32, q8, x_0, x_1, grid16, signs, iq3s_kgrid);
        }
    }
    s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
    const float sc = active ? router_weights[pair] : 0.0f;
    if (lane == 0u) {
        sh[slot]       = s0 * sc;
        sh[8u + slot]  = s1 * sc;
        sh[16u + slot] = s2 * sc;
        sh[24u + slot] = s3 * sc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 4u) {
        const uint r = base_row + uint(tid);
        if (r < args.n_embd) {
            float tot = 0.0f;
            for (uint s = 0u; s < args.n_active; s++) tot += sh[uint(tid) * 8u + s];
            x0[uint64_t(token) * uint64_t(args.n_embd) + r] += tot;
        }
    }
}

#ifdef QW3_METAL_HAS_TENSOR
/* Metal 4 MPP mapped prefill gate+up+SwiGLU: parallel gate+up dequant (2 barriers/K-step), shmem = 16384 B (NR1=32) / 9216 B (NR1=16) */
template<uint TYPE, int NR1>
kernel void qw3_q4_moe_gate_up_swiglu_mapped_mpp_id(
    constant qw3_moe_prefill_batch_args &args [[buffer(0)]],
    device const uchar *gate_weights [[buffer(1)]],
    device const uchar *up_weights [[buffer(2)]],
    device const float *x1 [[buffer(3)]],
    device float *scratch [[buffer(4)]],
    device const uint *counts [[buffer(5)]],
    device const int *pair_ids [[buffer(6)]],
    device const uint *block_ids [[buffer(7)]],
    device const float *router_weights [[buffer(8)]],
    device const ushort *grid16 [[buffer(9)]],
    device const uchar *signs [[buffer(10)]],
    device const uchar *iq3s_kgrid [[buffer(11)]],
    threadgroup char *shmem [[threadgroup(0)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half *sa_g = (threadgroup half *)shmem;
    threadgroup half *sa_u = (threadgroup half *)(shmem + 4096);
    threadgroup half *sb   = (threadgroup half *)(shmem + 8192);
    threadgroup float *sc  = (threadgroup float *)shmem;
    constexpr int NR0 = 64;
    constexpr int NK  = 32;
    constexpr int NL1 = NK / 8;
    uint r0u = group.y * NR0;
    uint expert = group.z;
    uint r1u = group.x * NR1;
    if (args.compact_blocks != 0u) {
        uint block = block_ids[group.x];
        expert = block & 255u;
        r1u = block >> 8u;
    }
    uint count = counts[expert];
    if (r0u >= args.n_ff || r1u >= count) return;
    int nr0 = int(min(uint(NR0), args.n_ff - r0u));
    int nr1 = int(min(uint(NR1), count - r1u));
    const bool is_up = tid >= 64u;
    const int lr0 = min(int(tid & 63u), nr0 - 1);
    const int lr1 = min(int(tid) / NL1, nr1 - 1);
    const uint row = r0u + uint(lr0);
    const uint map_base = expert * args.n_tokens + r1u;
    auto tAg = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa_g, dextents<int32_t, 2>(NK, NR0));
    auto tAu = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa_u, dextents<int32_t, 2>(NK, NR0));
    auto tB  = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sb,   dextents<int32_t, 2>(NK, NR1));
    matmul2d<matmul2d_descriptor(NR1, NR0, NK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> mm;
    auto cGate = mm.template get_destination_cooperative_tensor<decltype(tAg), decltype(tB), float>();
    auto cUp   = mm.template get_destination_cooperative_tensor<decltype(tAu), decltype(tB), float>();
    const uint64_t row_off = uint64_t(expert) * uint64_t(args.iq3_expert_bytes)
                           + uint64_t(row) * uint64_t(args.iq3_row_bytes);
    device const uchar *wrow = (is_up ? up_weights : gate_weights) + row_off;
    threadgroup half4 *sa4 = (threadgroup half4 *)((is_up ? sa_u : sa_g) + int(tid & 63u) * NK);
    const int pid_b = pair_ids[map_base + uint(lr1)];
    const uint token_b = uint(pid_b) / args.n_active;
    device const float *x_base = x1 + uint64_t(token_b) * uint64_t(args.n_embd) + uint64_t((uint(tid) & 3u) * 8u);
    threadgroup half4 *sb4 = (threadgroup half4 *)(sb + NK * (int(tid) >> 2) + 8 * (int(tid) & 3));
    for (uint loop_k = 0u; loop_k < args.n_in; loop_k += NK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qw3_q4_dequant_32_sa4<TYPE>(wrow, loop_k, grid16, signs, iq3s_kgrid, sa4);
        device const float4 *x4 = (device const float4 *)(x_base + uint64_t(loop_k));
        if (tid < NR1 * NL1) {
            sb4[0] = half4(x4[0]);
            sb4[1] = half4(x4[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sB  = tB.slice(0, 0);
        auto sAg = tAg.slice(0, 0);
        auto sAu = tAu.slice(0, 0);
        mm.run(sB, sAg, cGate);
        mm.run(sB, sAu, cUp);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tGate = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc, dextents<int32_t, 2>(NR0, NR1));
    auto tUp   = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc + NR0 * NR1, dextents<int32_t, 2>(NR0, NR1));
    cGate.store(tGate);
    cUp.store(tUp);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short j = short(sgitg); j < nr1; j += 4) {
        int pid = pair_ids[map_base + uint(j)];
        device float *dst = scratch + uint64_t(uint(pid)) * uint64_t(args.n_ff) + uint64_t(r0u);
        threadgroup float *src_gate = sc + int(j) * NR0;
        threadgroup float *src_up = sc + NR0 * NR1 + int(j) * NR0;
        float scale = args.mid_preweighted != 0u ? router_weights[uint(pid)] : 1.0f;
        int i = int(tid & 31u);
        device float4 *dst4 = (device float4 *)dst;
        threadgroup float4 *gate4 = (threadgroup float4 *)src_gate;
        threadgroup float4 *up4 = (threadgroup float4 *)src_up;
        for (; i < nr0 / 4; i += 32) {
            float4 g = gate4[i];
            dst4[i] = ((g / (float4(1.0f) + exp(-g))) * up4[i]) * scale;
        }
        i = 4 * (nr0 / 4) + int(tid & 31u);
        for (; i < nr0; i += 32) {
            float g = src_gate[i];
            dst[i] = ((g / (1.0f + exp(-g))) * src_up[i]) * scale;
        }
    }
}

/* Metal 4 MPP mapped prefill down: shmem = 8192 B (NR1=32) / 5120 B (NR1=16) */
template<uint TYPE, int NR1>
kernel void qw3_q4_moe_down_mapped_mpp_id(
    constant qw3_moe_prefill_batch_args &args [[buffer(0)]],
    device const uchar *weights [[buffer(1)]],
    device const float *mid [[buffer(2)]],
    device float *down_slots [[buffer(3)]],
    device const uint *counts [[buffer(4)]],
    device const int *pair_ids [[buffer(5)]],
    device const float *router_weights [[buffer(6)]],
    device const uint *block_ids [[buffer(7)]],
    device const ushort *grid16 [[buffer(8)]],
    device const uchar *signs [[buffer(9)]],
    device const uchar *iq3s_kgrid [[buffer(10)]],
    threadgroup char *shmem [[threadgroup(0)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half *sa  = (threadgroup half *)shmem;
    threadgroup half *sb  = (threadgroup half *)(shmem + 4096);
    threadgroup float *sc = (threadgroup float *)shmem;
    constexpr int NR0 = 64;
    constexpr int NK  = 32;
    constexpr int NL1 = NK / 8;
    /* For NR1=16, assign sb loads to simdgroups 2..3 (tid 64..127) so weight
       dequantization (tid 0..63) and activation loads overlap in parallel. */
    constexpr int B_TID_BASE = (NR1 == 16) ? 64 : 0;
    uint r0u = group.y * NR0;
    uint expert = group.z;
    uint r1u = group.x * NR1;
    if (args.compact_blocks != 0u) {
        uint block = block_ids[group.x];
        expert = block & 255u;
        r1u = block >> 8u;
    }
    uint count = counts[expert];
    if (r0u >= args.n_embd || r1u >= count) return;
    int nr0 = int(min(uint(NR0), args.n_embd - r0u));
    int nr1 = int(min(uint(NR1), count - r1u));
    const int lr0 = min(int(tid & 63u), nr0 - 1);
    const int b_tid = max(0, int(tid) - B_TID_BASE);
    const int lr1 = min(b_tid / NL1, nr1 - 1);
    const uint row = r0u + uint(lr0);
    const uint map_base = expert * args.n_tokens + r1u;
    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa, dextents<int32_t, 2>(NK, NR0));
    auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sb, dextents<int32_t, 2>(NK, NR1));
    matmul2d<matmul2d_descriptor(NR1, NR0, NK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    device const uchar *wrow = weights + uint64_t(expert) * uint64_t(args.down_expert_bytes)
                             + uint64_t(row) * uint64_t(args.down_row_bytes);
    threadgroup half4 *sa4 = (threadgroup half4 *)(sa + int(tid) * NK);
    const bool load_b = int(tid) >= B_TID_BASE && int(tid) < B_TID_BASE + NR1 * NL1;
    const int pid_b = load_b ? pair_ids[map_base + uint(lr1)] : 0;
    device const float *hidden_base = mid + uint64_t(uint(pid_b)) * uint64_t(args.n_ff) + uint64_t((uint(b_tid) & 3u) * 8u);
    threadgroup half4 *sb4 = (threadgroup half4 *)(sb + NK * (b_tid >> 2) + 8 * (b_tid & 3));
    for (uint loop_k = 0u; loop_k < args.n_ff; loop_k += NK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64u) {
            qw3_q4_dequant_32_sa4<TYPE>(wrow, loop_k, grid16, signs, iq3s_kgrid, sa4);
        }
        if (load_b) {
            device const float4 *h4 = (device const float4 *)(hidden_base + uint64_t(loop_k));
            sb4[0] = half4(h4[0]);
            sb4[1] = half4(h4[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(0, 0);
        auto sB = tB.slice(0, 0);
        mm.run(sB, sA, cT);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc, dextents<int32_t, 2>(NR0, NR1));
    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short j = short(sgitg); j < nr1; j += 4) {
        int pid = pair_ids[map_base + uint(j)];
        device float *dst = down_slots + uint64_t(uint(pid)) * uint64_t(args.n_embd) + uint64_t(r0u);
        threadgroup float *src = sc + int(j) * NR0;
        float scale = args.mid_preweighted != 0u ? 1.0f : router_weights[uint(pid)];
        int i = int(tid & 31u);
        device float4 *dst4 = (device float4 *)dst;
        threadgroup float4 *src4 = (threadgroup float4 *)src;
        for (; i < nr0 / 4; i += 32) dst4[i] = src4[i] * scale;
        i = 4 * (nr0 / 4) + int(tid & 31u);
        for (; i < nr0; i += 32) dst[i] = src[i] * scale;
    }
}
#endif

#ifdef QW3_METAL_HAS_TENSOR
#define QW3_INST_Q4_MOE_MPP_TILE(T, N, SUFFIX) \
    template [[host_name("qw3_q4_moe_gu_mpp" SUFFIX "_t" #T)]] kernel void qw3_q4_moe_gate_up_swiglu_mapped_mpp_id<T##u, N>( \
        constant qw3_moe_prefill_batch_args &, device const uchar *, device const uchar *, device const float *, device float *, \
        device const uint *, device const int *, device const uint *, device const float *, \
        device const ushort *, device const uchar *, device const uchar *, threadgroup char *, uint3, ushort, ushort); \
    template [[host_name("qw3_q4_moe_dn_mpp" SUFFIX "_t" #T)]] kernel void qw3_q4_moe_down_mapped_mpp_id<T##u, N>( \
        constant qw3_moe_prefill_batch_args &, device const uchar *, device const float *, device float *, \
        device const uint *, device const int *, device const float *, device const uint *, \
        device const ushort *, device const uchar *, device const uchar *, threadgroup char *, uint3, ushort, ushort);
#define QW3_INST_Q4_MOE_MPP(T) \
    QW3_INST_Q4_MOE_MPP_TILE(T, 32, "") \
    QW3_INST_Q4_MOE_MPP_TILE(T, 16, "16")
#else
#define QW3_INST_Q4_MOE_MPP(T)
#endif

#define QW3_INST_Q4_MOE(T) \
    template [[host_name("qw3_q4_moe_gu_t" #T)]] kernel void qw3_q4_moe_gate_up_swiglu_id<T##u>( \
        constant qw3_moe_batch_args &, device const uchar *, device const uchar *, device const float *, device float *, \
        constant int *, device const ushort *, device const uchar *, device const uchar *, uint, ushort, ushort); \
    template [[host_name("qw3_q4_moe_dn_t" #T)]] kernel void qw3_q4_moe_down_reduce_id<T##u>( \
        constant qw3_moe_batch_args &, device const uchar *, device const float *, device float *, \
        constant int *, constant float *, device const ushort *, device const uchar *, device const uchar *, threadgroup float *, uint, ushort, ushort, ushort); \
    template [[host_name("qw3_q4_moe_gu_pf_t" #T)]] kernel void qw3_q4_moe_gate_up_swiglu_prefill_id<T##u>( \
        constant qw3_moe_prefill_batch_args &, device const uchar *, device const uchar *, device const float *, device float *, \
        constant int *, device const ushort *, device const uchar *, device const uchar *, uint, ushort, ushort); \
    template [[host_name("qw3_q4_moe_dn_pf_t" #T)]] kernel void qw3_q4_moe_down_prefill_reduce_id<T##u>( \
        constant qw3_moe_prefill_batch_args &, device const uchar *, device const float *, device float *, \
        constant int *, constant float *, device const ushort *, device const uchar *, device const uchar *, threadgroup float *, uint, ushort, ushort, ushort); \
    QW3_INST_Q4_MOE_MPP(T)

QW3_INST_Q4_MOE(16)
QW3_INST_Q4_MOE(17)
QW3_INST_Q4_MOE(18)
QW3_INST_Q4_MOE(19)
QW3_INST_Q4_MOE(21)
QW3_INST_Q4_MOE(22)
QW3_INST_Q4_MOE(29)
