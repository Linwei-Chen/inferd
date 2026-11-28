// Adapted from the oMLX 0.7.0 GLM DSA NAX kernels as integrated in mlx-serve.
// Copyright 2025 oMLX contributors
// Copyright 2026 David Dalcu
// SPDX-License-Identifier: Apache-2.0
// This variant reads InferD's physical pages directly and supports ragged batches.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct GlmNaxPageRow { uint pages, position, shift; };
struct GlmNaxWorkRange { uint begin, end, slot; };
struct GlmNaxMlaRow { uint pages, selected, count, pos, shift; };
struct GlmNaxMlaArgs { uint heads; float scale; };

// Decode tiles score one query's 32 heads against 64 indexed pools per group.
kernel void glm5_next_dsa_scores_decode_nax(
    device const bfloat* q [[buffer(0)]], device const bfloat* w [[buffer(1)]],
    device const bfloat* k [[buffer(2)]], device const uint* pages [[buffer(3)]],
    device const GlmNaxPageRow* rows [[buffer(4)]], device float* out [[buffer(5)]],
    constant uint& max_pools [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr int D = 128;
    const GlmNaxPageRow row = rows[group.y];
    const uint complete = (row.position + 1) / 4;
    const uint start = group.x * 64;
    if (complete <= 512 || start >= complete) return;
    const uint key_part = sg / 2, head_part = sg % 2;
    const uint key0 = start + key_part * 32;
    const short fm = short(((lane >> 2) & 4) | ((lane >> 1) & 3));
    const short fn = short((((lane >> 2) & 2) | (lane & 1)) * 4);
    const uint h0 = head_part * 16 + fm;
    const device bfloat* qa = q + (ulong(group.y) * 32 + h0) * D + fn;
    const device bfloat* qb = qa + 8 * D;
    device const bfloat* keys[2][2];
    for (uint tile = 0; tile < 2; ++tile)
        for (uint i = 0; i < 2; ++i) {
            const uint p = min(key0 + tile * 16 + fm + i * 8, complete - 1) + row.shift;
            const uint page = pages[ulong(row.pages) + p / 8];
            keys[tile][i] = k + (ulong(page) * 8 + p % 8) * D + fn;
        }
    constexpr auto desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto b = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a)>, metal::remove_addrspace_t<decltype(b)>, float>();
    for (uint i = 0; i < 16; ++i) c[i] = 0.0f;
    for (uint d = 0; d < D; d += 16) {
        for (uint j = 0; j < 4; ++j) {
            a[j] = qa[d + j];
            a[4 + j] = qb[d + j];
            for (uint tile = 0; tile < 2; ++tile)
                for (uint i = 0; i < 2; ++i)
                    b[tile * 8 + i * 4 + j] = keys[tile][i][d + j];
        }
        op.run(a, b, c);
    }
    const float wa = float(w[ulong(group.y) * 32 + h0]);
    const float wb = float(w[ulong(group.y) * 32 + h0 + 8]);
    threadgroup float partial[2][2][32];
    for (uint tile = 0; tile < 2; ++tile)
        for (uint j = 0; j < 4; ++j) {
            const uint x = tile * 8 + j;
            float score = max(c[x], 0.0f) * wa + max(c[x + 4], 0.0f) * wb;
            score += simd_shuffle_xor(score, 2);
            score += simd_shuffle_xor(score, 4);
            score += simd_shuffle_xor(score, 16);
            if ((lane & 22) == 0) partial[key_part][head_part][tile * 16 + fn + j] = score;
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (head_part == 0 && key0 + lane < complete)
        out[ulong(group.y) * max_pools + key0 + lane] =
            (partial[key_part][0][lane] + partial[key_part][1][lane]) * 0.015625f;
}

// One 64-by-64 tile of pooled-key scores per sequence. K keys stay in their original pages.
kernel void glm5_next_dsa_scores_nax(
    device const bfloat* q [[buffer(0)]], device const bfloat* w [[buffer(1)]],
    device const bfloat* k [[buffer(2)]], device const uint* pages [[buffer(3)]],
    device const GlmNaxPageRow* rows [[buffer(4)]], device float* out [[buffer(5)]],
    constant uint& max_pools [[buffer(6)]], device const GlmNaxWorkRange* ranges [[buffer(7)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {
    using T = bfloat;
    constexpr int D = 128, ratio = 4, H = 32, WM = 2, WN = 2;
    const GlmNaxWorkRange range = ranges[threadgroup_position_in_grid.z];
    const GlmNaxPageRow row = rows[range.begin];
    const int S = int(range.end - range.begin);
    const int before = int(row.position);
    const int pool_len = (before + S) / ratio;
    if (pool_len <= 512) return;
    const int P = int(max_pools);
    q += ulong(range.begin) * H * D;
    w += ulong(range.begin) * H;
    out += ulong(range.begin) * max_pools;
    const int q_row_stride = H * D;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int sm = int(threadgroup_position_in_grid.y) * (32 * WM) + int(sg / WN) * 32;
    const int sn = int(threadgroup_position_in_grid.x) * (32 * WN) + int(sg % WN) * 32;

    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);

    // Every score of the block is masked when its first pooled key is not
    // yet complete for the block's last query row.
    const int s_last = min(sm + 31, S - 1);
    const bool live = sm < S && sn < P && sn < pool_len &&
        (sn + 1) * ratio - 1 <= before + s_last;

    float acc[2][16];
    for (short a = 0; a < 2; ++a) {
        for (short e = 0; e < 16; ++e) {
            acc[a][e] = 0.0f;
        }
    }

    int qrow[2][2];
    for (short tm = 0; tm < 2; ++tm) {
        for (short i = 0; i < 2; ++i) {
            qrow[tm][i] = min(sm + tm * 16 + fm + i * 8, S - 1);
        }
    }

    if (live) {
        constexpr auto desc = matmul2d_descriptor(
            16, 32, 16, false, true, true,
            matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroup> op;

        int krow[2][2];
        for (short tn = 0; tn < 2; ++tn) {
            for (short i = 0; i < 2; ++i) {
                krow[tn][i] = min(sn + tn * 16 + fm + i * 8, pool_len - 1);
            }
        }
        const device T* kbase[2][2];
        for (short tn = 0; tn < 2; ++tn) {
            for (short i = 0; i < 2; ++i) {
                const uint bucket = uint(krow[tn][i]) + row.shift;
                const uint page = pages[ulong(row.pages) + bucket / 8];
                kbase[tn][i] = k + (ulong(page) * 8 + bucket % 8) * D + fn;
            }
        }

        for (int h = 0; h < H; ++h) {
            auto ct_a0 = op.template get_left_input_cooperative_tensor<T, T, float>();
            auto ct_a1 = op.template get_left_input_cooperative_tensor<T, T, float>();
            auto ct_b = op.template get_right_input_cooperative_tensor<T, T, float>();
            auto c0 = op.template get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(ct_a0)>,
                metal::remove_addrspace_t<decltype(ct_b)>, float>();
            auto c1 = op.template get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(ct_a0)>,
                metal::remove_addrspace_t<decltype(ct_b)>, float>();
            for (short e = 0; e < 16; ++e) {
                c0[e] = 0.0f;
                c1[e] = 0.0f;
            }
            const device T* a00 = q + ulong(qrow[0][0]) * q_row_stride + h * D + fn;
            const device T* a01 = q + ulong(qrow[0][1]) * q_row_stride + h * D + fn;
            const device T* a10 = q + ulong(qrow[1][0]) * q_row_stride + h * D + fn;
            const device T* a11 = q + ulong(qrow[1][1]) * q_row_stride + h * D + fn;
            for (short kk = 0; kk < D; kk += 16) {
                for (short j = 0; j < 4; ++j) {
                    ct_a0[j] = a00[kk + j];
                    ct_a0[4 + j] = a01[kk + j];
                    ct_a1[j] = a10[kk + j];
                    ct_a1[4 + j] = a11[kk + j];
                }
                for (short tn = 0; tn < 2; ++tn) {
                    for (short i = 0; i < 2; ++i) {
                        for (short j = 0; j < 4; ++j) {
                            ct_b[tn * 8 + i * 4 + j] = kbase[tn][i][kk + j];
                        }
                    }
                }
                op.run(ct_a0, ct_b, c0);
                op.run(ct_a1, ct_b, c1);
            }
            // relu * head weight in fp32, heads accumulated in order.
            for (short i = 0; i < 2; ++i) {
                const float w0 = float(w[ulong(qrow[0][i]) * H + h]);
                const float w1 = float(w[ulong(qrow[1][i]) * H + h]);
                for (short tn = 0; tn < 2; ++tn) {
                    for (short j = 0; j < 4; ++j) {
                        const short e = tn * 8 + i * 4 + j;
                        acc[0][e] += max(float(c0[e]), 0.0f) * w0;
                        acc[1][e] += max(float(c1[e]), 0.0f) * w1;
                    }
                }
            }
        }
    }

    const float masked = -1e30f;
    for (short tm = 0; tm < 2; ++tm) {
        for (short i = 0; i < 2; ++i) {
            const int s = sm + tm * 16 + fm + i * 8;
            if (s >= S) {
                continue;
            }
            for (short tn = 0; tn < 2; ++tn) {
                for (short j = 0; j < 4; ++j) {
                    const int p = sn + tn * 16 + fn + j;
                    if (p >= P) {
                        continue;
                    }
                    const bool valid = p < pool_len && (p + 1) * ratio - 1 <= before + s;
                    out[ulong(s) * P + p] = valid ? acc[tm][tn * 8 + i * 4 + j] * 0.015625f : masked;
                }
            }
        }
    }
}

// Each group processes 32 query heads and gathers its 128-key tiles from physical pages.
template <bool KV8>
kernel void glm5_next_mla_paged_nax_impl(
    device const bfloat* q [[buffer(0)]], device const bfloat* kv [[buffer(1)]],
    device const uint* pages [[buffer(2)]], device const int* idx [[buffer(3)]],
    device const GlmNaxMlaRow* rows [[buffer(4)]], device bfloat* out [[buffer(5)]],
    constant GlmNaxMlaArgs& args [[buffer(6)]], device const float* latent_scales [[buffer(7)]],
    uint2 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {
    using T = bfloat;
    constexpr int D = 512;
    constexpr int BK = 128;
    const float scale_log2 = args.scale * 1.44269504088896341f;
    const int qi = int(threadgroup_position_in_grid.x);
    const int hh = int(threadgroup_position_in_grid.y);
    const GlmNaxMlaRow row = rows[qi];
    const int TOPK = int(row.count);
    const size_t query_offset = size_t(qi) * args.heads * D;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tid = sg * 32 + lane;
    const int hg = int(sg) / 4;
    const int j4 = int(sg) % 4;   // QK + softmax: key quarter; PV: dim quarter
    const int head0 = hh * 32 + hg * 16;

    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    // Lanes with fn == 0: one per row (fm) of a fragment after the
    // xor-1 / xor-8 row reductions.
    const bool row_writer = (lane & 9u) == 0u;

    threadgroup int sel[2][BK];
    threadgroup int live[2][BK / 32];
    threadgroup float red_max[2][4][16];
    threadgroup float red_sum[2][4][16];
    // P pieces per (head group, 16-key step, lane): the 8 values of the
    // lane's fragment slots (rows fm, fm + 8 x keys fn .. fn + 3).
    threadgroup half p_hi[2][BK / 16][32 * 8];
    threadgroup half p_lo[2][BK / 16][32 * 8];

    constexpr auto qk_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(
        16, 32, 16, false, false, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    auto pa = pv_op.template get_left_input_cooperative_tensor<half, T, float>();
    auto pm = pv_op.template get_left_input_cooperative_tensor<half, T, float>();
    auto pb = pv_op.template get_right_input_cooperative_tensor<half, T, float>();
    auto o0 = pv_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o1 = pv_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o2 = pv_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o3 = pv_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    for (short e = 0; e < 16; ++e) {
        o0[e] = 0.0f;
        o1[e] = 0.0f;
        o2[e] = 0.0f;
        o3[e] = 0.0f;
    }
    float m_run[2] = {-FLT_MAX, -FLT_MAX};
    float l_run[2] = {0.0f, 0.0f};

    const device T* qr0 = q + query_offset + ulong(head0 + fm) * D + fn;
    const device T* qr1 = q + query_offset + ulong(head0 + fm + 8) * D + fn;
    const device int* idx_row = idx + row.selected;

    auto read_latent = [&](int physical, int column) -> T {
        if (physical < 0) return T(0);
        const ulong offset = ulong(physical) * D + column;
        if constexpr (KV8) {
            device const char* packed = reinterpret_cast<device const char*>(kv);
            return T(float(packed[offset]) * latent_scales[physical]);
        } else return kv[offset];
    };

    auto stage = [&](int t, int b) {
        if (tid < uint(BK)) {
            const int slot = t * BK + int(tid);
            int kp = slot < TOPK ? int(idx_row[slot]) : -1;
            if (kp < 0 || uint(kp) > row.pos) {
                kp = -1;
            } else {
                const uint at = uint(kp) + row.shift;
                kp = int(pages[ulong(row.pages) + at / 32] * 32 + at % 32);
            }
            sel[b][tid] = kp;
            const bool any_live = simd_any(kp >= 0);
            if (lane == 0) {
                live[b][sg] = any_live ? 1 : 0;
            }
        }
    };

    const int n_tiles = (TOPK + BK - 1) / BK;
    stage(0, 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int t = 0; t < n_tiles; ++t) {
        const int buf = t & 1;
        const int tile_keys = min(BK, TOPK - t * BK);
        // Unused slots sort last in the indexer's top-k rows: skip tiles
        // with no live key (uniform across the threadgroup).
        if ((live[buf][0] | live[buf][1] | live[buf][2] | live[buf][3]) == 0) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t + 1 < n_tiles) {
                stage(t + 1, buf ^ 1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        // ---- S = Q K^T for key quarter j4 (16 heads x 32 keys).
        auto qa = qk_op.template get_left_input_cooperative_tensor<T, T, float>();
        auto kb = qk_op.template get_right_input_cooperative_tensor<T, T, float>();
        auto sc = qk_op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(qa)>, metal::remove_addrspace_t<decltype(kb)>, float>();
        for (short e = 0; e < 16; ++e) {
            sc[e] = 0.0f;
        }
        if (j4 * 32 < tile_keys) {
            int kr[2][2];
            for (short tn = 0; tn < 2; ++tn) {
                for (short i = 0; i < 2; ++i) {
                    kr[tn][i] = sel[buf][j4 * 32 + tn * 16 + fm + i * 8];
                }
            }
            _Pragma("clang loop unroll_count(4)")
            for (short kk = 0; kk < D; kk += 16) {
                for (short j = 0; j < 4; ++j) {
                    qa[j] = qr0[kk + j];
                    qa[4 + j] = qr1[kk + j];
                }
                for (short tn = 0; tn < 2; ++tn) {
                    for (short i = 0; i < 2; ++i) {
                        for (short j = 0; j < 4; ++j) {
                            kb[tn * 8 + i * 4 + j] = read_latent(kr[tn][i], fn + kk + j);
                        }
                    }
                }
                qk_op.run(qa, kb, sc);
            }
        }
        bool ok[2][4];
        for (short tn = 0; tn < 2; ++tn) {
            for (short j = 0; j < 4; ++j) {
                ok[tn][j] = sel[buf][j4 * 32 + tn * 16 + fn + j] >= 0;
            }
        }
        // Partial row max of the raw scores over the quarter (scale > 0 and
        // rounding is monotonic: max(s) * c == max(s * c) bitwise).
        float pmx[2];
        for (short i = 0; i < 2; ++i) {
            float m = -FLT_MAX;
            for (short tn = 0; tn < 2; ++tn) {
                for (short j = 0; j < 4; ++j) {
                    m = ok[tn][j] ? max(m, float(sc[tn * 8 + i * 4 + j])) : m;
                }
            }
            m = max(m, simd_shuffle_xor(m, ushort(1)));
            m = max(m, simd_shuffle_xor(m, ushort(8)));
            pmx[i] = m;
        }
        if (row_writer) {
            red_max[hg][j4][fm] = pmx[0];
            red_max[hg][j4][fm + 8] = pmx[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t + 1 < n_tiles) {
            stage(t + 1, buf ^ 1);
        }

        // ---- Tile row max (the same value in the 4 simdgroups of the group).
        float factor[2];
        float mnew[2];
        for (short i = 0; i < 2; ++i) {
            const int r = fm + i * 8;
            const float m = max(max(red_max[hg][0][r], red_max[hg][1][r]),
                                max(red_max[hg][2][r], red_max[hg][3][r]));
            // no usable key in the tile: keep the running max
            const float cand = m == -FLT_MAX ? -FLT_MAX : m * scale_log2;
            mnew[i] = max(m_run[i], cand);
            factor[i] = fast::exp2(m_run[i] - mnew[i]);
            m_run[i] = mnew[i];
        }
        // ---- P of this quarter, once: exp2, fp16 hi + lo pieces, row sums.
        float rs[2] = {0.0f, 0.0f};
        for (short tn = 0; tn < 2; ++tn) {
            vec<half, 8> h;
            vec<half, 8> lo;
            for (short i = 0; i < 2; ++i) {
                for (short j = 0; j < 4; ++j) {
                    const float e = ok[tn][j]
                        ? fast::exp2(float(sc[tn * 8 + i * 4 + j]) * scale_log2 - mnew[i])
                        : 0.0f;
                    const half hi = half(e);
                    h[i * 4 + j] = hi;
                    lo[i * 4 + j] = half(e - float(hi));
                    rs[i] += e;
                }
            }
            const int ks = j4 * 2 + tn;
            *(threadgroup vec<half, 8>*)(&p_hi[hg][ks][lane * 8]) = h;
            *(threadgroup vec<half, 8>*)(&p_lo[hg][ks][lane * 8]) = lo;
        }
        for (short i = 0; i < 2; ++i) {
            rs[i] += simd_shuffle_xor(rs[i], ushort(1));
            rs[i] += simd_shuffle_xor(rs[i], ushort(8));
        }
        if (row_writer) {
            red_sum[hg][j4][fm] = rs[0];
            red_sum[hg][j4][fm + 8] = rs[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---- O = O * factor + P V for dim quarter j4 over the whole tile.
        // (factor == 1 exactly for every row of the simdgroup: O * 1 == O.)
        if (!simd_all(factor[0] == 1.0f && factor[1] == 1.0f)) {
            for (short e = 0; e < 16; ++e) {
                const float f = factor[(e >> 2) & 1];
                o0[e] *= f;
                o1[e] *= f;
                o2[e] *= f;
                o3[e] *= f;
            }
        }
        for (short i = 0; i < 2; ++i) {
            const int r = fm + i * 8;
            const float tsum = ((red_sum[hg][0][r] + red_sum[hg][1][r]) + red_sum[hg][2][r]) + red_sum[hg][3][r];
            l_run[i] = l_run[i] * factor[i] + tsum;
        }
        const int n_ks = (tile_keys + 15) / 16;
        for (short ks = 0; ks < n_ks; ++ks) {
            const vec<half, 8> h = *(const threadgroup vec<half, 8>*)(&p_hi[hg][ks][lane * 8]);
            const vec<half, 8> lo = *(const threadgroup vec<half, 8>*)(&p_lo[hg][ks][lane * 8]);
            for (short e = 0; e < 8; ++e) {
                pa[e] = h[e];
                pm[e] = lo[e];
            }
            const int kp0 = sel[buf][ks * 16 + fm];
            const int kp1 = sel[buf][ks * 16 + fm + 8];
            const int column = j4 * 128 + fn;
            for (short np = 0; np < 4; ++np) {
                for (short tn = 0; tn < 2; ++tn) {
                    for (short j = 0; j < 4; ++j) {
                        pb[tn * 8 + j] = read_latent(kp0, column + np * 32 + tn * 16 + j);
                        pb[tn * 8 + 4 + j] = read_latent(kp1, column + np * 32 + tn * 16 + j);
                    }
                }
                if (np == 0) {
                    pv_op.run(pa, pb, o0);
                    pv_op.run(pm, pb, o0);
                } else if (np == 1) {
                    pv_op.run(pa, pb, o1);
                    pv_op.run(pm, pb, o1);
                } else if (np == 2) {
                    pv_op.run(pa, pb, o2);
                    pv_op.run(pm, pb, o2);
                } else {
                    pv_op.run(pa, pb, o3);
                    pv_op.run(pm, pb, o3);
                }
            }
        }
    }

    for (short i = 0; i < 2; ++i) {
        device T* orow = out + query_offset + ulong(head0 + fm + i * 8) * D + j4 * 128 + fn;
        const float denom = l_run[i] > 0.0f ? l_run[i] : 1.0f;
        for (short tn = 0; tn < 2; ++tn) {
            for (short j = 0; j < 4; ++j) {
                const short e = tn * 8 + i * 4 + j;
                orow[tn * 16 + j] = T(o0[e] / denom);
                orow[32 + tn * 16 + j] = T(o1[e] / denom);
                orow[64 + tn * 16 + j] = T(o2[e] / denom);
                orow[96 + tn * 16 + j] = T(o3[e] / denom);
            }
        }
    }
}

#define GLM_MLA_PAGED_NAX(KV8, NAME) \
template [[host_name(NAME)]] kernel void glm5_next_mla_paged_nax_impl<KV8>( \
    device const bfloat*, device const bfloat*, device const uint*, device const int*, device const GlmNaxMlaRow*, \
    device bfloat*, constant GlmNaxMlaArgs&, device const float*, uint2, uint, uint);
GLM_MLA_PAGED_NAX(false, "glm5_next_mla_paged_nax")
GLM_MLA_PAGED_NAX(true, "glm5_next_mla_paged_nax_kv8")
#undef GLM_MLA_PAGED_NAX
