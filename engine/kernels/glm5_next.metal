#include <metal_stdlib>
using namespace metal;

// 供连续批处理使用。每个序列在当前步的一段行对应一个独立的状态槽。
struct GlmKdaRange { uint begin, end, slot; };
struct GlmKdaArgs { uint heads, tape; };

// KDA 的向量遗忘门。q/k 已归一化，q 已缩放，decay 和 beta 已过激活。
// 四个 SIMD 组各更新一个值维度，FP32 状态布局为 [slot, head, value, key]。
kernel void glm5_next_kda_delta(
    device const float* q [[buffer(0)]], device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]], device const float* decay [[buffer(3)]],
    device const float* beta [[buffer(4)]], device float* state [[buffer(5)]],
    device float* out [[buffer(6)]], device float* tape [[buffer(7)]],
    device const GlmKdaRange* ranges [[buffer(8)]], constant GlmKdaArgs& args [[buffer(9)]],
    uint3 group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint dim = 128;
    const uint h = group.x;
    const uint vi = group.y * 4 + simd;
    const GlmKdaRange range = ranges[group.z];

    const size_t offset = ((size_t(range.slot) * args.heads + h) * dim + vi) * dim;
    const uint ki = 4 * lane;
    float4 row = *reinterpret_cast<device const float4*>(state + offset + ki);

    for (uint token = range.begin; token < range.end; ++token) {
        const size_t hv = (size_t(token) * args.heads + h) * dim;
        const float4 kh = *reinterpret_cast<device const float4*>(k + hv + ki);
        const float4 qh = *reinterpret_cast<device const float4*>(q + hv + ki);
        row *= *reinterpret_cast<device const float4*>(decay + hv + ki);
        const float old_value = simd_sum(dot(row, kh));
        const float update = (v[hv + vi] - old_value) * beta[size_t(token) * args.heads + h];
        row = fma(kh, float4(update), row);
        const float result = simd_sum(dot(row, qh));
        if (lane == 0) out[hv + vi] = result;
        if (args.tape) {
            const size_t record = (hv + vi) * dim + ki;
            *reinterpret_cast<device float4*>(tape + record) = row;
        }
    }
    *reinterpret_cast<device float4*>(state + offset + ki) = row;
}

// A group advances 32 value rows of one head. It loads each Q/K/decay tile once,
// shares it across those rows and keeps the recurrent FP32 state in registers.
kernel void glm5_next_kda_prefill(
    device const float* q [[buffer(0)]], device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]], device const float* decay [[buffer(3)]],
    device const float* beta [[buffer(4)]], device float* state [[buffer(5)]],
    device float* out [[buffer(6)]], device const GlmKdaRange* ranges [[buffer(7)]],
    constant uint& heads [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint dim = 128, rows = 32, tile = 8;
    const GlmKdaRange range = ranges[group.z];
    const uint value = group.y * rows + tid / 8, key_column = (tid % 8) * 16;
    const uint head = group.x;
    const size_t offset = ((size_t(range.slot) * heads + head) * dim + value) * dim + key_column;
    float4 live[4];
    for (uint j = 0; j < 4; ++j)
        live[j] = *reinterpret_cast<device const float4*>(state + offset + j * 4);

    alignas(16) threadgroup float q_tile[tile][dim], k_tile[tile][dim], d_tile[tile][dim];
    for (uint begin = range.begin; begin < range.end; begin += tile) {
        const uint length = min(tile, range.end - begin);
        for (uint i = tid; i < length * dim; i += 256) {
            const uint t = i / dim, col = i % dim;
            const size_t at = (size_t(begin + t) * heads + head) * dim + col;
            q_tile[t][col] = q[at];
            k_tile[t][col] = k[at];
            d_tile[t][col] = decay[at];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint t = 0; t < length; ++t) {
            float4 keys[4];
            float old = 0.0f;
            for (uint j = 0; j < 4; ++j) {
                const uint col = key_column + j * 4;
                keys[j] = *reinterpret_cast<threadgroup const float4*>(k_tile[t] + col);
                live[j] *= *reinterpret_cast<threadgroup const float4*>(d_tile[t] + col);
                old += dot(live[j], keys[j]);
            }
            old += simd_shuffle_xor(old, 1);
            old += simd_shuffle_xor(old, 2);
            old += simd_shuffle_xor(old, 4);
            const size_t at = size_t(begin + t) * heads + head;
            const float update = (v[at * dim + value] - old) * beta[at];
            float answer = 0.0f;
            for (uint j = 0; j < 4; ++j) {
                live[j] = fma(keys[j], float4(update), live[j]);
                const auto query = *reinterpret_cast<threadgroup const float4*>(q_tile[t] + key_column + j * 4);
                answer += dot(live[j], query);
            }
            answer += simd_shuffle_xor(answer, 1);
            answer += simd_shuffle_xor(answer, 2);
            answer += simd_shuffle_xor(answer, 4);
            if (tid % 8 == 0) out[at * dim + value] = answer;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint j = 0; j < 4; ++j)
        *reinterpret_cast<device float4*>(state + offset + j * 4) = live[j];
}

// 四条残差流的混合参数。投影、系数、Sinkhorn 都保留 FP32。
kernel void glm5_next_mhc_mix(
    device const float* projected [[buffer(0)]], device const float* base [[buffer(1)]],
    device const float* scale [[buffer(2)]], device float* mix [[buffer(3)]],
    constant float& eps [[buffer(4)]], uint token [[thread_position_in_grid]]) {
    const size_t off = size_t(token) * 24;
    for (uint i = 0; i < 4; ++i) {
        mix[off + i] = 1.0f / (1.0f + exp(-(projected[off + i] * scale[0] + base[i]))) + eps;
        mix[off + 4 + i] = 2.0f / (1.0f + exp(-(projected[off + 4 + i] * scale[1] + base[4 + i])));
    }
    float matrix[4][4];
    for (uint i = 0; i < 4; ++i) {
        float max_value = -INFINITY;
        for (uint j = 0; j < 4; ++j) {
            const uint c = 8 + i * 4 + j;
            matrix[i][j] = projected[off + c] * scale[2] + base[c];
            max_value = max(max_value, matrix[i][j]);
        }
        float sum = 0.0f;
        for (uint j = 0; j < 4; ++j) {
            matrix[i][j] = exp(matrix[i][j] - max_value);
            sum += matrix[i][j];
        }
        for (uint j = 0; j < 4; ++j) matrix[i][j] = matrix[i][j] / sum + eps;
    }
    for (uint iter = 0; iter < 20; ++iter) {
        if (iter != 0) {
            for (uint i = 0; i < 4; ++i) {
                float denom = eps;
                for (uint j = 0; j < 4; ++j) denom += matrix[i][j];
                for (uint j = 0; j < 4; ++j) matrix[i][j] /= denom;
            }
        }
        for (uint j = 0; j < 4; ++j) {
            float denom = eps;
            for (uint i = 0; i < 4; ++i) denom += matrix[i][j];
            for (uint i = 0; i < 4; ++i) matrix[i][j] /= denom;
        }
    }
    for (uint i = 0; i < 4; ++i)
        for (uint j = 0; j < 4; ++j)
            mix[off + 8 + i * 4 + j] = matrix[i][j];
}

// 一个查询对应一批已选中的逻辑索引。当前方向为吸收式 MLA
// Q 已投影到 latent，K/V 共用 512 维缓存。页号由调度器提供。
struct GlmMlaRow { uint pages, selected, count, pos, shift; };
struct GlmMlaArgs { uint heads; float scale; };

template <bool KV8>
kernel void glm5_next_mla_paged_impl(
    device const bfloat* q [[buffer(0)]], device const bfloat* latent [[buffer(1)]],
    device const uint* pages [[buffer(2)]], device const int* selected [[buffer(3)]],
    device const GlmMlaRow* rows [[buffer(4)]], device bfloat* out [[buffer(5)]],
    constant GlmMlaArgs& args [[buffer(6)]], device const float* latent_scales [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint rank = 512, page_size = 32;
    const GlmMlaRow row = rows[group.y];
    const size_t off = (size_t(group.y) * args.heads + group.x) * rank + lane;
    float query[rank / 32];
    float accum[rank / 32];
    for (uint i = 0; i < rank / 32; ++i) {
        query[i] = float(q[off + i * 32]);
        accum[i] = 0;
    }
    float max_logit = -INFINITY;
    float denominator = 0.0f;
    for (uint i = 0; i < row.count; ++i) {
        const int p = selected[size_t(row.selected) + i];
        if (p < 0 || uint(p) > row.pos) continue;
        const uint at = uint(p) + row.shift;
        const uint physical = pages[size_t(row.pages) + at / page_size];
        const size_t slot = size_t(physical) * page_size + at % page_size;
        const size_t start = slot * rank + lane;
        float partial = 0.0f;
        float values[rank / 32];
        for (uint j = 0; j < rank / 32; ++j) {
            if constexpr (KV8) {
                device const char* packed = reinterpret_cast<device const char*>(latent);
                values[j] = float(bfloat(float(packed[start + j * 32]) * latent_scales[slot]));
            } else values[j] = float(latent[start + j * 32]);
            partial = fma(query[j], values[j], partial);
        }
        const float logit = simd_sum(partial) * args.scale;
        const float new_max = max(max_logit, logit);
        const float old = exp(max_logit - new_max), add = exp(logit - new_max);
        denominator = fma(old, denominator, add);
        for (uint j = 0; j < rank / 32; ++j) accum[j] = fma(old, accum[j], add * values[j]);
        max_logit = new_max;
    }
    const float normalizer = denominator > 0 ? 1.0f / denominator : 0.0f;
    for (uint i = 0; i < rank / 32; ++i) out[off + i * 32] = bfloat(accum[i] * normalizer);
}

#define GLM_MLA_PAGED(KV8, NAME) \
template [[host_name(NAME)]] kernel void glm5_next_mla_paged_impl<KV8>( \
    device const bfloat*, device const bfloat*, device const uint*, device const int*, device const GlmMlaRow*, \
    device bfloat*, constant GlmMlaArgs&, device const float*, uint2, uint);
GLM_MLA_PAGED(false, "glm5_next_mla_paged")
GLM_MLA_PAGED(true, "glm5_next_mla_paged_kv8")
#undef GLM_MLA_PAGED

// 每条残差流中保存 BF16 隐状态。用 FP32 RMS 和投影，输出 24 个混合系数的前激活。
struct GlmMhcArgs { uint hidden; float eps; };
kernel void glm5_next_mhc_project(
    device const bfloat* streams [[buffer(0)]], device const float* weight [[buffer(1)]],
    device float* projected [[buffer(2)]], constant GlmMhcArgs& args [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint width = args.hidden * 4;
    device const bfloat* x = streams + size_t(group.y) * width;
    device const float* w = weight + size_t(group.x) * width;
    float norm = 0, dot_product = 0;
    for (uint i = tid; i < width; i += 128) {
        const float v = float(x[i]);
        norm = fma(v, v, norm);
        dot_product = fma(v, w[i], dot_product);
    }
    threadgroup float2 reductions[4];
    const float2 partial(simd_sum(norm), simd_sum(dot_product));
    if (lane == 0) reductions[sg] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        const float2 sum = reductions[0] + reductions[1] + reductions[2] + reductions[3];
        projected[size_t(group.y) * 24 + group.x] = sum.y * rsqrt(sum.x / float(width) + args.eps);
    }
}

kernel void glm5_next_mhc_collapse(
    device const bfloat* streams [[buffer(0)]], device const float* mix [[buffer(1)]],
    device bfloat* out [[buffer(2)]], constant uint& hidden [[buffer(3)]],
    uint2 item [[thread_position_in_grid]]) {
    const size_t base = size_t(item.y) * 4 * hidden + item.x;
    const size_t m = size_t(item.y) * 24;
    float sum = 0.0f;
    for (uint s = 0; s < 4; ++s) sum = fma(float(streams[base + s * hidden]), mix[m + s], sum);
    out[size_t(item.y) * hidden + item.x] = bfloat(sum);
}

// comb[source, destination]。这个方向在恢复多流残差时不能转置。
kernel void glm5_next_mhc_expand(
    device const bfloat* streams [[buffer(0)]], device const bfloat* branch [[buffer(1)]],
    device const float* mix [[buffer(2)]], device bfloat* out [[buffer(3)]], constant uint& hidden [[buffer(4)]],
    uint2 item [[thread_position_in_grid]]) {
    const size_t base = size_t(item.y) * 4 * hidden + item.x;
    const size_t m = size_t(item.y) * 24;
    const float y = float(branch[size_t(item.y) * hidden + item.x]);
    float x[4];
    for (uint source = 0; source < 4; ++source) x[source] = float(streams[base + source * hidden]);
    for (uint dst = 0; dst < 4; ++dst) {
        float v = y * mix[m + 4 + dst];
        for (uint source = 0; source < 4; ++source) v = fma(x[source], mix[m + 8 + source * 4 + dst], v);
        out[base + dst * hidden] = bfloat(v);
    }
}

kernel void glm5_next_mhc_mean(
    device const bfloat* streams [[buffer(0)]], device bfloat* out [[buffer(1)]],
    constant uint& hidden [[buffer(2)]], uint2 item [[thread_position_in_grid]]) {
    const size_t base = size_t(item.y) * 4 * hidden + item.x;
    float sum = 0.0f;
    for (uint s = 0; s < 4; ++s) sum += float(streams[base + s * hidden]);
    out[size_t(item.y) * hidden + item.x] = bfloat(sum * 0.25f);
}

// 给位置写入相同物理页的三个平面。索引池从完整的 4 个 token 构建，残缺组保留原样。
struct GlmPageRow { uint page_table_offset, position, shift; };
kernel void glm5_next_dsa_append(
    device const bfloat* latent [[buffer(0)]], device const bfloat* key [[buffer(1)]],
    device const bfloat* gate [[buffer(2)]], device bfloat* latent_pages [[buffer(3)]],
    device bfloat* key_pages [[buffer(4)]], device bfloat* gate_pages [[buffer(5)]],
    device const uint* page_table [[buffer(6)]], device const GlmPageRow* rows [[buffer(7)]],
    uint2 item [[thread_position_in_grid]]) {
    const GlmPageRow row = rows[item.y];
    const uint pos = row.position + row.shift;
    const uint page = page_table[size_t(row.page_table_offset) + pos / 32];
    const size_t slot = size_t(page) * 32 + pos % 32;
    latent_pages[slot * 512 + item.x] = latent[size_t(item.y) * 512 + item.x];
    if (item.x < 128) {
        key_pages[slot * 128 + item.x] = key[size_t(item.y) * 128 + item.x];
        gate_pages[slot * 128 + item.x] = gate[size_t(item.y) * 128 + item.x];
    }
}

// INT8 is applied to the shared latent vector. The DSA index itself stays BF16.
kernel void glm5_next_dsa_append_kv8(
    device const bfloat* latent [[buffer(0)]], device const bfloat* key [[buffer(1)]],
    device const bfloat* gate [[buffer(2)]], device char* latent_pages [[buffer(3)]],
    device bfloat* key_pages [[buffer(4)]], device bfloat* gate_pages [[buffer(5)]],
    device const uint* page_table [[buffer(6)]], device const GlmPageRow* rows [[buffer(7)]],
    device float* scales [[buffer(8)]],
    uint token [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const GlmPageRow row = rows[token];
    const uint pos = row.position + row.shift;
    const uint page = page_table[size_t(row.page_table_offset) + pos / 32];
    const size_t slot = size_t(page) * 32 + pos % 32;
    float4 value;
    for (uint j = 0; j < 4; ++j) value[j] = float(latent[size_t(token) * 512 + tid * 4 + j]);
    const float peak = simd_max(max(max(abs(value.x), abs(value.y)), max(abs(value.z), abs(value.w))));
    threadgroup float peaks[4];
    if (lane == 0) peaks[sg] = peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float maximum = max(max(peaks[0], peaks[1]), max(peaks[2], peaks[3]));
    const float scale = maximum == 0.0f ? 1.0f : maximum / 127.0f;
    for (uint j = 0; j < 4; ++j)
        latent_pages[slot * 512 + tid * 4 + j] = char(clamp(rint(value[j] / scale), -127.0f, 127.0f));
    if (tid == 0) scales[slot] = scale;
    key_pages[slot * 128 + tid] = key[size_t(token) * 128 + tid];
    gate_pages[slot * 128 + tid] = gate[size_t(token) * 128 + tid];
}

kernel void glm5_next_dsa_pool(
    device const bfloat* key [[buffer(0)]], device const bfloat* gate [[buffer(1)]],
    device const bfloat* ape [[buffer(2)]], device bfloat* pooled [[buffer(3)]],
    device const uint* page_table [[buffer(4)]], device const GlmPageRow* rows [[buffer(5)]],
    uint2 item [[thread_position_in_grid]]) {
    const GlmPageRow row = rows[item.y];
    if (row.position % 4 != 3) return;
    const uint pos = row.position + row.shift;
    const uint page = page_table[size_t(row.page_table_offset) + pos / 32];
    size_t key_offsets[4];
    float t[4], maximum = -INFINITY;
    for (uint i = 0; i < 4; ++i) {
        const uint source = pos - 3 + i;
        const uint source_page = page_table[size_t(row.page_table_offset) + source / 32];
        key_offsets[i] = (size_t(source_page) * 32 + source % 32) * 128 + item.x;
        t[i] = float(gate[key_offsets[i]]) + float(ape[i * 128 + item.x]);
        maximum = max(maximum, t[i]);
    }
    float sum = 0.0f;
    for (uint i = 0; i < 4; ++i) sum += (t[i] = exp(t[i] - maximum));
    float value = 0.0f;
    for (uint i = 0; i < 4; ++i)
        value += float(bfloat(float(bfloat(t[i] / sum)) * float(key[key_offsets[i]])));
    pooled[(size_t(page) * 8 + pos % 32 / 4) * 128 + item.x] = bfloat(value);
}

// GLM 用 sigmoid 分数与校正偏置选择专家。加偏置的分数只用于选人，组合使用原分数。
kernel void glm5_next_moe_route(
    device const float* logits [[buffer(0)]], device const float* correction [[buffer(1)]],
    device int* selected [[buffer(2)]], device float* weights [[buffer(3)]],
    constant float& scale [[buffer(4)]], uint t [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint experts = 288, per_lane = experts / 32, top = 8;
    float scores[per_lane], choices[per_lane];
    for (uint i = 0; i < per_lane; ++i) {
        const uint e = i * 32 + lane;
        scores[i] = 1.0f / (1.0f + exp(-logits[size_t(t) * experts + e]));
        choices[i] = scores[i] + correction[e];
    }
    float total = 1e-20f;
    for (uint k = 0; k < top; ++k) {
        uint candidate = lane;
        float best = -INFINITY;
        for (uint i = 0; i < per_lane; ++i) {
            if (choices[i] > best) {
                best = choices[i];
                candidate = i * 32 + lane;
            }
        }
        const float largest = simd_max(best);
        const uint winner = simd_min(best == largest ? candidate : UINT_MAX);
        const uint local = winner / 32, winning_lane = winner % 32;
        const float weight = simd_shuffle(scores[local], winning_lane);
        if (lane == winning_lane) choices[local] = -INFINITY;
        total += weight;
        if (lane == 0) {
            selected[size_t(t) * top + k] = int(winner);
            weights[size_t(t) * top + k] = weight;
        }
    }
    if (lane == 0)
        for (uint k = 0; k < top; ++k) weights[size_t(t) * top + k] *= scale / total;
}

struct GlmGluArgs { uint width; float limit; };
kernel void glm5_next_glu(
    device const bfloat* gate [[buffer(0)]], device const bfloat* up [[buffer(1)]],
    device bfloat* out [[buffer(2)]], constant GlmGluArgs& args [[buffer(3)]],
    uint2 item [[thread_position_in_grid]]) {
    const size_t at = size_t(item.y) * args.width + item.x;
    const float g = min(float(gate[at]), args.limit);
    const float v = clamp(float(up[at]), -args.limit, args.limit);
    out[at] = bfloat(float(bfloat(g / (1.0f + exp(-g)))) * v);
}

kernel void glm5_next_image_embeddings(device bfloat* rows [[buffer(0)]],
                                      device const bfloat* images [[buffer(1)]],
                                      device const int* flags [[buffer(2)]],
                                      constant uint& hidden [[buffer(3)]],
                                      uint2 item [[thread_position_in_grid]]) {
    if (flags[item.y]) {
        const size_t row = size_t(item.y) * hidden + item.x;
        rows[row] = images[row];
    }
}

struct GlmCombineArgs { uint hidden, sorted; };
kernel void glm5_next_moe_combine(
    device const bfloat* shared [[buffer(0)]], device const bfloat* routed [[buffer(1)]],
    device const float* weights [[buffer(2)]], device bfloat* out [[buffer(3)]],
    constant GlmCombineArgs& args [[buffer(4)]],
    device const int* inverse [[buffer(5)]], uint2 item [[thread_position_in_grid]]) {
    float total = 0;
    for (uint k = 0; k < 8; ++k) {
        const size_t route = size_t(item.y) * 8 + k;
        const size_t row = args.sorted ? size_t(inverse[route]) : route;
        total = fma(weights[route], float(routed[row * args.hidden + item.x]), total);
    }
    const size_t at = size_t(item.y) * args.hidden + item.x;
    out[at] = bfloat(float(bfloat(total)) + float(shared[at]));
}

struct GlmKdaConvArgs { uint width, tape; };

// qkv 是投影后的 BF16。卷积的快照保存最近 3 个原始输入，和 FP32 delta 状态分别回退。
kernel void glm5_next_kda_conv(
    device const bfloat* qkv [[buffer(0)]], device const bfloat* filter [[buffer(1)]],
    device bfloat* history [[buffer(2)]], device bfloat* output [[buffer(3)]],
    device bfloat* snapshots [[buffer(4)]], device const GlmKdaRange* ranges [[buffer(5)]],
    constant GlmKdaConvArgs& args [[buffer(6)]], uint2 item [[thread_position_in_grid]]) {
    const GlmKdaRange range = ranges[item.y];
    const uint channel = item.x, width = args.width;
    const size_t base = size_t(range.slot) * 3 * width + channel;
    const size_t wi = size_t(channel) * 4;
    bfloat a = history[base], b = history[base + width], c = history[base + 2 * width];
    for (uint token = range.begin; token < range.end; ++token) {
        const size_t row = size_t(token) * width + channel;
        const bfloat x = qkv[row];
        const float mix = float(a) * float(filter[wi]) + float(b) * float(filter[wi + 1]) +
                          float(c) * float(filter[wi + 2]) + float(x) * float(filter[wi + 3]);
        const float rounded = float(bfloat(mix));
        output[row] = bfloat(rounded / (1.0f + exp(-rounded)));
        a = b; b = c; c = x;
        if (args.tape) {
            const size_t snap = size_t(token) * 3 * width + channel;
            snapshots[snap] = a;
            snapshots[snap + width] = b;
            snapshots[snap + 2 * width] = c;
        }
    }
    history[base] = a;
    history[base + width] = b;
    history[base + 2 * width] = c;
}

struct GlmKdaPrepArgs { uint heads; float query_scale, l2_eps, forget_lower; };

kernel void glm5_next_kda_prepare(
    device const bfloat* qkv [[buffer(0)]], device const bfloat* forget [[buffer(1)]],
    device const bfloat* beta_in [[buffer(2)]], device const float* a_log [[buffer(3)]],
    device const float* dt_bias [[buffer(4)]], device float* q [[buffer(5)]],
    device float* k [[buffer(6)]], device float* v [[buffer(7)]],
    device float* decay [[buffer(8)]], device float* beta [[buffer(9)]],
    constant GlmKdaPrepArgs& args [[buffer(10)]], uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint dim = 128;
    const uint h = group.x, t = group.y;
    const size_t width = args.heads * dim, in = size_t(t) * 3 * width + h * dim;
    const size_t i0 = size_t(t) * width + h * dim;
    float4 x, z;
    for (uint j = 0; j < 4; ++j) {
        x[j] = float(qkv[in + lane * 4 + j]);
        z[j] = float(qkv[in + width + lane * 4 + j]);
    }
    const float r_q = rsqrt(simd_sum(dot(x, x)) + args.l2_eps);
    const float r_k = rsqrt(simd_sum(dot(z, z)) + args.l2_eps);
    const float per_head = exp(a_log[h]);
    for (uint j = 0; j < 4; ++j) {
        const uint i = lane * 4 + j;
        const size_t at = i0 + i;
        q[at] = float(bfloat(x[j] * r_q * args.query_scale));
        k[at] = float(bfloat(z[j] * r_k));
        v[at] = float(qkv[in + 2 * width + i]);
        const float f = per_head * (dt_bias[h * dim + i] + float(forget[at]));
        decay[at] = exp(args.forget_lower / (1.0f + exp(-f)));
    }
    if (lane == 0) {
        const size_t at = size_t(t) * args.heads + h;
        beta[at] = float(bfloat(1.0f / (1.0f + exp(-float(beta_in[at])))));
    }
}

kernel void glm5_next_kda_output(
    device const float* recurrent [[buffer(0)]], device const bfloat* gate [[buffer(1)]],
    device const bfloat* weight [[buffer(2)]], device bfloat* output [[buffer(3)]],
    constant float& eps [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const size_t at = size_t(row) * 128 + lane * 4;
    float4 x;
    for (uint i = 0; i < 4; ++i) x[i] = float(bfloat(recurrent[at + i]));
    const float norm = rsqrt(simd_sum(dot(x, x)) / 128.0f + eps);
    for (uint i = 0; i < 4; ++i) {
        const float g = float(gate[at + i]);
        output[at + i] = bfloat(x[i] * norm * float(weight[lane * 4 + i]) / (1.0f + exp(-g)));
    }
}

struct GlmIndexArgs { uint max_pools; };

kernel void glm5_next_dsa_scores(
    device const bfloat* q [[buffer(0)]], device const bfloat* head_weights [[buffer(1)]],
    device const bfloat* pools [[buffer(2)]], device const uint* page_table [[buffer(3)]],
    device const GlmPageRow* rows [[buffer(4)]], device float* scores [[buffer(5)]],
    constant GlmIndexArgs& args [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const GlmPageRow row = rows[group.y];
    const uint complete = (row.position + 1) / 4;
    if (complete <= 512 || group.x >= complete) return;
    const uint bucket = group.x + row.shift;
    const uint page = page_table[size_t(row.page_table_offset) + bucket / 8];
    const size_t key = (size_t(page) * 8 + bucket % 8) * 128 + lane * 4;
    float4 k;
    for (uint j = 0; j < 4; ++j) k[j] = float(pools[key + j]);
    float s = 0;
    for (uint head = sg; head < 32; head += 4) {
        const size_t start = (size_t(group.y) * 32 + head) * 128 + lane * 4;
        float4 x;
        for (uint j = 0; j < 4; ++j) x[j] = float(q[start + j]);
        const float w = float(head_weights[size_t(group.y) * 32 + head]);
        s += max(simd_sum(dot(x, k)) * 0.08838834765f, 0.0f) * w;
    }
    threadgroup float partial[4];
    if (lane == 0) partial[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0)
        scores[size_t(group.y) * args.max_pools + group.x] =
            (partial[0] + partial[1] + partial[2] + partial[3]) * 0.1767766953f;
}

// 参考 top-k 实现。每行维护 512 个完整池的最小堆，另外保留最后 0–3 个因果可见 token。
// 大 prefill 的主路径还需要用并行选择替换这一版。
kernel void glm5_next_dsa_select(
    device const float* scores [[buffer(0)]], device const GlmPageRow* rows [[buffer(1)]],
    device int* selected [[buffer(2)]], constant GlmIndexArgs& args [[buffer(3)]],
    uint t [[threadgroup_position_in_grid]]) {
    constexpr uint keep = 512, selected_width = 4 * keep + 3;
    const uint visible = rows[t].position + 1, complete = visible / 4;
    device int* out = selected + size_t(t) * selected_width;
    if (complete <= keep) {
        for (uint i = 0; i < selected_width; ++i) out[i] = i < visible ? int(i) : -1;
        return;
    }
    device const float* input = scores + size_t(t) * args.max_pools;
    uint heap[keep];
    // 顺序加入，较高下标在平分时更先被淘汰。
    for (uint pool = 0; pool < keep; ++pool) {
        uint node = pool;
        while (node > 0) {
            const uint p = (node - 1) / 2, parent = heap[p];
            if (input[parent] < input[pool] || (input[parent] == input[pool] && parent > pool)) break;
            heap[node] = parent;
            node = p;
        }
        heap[node] = pool;
    }
    for (uint pool = keep; pool < complete; ++pool) {
        if (input[pool] <= input[heap[0]]) continue;
        uint node = 0;
        while (2 * node + 1 < keep) {
            uint child = 2 * node + 1;
            const uint l = heap[child], r = child + 1 < keep ? heap[child + 1] : l;
            if (input[r] < input[l] || (input[r] == input[l] && r > l)) ++child;
            if (input[pool] <= input[heap[child]]) break;
            heap[node] = heap[child];
            node = child;
        }
        heap[node] = pool;
    }
    for (uint i = 0; i < keep; ++i)
        for (uint j = 0; j < 4; ++j) out[4 * i + j] = int(4 * heap[i] + j);
    for (uint j = 0; j < 3; ++j) out[4 * keep + j] = j < visible % 4 ? int(4 * complete + j) : -1;
}

struct GlmLinearArgs { uint input, output, bits, head_count; };
struct GlmHeadLayout { uint rows, heads, width, pack; };

kernel void glm5_next_head_layout(
    device const bfloat* source [[buffer(0)]], device bfloat* result [[buffer(1)]],
    constant GlmHeadLayout& p [[buffer(2)]], uint3 item [[thread_position_in_grid]]) {
    const size_t by_token = (size_t(item.y) * p.heads + item.z) * p.width + item.x;
    const size_t by_head = (size_t(item.z) * p.rows + item.y) * p.width + item.x;
    if (p.pack) result[by_head] = source[by_token];
    else result[by_token] = source[by_head];
}

kernel void glm5_next_router_mat(
    device const bfloat* x [[buffer(0)]], device const float* w [[buffer(1)]],
    device float* out [[buffer(2)]], constant GlmLinearArgs& args [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint n = group.x * 4 + sg;
    if (n >= args.output) return;
    const size_t xoff = size_t(group.y) * args.input;
    const size_t woff = size_t(n) * args.input;
    float acc = 0;
    for (uint k = lane; k < args.input; k += 32) acc = fma(float(x[xoff + k]), w[woff + k], acc);
    const float value = simd_sum(acc);
    if (lane == 0) out[size_t(group.y) * args.output + n] = value;
}

kernel void glm5_next_head_mat(
    device const bfloat* x [[buffer(0)]], device const uint* qw [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]], device const bfloat* biases [[buffer(3)]],
    device bfloat* out [[buffer(4)]], constant GlmLinearArgs& args [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint n = group.x * 4 + sg, h = group.z;
    if (n >= args.output) return;
    const size_t row = size_t(h) * args.output + n;
    const size_t xoff = (size_t(group.y) * args.head_count + h) * args.input;
    float acc = 0;
    if (args.bits == 16) {
        const device bfloat* w = reinterpret_cast<device const bfloat*>(qw) + row * args.input;
        for (uint k = lane; k < args.input; k += 32) acc = fma(float(x[xoff + k]), float(w[k]), acc);
    } else {
        const uint pack = 32 / args.bits, words = args.input / pack;
        const uint mask = (1u << args.bits) - 1;
        const size_t woff = row * words, soff = row * (args.input / 64);
        for (uint j = lane; j < words; j += 32) {
            const uint word = qw[woff + j], first = j * pack;
            const float a = float(scales[soff + first / 64]), b = float(biases[soff + first / 64]);
            for (uint k = 0; k < pack; ++k) {
                const float z = float((word >> (k * args.bits)) & mask);
                acc = fma(float(x[xoff + first + k]), a * z + b, acc);
            }
        }
    }
    const float value = simd_sum(acc);
    if (lane == 0) out[(size_t(group.y) * args.head_count + h) * args.output + n] = bfloat(value);
}

kernel void glm5_next_idx_norm(
    device const bfloat* x [[buffer(0)]], device const bfloat* scale [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]], device bfloat* output [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const size_t i0 = size_t(row) * 128 + lane * 4;
    float4 values;
    for (uint j = 0; j < 4; ++j) values[j] = float(x[i0 + j]);
    const float mean = simd_sum(values[0] + values[1] + values[2] + values[3]) / 128;
    values -= mean;
    const float inv = rsqrt(simd_sum(dot(values, values)) / 128 + 1e-6f);
    for (uint j = 0; j < 4; ++j)
        output[i0 + j] = bfloat(values[j] * inv * float(scale[lane * 4 + j]) + float(bias[lane * 4 + j]));
}

kernel void glm5_next_mhc_repeat(
    device const bfloat* x [[buffer(0)]], device bfloat* output [[buffer(1)]],
    constant uint& hidden [[buffer(2)]], uint2 pos [[thread_position_in_grid]]) {
    const bfloat v = x[size_t(pos.y) * hidden + pos.x];
    for (uint stream = 0; stream < 4; ++stream) output[(size_t(pos.y) * 4 + stream) * hidden + pos.x] = v;
}

kernel void glm5_next_gather_output(
    device const bfloat* x [[buffer(0)]], device const uint* rows [[buffer(1)]],
    device bfloat* y [[buffer(2)]], constant uint& width [[buffer(3)]],
    uint2 pos [[thread_position_in_grid]]) {
    y[size_t(pos.y) * width + pos.x] = x[size_t(rows[pos.y]) * width + pos.x];
}

kernel void glm5_next_mtp_concat(
    device const bfloat* embedding [[buffer(0)]], device const bfloat* hidden [[buffer(1)]],
    device bfloat* joined [[buffer(2)]], constant uint& width [[buffer(3)]],
    uint2 pos [[thread_position_in_grid]]) {
    const size_t column = pos.x;
    const size_t src = size_t(pos.y) * width + column;
    const size_t dst = size_t(pos.y) * 2 * width + column;
    joined[dst] = embedding[src];
    joined[dst + width] = hidden[src];
}

kernel void glm5_next_qkv_join(
    device const bfloat* q [[buffer(0)]], device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]], device bfloat* qkv [[buffer(3)]],
    constant uint& width [[buffer(4)]], uint2 pos [[thread_position_in_grid]]) {
    const size_t read = size_t(pos.y) * width + pos.x;
    const size_t write = size_t(pos.y) * 3 * width + pos.x;
    qkv[write] = q[read];
    qkv[write + width] = k[read];
    qkv[write + 2 * width] = v[read];
}

struct GlmExpertArgs { int output, input, div, use_idx; };
kernel void glm5_next_expert_bf16(
    device const bfloat* x [[buffer(0)]], device const bfloat* weights [[buffer(1)]],
    device const int* selected [[buffer(2)]], device bfloat* out [[buffer(3)]],
    constant GlmExpertArgs& args [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint n = group.x * 4 + sg;
    if (n >= uint(args.output)) return;
    const size_t xoff = size_t(group.y / args.div) * args.input;
    const size_t woff = (size_t(selected[group.y]) * args.output + n) * args.input;
    float acc = 0.0f;
    for (uint k = lane; k < uint(args.input); k += 32)
        acc = fma(float(x[xoff + k]), float(weights[woff + k]), acc);
    const float value = simd_sum(acc);
    if (lane == 0) out[size_t(group.y) * args.output + n] = bfloat(value);
}
