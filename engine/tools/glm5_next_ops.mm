// 直接运行 Metal 算子并和 CPU 对照。输入为固定合成数据，不使用模型或服务。
// 用法：glm5_next_ops <glm5_next.metal | core.metallib>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <vector>

struct KernelDevice {
  id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
  id<MTLCommandQueue> queue = [dev newCommandQueue];
  id<MTLLibrary> lib;

  explicit KernelDevice(NSString* path) {
    NSError* err = nil;
    if ([path.pathExtension isEqualToString:@"metal"]) {
      NSString* source = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&err];
      if (source) {
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion3_1;
        opts.mathMode = MTLMathModeSafe;
        lib = [dev newLibraryWithSource:source options:opts error:&err];
      }
    } else {
      lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:path] error:&err];
    }
    if (!queue || !lib) throw std::runtime_error(err ? err.localizedDescription.UTF8String : "Metal unavailable");
  }

  template <typename T>
  id<MTLBuffer> buffer(const std::vector<T>& data) {
    auto b = [dev newBufferWithBytes:data.data() length:data.size() * sizeof(T) options:MTLResourceStorageModeShared];
    if (!b) throw std::runtime_error("Metal test buffer allocation failed");
    return b;
  }

  template <typename T>
  void run(NSString* name, NSArray<id<MTLBuffer>>* buffers, const T& args, MTLSize grid, MTLSize threads,
           bool use_threadgroups = true, id<MTLBuffer> trailing = nil) {
    NSError* err = nil;
    auto fn = [lib newFunctionWithName:name];
    if (!fn) throw std::runtime_error("missing kernel " + std::string(name.UTF8String));
    auto pipeline = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pipeline) throw std::runtime_error(err.localizedDescription.UTF8String);
    if (pipeline.threadExecutionWidth != 32)
      throw std::runtime_error("these kernels require a 32-lane SIMD group");
    auto cb = [queue commandBuffer];
    auto e = [cb computeCommandEncoder];
    [e setComputePipelineState:pipeline];
    for (NSUInteger i = 0; i < buffers.count; ++i) [e setBuffer:buffers[i] offset:0 atIndex:i];
    if constexpr (!std::is_same_v<T, std::nullptr_t>)
      [e setBytes:&args length:sizeof(args) atIndex:buffers.count];
    if (trailing) [e setBuffer:trailing offset:0 atIndex:buffers.count + 1];
    if (use_threadgroups) [e dispatchThreadgroups:grid threadsPerThreadgroup:threads];
    else [e dispatchThreads:grid threadsPerThreadgroup:threads];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted)
      throw std::runtime_error(cb.error.localizedDescription.UTF8String);
  }
};

void verify(const char* what, const float* actual, const std::vector<float>& expected, float tol) {
  float peak = 0.0f;
  for (size_t i = 0; i < expected.size(); ++i) {
    float diff = std::abs(actual[i] - expected[i]);
    if (!std::isfinite(diff) || diff > tol)
      throw std::runtime_error(std::string(what) + " mismatch at " + std::to_string(i) +
                               ": " + std::to_string(actual[i]) + " vs " + std::to_string(expected[i]));
    peak = std::max(peak, diff);
  }
  printf("%s: %zu values, max error %.8g\n", what, expected.size(), peak);
}

std::vector<float> random_values(size_t count, float lo, float hi) {
  std::mt19937 gen(1009 + static_cast<unsigned>(count));
  std::uniform_real_distribution<float> rng(lo, hi);
  std::vector<float> out(count);
  for (auto& value : out) value = rng(gen);
  return out;
}

struct Range { uint32_t begin, end, slot; };
struct KdaArgs { uint32_t heads, tape; };
static_assert(sizeof(Range) == 12 && sizeof(KdaArgs) == 8);

void kda(KernelDevice& d) {
  constexpr uint32_t heads = 2, dim = 128, tokens = 8, slots = 4;
  const std::vector<Range> ranges = {{0, 3, 2}, {3, 4, 0}, {4, 8, 3}};
  const size_t width = heads * dim, state_stride = width * dim;
  auto q = random_values(tokens * width, -0.1f, 0.2f);
  auto k = random_values(tokens * width, -0.15f, 0.1f);
  auto v = random_values(tokens * width, -0.4f, 0.4f);
  auto decay = random_values(tokens * width, 0.7f, 1.0f);
  auto beta = random_values(tokens * heads, 0.05f, 0.8f);
  auto initial = random_values(slots * state_stride, -0.05f, 0.05f);
  auto state = initial;
  std::vector<float> output(tokens * width), tape(tokens * state_stride);
  auto ref = [&](const std::vector<Range>& batch) {
    for (const auto& r : batch) {
      for (uint32_t t = r.begin; t < r.end; ++t) {
        for (uint32_t h = 0; h < heads; ++h) {
          for (uint32_t value = 0; value < dim; ++value) {
            const size_t hvec = size_t(t) * width + size_t(h) * dim;
            float* s = &state[size_t(r.slot) * state_stride + (h * dim + value) * dim];
            double kv = 0;
            for (uint32_t key = 0; key < dim; ++key) {
              s[key] *= decay[hvec + key];
              kv += double(s[key]) * k[hvec + key];
            }
            const double delta = (v[hvec + value] - kv) * beta[t * heads + h];
            double result = 0;
            for (uint32_t key = 0; key < dim; ++key) {
              s[key] += k[hvec + key] * delta;
              result += double(s[key]) * q[hvec + key];
              tape[(hvec + value) * dim + key] = s[key];
            }
            output[hvec + value] = result;
          }
        }
      }
    }
  };
  ref(ranges);
  const auto live = d.buffer(initial);
  const auto out = d.buffer(std::vector<float>(output.size(), -1.0f));
  const auto checkpoints = d.buffer(std::vector<float>(tape.size(), -42.0f));
  const auto qb = d.buffer(q), kb = d.buffer(k), vb = d.buffer(v), db = d.buffer(decay), bb = d.buffer(beta);
  const auto block = MTLSizeMake(128, 1, 1);
  d.run(@"glm5_next_kda_delta", @[qb, kb, vb, db, bb, live, out, checkpoints, d.buffer(ranges)],
        KdaArgs{heads, 1}, MTLSizeMake(heads, dim / 4, ranges.size()), block);
  verify("KDA output, ragged 3/1/4", (float*)out.contents, output, 2e-6f);
  verify("KDA live state (including inactive slot)", (float*)live.contents, state, 2e-6f);
  verify("KDA rollback checkpoints", (float*)checkpoints.contents, tape, 2e-6f);
  if ([d.lib.functionNames containsObject:@"glm5_next_kda_prefill"]) {
    const auto tiled_state = d.buffer(initial);
    const auto tiled_out = d.buffer(std::vector<float>(output.size(), -1.0f));
    d.run(@"glm5_next_kda_prefill", @[qb, kb, vb, db, bb, tiled_state, tiled_out, d.buffer(ranges)], heads,
          MTLSizeMake(heads, dim / 32, ranges.size()), MTLSizeMake(256, 1, 1));
    verify("KDA tiled prefill, three ragged requests", (float*)tiled_out.contents, output, 2e-6f);
    verify("KDA tiled live state (including inactive slot)", (float*)tiled_state.contents, state, 2e-6f);
  }

  // 模拟拒绝草稿：第三路只接受头两行。在 GPU 快照处回退，再独立推进剩下两行。
  const auto to = 3 * state_stride;
  const auto from = 5 * state_stride;
  memcpy((float*)live.contents + to, (float*)checkpoints.contents + from, state_stride * sizeof(float));
  std::copy_n(tape.data() + from, state_stride, state.data() + to);
  const std::vector<Range> retry = {{6, 8, 3}};
  ref(retry);
  const auto unused_tape = d.buffer(std::vector<float>{-42.0f});
  d.run(@"glm5_next_kda_delta", @[qb, kb, vb, db, bb, live, out, unused_tape, d.buffer(retry)],
        KdaArgs{heads, 0}, MTLSizeMake(heads, dim / 4, retry.size()), block);
  verify("KDA state after rollback and replay", (float*)live.contents, state, 2e-6f);
  if (*(float*)unused_tape.contents != -42.0f) throw std::runtime_error("disabled KDA tape was modified");
}

void mhc(KernelDevice& d) {
  constexpr int tokens = 7, width = 24;
  const auto projection = random_values(tokens * width, -15, 13), base = random_values(width, -4, 3);
  const std::vector<float> scale = {0.5f, 0.7f, 1.2f};
  constexpr float eps = 1e-6f;
  std::vector<float> expected(tokens * width);
  auto sigmoid = [](double v) { return 1.0 / (1.0 + std::exp(-v)); };
  for (int row = 0; row < tokens; ++row) {
    double mix[4][4];
    float* out = expected.data() + row * width;
    const float* proj = projection.data() + row * width;
    for (int i = 0; i < 4; ++i) {
      out[i] = sigmoid(proj[i] * scale[0] + base[i]) + eps;
      out[4 + i] = 2 * sigmoid(proj[4 + i] * scale[1] + base[4 + i]);
      double sum = 0;
      for (int j = 0; j < 4; ++j) {
        const int c = 8 + i * 4 + j;
        sum += mix[i][j] = std::exp(double(proj[c]) * scale[2] + base[c]);
      }
      for (double& v : mix[i]) v = v / sum + eps;
    }
    auto normalize = [&](bool columns) {
      for (int i = 0; i < 4; ++i) {
        double sum = eps;
        for (int j = 0; j < 4; ++j) sum += columns ? mix[j][i] : mix[i][j];
        for (int j = 0; j < 4; ++j) (columns ? mix[j][i] : mix[i][j]) /= sum;
      }
    };
    normalize(true);
    for (int iter = 1; iter < 20; ++iter) {
      normalize(false);
      normalize(true);
    }
    for (int i = 0; i < 4; ++i)
      for (int j = 0; j < 4; ++j) out[8 + i * 4 + j] = mix[i][j];
  }
  auto out = d.buffer(std::vector<float>(expected.size(), -1.0f));
  d.run(@"glm5_next_mhc_mix", @[d.buffer(projection), d.buffer(base), d.buffer(scale), out],
        eps, MTLSizeMake(tokens, 1, 1), MTLSizeMake(32, 1, 1), false);
  verify("mHC FP32 coefficient and Sinkhorn", (float*)out.contents, expected, 2e-6f);
}

uint16_t to_bfloat(float f) {
  const auto bits = std::bit_cast<uint32_t>(f);
  return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
}
float from_bfloat(uint16_t h) { return std::bit_cast<float>(uint32_t(h) << 16); }

std::vector<uint16_t> bfloat_values(size_t count, float lo, float hi) {
  const auto f = random_values(count, lo, hi);
  std::vector<uint16_t> out(count);
  std::transform(f.begin(), f.end(), out.begin(), to_bfloat);
  return out;
}

void kda_projections(KernelDevice& d) {
  constexpr uint32_t tokens = 5, heads = 2, dim = 128, width = heads * dim;
  constexpr uint32_t conv_width = 3 * width;
  const std::vector<Range> ranges = {{0, 2, 1}, {2, 5, 0}};
  const auto raw = bfloat_values(tokens * conv_width, -3, 3);
  const auto filter = bfloat_values(conv_width * 4, -0.5f, 0.5f);
  auto history = bfloat_values(ranges.size() * 3 * conv_width, -2, 2);
  auto hist = d.buffer(history);
  auto conv = d.buffer(std::vector<uint16_t>(raw.size()));
  auto snapshots = d.buffer(std::vector<uint16_t>(raw.size() * 3));
  const struct { uint32_t width, tape; } conv_args{conv_width, 1};
  d.run(@"glm5_next_kda_conv", @[d.buffer(raw), d.buffer(filter), hist, conv, snapshots, d.buffer(ranges)],
        conv_args, MTLSizeMake(conv_width, ranges.size(), 1), MTLSizeMake(128, 1, 1), false);

  const auto sigmoid = [](double v) { return 1.0 / (1.0 + std::exp(-v)); };
  const auto rounded = [](double v) { return from_bfloat(to_bfloat(v)); };
  std::vector<float> expected_conv(raw.size()), actual(raw.size());
  std::vector<uint16_t> expected_tape(raw.size() * 3);
  for (const auto& range : ranges) {
    uint16_t* saved = history.data() + range.slot * 3 * conv_width;
    for (uint32_t t = range.begin; t < range.end; ++t) {
      for (uint32_t c = 0; c < conv_width; ++c) {
        const auto at = t * conv_width + c;
        const double acc = from_bfloat(saved[c]) * from_bfloat(filter[c * 4]) +
                           from_bfloat(saved[conv_width + c]) * from_bfloat(filter[c * 4 + 1]) +
                           from_bfloat(saved[2 * conv_width + c]) * from_bfloat(filter[c * 4 + 2]) +
                           from_bfloat(raw[at]) * from_bfloat(filter[c * 4 + 3]);
        const float x = rounded(acc);
        expected_conv[at] = rounded(x * sigmoid(x));
        saved[c] = saved[conv_width + c];
        saved[conv_width + c] = saved[2 * conv_width + c];
        saved[2 * conv_width + c] = raw[at];
      }
      std::copy_n(saved, 3 * conv_width, expected_tape.data() + t * 3 * conv_width);
    }
  }
  const auto* conv_out = static_cast<const uint16_t*>(conv.contents);
  std::transform(conv_out, conv_out + actual.size(), actual.begin(), from_bfloat);
  verify("KDA BF16 causal convolution, ragged slots", actual.data(), expected_conv, 0.0078125f);
  if (memcmp(hist.contents, history.data(), hist.length) != 0 ||
      memcmp(snapshots.contents, expected_tape.data(), snapshots.length) != 0)
    throw std::runtime_error("KDA convolution snapshots did not preserve exact BF16 history");

  const auto forget = bfloat_values(tokens * width, -3, 3), betas = bfloat_values(tokens * heads, -4, 3);
  const auto a_log = random_values(heads, -2, 2), bias = random_values(width, -1, 1);
  const struct { uint32_t heads; float q_scale, l2_eps, floor; } prep{heads, 1.f / std::sqrt(float(dim)), 1.e-6f, -5.f};
  const std::vector<float> empty(tokens * width);
  const auto q = d.buffer(empty), k = d.buffer(empty), v = d.buffer(empty), decay = d.buffer(empty);
  const auto beta = d.buffer(std::vector<float>(tokens * heads));
  d.run(@"glm5_next_kda_prepare", @[conv, d.buffer(forget), d.buffer(betas), d.buffer(a_log), d.buffer(bias),
        q, k, v, decay, beta], prep, MTLSizeMake(heads, tokens, 1), MTLSizeMake(32, 1, 1));
  auto qr = empty, kr = empty, vr = empty, dr = empty;
  std::vector<float> br(tokens * heads);
  for (uint32_t t = 0; t < tokens; ++t) {
    for (uint32_t h = 0; h < heads; ++h) {
      const auto from = t * conv_width + h * dim, to = t * width + h * dim;
      double sq = prep.l2_eps, sk = prep.l2_eps;
      for (uint32_t i = 0; i < dim; ++i) {
        sq += std::pow(from_bfloat(conv_out[from + i]), 2);
        sk += std::pow(from_bfloat(conv_out[from + width + i]), 2);
      }
      for (uint32_t i = 0; i < dim; ++i) {
        qr[to + i] = rounded(from_bfloat(conv_out[from + i]) / std::sqrt(sq) * prep.q_scale);
        kr[to + i] = rounded(from_bfloat(conv_out[from + width + i]) / std::sqrt(sk));
        vr[to + i] = from_bfloat(conv_out[from + 2 * width + i]);
        dr[to + i] = std::exp(prep.floor * sigmoid(std::exp(double(a_log[h])) *
                         (bias[h * dim + i] + from_bfloat(forget[to + i]))));
      }
      br[t * heads + h] = rounded(sigmoid(from_bfloat(betas[t * heads + h])));
    }
  }
  verify("KDA Q, normalized/scaled", static_cast<const float*>(q.contents), qr, 0.00025f);
  verify("KDA K, normalized", static_cast<const float*>(k.contents), kr, 0.002f);
  verify("KDA V split", static_cast<const float*>(v.contents), vr, 0.f);
  verify("KDA per-channel decay", static_cast<const float*>(decay.contents), dr, 1.e-6f);
  verify("KDA beta", static_cast<const float*>(beta.contents), br, 0.f);
}

void mhc_streams(KernelDevice& d) {
  constexpr uint32_t hidden = 4096, mix_width = 24, stream_width = hidden * 4, tokens = 2;
  constexpr float eps = 1e-5f;
  const auto in = bfloat_values(tokens * stream_width, -1, 1);
  const auto branch = bfloat_values(tokens * hidden, -2, 2);
  const auto weights = random_values(mix_width * stream_width, -0.1f, 0.1f);
  const auto dev_in = d.buffer(in), dev_branch = d.buffer(branch);
  const auto projected = d.buffer(std::vector<float>(tokens * mix_width));
  struct { uint32_t hidden; float eps; } args{hidden, eps};
  d.run(@"glm5_next_mhc_project", @[dev_in, d.buffer(weights), projected], args,
        MTLSizeMake(mix_width, tokens, 1), MTLSizeMake(128, 1, 1));
  std::vector<float> expected_proj(tokens * mix_width);
  for (size_t t = 0; t < tokens; ++t) {
    double norm = 0;
    for (size_t i = 0; i < stream_width; ++i) norm += std::pow(from_bfloat(in[t * stream_width + i]), 2);
    for (size_t m = 0; m < mix_width; ++m) {
      double dot = 0;
      for (size_t i = 0; i < stream_width; ++i)
        dot += double(from_bfloat(in[t * stream_width + i])) * weights[m * stream_width + i];
      expected_proj[t * mix_width + m] = dot / std::sqrt(norm / stream_width + eps);
    }
  }
  verify("mHC FP32 full-width projection", (float*)projected.contents, expected_proj, 2e-5f);
  const std::vector<float> scales = {0.8f, 0.9f, 1.2f}, base = random_values(mix_width, -0.5f, 0.5f);
  const auto mix = d.buffer(std::vector<float>(tokens * mix_width));
  constexpr float hc_eps = 1e-6f;
  d.run(@"glm5_next_mhc_mix", @[projected, d.buffer(base), d.buffer(scales), mix], hc_eps,
        MTLSizeMake(tokens, 1, 1), MTLSizeMake(32, 1, 1), false);
  const auto collapsed = d.buffer(std::vector<uint16_t>(tokens * hidden));
  const auto expanded = d.buffer(std::vector<uint16_t>(tokens * stream_width));
  const auto head_input = d.buffer(std::vector<uint16_t>(tokens * hidden));
  const auto grid = MTLSizeMake(hidden, tokens, 1), block = MTLSizeMake(128, 1, 1);
  d.run(@"glm5_next_mhc_collapse", @[dev_in, mix, collapsed], hidden, grid, block, false);
  d.run(@"glm5_next_mhc_expand", @[dev_in, dev_branch, mix, expanded], hidden, grid, block, false);
  d.run(@"glm5_next_mhc_mean", @[expanded, head_input], hidden, grid, block, false);
  const float* coeff = (const float*)mix.contents;
  std::vector<float> ref_collapsed(tokens * hidden), ref_expanded(tokens * stream_width), ref_mean(tokens * hidden);
  for (size_t t = 0; t < tokens; ++t) {
    const float* row = coeff + t * mix_width;
    for (size_t j = 0; j < hidden; ++j) {
      const auto at = [=](size_t stream) { return t * stream_width + stream * hidden + j; };
      double pre = 0, mean = 0;
      for (size_t u = 0; u < 4; ++u) pre += double(from_bfloat(in[at(u)])) * row[u];
      ref_collapsed[t * hidden + j] = from_bfloat(to_bfloat(pre));
      for (size_t u = 0; u < 4; ++u) {
        double v = double(from_bfloat(branch[t * hidden + j])) * row[4 + u];
        for (size_t w = 0; w < 4; ++w) v += double(from_bfloat(in[at(w)])) * row[8 + w * 4 + u];
        ref_expanded[at(u)] = from_bfloat(to_bfloat(v));
        mean += ref_expanded[at(u)] / 4;
      }
      ref_mean[t * hidden + j] = from_bfloat(to_bfloat(mean));
    }
  }
  auto check = [&](const char* name, id<MTLBuffer> buf, const std::vector<float>& expected) {
    const auto* x = (const uint16_t*)buf.contents;
    std::vector<float> actual(expected.size());
    std::transform(x, x + expected.size(), actual.begin(), from_bfloat);
    verify(name, actual.data(), expected, 0.0078125f);
  };
  check("mHC streams collapse", collapsed, ref_collapsed);
  check("mHC streams expand, non-symmetric mix", expanded, ref_expanded);
  check("mHC head/draft mean", head_input, ref_mean);
}

void moe(KernelDevice& d) {
  constexpr int tokens = 3, experts = 288, picks = 8;
  constexpr float scale = 2.5f;
  auto logits = random_values(tokens * experts, -2, 2);
  auto correction = random_values(experts, -0.7f, 0.7f);
  const int biased = 271;
  correction[biased] = 2;
  for (int t = 0; t < tokens; ++t) logits[t * experts + biased] = -7;  // 分数偏低但一定会被校正偏置选中
  const auto selected = d.buffer(std::vector<int>(tokens * picks, -1));
  const auto weights = d.buffer(std::vector<float>(tokens * picks, -1.0f));
  d.run(@"glm5_next_moe_route", @[d.buffer(logits), d.buffer(correction), selected, weights], scale,
        MTLSizeMake(tokens, 1, 1), MTLSizeMake(32, 1, 1));
  std::vector<float> expected(tokens * picks);
  for (int t = 0; t < tokens; ++t) {
    std::vector<std::pair<double, int>> ranked;
    auto score = [&](int expert) { return 1.0 / (1.0 + std::exp(-double(logits[t * experts + expert]))); };
    for (int e = 0; e < experts; ++e) ranked.emplace_back(score(e) + correction[e], e);
    std::sort(ranked.begin(), ranked.end(), [](auto a, auto b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
    double sum = 1e-20;
    for (int k = 0; k < picks; ++k) sum += score(ranked[k].second);
    for (int k = 0; k < picks; ++k) {
      const int e = ranked[k].second;
      if (((const int*)selected.contents)[t * picks + k] != e) throw std::runtime_error("GLM MoE selected wrong expert");
      expected[t * picks + k] = scale * score(e) / sum;
    }
  }
  verify("MoE biased selection and unbiased weights", (const float*)weights.contents, expected, 1e-6f);
}

void pool(KernelDevice& d) {
  struct PageRow { uint32_t table, pos, shift = 0; };
  const std::vector<uint32_t> pages = {2, 0, 2, 1};
  // 两路在同一共享页分叉，独立完成各自第 9 个池。输入交错且包含一个尾组。
  const std::vector<PageRow> rows = {{0, 32}, {2, 32}, {0, 33}, {2, 33}, {0, 34},
                                     {2, 34}, {0, 35}, {2, 35}, {2, 36}};
  const auto latent = bfloat_values(rows.size() * 512, -1, 1);
  const auto key = bfloat_values(rows.size() * 128, -2, 2);
  const auto gate = bfloat_values(rows.size() * 128, -3, 1);
  const auto ape = bfloat_values(4 * 128, -1, 1);
  constexpr uint16_t sentinel = 0x3f80;
  const auto lp = d.buffer(std::vector<uint16_t>(3 * 32 * 512, sentinel));
  const auto kp = d.buffer(std::vector<uint16_t>(3 * 32 * 128, sentinel));
  const auto gp = d.buffer(std::vector<uint16_t>(3 * 32 * 128, sentinel));
  const auto pp = d.buffer(std::vector<uint16_t>(3 * 8 * 128, sentinel));
  const auto pt = d.buffer(pages), rs = d.buffer(rows);
  d.run(@"glm5_next_dsa_append", @[d.buffer(latent), d.buffer(key), d.buffer(gate), lp, kp, gp, pt, rs],
        nullptr, MTLSizeMake(512, rows.size(), 1), MTLSizeMake(128, 1, 1), false);
  d.run(@"glm5_next_dsa_pool", @[kp, gp, d.buffer(ape), pp, pt, rs],
        nullptr, MTLSizeMake(128, rows.size(), 1), MTLSizeMake(128, 1, 1), false);
  std::vector<uint16_t> lat_expected(3 * 32 * 512, sentinel), key_expected(3 * 32 * 128, sentinel),
                        gate_expected(3 * 32 * 128, sentinel);
  for (size_t i = 0; i < rows.size(); ++i) {
    const auto row = rows[i];
    const size_t at = pages[row.table + row.pos / 32] * 32 + row.pos % 32;
    std::copy_n(latent.data() + i * 512, 512, lat_expected.data() + at * 512);
    std::copy_n(key.data() + i * 128, 128, key_expected.data() + at * 128);
    std::copy_n(gate.data() + i * 128, 128, gate_expected.data() + at * 128);
  }
  for (auto test : {std::pair{lp, &lat_expected}, std::pair{kp, &key_expected}, std::pair{gp, &gate_expected}})
    if (memcmp(test.first.contents, test.second->data(), test.first.length) != 0)
      throw std::runtime_error("DSA did not preserve the page table or the shared prefix");

  std::vector<float> expected(3 * 8 * 128, from_bfloat(sentinel)), actual(expected.size());
  for (size_t p = 0; p < 2; ++p) {
    for (size_t j = 0; j < 128; ++j) {
      std::array<double, 4> w;
      double tot = 0, acc = 0;
      for (size_t i = 0; i < 4; ++i)
        tot += w[i] = std::exp(double(from_bfloat(gate_expected[(p * 32 + i) * 128 + j])) +
                              from_bfloat(ape[i * 128 + j]));
      for (size_t i = 0; i < 4; ++i) {
        const float prob = from_bfloat(to_bfloat(w[i] / tot));
        acc += from_bfloat(to_bfloat(prob * from_bfloat(key_expected[(p * 32 + i) * 128 + j])));
      }
      expected[p * 8 * 128 + j] = from_bfloat(to_bfloat(acc));
    }
  }
  const auto* out = (const uint16_t*)pp.contents;
  std::transform(out, out + actual.size(), actual.begin(), from_bfloat);
  verify("DSA branch page writes, pool rounding, and partial tail", actual.data(), expected, 0.0078125f);
  if (![d.lib.functionNames containsObject:@"glm5_next_dsa_append_kv8"]) return;
  const auto packed = d.buffer(std::vector<int8_t>(3 * 32 * 512, -128));
  const auto scales = d.buffer(std::vector<float>(3 * 32, -1.0f));
  d.run(@"glm5_next_dsa_append_kv8", @[d.buffer(latent), d.buffer(key), d.buffer(gate), packed, kp, gp, pt, rs, scales],
        nullptr, MTLSizeMake(rows.size(), 1, 1), MTLSizeMake(128, 1, 1));
  for (size_t i = 0; i < rows.size(); ++i) {
    const auto row = rows[i];
    const size_t at = pages[row.table + row.pos / 32] * 32 + row.pos % 32;
    float maximum = 0;
    for (size_t j = 0; j < 512; ++j) maximum = std::max(maximum, std::abs(from_bfloat(latent[i * 512 + j])));
    const float scale = ((const float*)scales.contents)[at];
    if (std::abs(scale - maximum / 127.0f) > 1e-7f) throw std::runtime_error("wrong GLM KV8 row scale");
    for (size_t j = 0; j < 512; ++j) {
      const float restored = ((const int8_t*)packed.contents)[at * 512 + j] * scale;
      if (std::abs(restored - from_bfloat(latent[i * 512 + j])) > scale / 2 + 1e-6f)
        throw std::runtime_error("GLM KV8 did not round to the nearest representable value");
    }
  }
  constexpr size_t untouched = 3 * 32 - 1;
  if (((const float*)scales.contents)[untouched] != -1.0f ||
      ((const int8_t*)packed.contents)[untouched * 512] != -128)
    throw std::runtime_error("GLM KV8 changed an unused page row");
  printf("DSA KV8 physical page writes and row scales: %zu rows passed\n", rows.size());
}

void dsa_select(KernelDevice& d) {
  struct PageRow { uint32_t table, pos, shift = 0; };
  constexpr uint32_t max_pools = 8192, width = 2051;
  const std::vector<PageRow> rows = {{0, 2047}, {0, 2050}, {0, 2051}, {0, 32767}, {0, 32766}};
  auto rows_buffer = d.buffer(rows);
  auto scores = random_values(max_pools * rows.size(), -6, 7);
  std::fill(scores.begin() + 4 * max_pools, scores.end(), 17.0f);  // 32K 边界含平分与尾组
  auto selected = d.buffer(std::vector<int>(rows.size() * width, -42));
  d.run(@"glm5_next_dsa_select", @[d.buffer(scores), rows_buffer, selected], max_pools,
        MTLSizeMake(rows.size(), 1, 1), MTLSizeMake(1, 1, 1));
  const auto* found = (const int*)selected.contents;
  for (size_t t = 0; t < rows.size(); ++t) {
    const uint32_t visible = rows[t].pos + 1, complete = visible / 4;
    std::vector<int> expected, actual(found + t * width, found + (t + 1) * width);
    std::vector<uint32_t> pools(complete);
    for (uint32_t p = 0; p < complete; ++p) pools[p] = p;
    const float* score = scores.data() + t * max_pools;
    std::stable_sort(pools.begin(), pools.end(), [&](uint32_t a, uint32_t b) { return score[a] > score[b]; });
    for (size_t p = 0; p < std::min<size_t>(pools.size(), 512); ++p)
      for (uint32_t j = 0; j < 4; ++j) expected.push_back(pools[p] * 4 + j);
    for (uint32_t i = complete * 4; i < visible; ++i) expected.push_back(i);
    expected.resize(width, -1);
    std::sort(actual.begin(), actual.end());
    std::sort(expected.begin(), expected.end());
    if (actual != expected) throw std::runtime_error("DSA selection failed at visible length " + std::to_string(visible));
  }
  printf("DSA selection, dense boundary and 32K sparse tail: %zu rows passed\n", rows.size());

  // 独立跑 GPU 打分。每个物理页反序分配，避免把逻辑号误用成物理号。
  constexpr uint32_t small = 513, npages = (small + 7) / 8;
  std::vector<uint32_t> map(npages);
  for (uint32_t p = 0; p < npages; ++p) map[p] = npages - p - 1;
  const auto q = bfloat_values(32 * 128, -1.3f, 1.6f), w = bfloat_values(32, -1, 2);
  const auto keys = bfloat_values(npages * 8 * 128, -0.8f, 0.8f);
  const auto score_buffer = d.buffer(std::vector<float>(small));
  d.run(@"glm5_next_dsa_scores", @[d.buffer(q), d.buffer(w), d.buffer(keys), d.buffer(map),
        d.buffer(std::vector<PageRow>{{0, 4 * small - 1}}), score_buffer], small,
        MTLSizeMake(small, 1, 1), MTLSizeMake(128, 1, 1));
  std::vector<float> expected(small);
  for (uint32_t p = 0; p < small; ++p) {
    const uint32_t key = (map[p / 8] * 8 + p % 8) * 128;
    double value = 0;
    for (uint32_t h = 0; h < 32; ++h) {
      double dot = 0;
      for (uint32_t c = 0; c < 128; ++c)
        dot += double(from_bfloat(q[h * 128 + c])) * from_bfloat(keys[key + c]);
      value += std::max(0.0, dot) * from_bfloat(w[h]) / std::sqrt(128.0 * 32);
    }
    expected[p] = value;
  }
  verify("DSA 32-head scores by physical page", (const float*)score_buffer.contents, expected, 5e-6f);
  if ([d.lib.functionNames containsObject:@"glm5_next_dsa_scores_nax"]) {
    const auto target = d.buffer(std::vector<float>(small, -42.0f));
    const auto device_ranges = d.buffer(std::vector<Range>{{0, 1, 0}});
    d.run(@"glm5_next_dsa_scores_nax", @[d.buffer(q), d.buffer(w), d.buffer(keys), d.buffer(map),
          d.buffer(std::vector<PageRow>{{0, 4 * small - 1}}), target], small,
          MTLSizeMake((small + 63) / 64, 1, 1), MTLSizeMake(128, 1, 1), true, device_ranges);
    verify("DSA tensor indexer scores by physical page", (const float*)target.contents, expected, 5e-6f);
    if ([d.lib.functionNames containsObject:@"glm5_next_dsa_scores_decode_nax"]) {
      d.run(@"glm5_next_dsa_scores_decode_nax", @[d.buffer(q), d.buffer(w), d.buffer(keys), d.buffer(map),
            d.buffer(std::vector<PageRow>{{0, 4 * small - 1}}), target], small,
            MTLSizeMake((small + 63) / 64, 1, 1), MTLSizeMake(128, 1, 1));
      verify("DSA tensor decode indexer scores by physical page", (const float*)target.contents, expected, 5e-6f);
    }
  }
}

struct MlaRow { uint32_t pages, selected, count, pos, shift = 0; };
struct MlaArgs { uint32_t heads; float scale; };
static_assert(sizeof(MlaRow) == 20 && sizeof(MlaArgs) == 8);

void mla(KernelDevice& d) {
  constexpr uint32_t heads = 2, dim = 512, page = 32;
  constexpr float scale = 1.0f / 16;
  // 第一页共享，分叉页不同。第三个查询有未来索引，第四个查询完全屏蔽。
  const std::vector<uint32_t> pages = {2, 0, 2, 1};
  const std::vector<int32_t> selected = {0, 14, 31, 32, 39, 7, 14, 32, 39, 44, 56, 62, 0, 31, 32, -1, 9};
  const std::vector<MlaRow> rows = {{0, 0, 5, 40}, {2, 5, 7, 50}, {0, 12, 3, 31}, {2, 15, 2, 3}};
  const auto cache_fp = random_values(3 * page * dim, -0.8f, 0.8f);
  const auto query_fp = random_values(rows.size() * heads * dim, -0.75f, 0.9f);
  std::vector<uint16_t> query(query_fp.size()), cache(cache_fp.size());
  std::transform(query_fp.begin(), query_fp.end(), query.begin(), to_bfloat);
  std::transform(cache_fp.begin(), cache_fp.end(), cache.begin(), to_bfloat);
  std::vector<float> expected(query.size());
  for (uint32_t r = 0; r < rows.size(); ++r) {
    const auto row = rows[r];
    for (uint32_t h = 0; h < heads; ++h) {
      const size_t out = (size_t(r) * heads + h) * dim;
      std::vector<double> weights;
      std::vector<size_t> offsets;
      for (uint32_t i = 0; i < row.count; ++i) {
        const auto p = selected[row.selected + i];
        if (p < 0 || uint32_t(p) > row.pos) continue;
        const size_t offset = (pages[row.pages + p / page] * page + p % page) * dim;
        double dot = 0;
        for (uint32_t j = 0; j < dim; ++j)
          dot += double(from_bfloat(query[out + j])) * from_bfloat(cache[offset + j]);
        weights.push_back(dot * scale);
        offsets.push_back(offset);
      }
      if (weights.empty()) continue;
      const double max = *std::max_element(weights.begin(), weights.end());
      double sum = 0;
      for (double& w : weights) sum += w = std::exp(w - max);
      for (uint32_t j = 0; j < dim; ++j) {
        double v = 0;
        for (size_t i = 0; i < offsets.size(); ++i) v += weights[i] * from_bfloat(cache[offsets[i] + j]);
        expected[out + j] = from_bfloat(to_bfloat(v / sum));
      }
    }
  }
  auto output = d.buffer(std::vector<uint16_t>(query.size(), 0xff));
  d.run(@"glm5_next_mla_paged", @[d.buffer(query), d.buffer(cache), d.buffer(pages), d.buffer(selected),
        d.buffer(rows), output], MlaArgs{heads, scale}, MTLSizeMake(heads, rows.size(), 1), MTLSizeMake(32, 1, 1));
  std::vector<float> actual(expected.size());
  const uint16_t* begin = (uint16_t*)output.contents;
  std::transform(begin, begin + actual.size(), actual.begin(), from_bfloat);
  verify("MLA shared pages, fork, causal and empty selection", actual.data(), expected, 0.001953125f);
  if (![d.lib.functionNames containsObject:@"glm5_next_mla_paged_nax"]) return;
  constexpr uint32_t tiled_heads = 64;
  std::vector<uint16_t> repeated_query(rows.size() * tiled_heads * dim);
  std::vector<float> repeated_expected(repeated_query.size()), tiled_actual(repeated_query.size());
  for (size_t row = 0; row < rows.size(); ++row)
    for (uint32_t head = 0; head < tiled_heads; ++head) {
      const size_t source = (row * heads + head % heads) * dim, dest = (row * tiled_heads + head) * dim;
      std::copy_n(query.data() + source, dim, repeated_query.data() + dest);
      std::copy_n(expected.data() + source, dim, repeated_expected.data() + dest);
    }
  auto tiled = d.buffer(std::vector<uint16_t>(repeated_query.size(), 0xffff));
  d.run(@"glm5_next_mla_paged_nax", @[d.buffer(repeated_query), d.buffer(cache), d.buffer(pages),
        d.buffer(selected), d.buffer(rows), tiled], MlaArgs{tiled_heads, scale},
        MTLSizeMake(rows.size(), tiled_heads / 32, 1), MTLSizeMake(256, 1, 1));
  const auto* values = (const uint16_t*)tiled.contents;
  std::transform(values, values + tiled_actual.size(), tiled_actual.begin(), from_bfloat);
  verify("MLA tensor shared pages, fork, causal and empty selection", tiled_actual.data(), repeated_expected, 0.001953125f);
  const auto kv8_kernel = @"glm5_next_mla_paged_nax_kv8";
  if (![d.lib.functionNames containsObject:kv8_kernel]) return;
  std::vector<int8_t> packed(cache.size());
  std::vector<uint16_t> restored(cache.size());
  std::vector<float> scales(cache.size() / dim);
  for (size_t row = 0; row < scales.size(); ++row) {
    scales[row] = 0.01f + (row % 3) * 0.002f;
    for (size_t col = 0; col < dim; ++col) {
      const size_t at = row * dim + col;
      packed[at] = int8_t(std::rint(from_bfloat(cache[at]) / scales[row]));
      restored[at] = to_bfloat(packed[at] * scales[row]);
    }
  }
  const auto device_scales = d.buffer(scales), device_kv = d.buffer(packed);
  const auto scalar = d.buffer(std::vector<uint16_t>(repeated_query.size(), 0xffff));
  const auto scalar_grid = MTLSizeMake(tiled_heads, rows.size(), 1);
  auto packed_args = @[d.buffer(repeated_query), device_kv, d.buffer(pages), d.buffer(selected), d.buffer(rows), scalar];
  const MlaArgs args{tiled_heads, scale};
  d.run(@"glm5_next_mla_paged", @[packed_args[0], d.buffer(restored), packed_args[2], packed_args[3], packed_args[4], tiled],
        args, scalar_grid, MTLSizeMake(32, 1, 1));
  const auto* target = (const uint16_t*)tiled.contents;
  std::transform(target, target + repeated_expected.size(), repeated_expected.begin(), from_bfloat);
  d.run(@"glm5_next_mla_paged_kv8", packed_args, args, scalar_grid, MTLSizeMake(32, 1, 1), true, device_scales);
  const auto* scalar_values = (const uint16_t*)scalar.contents;
  std::transform(scalar_values, scalar_values + tiled_actual.size(), tiled_actual.begin(), from_bfloat);
  verify("MLA paged KV8 vs dequantized BF16 inputs", tiled_actual.data(), repeated_expected, 0.001953125f);
  d.run(kv8_kernel, packed_args, args, MTLSizeMake(rows.size(), tiled_heads / 32, 1), MTLSizeMake(256, 1, 1), true, device_scales);
  std::transform(scalar_values, scalar_values + tiled_actual.size(), tiled_actual.begin(), from_bfloat);
  verify("MLA tensor KV8 vs dequantized BF16 inputs", tiled_actual.data(), repeated_expected, 0.001953125f);
}

int main(int argc, char** argv) {
  if (argc != 2) {
    fprintf(stderr, "usage: glm5_next_ops <glm5_next.metal or core.metallib>\n");
    return 2;
  }
  @autoreleasepool {
    try {
      KernelDevice d([NSString stringWithUTF8String:argv[1]]);
      printf("Metal device: %s\n", d.dev.name.UTF8String);
      kda(d);
      kda_projections(d);
      mhc(d);
      mhc_streams(d);
      pool(d);
      moe(d);
      dsa_select(d);
      mla(d);
    } catch (const std::exception& err) {
      fprintf(stderr, "%s\n", err.what());
      return 1;
    }
  }
}
