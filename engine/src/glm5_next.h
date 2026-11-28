// GLM-5.3-Flash 的原生文本前向。调度器提供连续的 token 行、物理页映射和每路状态槽位。
#pragma once

#include "glm5_next_checkpoint.h"
#include "glm5_next_spill.h"
#include <map>
#include <set>
#include <span>

namespace glm5_next {

struct LinearDims { int rows, output, input, flip = 0; };
struct NormDims { int width, input_stride, output_stride; float eps; };
struct MatRows { uint32_t input, output, bits, heads; };
struct MhcProjection { uint32_t hidden; float eps; };
struct CacheRow { uint32_t pages, position, shift; };
struct AttnRow { uint32_t pages, selected, count, position, shift; };
struct WorkRange { uint32_t begin, end, slot; };

struct Stacked {
  BufRef packed, scales, biases;
  uint32_t input, output, bits;

  Stacked(Gpu& g, const Checkpoint& ck, const std::string& name, uint32_t input, uint32_t output)
      : packed(ck.load(g, name + ".weight")), input(input), output(output) {
    const auto& w = ck.info(name + ".weight");
    bits = w.dtype == "BF16" ? 16 : uint32_t(w.shape.back()) * 32 / input;
    if (bits != 16) {
      scales = ck.load(g, name + ".scales");
      biases = ck.load(g, name + ".biases");
    } else scales = biases = packed;
  }
};

struct Hyper {
  BufRef projection, base, scale;
  Hyper(Gpu& g, const Checkpoint& ck, const std::string& path)
      : projection(ck.load(g, path + ".fn")), base(ck.load(g, path + ".base")), scale(ck.load(g, path + ".scale")) {}
};

struct ExpertLayer {
  BufRef route, bias;
  Stacked gate, up, down;
  ExpertLayer(Gpu& g, const Checkpoint& ck, const std::string& path)
      : route(ck.load(g, path + "gate.weight")), bias(ck.load(g, path + "gate.e_score_correction_bias")),
        gate(g, ck, path + "switch_mlp.gate_proj", Shape::hidden, Shape::expert_inter),
        up(g, ck, path + "switch_mlp.up_proj", Shape::hidden, Shape::expert_inter),
        down(g, ck, path + "switch_mlp.down_proj", Shape::expert_inter, Shape::hidden) {}
};

inline QLinear load_bfloat_matrix(Gpu& g, const Checkpoint& ck, const std::string& key, int output, int input) {
  QLinear w;
  w.wq = w.s = w.b = ck.load(g, key);
  w.N = output;
  w.K = input;
  w.bits = 16;
  return w;
}

struct SparseAttention {
  QLinear q1, q2, kv, o, iq, ik, iw, ig;
  Stacked embed_q, unembed_out;
  BufRef qnorm, kvnorm, ik_norm, ik_bias, ape;
  BufRef latent, key, gate, pools, latent_scales;

  SparseAttention(Gpu& g, const Checkpoint& ck, const std::string& p, int pages, bool kv8)
      : q1(load_qlinear(g, ck, {p + "q_a_proj"})), q2(load_qlinear(g, ck, {p + "q_b_proj"})),
        kv(load_qlinear(g, ck, {p + "kv_a_proj_with_mqa"})), o(load_qlinear(g, ck, {p + "o_proj"})),
        iq(load_qlinear(g, ck, {p + "indexer.wq_b"})), ik(load_qlinear(g, ck, {p + "indexer.wk"})),
        iw(load_qlinear(g, ck, {p + "indexer.weights_proj"})),
        ig(load_bfloat_matrix(g, ck, p + "indexer.index_kpool_compress_gate", Shape::index_dim, Shape::hidden)),
        embed_q(g, ck, p + "embed_q", Shape::head_dim, Shape::kv_rank),
        unembed_out(g, ck, p + "unembed_out", Shape::kv_rank, Shape::head_dim),
        qnorm(ck.load(g, p + "q_a_layernorm.weight")), kvnorm(ck.load(g, p + "kv_a_layernorm.weight")),
        ik_norm(ck.load(g, p + "indexer.k_norm.weight")), ik_bias(ck.load(g, p + "indexer.k_norm.bias")),
        ape(ck.load(g, p + "indexer.index_kpool_compress_ape")),
        latent(g.alloc(size_t(pages) * (kv8 ? SpillLayout::latent8_bytes : SpillLayout::latent_bytes))),
        key(g.alloc(size_t(pages) * SpillLayout::index_bytes)),
        gate(g.alloc(size_t(pages) * SpillLayout::index_bytes)), pools(g.alloc(size_t(pages) * SpillLayout::pool_bytes)),
        latent_scales(kv8 ? g.alloc(size_t(pages) * SpillLayout::latent_scale_bytes) : nil) {}
};

struct RecurrentAttention {
  QLinear q, k, v, fa, fb, ga, gb, beta, o;
  BufRef filter, a_log, dt_bias, norm, history, state;

  RecurrentAttention(Gpu& g, const Checkpoint& ck, const std::string& p, int slots)
      : q(load_qlinear(g, ck, {p + "q_proj"})), k(load_qlinear(g, ck, {p + "k_proj"})),
        v(load_qlinear(g, ck, {p + "v_proj"})), fa(load_qlinear(g, ck, {p + "forget_gate.f_a_proj"})),
        fb(load_qlinear(g, ck, {p + "forget_gate.f_b_proj"})), ga(load_qlinear(g, ck, {p + "g_a_proj"})),
        gb(load_qlinear(g, ck, {p + "g_b_proj"})), beta(load_qlinear(g, ck, {p + "b_proj"})),
        o(load_qlinear(g, ck, {p + "o_proj"})), filter(ck.load(g, p + "conv1d.weight")),
        a_log(ck.load(g, p + "forget_gate.A_log")), dt_bias(ck.load(g, p + "forget_gate.dt_bias")),
        norm(ck.load(g, p + "o_norm.weight")), history(g.alloc(size_t(slots) * SpillLayout::conv_bytes)),
        state(g.alloc(size_t(slots) * SpillLayout::kda_bytes)) {}
};

struct FeedForward {
  QLinear gate, up, down;
  std::unique_ptr<ExpertLayer> experts;

  FeedForward(Gpu& g, const Checkpoint& ck, const std::string& p, bool dense) {
    const std::string shared = p + (dense ? "" : "shared_experts.");
    gate = load_qlinear(g, ck, {shared + "gate_proj"});
    up = load_qlinear(g, ck, {shared + "up_proj"});
    down = load_qlinear(g, ck, {shared + "down_proj"});
    if (!dense) experts = std::make_unique<ExpertLayer>(g, ck, p);
  }
};

struct Layer {
  Hyper attn_mix, mlp_mix;
  BufRef attn_norm, mlp_norm;
  FeedForward ff;
  std::unique_ptr<RecurrentAttention> recurrent;
  std::unique_ptr<SparseAttention> sparse;

  Layer(Gpu& g, const Checkpoint& ck, const std::string& p, int id, int pages, int slots, bool kv8)
      : attn_mix(g, ck, p + ".attn_hc"), mlp_mix(g, ck, p + ".ffn_hc"),
        attn_norm(ck.load(g, p + ".input_layernorm.weight")), mlp_norm(ck.load(g, p + ".post_attention_layernorm.weight")),
        ff(g, ck, p + ".mlp.", id < Shape::dense_layers) {
    if (Shape::is_dsa(id))
      sparse = std::make_unique<SparseAttention>(g, ck, p + ".self_attn.", pages, kv8);
    else
      recurrent = std::make_unique<RecurrentAttention>(g, ck, p + ".self_attn.", slots);
  }
};

struct MtpHead {
  BufRef embed_norm, hidden_norm, input_norm, post_norm, out_norm;
  QLinear project;
  SparseAttention attention;
  FeedForward ff;

  MtpHead(Gpu& g, const Checkpoint& ck, const std::string& p, int pages, bool kv8)
      : embed_norm(ck.load(g, p + ".enorm.weight")), hidden_norm(ck.load(g, p + ".hnorm.weight")),
        input_norm(ck.load(g, p + ".block.input_layernorm.weight")),
        post_norm(ck.load(g, p + ".block.post_attention_layernorm.weight")), out_norm(ck.load(g, p + ".norm.weight")),
        project(load_qlinear(g, ck, {p + ".eh_proj"})), attention(g, ck, p + ".block.self_attn.", pages, kv8),
        ff(g, ck, p + ".block.mlp.", false) {}
};

struct SeqWork {
  int slot, position;
  std::span<const int> pages, tokens;
  bool verify = false;
  std::span<const int> image_rows = {};
  std::span<const uint16_t> image_embeddings = {};
};

struct NativeText {
  static constexpr uint32_t H = Shape::hidden, V = Shape::vocab;
  static constexpr uint32_t kh = Shape::kda_heads, kd = Shape::kda_dim, kw = kh * kd;
  static constexpr uint32_t ah = Shape::q_heads, ad = Shape::head_dim, latent_width = Shape::kv_rank;
  static constexpr uint32_t iw = Shape::index_dim, ih = Shape::index_heads;
  static constexpr uint32_t pick_width = Shape::index_topk + Shape::index_pool - 1;
  static constexpr int head_tile_rows = 512;

  Gpu& g;
  int pages, slots, max_tokens, max_sequences, max_context, max_pools, max_logits;
  bool prefill_tiles;
  bool dsa_tiles;
  const bool kv8;
  const bool qa8_prefill;
  const bool kda_tiles;
  const bool batched_heads;
  uint64_t qa8_calls = 0;
  float eps, hc_eps, decay_floor, glu_cap, route_scale;
  QLinear embed, head;
  BufRef norm_weight;
  std::vector<Layer> layers;
  std::unique_ptr<MtpHead> mtp;
  BufRef mtp_embeddings, mtp_input, mtp_projected, mtp_residual, normed_hidden, normalized_head_hidden;
  BufRef draft_logits;
  std::vector<int> capture_layers;
  BufRef hidden_capture;
  BufRef input_ids, table, cache_rows, rows, ranges, outs;
  BufRef input_image_rows, input_image_embeddings;
  bool has_images = false;
  BufRef streams, collapsed, projected, mix, x, y, tmp1, tmp2, tmp3, branch, gather, lm_logits;
  BufRef qkv, convolved, f, z, b, q, k, v, decay, beta, recurrent, tape;
  BufRef qa, qnorm, qhead, qo, latent1, latent2, ik, ikn, ig, iq, iwts, scores, ids, attn_lat;
  BufRef route_logits, expert_indices, route_weights, expert_gate, expert_up, expert_act, expert_down;
  BufRef expert_sorted_x, expert_offsets, expert_permutation, expert_inverse;
  BufRef qa8_activations, qa8_scales;
  BufRef head_input, head_output;

  // layer_count 只由原生诊断工具使用，正常加载使用完整的检查点。
  NativeText(Gpu& g, const Checkpoint& ck, int pages, int slots, int max_tokens, int max_sequences, int max_context,
             int layer_count = Shape::layers, bool enable_mtp = false, int verify_rows = 0, bool kv8 = false)
      : g(g), pages(pages), slots(slots), max_tokens(max_tokens), max_sequences(max_sequences), max_context(max_context),
        max_pools(max_context / Shape::index_pool), max_logits(std::max(max_sequences, verify_rows)),
        prefill_tiles(g.nax && getenv("GLM_NAX_PREFILL") && atoi(getenv("GLM_NAX_PREFILL"))),
        dsa_tiles(g.nax && getenv("GLM_NAX_DSA") && atoi(getenv("GLM_NAX_DSA"))), kv8(kv8),
        qa8_prefill(g.nax && getenv("QA8") && atoi(getenv("QA8")) > 0),
        kda_tiles(getenv("GLM_KDA_PREFILL") && atoi(getenv("GLM_KDA_PREFILL")) > 0),
        batched_heads(g.nax && getenv("GLM_BATCHED_HEAD") && atoi(getenv("GLM_BATCHED_HEAD")) > 0) {
    const Weights validated(ck);
    if (pages < 1 || slots < 1 || max_tokens < 1 || max_sequences < 1 || max_sequences > max_tokens ||
        max_sequences > slots || max_context < 32 || layer_count < 0 || layer_count > Shape::layers ||
        (layer_count == 0 && enable_mtp) ||
        max_context > ck.config["text_config"]["max_position_embeddings"].i())
      throw std::invalid_argument("invalid GLM native context or batching geometry");
    if (enable_mtp && !validated.shape.mtp)
      throw std::invalid_argument("GLM MTP requested but the checkpoint has no head");
    const auto& c = ck.config["text_config"];
    eps = c["rms_norm_eps"].n;
    hc_eps = c["hc_eps"].n;
    decay_floor = c["linear_attn_config"]["gate_lower_bound"].n;
    glu_cap = c["swiglu_limit"].n;
    route_scale = c["routed_scaling_factor"].n;

    auto bf = [&](size_t w) { return BufRef(g.alloc(size_t(max_tokens) * w * 2)); };
    auto fp = [&](size_t w) { return BufRef(g.alloc(size_t(max_tokens) * w * 4)); };
    input_ids = fp(1);
    table = g.alloc(size_t(max_sequences) * ((max_context + 31) / 32) * 4);
    cache_rows = fp(sizeof(CacheRow) / 4);
    rows = fp(sizeof(AttnRow) / 4);
    ranges = g.alloc(size_t(max_sequences) * sizeof(WorkRange));
    outs = g.alloc(size_t(max_logits) * 4);
    streams = bf(H * 4);
    collapsed = bf(H);
    projected = fp(Shape::hc_mix);
    mix = fp(Shape::hc_mix);
    x = bf(H);
    y = bf(H);
    branch = bf(H);
    tmp1 = bf(Shape::dense_inter);
    tmp2 = bf(Shape::dense_inter);
    tmp3 = bf(Shape::dense_inter);
    gather = g.alloc(size_t(max_logits) * H * 2);
    lm_logits = g.alloc(size_t(max_logits) * V * 2);
    qkv = bf(3 * kw);
    convolved = bf(3 * kw);
    f = bf(kw); z = bf(kw); b = bf(kh);
    q = fp(kw); k = fp(kw); v = fp(kw); decay = fp(kw);
    beta = fp(kh); recurrent = fp(kw);
    tape = g.alloc(16);  // 普通前向不保留每个草稿行的回退记录。
    qa = bf(Shape::q_rank); qnorm = bf(Shape::q_rank);
    qhead = bf(ah * ad); qo = bf(ah * latent_width);
    latent1 = bf(latent_width); latent2 = bf(latent_width);
    ik = bf(iw); ikn = bf(iw); ig = bf(iw); iq = bf(ih * iw); iwts = bf(ih);
    scores = fp(max_pools); ids = fp(pick_width); attn_lat = bf(ah * latent_width);
    route_logits = fp(Shape::experts); expert_indices = fp(Shape::experts_per_token); route_weights = fp(Shape::experts_per_token);
    expert_gate = bf(Shape::experts_per_token * Shape::expert_inter);
    expert_up = bf(Shape::experts_per_token * Shape::expert_inter);
    expert_act = bf(Shape::experts_per_token * Shape::expert_inter);
    expert_down = bf(Shape::experts_per_token * H);
    if (prefill_tiles || qa8_prefill) {
      expert_sorted_x = bf(Shape::experts_per_token * H);
      expert_offsets = g.alloc(Shape::experts * sizeof(int));
      expert_permutation = fp(Shape::experts_per_token);
      expert_inverse = fp(Shape::experts_per_token);
    }
    if (qa8_prefill) {
      const size_t width = std::max(Shape::dense_inter, Shape::experts_per_token * Shape::hidden);
      qa8_activations = g.alloc(size_t(max_tokens) * width);
      qa8_scales = g.alloc(size_t(max_tokens) * (width / 64) * 2 * sizeof(float));
    }
    if (batched_heads) {
      const size_t scratch = size_t(std::min(max_tokens, head_tile_rows)) * ah * latent_width * sizeof(uint16_t);
      head_input = g.alloc(scratch);
      head_output = g.alloc(scratch);
    }

    const std::string base = "language_model.";
    embed = load_qlinear(g, ck, {base + "model.embed_tokens"});
    head = load_qlinear(g, ck, {base + "lm_head"});
    norm_weight = ck.load(g, base + "model.norm.weight");
    layers.reserve(layer_count);
    for (int i = 0; i < layer_count; ++i)
      layers.emplace_back(g, ck, base + "model.layers." + std::to_string(i), i, pages, slots, kv8);
    if (enable_mtp) {
      mtp = std::make_unique<MtpHead>(g, ck, base + "mtp.0", pages, kv8);
      mtp_embeddings = bf(H);
      mtp_input = bf(2 * H);
      mtp_projected = bf(H);
      mtp_residual = bf(H);
      normed_hidden = bf(H);
      normalized_head_hidden = bf(H);
      draft_logits = g.alloc(size_t(max_logits) * V * 2);
    }
    for (int i = 0; i < slots; ++i) zero_slot(i);
  }

  void linear(Enc& e, const QLinear& w, const BufRef& input, const BufRef& result, int T) {
    if (qa8_prefill && T >= 256 && w.bits == 4 && w.K <= Shape::dense_inter &&
        w.K % 256 == 0 && w.N % 32 == 0 && !w.ldk) {
      quantize_activations(e, input, T, w.K);
      const struct { int rows, output, input; uint32_t xor_mask; int tiles_x; } product{
          T, w.N, w.K, w.flipped ? 0x88888888u : 0u, (T + 127) / 128};
      e.k("qa8_4x2_m0_rf0").buf(0, qa8_activations).buf(1, w.wq).buf(2, w.s).buf(3, w.b)
          .buf(4, qa8_scales).buf(5, result).args(6, product);
      e.groups(S3((w.N + 63) / 64, product.tiles_x), S3(256));
      ++qa8_calls;
      return;
    }
    matmul(e, w, input, result, T, prefill_tiles);
  }

  void quantize_activations(Enc& e, const BufRef& input, int rows, int width) {
    const struct { int rows, width, stride; } activation{rows, width, width};
    e.k("qa8_quant").buf(0, input).buf(1, qa8_activations).buf(2, qa8_scales).args(3, activation);
    e.threads(S3(width / 64 * 32, rows), S3(256));
  }

  static void matmul(Enc& e, const QLinear& w, const BufRef& input, const BufRef& result, int T,
                     bool prefill_tiles = false) {
    const LinearDims args{T, w.N, w.K};
    if (prefill_tiles && T >= 64 && (w.bits == 4 || w.bits == 8)) {
      char kernel[48];
      snprintf(kernel, sizeof kernel, "mlx_qmm_b%d_bm64_al%s", w.bits, w.N % 64 ? "false" : "true");
      const int zero = 0;
      e.k(e.g.pso_fc(kernel, {{40, false}})).buf(0, w.wq).buf(1, w.s).buf(2, w.b).buf(3, input).buf(4, result)
          .args(5, w.K).args(6, w.N).args(7, T).args(8, zero).args(11, zero);
      e.groups(S3((w.N + 63) / 64, (T + 63) / 64), S3(128));
      return;
    }
    if (w.bits == 16 && w.K % 512) {
      e.k("glm5_next_head_mat").buf(0, input).buf(1, w.wq).buf(2, w.s).buf(3, w.b)
          .buf(4, result).args(5, MatRows{uint32_t(w.K), uint32_t(w.N), 16, 1});
      e.groups(S3((w.N + 3) / 4, T, 1), S3(128));
    } else if (w.bits == 16) {
      e.k("gemv16_r2_m0").buf(0, input).buf(1, w.wq).buf(4, result).args(5, args);
      e.groups(S3((T + 1) / 2, (w.N + 7) / 8), S3(64));
    } else {
      e.k(w.bits == 4 ? "qmv4_r2_m0" : "qmv8_r2_m0").buf(0, input).buf(1, w.wq).buf(2, w.s).buf(3, w.b)
          .buf(4, result).args(5, args);
      e.groups(S3((T + 1) / 2, (w.N + 7) / 8), S3(64));
    }
  }

  void rms(Enc& e, const BufRef& input, const BufRef& weight, const BufRef& result, int T, int width) {
    e.k("rmsnorm").buf(0, input).buf(1, weight).buf(2, result).args(3, NormDims{width, width, width, eps});
    e.groups(S3(T), S3(std::min(1024, (width + 31) / 32 * 32)));
  }

  void collapse(Enc& e, const Hyper& m, const BufRef& weight, int T) {
    e.k("glm5_next_mhc_project").buf(0, streams).buf(1, m.projection).buf(2, projected)
        .args(3, MhcProjection{H, eps});
    e.groups(S3(Shape::hc_mix, T), S3(128));
    e.k("glm5_next_mhc_mix").buf(0, projected).buf(1, m.base).buf(2, m.scale).buf(3, mix).args(4, hc_eps);
    e.threads(S3(T), S3(32));
    e.k("glm5_next_mhc_collapse").buf(0, streams).buf(1, mix).buf(2, collapsed).args(3, H);
    e.threads(S3(H, T), S3(128));
    rms(e, collapsed, weight, x, T, H);
  }

  void expand(Enc& e, const BufRef& result, int T) {
    e.k("glm5_next_mhc_expand").buf(0, streams).buf(1, result).buf(2, mix).buf(3, streams).args(4, H);
    e.threads(S3(H, T), S3(128));
  }

  void kda(Enc& e, const RecurrentAttention& a, int T, int S) {
    linear(e, a.q, x, tmp1, T);
    linear(e, a.k, x, tmp2, T);
    linear(e, a.v, x, tmp3, T);
    e.k("glm5_next_qkv_join").buf(0, tmp1).buf(1, tmp2).buf(2, tmp3).buf(3, qkv).args(4, kw);
    e.threads(S3(kw, T), S3(128));
    struct { uint32_t width, tape; } conv_args{3 * kw, 0};
    e.k("glm5_next_kda_conv").buf(0, qkv).buf(1, a.filter).buf(2, a.history).buf(3, convolved)
        .buf(4, tape).buf(5, ranges).args(6, conv_args);
    e.threads(S3(3 * kw, S), S3(128));
    linear(e, a.fa, x, tmp1, T);
    linear(e, a.fb, tmp1, f, T);
    linear(e, a.ga, x, tmp1, T);
    linear(e, a.gb, tmp1, z, T);
    linear(e, a.beta, x, b, T);
    struct { uint32_t heads; float q_scale, l2_eps, floor; } prep{kh, 1.f / std::sqrt(float(kd)), 1e-6f, decay_floor};
    e.k("glm5_next_kda_prepare").buf(0, convolved).buf(1, f).buf(2, b).buf(3, a.a_log).buf(4, a.dt_bias)
        .buf(5, q).buf(6, k).buf(7, v).buf(8, decay).buf(9, beta).args(10, prep);
    e.groups(S3(kh, T), S3(32));
    const bool tiled = kda_tiles && T >= 64;
    e.k(tiled ? "glm5_next_kda_prefill" : "glm5_next_kda_delta")
        .buf(0, q).buf(1, k).buf(2, v).buf(3, decay).buf(4, beta).buf(5, a.state).buf(6, recurrent);
    if (tiled) {
      e.buf(7, ranges).args(8, kh);
      e.groups(S3(kh, kd / 32, S), S3(256));
    } else {
      struct { uint32_t heads, tape; } state_args{kh, 0};
      e.buf(7, tape).buf(8, ranges).args(9, state_args);
      e.groups(S3(kh, kd / 4, S), S3(128));
    }
    e.k("glm5_next_kda_output").buf(0, recurrent).buf(1, z).buf(2, a.norm).buf(3, tmp1).args(4, eps);
    e.groups(S3(T * kh), S3(32));
    linear(e, a.o, tmp1, branch, T);
  }

  void head_linear(Enc& e, const Stacked& w, const BufRef& in, const BufRef& out, int T) {
    if (batched_heads && T >= 64 && w.bits == 8) {
      const int K = w.input, N = w.output;
      const int one = 1, heads = ah;
      const int64_t weight_stride = int64_t(N) * K / 4, scale_stride = int64_t(N) * K / 64;
      auto pipeline = g.pso_fc("mlx_qmm_b8_glm_heads", {{40, false}});
      for (int begin = 0; begin < T; begin += head_tile_rows) {
        const int rows = std::min(head_tile_rows, T - begin);
        struct { uint32_t rows, heads, width, pack; } layout{uint32_t(rows), ah, w.input, 1};
        e.k("glm5_next_head_layout").buf(0, in.at(size_t(begin) * ah * K * sizeof(uint16_t)))
            .buf(1, head_input).args(2, layout);
        e.threads(S3(K, rows, ah), S3(128));
        const int64_t input_stride = int64_t(rows) * K;
        e.k(pipeline).buf(0, w.packed).buf(1, w.scales).buf(2, w.biases).buf(3, head_input).buf(4, head_output)
            .args(5, K).args(6, N).args(7, rows).args(8, one).args(9, heads).args(10, input_stride)
            .args(11, one).args(12, heads).args(13, weight_stride).args(14, scale_stride).args(15, scale_stride);
        e.groups(S3(N / 64, (rows + 63) / 64, ah), S3(128));
        layout.width = w.output;
        layout.pack = 0;
        e.k("glm5_next_head_layout").buf(0, head_output)
            .buf(1, out.at(size_t(begin) * ah * N * sizeof(uint16_t))).args(2, layout);
        e.threads(S3(N, rows, ah), S3(128));
      }
      return;
    }
    e.k("glm5_next_head_mat").buf(0, in).buf(1, w.packed).buf(2, w.scales).buf(3, w.biases).buf(4, out)
        .args(5, MatRows{w.input, w.output, w.bits, ah});
    e.groups(S3((w.output + 3) / 4, T, ah), S3(128));
  }

  void write_dsa_cache(Enc& e, const SparseAttention& a, int T) {
    linear(e, a.kv, x, latent1, T);
    rms(e, latent1, a.kvnorm, latent2, T, latent_width);
    linear(e, a.ik, x, ik, T);
    e.k("glm5_next_idx_norm").buf(0, ik).buf(1, a.ik_norm).buf(2, a.ik_bias).buf(3, ikn);
    e.groups(S3(T), S3(32));
    linear(e, a.ig, x, ig, T);
    e.k(kv8 ? "glm5_next_dsa_append_kv8" : "glm5_next_dsa_append")
        .buf(0, latent2).buf(1, ikn).buf(2, ig).buf(3, a.latent).buf(4, a.key).buf(5, a.gate)
        .buf(6, table).buf(7, cache_rows);
    if (kv8) {
      e.buf(8, a.latent_scales);
      e.groups(S3(T), S3(128));
    } else {
      e.threads(S3(latent_width, T), S3(128));
    }
    e.k("glm5_next_dsa_pool").buf(0, a.key).buf(1, a.gate).buf(2, a.ape).buf(3, a.pools).buf(4, table).buf(5, cache_rows);
    e.threads(S3(iw, T), S3(128));
  }

  void dsa(Enc& e, const SparseAttention& a, int T, int S, int pools_in_batch) {
    linear(e, a.q1, x, qa, T);
    rms(e, qa, a.qnorm, qnorm, T, Shape::q_rank);
    linear(e, a.q2, qnorm, qhead, T);
    head_linear(e, a.embed_q, qhead, qo, T);
    write_dsa_cache(e, a, T);
    if (pools_in_batch > 512) {
      linear(e, a.iq, qnorm, iq, T);
      linear(e, a.iw, x, iwts, T);
      const bool tiled_indexer = dsa_tiles && T >= 32;
      e.k(tiled_indexer ? "glm5_next_dsa_scores_nax" :
          dsa_tiles ? "glm5_next_dsa_scores_decode_nax" : "glm5_next_dsa_scores")
          .buf(0, iq).buf(1, iwts).buf(2, a.pools).buf(3, table)
          .buf(4, cache_rows).buf(5, scores).args(6, uint32_t(max_pools));
      if (tiled_indexer) {
        e.buf(7, ranges);
        e.groups(S3((pools_in_batch + 63) / 64, (T + 63) / 64, S), S3(128));
      } else {
        e.groups(S3(dsa_tiles ? (pools_in_batch + 63) / 64 : pools_in_batch, T), S3(128));
      }
    }
    e.k("glm5_next_dsa_select").buf(0, scores).buf(1, cache_rows).buf(2, ids).args(3, uint32_t(max_pools));
    e.groups(S3(T), S3(1));
    struct { uint32_t heads; float scale; } scale_args{ah, 1.f / std::sqrt(float(ad))};
    const char* mla = dsa_tiles ? (kv8 ? "glm5_next_mla_paged_nax_kv8" : "glm5_next_mla_paged_nax") :
                                 (kv8 ? "glm5_next_mla_paged_kv8" : "glm5_next_mla_paged");
    e.k(mla)
        .buf(0, qo).buf(1, a.latent).buf(2, table).buf(3, ids).buf(4, rows)
        .buf(5, attn_lat).args(6, scale_args);
    if (kv8) e.buf(7, a.latent_scales);
    if (dsa_tiles) e.groups(S3(T, ah / 32), S3(256));
    else e.groups(S3(ah, T), S3(32));
    head_linear(e, a.unembed_out, attn_lat, qhead, T);
    linear(e, a.o, qhead, branch, T);
  }

  void glu(Enc& e, const BufRef& a, const BufRef& b, const BufRef& out, uint32_t width, int T) {
    struct { uint32_t width; float limit; } args{width, glu_cap};
    e.k("glm5_next_glu").buf(0, a).buf(1, b).buf(2, out).args(3, args);
    e.threads(S3(width, T), S3(128));
  }

  void expert(Enc& e, const Stacked& w, const BufRef& in, const BufRef& out, int picks, int div) {
    const struct { int output, input, div, use_idx; } args{int(w.output), int(w.input), div, 1};
    if (w.bits == 16) {
      e.k("glm5_next_expert_bf16").buf(0, in).buf(1, w.packed).buf(2, expert_indices).buf(3, out).args(4, args);
      e.groups(S3((w.output + 3) / 4, picks), S3(128));
    } else {
      e.k(w.bits == 4 ? "moe_qmv4" : "moe_qmv8").buf(0, in).buf(1, w.packed).buf(2, w.scales).buf(3, w.biases)
          .buf(4, expert_indices).buf(5, out).args(6, args);
      e.groups(S3((w.output + 7) / 8, picks), S3(256));
    }
  }

  void expert_matmul(Enc& e, const Stacked& w, const BufRef& in, const BufRef& out, int picks) {
    const int input = w.input, output = w.output, experts = Shape::experts;
    if (qa8_prefill && picks >= 256 * Shape::experts_per_token && w.bits == 4) {
      const int rows = picks;
      quantize_activations(e, in, rows, input);
      const struct { int rows, output, input; uint32_t xor_mask; int experts, topk, quant_rows; } product{
          picks, output, input, 0u, experts, Shape::experts_per_token, rows};
      e.k("qa8g_1x2_ga0").buf(0, qa8_activations).buf(1, w.packed).buf(2, w.scales).buf(3, w.biases)
          .buf(4, qa8_scales).buf(5, out).args(6, product).buf(7, expert_offsets).buf(8, expert_permutation);
      e.groups(S3((output + 63) / 64, (picks + 31) / 32 + std::min(experts, picks)), S3(64));
      ++qa8_calls;
      return;
    }
    const int tile = picks / experts >= 16 ? 64 : 16;
    char kernel[32];
    snprintf(kernel, sizeof kernel, "mlx_gqmm_b%d_bm%d", w.bits, tile);
    e.k(g.pso_fc(kernel, {{40, false}, {200, false}, {201, output % 64 == 0}, {202, input % 64 == 0}}))
        .buf(0, in).buf(1, w.packed).buf(2, w.scales).buf(3, w.biases).buf(4, expert_offsets).buf(5, out)
        .args(6, picks).args(7, output).args(8, input).args(9, experts);
    e.groups(S3((output + 63) / 64, (picks + tile - 1) / tile + std::min(experts, picks)), S3(tile == 64 ? 128 : 64));
  }

  void mlp(Enc& e, const FeedForward& a, int T) {
    linear(e, a.gate, x, tmp1, T);
    linear(e, a.up, x, tmp2, T);
    glu(e, tmp1, tmp2, tmp3, a.gate.N, T);
    linear(e, a.down, tmp3, y, T);
    if (!a.experts) return;
    const auto& m = *a.experts;
    e.k("glm5_next_router_mat").buf(0, x).buf(1, m.route).buf(2, route_logits)
        .args(3, MatRows{H, Shape::experts, 32, 1});
    e.groups(S3((Shape::experts + 3) / 4, T), S3(128));
    e.k("glm5_next_moe_route").buf(0, route_logits).buf(1, m.bias).buf(2, expert_indices)
        .buf(3, route_weights).args(4, route_scale);
    e.groups(S3(T), S3(32));
    const int picks = T * Shape::experts_per_token;
    const bool sorted = (prefill_tiles || (qa8_prefill && T >= 256)) && T >= 64 &&
                        m.gate.bits != 16 && m.up.bits != 16 && m.down.bits != 16;
    if (sorted) {
      const struct { int picks, experts; } sort{picks, Shape::experts};
      const struct { int hidden, routes; } gather{int(H), Shape::experts_per_token};
      e.k("moe_sort").buf(0, expert_indices).buf(1, expert_offsets).buf(2, expert_permutation)
          .buf(3, expert_inverse).args(4, sort);
      e.groups(S3(1), S3(1024));
      e.k("moe_gather").buf(0, x).buf(1, expert_permutation).buf(2, expert_sorted_x).args(3, gather);
      e.threads(S3(H, picks), S3(256));
      expert_matmul(e, m.gate, expert_sorted_x, expert_gate, picks);
      expert_matmul(e, m.up, expert_sorted_x, expert_up, picks);
    } else {
      expert(e, m.gate, x, expert_gate, picks, Shape::experts_per_token);
      expert(e, m.up, x, expert_up, picks, Shape::experts_per_token);
    }
    glu(e, expert_gate, expert_up, expert_act, Shape::expert_inter, picks);
    if (sorted) expert_matmul(e, m.down, expert_act, expert_down, picks);
    else expert(e, m.down, expert_act, expert_down, picks, 1);
    const struct { uint32_t hidden, sorted; } combine{H, sorted};
    e.k("glm5_next_moe_combine").buf(0, y).buf(1, expert_down).buf(2, route_weights).buf(3, y).args(4, combine)
        .buf(5, sorted ? expert_inverse : expert_indices);
    e.threads(S3(H, T), S3(128));
  }

  struct BatchShape { int tokens, sequences, pools, outputs; };

  // 同一物理页可被多个序列读，写入行要由页池分配到不重叠的位置。
  BatchShape plan(std::span<const SeqWork> batch, uint32_t shift = 0) {
    if (batch.empty() || batch.size() > size_t(max_sequences)) throw std::invalid_argument("GLM: invalid batch size");
    std::set<int> active_slots;
    std::map<int, bool> used_pages;
    int T = 0, S = 0, pools_in_batch = 0, O = 0;
    has_images = false;
    size_t table_offset = 0;
    for (const auto& w : batch) {
      if (w.tokens.empty() || w.tokens.size() > size_t(max_tokens - T) || w.position < int(shift) ||
          w.position >= max_context || w.tokens.size() > size_t(max_context - w.position) ||
          w.slot < 0 || w.slot >= slots || !active_slots.insert(w.slot).second)
        throw std::invalid_argument("GLM: invalid sequence work");
      const auto end = w.position + w.tokens.size();
      const auto required = (end + 31) / 32;
      if (w.pages.size() != required) throw std::invalid_argument("GLM: wrong number of physical pages");
      for (size_t i = 0; i < w.pages.size(); ++i) {
        const int page = w.pages[i];
        if (page < 0 || page >= pages) throw std::invalid_argument("GLM: invalid page number");
        const bool writable = i >= size_t(w.position / 32);
        const auto [it, inserted] = used_pages.emplace(page, writable);
        if (!inserted && (writable || it->second))
          throw std::invalid_argument("GLM: shared written page requires copy-on-write");
      }
      std::copy(w.pages.begin(), w.pages.end(), table.ptr<int>() + table_offset);
      const auto first = T;
      for (int token : w.tokens) {
        const uint32_t pos = w.position + (T - first) - shift;
        if (token < 0) throw std::invalid_argument("GLM: invalid token id");
        if (token >= V) {
          const size_t offset = T - first;
          if (offset >= w.image_rows.size() || w.image_rows[offset] < 0 ||
              size_t(w.image_rows[offset]) >= w.image_embeddings.size() / H)
            throw std::invalid_argument("GLM: missing image embedding");
          if (!input_image_rows.buf) {
            input_image_rows = g.alloc(size_t(max_tokens) * sizeof(int));
            input_image_embeddings = g.alloc(size_t(max_tokens) * H * sizeof(uint16_t));
          }
          const auto* vector = w.image_embeddings.data() + size_t(w.image_rows[offset]) * H;
          memcpy(input_image_embeddings.ptr<uint16_t>() + size_t(T) * H, vector, H * sizeof(uint16_t));
          if (!has_images) std::fill_n(input_image_rows.ptr<int>(), T, 0);
          input_image_rows.ptr<int>()[T] = 1;
          input_ids.ptr<int>()[T] = 0;
          has_images = true;
        } else {
          input_ids.ptr<int>()[T] = token;
          if (has_images) input_image_rows.ptr<int>()[T] = 0;
        }
        cache_rows.ptr<CacheRow>()[T] = {uint32_t(table_offset), pos, shift};
        rows.ptr<AttnRow>()[T] = {uint32_t(table_offset), uint32_t(T) * pick_width,
                                 std::min(pick_width, pos + 1), pos, shift};
        ++T;
      }
      ranges.ptr<WorkRange>()[S++] = {uint32_t(first), uint32_t(T), uint32_t(w.slot)};
      for (int row = w.verify ? first : T - 1; row < T; ++row) {
        if (O >= max_logits) throw std::invalid_argument("GLM: output exceeds verification scratch");
        outs.ptr<uint32_t>()[O++] = row;
      }
      table_offset += w.pages.size();
      pools_in_batch = std::max(pools_in_batch, int((end - shift) / Shape::index_pool));
    }
    return {T, S, pools_in_batch, O};
  }

  void embed_tokens(Enc& e, int T) {
    e.k(embed.bits == 16 ? "embed16" : embed.bits == 8 ? "embed8" : "embed4").buf(0, input_ids).buf(1, embed.wq)
        .buf(2, embed.s).buf(3, embed.b).buf(4, x).args(5, H);
    e.threads(S3(H, T), S3(256));
  }

  void gather_rows(Enc& e, const BufRef& source, int S) {
    e.k("glm5_next_gather_output").buf(0, source).buf(1, outs).buf(2, gather).args(3, H);
    e.threads(S3(H, S), S3(128));
  }

  void enable_hidden_capture(std::span<const int> ids) {
    if (mtp || ids.empty() || ids.size() > layers.size())
      throw std::invalid_argument("GLM: DFlash and MTP use separate model configurations");
    std::set<int> unique;
    for (int id : ids)
      if (id < 0 || id >= int(layers.size()) || !unique.insert(id).second)
        throw std::invalid_argument("GLM: invalid draft hidden layer");
    capture_layers.assign(ids.begin(), ids.end());
    hidden_capture = g.alloc(size_t(max_tokens) * ids.size() * H * sizeof(uint16_t));
  }

  void capture_hidden(Enc& e, int layer, int T) {
    const auto found = std::find(capture_layers.begin(), capture_layers.end(), layer);
    if (found == capture_layers.end()) return;
    e.k("glm5_next_mhc_mean").buf(0, streams).buf(1, y).args(2, H);
    e.threads(S3(H, T), S3(128));
    const struct { int width, stride, column; } args{int(H), int(capture_layers.size() * H),
                                                     int((found - capture_layers.begin()) * H)};
    e.k("capture_cols").buf(0, y).buf(1, hidden_capture).args(2, args);
    e.threads(S3(H, T), S3(256));
  }

  static void wait_for_step(Enc& e, id<MTLCommandBuffer> cb) {
    e.end();
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted)
      throw std::runtime_error(cb.error ? cb.error.localizedDescription.UTF8String : "GLM: Metal step aborted");
  }

  void begin_trunk(Enc& e, int T) {
    embed_tokens(e, T);
    if (has_images) {
      e.k("glm5_next_image_embeddings").buf(0, x).buf(1, input_image_embeddings)
          .buf(2, input_image_rows).args(3, H);
      e.threads(S3(H, T), S3(128));
    }
    e.k("glm5_next_mhc_repeat").buf(0, x).buf(1, streams).args(2, H);
    e.threads(S3(H, T), S3(128));
  }

  void encode_layer(Enc& e, const Layer& a, const BatchShape& batch) {
    const auto [T, S, pools_in_batch, outputs] = batch;
    collapse(e, a.attn_mix, a.attn_norm, T);
    if (a.recurrent) kda(e, *a.recurrent, T, S);
    else dsa(e, *a.sparse, T, S, pools_in_batch);
    expand(e, branch, T);
    collapse(e, a.mlp_mix, a.mlp_norm, T);
    mlp(e, a.ff, T);
    expand(e, y, T);
  }

  void finish_trunk(Enc& e, const BatchShape& batch) {
    const int T = batch.tokens, O = batch.outputs;
    e.k("glm5_next_mhc_mean").buf(0, streams).buf(1, y).args(2, H);
    e.threads(S3(H, T), S3(128));
    if (mtp) {
      rms(e, y, norm_weight, normed_hidden, T, H);
      gather_rows(e, normed_hidden, O);
      linear(e, head, gather, lm_logits, O);
    } else {
      gather_rows(e, y, O);
      rms(e, gather, norm_weight, x, O, H);
      linear(e, head, x, lm_logits, O);
    }
  }

  void encode_forward(id<MTLCommandBuffer> cb, std::span<const SeqWork> batch, bool output_logits = true) {
    if (layers.empty()) throw std::logic_error("GLM: all layers must be loaded for resident inference");
    const auto shape = plan(batch);
    Enc e(g, cb);
    begin_trunk(e, shape.tokens);
    for (int layer = 0; layer < int(layers.size()); ++layer) {
      encode_layer(e, layers[layer], shape);
      if (output_logits && !capture_layers.empty()) capture_hidden(e, layer, shape.tokens);
    }
    if (output_logits) finish_trunk(e, shape);
    e.end();
  }

  std::span<const uint16_t> forward(std::span<const SeqWork> batch) {
    auto cb = [g.queue commandBuffer];
    encode_forward(cb, batch);
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted)
      throw std::runtime_error(cb.error ? cb.error.localizedDescription.UTF8String : "GLM: Metal step aborted");
    size_t outputs = 0;
    for (const auto& w : batch) outputs += w.verify ? w.tokens.size() : 1;
    return {lm_logits.ptr<uint16_t>(), outputs * V};
  }

  // 草稿位置按草稿缓存自己的长度计。每一行是前一位置主干隐藏态和下一 token。
  // 验证器负责提交被接受的页边界；未被接受的草稿位置仍不可进入读入范围。
  std::span<const uint16_t> draft_forward(std::span<const SeqWork> batch, std::span<const uint16_t> hidden,
                                          uint32_t shift = 0, bool project_logits = true) {
    if (!mtp) throw std::logic_error("GLM MTP head is not enabled");
    const auto [T, S, pools_in_batch, O] = plan(batch, shift);
    if (hidden.size() != size_t(T) * H) throw std::invalid_argument("GLM MTP: wrong input hidden shape");
    std::copy(hidden.begin(), hidden.end(), mtp_residual.ptr<uint16_t>());

    auto cb = [g.queue commandBuffer];
    cb.label = project_logits ? @"GLM MTP proposal" : @"GLM MTP cache update";
    Enc e(g, cb);
    embed_tokens(e, T);
    rms(e, x, mtp->embed_norm, mtp_embeddings, T, H);
    rms(e, mtp_residual, mtp->hidden_norm, y, T, H);
    e.k("glm5_next_mtp_concat").buf(0, mtp_embeddings).buf(1, y).buf(2, mtp_input).args(3, H);
    e.threads(S3(H, T), S3(128));
    linear(e, mtp->project, mtp_input, mtp_projected, T);
    rms(e, mtp_projected, mtp->input_norm, x, T, H);
    if (project_logits) {
      dsa(e, mtp->attention, T, S, pools_in_batch);
      e.k("add_inplace").buf(0, mtp_projected).buf(1, branch).args(2, H);
      e.threads(S3(H, T), S3(128));
      rms(e, mtp_projected, mtp->post_norm, x, T, H);
      mlp(e, mtp->ff, T);
      e.k("add_inplace").buf(0, mtp_projected).buf(1, y).args(2, H);
      e.threads(S3(H, T), S3(128));
      rms(e, mtp_projected, mtp->out_norm, normalized_head_hidden, T, H);
      gather_rows(e, normalized_head_hidden, O);
      linear(e, head, gather, draft_logits, O);
    } else {
      write_dsa_cache(e, mtp->attention, T);
    }
    wait_for_step(e, cb);
    return {draft_logits.ptr<uint16_t>(), project_logits ? size_t(O) * V : 0};
  }

  template <class F> void visit_state_planes(F&& visit) const {
    for (const auto& layer : layers) {
      if (const auto* r = layer.recurrent.get()) {
        visit(r->history, SpillLayout::conv_bytes);
        visit(r->state, SpillLayout::kda_bytes);
      }
    }
  }

  template <class F> void visit_slot(int slot, F&& visit) const {
    if (slot < 0 || slot >= slots) throw std::out_of_range("GLM: invalid state slot");
    visit_state_planes([&](const BufRef& buf, size_t stride) { visit(buf.ptr<char>() + size_t(slot) * stride, stride); });
  }

  void zero_slot(int slot) {
    visit_slot(slot, [](char* state, size_t n) { memset(state, 0, n); });
  }

  void clone_slot(int src, int dst) {
    if (src == dst) return;
    std::vector<const char*> saved;
    visit_slot(src, [&](const char* ptr, size_t) { saved.push_back(ptr); });
    size_t i = 0;
    visit_slot(dst, [&](char* ptr, size_t n) { memcpy(ptr, saved[i++], n); });
  }

  void encode_copy_slot(id<MTLBlitCommandEncoder> blit, int src, int dst) const {
    if (src == dst) return;
    visit_state_planes([&](const BufRef& buf, size_t stride) {
      [blit copyFromBuffer:buf.buf sourceOffset:buf.off + size_t(src) * stride
                   toBuffer:buf.buf destinationOffset:buf.off + size_t(dst) * stride size:stride];
    });
  }

  void encode_zero_slot(id<MTLBlitCommandEncoder> blit, int slot) const {
    visit_state_planes([&](const BufRef& buf, size_t stride) {
      [blit fillBuffer:buf.buf range:NSMakeRange(buf.off + size_t(slot) * stride, stride) value:0];
    });
  }

  template <class F> void visit_page_planes(F&& visit) const {
    auto sparse_planes = [&](const SparseAttention& s) {
      visit(s.latent, kv8 ? SpillLayout::latent8_bytes : SpillLayout::latent_bytes);
      visit(s.key, SpillLayout::index_bytes);
      visit(s.gate, SpillLayout::index_bytes);
      visit(s.pools, SpillLayout::pool_bytes);
      if (kv8) visit(s.latent_scales, SpillLayout::latent_scale_bytes);
    };
    for (const auto& layer : layers)
      if (layer.sparse) sparse_planes(*layer.sparse);
    if (mtp) sparse_planes(mtp->attention);
  }

  // 分叉点落在页中间时先复制该页的 latent 和索引，后续两个写入者互不覆盖。
  void clone_page(id<MTLBlitCommandEncoder> blit, int src, int dst) const {
    if (src < 0 || src >= pages || dst < 0 || dst >= pages)
      throw std::out_of_range("GLM: invalid physical page");
    if (src == dst) return;
    visit_page_planes([&](const BufRef& buf, size_t stride) {
      [blit copyFromBuffer:buf.buf sourceOffset:buf.off + size_t(src) * stride
                   toBuffer:buf.buf destinationOffset:buf.off + size_t(dst) * stride size:stride];
    });
  }

  SpillLayout spill_layout() const {
    std::vector<SpillPlane> page_planes, state_planes;
    visit_state_planes([&](const BufRef& buf, size_t stride) { state_planes.push_back({buf.ptr<char>(), stride}); });
    visit_page_planes([&](const BufRef& buf, size_t stride) { page_planes.push_back({buf.ptr<char>(), stride}); });
    const int sparse = std::count_if(layers.begin(), layers.end(), [](const Layer& a) { return bool(a.sparse); });
    return SpillLayout(pages, slots, bool(mtp), std::move(page_planes), std::move(state_planes),
                       sparse, int(layers.size()) - sparse, kv8);
  }
};

}  // namespace glm5_next
