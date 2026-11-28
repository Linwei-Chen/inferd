// GLM-5.3-Flash MLX 检查点的文本路径布局。校验发生在分配模型缓冲区之前。
#pragma once

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <vector>

#include "weights.h"

namespace glm5_next {

struct Shape {
  static constexpr int hidden = 4096, vocab = 154880, layers = 45;
  static constexpr int dense_layers = 3, dense_inter = 12288, expert_inter = 2048;
  static constexpr int experts = 288, experts_per_token = 8, shared_experts = 1;
  static constexpr int streams = 4, hc_mix = (2 + streams) * streams;
  static constexpr int kda_heads = 64, kda_dim = 128, conv_width = 4;
  static constexpr int q_heads = 64, head_dim = 256, q_rank = 1536, kv_rank = 512;
  static constexpr int index_heads = 32, index_dim = 128, index_pool = 4, index_topk = 2048;
  static constexpr int dsa_layers = 11, kda_layers = layers - dsa_layers;

  bool mtp = false;

  static constexpr bool is_dsa(int layer) { return layer % 4 == 3; }

  explicit Shape(const Checkpoint& ck) {
    const auto& root = ck.config;
    const auto& t = root["text_config"];
    const auto& kda = t["linear_attn_config"];
    auto need = [](const json::Value& cfg, const char* key, int value) {
      if (cfg[key].type != json::Value::Num || cfg[key].i() != value)
        throw std::runtime_error(std::string("GLM-5.3-Flash: unsupported ") + key);
    };
    auto enabled = [](const json::Value& cfg, const char* key) {
      if (cfg[key].type != json::Value::Bool || !cfg[key].b)
        throw std::runtime_error(std::string("GLM-5.3-Flash: requires ") + key);
    };

    if (root["model_type"].s != "glm5_next" || t["model_type"].s != "glm5_next_text")
      throw std::runtime_error("expected a glm5_next MLX checkpoint with text_config");
    need(t, "hidden_size", hidden);
    need(t, "vocab_size", vocab);
    need(t, "num_hidden_layers", layers);
    need(t, "first_k_dense_replace", dense_layers);
    need(t, "intermediate_size", dense_inter);
    need(t, "moe_intermediate_size", expert_inter);
    need(t, "n_routed_experts", experts);
    need(t, "num_experts_per_tok", experts_per_token);
    need(t, "n_shared_experts", shared_experts);
    need(t, "n_group", 1);
    need(t, "topk_group", 1);
    need(t, "hc_mult", streams);
    need(t, "hc_sinkhorn_iters", 20);
    need(t, "num_attention_heads", q_heads);
    need(t, "num_key_value_heads", q_heads);
    need(t, "q_lora_rank", q_rank);
    need(t, "kv_lora_rank", kv_rank);
    need(t, "qk_nope_head_dim", head_dim);
    need(t, "qk_rope_head_dim", 0);
    need(t, "v_head_dim", head_dim);
    need(t, "index_n_heads", index_heads);
    need(t, "index_head_dim", index_dim);
    need(t, "index_kpool", index_pool);
    need(t, "index_topk", index_topk);
    need(kda, "num_heads", kda_heads);
    need(kda, "head_dim", kda_dim);
    need(kda, "short_conv_kernel_size", conv_width);
    enabled(t, "mhc");
    enabled(t, "mla_use_nope");
    enabled(t, "index_kpool_compress");
    enabled(t, "index_kpool_always_select_tail");
    enabled(t, "norm_topk_prob");
    if (t["scoring_func"].s != "sigmoid" || t["hidden_act"].s != "silu" ||
        t["topk_method"].s != "noaux_tc" || t["moe_router_dtype"].s != "float32")
      throw std::runtime_error("unsupported GLM-5.3-Flash activation or expert routing");
    for (const char* key : {"hc_eps", "rms_norm_eps", "swiglu_limit", "routed_scaling_factor"}) {
      if (t[key].type != json::Value::Num || !std::isfinite(t[key].n) || t[key].n <= 0)
        throw std::runtime_error(std::string("GLM-5.3-Flash: invalid ") + key);
    }
    if (kda["gate_lower_bound"].type != json::Value::Num || !std::isfinite(kda["gate_lower_bound"].n) ||
        kda["gate_lower_bound"].n >= 0)
      throw std::runtime_error("GLM-5.3-Flash: invalid gate_lower_bound");

    const auto& layer_types = t["layer_types"].a;
    const auto& mlp_types = t["mlp_layer_types"].a;
    const auto& indexer_types = t["indexer_types"].a;
    if (layer_types.size() != layers || mlp_types.size() != layers || indexer_types.size() != layers)
      throw std::runtime_error("GLM-5.3-Flash: incomplete layer type list");
    for (int i = 0; i < layers; ++i) {
      if (layer_types[i].s != (is_dsa(i) ? "deepseek_sparse_attention" : "linear_attention") ||
          mlp_types[i].s != (i < dense_layers ? "dense" : "sparse") ||
          (is_dsa(i) && indexer_types[i].s != "full"))
        throw std::runtime_error("GLM-5.3-Flash: unsupported layer " + std::to_string(i));
    }
    std::vector<int> recurrent, sparse;
    for (int i = 0; i < layers; ++i) (is_dsa(i) ? sparse : recurrent).push_back(i);
    auto same_ids = [](const json::Value& value, const std::vector<int>& ids) {
      return value.type == json::Value::Arr && std::equal(value.a.begin(), value.a.end(), ids.begin(), ids.end(),
          [](const json::Value& a, int b) { return a.type == json::Value::Num && a.i() == b; });
    };
    if (!same_ids(kda["kda_layers"], recurrent) || !same_ids(kda["full_attn_layers"], sparse))
      throw std::runtime_error("GLM-5.3-Flash: attention layer ids conflict with layer_types");
    const int predicted = t["num_nextn_predict_layers"].i();
    mtp = ck.has("language_model.mtp.0.eh_proj.weight");
    // 普通文本权重可以没有 MTP 张量。有任意 MTP 张量时，要求一个完整的草稿层。
    const auto head = ck.t.lower_bound("language_model.mtp.");
    if (head != ck.t.end() && head->first.starts_with("language_model.mtp.") && !mtp)
      throw std::runtime_error("GLM-5.3-Flash: incomplete MTP head");
    if (predicted < 0 || predicted > 1 || (mtp && predicted != 1))
      throw std::runtime_error("GLM-5.3-Flash: unsupported MTP depth in config");
    for (auto i = head; i != ck.t.end() && i->first.starts_with("language_model.mtp."); ++i) {
      if (!i->first.starts_with("language_model.mtp.0."))
        throw std::runtime_error("GLM-5.3-Flash: unexpected additional MTP tensors");
    }
  }
};

struct Weights {
  const Checkpoint& ck;
  const Shape shape;
  // 按 safetensors 的实际位宽计数，并核对配置的逐张量覆盖。
  std::map<int, size_t> matrices;
  size_t bytes = 0, trunk_bytes = 0;

  explicit Weights(const Checkpoint& checkpoint) : ck(checkpoint), shape(ck) {
    using G = Shape;
    linear("language_model.model.embed_tokens", {G::vocab, G::hidden});
    linear("language_model.lm_head", {G::vocab, G::hidden});
    exact("language_model.model.norm.weight", "BF16", {G::hidden});
    for (int i = 0; i < G::layers; ++i)
      layer("language_model.model.layers." + std::to_string(i), G::is_dsa(i), i < G::dense_layers, true);
    trunk_bytes = bytes;
    if (shape.mtp) {
      const std::string p = "language_model.mtp.0.";
      for (const char* name : {"enorm", "hnorm", "norm"}) exact(p + name + ".weight", "BF16", {G::hidden});
      exact(p + "eh_proj.weight", "BF16", {G::hidden, 2 * G::hidden});
      layer(p + "block", true, false, false);
    }
  }

  const TensorInfo& exact(const std::string& key, const char* dtype, const std::vector<int64_t>& dims) {
    const auto& tensor = ck.info(key);
    if (tensor.dtype != dtype || tensor.shape != dims)
      ck.reject(key, std::string("unexpected shape or dtype (wanted ") + dtype + ")");
    bytes += tensor.nbytes;
    return tensor;
  }

  void linear(const std::string& prefix, std::vector<int64_t> dims) {
    const auto& weight = ck.info(prefix + ".weight");
    const auto& quant = ck.config.has("quantization") ? ck.config["quantization"] : ck.config["quantization_config"];
    const auto& rule = quant[prefix];
    if (weight.dtype == "BF16") {
      if (rule.type == json::Value::Obj || ck.has(prefix + ".scales") || ck.has(prefix + ".biases"))
        ck.reject(prefix, "BF16 matrix conflicts with affine quantization metadata");
      exact(prefix + ".weight", "BF16", dims);
      ++matrices[16];
      return;
    }
    if (rule.type != json::Value::Null && rule.type != json::Value::Obj)
      ck.reject(prefix, "invalid affine quantization override");
    auto field = [&](const char* key) -> const json::Value& { return rule.has(key) ? rule[key] : quant[key]; };
    const int bits = field("bits").i(), group = field("group_size").i();
    const int64_t width = dims.back();
    if ((bits != 4 && bits != 8) || group != 64 || width % group || field("mode").s != "affine")
      ck.reject(prefix, "expected affine 4/8-bit with group size 64");
    dims.back() = width * bits / 32;
    exact(prefix + ".weight", "U32", dims);
    dims.back() = width / group;
    exact(prefix + ".scales", "BF16", dims);
    exact(prefix + ".biases", "BF16", dims);
    ++matrices[bits];
  }

  void layer(const std::string& p, bool dsa, bool dense, bool hc) {
    using G = Shape;
    exact(p + ".input_layernorm.weight", "BF16", {G::hidden});
    exact(p + ".post_attention_layernorm.weight", "BF16", {G::hidden});
    if (hc) {
      for (const std::string s : {".attn_hc", ".ffn_hc"}) {
        exact(p + s + ".fn", "F32", {G::hc_mix, G::streams * G::hidden});
        exact(p + s + ".base", "F32", {G::hc_mix});
        exact(p + s + ".scale", "F32", {3});
      }
    }
    const auto a = p + ".self_attn.";
    if (dsa) {
      linear(a + "q_a_proj", {G::q_rank, G::hidden});
      exact(a + "q_a_layernorm.weight", "BF16", {G::q_rank});
      linear(a + "q_b_proj", {G::q_heads * G::head_dim, G::q_rank});
      linear(a + "kv_a_proj_with_mqa", {G::kv_rank, G::hidden});
      exact(a + "kv_a_layernorm.weight", "BF16", {G::kv_rank});
      linear(a + "embed_q", {G::q_heads, G::kv_rank, G::head_dim});
      linear(a + "unembed_out", {G::q_heads, G::head_dim, G::kv_rank});
      linear(a + "o_proj", {G::hidden, G::q_heads * G::head_dim});
      linear(a + "indexer.wq_b", {G::index_heads * G::index_dim, G::q_rank});
      linear(a + "indexer.wk", {G::index_dim, G::hidden});
      linear(a + "indexer.weights_proj", {G::index_heads, G::hidden});
      exact(a + "indexer.k_norm.weight", "BF16", {G::index_dim});
      exact(a + "indexer.k_norm.bias", "BF16", {G::index_dim});
      exact(a + "indexer.index_kpool_compress_gate", "BF16", {G::index_dim, G::hidden});
      exact(a + "indexer.index_kpool_compress_ape", "BF16", {G::index_pool, G::index_dim});
    } else {
      constexpr int h = G::kda_heads * G::kda_dim;
      for (const char* proj : {"q_proj", "k_proj", "v_proj"}) linear(a + proj, {h, G::hidden});
      linear(a + "b_proj", {G::kda_heads, G::hidden});
      linear(a + "forget_gate.f_a_proj", {G::kda_dim, G::hidden});
      linear(a + "forget_gate.f_b_proj", {h, G::kda_dim});
      linear(a + "g_a_proj", {G::kda_dim, G::hidden});
      linear(a + "g_b_proj", {h, G::kda_dim});
      exact(a + "forget_gate.A_log", "F32", {G::kda_heads});
      exact(a + "forget_gate.dt_bias", "F32", {h});
      exact(a + "conv1d.weight", "BF16", {3 * h, G::conv_width, 1});
      exact(a + "o_norm.weight", "BF16", {G::kda_dim});
      linear(a + "o_proj", {G::hidden, h});
    }
    const auto f = p + ".mlp.";
    const int inter = dense ? G::dense_inter : G::expert_inter;
    const auto primary = dense ? f : f + "shared_experts.";
    linear(primary + "gate_proj", {inter, G::hidden});
    linear(primary + "up_proj", {inter, G::hidden});
    linear(primary + "down_proj", {G::hidden, inter});
    if (!dense) {
      exact(f + "gate.weight", "F32", {G::experts, G::hidden});
      exact(f + "gate.e_score_correction_bias", "F32", {G::experts});
      linear(f + "switch_mlp.gate_proj", {G::experts, inter, G::hidden});
      linear(f + "switch_mlp.up_proj", {G::experts, inter, G::hidden});
      linear(f + "switch_mlp.down_proj", {G::experts, G::hidden, inter});
    }
  }
};

}  // namespace glm5_next
