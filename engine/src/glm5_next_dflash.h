// GLM-5.3-Flash 使用 DFlash2 的原生草稿器；校验提交仍由主模型负责。
#pragma once

#include "dflash.h"
#include "glm5_next.h"

namespace glm5_next {

struct DFlashTarget {
  static constexpr std::array<int, 5> taps{5, 14, 24, 33, 42};
  struct { int vocab = Shape::vocab, experts = Shape::experts; } cfg;
  Gpu& g;
  const QLinear& embed;
  const QLinear& lm_head;
  int n_slots, max_tokens, max_seqs, spec_rows;
  float eps;
  BufRef hcap, logits, tok;

  DFlashTarget(NativeText& target, const Checkpoint& draft, BufRef capture, int verify_rows)
      : g(target.g), embed(target.embed), lm_head(target.head), n_slots(target.slots), max_tokens(target.max_tokens),
        max_seqs(target.max_sequences), spec_rows(verify_rows), eps(draft.config["rms_norm_eps"].n), hcap(capture) {
    const auto& config = draft.config;
    const auto& spec = config["dflash_config"];
    const auto& layers = spec["target_layer_ids"].a;
    const auto& mask = spec["mask_token_id"];
    if (target.mtp || !capture.buf || config["hidden_size"].i() != Shape::hidden ||
        config["vocab_size"].i() != Shape::vocab || config["num_hidden_layers"].i() != 5 ||
        config["num_attention_heads"].i() != 32 || config["num_key_value_heads"].i() != 8 ||
        config["head_dim"].i() != 128 || config["sliding_window"].i() != 2048 ||
        spec["block_size"].i() != 8 || spec["conv_group_size"].i() != 16 ||
        mask.i() != 154856 || layers.size() != taps.size() ||
        !std::equal(taps.begin(), taps.end(), layers.begin(), [](int a, const json::Value& b) { return a == b.i(); }) ||
        !(eps > 0) || verify_rows < 8 || verify_rows > max_seqs * kMaxBlock)
      throw std::invalid_argument("GLM: incompatible DFlash2 checkpoint or verify geometry");
    const size_t bytes_needed = size_t(max_tokens) * taps.size() * Shape::hidden * sizeof(uint16_t);
    if (capture.off > capture.buf.length || capture.buf.length - capture.off < bytes_needed)
      throw std::invalid_argument("GLM: DFlash2 capture buffer is too small");
    logits = g.alloc(size_t(verify_rows) * cfg.vocab * sizeof(uint16_t));
    tok = g.alloc(size_t(verify_rows) * sizeof(int));
  }

  void gemm(Enc& e, const BufRef& in, const QLinear& weight, const BufRef& out, int T, int mode) {
    if (mode != 0) throw std::logic_error("GLM DFlash target expects plain matrix products");
    NativeText::matmul(e, weight, in, out, T);
  }

  void rmsnorm(Enc& e, const BufRef& in, const BufRef& weight, const BufRef& out, int T,
               int width, int in_stride, int out_stride) {
    e.k("rmsnorm").buf(0, in).buf(1, weight).buf(2, out).args(3, NormDims{width, in_stride, out_stride, eps});
    e.groups(S3(T), S3(std::min(1024, (width + 31) / 32 * 32)));
  }
};

using DFlash = DrafterFor<DFlashTarget>;

}  // namespace glm5_next
