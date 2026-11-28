// GLM 原生文本引擎在通用分页调度器中的接口。
#pragma once

#include "glm5_next_dflash.h"
#include "scheduler.h"

namespace glm5_next {

struct ScheduledText : NativeText {
  using GlmStep = void;
  using Work = SeqWork;
  static constexpr struct Config { int vocab, hidden; } cfg{Shape::vocab, Shape::hidden};
  const int n_blocks, n_slots, max_blocks;
  const BufRef& logits;
  std::unique_ptr<DFlashTarget> draft_target;
  std::unique_ptr<DFlash> dflash;
  BufRef mtp_tail;

  ScheduledText(Gpu& g, const Checkpoint& ck, int blocks, int slots, int rows, int streams, int context,
                const Checkpoint* draft = nullptr, bool native_mtp = false, int layers = Shape::layers, bool kv8 = false)
      : NativeText(g, ck, blocks, slots + ((draft || native_mtp) ? streams : 0), rows, streams, context, layers,
                   native_mtp, draft ? streams * kMaxBlock : native_mtp ? streams * 2 : 0, kv8),
        n_blocks(blocks), n_slots(slots), max_blocks((context + KV_BLOCK - 1) / KV_BLOCK + 1), logits(lm_logits) {
    if (mtp) mtp_tail = g.alloc(size_t(n_slots) * H * sizeof(uint16_t));
    if (draft) {
#ifdef INFERD_TEST_GLM_LAYERS
      if (layers < Shape::layers) {
        constexpr std::array<int, 5> test_taps{0, 1, 2, 3, 4};
        enable_hidden_capture(test_taps);
      } else
#endif
      enable_hidden_capture(DFlashTarget::taps);
      draft_target = std::make_unique<DFlashTarget>(*this, *draft, hidden_capture, streams * kMaxBlock);
      dflash = std::make_unique<DFlash>(g, *draft_target, *draft);
    }
  }

  bool speculates() const { return bool(dflash) || bool(mtp); }
  int speculation_width() const { return dflash ? dflash->block : mtp ? 2 : 1; }
  static constexpr size_t tail_stride() { return H * sizeof(uint16_t); }

  void encode_copy_slot(id<MTLBlitCommandEncoder> blit, int src, int dst) const {
    if (src == dst) return;
    NativeText::encode_copy_slot(blit, src, dst);
    if (dflash) dflash->encode_copy_slot(blit, src, dst);
    if (mtp)
      [blit copyFromBuffer:mtp_tail.buf sourceOffset:size_t(src) * tail_stride()
                   toBuffer:mtp_tail.buf destinationOffset:size_t(dst) * tail_stride() size:tail_stride()];
  }

  void encode_zero_slot(id<MTLBlitCommandEncoder> blit, int slot) const {
    NativeText::encode_zero_slot(blit, slot);
    if (dflash) dflash->encode_zero_slot(blit, slot);
    if (mtp) [blit fillBuffer:mtp_tail.buf range:NSMakeRange(size_t(slot) * tail_stride(), tail_stride()) value:0];
  }

  void save_verify_state(id<MTLBlitCommandEncoder> blit, int slot, int row) {
    NativeText::encode_copy_slot(blit, slot, n_slots + row);
  }

  void restore_verify_state(id<MTLBlitCommandEncoder> blit, int slot, int row) {
    NativeText::encode_copy_slot(blit, n_slots + row, slot);
  }

  void propose(Enc& enc, std::span<const Work> batch) {
    if (!dflash) return;
    std::vector<DFlash::BlockSeq> work;
    for (const auto& w : batch)
      if (w.verify) {
        const int offset = int(work.size()) * kMaxBlock;
        work.push_back({w.slot, w.position, w.tokens.front(), offset, false, int(w.tokens.size()), int(w.tokens.size())});
      }
    dflash->encode_block(enc, work);
  }

  void read_proposals(std::span<Work> batch, std::span<std::array<int, kMaxBlock>> storage) {
    if (mtp) {
      std::vector<Work> input;
      std::vector<uint16_t> hidden;
      for (const auto& w : batch) {
        if (!w.verify) continue;
        const int used = (w.position + KV_BLOCK) / KV_BLOCK;
        input.push_back({w.slot, w.position, w.pages.first(used), w.tokens.first(1)});
        const auto* tail = mtp_tail.ptr<uint16_t>() + size_t(w.slot) * H;
        hidden.insert(hidden.end(), tail, tail + H);
      }
      const auto scores = draft_forward(input, hidden, 1);
      int row = 0;
      for (size_t j = 0; j < batch.size(); ++j) {
        auto& w = batch[j];
        if (!w.verify) continue;
        const auto* score = scores.data() + size_t(row++) * V;
        int best = 0;
        for (int t = 1; t < int(V); ++t)
          if (bf16_to_f(score[t]) > bf16_to_f(score[best])) best = t;
        storage[j][1] = best;
      }
      return;
    }
    int i = 0;
    for (size_t j = 0; j < batch.size(); ++j) {
      auto& w = batch[j];
      if (!w.verify) continue;
      const int* chosen = draft_target->tok.ptr<int>() + i++ * kMaxBlock;
      auto& tokens = storage[j];
      tokens[0] = w.tokens.front();
      for (size_t k = 1; k < w.tokens.size(); ++k) {
        if (chosen[k] < 0 || chosen[k] >= cfg.vocab) throw std::runtime_error("invalid GLM draft token");
        tokens[k] = chosen[k];
      }
      w.tokens = std::span(tokens).first(w.tokens.size());
    }
  }

  void commit_mtp(std::span<const Work> batch, std::span<const int> committed) {
    if (!mtp) return;
    std::vector<Work> input;
    std::vector<uint16_t> hidden;
    const auto* trunk = normed_hidden.ptr<uint16_t>();
    size_t base = 0;
    for (size_t j = 0; j < batch.size(); ++j) {
      const auto& w = batch[j];
      const int n = committed[j];
      auto* tail = mtp_tail.ptr<uint16_t>() + size_t(w.slot) * H;
      // 第 q 个 token 用主干 q-1 的隐藏态。物理页按 q 入位，让已发布的前缀页保持只读。
      // 验证前已计算该路的第一行草稿缓存。冷启动的第零行没有前一个主干隐藏态。
      const int skip = w.position == 0 || w.verify ? 1 : 0;
      if (n > skip) {
        const int pages = (w.position + n + KV_BLOCK - 1) / KV_BLOCK;
        input.push_back({w.slot, w.position + skip, w.pages.first(pages), w.tokens.subspan(skip, n - skip)});
        if (size_t(skip) < w.image_rows.size()) {
          input.back().image_rows = w.image_rows.subspan(skip, std::min<size_t>(n - skip, w.image_rows.size() - skip));
          input.back().image_embeddings = w.image_embeddings;
        }
        if (!skip) hidden.insert(hidden.end(), tail, tail + H);
        hidden.insert(hidden.end(), trunk + base * H, trunk + (base + n - 1) * H);
      }
      memcpy(tail, trunk + (base + n - 1) * H, tail_stride());
      base += w.tokens.size();
    }
    if (!input.empty()) draft_forward(input, hidden, 1, false);
  }

  void encode_committed_draft_state(Enc& enc, std::span<const Work> batch, std::span<const int> committed) {
    if (!dflash) return;
    std::vector<DFlash::CtxRow> rows;
    int base = 0;
    for (size_t j = 0; j < batch.size(); ++j) {
      const auto& w = batch[j];
      for (int i = std::max(0, committed[j] - dflash->window); i < committed[j]; ++i)
        rows.push_back({base + i, w.position + i, w.slot});
      base += w.tokens.size();
    }
    dflash->encode_context(enc, rows);
  }

  SpillLayout spill_layout() const {
    auto layout = NativeText::spill_layout();
    if (dflash) {
      const size_t stride = dflash->slot_ring_bytes();
      for (size_t i = 0; i < dflash->kr.size(); ++i) {
        layout.draft_state.push_back({dflash->kr[i].ptr<char>(), stride});
        layout.draft_state.push_back({dflash->vr[i].ptr<char>(), stride});
      }
    }
    if (mtp) layout.draft_state.push_back({mtp_tail.ptr<char>(), tail_stride()});
    return layout;
  }

  static constexpr size_t page_size(bool mtp, bool kv8) {
    static_assert(KV_BLOCK == SpillLayout::block_tokens);
    return (Shape::dsa_layers + mtp) * SpillLayout::sparse_block_bytes(kv8);
  }
  size_t kv_block_bytes() const {
    const auto count = std::count_if(layers.begin(), layers.end(), [](const Layer& layer) { return bool(layer.sparse); });
    return (count + bool(mtp)) * SpillLayout::sparse_block_bytes(kv8);
  }
};

using DiskTier = SpillTierFor<SpillLayout>;
using Scheduler = SchedulerFor<ScheduledText, DiskTier, Drafter, Mtp>;

}  // namespace glm5_next
