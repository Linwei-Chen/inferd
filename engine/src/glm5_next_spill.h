// GLM 权重外的运行状态。每个物理页只保存注意力的 latent 和索引器数据；快照保存各路 KDA 状态。
// "block" 和 "slot" 沿用 inferd 调度器的物理页与状态槽编号，两者生命周期不同。
#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace glm5_next {

struct SpillPlane {
  char* contents;
  size_t stride;
};

struct SpillLayout {
  // 用构造时绑定的内存平面，防止磁盘恢复误用其他模型的 K/V 格式。
  static constexpr int block_tokens = 32;
  static constexpr size_t latent_bytes = block_tokens * 512 * 2;
  static constexpr size_t latent8_bytes = block_tokens * 512;
  static constexpr size_t latent_scale_bytes = block_tokens * sizeof(float);
  static constexpr size_t index_bytes = block_tokens * 128 * 2;
  static constexpr size_t pool_bytes = block_tokens / 4 * 128 * 2;
  static constexpr size_t conv_bytes = 3 * (64 * 128 * 3) * 2;
  static constexpr size_t kda_bytes = 64 * 128 * 128 * 4;

  int blocks, slots;
  int sparse_layers, recurrent_layers;
  bool mtp, kv8;
  std::vector<SpillPlane> pages;
  std::vector<SpillPlane> state;
  std::vector<SpillPlane> draft_state;

  SpillLayout(int blocks, int slots, bool mtp, std::vector<SpillPlane> pages, std::vector<SpillPlane> state,
              int sparse_layers = 11, int recurrent_layers = 34, bool kv8 = false)
      : blocks(blocks), slots(slots), sparse_layers(sparse_layers), recurrent_layers(recurrent_layers),
        mtp(mtp), kv8(kv8), pages(std::move(pages)), state(std::move(state)) {
    const size_t planes_per_layer = kv8 ? 5 : 4;
    if (blocks <= 0 || slots <= 0 || sparse_layers < 0 || recurrent_layers < 0 ||
        this->pages.size() != size_t(sparse_layers + mtp) * planes_per_layer ||
        this->state.size() != size_t(recurrent_layers) * 2)
      throw std::runtime_error("incomplete GLM-5.3-Flash cache planes");
    const size_t page_strides[] = {kv8 ? latent8_bytes : latent_bytes, index_bytes, index_bytes, pool_bytes,
                                   latent_scale_bytes};
    const size_t state_strides[] = {conv_bytes, kda_bytes};
    for (size_t i = 0; i < this->pages.size(); ++i)
      if (!this->pages[i].contents || this->pages[i].stride != page_strides[i % planes_per_layer])
        throw std::runtime_error("invalid GLM-5.3-Flash MLA/index page layout");
    for (size_t i = 0; i < this->state.size(); ++i)
      if (!this->state[i].contents || this->state[i].stride != state_strides[i % 2])
        throw std::runtime_error("invalid GLM-5.3-Flash convolution/KDA state layout");
  }

  static constexpr size_t sparse_block_bytes(bool kv8) {
    return (kv8 ? latent8_bytes + latent_scale_bytes : latent_bytes) + 2 * index_bytes + pool_bytes;
  }
  size_t block_bytes() const { return size_t(sparse_layers + mtp) * sparse_block_bytes(kv8); }
  size_t state_bytes() const {
    size_t bytes = size_t(recurrent_layers) * (conv_bytes + kda_bytes);
    for (const auto& p : draft_state) bytes += p.stride;
    return bytes;
  }

  std::string geometry() const {
    std::string layout = kv8 ? "glm5_next v2 checksummed int8-latent bf16-index fp32-kda block " :
                               "glm5_next v1 checksummed bf16-latent-index fp32-kda block ";
    layout += std::to_string(block_bytes()) +
                         " slot " + std::to_string(state_bytes()) + " mtp " + std::to_string(mtp);
    for (const auto& p : draft_state) layout += " draft-plane " + std::to_string(p.stride);
    return layout;
  }

  template <class F> void block_regions(int block, F&& f) const {
    if (block < 0 || block >= blocks) throw std::out_of_range("invalid GLM physical block");
    for (auto& p : pages) f(p.contents + size_t(block) * p.stride, p.stride);
  }

  template <class F> void state_regions(int slot, F&& f) const {
    if (slot < 0 || slot >= slots) throw std::out_of_range("invalid GLM recurrent state slot");
    for (auto& p : state) f(p.contents + size_t(slot) * p.stride, p.stride);
    for (auto& p : draft_state) f(p.contents + size_t(slot) * p.stride, p.stride);
  }
};

}  // namespace glm5_next
