// 直接验证完整原生前向。输入是已固定的文本 token id，不经聊天模板或 HTTP 层。
// 指定 kernels/ 目录时走运行时编译，便于在正式工具链尚未安装时验证基础前向。
#include "../src/glm5_next_dflash.h"
#include <bit>
#include <filesystem>
#include <limits>
#include <sys/resource.h>

static NSString* runtime_sources(const std::string& directory) {
  if (!std::filesystem::is_directory(directory)) return nil;
  std::string combined;
  for (const char* name : {"core.metal", "moe.metal", "spec.metal", "glm5_next.metal"}) {
    combined.append(Checkpoint::slurp(directory + "/" + name));
    combined.push_back('\n');
  }
  return [NSString stringWithUTF8String:combined.c_str()];
}

static float logit(uint16_t bits) {
  return std::bit_cast<float>(uint32_t(bits) << 16);
}

static void check_logits(std::span<const uint16_t> a, std::span<const uint16_t> b, const char* label) {
  if (a.size() != b.size()) throw std::runtime_error("different logit lengths");
  float max_delta = 0;
  double squared_delta = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    float delta = std::abs(logit(a[i]) - logit(b[i]));
    if (!std::isfinite(delta)) throw std::runtime_error("non-finite logits in GLM comparison");
    max_delta = std::max(max_delta, delta);
    squared_delta += double(delta) * delta;
  }
  const double rms_delta = std::sqrt(squared_delta / a.size());
  printf("%s: %zu logits; max abs %.7g, RMS %.7g\n", label, a.size(), max_delta, rms_delta);
  if (max_delta > 0.25f || rms_delta > 0.025)
    throw std::runtime_error("GLM chunking/page sharing exceeded BF16 comparison tolerance");
}

static void probe_four_layers(Gpu& gpu, const Checkpoint& checkpoint, std::span<const int> input) {
  if (input.size() < 34 || input.size() > 64) throw std::runtime_error("the four-layer probe requires 34 to 64 tokens");
  const bool draft = checkpoint.has("language_model.mtp.0.eh_proj.weight");
  glm5_next::NativeText model(gpu, checkpoint, 3, 2, int(input.size()) * 2, 2, int(input.size()), 4, draft);
  const std::vector<int> base_pages{0, 1}, alt_pages{0, 2};
  const glm5_next::SeqWork full{0, 0, base_pages, input};
  const auto logits = model.forward(std::span(&full, 1));
  const std::vector<uint16_t> expected(logits.begin(), logits.end());
  std::vector<uint16_t> draft_hidden;
  if (draft) {
    const auto* p = model.normed_hidden.ptr<uint16_t>();
    draft_hidden.assign(p, p + (input.size() - 1) * model.H);
  }
  model.zero_slot(0);
  const glm5_next::SeqWork prefix{0, 0, std::span(base_pages).first(1), input.first(32)};
  model.forward(std::span(&prefix, 1));
  model.clone_slot(0, 1);
  const auto suffix = input.subspan(32);
  const glm5_next::SeqWork branches[] = {{0, 32, base_pages, suffix}, {1, 32, alt_pages, suffix}};
  const auto branched = model.forward(branches);
  check_logits(expected, branched.first(expected.size()), "Full prefill vs chunked");
  check_logits(branched.first(expected.size()), branched.last(expected.size()), "Shared physical prefix, independent slots");
  model.zero_slot(0);
  const glm5_next::SeqWork partial{0, 0, base_pages, input.first(33)};
  model.forward(std::span(&partial, 1));
  model.clone_slot(0, 1);
  {
    auto cb = [gpu.queue commandBuffer];
    auto blit = [cb blitCommandEncoder];
    model.clone_page(blit, 1, 2);
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted)
      throw std::runtime_error("failed to copy a partial GLM prefix page");
  }
  const auto partial_suffix = input.subspan(33);
  const glm5_next::SeqWork copied[] = {{0, 33, base_pages, partial_suffix}, {1, 33, alt_pages, partial_suffix}};
  const auto from_partial = model.forward(copied);
  check_logits(expected, from_partial.first(expected.size()), "Full prefill vs partial-page fork (original)");
  check_logits(expected, from_partial.last(expected.size()), "Full prefill vs partial-page fork (copy)");
  if (draft) {
    const auto hidden = std::span(draft_hidden);
    const auto shifted = input.subspan(1);
    const glm5_next::SeqWork whole{0, 0, base_pages, shifted};
    const auto whole_result = model.draft_forward(std::span(&whole, 1), hidden);
    const std::vector<uint16_t> reference(whole_result.begin(), whole_result.end());
    const glm5_next::SeqWork pre{0, 0, std::span(base_pages).first(1), shifted.first(32)};
    model.draft_forward(std::span(&pre, 1), hidden.first(32 * model.H));
    const glm5_next::SeqWork tail{1, 32, alt_pages, shifted.subspan(32)};
    const auto split = model.draft_forward(std::span(&tail, 1), hidden.subspan(32 * model.H));
    check_logits(reference, split, "MTP head full vs shared prefix with independent tail page");
  }
  printf("Four-layer real-weight probe only; no model-quality or performance conclusion\n");
}

static void probe_dflash(Gpu& gpu, const Checkpoint& checkpoint, const Checkpoint& draft_checkpoint) {
  constexpr int slots = 2, context = 8, block = 8, step_tokens = 32;
  glm5_next::NativeText model(gpu, checkpoint, slots, slots, step_tokens, slots, 64, 1);
  const size_t columns = model.H * glm5_next::DFlashTarget::taps.size();
  const auto capture = BufRef(gpu.alloc(step_tokens * columns * sizeof(uint16_t)));
  // 用合成隐藏态直接检查真实草稿权重、上下文写环和投票 kernel；主干的 5 个 tap 另行对拍。
  for (size_t i = 0; i < context * columns; ++i) {
    const float v = std::sin(float(i % 271) * 0.02f);
    capture.ptr<uint16_t>()[i] = std::bit_cast<uint32_t>(v) >> 16;
  }
  glm5_next::DFlashTarget target(model, draft_checkpoint, capture, slots * block);
  glm5_next::DFlash drafter(gpu, target, draft_checkpoint);

  std::vector<glm5_next::DFlash::CtxRow> ctx;
  std::vector<glm5_next::DFlash::BlockSeq> work;
  auto cb = [gpu.queue commandBuffer];
  auto blit = [cb blitCommandEncoder];
  for (int lane = 0; lane < slots; ++lane) {
    drafter.encode_zero_slot(blit, lane);
    for (int row = 0; row < context; ++row) ctx.push_back({row, row, lane});
    std::fill_n(target.tok.ptr<int>() + lane * block, block, -1);
    work.push_back({lane, context, 670, lane * block});
  }
  [blit endEncoding];
  Enc enc(gpu, cb);
  drafter.encode_context(enc, ctx);
  drafter.encode_block(enc, work, block);
  model.wait_for_step(enc, cb);
  const int* tokens = target.tok.ptr<int>();
  for (int row = 1; row < block; ++row) {
    if (tokens[row] < 0 || tokens[row] >= target.cfg.vocab || tokens[row] != tokens[block + row])
      throw std::runtime_error("DFlash2 did not produce identical valid candidates for identical slots");
  }
  printf("GLM DFlash2: two slots gave the same %d valid draft tokens with real draft weights and synthetic taps\n", block - 1);
}

static std::span<const uint16_t> stream_layers(glm5_next::NativeText& model, const Checkpoint& checkpoint,
                                               std::span<const int> input, int count) {
  std::vector<int> pages((input.size() + 31) / 32);
  for (int i = 0; i < int(pages.size()); ++i) pages[i] = i;
  const glm5_next::SeqWork work{0, 0, pages, input};
  const auto shape = model.plan(std::span(&work, 1));
  auto run = [&](auto encode) {
    auto cb = [model.g.queue commandBuffer];
    Enc enc(model.g, cb);
    encode(enc);
    model.wait_for_step(enc, cb);
  };
  run([&](Enc& enc) { model.begin_trunk(enc, shape.tokens); });
  for (int i = 0; i < count; ++i) {
    @autoreleasepool {
      glm5_next::Layer layer(model.g, checkpoint, "language_model.model.layers." + std::to_string(i), i,
                            model.pages, model.slots, model.kv8);
      if (auto* r = layer.recurrent.get()) {
        memset(r->history.ptr<char>(), 0, glm5_next::SpillLayout::conv_bytes);
        memset(r->state.ptr<char>(), 0, glm5_next::SpillLayout::kda_bytes);
      }
      run([&](Enc& enc) { model.encode_layer(enc, layer, shape); });
    }
    if ((i + 1) % 5 == 0 || i + 1 == count) {
      printf("Streamed %d/%d layers; live Metal buffers %.3f GiB\n", i + 1, count,
             model.g.dev.currentAllocatedSize / 1073741824.0);
      fflush(stdout);
    }
  }
  run([&](Enc& enc) { model.finish_trunk(enc, shape); });
  return {model.lm_logits.ptr<uint16_t>(), glm5_next::Shape::vocab};
}

int main(int argc, char** argv) {
  const bool compile_only = argc == 3 && std::string(argv[1]) == "--compile-only";
  const bool probe_only = argc == 5 && std::string(argv[1]) == "--probe-four-layers";
  const bool draft_only = argc == 5 && std::string(argv[1]) == "--probe-dflash";
  const bool stream_only = argc == 5 && std::string(argv[1]) == "--stream-layers";
  if (!compile_only && !probe_only && !draft_only && !stream_only && argc != 4) {
    fprintf(stderr, "usage: glm5_next_forward <model_dir> <core.metallib or kernels_dir> <token_ids.json>\n");
    fprintf(stderr, "       glm5_next_forward --compile-only <core.metallib or kernels_dir>\n");
    fprintf(stderr, "       glm5_next_forward --probe-four-layers <model_dir> <kernels_dir> <token_ids.json>\n");
    fprintf(stderr, "       glm5_next_forward --probe-dflash <model_dir> <kernels_dir> <draft_dir>\n");
    fprintf(stderr, "       glm5_next_forward --stream-layers <model_dir> <library> <token_ids.json>\n");
    return 2;
  }
  @autoreleasepool {
    try {
      const int shift = probe_only || draft_only || stream_only ? 1 : 0;
      const std::string library = argv[2 + shift];
      if (stream_only) {
        setenv("RESIDENCY", "0", 1);
        if (setiopolicy_np(IOPOL_TYPE_DISK, IOPOL_SCOPE_PROCESS, IOPOL_PASSIVE) != 0)
          throw std::runtime_error("could not set passive disk I/O priority for the streaming probe");
      }
      Gpu gpu(library, runtime_sources(library));
      printf("Metal device %s; library ready\n", gpu.dev.name.UTF8String);
      if (compile_only) return 0;

      setenv("INFERD_NOCACHE", "1", 0);
      const Checkpoint checkpoint(argv[1 + shift]);
      if (draft_only) {
        probe_dflash(gpu, checkpoint, Checkpoint(argv[4]));
        return 0;
      }
      auto json_ids = json::parse(Checkpoint::slurp(argv[3 + shift]));
      if (json_ids.type != json::Value::Arr || json_ids.a.empty() || json_ids.a.size() > 32768)
        throw std::runtime_error("token_ids.json must contain 1 to 32768 input token ids");
      std::vector<int> input;
      for (auto& v : json_ids.a) {
        if (v.type != json::Value::Num || v.i() < 0 || v.i() >= glm5_next::Shape::vocab)
          throw std::runtime_error("invalid token id in JSON");
        input.push_back(v.i());
      }
      if (probe_only) {
        probe_four_layers(gpu, checkpoint, input);
        return 0;
      }
      const int pages = (int(input.size()) + 31) / 32;
      if (stream_only && input.size() > 4096) throw std::runtime_error("the layer-by-layer probe is limited to 4096 tokens");
      if (!stream_only && (!getenv("RESIDENCY") || atoi(getenv("RESIDENCY")))) gpu.begin_weight_residency();
      const bool kv8 = getenv("KV8") && atoi(getenv("KV8"));
      glm5_next::NativeText model(gpu, checkpoint, pages, 1, stream_only ? int(input.size()) : 16, 1,
                                int(std::max<size_t>(input.size(), 32)), stream_only ? 0 : glm5_next::Shape::layers,
                                false, 0, kv8);
      gpu.finish_weight_residency();
      std::vector<int> list(pages);
      for (int i = 0; i < pages; ++i) list[i] = i;
      std::span<const uint16_t> logits;
      if (stream_only) {
        logits = stream_layers(model, checkpoint, input, glm5_next::Shape::layers);
      } else {
        for (size_t from = 0; from < input.size(); from += 16) {
          size_t n = std::min<size_t>(16, input.size() - from);
          glm5_next::SeqWork work{0, int(from), std::span(list).first((from + n + 31) / 32),
                                 std::span(input).subspan(from, n)};
          logits = model.forward(std::span(&work, 1));
        }
      }
      int best = -1;
      float score = -std::numeric_limits<float>::infinity();
      for (int i = 0; i < glm5_next::Shape::vocab; ++i) {
        const float v = logit(logits[i]);
        if (!std::isfinite(v)) throw std::runtime_error("GLM generated non-finite logits");
        if (v > score) best = i, score = v;
      }
      printf("prompt %zu tokens; greedy token %d (logit %.6g)\n", input.size(), best, score);
      if (Enc::prof) {
        std::vector<std::pair<double, std::string>> costs;
        for (const auto& [kernel, ms] : *Enc::prof) costs.emplace_back(ms, kernel);
        std::sort(costs.rbegin(), costs.rend());
        for (const auto& [ms, kernel] : costs) printf("isolated GPU ms: %9.3f  %s\n", ms, kernel.c_str());
      }
      if (const auto* out_path = getenv("GLM_LOGITS_OUT"); out_path && *out_path) {
        std::ofstream output(out_path, std::ios::binary);
        output.write(reinterpret_cast<const char*>(logits.data()), logits.size_bytes());
        if (!output) throw std::runtime_error("cannot write GLM BF16 logits");
      }
    } catch (const std::exception& e) {
      fprintf(stderr, "GLM forward: %s\n", e.what());
      return 1;
    }
  }
}
