#!/bin/zsh
# Build the kernels and tools on the machine's own macOS. Needs Xcode's Metal toolchain (the kernels are Metal 4).
# Do NOT lower the kernels' target (-mmacosx-version-min / MACOSX_DEPLOYMENT_TARGET): a macOS 26 target compiled MLX's
# NAX matmuls into kernels that give WRONG logits on macOS 27 at >= 256 rows (2026-11-03, reverted the same day).
set -e
cd "$(dirname $0)"
# The Metal compiler comes with Xcode, not with the Command Line Tools. When the active developer directory has none
# (xcode-select -p = /Library/Developer/CommandLineTools on a stock setup), use an installed Xcode for this build.
metal_ok() { xcrun metal --version >/dev/null 2>&1 }
if ! metal_ok; then
  active=$(xcode-select -p 2>/dev/null) || active="the active developer directory"
  xcode= good= cands=(/Applications/Xcode.app(N) /Applications/Xcode*.app(N))
  for a in ${(u)cands}; do
    [[ -d $a/Contents/Developer ]] || continue
    xcode=${xcode:-$a}
    DEVELOPER_DIR=$a/Contents/Developer metal_ok && { good=$a; break }
  done
  if [[ -n $good ]]; then
    export DEVELOPER_DIR=$good/Contents/Developer
    print -r -- "build.sh: no Metal compiler in $active; using $good for this build (to make it permanent: sudo xcode-select -s $good/Contents/Developer)"
  elif [[ -n $xcode ]]; then
    print -u2 -r -- "build.sh: no Metal compiler in $active, and $xcode has no Metal toolchain. Install it once (about
690 MB), then run ./build.sh again:
  DEVELOPER_DIR=$xcode/Contents/Developer xcodebuild -downloadComponent MetalToolchain"
    exit 1
  else
    print -u2 -r -- "build.sh: no Metal compiler in $active. The kernels need Xcode (App Store or developer.apple.com),
not just the Command Line Tools. Install Xcode, then its Metal toolchain once (about 690 MB), and run ./build.sh again:
  sudo xcode-select -s /Applications/Xcode.app/Contents/Developer && xcodebuild -downloadComponent MetalToolchain"
    exit 1
  fi
fi
mkdir -p build
xcrun metal -std=metal4.0 -O3 -c kernels/core.metal -o build/core.air
xcrun metal -std=metal4.0 -O3 -I third_party/mlx -c kernels/mlx_qmm.metal -o build/mlx_qmm.air
xcrun metal -std=metal4.0 -O3 -I third_party/mlx -c kernels/qmm_splitk.metal -o build/qmm_splitk.air
xcrun metal -std=metal4.0 -O3 -I third_party/mlx -c kernels/mlx_qmm_sg.metal -o build/mlx_qmm_sg.air
xcrun metal -std=metal4.0 -O3 -c kernels/spec.metal -o build/spec.air
xcrun metal -std=metal4.0 -O3 -I third_party/mlx -c kernels/mlx_attn.metal -o build/mlx_attn.air
xcrun metal -std=metal4.0 -O3 -I third_party/mlx -c kernels/attn_paged.metal -o build/attn_paged.air
xcrun metal -std=metal4.0 -O3 -I third_party/mlx -c kernels/mlx_gemm.metal -o build/mlx_gemm.air
xcrun metal -std=metal4.0 -O3 -I third_party/mlx -c kernels/mlx_gemm_splitk.metal -o build/mlx_gemm_splitk.air
xcrun metal -std=metal4.0 -O3 -c kernels/w4a8.metal -o build/w4a8.air
xcrun metal -std=metal4.0 -O3 -c kernels/lane.metal -o build/lane.air
xcrun metal -std=metal4.0 -O3 -c kernels/ane.metal -o build/ane.air
xcrun metal -std=metal4.0 -O3 -c kernels/attn_mpp.metal -o build/attn_mpp.air
xcrun metal -std=metal4.0 -O3 -c kernels/qmst.metal -o build/qmst.air
xcrun metal -std=metal4.0 -O3 -c kernels/moe.metal -o build/moe.air
xcrun metal -std=metal4.0 -O3 -c kernels/qwen4.metal -o build/qwen4.air
xcrun metal -std=metal4.0 -O3 -c kernels/qmvb.metal -o build/qmvb.air
xcrun metal -std=metal4.0 -O3 -I third_party/mlx -c kernels/mlx_gather.metal -o build/mlx_gather.air
xcrun metal -std=metal4.0 -O3 -I third_party/mlx -c kernels/fnp_gather.metal -o build/fnp_gather.air
xcrun metal -std=metal4.0 -O3 -c kernels/tree.metal -o build/tree.air
xcrun metal -std=metal4.0 -O3 -c kernels/pf8.metal -o build/pf8.air
xcrun metal -std=metal4.0 -O3 -I third_party/mlx -c kernels/qa8.metal -o build/qa8.air
xcrun metal -std=metal4.0 -O3 -c kernels/glm5_next.metal -o build/glm5_next.air
xcrun metal -std=metal4.0 -fno-fast-math -O3 -c kernels/glm5_next_nax.metal -o build/glm5_next_nax.air
xcrun metallib build/tree.air build/qmvb.air build/qwen4.air build/mlx_gather.air build/moe.air build/w4a8.air build/lane.air build/ane.air build/attn_mpp.air build/qmst.air build/core.air build/mlx_qmm.air build/mlx_qmm_sg.air build/qmm_splitk.air build/spec.air build/mlx_attn.air build/attn_paged.air build/mlx_gemm.air build/mlx_gemm_splitk.air build/fnp_gather.air build/pf8.air build/qa8.air build/glm5_next.air build/glm5_next_nax.air -o build/core.metallib
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit -framework IOSurface tools/decode_test.mm -o build/decode_test
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit -framework IOSurface tools/server.mm -o build/inferd
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit -framework IOSurface tools/spec_test.mm -o build/spec_test
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit -framework IOSurface tools/moe_bench.mm -o build/moe_bench  # MoE launch timing (35B-A3B shapes)
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit -framework IOSurface tools/gqmm_test.mm -o build/gqmm_test  # sorted-MoE chain per op (moe_sort, moe_gather, gathered qmm)
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit -framework IOSurface tools/kv_check.mm -o build/kv_check
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit -framework IOSurface tools/qsa_bench.mm -o build/qsa_bench
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit -framework IOSurface tools/fn_gemm.mm -o build/decode_test_fngemm
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit -framework IOSurface tools/qsa_stats.mm -o build/decode_test_qsastats
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit -framework IOSurface tools/qa8_dbg.mm -o build/qa8_dbg  # QA8 kernel vs CPU
clang++ -std=c++20 -O2 tools/tree_sim.cc -o build/tree_sim
clang++ -std=c++20 -O2 tools/grammar_test.cc -o build/grammar_test  # host-only: src/grammar.h (structured output)
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit -framework IOSurface tools/spec_sample_test.mm -o build/spec_sample_test  # GPU, no model: speculative sampler vs src/sampling.h
# Host-only tests (Codex review 2026-11-02, S07/S08): strict JSON reader, safetensors header validation, SSD tier.
# weights_test also runs every loader family on malformed-but-self-consistent checkpoints (2026-11-03, R01; it needs
# build/core.metallib, built above) and spill_test failed writes (R05). Under ASan/UBSan: see each test's header.
clang++ -std=c++20 -O2 -Isrc tools/json_test.cc -o build/json_test
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit -framework IOSurface tools/weights_test.mm -o build/weights_test
clang++ -std=c++20 -O2 -Isrc tools/spill_test.cc -o build/spill_test
# GLM-5.3-Flash 的检查点和独立模型算子对照，不需要加载权重。
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit tools/glm5_next_check.mm -o build/glm5_next_check
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation tools/glm5_next_ops.mm -o build/glm5_next_ops
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit tools/glm5_next_forward.mm -o build/glm5_next_forward
