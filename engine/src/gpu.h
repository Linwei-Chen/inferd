// Thin Metal wrapper: device, queue, pipeline cache, and dispatch helpers.
#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <IOKit/IOKitLib.h>
#include <cstdio>
#include <map>
#include <unordered_map>
#include <string>
#include <chrono>
#include <stdexcept>
#include <vector>

struct Gpu {
  id<MTLDevice> dev;
  id<MTLCommandQueue> queue;
  id<MTLLibrary> lib;
  std::map<std::string, id<MTLComputePipelineState>> psos;
  id<MTLResidencySet> resident = nil;  // every buffer, attached to the queue (RESIDENCY=1; default none)
  std::vector<id<MTLResidencySet>> weight_residency;
  size_t weight_group_bytes = 0;
  bool loading_resident_weights = false;
  std::chrono::steady_clock::time_point next_weight_refresh;
  int cores = 80;  // GPU cores (IORegistry AGXAccelerator "gpu-core-count"); M6 12, M5 Pro 20, M5 Ultra 80
  // GPU neural accelerators (Apple10 family: M5 and later). Without them (M4 Pro, 2026-11-01) MLX's NAX kernels we
  // vendor (mlx_qmm, mlx_attn) compute wrong results at prefill sizes, so callers route around them. NAX_GPU=0/1
  // overrides the detection.
  bool nax = true;

  explicit Gpu(const std::string& metallib, NSString* runtime_source = nil) {
    dev = MTLCreateSystemDefaultDevice();
    io_service_t svc = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AGXAccelerator"));
    if (svc) {
      CFTypeRef v = IORegistryEntryCreateCFProperty(svc, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
      if (v) { CFNumberGetValue((CFNumberRef)v, kCFNumberIntType, &cores); CFRelease(v); }
      IOObjectRelease(svc);
    }
    nax = getenv("NAX_GPU") ? atoi(getenv("NAX_GPU")) != 0 : [dev supportsFamily:MTLGPUFamilyApple10];
    queue = [dev newCommandQueue];
    NSError* err = nil;
    // Without a residency set each command buffer makes every buffer it binds resident on submission: at 16
    // sequences x 5-row speculative blocks that cost 81 ms per cycle before the GPU started (2026-10-30).
    // On by default with the Neural Engine split (ANE_UNITS): its per-layer hand-offs leave the GPU idle between
    // command buffers, and on the 32 GB M6 macOS then unwired the weights between layers (wired 8-15 GiB of ~23).
    const char* rs = getenv("RESIDENCY");
    const char* au = getenv("ANE_UNITS");
    // Also on by default without neural accelerators: on the M3 Ultra (2026-11-01) a 140 GiB KV pool without it made
    // every server step pay for the pool (4k follow-up 2.8 tok/s; 100 with the set; 77 with a 64 GiB pool and no set).
    if (rs ? atoi(rs) : (au && atoi(au) > 0) || !nax) {  // otherwise opt-in on M5: no gain (16 x 6k spec, 2026-10-30)
      MTLResidencySetDescriptor* d = [MTLResidencySetDescriptor new];
      resident = [dev newResidencySetWithDescriptor:d error:&err];
      if (resident) { [resident requestResidency]; [queue addResidencySet:resident]; }
    }
    if (runtime_source) {
      MTLCompileOptions* options = [MTLCompileOptions new];
      options.languageVersion = MTLLanguageVersion4_0;
      options.mathMode = MTLMathModeSafe;
      lib = [dev newLibraryWithSource:runtime_source options:options error:&err];
    } else {
      lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:metallib.c_str()]] error:&err];
    }
    if (!lib) { fprintf(stderr, "Metal library %s: %s\n", metallib.c_str(), err.localizedDescription.UTF8String); exit(1); }
  }

  // Pipeline creations so far and the time spent in them (the warm-up reports these; PSO_LOG=1 logs each one).
  int pso_created = 0;
  double pso_ms = 0;
  static inline bool pso_log = getenv("PSO_LOG") && atoi(getenv("PSO_LOG"));
  void pso_note(const std::string& key, std::chrono::steady_clock::time_point t0) {
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    pso_created++;
    pso_ms += ms;
    if (pso_log) fprintf(stderr, "pso %s %.1f ms\n", key.c_str(), ms);
  }

  // MLX's vendored NAX kernels (NAXTile / tile_matmad_nax: quantized_nax.h, steel_attention_nax.h, gemm_nax.h,
  // fp_quantized_nax.h, and our attn_paged_nax built on them) compute wrong results on GPUs without neural accelerators
  // (M1-M4; the 35B-A3B's sorted MoE and 2..8-row attention, results/m4-35b-moe-fix-2026-11-21). Every route checks
  // g.nax; this is the backstop: such a pipeline is refused on a no-NAX GPU instead of returning garbage silently.
  // NAX_ON_NONAX=1 allows it (experiments). Our own matmul2d kernels (attn_mpp, attn_shared, w4a8, ...) are not listed.
  static bool mlx_nax_kernel(const std::string& n) {
    static const char* pre[] = {"mlx_qmm_b", "qmm_splitk_b", "mlx_gemm_", "mlx_attn_", "attn_paged_nax", "mlx_gqmm_b"};
    for (const char* p : pre)
      if (n.rfind(p, 0) == 0) return true;
    return n.find("_qmm_t_nax") != std::string::npos || n.find("_qmm_n_nax") != std::string::npos ||
           n.find("_gather_qmm_rhs_nax") != std::string::npos;
  }
  void nax_check(const std::string& name) {
    static const bool allow = getenv("NAX_ON_NONAX") && atoi(getenv("NAX_ON_NONAX"));
    if (!nax && !allow && mlx_nax_kernel(name)) {
      fprintf(stderr, "kernel %s is MLX-NAX code and computes wrong results on this GPU (no neural accelerators); "
                      "the route that picked it lacks a g.nax guard (NAX_ON_NONAX=1 overrides)\n", name.c_str());
      exit(1);
    }
  }

  id<MTLComputePipelineState> pso(const std::string& name) {
    auto it = psos.find(name);
    if (it != psos.end()) return it->second;
    nax_check(name);
    const auto t0 = std::chrono::steady_clock::now();
    NSError* err = nil;
    id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
    if (!f) { fprintf(stderr, "no kernel %s\n", name.c_str()); exit(1); }
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&err];
    if (!p) { fprintf(stderr, "pso %s: %s\n", name.c_str(), err.localizedDescription.UTF8String); exit(1); }
    psos[name] = p;
    pso_note(name, t0);
    return p;
  }

  // Pipeline for a kernel specialised by boolean function constants {index, value}.
  id<MTLComputePipelineState> pso_fc(const std::string& name, const std::vector<std::pair<int, bool>>& fcs) {
    std::string key = name;
    for (auto& [i, v] : fcs) key += "_" + std::to_string(i) + (v ? "t" : "f");
    auto it = psos.find(key);
    if (it != psos.end()) return it->second;
    nax_check(name);
    const auto t0 = std::chrono::steady_clock::now();
    MTLFunctionConstantValues* cv = [MTLFunctionConstantValues new];
    for (auto& [i, v] : fcs) {
      bool b = v;
      [cv setConstantValue:&b type:MTLDataTypeBool atIndex:i];
    }
    NSError* err = nil;
    id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()] constantValues:cv error:&err];
    if (!f) { fprintf(stderr, "kernel %s: %s\n", name.c_str(), err.localizedDescription.UTF8String); exit(1); }
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&err];
    if (!p) { fprintf(stderr, "pso %s: %s\n", name.c_str(), err.localizedDescription.UTF8String); exit(1); }
    psos[key] = p;
    pso_names[(__bridge void*)p] = name;  // PROF_KERNELS names specialised dispatches by their kernel
    pso_note(key, t0);
    return p;
  }
  std::unordered_map<void*, std::string> pso_names;

  id<MTLBuffer> alloc(size_t bytes) {
    id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(bytes, 16) options:MTLResourceStorageModeShared];
    if (!b) { fprintf(stderr, "alloc %zu bytes failed\n", bytes); exit(1); }
    if (getenv("ALLOC_LOG") && bytes >= (1ull << 30)) fprintf(stderr, "alloc %.2f GiB\n", bytes / 1073741824.0);
    if (getenv("ALLOC_LOG_MIB") && bytes >= (size_t)atof(getenv("ALLOC_LOG_MIB")) * (1 << 20))
      fprintf(stderr, "alloc %.1f MiB (total %.2f GiB)\n", bytes / 1048576.0, dev.currentAllocatedSize / 1073741824.0);
    if (resident) { [resident addAllocation:b]; [resident commit]; }
    return b;
  }

  void begin_weight_residency() {
    if (resident) {
      [queue removeResidencySet:resident];
      [resident endResidency];
      resident = nil;
    }
    loading_resident_weights = true;
    next_weight_refresh = std::chrono::steady_clock::now();
  }

  id<MTLBuffer> alloc_weight(size_t bytes) {
    id<MTLBuffer> buffer = alloc(bytes);
    if (!loading_resident_weights) return buffer;
    // 保持每组可独立驻留，并在长时间的 CPU 读盘期间续期。构建完成后才挂到 GPU 队列。
    constexpr size_t group_limit = 8ull << 30;
    if (weight_residency.empty() || weight_group_bytes + buffer.allocatedSize > group_limit) {
      NSError* error = nil;
      auto* desc = [MTLResidencySetDescriptor new];
      id<MTLResidencySet> set = [dev newResidencySetWithDescriptor:desc error:&error];
      if (!set) throw std::runtime_error(error ? error.localizedDescription.UTF8String : "cannot create weight residency set");
      [set requestResidency];
      weight_residency.push_back(set);
      weight_group_bytes = 0;
    }
    auto set = weight_residency.back();
    [set addAllocation:buffer];
    [set commit];
    weight_group_bytes += buffer.allocatedSize;
    const auto now = std::chrono::steady_clock::now();
    if (now >= next_weight_refresh) {
      for (auto group : weight_residency) [group requestResidency];
      next_weight_refresh = now + std::chrono::seconds(1);
    }
    return buffer;
  }

  void finish_weight_residency() {
    loading_resident_weights = false;
    for (auto group : weight_residency) {
      [group requestResidency];
      [queue addResidencySet:group];
    }
  }
};

// A buffer plus a byte offset: the unit every kernel argument is bound as.
struct BufRef {
  id<MTLBuffer> buf = nil;
  size_t off = 0;
  BufRef() = default;
  BufRef(id<MTLBuffer> b, size_t o = 0) : buf(b), off(o) {}
  BufRef at(size_t bytes) const { return BufRef(buf, off + bytes); }
  template <class T> T* ptr() const { return (T*)((char*)buf.contents + off); }
};

// Encodes kernels into one compute encoder. Dispatches run in order (serial dispatch type).
struct Enc {
  Gpu& g;
  id<MTLComputeCommandEncoder> e;
  // PROF_KERNELS=1 (profiling only): every dispatch runs alone in its own command buffer and its GPU time is added
  // to prof[name]. Ordering against the caller's own command buffer is not kept, so results may be wrong.
  static inline std::map<std::string, double>* prof = getenv("PROF_KERNELS") ? new std::map<std::string, double> : nullptr;
  id<MTLCommandBuffer> pcb = nil;
  std::string pname;
  Enc(Gpu& g, id<MTLCommandBuffer> cb) : g(g) {
    if (prof) { pcb = [g.queue commandBuffer]; e = [pcb computeCommandEncoder]; }
    else e = [cb computeCommandEncoder];
  }
  void prof_flush() {
    [e endEncoding];
    [pcb commit];
    [pcb waitUntilCompleted];
    (*prof)[pname] += (pcb.GPUEndTime - pcb.GPUStartTime) * 1e3;
    pcb = [g.queue commandBuffer];
    e = [pcb computeCommandEncoder];
  }
  static inline std::map<std::string, uint64_t>* hist = getenv("DISPATCH_HIST") ? new std::map<std::string, uint64_t> : nullptr;
  Enc& k(const char* name) {
    if (hist) (*hist)[name]++;
    if (prof) pname = name;
    [e setComputePipelineState:g.pso(name)];
    return *this;
  }
  Enc& k(id<MTLComputePipelineState> p) {
    if (prof) { auto it = g.pso_names.find((__bridge void*)p); pname = it != g.pso_names.end() ? it->second : "(pipeline)"; }
    [e setComputePipelineState:p];
    return *this;
  }
  Enc& buf(int i, const BufRef& r) { [e setBuffer:r.buf offset:r.off atIndex:i]; return *this; }
  template <class T> Enc& args(int i, const T& v) { [e setBytes:&v length:sizeof(T) atIndex:i]; return *this; }
  static inline uint64_t dispatches = 0;  // running count of kernel dispatches (profiling)
  void groups(MTLSize grid, MTLSize tg) { dispatches++; [e dispatchThreadgroups:grid threadsPerThreadgroup:tg]; if (prof) prof_flush(); }
  void threads(MTLSize grid, MTLSize tg) { dispatches++; [e dispatchThreads:grid threadsPerThreadgroup:tg]; if (prof) prof_flush(); }
  void end() { [e endEncoding]; }
  // Continue on another command buffer (after the caller committed the current one).
  void restart(id<MTLCommandBuffer> cb) { if (!prof) e = [cb computeCommandEncoder]; }
};

inline MTLSize S3(NSUInteger x, NSUInteger y = 1, NSUInteger z = 1) { return MTLSizeMake(x, y, z); }
