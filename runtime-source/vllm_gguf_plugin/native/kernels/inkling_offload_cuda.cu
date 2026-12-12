// SPDX-License-Identifier: Apache-2.0
// Fast Exact CPU AVX2+FMA+F16C + Persistent ThreadPool + CUDA-Graph HostNode Offload Engine
// for Inkling-2-Mini (ALL 21 GGML quant types + F32/F16/BF16 + ITQ-MoE v1/v2 hybrid NVFP4).
//
// Compiled as a host shared library with g++ -x c++ -O3 -march=native -pthread -shared -fPIC -ldl.
// Uses dlsym(RTLD_DEFAULT, ...) for cudaMemcpyAsync / cudaLaunchHostFunc so there is zero
// compile-time CUDA Toolkit header dependency and 100% compatibility with CUDA Graph capture/replay.

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#define KAI_OFFLOAD_EXPORT __declspec(dllexport)
#else
#include <dlfcn.h>
#define KAI_OFFLOAD_EXPORT __attribute__((visibility("default")))
#endif
#include <mutex>
#include <thread>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace {

// ============================================================================
// 1. Minimal CUDA Runtime API dynamic bridge (zero compile-time cudart dep)
// ============================================================================
using cudaHostFn_t = void (*)(void*);
using cudaMemcpyAsync_t = int (*)(void*, const void*, size_t, int, void*);
using cudaLaunchHostFunc_t = int (*)(void*, cudaHostFn_t, void*);

constexpr int kCudaMemcpyHostToDevice = 1;
constexpr int kCudaMemcpyDeviceToHost = 2;

struct CudaApi {
  cudaMemcpyAsync_t memcpy_async = nullptr;
  cudaLaunchHostFunc_t launch_host_func = nullptr;
  bool loaded = false;

  bool ensure() {
    if (!loaded) {
#ifdef _WIN32
      const char* dlls[] = {
          "cudart64_13.dll", "cudart64_130.dll", "cudart64_12.dll",
          "cudart64_120.dll", "cudart64_110.dll",
      };
      for (const char* name : dlls) {
        HMODULE h = GetModuleHandleA(name);
        if (!h) h = LoadLibraryA(name);
        if (h) {
          if (!memcpy_async)
            memcpy_async = reinterpret_cast<cudaMemcpyAsync_t>(GetProcAddress(h, "cudaMemcpyAsync"));
          if (!launch_host_func)
            launch_host_func = reinterpret_cast<cudaLaunchHostFunc_t>(GetProcAddress(h, "cudaLaunchHostFunc"));
          if (memcpy_async && launch_host_func) break;
        }
      }
#else
      memcpy_async = reinterpret_cast<cudaMemcpyAsync_t>(dlsym(RTLD_DEFAULT, "cudaMemcpyAsync"));
      launch_host_func = reinterpret_cast<cudaLaunchHostFunc_t>(dlsym(RTLD_DEFAULT, "cudaLaunchHostFunc"));
      if (!memcpy_async || !launch_host_func) {
        void* h = dlopen("libcudart.so", RTLD_LAZY | RTLD_GLOBAL);
        if (!h) h = dlopen("libcudart.so.12", RTLD_LAZY | RTLD_GLOBAL);
        if (!h) h = dlopen("libcudart.so.13", RTLD_LAZY | RTLD_GLOBAL);
        if (h) {
          if (!memcpy_async) memcpy_async = reinterpret_cast<cudaMemcpyAsync_t>(dlsym(h, "cudaMemcpyAsync"));
          if (!launch_host_func)
            launch_host_func = reinterpret_cast<cudaLaunchHostFunc_t>(dlsym(h, "cudaLaunchHostFunc"));
        }
      }
#endif
      loaded = true;
    }
    return memcpy_async != nullptr && launch_host_func != nullptr;
  }
};

static CudaApi g_cuda;

// ============================================================================
// 2. Persistent low-latency adaptive spin-then-sleep ThreadPool
// ============================================================================
class ThreadPool {
 public:
  using Fn = void (*)(int tid, int nthreads, void* ctx);

  ThreadPool() {
    int n = 0;
    if (const char* env = std::getenv("KAILLM_OFFLOAD_CPU_THREADS")) {
      n = std::atoi(env);
    }
    if (n <= 0) {
      int hw = static_cast<int>(std::thread::hardware_concurrency());
      n = hw > 0 ? hw : 4;
#ifndef _WIN32
      // Respect Linux cgroup v2 CPU quota so worker threads never trigger CFS throttling!
      if (FILE* f = std::fopen("/sys/fs/cgroup/cpu.max", "r")) {
        char qbuf[64] = {0};
        long long period = 0;
        if (std::fscanf(f, "%63s %lld", qbuf, &period) == 2 && qbuf[0] != 'm' && period > 0) {
          long long quota = std::atoll(qbuf);
          int q_cpus = static_cast<int>(quota / period);
          // Leave 1 CPU of cgroup headroom for EngineCore + CUDA driver callbacks to prevent CFS throttling
          if (q_cpus >= 4) q_cpus -= 1;
          if (q_cpus >= 1 && n > q_cpus) n = q_cpus;
        }
        std::fclose(f);
      }
#endif
    }
    if (n > 64) n = 64;
    if (n < 1) n = 1;
    nthreads_ = n;
    for (int t = 1; t < nthreads_; ++t) {
      workers_.emplace_back([this, t]() { worker_loop(t); });
    }
  }

  ~ThreadPool() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_.store(true, std::memory_order_release);
      gen_.fetch_add(1, std::memory_order_acq_rel);
    }
    cv_.notify_all();
    for (auto& w : workers_) {
      if (w.joinable()) w.join();
    }
  }

  int num_threads() const { return nthreads_; }

  void run(Fn fn, void* ctx) {
    if (nthreads_ <= 1) {
      fn(0, 1, ctx);
      return;
    }
    std::lock_guard<std::mutex> call_lk(call_mu_);
    cur_fn_ = fn;
    cur_ctx_ = ctx;
    remaining_.store(nthreads_ - 1, std::memory_order_release);
    const uint64_t next_gen = gen_.load(std::memory_order_relaxed) + 1;
    gen_.store(next_gen, std::memory_order_release);
    if (sleeping_.load(std::memory_order_acquire) > 0) {
      std::lock_guard<std::mutex> lk(mu_);
      cv_.notify_all();
    }
    fn(0, nthreads_, ctx);
    int sp = 0;
    while (remaining_.load(std::memory_order_acquire) > 0) {
      if (++sp > 8192) {
        sp = 0;
        std::this_thread::yield();
      } else {
#if defined(__x86_64__) || defined(_M_X64)
        __builtin_ia32_pause();
#endif
      }
    }
  }

 private:
  void worker_loop(int tid) {
    uint64_t my_gen = 0;
    // Adaptive spin-then-sleep: bridges Inkling's 15-25 ms 36-pass VRAM looped-core GPU phase
    // without futex / C6-sleep / 800 MHz P-state drops (2.66x faster post-gap latency!),
    // while still sleeping at 0% idle CPU via cv_.wait() once idle > kSpinMs (default 30 ms).
    static const int kExplicitSpinIters = []() {
      if (const char* e = std::getenv("KAILLM_OFFLOAD_SPIN_ITERS")) {
        int v = std::atoi(e);
        if (v >= 0) return v;
      }
      return -1;
    }();
    static const int kSpinMs = []() {
      if (const char* e = std::getenv("KAILLM_OFFLOAD_SPIN_MS")) {
        int v = std::atoi(e);
        if (v >= 0) return v;
      }
      return 30;
    }();
    while (true) {
      uint64_t g = gen_.load(std::memory_order_acquire);
      if (g == my_gen) {
        if (kExplicitSpinIters >= 0) {
          int spin = 0;
          while ((g = gen_.load(std::memory_order_acquire)) == my_gen && spin < kExplicitSpinIters) {
#if defined(__x86_64__) || defined(_M_X64)
            __builtin_ia32_pause();
#endif
            ++spin;
          }
        } else if (kSpinMs > 0) {
          const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(kSpinMs);
          while ((g = gen_.load(std::memory_order_acquire)) == my_gen) {
            for (int p = 0; p < 4096; ++p) {
              if ((g = gen_.load(std::memory_order_acquire)) != my_gen) break;
#if defined(__x86_64__) || defined(_M_X64)
              __builtin_ia32_pause();
#endif
            }
            if (g != my_gen || std::chrono::steady_clock::now() >= deadline) break;
          }
        }
        if (g == my_gen) {
          sleeping_.fetch_add(1, std::memory_order_acq_rel);
          std::unique_lock<std::mutex> lk(mu_);
          cv_.wait(lk, [&]() {
            return gen_.load(std::memory_order_acquire) != my_gen || stop_.load(std::memory_order_acquire);
          });
          sleeping_.fetch_sub(1, std::memory_order_acq_rel);
          g = gen_.load(std::memory_order_acquire);
        }
      }
      if (stop_.load(std::memory_order_acquire)) return;
      my_gen = g;
      cur_fn_(tid, nthreads_, cur_ctx_);
      remaining_.fetch_sub(1, std::memory_order_acq_rel);
    }
  }

  int nthreads_ = 1;
  std::vector<std::thread> workers_;
  std::mutex call_mu_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::atomic<uint64_t> gen_{0};
  std::atomic<int> remaining_{0};
  std::atomic<int> sleeping_{0};
  std::atomic<bool> stop_{false};
  Fn cur_fn_ = nullptr;
  void* cur_ctx_ = nullptr;
};

static ThreadPool& pool() {
  static ThreadPool p;
  return p;
}

// ============================================================================
// 3. Fast scalar & SIMD helpers (F16 / BF16 / LUTs / AVX2 dot products)
// ============================================================================
static inline uint16_t load_u16(const uint8_t* p) {
  uint16_t v;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

static inline uint32_t load_u32(const uint8_t* p) {
  uint32_t v;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

static inline float f16_bits_to_f32(uint16_t h) {
#if defined(__F16C__)
  return _cvtsh_ss(h);
#else
  uint32_t sign = uint32_t(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1fu;
  uint32_t mant = h & 0x03ffu;
  uint32_t out;
  if (exp == 0) {
    if (mant == 0) {
      out = sign;
    } else {
      exp = 1;
      while ((mant & 0x0400u) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x03ffu;
      out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    out = sign | 0x7f800000u | (mant << 13);
  } else {
    out = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &out, sizeof(f));
  return f;
#endif
}

static inline float load_f16(const uint8_t* p) { return f16_bits_to_f32(load_u16(p)); }

static inline float bf16_to_f32(uint16_t b) {
  uint32_t u = uint32_t(b) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

static inline float round_bf16_f32(float x) {
  uint32_t u;
  std::memcpy(&u, &x, sizeof(u));
  if ((u & 0x7fffffffu) > 0x7f800000u) return x;  // NaN
  uint32_t lsb = (u >> 16) & 1u;
  u = (u + 0x7fffu + lsb) & 0xffff0000u;
  float out;
  std::memcpy(&out, &u, sizeof(out));
  return out;
}

static inline float round_f16_f32(float x) {
#if defined(__F16C__)
  return _cvtsh_ss(_cvtss_sh(x, _MM_FROUND_TO_NEAREST_INT));
#else
  uint32_t u;
  std::memcpy(&u, &x, sizeof(u));
  const uint32_t sign = (u >> 16) & 0x8000u;
  const uint32_t abs_u = u & 0x7fffffffu;
  uint16_t h;
  if (abs_u >= 0x47800000u) {
    // Inf / NaN / overflow -> saturate to inf (matches IEEE-754 __float2half_rn)
    h = (abs_u > 0x7f800000u) ? uint16_t(sign | 0x7e00u | ((u >> 13) & 0x01ffu)) : uint16_t(sign | 0x7c00u);
  } else if (abs_u < 0x38800000u) {
    // Subnormal or underflow to 0
    if (abs_u < 0x33000000u) {
      h = uint16_t(sign);
    } else {
      const int shift = 113 - int(abs_u >> 23);
      uint32_t mant = (abs_u & 0x007fffffu) | 0x00800000u;
      const uint32_t rbit = 1u << (shift + 12);
      const uint32_t sticky = mant & (rbit - 1u);
      uint32_t q = mant >> (shift + 13);
      if ((mant & rbit) && (sticky || (q & 1u))) ++q;
      h = uint16_t(sign | q);
    }
  } else {
    uint32_t exp_m = abs_u - 0x38000000u;
    const uint32_t lsb = (exp_m >> 13) & 1u;
    exp_m += 0x0fffu + lsb;
    h = uint16_t(sign | (exp_m >> 13));
  }
  return f16_bits_to_f32(h);
#endif
}

static inline float ue4m3_half_compute(uint32_t x) {
  if (x == 0u || x == 0x7fu) return 0.f;
  const int e = int((x >> 3) & 0xfu);
  const float m = float(x & 7u);
  if (e == 0) return m * (0.5f / 512.f);
  const uint32_t bits = (uint32_t(e + 119) << 23) | ((x & 7u) << 20);
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

static inline float e8m0_half_compute(uint32_t e) {
  const uint32_t bits = (e < 2u) ? (0x00200000u << e) : ((e - 1u) << 23);
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

struct ScaleLuts {
  float ue4m3[256];
  float e8m0[256];
  alignas(32) uint32_t sign8[256][8];  // 8 KiB L1D LUT: bit j -> 0x80000000u (for Q1_0 / IQ2_* / IQ3_*)
  ScaleLuts() {
    for (uint32_t i = 0; i < 256; ++i) {
      ue4m3[i] = ue4m3_half_compute(i);
      e8m0[i] = e8m0_half_compute(i);
      for (uint32_t j = 0; j < 8; ++j) {
        sign8[i][j] = ((i >> j) & 1u) ? 0x80000000u : 0u;
      }
    }
  }
};

static const ScaleLuts& scale_luts() {
  static const ScaleLuts luts;
  return luts;
}

static inline float ue4m3_half(uint32_t x) { return scale_luts().ue4m3[x & 0xffu]; }
static inline float e8m0_half(uint32_t e) { return scale_luts().e8m0[e & 0xffu]; }
static inline const float* sign8_mask_ptr(uint32_t mask) {
  return reinterpret_cast<const float*>(scale_luts().sign8[mask & 0xffu]);
}

// Lazy pre-converted FP32 IQ grids (eliminates vpmovsxbd/vpmovzxbd + vcvtdq2ps in every inner loop!)
struct IqFloatLuts {
  alignas(32) float iq1s[2048 * 8];
  alignas(32) float iq2xxs[256 * 8];
  alignas(32) float iq2xs[512 * 8];
  alignas(32) float iq2s[1024 * 8];
  std::atomic<bool> ready_1s{false};
  std::atomic<bool> ready_2xxs{false};
  std::atomic<bool> ready_2xs{false};
  std::atomic<bool> ready_2s{false};
  std::mutex mu;

  const float* get_iq1s(const uint8_t* raw) {
    if (!ready_1s.load(std::memory_order_acquire)) {
      std::lock_guard<std::mutex> lk(mu);
      if (!ready_1s.load(std::memory_order_relaxed) && raw) {
        const int8_t* g = reinterpret_cast<const int8_t*>(raw);
        for (int i = 0; i < 2048 * 8; ++i) iq1s[i] = float(g[i]);
        ready_1s.store(true, std::memory_order_release);
      }
    }
    return iq1s;
  }
  const float* get_iq2xxs(const uint8_t* raw) {
    if (!ready_2xxs.load(std::memory_order_acquire)) {
      std::lock_guard<std::mutex> lk(mu);
      if (!ready_2xxs.load(std::memory_order_relaxed) && raw) {
        for (int i = 0; i < 256 * 8; ++i) iq2xxs[i] = float(raw[i]);
        ready_2xxs.store(true, std::memory_order_release);
      }
    }
    return iq2xxs;
  }
  const float* get_iq2xs(const uint8_t* raw) {
    if (!ready_2xs.load(std::memory_order_acquire)) {
      std::lock_guard<std::mutex> lk(mu);
      if (!ready_2xs.load(std::memory_order_relaxed) && raw) {
        for (int i = 0; i < 512 * 8; ++i) iq2xs[i] = float(raw[i]);
        ready_2xs.store(true, std::memory_order_release);
      }
    }
    return iq2xs;
  }
  const float* get_iq2s(const uint8_t* raw) {
    if (!ready_2s.load(std::memory_order_acquire)) {
      std::lock_guard<std::mutex> lk(mu);
      if (!ready_2s.load(std::memory_order_relaxed) && raw) {
        for (int i = 0; i < 1024 * 8; ++i) iq2s[i] = float(raw[i]);
        ready_2s.store(true, std::memory_order_release);
      }
    }
    return iq2s;
  }
};

static IqFloatLuts& iq_float_luts() {
  static IqFloatLuts f;
  return f;
}

static constexpr float kFp4Lut[16] = {
    0.f, 1.f, 2.f, 3.f, 4.f, 6.f, 8.f, 12.f,
    0.f, -1.f, -2.f, -3.f, -4.f, -6.f, -8.f, -12.f,
};

static constexpr float kIq4nlLut[16] = {
    -127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f,
    1.f,    13.f,   25.f,  38.f,  53.f,  69.f,  89.f,  113.f,
};

#if defined(__AVX2__)
static inline float hsum256_ps(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
  return _mm_cvtss_f32(s);
}

static inline int32_t hsum256_epi32(__m256i v) {
  __m128i lo = _mm256_castsi256_si128(v);
  __m128i hi = _mm256_extracti128_si256(v, 1);
  __m128i s = _mm_add_epi32(lo, hi);
  s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
  s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
  return _mm_cvtsi128_si32(s);
}

#if defined(__FMA__)
// Fast exact (< 1 ULP FP32) Cody-Waite range-reduced degree-6 minimax expf in AVX2
static inline __m256 avx2_exp_ps(__m256 x) {
  const __m256 hi = _mm256_set1_ps(88.3762626647949f);
  const __m256 lo = _mm256_set1_ps(-88.3762626647949f);
  x = _mm256_min_ps(_mm256_max_ps(x, lo), hi);
  const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
  const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
  const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
  __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256 r = _mm256_fnmadd_ps(fx, ln2_hi, x);
  r = _mm256_fnmadd_ps(fx, ln2_lo, r);
  __m256 p = _mm256_set1_ps(1.38888889e-3f);               // 1/720
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.33333333e-3f));  // 1/120
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.16666667e-2f));  // 1/24
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.66666667e-1f));  // 1/6
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.00000000e-1f));  // 1/2
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
  __m256i emm = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127)), 23);
  return _mm256_mul_ps(p, _mm256_castsi256_ps(emm));
}

// Exact (< 2e-7 rel err across full FP32 domain) AVX2 tanhf (100% BF16 bit-exact with libm tanhf)
static inline __m256 avx2_tanh_ps(__m256 x) {
  const __m256 sign_mask = _mm256_set1_ps(-0.0f);
  const __m256 sign = _mm256_and_ps(x, sign_mask);
  const __m256 ax = _mm256_andnot_ps(sign_mask, x);
  const __m256 one = _mm256_set1_ps(1.0f);
  // For |x| < 0.05: Taylor x - x^3/3 + 2x^5/15 avoids cancellation in (1 - exp(-2|x|))
  const __m256 x2 = _mm256_mul_ps(ax, ax);
  const __m256 t_small = _mm256_mul_ps(
      ax, _mm256_fnmadd_ps(x2, _mm256_fnmadd_ps(x2, _mm256_set1_ps(0.133333333f), _mm256_set1_ps(0.333333333f)), one));
  // For 0.05 <= |x| < 9.0: (1 - exp(-2|x|)) / (1 + exp(-2|x|))
  const __m256 e2 = avx2_exp_ps(_mm256_mul_ps(_mm256_set1_ps(-2.0f), _mm256_min_ps(ax, _mm256_set1_ps(9.0f))));
  const __m256 t_med = _mm256_div_ps(_mm256_sub_ps(one, e2), _mm256_add_ps(one, e2));
  __m256 res = _mm256_blendv_ps(t_med, t_small, _mm256_cmp_ps(ax, _mm256_set1_ps(0.05f), _CMP_LT_OQ));
  res = _mm256_blendv_ps(res, one, _mm256_cmp_ps(ax, _mm256_set1_ps(9.0f), _CMP_GE_OQ));
  return _mm256_or_ps(res, sign);
}
#endif

static inline __m256 avx2_round_bf16_ps(__m256 x) {
  __m256i u = _mm256_castps_si256(x);
  __m256i abs_u = _mm256_and_si256(u, _mm256_set1_epi32(0x7fffffff));
  __m256i is_nan = _mm256_cmpgt_epi32(abs_u, _mm256_set1_epi32(0x7f800000));
  __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(1));
  __m256i r = _mm256_and_si256(_mm256_add_epi32(_mm256_add_epi32(u, _mm256_set1_epi32(0x7fff)), lsb),
                               _mm256_set1_epi32(int(0xffff0000u)));
  return _mm256_castsi256_ps(_mm256_blendv_epi8(r, u, is_nan));
}

static inline __m256 avx2_round_f16_ps(__m256 x) {
#if defined(__F16C__)
  return _mm256_cvtph_ps(_mm256_cvtps_ph(x, _MM_FROUND_TO_NEAREST_INT));
#else
  alignas(32) float tmp[8];
  _mm256_store_ps(tmp, x);
  for (int i = 0; i < 8; ++i) tmp[i] = round_f16_f32(tmp[i]);
  return _mm256_load_ps(tmp);
#endif
}
#endif

// Ultra-low-latency sense-reversing spin barrier (keeps all threads in 1 pool().run() per layer!)
struct SpinBarrier {
  std::atomic<int> arrived{0};
  std::atomic<int> phase{0};
  inline void reset() {
    arrived.store(0, std::memory_order_relaxed);
    phase.store(0, std::memory_order_relaxed);
  }
  inline void wait(int nthreads) {
    if (nthreads <= 1) return;
    int p = phase.load(std::memory_order_relaxed);
    if (arrived.fetch_add(1, std::memory_order_acq_rel) == nthreads - 1) {
      arrived.store(0, std::memory_order_relaxed);
      phase.store(p + 1, std::memory_order_release);
    } else {
      int sp = 0;
      while (phase.load(std::memory_order_acquire) == p) {
        if (++sp > 8192) {
          sp = 0;
          std::this_thread::yield();
        } else {
#if defined(__x86_64__) || defined(_M_X64)
          __builtin_ia32_pause();
#endif
        }
      }
    }
  }
};

static inline void dot_f32_multi(const float* __restrict__ w, int n, const float* const* xs, int m, float* acc) {
#if defined(__AVX2__) && defined(__FMA__)
  if (m == 1) {
    const float* x = xs[0];
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
      s0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i), _mm256_loadu_ps(x + i), s0);
      s1 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 8), _mm256_loadu_ps(x + i + 8), s1);
    }
    for (; i + 8 <= n; i += 8) {
      s0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i), _mm256_loadu_ps(x + i), s0);
    }
    acc[0] += hsum256_ps(_mm256_add_ps(s0, s1));
    return;
  }
  for (int g = 0; g < m; ++g) {
    const float* x = xs[g];
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
      s0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i), _mm256_loadu_ps(x + i), s0);
      s1 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 8), _mm256_loadu_ps(x + i + 8), s1);
    }
    for (; i + 8 <= n; i += 8) {
      s0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i), _mm256_loadu_ps(x + i), s0);
    }
    acc[g] += hsum256_ps(_mm256_add_ps(s0, s1));
  }
#else
  for (int g = 0; g < m; ++g) {
    const float* x = xs[g];
    float s = 0.f;
    for (int i = 0; i < n; ++i) s += w[i] * x[i];
    acc[g] += s;
  }
#endif
}

static inline void dot_f32_multi_scaled(const float* __restrict__ w, int n, float scale,
                                        const float* const* xs, int m, float* acc) {
  float tmp[16];
  for (int g = 0; g < m; ++g) tmp[g] = 0.f;
  dot_f32_multi(w, n, xs, m, tmp);
  for (int g = 0; g < m; ++g) acc[g] += tmp[g] * scale;
}

// ============================================================================
// 4. Exact GGML Block Decoders (ALL 21 quant types + F32/F16/BF16)
// ============================================================================
struct IqTables {
  const uint8_t* iq1s_grid = nullptr;
  const uint8_t* iq2xxs_grid = nullptr;
  const uint8_t* iq2xs_grid = nullptr;
  const uint8_t* iq2s_grid = nullptr;
  const uint8_t* iq3xxs_grid = nullptr;
  const uint8_t* iq3s_grid = nullptr;
  const uint8_t* ksigns = nullptr;
};

static inline void gguf_row_dot_multi(int qtype, const uint8_t* __restrict__ wrow, int K,
                                      const float* const* xs_base, int m, float* acc,
                                      const IqTables& iq) {
  for (int g = 0; g < m; ++g) acc[g] = 0.f;
  const float* xs[16];

  switch (qtype) {
    case 0: {  // F32
      const float* wf = reinterpret_cast<const float*>(wrow);
      dot_f32_multi(wf, K, xs_base, m, acc);
      return;
    }
    case 1: {  // F16
      alignas(32) float w[32];
      for (int k0 = 0; k0 < K; k0 += 32) {
        const uint8_t* bp = wrow + k0 * 2;
#if defined(__F16C__) && defined(__AVX2__)
        for (int i = 0; i < 32; i += 8) {
          __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 2 * i));
          _mm256_store_ps(w + i, _mm256_cvtph_ps(h));
        }
#else
        for (int i = 0; i < 32; ++i) w[i] = load_f16(bp + 2 * i);
#endif
        for (int g = 0; g < m; ++g) xs[g] = xs_base[g] + k0;
        dot_f32_multi(w, 32, xs, m, acc);
      }
      return;
    }
    case 30: {  // BF16
      alignas(32) float w[32];
      const uint16_t* wb = reinterpret_cast<const uint16_t*>(wrow);
      for (int k0 = 0; k0 < K; k0 += 32) {
#if defined(__AVX2__)
        for (int i = 0; i < 32; i += 8) {
          __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wb + k0 + i));
          __m256i u = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b), 16);
          _mm256_store_ps(w + i, _mm256_castsi256_ps(u));
        }
#else
        for (int i = 0; i < 32; ++i) w[i] = bf16_to_f32(wb[k0 + i]);
#endif
        for (int g = 0; g < m; ++g) xs[g] = xs_base[g] + k0;
        dot_f32_multi(w, 32, xs, m, acc);
      }
      return;
    }
    case 2: {  // Q4_0: 32 vals / 18B
      alignas(32) float w[32];
      const int nb = K >> 5;
      for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = wrow + size_t(b) * 18;
        const float d = load_f16(bp);
        const uint8_t* qs = bp + 2;
        for (int j = 0; j < 16; ++j) {
          w[j] = float(int(qs[j] & 15u) - 8);
          w[j + 16] = float(int(qs[j] >> 4) - 8);
        }
        for (int g = 0; g < m; ++g) xs[g] = xs_base[g] + b * 32;
        dot_f32_multi_scaled(w, 32, d, xs, m, acc);
      }
      return;
    }
    case 6: {  // Q5_0: 32 vals / 22B
      alignas(32) float w[32];
      const int nb = K >> 5;
      for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = wrow + size_t(b) * 22;
        const float d = load_f16(bp);
        const uint32_t qh = load_u32(bp + 2);
        const uint8_t* qs = bp + 6;
        for (int j = 0; j < 16; ++j) {
          int vlo = int((qs[j] & 15u) | (((qh >> j) & 1u) << 4)) - 16;
          int vhi = int((qs[j] >> 4) | (((qh >> (j + 16)) & 1u) << 4)) - 16;
          w[j] = float(vlo);
          w[j + 16] = float(vhi);
        }
        for (int g = 0; g < m; ++g) xs[g] = xs_base[g] + b * 32;
        dot_f32_multi_scaled(w, 32, d, xs, m, acc);
      }
      return;
    }
    case 8: {  // Q8_0: 32 vals / 34B
      const int nb = K >> 5;
#if defined(__AVX2__) && defined(__FMA__)
      if (m == 1) {
        const float* x = xs_base[0];
        __m256 total = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
          const uint8_t* bp = wrow + size_t(b) * 34;
          const __m256 vd = _mm256_set1_ps(load_f16(bp));
          const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
          const float* xb = x + b * 32;
          __m256 s0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs)))), _mm256_loadu_ps(xb));
          __m256 s1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 8)))), _mm256_loadu_ps(xb + 8));
          s0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 16)))), _mm256_loadu_ps(xb + 16), s0);
          s1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 24)))), _mm256_loadu_ps(xb + 24), s1);
          total = _mm256_fmadd_ps(_mm256_add_ps(s0, s1), vd, total);
        }
        acc[0] = hsum256_ps(total);
        return;
      }
#endif
      alignas(32) float w[32];
      for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = wrow + size_t(b) * 34;
        const float d = load_f16(bp);
        const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
#if defined(__AVX2__)
        for (int i = 0; i < 32; i += 8) {
          __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + i));
          __m256i q32 = _mm256_cvtepi8_epi32(q8);
          _mm256_store_ps(w + i, _mm256_cvtepi32_ps(q32));
        }
#else
        for (int i = 0; i < 32; ++i) w[i] = float(qs[i]);
#endif
        for (int g = 0; g < m; ++g) xs[g] = xs_base[g] + b * 32;
        dot_f32_multi_scaled(w, 32, d, xs, m, acc);
      }
      return;
    }
    case 10: {  // Q2_K: 256 vals / 84B
      alignas(32) float w[32];
      const int nsb = K >> 8;
      for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* bp = wrow + size_t(sb) * 84;
        const float d = load_f16(bp + 80);
        const float dmin = load_f16(bp + 82);
        const uint8_t* sc = bp;
        const uint8_t* qs = bp + 16;
        for (int group = 0; group < 2; ++group) {
          const uint8_t* qg = qs + 32 * group;
          for (int part = 0; part < 4; ++part) {
            const int sh = 2 * part;
            const uint8_t sc0 = sc[8 * group + 2 * part + 0];
            const uint8_t sc1 = sc[8 * group + 2 * part + 1];
            const float d0 = float(sc0 & 0xfu) * d, m0 = float(sc0 >> 4) * dmin;
            const float d1 = float(sc1 & 0xfu) * d, m1 = float(sc1 >> 4) * dmin;
            for (int i = 0; i < 16; ++i) {
              w[i] = float((qg[i] >> sh) & 3u) * d0 - m0;
              w[i + 16] = float((qg[i + 16] >> sh) & 3u) * d1 - m1;
            }
            const int col = sb * 256 + group * 128 + part * 32;
            for (int g = 0; g < m; ++g) xs[g] = xs_base[g] + col;
            dot_f32_multi(w, 32, xs, m, acc);
          }
        }
      }
      return;
    }
    case 11: {  // Q3_K: 256 vals / 110B
      alignas(32) float w[16];
      const int nsb = K >> 8;
      for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* bp = wrow + size_t(sb) * 110;
        const uint8_t* hm = bp;
        const uint8_t* qs = bp + 32;
        const uint8_t* sc = bp + 96;
        const float d = load_f16(bp + 108);
        int scales[16];
        for (int is = 0; is < 4; ++is) {
          scales[is] = int(sc[is] & 0xfu) | (int((sc[is + 8] >> 0) & 3u) << 4);
          scales[is + 4] = int(sc[is + 4] & 0xfu) | (int((sc[is + 8] >> 2) & 3u) << 4);
          scales[is + 8] = int((sc[is] >> 4) & 0xfu) | (int((sc[is + 8] >> 4) & 3u) << 4);
          scales[is + 12] = int((sc[is + 4] >> 4) & 0xfu) | (int((sc[is + 8] >> 6) & 3u) << 4);
        }
        for (int is = 0; is < 16; ++is) {
          const int group = is >> 3;
          const int j = (is >> 1) & 3;
          const int half = is & 1;
          const float dq = float(scales[is] - 32) * d;
          const int sh = 2 * j;
          const uint8_t hm_mask = uint8_t(1u << (4 * group + j));
          const uint8_t* qp = qs + 32 * group + 16 * half;
          const uint8_t* hp = hm + 16 * half;
          for (int i = 0; i < 16; ++i) {
            int v = int((qp[i] >> sh) & 3u) - ((hp[i] & hm_mask) ? 0 : 4);
            w[i] = float(v);
          }
          const int col = sb * 256 + is * 16;
          for (int g = 0; g < m; ++g) xs[g] = xs_base[g] + col;
          dot_f32_multi_scaled(w, 16, dq, xs, m, acc);
        }
      }
      return;
    }
    case 12: {  // Q4_K: 256 vals / 144B — hot path for UD-Q4_K_M!
      alignas(32) float w[64];
      const int nsb = K >> 8;
      for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* bp = wrow + size_t(sb) * 144;
        const float dall = load_f16(bp);
        const float dmin = load_f16(bp + 2);
        const uint8_t* sc = bp + 4;
        const uint8_t* qs = bp + 16;
        for (int group = 0; group < 4; ++group) {
          const int j0 = 2 * group;
          const int j1 = j0 + 1;
          int sc0, mn0, sc1, mn1;
          if (j0 < 4) {
            sc0 = int(sc[j0] & 63u);
            mn0 = int(sc[j0 + 4] & 63u);
            sc1 = int(sc[j1] & 63u);
            mn1 = int(sc[j1 + 4] & 63u);
          } else {
            uint8_t hi0 = sc[j0 + 4], hi1 = sc[j1 + 4];
            sc0 = int(hi0 & 15u) | (int(sc[j0 - 4] >> 6) << 4);
            mn0 = int(hi0 >> 4) | (int(sc[j0] >> 6) << 4);
            sc1 = int(hi1 & 15u) | (int(sc[j1 - 4] >> 6) << 4);
            mn1 = int(hi1 >> 4) | (int(sc[j1] >> 6) << 4);
          }
          const float d0 = dall * float(sc0), m0 = dmin * float(mn0);
          const float d1 = dall * float(sc1), m1 = dmin * float(mn1);
          const uint8_t* qp = qs + 32 * group;
#if defined(__AVX2__) && defined(__FMA__)
          const __m256i mask15 = _mm256_set1_epi32(15);
          const __m256 vd0 = _mm256_set1_ps(d0), vm0 = _mm256_set1_ps(-m0);
          const __m256 vd1 = _mm256_set1_ps(d1), vm1 = _mm256_set1_ps(-m1);
          for (int i = 0; i < 32; i += 8) {
            __m128i b8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qp + i));
            __m256i b32 = _mm256_cvtepu8_epi32(b8);
            __m256 lo = _mm256_cvtepi32_ps(_mm256_and_si256(b32, mask15));
            __m256 hi = _mm256_cvtepi32_ps(_mm256_srli_epi32(b32, 4));
            _mm256_store_ps(w + i, _mm256_fmadd_ps(lo, vd0, vm0));
            _mm256_store_ps(w + i + 32, _mm256_fmadd_ps(hi, vd1, vm1));
          }
#else
          for (int i = 0; i < 32; ++i) {
            w[i] = float(qp[i] & 15u) * d0 - m0;
            w[i + 32] = float(qp[i] >> 4) * d1 - m1;
          }
#endif
          const int col = sb * 256 + group * 64;
          for (int g = 0; g < m; ++g) xs[g] = xs_base[g] + col;
          dot_f32_multi(w, 64, xs, m, acc);
        }
      }
      return;
    }
    case 13: {  // Q5_K: 256 vals / 176B
      alignas(32) float w[64];
      const int nsb = K >> 8;
      for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* bp = wrow + size_t(sb) * 176;
        const float dall = load_f16(bp);
        const float dmin = load_f16(bp + 2);
        const uint8_t* sc = bp + 4;
        const uint8_t* qh = bp + 16;
        const uint8_t* qs = bp + 48;
        for (int group = 0; group < 4; ++group) {
          const int j0 = 2 * group, j1 = j0 + 1;
          int sc0, mn0, sc1, mn1;
          if (j0 < 4) {
            sc0 = int(sc[j0] & 63u);
            mn0 = int(sc[j0 + 4] & 63u);
            sc1 = int(sc[j1] & 63u);
            mn1 = int(sc[j1 + 4] & 63u);
          } else {
            uint8_t hi0 = sc[j0 + 4], hi1 = sc[j1 + 4];
            sc0 = int(hi0 & 15u) | (int(sc[j0 - 4] >> 6) << 4);
            mn0 = int(hi0 >> 4) | (int(sc[j0] >> 6) << 4);
            sc1 = int(hi1 & 15u) | (int(sc[j1 - 4] >> 6) << 4);
            mn1 = int(hi1 >> 4) | (int(sc[j1] >> 6) << 4);
          }
          const float d0 = dall * float(sc0), m0 = dmin * float(mn0);
          const float d1 = dall * float(sc1), m1 = dmin * float(mn1);
          const uint8_t hm0 = uint8_t(1u << j0), hm1 = uint8_t(1u << j1);
          const uint8_t* qp = qs + 32 * group;
          for (int i = 0; i < 32; ++i) {
            int v0 = int(qp[i] & 15u) + ((qh[i] & hm0) ? 16 : 0);
            int v1 = int(qp[i] >> 4) + ((qh[i] & hm1) ? 16 : 0);
            w[i] = float(v0) * d0 - m0;
            w[i + 32] = float(v1) * d1 - m1;
          }
          const int col = sb * 256 + group * 64;
          for (int g = 0; g < m; ++g) xs[g] = xs_base[g] + col;
          dot_f32_multi(w, 64, xs, m, acc);
        }
      }
      return;
    }
    case 14: {  // Q6_K: 256 vals / 210B — hot path for UD-Q4_K_M!
      alignas(32) float w[16];
      const int nsb = K >> 8;
      for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* bp = wrow + size_t(sb) * 210;
        const uint8_t* ql = bp;
        const uint8_t* qh = bp + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(bp + 192);
        const float d = load_f16(bp + 208);
        for (int is = 0; is < 16; ++is) {
          const int half_blk = is >> 3;
          const int group = (is >> 1) & 3;
          const int half = is & 1;
          const float dsc = float(sc[is]) * d;
          const uint8_t* lp = ql + 64 * half_blk + ((group & 1) ? 32 : 0) + 16 * half;
          const uint8_t* hp = qh + 32 * half_blk + 16 * half;
          const int lo_sh = (group < 2) ? 0 : 4;
          const int hi_sh = 2 * group;
          for (int i = 0; i < 16; ++i) {
            int v = int(((lp[i] >> lo_sh) & 15u) | (((hp[i] >> hi_sh) & 3u) << 4)) - 32;
            w[i] = float(v);
          }
          const int col = sb * 256 + is * 16;
          for (int g = 0; g < m; ++g) xs[g] = xs_base[g] + col;
          dot_f32_multi_scaled(w, 16, dsc, xs, m, acc);
        }
      }
      return;
    }
    case 39: {  // MXFP4: 32 vals / 17B
      alignas(32) float w[32];
      const int nb = K >> 5;
      for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = wrow + size_t(b) * 17;
        const float d = e8m0_half(bp[0]);
        const uint8_t* qs = bp + 1;
        for (int j = 0; j < 16; ++j) {
          w[j] = kFp4Lut[qs[j] & 15u];
          w[j + 16] = kFp4Lut[qs[j] >> 4];
        }
        for (int g = 0; g < m; ++g) xs[g] = xs_base[g] + b * 32;
        dot_f32_multi_scaled(w, 32, d, xs, m, acc);
      }
      return;
    }
    case 40: {  // NVFP4: 64 vals / 36B — HOT PATH for UD-Q4_K_M (40/48 expert tensors!)
      const int nb = K >> 6;
#if defined(__AVX2__) && defined(__FMA__)
      const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
      const __m128i mask15 = _mm_set1_epi8(0x0f);
      if (m == 1) {
        const float* x = xs_base[0];
        __m256 sum0 = _mm256_setzero_ps();
        __m256 sum1 = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
          const uint8_t* bp = wrow + size_t(b) * 36;
          const float* xb = x + b * 64;
          const __m128i q01 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 4));
          const __m128i q23 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 20));
          const __m128i lo01 = _mm_shuffle_epi8(lut, _mm_and_si128(q01, mask15));
          const __m128i hi01 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q01, 4), mask15));
          const __m128i lo23 = _mm_shuffle_epi8(lut, _mm_and_si128(q23, mask15));
          const __m128i hi23 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q23, 4), mask15));
          __m256 p0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo01)), _mm256_loadu_ps(xb + 0));
          p0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi01)), _mm256_loadu_ps(xb + 8), p0);
          sum0 = _mm256_fmadd_ps(p0, _mm256_set1_ps(ue4m3_half(bp[0])), sum0);
          __m256 p1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo01, 8))), _mm256_loadu_ps(xb + 16));
          p1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi01, 8))), _mm256_loadu_ps(xb + 24), p1);
          sum1 = _mm256_fmadd_ps(p1, _mm256_set1_ps(ue4m3_half(bp[1])), sum1);
          __m256 p2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo23)), _mm256_loadu_ps(xb + 32));
          p2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi23)), _mm256_loadu_ps(xb + 40), p2);
          sum0 = _mm256_fmadd_ps(p2, _mm256_set1_ps(ue4m3_half(bp[2])), sum0);
          __m256 p3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo23, 8))), _mm256_loadu_ps(xb + 48));
          p3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi23, 8))), _mm256_loadu_ps(xb + 56), p3);
          sum1 = _mm256_fmadd_ps(p3, _mm256_set1_ps(ue4m3_half(bp[3])), sum1);
        }
        acc[0] = hsum256_ps(_mm256_add_ps(sum0, sum1));
        return;
      }
      // Register-blocked AVX2 m > 1 (zero stack round-trip; hot path for B=4 & DSpark K=5 verify!)
      __m256 vsum[16];
      for (int g = 0; g < m; ++g) vsum[g] = _mm256_setzero_ps();
      for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = wrow + size_t(b) * 36;
        const int col0 = b * 64;
        const __m128i q01 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 4));
        const __m128i q23 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 20));
        const __m128i lo01 = _mm_shuffle_epi8(lut, _mm_and_si128(q01, mask15));
        const __m128i hi01 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q01, 4), mask15));
        const __m128i lo23 = _mm_shuffle_epi8(lut, _mm_and_si128(q23, mask15));
        const __m128i hi23 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q23, 4), mask15));
        const __m256 d0 = _mm256_set1_ps(ue4m3_half(bp[0]));
        const __m256 d1 = _mm256_set1_ps(ue4m3_half(bp[1]));
        const __m256 d2 = _mm256_set1_ps(ue4m3_half(bp[2]));
        const __m256 d3 = _mm256_set1_ps(ue4m3_half(bp[3]));
        const __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo01)), d0);
        const __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi01)), d0);
        const __m256 w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo01, 8))), d1);
        const __m256 w3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi01, 8))), d1);
        const __m256 w4 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo23)), d2);
        const __m256 w5 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi23)), d2);
        const __m256 w6 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo23, 8))), d3);
        const __m256 w7 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi23, 8))), d3);
        for (int g = 0; g < m; ++g) {
          const float* xb = xs_base[g] + col0;
          __m256 s = vsum[g];
          s = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xb + 0), s);
          s = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb + 8), s);
          s = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb + 16), s);
          s = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb + 24), s);
          s = _mm256_fmadd_ps(w4, _mm256_loadu_ps(xb + 32), s);
          s = _mm256_fmadd_ps(w5, _mm256_loadu_ps(xb + 40), s);
          s = _mm256_fmadd_ps(w6, _mm256_loadu_ps(xb + 48), s);
          s = _mm256_fmadd_ps(w7, _mm256_loadu_ps(xb + 56), s);
          vsum[g] = s;
        }
      }
      for (int g = 0; g < m; ++g) acc[g] = hsum256_ps(vsum[g]);
      return;
#else
      alignas(32) float w[64];
      for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = wrow + size_t(b) * 36;
        for (int sub = 0; sub < 4; ++sub) {
          const float d = ue4m3_half(bp[sub]);
          const uint8_t* qs = bp + 4 + 8 * sub;
          for (int j = 0; j < 8; ++j) {
            w[sub * 16 + j] = kFp4Lut[qs[j] & 15u] * d;
            w[sub * 16 + j + 8] = kFp4Lut[qs[j] >> 4] * d;
          }
        }
        for (int g = 0; g < m; ++g) xs[g] = xs_base[g] + b * 64;
        dot_f32_multi(w, 64, xs, m, acc);
      }
      return;
#endif
    }
    case 41: {  // Q1_0: 128 vals / 18B
      const int nb = K >> 7;
#if defined(__AVX2__) && defined(__FMA__)
      const __m256i bit_masks = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
      const __m256 v_pos = _mm256_set1_ps(1.f), v_neg = _mm256_set1_ps(-1.f);
      __m256 total[16];
      for (int g = 0; g < m; ++g) total[g] = _mm256_setzero_ps();
      for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = wrow + size_t(b) * 18;
        const __m256 vd = _mm256_set1_ps(load_f16(bp));
        const uint8_t* qs = bp + 2;
        const int col0 = b * 128;
        __m256 bsum[16];
        for (int g = 0; g < m; ++g) bsum[g] = _mm256_setzero_ps();
        for (int j = 0; j < 16; ++j) {
          __m256i bv = _mm256_set1_epi32(int(qs[j]));
          __m256i cmp = _mm256_cmpeq_epi32(_mm256_and_si256(bv, bit_masks), bit_masks);
          __m256 w8 = _mm256_blendv_ps(v_neg, v_pos, _mm256_castsi256_ps(cmp));
          const int off = col0 + j * 8;
          for (int g = 0; g < m; ++g) bsum[g] = _mm256_fmadd_ps(w8, _mm256_loadu_ps(xs_base[g] + off), bsum[g]);
        }
        for (int g = 0; g < m; ++g) total[g] = _mm256_fmadd_ps(bsum[g], vd, total[g]);
      }
      for (int g = 0; g < m; ++g) acc[g] = hsum256_ps(total[g]);
      return;
#else
      alignas(32) float w[128];
      for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = wrow + size_t(b) * 18;
        const float d = load_f16(bp);
        const uint8_t* qs = bp + 2;
        for (int j = 0; j < 16; ++j) {
          uint8_t by = qs[j];
          for (int bit = 0; bit < 8; ++bit) {
            w[j * 8 + bit] = ((by >> bit) & 1u) ? 1.f : -1.f;
          }
        }
        for (int g = 0; g < m; ++g) xs[g] = xs_base[g] + b * 128;
        dot_f32_multi_scaled(w, 128, d, xs, m, acc);
      }
      return;
#endif
    }
    case 42: {  // Q2_0: 64 vals / 18B — HOT PATH for dondon-XXS, UD-IQ1_M, UD-Q2_K_XL!
      const int nb = K >> 6;
#if defined(__AVX2__) && defined(__FMA__)
      const __m256i sh_vec = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
      const __m256i mask3 = _mm256_set1_epi32(3);
      const __m256i one = _mm256_set1_epi32(1);
      __m256 total[16];
      for (int g = 0; g < m; ++g) total[g] = _mm256_setzero_ps();
      for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = wrow + size_t(b) * 18;
        const __m256 vd = _mm256_set1_ps(load_f16(bp));
        const uint8_t* qs = bp + 2;
        const int col0 = b * 64;
        __m256 bsum[16];
        for (int g = 0; g < m; ++g) bsum[g] = _mm256_setzero_ps();
        for (int j = 0; j < 16; j += 2) {
          const uint32_t u16 = uint32_t(qs[j]) | (uint32_t(qs[j + 1]) << 8);
          __m256i q = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(int(u16)), sh_vec), mask3);
          __m256 w8 = _mm256_cvtepi32_ps(_mm256_sub_epi32(q, one));
          const int off = col0 + j * 4;
          for (int g = 0; g < m; ++g) bsum[g] = _mm256_fmadd_ps(w8, _mm256_loadu_ps(xs_base[g] + off), bsum[g]);
        }
        for (int g = 0; g < m; ++g) total[g] = _mm256_fmadd_ps(bsum[g], vd, total[g]);
      }
      for (int g = 0; g < m; ++g) acc[g] = hsum256_ps(total[g]);
      return;
#else
      alignas(32) float w[64];
      for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = wrow + size_t(b) * 18;
        const float d = load_f16(bp);
        const uint8_t* qs = bp + 2;
        for (int j = 0; j < 16; ++j) {
          uint8_t by = qs[j];
          w[j * 4 + 0] = float(int((by >> 0) & 3u) - 1);
          w[j * 4 + 1] = float(int((by >> 2) & 3u) - 1);
          w[j * 4 + 2] = float(int((by >> 4) & 3u) - 1);
          w[j * 4 + 3] = float(int((by >> 6) & 3u) - 1);
        }
        for (int g = 0; g < m; ++g) xs[g] = xs_base[g] + b * 64;
        dot_f32_multi_scaled(w, 64, d, xs, m, acc);
      }
      return;
#endif
    }
    case 20: {  // IQ4_NL: 32 vals / 18B
      alignas(32) float w[32];
      const int nb = K >> 5;
      for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = wrow + size_t(b) * 18;
        const float d = load_f16(bp);
        const uint8_t* qs = bp + 2;
        for (int j = 0; j < 16; ++j) {
          w[j] = kIq4nlLut[qs[j] & 15u];
          w[j + 16] = kIq4nlLut[qs[j] >> 4];
        }
        for (int g = 0; g < m; ++g) xs[g] = xs_base[g] + b * 32;
        dot_f32_multi_scaled(w, 32, d, xs, m, acc);
      }
      return;
    }
    case 23: {  // IQ4_XS: 256 vals / 136B
      alignas(32) float w[32];
      const int nsb = K >> 8;
      for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* bp = wrow + size_t(sb) * 136;
        const float d = load_f16(bp);
        const uint16_t scales_h = load_u16(bp + 2);
        for (int ib = 0; ib < 8; ++ib) {
          const uint8_t sc_l = bp[4 + (ib >> 1)];
          const int ls = int((sc_l >> (4 * (ib & 1))) & 0xfu) | (int((scales_h >> (2 * ib)) & 3u) << 4);
          const float sc = d * float(ls - 32);
          const uint8_t* qs = bp + 8 + 16 * ib;
          for (int j = 0; j < 16; ++j) {
            w[j] = kIq4nlLut[qs[j] & 15u];
            w[j + 16] = kIq4nlLut[qs[j] >> 4];
          }
          for (int g = 0; g < m; ++g) xs[g] = xs_base[g] + sb * 256 + ib * 32;
          dot_f32_multi_scaled(w, 32, sc, xs, m, acc);
        }
      }
      return;
    }
    case 16: {  // IQ2_XXS: 256 vals / 66B
      const int nsb = K >> 8;
#if defined(__AVX2__) && defined(__FMA__)
      const __m256i sbits = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
      const __m256i sbit_f = _mm256_set1_epi32(int(0x80000000u));
      __m256 total[16];
      for (int g = 0; g < m; ++g) total[g] = _mm256_setzero_ps();
      for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* bp = wrow + size_t(sb) * 66;
        const float d = load_f16(bp);
        for (int ib = 0; ib < 8; ++ib) {
          const uint8_t* q2 = bp + 2 + 8 * ib;
          const uint32_t aux32 = load_u32(q2 + 4);
          const __m256 vsc = _mm256_set1_ps(d * (float(aux32 >> 28) + 0.5f) * 0.25f);
          const int col0 = sb * 256 + ib * 32;
          __m256 bsum[16];
          for (int g = 0; g < m; ++g) bsum[g] = _mm256_setzero_ps();
          for (int il = 0; il < 4; ++il) {
            const uint8_t* gv = iq.iq2xxs_grid + int(q2[il]) * 8;
            const int sg = int(iq.ksigns[(aux32 >> (7 * il)) & 127u]);
            __m256i sm = _mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(sg), sbits), sbits), sbit_f);
            __m256 w8 = _mm256_xor_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(gv)))), _mm256_castsi256_ps(sm));
            const int off = col0 + il * 8;
            for (int g = 0; g < m; ++g) bsum[g] = _mm256_fmadd_ps(w8, _mm256_loadu_ps(xs_base[g] + off), bsum[g]);
          }
          for (int g = 0; g < m; ++g) total[g] = _mm256_fmadd_ps(bsum[g], vsc, total[g]);
        }
      }
      for (int g = 0; g < m; ++g) acc[g] = hsum256_ps(total[g]);
      return;
#else
      alignas(32) float w[32];
      for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* bp = wrow + size_t(sb) * 66;
        const float d = load_f16(bp);
        for (int ib = 0; ib < 8; ++ib) {
          const uint8_t* q2 = bp + 2 + 8 * ib;
          const uint32_t aux32 = load_u32(q2 + 4);
          const float sc = d * (float(aux32 >> 28) + 0.5f) * 0.25f;
          for (int il = 0; il < 4; ++il) {
            const uint8_t* gv = iq.iq2xxs_grid + int(q2[il]) * 8;
            const uint8_t signs = iq.ksigns[(aux32 >> (7 * il)) & 127u];
            for (int j = 0; j < 8; ++j) {
              float v = float(gv[j]);
              w[il * 8 + j] = (signs & (1u << j)) ? -v : v;
            }
          }
          for (int g = 0; g < m; ++g) xs[g] = xs_base[g] + sb * 256 + ib * 32;
          dot_f32_multi_scaled(w, 32, sc, xs, m, acc);
        }
      }
      return;
#endif
    }
    case 17: {  // IQ2_XS: 256 vals / 74B
      const int nsb = K >> 8;
#if defined(__AVX2__) && defined(__FMA__)
      const __m256i sbits = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
      const __m256i sbit_f = _mm256_set1_epi32(int(0x80000000u));
      __m256 total[16];
      for (int g = 0; g < m; ++g) total[g] = _mm256_setzero_ps();
      for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* bp = wrow + size_t(sb) * 74;
        const float d = load_f16(bp);
        for (int ib = 0; ib < 8; ++ib) {
          const uint8_t scb = bp[66 + ib];
          for (int half = 0; half < 2; ++half) {
            const __m256 vsc = _mm256_set1_ps(d * (float((scb >> (4 * half)) & 0xfu) + 0.5f) * 0.25f);
            const int col0 = sb * 256 + ib * 32 + half * 16;
            __m256 bsum[16];
            for (int g = 0; g < m; ++g) bsum[g] = _mm256_setzero_ps();
            for (int t = 0; t < 2; ++t) {
              const int lane = ib * 4 + half * 2 + t;
              const uint16_t q2 = load_u16(bp + 2 + 2 * lane);
              const uint8_t* gv = iq.iq2xs_grid + int(q2 & 0x1ffu) * 8;
              const int sg = int(iq.ksigns[q2 >> 9]);
              __m256i sm = _mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(sg), sbits), sbits), sbit_f);
              __m256 w8 = _mm256_xor_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(gv)))), _mm256_castsi256_ps(sm));
              const int off = col0 + t * 8;
              for (int g = 0; g < m; ++g) bsum[g] = _mm256_fmadd_ps(w8, _mm256_loadu_ps(xs_base[g] + off), bsum[g]);
            }
            for (int g = 0; g < m; ++g) total[g] = _mm256_fmadd_ps(bsum[g], vsc, total[g]);
          }
        }
      }
      for (int g = 0; g < m; ++g) acc[g] = hsum256_ps(total[g]);
      return;
#else
      alignas(32) float w[16];
      for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* bp = wrow + size_t(sb) * 74;
        const float d = load_f16(bp);
        for (int ib = 0; ib < 8; ++ib) {
          const uint8_t scb = bp[66 + ib];
          for (int half = 0; half < 2; ++half) {
            const float sc = d * (float((scb >> (4 * half)) & 0xfu) + 0.5f) * 0.25f;
            for (int t = 0; t < 2; ++t) {
              const int lane = ib * 4 + half * 2 + t;
              const uint16_t q2 = load_u16(bp + 2 + 2 * lane);
              const uint8_t* gv = iq.iq2xs_grid + int(q2 & 0x1ffu) * 8;
              const uint8_t signs = iq.ksigns[q2 >> 9];
              for (int j = 0; j < 8; ++j) {
                float v = float(gv[j]);
                w[t * 8 + j] = (signs & (1u << j)) ? -v : v;
              }
            }
            for (int g = 0; g < m; ++g) xs[g] = xs_base[g] + sb * 256 + ib * 32 + half * 16;
            dot_f32_multi_scaled(w, 16, sc, xs, m, acc);
          }
        }
      }
      return;
#endif
    }
    case 29: {  // IQ1_M: 256 vals / 56B
      const int nsb = K >> 8;
      const int8_t* grid = reinterpret_cast<const int8_t*>(iq.iq1s_grid);
#if defined(__AVX2__) && defined(__FMA__)
      const __m256 v8 = _mm256_set1_ps(8.f);
      __m256 total[16];
      for (int g = 0; g < m; ++g) total[g] = _mm256_setzero_ps();
      for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* bp = wrow + size_t(sb) * 56;
        const uint16_t sc0 = load_u16(bp + 48);
        const uint16_t sc1 = load_u16(bp + 50);
        const uint16_t sc2 = load_u16(bp + 52);
        const uint16_t sc3 = load_u16(bp + 54);
        const uint16_t base_bits =
            uint16_t((sc0 >> 12) | ((sc1 >> 8) & 0x00f0u) | ((sc2 >> 4) & 0x0f00u) | (sc3 & 0xf000u));
        const float d = f16_bits_to_f32(base_bits);
        const uint16_t scs[4] = {sc0, sc1, sc2, sc3};
        for (int ib16 = 0; ib16 < 16; ++ib16) {
          const uint16_t sc_sel = scs[ib16 >> 2];
          const __m256 vsc = _mm256_set1_ps(d * (2.f * float((sc_sel >> (3 * (ib16 & 3))) & 7u) + 1.f) * 0.125f);
          const uint8_t qh = bp[32 + ib16];
          const int col0 = sb * 256 + ib16 * 16;
          const int idx0 = int(bp[ib16 * 2]) | (int(qh & 7u) << 8);
          const int idx1 = int(bp[ib16 * 2 + 1]) | (int((qh >> 4) & 7u) << 8);
          const __m256 vd0 = _mm256_set1_ps((qh & 8u) ? -9.f : -7.f);
          const __m256 vd1 = _mm256_set1_ps((qh & 0x80u) ? -9.f : -7.f);
          const __m256 g0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(grid + idx0 * 8))));
          const __m256 g1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(grid + idx1 * 8))));
          const __m256 w0 = _mm256_fmadd_ps(g0, v8, vd0);
          const __m256 w1 = _mm256_fmadd_ps(g1, v8, vd1);
          for (int g = 0; g < m; ++g) {
            const float* xb = xs_base[g] + col0;
            __m256 bsum = _mm256_mul_ps(w0, _mm256_loadu_ps(xb));
            bsum = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb + 8), bsum);
            total[g] = _mm256_fmadd_ps(bsum, vsc, total[g]);
          }
        }
      }
      for (int g = 0; g < m; ++g) acc[g] = hsum256_ps(total[g]);
      return;
#else
      alignas(32) float w[16];
      for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* bp = wrow + size_t(sb) * 56;
        const uint16_t sc0 = load_u16(bp + 48);
        const uint16_t sc1 = load_u16(bp + 50);
        const uint16_t sc2 = load_u16(bp + 52);
        const uint16_t sc3 = load_u16(bp + 54);
        const uint16_t base_bits =
            uint16_t((sc0 >> 12) | ((sc1 >> 8) & 0x00f0u) | ((sc2 >> 4) & 0x0f00u) | (sc3 & 0xf000u));
        const float d = f16_bits_to_f32(base_bits);
        const uint16_t scs[4] = {sc0, sc1, sc2, sc3};
        for (int ib16 = 0; ib16 < 16; ++ib16) {
          const uint16_t sc_sel = scs[ib16 >> 2];
          const float sc = d * (2.f * float((sc_sel >> (3 * (ib16 & 3))) & 7u) + 1.f) * 0.125f;
          const uint8_t qh = bp[32 + ib16];
          for (int t = 0; t < 2; ++t) {
            const int lane = ib16 * 2 + t;
            const uint32_t nib = (qh >> (4 * t)) & 0xfu;
            const int idx = int(bp[lane]) | (int(nib & 7u) << 8);
            const float delta = (nib & 8u) ? -9.f : -7.f;
            const int8_t* gv = grid + idx * 8;
            for (int j = 0; j < 8; ++j) w[t * 8 + j] = float(int(gv[j]) * 8) + delta;
          }
          for (int g = 0; g < m; ++g) xs[g] = xs_base[g] + sb * 256 + ib16 * 16;
          dot_f32_multi_scaled(w, 16, sc, xs, m, acc);
        }
      }
      return;
#endif
    }
    case 19: {  // IQ1_S: 256 vals / 50B — HOT PATH for dondon-XXS, UD-IQ1_M, UD-Q2_K_XL!
      const int nsb = K >> 8;
      const int8_t* grid = reinterpret_cast<const int8_t*>(iq.iq1s_grid);
#if defined(__AVX2__) && defined(__FMA__)
      const __m256 v8 = _mm256_set1_ps(8.f);
      __m256 total[16];
      for (int g = 0; g < m; ++g) total[g] = _mm256_setzero_ps();
      for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* bp = wrow + size_t(sb) * 50;
        const float d = load_f16(bp);
        for (int ib = 0; ib < 8; ++ib) {
          const uint16_t qh = load_u16(bp + 34 + 2 * ib);
          const __m256 vdelta = _mm256_set1_ps((qh & 0x8000u) ? -9.f : -7.f);
          const __m256 vsc = _mm256_set1_ps(d * (2.f * float((qh >> 12) & 7u) + 1.f) * 0.125f);
          const int col0 = sb * 256 + ib * 32;
          const int idx0 = int(bp[2 + ib * 4 + 0]) | (((int(qh) >> 0) & 7) << 8);
          const int idx1 = int(bp[2 + ib * 4 + 1]) | (((int(qh) >> 3) & 7) << 8);
          const int idx2 = int(bp[2 + ib * 4 + 2]) | (((int(qh) >> 6) & 7) << 8);
          const int idx3 = int(bp[2 + ib * 4 + 3]) | (((int(qh) >> 9) & 7) << 8);
          const __m256 g0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(grid + idx0 * 8))));
          const __m256 g1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(grid + idx1 * 8))));
          const __m256 g2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(grid + idx2 * 8))));
          const __m256 g3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(grid + idx3 * 8))));
          for (int g = 0; g < m; ++g) {
            const float* xb = xs_base[g] + col0;
            const __m256 x0 = _mm256_loadu_ps(xb + 0);
            const __m256 x1 = _mm256_loadu_ps(xb + 8);
            const __m256 x2 = _mm256_loadu_ps(xb + 16);
            const __m256 x3 = _mm256_loadu_ps(xb + 24);
            __m256 gs = _mm256_mul_ps(g0, x0);
            gs = _mm256_fmadd_ps(g1, x1, gs);
            gs = _mm256_fmadd_ps(g2, x2, gs);
            gs = _mm256_fmadd_ps(g3, x3, gs);
            __m256 xs_sum = _mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3));
            __m256 bsum = _mm256_fmadd_ps(gs, v8, _mm256_mul_ps(xs_sum, vdelta));
            total[g] = _mm256_fmadd_ps(bsum, vsc, total[g]);
          }
        }
      }
      for (int g = 0; g < m; ++g) acc[g] = hsum256_ps(total[g]);
      return;
#else
      alignas(32) float w[32];
      for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* bp = wrow + size_t(sb) * 50;
        const float d = load_f16(bp);
        for (int ib = 0; ib < 8; ++ib) {
          const uint16_t qh = load_u16(bp + 34 + 2 * ib);
          const float delta = (qh & 0x8000u) ? -9.f : -7.f;
          const float sc = d * (2.f * float((qh >> 12) & 7u) + 1.f) * 0.125f;
          for (int il = 0; il < 4; ++il) {
            const int lane = ib * 4 + il;
            const int idx = int(bp[2 + lane]) | (((int(qh) >> (3 * il)) & 7) << 8);
            const int8_t* gv = grid + idx * 8;
            for (int j = 0; j < 8; ++j) w[il * 8 + j] = float(int(gv[j]) * 8) + delta;
          }
          for (int g = 0; g < m; ++g) xs[g] = xs_base[g] + sb * 256 + ib * 32;
          dot_f32_multi_scaled(w, 32, sc, xs, m, acc);
        }
      }
      return;
#endif
    }
    case 22: {  // IQ2_S: 256 vals / 82B
      const int nsb = K >> 8;
#if defined(__AVX2__) && defined(__FMA__)
      const __m256i sbits = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
      const __m256i sbit_f = _mm256_set1_epi32(int(0x80000000u));
      __m256 total[16];
      for (int g = 0; g < m; ++g) total[g] = _mm256_setzero_ps();
      for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* bp = wrow + size_t(sb) * 82;
        const float d = load_f16(bp);
        for (int ib = 0; ib < 8; ++ib) {
          const int qh = int(bp[66 + ib]);
          const uint8_t scb = bp[74 + ib];
          for (int half = 0; half < 2; ++half) {
            const __m256 vsc = _mm256_set1_ps(d * (float((scb >> (4 * half)) & 0xfu) + 0.5f) * 0.25f);
            const int col0 = sb * 256 + ib * 32 + half * 16;
            __m256 bsum[16];
            for (int g = 0; g < m; ++g) bsum[g] = _mm256_setzero_ps();
            for (int t = 0; t < 2; ++t) {
              const int il = half * 2 + t;
              const int lane = ib * 4 + il;
              const int idx = int(bp[2 + lane]) | (((qh >> (2 * il)) & 3) << 8);
              const int sg = int(bp[34 + lane]);
              const uint8_t* gv = iq.iq2s_grid + idx * 8;
              __m256i sm = _mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(sg), sbits), sbits), sbit_f);
              __m256 w8 = _mm256_xor_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(gv)))), _mm256_castsi256_ps(sm));
              const int off = col0 + t * 8;
              for (int g = 0; g < m; ++g) bsum[g] = _mm256_fmadd_ps(w8, _mm256_loadu_ps(xs_base[g] + off), bsum[g]);
            }
            for (int g = 0; g < m; ++g) total[g] = _mm256_fmadd_ps(bsum[g], vsc, total[g]);
          }
        }
      }
      for (int g = 0; g < m; ++g) acc[g] = hsum256_ps(total[g]);
      return;
#else
      alignas(32) float w[16];
      for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* bp = wrow + size_t(sb) * 82;
        const float d = load_f16(bp);
        for (int ib = 0; ib < 8; ++ib) {
          const int qh = int(bp[66 + ib]);
          const uint8_t scb = bp[74 + ib];
          for (int half = 0; half < 2; ++half) {
            const float sc = d * (float((scb >> (4 * half)) & 0xfu) + 0.5f) * 0.25f;
            for (int t = 0; t < 2; ++t) {
              const int il = half * 2 + t;
              const int lane = ib * 4 + il;
              const int idx = int(bp[2 + lane]) | (((qh >> (2 * il)) & 3) << 8);
              const uint8_t signs = bp[34 + lane];
              const uint8_t* gv = iq.iq2s_grid + idx * 8;
              for (int j = 0; j < 8; ++j) {
                float v = float(gv[j]);
                w[t * 8 + j] = (signs & (1u << j)) ? -v : v;
              }
            }
            for (int g = 0; g < m; ++g) xs[g] = xs_base[g] + sb * 256 + ib * 32 + half * 16;
            dot_f32_multi_scaled(w, 16, sc, xs, m, acc);
          }
        }
      }
      return;
#endif
    }
    case 18: {  // IQ3_XXS: 256 vals / 98B
      alignas(32) float w[32];
      const int nsb = K >> 8;
      for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* bp = wrow + size_t(sb) * 98;
        const float d = load_f16(bp);
        for (int ib = 0; ib < 8; ++ib) {
          const uint32_t aux = load_u32(bp + 66 + 4 * ib);
          const float sc = d * (float(aux >> 28) + 0.5f) * 0.5f;
          for (int il = 0; il < 4; ++il) {
            const int lane = ib * 4 + il;
            const uint8_t signs = iq.ksigns[(aux >> (7 * il)) & 127u];
            const uint8_t* g1 = iq.iq3xxs_grid + int(bp[2 + 2 * lane]) * 4;
            const uint8_t* g2 = iq.iq3xxs_grid + int(bp[2 + 2 * lane + 1]) * 4;
            for (int j = 0; j < 4; ++j) {
              float v0 = float(g1[j]), v1 = float(g2[j]);
              w[il * 8 + j] = (signs & (1u << j)) ? -v0 : v0;
              w[il * 8 + j + 4] = (signs & (1u << (j + 4))) ? -v1 : v1;
            }
          }
          for (int g = 0; g < m; ++g) xs[g] = xs_base[g] + sb * 256 + ib * 32;
          dot_f32_multi_scaled(w, 32, sc, xs, m, acc);
        }
      }
      return;
    }
    case 21: {  // IQ3_S: 256 vals / 110B
      alignas(32) float w[32];
      const int nsb = K >> 8;
      for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* bp = wrow + size_t(sb) * 110;
        const float d = load_f16(bp);
        for (int ib = 0; ib < 8; ++ib) {
          const int qh = int(bp[66 + ib]);
          const uint8_t scb = bp[106 + (ib >> 1)];
          const float sc = d * float(1 + 2 * int((scb >> (4 * (ib & 1))) & 0xfu));
          for (int il = 0; il < 4; ++il) {
            const int lane = ib * 4 + il;
            const int idx1 = int(bp[2 + 2 * lane]) | ((qh << (8 - 2 * il)) & 0x100);
            const int idx2 = int(bp[2 + 2 * lane + 1]) | ((qh << (7 - 2 * il)) & 0x100);
            const uint8_t signs = bp[74 + lane];
            const uint8_t* g1 = iq.iq3s_grid + idx1 * 4;
            const uint8_t* g2 = iq.iq3s_grid + idx2 * 4;
            for (int j = 0; j < 4; ++j) {
              float v0 = float(g1[j]), v1 = float(g2[j]);
              w[il * 8 + j] = (signs & (1u << j)) ? -v0 : v0;
              w[il * 8 + j + 4] = (signs & (1u << (j + 4))) ? -v1 : v1;
            }
          }
          for (int g = 0; g < m; ++g) xs[g] = xs_base[g] + sb * 256 + ib * 32;
          dot_f32_multi_scaled(w, 32, sc, xs, m, acc);
        }
      }
      return;
    }
    default:
      return;
  }
}

// Fast multi-row simultaneous AVX2 GEMV for m == 1 (reuses x registers across 2-4 rows + FP32 LUTs + sign LUT!)
static inline void gguf_rows_dot_m1(int qtype, const uint8_t* __restrict__ wbase, int row_bytes,
                                    int r0, int r1, int K, const float* __restrict__ x,
                                    float* __restrict__ out, const IqTables& iq) {
#if defined(__AVX2__) && defined(__FMA__)
  if (qtype == 40) {  // NVFP4: 4-row simultaneous AVX2 using vpermps + sign bit (no vcvtdq2ps / pshufb!)
    const int nb = K >> 6;
    const __m256 v_mag = _mm256_setr_ps(0.f, 1.f, 2.f, 3.f, 4.f, 6.f, 8.f, 12.f);
    const __m256i mask15 = _mm256_set1_epi32(15);
    const __m256i signbit = _mm256_set1_epi32(int(0x80000000u));
    int r = r0;
    for (; r + 4 <= r1; r += 4) {
      const uint8_t* wr0 = wbase + size_t(r + 0) * row_bytes;
      const uint8_t* wr1 = wbase + size_t(r + 1) * row_bytes;
      const uint8_t* wr2 = wbase + size_t(r + 2) * row_bytes;
      const uint8_t* wr3 = wbase + size_t(r + 3) * row_bytes;
      __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
      __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
      for (int b = 0; b < nb; ++b) {
        const float* xb = x + b * 64;
        const size_t boff = size_t(b) * 36;
        auto do_sub = [&](const uint8_t* bp, int sub, __m256 xa, __m256 xb_, __m256& s) {
          const __m256i q8 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(bp + 4 + sub * 8)));
          const __m256i hi = _mm256_srli_epi32(q8, 4);
          const __m256 wlo = _mm256_xor_ps(
              _mm256_permutevar8x32_ps(v_mag, q8),
              _mm256_castsi256_ps(_mm256_and_si256(_mm256_slli_epi32(q8, 28), signbit)));
          const __m256 whi = _mm256_xor_ps(
              _mm256_permutevar8x32_ps(v_mag, hi),
              _mm256_castsi256_ps(_mm256_and_si256(_mm256_slli_epi32(q8, 24), signbit)));
          __m256 p = _mm256_mul_ps(wlo, xa);
          p = _mm256_fmadd_ps(whi, xb_, p);
          s = _mm256_fmadd_ps(p, _mm256_set1_ps(ue4m3_half(bp[sub])), s);
        };
        for (int sub = 0; sub < 4; ++sub) {
          const __m256 xa = _mm256_loadu_ps(xb + sub * 16);
          const __m256 xb_ = _mm256_loadu_ps(xb + sub * 16 + 8);
          do_sub(wr0 + boff, sub, xa, xb_, s0);
          do_sub(wr1 + boff, sub, xa, xb_, s1);
          do_sub(wr2 + boff, sub, xa, xb_, s2);
          do_sub(wr3 + boff, sub, xa, xb_, s3);
        }
      }
      out[r + 0] = hsum256_ps(s0);
      out[r + 1] = hsum256_ps(s1);
      out[r + 2] = hsum256_ps(s2);
      out[r + 3] = hsum256_ps(s3);
    }
    const float* xs[1] = {x};
    for (; r < r1; ++r) {
      float acc[1];
      gguf_row_dot_multi(40, wbase + size_t(r) * row_bytes, K, xs, 1, acc, iq);
      out[r] = acc[0];
    }
    return;
  }
  if (qtype == 41) {  // Q1_0: 2-row simultaneous AVX2 via 8 KiB L1D sign-flip LUT (vxorps + vaddps — 4x faster!)
    const int nb = K >> 7;
    int r = r0;
    for (; r + 2 <= r1; r += 2) {
      const uint8_t* wr0 = wbase + size_t(r + 0) * row_bytes;
      const uint8_t* wr1 = wbase + size_t(r + 1) * row_bytes;
      __m256 tot0 = _mm256_setzero_ps(), tot1 = _mm256_setzero_ps();
      for (int b = 0; b < nb; ++b) {
        const uint8_t* bp0 = wr0 + size_t(b) * 18;
        const uint8_t* bp1 = wr1 + size_t(b) * 18;
        const __m256 vd0 = _mm256_set1_ps(load_f16(bp0));
        const __m256 vd1 = _mm256_set1_ps(load_f16(bp1));
        const uint8_t* qs0 = bp0 + 2;
        const uint8_t* qs1 = bp1 + 2;
        const float* xb = x + b * 128;
        __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
        for (int j = 0; j < 16; ++j) {
          const __m256 xv = _mm256_loadu_ps(xb + j * 8);
          s0 = _mm256_add_ps(s0, _mm256_xor_ps(xv, _mm256_load_ps(sign8_mask_ptr(qs0[j] ^ 0xffu))));
          s1 = _mm256_add_ps(s1, _mm256_xor_ps(xv, _mm256_load_ps(sign8_mask_ptr(qs1[j] ^ 0xffu))));
        }
        tot0 = _mm256_fmadd_ps(s0, vd0, tot0);
        tot1 = _mm256_fmadd_ps(s1, vd1, tot1);
      }
      out[r + 0] = hsum256_ps(tot0);
      out[r + 1] = hsum256_ps(tot1);
    }
    const float* xs[1] = {x};
    for (; r < r1; ++r) {
      float acc[1];
      gguf_row_dot_multi(41, wbase + size_t(r) * row_bytes, K, xs, 1, acc, iq);
      out[r] = acc[0];
    }
    return;
  }
  if (qtype == 19) {  // IQ1_S: 2-row simultaneous AVX2 using pre-converted FP32 grid + 8*sum(g*x) + delta*sum(x)
    const int nsb = K >> 8;
    const float* grid_f = iq_float_luts().get_iq1s(iq.iq1s_grid);
    const __m256 v8 = _mm256_set1_ps(8.f);
    int r = r0;
    for (; r + 2 <= r1; r += 2) {
      const uint8_t* wr0 = wbase + size_t(r + 0) * row_bytes;
      const uint8_t* wr1 = wbase + size_t(r + 1) * row_bytes;
      __m256 tot0 = _mm256_setzero_ps(), tot1 = _mm256_setzero_ps();
      for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* bp0 = wr0 + size_t(sb) * 50;
        const uint8_t* bp1 = wr1 + size_t(sb) * 50;
        const float d0 = load_f16(bp0);
        const float d1 = load_f16(bp1);
        for (int ib = 0; ib < 8; ++ib) {
          const float* xb = x + sb * 256 + ib * 32;
          const __m256 x0 = _mm256_loadu_ps(xb + 0);
          const __m256 x1 = _mm256_loadu_ps(xb + 8);
          const __m256 x2 = _mm256_loadu_ps(xb + 16);
          const __m256 x3 = _mm256_loadu_ps(xb + 24);
          const __m256 xsum = _mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3));
          auto do_row = [&](const uint8_t* bp, float d, __m256& tot) {
            const uint16_t qh = load_u16(bp + 34 + 2 * ib);
            const __m256 vdelta = _mm256_set1_ps((qh & 0x8000u) ? -9.f : -7.f);
            const __m256 vsc = _mm256_set1_ps(d * (2.f * float((qh >> 12) & 7u) + 1.f) * 0.125f);
            const int i0 = int(bp[2 + ib * 4 + 0]) | (((int(qh) >> 0) & 7) << 8);
            const int i1 = int(bp[2 + ib * 4 + 1]) | (((int(qh) >> 3) & 7) << 8);
            const int i2 = int(bp[2 + ib * 4 + 2]) | (((int(qh) >> 6) & 7) << 8);
            const int i3 = int(bp[2 + ib * 4 + 3]) | (((int(qh) >> 9) & 7) << 8);
            __m256 gs = _mm256_mul_ps(_mm256_load_ps(grid_f + i0 * 8), x0);
            gs = _mm256_fmadd_ps(_mm256_load_ps(grid_f + i1 * 8), x1, gs);
            gs = _mm256_fmadd_ps(_mm256_load_ps(grid_f + i2 * 8), x2, gs);
            gs = _mm256_fmadd_ps(_mm256_load_ps(grid_f + i3 * 8), x3, gs);
            __m256 bsum = _mm256_fmadd_ps(gs, v8, _mm256_mul_ps(xsum, vdelta));
            tot = _mm256_fmadd_ps(bsum, vsc, tot);
          };
          do_row(bp0, d0, tot0);
          do_row(bp1, d1, tot1);
        }
      }
      out[r + 0] = hsum256_ps(tot0);
      out[r + 1] = hsum256_ps(tot1);
    }
    const float* xs[1] = {x};
    for (; r < r1; ++r) {
      float acc[1];
      gguf_row_dot_multi(19, wbase + size_t(r) * row_bytes, K, xs, 1, acc, iq);
      out[r] = acc[0];
    }
    return;
  }
  if (qtype == 17) {  // IQ2_XS: 2-row simultaneous AVX2 using L1D FP32 grid (16KiB) + L1D sign LUT (8KiB)
    const int nsb = K >> 8;
    const float* grid_f = iq_float_luts().get_iq2xs(iq.iq2xs_grid);
    int r = r0;
    for (; r + 2 <= r1; r += 2) {
      const uint8_t* wr0 = wbase + size_t(r + 0) * row_bytes;
      const uint8_t* wr1 = wbase + size_t(r + 1) * row_bytes;
      __m256 tot0 = _mm256_setzero_ps(), tot1 = _mm256_setzero_ps();
      for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* bp0 = wr0 + size_t(sb) * 74;
        const uint8_t* bp1 = wr1 + size_t(sb) * 74;
        const float d0 = load_f16(bp0);
        const float d1 = load_f16(bp1);
        for (int ib = 0; ib < 8; ++ib) {
          const uint8_t sc0 = bp0[66 + ib], sc1 = bp1[66 + ib];
          for (int half = 0; half < 2; ++half) {
            const float* xb = x + sb * 256 + ib * 32 + half * 16;
            const __m256 x0 = _mm256_loadu_ps(xb);
            const __m256 x1 = _mm256_loadu_ps(xb + 8);
            const int l0 = ib * 4 + half * 2;
            auto do_row = [&](const uint8_t* bp, float d, uint8_t scb, __m256& tot) {
              const __m256 vsc = _mm256_set1_ps(d * (float((scb >> (4 * half)) & 0xfu) + 0.5f) * 0.25f);
              const uint16_t q0 = load_u16(bp + 2 + 2 * l0);
              const uint16_t q1 = load_u16(bp + 4 + 2 * l0);
              const __m256 w0 = _mm256_xor_ps(_mm256_load_ps(grid_f + (q0 & 0x1ffu) * 8),
                                              _mm256_load_ps(sign8_mask_ptr(iq.ksigns[q0 >> 9])));
              const __m256 w1 = _mm256_xor_ps(_mm256_load_ps(grid_f + (q1 & 0x1ffu) * 8),
                                              _mm256_load_ps(sign8_mask_ptr(iq.ksigns[q1 >> 9])));
              tot = _mm256_fmadd_ps(_mm256_fmadd_ps(w1, x1, _mm256_mul_ps(w0, x0)), vsc, tot);
            };
            do_row(bp0, d0, sc0, tot0);
            do_row(bp1, d1, sc1, tot1);
          }
        }
      }
      out[r + 0] = hsum256_ps(tot0);
      out[r + 1] = hsum256_ps(tot1);
    }
    const float* xs[1] = {x};
    for (; r < r1; ++r) {
      float acc[1];
      gguf_row_dot_multi(17, wbase + size_t(r) * row_bytes, K, xs, 1, acc, iq);
      out[r] = acc[0];
    }
    return;
  }
  if (qtype == 16) {  // IQ2_XXS: 2-row simultaneous AVX2 using L1D FP32 grid (8KiB) + L1D sign LUT
    const int nsb = K >> 8;
    const float* grid_f = iq_float_luts().get_iq2xxs(iq.iq2xxs_grid);
    int r = r0;
    for (; r + 2 <= r1; r += 2) {
      const uint8_t* wr0 = wbase + size_t(r + 0) * row_bytes;
      const uint8_t* wr1 = wbase + size_t(r + 1) * row_bytes;
      __m256 tot0 = _mm256_setzero_ps(), tot1 = _mm256_setzero_ps();
      for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* bp0 = wr0 + size_t(sb) * 66;
        const uint8_t* bp1 = wr1 + size_t(sb) * 66;
        const float d0 = load_f16(bp0), d1 = load_f16(bp1);
        for (int ib = 0; ib < 8; ++ib) {
          const float* xb = x + sb * 256 + ib * 32;
          const __m256 x0 = _mm256_loadu_ps(xb + 0), x1 = _mm256_loadu_ps(xb + 8);
          const __m256 x2 = _mm256_loadu_ps(xb + 16), x3 = _mm256_loadu_ps(xb + 24);
          auto do_row = [&](const uint8_t* bp, float d, __m256& tot) {
            const uint8_t* q2 = bp + 2 + 8 * ib;
            const uint32_t aux = load_u32(q2 + 4);
            const __m256 vsc = _mm256_set1_ps(d * (float(aux >> 28) + 0.5f) * 0.25f);
            __m256 w0 = _mm256_xor_ps(_mm256_load_ps(grid_f + int(q2[0]) * 8), _mm256_load_ps(sign8_mask_ptr(iq.ksigns[(aux >> 0) & 127u])));
            __m256 w1 = _mm256_xor_ps(_mm256_load_ps(grid_f + int(q2[1]) * 8), _mm256_load_ps(sign8_mask_ptr(iq.ksigns[(aux >> 7) & 127u])));
            __m256 w2 = _mm256_xor_ps(_mm256_load_ps(grid_f + int(q2[2]) * 8), _mm256_load_ps(sign8_mask_ptr(iq.ksigns[(aux >> 14) & 127u])));
            __m256 w3 = _mm256_xor_ps(_mm256_load_ps(grid_f + int(q2[3]) * 8), _mm256_load_ps(sign8_mask_ptr(iq.ksigns[(aux >> 21) & 127u])));
            __m256 bs = _mm256_fmadd_ps(w1, x1, _mm256_mul_ps(w0, x0));
            bs = _mm256_fmadd_ps(w2, x2, bs);
            bs = _mm256_fmadd_ps(w3, x3, bs);
            tot = _mm256_fmadd_ps(bs, vsc, tot);
          };
          do_row(bp0, d0, tot0);
          do_row(bp1, d1, tot1);
        }
      }
      out[r + 0] = hsum256_ps(tot0);
      out[r + 1] = hsum256_ps(tot1);
    }
    const float* xs[1] = {x};
    for (; r < r1; ++r) {
      float acc[1];
      gguf_row_dot_multi(16, wbase + size_t(r) * row_bytes, K, xs, 1, acc, iq);
      out[r] = acc[0];
    }
    return;
  }
  if (qtype == 22) {  // IQ2_S: 2-row simultaneous AVX2 using FP32 grid + sign LUT
    const int nsb = K >> 8;
    const float* grid_f = iq_float_luts().get_iq2s(iq.iq2s_grid);
    int r = r0;
    for (; r + 2 <= r1; r += 2) {
      const uint8_t* wr0 = wbase + size_t(r + 0) * row_bytes;
      const uint8_t* wr1 = wbase + size_t(r + 1) * row_bytes;
      __m256 tot0 = _mm256_setzero_ps(), tot1 = _mm256_setzero_ps();
      for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* bp0 = wr0 + size_t(sb) * 82;
        const uint8_t* bp1 = wr1 + size_t(sb) * 82;
        const float d0 = load_f16(bp0), d1 = load_f16(bp1);
        for (int ib = 0; ib < 8; ++ib) {
          const int qh0 = int(bp0[66 + ib]), qh1 = int(bp1[66 + ib]);
          const uint8_t sc0 = bp0[74 + ib], sc1 = bp1[74 + ib];
          for (int half = 0; half < 2; ++half) {
            const float* xb = x + sb * 256 + ib * 32 + half * 16;
            const __m256 x0 = _mm256_loadu_ps(xb), x1 = _mm256_loadu_ps(xb + 8);
            const int il0 = half * 2, l0 = ib * 4 + il0;
            auto do_row = [&](const uint8_t* bp, float d, int qh, uint8_t scb, __m256& tot) {
              const __m256 vsc = _mm256_set1_ps(d * (float((scb >> (4 * half)) & 0xfu) + 0.5f) * 0.25f);
              const int i0 = int(bp[2 + l0]) | (((qh >> (2 * il0)) & 3) << 8);
              const int i1 = int(bp[3 + l0]) | (((qh >> (2 * il0 + 2)) & 3) << 8);
              const __m256 w0 = _mm256_xor_ps(_mm256_load_ps(grid_f + i0 * 8), _mm256_load_ps(sign8_mask_ptr(bp[34 + l0])));
              const __m256 w1 = _mm256_xor_ps(_mm256_load_ps(grid_f + i1 * 8), _mm256_load_ps(sign8_mask_ptr(bp[35 + l0])));
              tot = _mm256_fmadd_ps(_mm256_fmadd_ps(w1, x1, _mm256_mul_ps(w0, x0)), vsc, tot);
            };
            do_row(bp0, d0, qh0, sc0, tot0);
            do_row(bp1, d1, qh1, sc1, tot1);
          }
        }
      }
      out[r + 0] = hsum256_ps(tot0);
      out[r + 1] = hsum256_ps(tot1);
    }
    const float* xs[1] = {x};
    for (; r < r1; ++r) {
      float acc[1];
      gguf_row_dot_multi(22, wbase + size_t(r) * row_bytes, K, xs, 1, acc, iq);
      out[r] = acc[0];
    }
    return;
  }
  if (qtype == 42) {  // Q2_0: 2-row simultaneous AVX2 reusing x & eliminating (q-1) via sum(q*x) - sum(x)
    const int nb = K >> 6;
    const __m256i sh_vec = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    const __m256i mask3 = _mm256_set1_epi32(3);
    int r = r0;
    for (; r + 2 <= r1; r += 2) {
      const uint8_t* wr0 = wbase + size_t(r + 0) * row_bytes;
      const uint8_t* wr1 = wbase + size_t(r + 1) * row_bytes;
      __m256 tot0 = _mm256_setzero_ps(), tot1 = _mm256_setzero_ps();
      for (int b = 0; b < nb; ++b) {
        const uint8_t* bp0 = wr0 + size_t(b) * 18;
        const uint8_t* bp1 = wr1 + size_t(b) * 18;
        const __m256 vd0 = _mm256_set1_ps(load_f16(bp0));
        const __m256 vd1 = _mm256_set1_ps(load_f16(bp1));
        const uint8_t* qs0 = bp0 + 2;
        const uint8_t* qs1 = bp1 + 2;
        const float* xb = x + b * 64;
        __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps(), xsum = _mm256_setzero_ps();
        for (int j = 0; j < 16; j += 2) {
          const __m256 xv = _mm256_loadu_ps(xb + j * 4);
          xsum = _mm256_add_ps(xsum, xv);
          const uint32_t u0 = uint32_t(qs0[j]) | (uint32_t(qs0[j + 1]) << 8);
          const uint32_t u1 = uint32_t(qs1[j]) | (uint32_t(qs1[j + 1]) << 8);
          __m256 q0 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(int(u0)), sh_vec), mask3));
          __m256 q1 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(int(u1)), sh_vec), mask3));
          s0 = _mm256_fmadd_ps(q0, xv, s0);
          s1 = _mm256_fmadd_ps(q1, xv, s1);
        }
        tot0 = _mm256_fmadd_ps(_mm256_sub_ps(s0, xsum), vd0, tot0);
        tot1 = _mm256_fmadd_ps(_mm256_sub_ps(s1, xsum), vd1, tot1);
      }
      out[r + 0] = hsum256_ps(tot0);
      out[r + 1] = hsum256_ps(tot1);
    }
    const float* xs[1] = {x};
    for (; r < r1; ++r) {
      float acc[1];
      gguf_row_dot_multi(42, wbase + size_t(r) * row_bytes, K, xs, 1, acc, iq);
      out[r] = acc[0];
    }
    return;
  }
  if (qtype == 29) {  // IQ1_M: 2-row simultaneous AVX2 using pre-converted FP32 grid
    const int nsb = K >> 8;
    const float* grid_f = iq_float_luts().get_iq1s(iq.iq1s_grid);
    const __m256 v8 = _mm256_set1_ps(8.f);
    int r = r0;
    for (; r + 2 <= r1; r += 2) {
      const uint8_t* wr0 = wbase + size_t(r + 0) * row_bytes;
      const uint8_t* wr1 = wbase + size_t(r + 1) * row_bytes;
      __m256 tot0 = _mm256_setzero_ps(), tot1 = _mm256_setzero_ps();
      for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* bp0 = wr0 + size_t(sb) * 56;
        const uint8_t* bp1 = wr1 + size_t(sb) * 56;
        const uint16_t s00 = load_u16(bp0 + 48), s01 = load_u16(bp0 + 50), s02 = load_u16(bp0 + 52), s03 = load_u16(bp0 + 54);
        const uint16_t s10 = load_u16(bp1 + 48), s11 = load_u16(bp1 + 50), s12 = load_u16(bp1 + 52), s13 = load_u16(bp1 + 54);
        const float d0 = f16_bits_to_f32(uint16_t((s00 >> 12) | ((s01 >> 8) & 0x00f0u) | ((s02 >> 4) & 0x0f00u) | (s03 & 0xf000u)));
        const float d1 = f16_bits_to_f32(uint16_t((s10 >> 12) | ((s11 >> 8) & 0x00f0u) | ((s12 >> 4) & 0x0f00u) | (s13 & 0xf000u)));
        const uint16_t scs0[4] = {s00, s01, s02, s03};
        const uint16_t scs1[4] = {s10, s11, s12, s13};
        for (int ib16 = 0; ib16 < 16; ++ib16) {
          const float* xb = x + sb * 256 + ib16 * 16;
          const __m256 x0 = _mm256_loadu_ps(xb);
          const __m256 x1 = _mm256_loadu_ps(xb + 8);
          auto do_row = [&](const uint8_t* bp, float d, const uint16_t* scs, __m256& tot) {
            const __m256 vsc = _mm256_set1_ps(d * (2.f * float((scs[ib16 >> 2] >> (3 * (ib16 & 3))) & 7u) + 1.f) * 0.125f);
            const uint8_t qh = bp[32 + ib16];
            const int i0 = int(bp[ib16 * 2]) | (int(qh & 7u) << 8);
            const int i1 = int(bp[ib16 * 2 + 1]) | (int((qh >> 4) & 7u) << 8);
            const __m256 g0 = _mm256_load_ps(grid_f + i0 * 8);
            const __m256 g1 = _mm256_load_ps(grid_f + i1 * 8);
            __m256 gs = _mm256_fmadd_ps(g1, x1, _mm256_mul_ps(g0, x0));
            __m256 ds = _mm256_fmadd_ps(_mm256_set1_ps((qh & 0x80u) ? -9.f : -7.f), x1,
                                        _mm256_mul_ps(_mm256_set1_ps((qh & 8u) ? -9.f : -7.f), x0));
            tot = _mm256_fmadd_ps(_mm256_fmadd_ps(gs, v8, ds), vsc, tot);
          };
          do_row(bp0, d0, scs0, tot0);
          do_row(bp1, d1, scs1, tot1);
        }
      }
      out[r + 0] = hsum256_ps(tot0);
      out[r + 1] = hsum256_ps(tot1);
    }
    const float* xs[1] = {x};
    for (; r < r1; ++r) {
      float acc[1];
      gguf_row_dot_multi(29, wbase + size_t(r) * row_bytes, K, xs, 1, acc, iq);
      out[r] = acc[0];
    }
    return;
  }
#endif
  const float* xs[1] = {x};
  for (int r = r0; r < r1; ++r) {
    float acc[1];
    gguf_row_dot_multi(qtype, wbase + size_t(r) * row_bytes, K, xs, 1, acc, iq);
    out[r] = acc[0];
  }
}

// ============================================================================
// 5. Exact CPU ITQ-MoE FWHT + Trellis Decode + AVX2 Gather + vpmaddubs GEMV
// ============================================================================
constexpr uint32_t kItqHashMul = 0x9E3779B1u;

static inline void fwht_inplace(float* v, int block_size) {
#if defined(__AVX2__)
  // Fuse stages h=1, 2, 4 completely inside YMM registers (zero L1D round-trips!)
  if (block_size >= 8) {
    for (int i = 0; i < block_size; i += 8) {
      __m256 a = _mm256_loadu_ps(v + i);
      // h = 1: pairs (0,1), (2,3), (4,5), (6,7)
      __m256 b = _mm256_permute_ps(a, 0xB1);
      a = _mm256_blend_ps(_mm256_add_ps(a, b), _mm256_sub_ps(b, a), 0xAA);
      // h = 2: pairs (0,2), (1,3), (4,6), (5,7)
      b = _mm256_permute_ps(a, 0x4E);
      a = _mm256_blend_ps(_mm256_add_ps(a, b), _mm256_sub_ps(b, a), 0xCC);
      // h = 4: halves (0..3, 4..7)
      b = _mm256_permute2f128_ps(a, a, 0x01);
      a = _mm256_blend_ps(_mm256_add_ps(a, b), _mm256_sub_ps(b, a), 0xF0);
      _mm256_storeu_ps(v + i, a);
    }
    for (int h = 8; h < block_size; h <<= 1) {
      for (int i = 0; i < block_size; i += 2 * h) {
        for (int j = 0; j < h; j += 8) {
          __m256 a = _mm256_loadu_ps(v + i + j);
          __m256 b = _mm256_loadu_ps(v + i + j + h);
          _mm256_storeu_ps(v + i + j, _mm256_add_ps(a, b));
          _mm256_storeu_ps(v + i + j + h, _mm256_sub_ps(a, b));
        }
      }
    }
    return;
  }
#endif
  for (int h = 1; h < block_size; h <<= 1) {
    for (int i = 0; i < block_size; i += 2 * h) {
      for (int j = 0; j < h; ++j) {
        float a = v[i + j];
        float b = v[i + j + h];
        v[i + j] = a + b;
        v[i + j + h] = a - b;
      }
    }
  }
}

// Pre-quantize rotated activation row into int8 [-127, 127] in 3 zero-overhead SIMD lane orders:
//   q_plain: [0..31] (used by F=4 and scalar fallback)
//   q_v4:    permute4x64(0xD8) = [0..7, 16..23, 8..15, 24..31] (matches F=5..12 AVX2 shuffle_ps)
//   q_v2:    permutevar8x32(0,2,4,6,1,3,5,7) (matches F=35..40 AVX2 packus_epi32)
static void itq_prep_row_cpu(const float* x_f32, const float* pis, const int8_t* su, int n, int block_in,
                             int8_t* out_q_plain, int8_t* out_q_v4, int8_t* out_q_v2, float* out_s) {
  alignas(32) float tmp[4096];
  const float inv_sqrt_b = 1.0f / std::sqrt(float(block_in));
#if defined(__AVX2__)
  int i0 = 0;
  for (; i0 + 8 <= n; i0 += 8) {
    __m256 vx = _mm256_loadu_ps(x_f32 + i0);
    if (pis) vx = _mm256_mul_ps(vx, _mm256_loadu_ps(pis + i0));
    __m256 vsu = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(su + i0))));
    _mm256_store_ps(tmp + i0, _mm256_mul_ps(vx, vsu));
  }
  for (; i0 < n; ++i0) {
    float v = x_f32[i0];
    if (pis) v *= pis[i0];
    tmp[i0] = v * float(su[i0]);
  }
#else
  for (int i = 0; i < n; ++i) {
    float v = x_f32[i];
    if (pis) v *= pis[i];
    tmp[i] = v * float(su[i]);
  }
#endif
  for (int b0 = 0; b0 < n; b0 += block_in) {
    fwht_inplace(tmp + b0, block_in);
  }
  const int n32 = n >> 5;
#if defined(__AVX2__)
  const __m256 sign_mask = _mm256_set1_ps(-0.0f);
  const __m256i vmin = _mm256_set1_epi32(-127);
  const __m256i vmax = _mm256_set1_epi32(127);
  const __m256i v2_perm = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
  for (int p = 0; p < n32; ++p) {
    const float* bp = tmp + p * 32;
    __m256 a0 = _mm256_load_ps(bp + 0);
    __m256 a1 = _mm256_load_ps(bp + 8);
    __m256 a2 = _mm256_load_ps(bp + 16);
    __m256 a3 = _mm256_load_ps(bp + 24);
    __m256 m01 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, a0), _mm256_andnot_ps(sign_mask, a1));
    __m256 m23 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, a2), _mm256_andnot_ps(sign_mask, a3));
    __m256 mv = _mm256_max_ps(m01, m23);
    __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(mv), _mm256_extractf128_ps(mv, 1));
    m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
    const float amax = _mm_cvtss_f32(m128);
    const float scale = amax > 0.f ? (amax / 127.f) : 1.f;
    const __m256 v_invs = _mm256_set1_ps(1.f / scale);
    out_s[p] = scale * inv_sqrt_b;
    // vcvtps2dq uses round-to-nearest-even (identical to lrintf under default FE_TONEAREST!)
    __m256i q0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(a0, v_invs)), vmin), vmax);
    __m256i q1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(a1, v_invs)), vmin), vmax);
    __m256i q2 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(a2, v_invs)), vmin), vmax);
    __m256i q3 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(a3, v_invs)), vmin), vmax);
    // Pack 32 x int32 -> 32 x int8 in exact contiguous order [0..31]
    __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8);
    __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q2, q3), 0xD8);
    __m256i q_plain = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_q_plain + p * 32), q_plain);
    if (out_q_v4) {
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_q_v4 + p * 32), _mm256_permute4x64_epi64(q_plain, 0xD8));
    }
    if (out_q_v2) {
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_q_v2 + p * 32), _mm256_permutevar8x32_epi32(q_plain, v2_perm));
    }
  }
#else
  for (int p = 0; p < n32; ++p) {
    const float* bp = tmp + p * 32;
    float amax = 0.f;
    for (int i = 0; i < 32; ++i) {
      float a = std::fabs(bp[i]);
      if (a > amax) amax = a;
    }
    const float scale = amax > 0.f ? (amax / 127.f) : 1.f;
    const float inv_s = 1.f / scale;
    out_s[p] = scale * inv_sqrt_b;
    for (int i = 0; i < 32; ++i) {
      int q = static_cast<int>(std::lrintf(bp[i] * inv_s));
      if (q > 127) q = 127;
      if (q < -127) q = -127;
      out_q_plain[p * 32 + i] = static_cast<int8_t>(q);
    }
  }
#endif
}

template <int F>
static inline constexpr bool itq_v2() { return F >= 32; }
template <int F>
static inline constexpr int itq_step_bits() { return F >= 32 ? F - 32 : F; }
template <int F>
static inline constexpr int itq_spr() { return F >= 32 ? 8 : 4; }
template <int F>
static inline constexpr int itq_tw() { return F >= 32 ? 4 * (F - 32) : 2 * F; }

#if !defined(__AVX2__) || !defined(__FMA__)
template <int F, int TB, int R>
static inline void itq_decode_tile_row_ct(const uint32_t* __restrict__ tile, const int32_t* __restrict__ table,
                                          int32_t& a0, int32_t& a1, int32_t& a2, int32_t& a3) {
  constexpr int B = itq_step_bits<F>();
  constexpr int SPR = itq_spr<F>();
  constexpr int TW = itq_tw<F>();
  constexpr int TBITS = 32 * TW;
  constexpr int BIT = ((SPR * R + 1) * B - 16 + TBITS) % TBITS;
  constexpr int I0 = BIT >> 5;
  constexpr int I1 = (I0 + 1 >= TW) ? (I0 + 1 - TW) : (I0 + 1);
  constexpr int I2 = (I0 + 2 >= TW) ? (I0 + 2 - TW) : (I0 + 2);
  constexpr int O = BIT & 31;

  const uint32_t v0 = tile[I0];
  const uint32_t v1 = tile[I1];
  const uint32_t x0 = (O == 0) ? v0 : ((v0 >> O) | (v1 << (32 - O)));
  const uint32_t v2 = tile[I2];
  const uint32_t x1 = (O == 0) ? v1 : ((v1 >> O) | (v2 << (32 - O)));

  if constexpr (!itq_v2<F>()) {
    constexpr int S1 = 1 * B, S2 = 2 * B, S3 = 3 * B;
    const uint32_t w0_u = x0 & 0xffffu;
    const uint32_t w1_u = ((S1 + 16 <= 32) ? (x0 >> S1) : ((x0 >> S1) | (x1 << (32 - S1)))) & 0xffffu;
    const uint32_t w2_u = ((S2 + 16 <= 32) ? (x0 >> S2) : (S2 >= 32 ? (x1 >> (S2 - 32)) : ((x0 >> S2) | (x1 << (32 - S2))))) & 0xffffu;
    const uint32_t w3_u = ((S3 + 16 <= 32) ? (x0 >> S3) : (S3 >= 32 ? (x1 >> (S3 - 32)) : ((x0 >> S3) | (x1 << (32 - S3))))) & 0xffffu;
    a0 = table[(w0_u * kItqHashMul) >> (32 - TB)];
    a1 = table[(w1_u * kItqHashMul) >> (32 - TB)];
    a2 = table[(w2_u * kItqHashMul) >> (32 - TB)];
    a3 = table[(w3_u * kItqHashMul) >> (32 - TB)];
  } else {
    const uint32_t x2 = (7 * B + 16 > 64) ? (v2 >> O) : 0u;
    auto win_at = [&](auto ktag) -> uint32_t {
      constexpr int S = decltype(ktag)::value * B;
      if constexpr (S + 16 <= 32) {
        return (x0 >> S) & 0xffffu;
      } else if constexpr (S < 32) {
        return ((x0 >> S) | (x1 << (32 - S))) & 0xffffu;
      } else if constexpr (S + 16 <= 64) {
        return (x1 >> (S - 32)) & 0xffffu;
      } else if constexpr (S < 64) {
        return ((x1 >> (S - 32)) | (x2 << (64 - S))) & 0xffffu;
      } else {
        return (x2 >> (S - 64)) & 0xffffu;
      }
    };
    const uint32_t e0 = static_cast<uint32_t>(table[(win_at(std::integral_constant<int, 0>{}) * kItqHashMul) >> (32 - TB)]) & 0xffffu;
    const uint32_t e1 = static_cast<uint32_t>(table[(win_at(std::integral_constant<int, 1>{}) * kItqHashMul) >> (32 - TB)]) & 0xffffu;
    const uint32_t e2 = static_cast<uint32_t>(table[(win_at(std::integral_constant<int, 2>{}) * kItqHashMul) >> (32 - TB)]) & 0xffffu;
    const uint32_t e3 = static_cast<uint32_t>(table[(win_at(std::integral_constant<int, 3>{}) * kItqHashMul) >> (32 - TB)]) & 0xffffu;
    const uint32_t e4 = static_cast<uint32_t>(table[(win_at(std::integral_constant<int, 4>{}) * kItqHashMul) >> (32 - TB)]) & 0xffffu;
    const uint32_t e5 = static_cast<uint32_t>(table[(win_at(std::integral_constant<int, 5>{}) * kItqHashMul) >> (32 - TB)]) & 0xffffu;
    const uint32_t e6 = static_cast<uint32_t>(table[(win_at(std::integral_constant<int, 6>{}) * kItqHashMul) >> (32 - TB)]) & 0xffffu;
    const uint32_t e7 = static_cast<uint32_t>(table[(win_at(std::integral_constant<int, 7>{}) * kItqHashMul) >> (32 - TB)]) & 0xffffu;
    a0 = static_cast<int32_t>(e0 | (e1 << 16));
    a1 = static_cast<int32_t>(e2 | (e3 << 16));
    a2 = static_cast<int32_t>(e4 | (e5 << 16));
    a3 = static_cast<int32_t>(e6 | (e7 << 16));
  }
}
#endif

#if defined(__AVX2__) && defined(__FMA__)
// Extract 64 bits starting at compile-time bit offset BIT inside a circular TW-word tile
template <int TW, int BIT>
static inline uint64_t itq_extract_u64(const uint32_t* __restrict__ tile) {
  constexpr int I0 = BIT >> 5;
  constexpr int I1 = (I0 + 1 >= TW) ? (I0 + 1 - TW) : (I0 + 1);
  constexpr int I2 = (I0 + 2 >= TW) ? (I0 + 2 - TW) : (I0 + 2);
  constexpr int O = BIT & 31;
  if constexpr (O == 0) {
    return uint64_t(tile[I0]) | (uint64_t(tile[I1]) << 32);
  } else {
    const uint32_t v0 = tile[I0];
    const uint32_t v1 = tile[I1];
    const uint32_t v2 = tile[I2];
    const uint32_t lo = (v0 >> O) | (v1 << (32 - O));
    const uint32_t hi = (v1 >> O) | (v2 << (32 - O));
    return uint64_t(lo) | (uint64_t(hi) << 32);
  }
}

// Decode ALL 32 int8 weights for row R of tile-pair (t0, t1) directly into ONE YMM via vpgatherdd!
// Zero vpinsrd, zero vpmovsxbw, zero scalar LUT loads!
template <int F, int TB, int R>
static inline __m256i itq_decode_32w_avx2(const uint32_t* __restrict__ t0, const uint32_t* __restrict__ t1,
                                          const int32_t* __restrict__ table) {
  constexpr int B = itq_step_bits<F>();
  constexpr int SPR = itq_spr<F>();
  constexpr int TW = itq_tw<F>();
  constexpr int TBITS = 32 * TW;
  constexpr int BIT = ((SPR * R + 1) * B - 16 + TBITS) % TBITS;
  const __m256i v_mask16 = _mm256_set1_epi32(0xffff);
  const __m256i v_hash = _mm256_set1_epi32(int(kItqHashMul));

  if constexpr (F == 4 || F == 5) {
    // 3*B + 16 <= 31 <= 32: all 4 windows fit in one uint32_t per tile! Matches q_plain.
    constexpr int I0 = BIT >> 5;
    constexpr int I1 = (I0 + 1 >= TW) ? (I0 + 1 - TW) : (I0 + 1);
    constexpr int O = BIT & 31;
    const uint32_t x0 = (O == 0) ? t0[I0] : ((t0[I0] >> O) | (t0[I1] << (32 - O)));
    const uint32_t x1 = (O == 0) ? t1[I0] : ((t1[I0] >> O) | (t1[I1] << (32 - O)));
    const __m256i xv = _mm256_set_m128i(_mm_set1_epi32(int(x1)), _mm_set1_epi32(int(x0)));
    const __m256i sh32 = _mm256_setr_epi32(0, B, 2 * B, 3 * B, 0, B, 2 * B, 3 * B);
    const __m256i win = _mm256_and_si256(_mm256_srlv_epi32(xv, sh32), v_mask16);
    const __m256i idx = _mm256_srli_epi32(_mm256_mullo_epi32(win, v_hash), 32 - TB);
    return _mm256_i32gather_epi32(table, idx, 4);
  } else if constexpr (!itq_v2<F>()) {
    // F = 6..12 (V=4): 3*B + 16 <= 52 <= 64. Output lane order matches q_v4!
    const __m256i sh64 = _mm256_setr_epi64x(0, B, 2 * B, 3 * B);
    const uint64_t X0 = itq_extract_u64<TW, BIT>(t0);
    const uint64_t X1 = itq_extract_u64<TW, BIT>(t1);
    const __m256i v0 = _mm256_srlv_epi64(_mm256_set1_epi64x(int64_t(X0)), sh64);
    const __m256i v1 = _mm256_srlv_epi64(_mm256_set1_epi64x(int64_t(X1)), sh64);
    const __m256i win = _mm256_and_si256(
        _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(v0), _mm256_castsi256_ps(v1), 0x88)), v_mask16);
    const __m256i idx = _mm256_srli_epi32(_mm256_mullo_epi32(win, v_hash), 32 - TB);
    return _mm256_i32gather_epi32(table, idx, 4);
  } else if constexpr (F <= 37) {
    // F = 35..37 (V=2, B=3..5): 3*B + 16 <= 31 <= 32! Two 32-bit extracts + 1 srlv_epi32 per tile, matches q_v2!
    constexpr int BIT_HI = (BIT + 4 * B) % TBITS;
    constexpr int I0_LO = BIT >> 5, I1_LO = (I0_LO + 1 >= TW) ? (I0_LO + 1 - TW) : (I0_LO + 1), O_LO = BIT & 31;
    constexpr int I0_HI = BIT_HI >> 5, I1_HI = (I0_HI + 1 >= TW) ? (I0_HI + 1 - TW) : (I0_HI + 1), O_HI = BIT_HI & 31;
    const __m256i sh32 = _mm256_setr_epi32(0, B, 0, B, 2 * B, 3 * B, 2 * B, 3 * B);
    auto gather_tile_32 = [&](const uint32_t* t) -> __m256i {
      const uint32_t xlo = (O_LO == 0) ? t[I0_LO] : ((t[I0_LO] >> O_LO) | (t[I1_LO] << (32 - O_LO)));
      const uint32_t xhi = (O_HI == 0) ? t[I0_HI] : ((t[I0_HI] >> O_HI) | (t[I1_HI] << (32 - O_HI)));
      const __m256i xv = _mm256_setr_epi32(int(xlo), int(xlo), int(xhi), int(xhi),
                                           int(xlo), int(xlo), int(xhi), int(xhi));
      const __m256i win = _mm256_and_si256(_mm256_srlv_epi32(xv, sh32), v_mask16);
      const __m256i idx = _mm256_srli_epi32(_mm256_mullo_epi32(win, v_hash), 32 - TB);
      return _mm256_i32gather_epi32(table, idx, 4);
    };
    return _mm256_packus_epi32(gather_tile_32(t0), gather_tile_32(t1));
  } else {
    // F = 35..40 (V=2): 8 windows per tile via two 64-bit chunks + 2 gathers + packus_epi32. Matches q_v2!
    constexpr int BIT_HI = (BIT + 4 * B) % TBITS;
    const __m256i sh64 = _mm256_setr_epi64x(0, B, 2 * B, 3 * B);
    auto gather_tile = [&](const uint32_t* t) -> __m256i {
      const uint64_t Xlo = itq_extract_u64<TW, BIT>(t);
      const uint64_t Xhi = itq_extract_u64<TW, BIT_HI>(t);
      const __m256i a0 = _mm256_srlv_epi64(_mm256_set1_epi64x(int64_t(Xlo)), sh64);
      const __m256i a1 = _mm256_srlv_epi64(_mm256_set1_epi64x(int64_t(Xhi)), sh64);
      const __m256i win = _mm256_and_si256(
          _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(a0), _mm256_castsi256_ps(a1), 0x88)), v_mask16);
      const __m256i idx = _mm256_srli_epi32(_mm256_mullo_epi32(win, v_hash), 32 - TB);
      return _mm256_i32gather_epi32(table, idx, 4);
    };
    const __m256i g0 = gather_tile(t0);
    const __m256i g1 = gather_tile(t1);
    return _mm256_packus_epi32(g0, g1);
  }
}

// Exact overflow-free int8[-128..127] x int8[-127..127] 32-element dot -> 8 x int32 partial sums!
// Uses vpabsb(w) [uint8 0..128] * vpsignb(x, w) [int8 -127..127]: max pair sum = 2*128*127 = 32512 <= 32767!
static inline __m256i itq_dot32_i8(__m256i vw, __m256i vx, __m256i v_ones16) {
  __m256i aw = _mm256_abs_epi8(vw);
  __m256i sx = _mm256_sign_epi8(vx, vw);
  __m256i p16 = _mm256_maddubs_epi16(aw, sx);
  return _mm256_madd_epi16(p16, v_ones16);
}

static inline __m128i itq_hsum4_epi32(__m256i p0, __m256i p1, __m256i p2, __m256i p3) {
  __m256i s01 = _mm256_hadd_epi32(p0, p1);
  __m256i s23 = _mm256_hadd_epi32(p2, p3);
  __m256i s0123 = _mm256_hadd_epi32(s01, s23);
  return _mm_add_epi32(_mm256_castsi256_si128(s0123), _mm256_extracti128_si256(s0123, 1));
}

template <int F, int TB, int R0>
static inline void itq_quad_accum_ct(const uint32_t* __restrict__ t0, const uint32_t* __restrict__ t1,
                                     const int32_t* __restrict__ table, __m256i vx, __m256i v_ones16,
                                     __m128 vxs, __m128& acc) {
  __m256i p0 = itq_dot32_i8(itq_decode_32w_avx2<F, TB, R0 + 0>(t0, t1, table), vx, v_ones16);
  __m256i p1 = itq_dot32_i8(itq_decode_32w_avx2<F, TB, R0 + 1>(t0, t1, table), vx, v_ones16);
  __m256i p2 = itq_dot32_i8(itq_decode_32w_avx2<F, TB, R0 + 2>(t0, t1, table), vx, v_ones16);
  __m256i p3 = itq_dot32_i8(itq_decode_32w_avx2<F, TB, R0 + 3>(t0, t1, table), vx, v_ones16);
  __m128i sum4 = itq_hsum4_epi32(p0, p1, p2, p3);
  acc = _mm_fmadd_ps(_mm_cvtepi32_ps(sum4), vxs, acc);
}

template <int F, int TB, int R0>
static inline void itq_quad_accum_multi_ct(const uint32_t* __restrict__ t0, const uint32_t* __restrict__ t1,
                                           const int32_t* __restrict__ table,
                                           const int8_t* const* xqs, const float* const* xss, int k0, int p,
                                           int m_tok, __m256i v_ones16, __m128 (&acc)[16]) {
  const __m256i w0 = itq_decode_32w_avx2<F, TB, R0 + 0>(t0, t1, table);
  const __m256i w1 = itq_decode_32w_avx2<F, TB, R0 + 1>(t0, t1, table);
  const __m256i w2 = itq_decode_32w_avx2<F, TB, R0 + 2>(t0, t1, table);
  const __m256i w3 = itq_decode_32w_avx2<F, TB, R0 + 3>(t0, t1, table);
  const __m256i aw0 = _mm256_abs_epi8(w0);
  const __m256i aw1 = _mm256_abs_epi8(w1);
  const __m256i aw2 = _mm256_abs_epi8(w2);
  const __m256i aw3 = _mm256_abs_epi8(w3);
  for (int g = 0; g < m_tok; ++g) {
    const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xqs[g] + k0));
    __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw0, _mm256_sign_epi8(vx, w0)), v_ones16);
    __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw1, _mm256_sign_epi8(vx, w1)), v_ones16);
    __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw2, _mm256_sign_epi8(vx, w2)), v_ones16);
    __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw3, _mm256_sign_epi8(vx, w3)), v_ones16);
    __m128i sum4 = itq_hsum4_epi32(p0, p1, p2, p3);
    acc[g] = _mm_fmadd_ps(_mm_cvtepi32_ps(sum4), _mm_set1_ps(xss[g][p]), acc[g]);
  }
}
#endif

template <int F, int TB>
static void itq_gemv_rb_multi(const uint32_t* __restrict__ ebase, int rb, int ct,
                              const int32_t* __restrict__ table, float wscale,
                              const int8_t* const* xqs, const float* const* xss, int m_tok,
                              float* const* ys_rb) {
  constexpr int TW = itq_tw<F>();
  const uint32_t* rowtiles = ebase + size_t(rb) * ct * TW;
  const int n_pairs = ct >> 1;

#if defined(__AVX2__) && defined(__FMA__)
  const __m256i v_ones16 = _mm256_set1_epi16(1);
  if (m_tok == 1) {
    const int8_t* xp_base = xqs[0];
    const float* xs_base = xss[0];
    __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps(), acc2 = _mm_setzero_ps(), acc3 = _mm_setzero_ps();
    for (int p = 0; p < n_pairs; ++p) {
      const uint32_t* t0 = rowtiles + size_t(2 * p) * TW;
      const uint32_t* t1 = rowtiles + size_t(2 * p + 1) * TW;
      if (p + 2 < n_pairs) {
        _mm_prefetch(reinterpret_cast<const char*>(rowtiles + size_t(2 * p + 4) * TW), _MM_HINT_T0);
      }
      const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp_base + p * 32));
      const __m128 vxs = _mm_set1_ps(xs_base[p]);
      itq_quad_accum_ct<F, TB, 0>(t0, t1, table, vx, v_ones16, vxs, acc0);
      itq_quad_accum_ct<F, TB, 4>(t0, t1, table, vx, v_ones16, vxs, acc1);
      itq_quad_accum_ct<F, TB, 8>(t0, t1, table, vx, v_ones16, vxs, acc2);
      itq_quad_accum_ct<F, TB, 12>(t0, t1, table, vx, v_ones16, vxs, acc3);
    }
    const __m128 vws = _mm_set1_ps(wscale);
    float* yp = ys_rb[0];
    _mm_storeu_ps(yp + 0, _mm_mul_ps(acc0, vws));
    _mm_storeu_ps(yp + 4, _mm_mul_ps(acc1, vws));
    _mm_storeu_ps(yp + 8, _mm_mul_ps(acc2, vws));
    _mm_storeu_ps(yp + 12, _mm_mul_ps(acc3, vws));
    return;
  }
  __m128 qacc0[16], qacc1[16], qacc2[16], qacc3[16];
  for (int g = 0; g < m_tok; ++g) {
    qacc0[g] = qacc1[g] = qacc2[g] = qacc3[g] = _mm_setzero_ps();
  }
  for (int p = 0; p < n_pairs; ++p) {
    const uint32_t* t0 = rowtiles + size_t(2 * p) * TW;
    const uint32_t* t1 = rowtiles + size_t(2 * p + 1) * TW;
    const int k0 = p * 32;
    itq_quad_accum_multi_ct<F, TB, 0>(t0, t1, table, xqs, xss, k0, p, m_tok, v_ones16, qacc0);
    itq_quad_accum_multi_ct<F, TB, 4>(t0, t1, table, xqs, xss, k0, p, m_tok, v_ones16, qacc1);
    itq_quad_accum_multi_ct<F, TB, 8>(t0, t1, table, xqs, xss, k0, p, m_tok, v_ones16, qacc2);
    itq_quad_accum_multi_ct<F, TB, 12>(t0, t1, table, xqs, xss, k0, p, m_tok, v_ones16, qacc3);
  }
  const __m128 vws = _mm_set1_ps(wscale);
  for (int g = 0; g < m_tok; ++g) {
    float* yp = ys_rb[g];
    _mm_storeu_ps(yp + 0, _mm_mul_ps(qacc0[g], vws));
    _mm_storeu_ps(yp + 4, _mm_mul_ps(qacc1[g], vws));
    _mm_storeu_ps(yp + 8, _mm_mul_ps(qacc2[g], vws));
    _mm_storeu_ps(yp + 12, _mm_mul_ps(qacc3[g], vws));
  }
  return;
#else
  float acc[16][16];
  for (int r = 0; r < 16; ++r)
    for (int g = 0; g < m_tok; ++g) acc[r][g] = 0.f;
  auto accum_row = [&](auto tag, const uint32_t* t0, const uint32_t* t1, int p, int k0) {
    constexpr int R = decltype(tag)::value;
    int32_t w0[4], w1[4];
    itq_decode_tile_row_ct<F, TB, R>(t0, table, w0[0], w0[1], w0[2], w0[3]);
    itq_decode_tile_row_ct<F, TB, R>(t1, table, w1[0], w1[1], w1[2], w1[3]);
    const int8_t* b0 = reinterpret_cast<const int8_t*>(w0);
    const int8_t* b1 = reinterpret_cast<const int8_t*>(w1);
    for (int g = 0; g < m_tok; ++g) {
      const int8_t* xp = xqs[g] + k0;
      int32_t part = 0;
      for (int i = 0; i < 16; ++i) part += int32_t(b0[i]) * int32_t(xp[i]) + int32_t(b1[i]) * int32_t(xp[i + 16]);
      acc[R][g] += float(part) * xss[g][p];
    }
  };
  for (int p = 0; p < n_pairs; ++p) {
    const uint32_t* t0 = rowtiles + size_t(2 * p) * TW;
    const uint32_t* t1 = rowtiles + size_t(2 * p + 1) * TW;
    const int k0 = p * 32;
    accum_row(std::integral_constant<int, 0>{}, t0, t1, p, k0);
    accum_row(std::integral_constant<int, 1>{}, t0, t1, p, k0);
    accum_row(std::integral_constant<int, 2>{}, t0, t1, p, k0);
    accum_row(std::integral_constant<int, 3>{}, t0, t1, p, k0);
    accum_row(std::integral_constant<int, 4>{}, t0, t1, p, k0);
    accum_row(std::integral_constant<int, 5>{}, t0, t1, p, k0);
    accum_row(std::integral_constant<int, 6>{}, t0, t1, p, k0);
    accum_row(std::integral_constant<int, 7>{}, t0, t1, p, k0);
    accum_row(std::integral_constant<int, 8>{}, t0, t1, p, k0);
    accum_row(std::integral_constant<int, 9>{}, t0, t1, p, k0);
    accum_row(std::integral_constant<int, 10>{}, t0, t1, p, k0);
    accum_row(std::integral_constant<int, 11>{}, t0, t1, p, k0);
    accum_row(std::integral_constant<int, 12>{}, t0, t1, p, k0);
    accum_row(std::integral_constant<int, 13>{}, t0, t1, p, k0);
    accum_row(std::integral_constant<int, 14>{}, t0, t1, p, k0);
    accum_row(std::integral_constant<int, 15>{}, t0, t1, p, k0);
  }
  for (int g = 0; g < m_tok; ++g) {
    float* yp = ys_rb[g];
    for (int r = 0; r < 16; ++r) yp[r] = acc[r][g] * wscale;
  }
#endif
}

// Select pre-permuted int8 xq buffer matching format code (plain for F=4..5, v4 for 6..12, v2 for 35..40)
static inline int itq_xq_layout(int fmt) {
#if defined(__AVX2__) && defined(__FMA__)
  if (fmt == 4 || fmt == 5) return 0;
  if (fmt >= 6 && fmt <= 12) return 1;
  return 2;
#else
  (void)fmt;
  return 0;
#endif
}

static void itq_gemv_rb_dispatch(int fmt, const uint32_t* ebase, int rb, int ct,
                                 const int32_t* t4, const int32_t* t2, float wscale,
                                 const int8_t* const* xqs, const float* const* xss, int m_tok,
                                 float* const* ys_rb) {
  switch (fmt) {
    case 4:  itq_gemv_rb_multi<4, 12>(ebase, rb, ct, t4, wscale, xqs, xss, m_tok, ys_rb); break;
    case 5:  itq_gemv_rb_multi<5, 12>(ebase, rb, ct, t4, wscale, xqs, xss, m_tok, ys_rb); break;
    case 6:  itq_gemv_rb_multi<6, 12>(ebase, rb, ct, t4, wscale, xqs, xss, m_tok, ys_rb); break;
    case 7:  itq_gemv_rb_multi<7, 12>(ebase, rb, ct, t4, wscale, xqs, xss, m_tok, ys_rb); break;
    case 8:  itq_gemv_rb_multi<8, 12>(ebase, rb, ct, t4, wscale, xqs, xss, m_tok, ys_rb); break;
    case 9:  itq_gemv_rb_multi<9, 12>(ebase, rb, ct, t4, wscale, xqs, xss, m_tok, ys_rb); break;
    case 10: itq_gemv_rb_multi<10, 12>(ebase, rb, ct, t4, wscale, xqs, xss, m_tok, ys_rb); break;
    case 11: itq_gemv_rb_multi<11, 12>(ebase, rb, ct, t4, wscale, xqs, xss, m_tok, ys_rb); break;
    case 12: itq_gemv_rb_multi<12, 12>(ebase, rb, ct, t4, wscale, xqs, xss, m_tok, ys_rb); break;
    case 35: itq_gemv_rb_multi<35, 10>(ebase, rb, ct, t2, wscale, xqs, xss, m_tok, ys_rb); break;
    case 36: itq_gemv_rb_multi<36, 10>(ebase, rb, ct, t2, wscale, xqs, xss, m_tok, ys_rb); break;
    case 37: itq_gemv_rb_multi<37, 10>(ebase, rb, ct, t2, wscale, xqs, xss, m_tok, ys_rb); break;
    case 38: itq_gemv_rb_multi<38, 10>(ebase, rb, ct, t2, wscale, xqs, xss, m_tok, ys_rb); break;
    case 39: itq_gemv_rb_multi<39, 10>(ebase, rb, ct, t2, wscale, xqs, xss, m_tok, ys_rb); break;
    case 40: itq_gemv_rb_multi<40, 10>(ebase, rb, ct, t2, wscale, xqs, xss, m_tok, ys_rb); break;
    default: break;
  }
}

// ============================================================================
// 6. Unified Fused Inkling Layer MoE Descriptor & Parallel Execution
// ============================================================================
enum StageKind : int32_t {
  STAGE_GGUF = 0,
  STAGE_ITQ = 1,
};

struct StageDesc {
  int32_t kind;            // STAGE_GGUF or STAGE_ITQ
  int32_t E;
  int32_t rows;
  int32_t cols;

  // GGUF fields
  int32_t ggml_type;
  int32_t row_bytes;
  const uint8_t* data;     // [E_host, rows, row_bytes]
  const float* scale;      // [E] or nullptr
  const int32_t* host_slot;  // [E] -> index in `data` (or -1 if VRAM-only; if nullptr, identity)

  // ITQ fields
  const uint32_t* words;
  const int64_t* woff;     // [E] word offsets into `words`
  const int32_t* fmt;      // [E] format code (0 = hybrid NVFP4)
  const float* wscale;     // [E]
  const int8_t* su;        // [cols]
  const int8_t* sv;        // [rows]
  const float* pis;        // nullptr, [cols], or [E, cols]
  int32_t pis_per_expert;  // 0 or 1
  const float* pos;        // nullptr or [E, rows]
  const float* pass_scale; // nullptr or [P, E, rows]
  const int32_t* t4;       // 4096 or nullptr
  const int32_t* t2;       // 1024 or nullptr
  int32_t block_in;
  int32_t block_out;
  // Hybrid NVFP4 inside ITQ v2
  const uint8_t* nv_data;  // [E_nv, rows, nv_row_bytes] or nullptr
  const int32_t* nv_slot;  // [E] -> index in nv_data or -1
  int32_t nv_row_bytes;
};

struct LayerMoEDesc {
  StageDesc gu;
  StageDesc dn;
  IqTables iq;
  const uint8_t* cpu_mask;  // [E]: 1 = compute on CPU, 0 = skip (VRAM handles it); nullptr = all on CPU
  int32_t D;
  int32_t F;
  float beta;
  float lb;
};

// Scratch workspace per HostMoEJob (allocated once on host, zero malloc in hot path)
static constexpr int kMaxBatchT = 32;
static constexpr int kMaxTopK = 8;
static constexpr int kMaxSlots = kMaxBatchT * kMaxTopK;

struct FusedWorkState {
  const LayerMoEDesc* desc;
  const uint16_t* x_bf16;
  const int32_t* ids;
  const float* weights;
  float* out_f32;
  int T;
  int k;
  int pass_index;
  int act_is_fp16;

  // Per-call working arrays (member static, ~5 MB total, zero malloc in hot path)
  alignas(32) float x_f32[kMaxBatchT * 2304];
  alignas(32) int8_t gu_xq[3][kMaxBatchT * 2304];  // 0=plain (F=4), 1=v4 (5..12), 2=v2 (35..40)
  alignas(32) float gu_xs[kMaxBatchT * 72];
  alignas(32) float gu_out[kMaxSlots * 2304];
  alignas(32) float h_f32[kMaxSlots * 1152];
  alignas(32) int8_t dn_xq[3][kMaxSlots * 1152];
  alignas(32) float dn_xs[kMaxSlots * 36];
  alignas(32) float dn_out[kMaxSlots * 2304];

  struct ExpGroup {
    int32_t e;
    int32_t count;
    int32_t slots[16];  // up to 16 tokens hitting same expert (capped at kMaxBatchT)
    int32_t toks[16];
  };
  ExpGroup groups[kMaxSlots];
  int num_groups;
  int active_slots[kMaxSlots];
  int num_active;
  int active_toks[kMaxBatchT];
  int num_active_toks;

  std::atomic<int> next_prep{0};
  std::atomic<int> next_gu{0};
  std::atomic<int> next_mid{0};
  std::atomic<int> next_dn{0};
  std::atomic<int> next_post{0};
  SpinBarrier bar;
};

static FusedWorkState& shared_work_state() {
  static FusedWorkState st;
  return st;
}

static inline void bf16_row_to_f32(const uint16_t* __restrict__ src, float* __restrict__ dst, int n) {
  int i = 0;
#if defined(__AVX2__)
  for (; i + 8 <= n; i += 8) {
    __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
    __m256i u = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b), 16);
    _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(u));
  }
#endif
  for (; i < n; ++i) dst[i] = bf16_to_f32(src[i]);
}

static inline void f16_row_to_f32(const uint16_t* __restrict__ src, float* __restrict__ dst, int n) {
  int i = 0;
#if defined(__F16C__) && defined(__AVX2__)
  for (; i + 8 <= n; i += 8) {
    __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
    _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(h));
  }
#endif
  for (; i < n; ++i) dst[i] = f16_bits_to_f32(src[i]);
}

static inline void act16_row_to_f32(const uint16_t* __restrict__ src, float* __restrict__ dst, int n, int is_fp16) {
  if (is_fp16) {
    f16_row_to_f32(src, dst, n);
  } else {
    bf16_row_to_f32(src, dst, n);
  }
}

static inline void itq_post_row_avx2(float* __restrict__ y, int rows, float inv_sqrt,
                                     const int8_t* __restrict__ sv, const float* __restrict__ pos_e,
                                     const float* __restrict__ ps_e) {
  int i = 0;
#if defined(__AVX2__)
  const __m256 v_isq = _mm256_set1_ps(inv_sqrt);
  for (; i + 8 <= rows; i += 8) {
    __m256 vy = _mm256_loadu_ps(y + i);
    __m256 vsv = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sv + i))));
    __m256 v = avx2_round_bf16_ps(_mm256_mul_ps(_mm256_mul_ps(vy, v_isq), vsv));
    if (pos_e) v = _mm256_mul_ps(v, _mm256_loadu_ps(pos_e + i));
    if (ps_e) v = _mm256_mul_ps(v, _mm256_loadu_ps(ps_e + i));
    _mm256_storeu_ps(y + i, v);
  }
#endif
  for (; i < rows; ++i) {
    float v = round_bf16_f32(y[i] * inv_sqrt * float(sv[i]));
    if (pos_e) v *= pos_e[i];
    if (ps_e) v *= ps_e[i];
    y[i] = v;
  }
}

static void run_fused_layer_all_phases(int tid, int nthreads, void* ctx) {
  auto* st = static_cast<FusedWorkState*>(ctx);
  const auto& d = *st->desc;

  // Phase -1: Parallel BF16 -> FP32 + gate_up ITQ prep across active tokens
  {
    const int n32_gu = d.D >> 5;
    while (true) {
      int idx = st->next_prep.fetch_add(1, std::memory_order_relaxed);
      if (idx >= st->num_active_toks) break;
      const int t = st->active_toks[idx];
      float* xf = st->x_f32 + size_t(t) * d.D;
      act16_row_to_f32(st->x_bf16 + size_t(t) * d.D, xf, d.D, st->act_is_fp16);
      if (d.gu.kind == STAGE_ITQ) {
        itq_prep_row_cpu(xf, d.gu.pis, d.gu.su, d.D, d.gu.block_in,
                         st->gu_xq[0] + size_t(t) * d.D,
                         st->gu_xq[1] + size_t(t) * d.D,
                         st->gu_xq[2] + size_t(t) * d.D,
                         st->gu_xs + size_t(t) * n32_gu);
      }
    }
  }
  st->bar.wait(nthreads);

  // Phase 0: gate_up GEMV across (group, row_block_64)
  {
    const StageDesc& sg = d.gu;
    const int n_rb = (sg.kind == STAGE_ITQ) ? (sg.rows / 16) : ((sg.rows + 63) / 64);
    const int rb_step = (sg.kind == STAGE_ITQ) ? 2 : 1;  // 64 rows per task for both!
    const int chunks_per_g = (n_rb + rb_step - 1) / rb_step;
    const int total = st->num_groups * chunks_per_g;

    while (true) {
      int idx = st->next_gu.fetch_add(1, std::memory_order_relaxed);
      if (idx >= total) break;
      const int gi = idx / chunks_per_g;
      const int ci = idx - gi * chunks_per_g;
      const auto& grp = st->groups[gi];
      const int e = grp.e;
      const int m = grp.count;

      if (sg.kind == STAGE_ITQ) {
        const int f = sg.fmt[e];
        const int rb0 = ci * rb_step;
        const int rb1 = (rb0 + rb_step < n_rb) ? (rb0 + rb_step) : n_rb;
        if (f == 0 && sg.nv_data != nullptr) {
          const int nv_idx = sg.nv_slot[e];
          const uint8_t* wbase = sg.nv_data + size_t(nv_idx) * sg.rows * sg.nv_row_bytes;
          const int r0 = rb0 * 16, r1 = rb1 * 16;
          if (m == 1) {
            gguf_rows_dot_m1(40, wbase, sg.nv_row_bytes, r0, r1, sg.cols,
                             st->x_f32 + size_t(grp.toks[0]) * sg.cols,
                             st->gu_out + size_t(grp.slots[0]) * sg.rows, d.iq);
          } else {
            const float* xs[16];
            for (int g = 0; g < m; ++g) xs[g] = st->x_f32 + size_t(grp.toks[g]) * sg.cols;
            for (int r = r0; r < r1; ++r) {
              float acc[16];
              gguf_row_dot_multi(40, wbase + size_t(r) * sg.nv_row_bytes, sg.cols, xs, m, acc, d.iq);
              for (int g = 0; g < m; ++g) st->gu_out[size_t(grp.slots[g]) * sg.rows + r] = acc[g];
            }
          }
        } else {
          const int lay = itq_xq_layout(f);
          const int8_t* xqs[16];
          const float* xss[16];
          const int n32 = sg.cols >> 5;
          for (int g = 0; g < m; ++g) {
            xqs[g] = st->gu_xq[lay] + size_t(grp.toks[g]) * sg.cols;
            xss[g] = st->gu_xs + size_t(grp.toks[g]) * n32;
          }
          const uint32_t* ebase = sg.words + sg.woff[e];
          const int ct = sg.cols >> 4;
          const float ws = sg.wscale[e];
          for (int rb = rb0; rb < rb1; ++rb) {
            float* ys[16];
            for (int g = 0; g < m; ++g) ys[g] = st->gu_out + size_t(grp.slots[g]) * sg.rows + rb * 16;
            itq_gemv_rb_dispatch(f, ebase, rb, ct, sg.t4, sg.t2, ws, xqs, xss, m, ys);
          }
        }
      } else {
        const int r0 = ci * 64;
        const int r1 = (r0 + 64 < sg.rows) ? (r0 + 64) : sg.rows;
        const int hidx = sg.host_slot ? sg.host_slot[e] : e;
        const uint8_t* wbase = sg.data + size_t(hidx) * sg.rows * sg.row_bytes;
        if (m == 1) {
          gguf_rows_dot_m1(sg.ggml_type, wbase, sg.row_bytes, r0, r1, sg.cols,
                           st->x_f32 + size_t(grp.toks[0]) * sg.cols,
                           st->gu_out + size_t(grp.slots[0]) * sg.rows, d.iq);
        } else {
          const float* xs[16];
          for (int g = 0; g < m; ++g) xs[g] = st->x_f32 + size_t(grp.toks[g]) * sg.cols;
          for (int r = r0; r < r1; ++r) {
            float acc[16];
            gguf_row_dot_multi(sg.ggml_type, wbase + size_t(r) * sg.row_bytes, sg.cols, xs, m, acc, d.iq);
            for (int g = 0; g < m; ++g) st->gu_out[size_t(grp.slots[g]) * sg.rows + r] = acc[g];
          }
        }
      }
    }
  }
  st->bar.wait(nthreads);

  // Phase 1: gate_up post + scale + AVX2 SITU + down prep (per active slot)
  {
    const StageDesc& gu = d.gu;
    const StageDesc& dn = d.dn;
    const float inv_beta = 1.0f / d.beta;
    const float inv_lb = d.lb > 0.0f ? (1.0f / d.lb) : 0.0f;
    const float inv_sqrt_gu = (gu.kind == STAGE_ITQ) ? (1.0f / std::sqrt(float(gu.block_out))) : 1.0f;

    while (true) {
      int idx = st->next_mid.fetch_add(1, std::memory_order_relaxed);
      if (idx >= st->num_active) break;
      const int s = st->active_slots[idx];
      const int e = st->ids[s];
      float* y = st->gu_out + size_t(s) * gu.rows;

      if (gu.kind == STAGE_ITQ) {
        const bool is_nv = (gu.fmt[e] == 0);
        const float* pos_e = gu.pos ? (gu.pos + size_t(e) * gu.rows) : nullptr;
        const float* ps_e = (gu.pass_scale && st->pass_index >= 0)
                                ? (gu.pass_scale + (size_t(st->pass_index) * gu.E + e) * gu.rows)
                                : nullptr;
        if (is_nv) {
          const float ws = gu.wscale[e];
          for (int i = 0; i < gu.rows; ++i) {
            float v = y[i] * ws;
            if (pos_e) v *= pos_e[i];
            if (ps_e) v *= ps_e[i];
            y[i] = v;
          }
        } else {
          for (int b0 = 0; b0 < gu.rows; b0 += gu.block_out) fwht_inplace(y + b0, gu.block_out);
          itq_post_row_avx2(y, gu.rows, inv_sqrt_gu, gu.sv, pos_e, ps_e);
        }
      } else if (gu.scale != nullptr) {
        const float sc = gu.scale[e];
        for (int i = 0; i < gu.rows; ++i) y[i] *= sc;
      }

      // Vectorized exact SITU activation -> BF16-rounded h_f32[s, 0..F-1]
      float* h = st->h_f32 + size_t(s) * d.F;
      int i = 0;
#if defined(__AVX2__) && defined(__FMA__)
      const __m256 v_beta = _mm256_set1_ps(d.beta);
      const __m256 v_ibeta = _mm256_set1_ps(inv_beta);
      const __m256 v_lb = _mm256_set1_ps(d.lb);
      const __m256 v_ilb = _mm256_set1_ps(inv_lb);
      const __m256 v_one = _mm256_set1_ps(1.0f);
      const __m256 v_neg0 = _mm256_set1_ps(-0.0f);
      const bool has_lb = (d.lb > 0.0f);
      for (; i + 8 <= d.F; i += 8) {
        const __m256 g = _mm256_loadu_ps(y + i);
        const __m256 u = _mm256_loadu_ps(y + i + d.F);
        const __m256 th_g = avx2_tanh_ps(_mm256_mul_ps(g, v_ibeta));
        const __m256 sig_den = _mm256_add_ps(v_one, avx2_exp_ps(_mm256_xor_ps(g, v_neg0)));
        const __m256 act = _mm256_div_ps(_mm256_mul_ps(v_beta, th_g), sig_den);
        const __m256 upv = has_lb ? _mm256_mul_ps(v_lb, avx2_tanh_ps(_mm256_mul_ps(u, v_ilb))) : u;
        const __m256 prod = _mm256_mul_ps(act, upv);
        _mm256_storeu_ps(h + i, st->act_is_fp16 ? avx2_round_f16_ps(prod) : avx2_round_bf16_ps(prod));
      }
#endif
      for (; i < d.F; ++i) {
        const float g = y[i];
        const float u = y[i + d.F];
        const float act = d.beta * std::tanh(g * inv_beta) / (1.0f + std::exp(-g));
        const float upv = d.lb > 0.0f ? (d.lb * std::tanh(u * inv_lb)) : u;
        h[i] = st->act_is_fp16 ? round_f16_f32(act * upv) : round_bf16_f32(act * upv);
      }

      // Prep for ITQ down (if down is ITQ and expert e is not hybrid NVFP4)
      if (dn.kind == STAGE_ITQ && dn.fmt[e] != 0) {
        const float* pis_e = nullptr;
        if (dn.pis != nullptr) {
          pis_e = dn.pis_per_expert ? (dn.pis + size_t(e) * dn.cols) : dn.pis;
        }
        itq_prep_row_cpu(h, pis_e, dn.su, dn.cols, dn.block_in,
                         st->dn_xq[0] + size_t(s) * dn.cols,
                         st->dn_xq[1] + size_t(s) * dn.cols,
                         st->dn_xq[2] + size_t(s) * dn.cols,
                         st->dn_xs + size_t(s) * (dn.cols >> 5));
      }
    }
  }
  st->bar.wait(nthreads);

  // Phase 2: down GEMV across (group, row_block_64)
  {
    const StageDesc& sg = d.dn;
    const int n_rb = (sg.kind == STAGE_ITQ) ? (sg.rows / 16) : ((sg.rows + 63) / 64);
    const int rb_step = (sg.kind == STAGE_ITQ) ? 2 : 1;
    const int chunks_per_g = (n_rb + rb_step - 1) / rb_step;
    const int total = st->num_groups * chunks_per_g;

    while (true) {
      int idx = st->next_dn.fetch_add(1, std::memory_order_relaxed);
      if (idx >= total) break;
      const int gi = idx / chunks_per_g;
      const int ci = idx - gi * chunks_per_g;
      const auto& grp = st->groups[gi];
      const int e = grp.e;
      const int m = grp.count;

      if (sg.kind == STAGE_ITQ) {
        const int f = sg.fmt[e];
        const int rb0 = ci * rb_step;
        const int rb1 = (rb0 + rb_step < n_rb) ? (rb0 + rb_step) : n_rb;
        if (f == 0 && sg.nv_data != nullptr) {
          const int nv_idx = sg.nv_slot[e];
          const uint8_t* wbase = sg.nv_data + size_t(nv_idx) * sg.rows * sg.nv_row_bytes;
          const int r0 = rb0 * 16, r1 = rb1 * 16;
          if (m == 1) {
            gguf_rows_dot_m1(40, wbase, sg.nv_row_bytes, r0, r1, sg.cols,
                             st->h_f32 + size_t(grp.slots[0]) * sg.cols,
                             st->dn_out + size_t(grp.slots[0]) * sg.rows, d.iq);
          } else {
            const float* xs[16];
            for (int g = 0; g < m; ++g) xs[g] = st->h_f32 + size_t(grp.slots[g]) * sg.cols;
            for (int r = r0; r < r1; ++r) {
              float acc[16];
              gguf_row_dot_multi(40, wbase + size_t(r) * sg.nv_row_bytes, sg.cols, xs, m, acc, d.iq);
              for (int g = 0; g < m; ++g) st->dn_out[size_t(grp.slots[g]) * sg.rows + r] = acc[g];
            }
          }
        } else {
          const int lay = itq_xq_layout(f);
          const int8_t* xqs[16];
          const float* xss[16];
          const int n32 = sg.cols >> 5;
          for (int g = 0; g < m; ++g) {
            xqs[g] = st->dn_xq[lay] + size_t(grp.slots[g]) * sg.cols;
            xss[g] = st->dn_xs + size_t(grp.slots[g]) * n32;
          }
          const uint32_t* ebase = sg.words + sg.woff[e];
          const int ct = sg.cols >> 4;
          const float ws = sg.wscale[e];
          for (int rb = rb0; rb < rb1; ++rb) {
            float* ys[16];
            for (int g = 0; g < m; ++g) ys[g] = st->dn_out + size_t(grp.slots[g]) * sg.rows + rb * 16;
            itq_gemv_rb_dispatch(f, ebase, rb, ct, sg.t4, sg.t2, ws, xqs, xss, m, ys);
          }
        }
      } else {
        const int r0 = ci * 64;
        const int r1 = (r0 + 64 < sg.rows) ? (r0 + 64) : sg.rows;
        const int hidx = sg.host_slot ? sg.host_slot[e] : e;
        const uint8_t* wbase = sg.data + size_t(hidx) * sg.rows * sg.row_bytes;
        if (m == 1) {
          gguf_rows_dot_m1(sg.ggml_type, wbase, sg.row_bytes, r0, r1, sg.cols,
                           st->h_f32 + size_t(grp.slots[0]) * sg.cols,
                           st->dn_out + size_t(grp.slots[0]) * sg.rows, d.iq);
        } else {
          const float* xs[16];
          for (int g = 0; g < m; ++g) xs[g] = st->h_f32 + size_t(grp.slots[g]) * sg.cols;
          for (int r = r0; r < r1; ++r) {
            float acc[16];
            gguf_row_dot_multi(sg.ggml_type, wbase + size_t(r) * sg.row_bytes, sg.cols, xs, m, acc, d.iq);
            for (int g = 0; g < m; ++g) st->dn_out[size_t(grp.slots[g]) * sg.rows + r] = acc[g];
          }
        }
      }
    }
  }
  st->bar.wait(nthreads);

  // Phase 3: down post (per active slot)
  {
    const StageDesc& dn = d.dn;
    const float inv_sqrt_dn = (dn.kind == STAGE_ITQ) ? (1.0f / std::sqrt(float(dn.block_out))) : 1.0f;
    while (true) {
      int idx = st->next_post.fetch_add(1, std::memory_order_relaxed);
      if (idx >= st->num_active) break;
      const int s = st->active_slots[idx];
      const int e = st->ids[s];
      float* y = st->dn_out + size_t(s) * dn.rows;
      if (dn.kind == STAGE_ITQ) {
        const bool is_nv = (dn.fmt[e] == 0);
        const float* pos_e = dn.pos ? (dn.pos + size_t(e) * dn.rows) : nullptr;
        const float* ps_e = (dn.pass_scale && st->pass_index >= 0)
                                ? (dn.pass_scale + (size_t(st->pass_index) * dn.E + e) * dn.rows)
                                : nullptr;
        if (is_nv) {
          const float ws = dn.wscale[e];
          for (int i = 0; i < dn.rows; ++i) {
            float v = y[i] * ws;
            if (pos_e) v *= pos_e[i];
            if (ps_e) v *= ps_e[i];
            y[i] = v;
          }
        } else {
          for (int b0 = 0; b0 < dn.rows; b0 += dn.block_out) fwht_inplace(y + b0, dn.block_out);
          itq_post_row_avx2(y, dn.rows, inv_sqrt_dn, dn.sv, pos_e, ps_e);
        }
      } else if (dn.scale != nullptr) {
        const float sc = dn.scale[e];
        for (int i = 0; i < dn.rows; ++i) y[i] *= sc;
      }
    }
  }
  st->bar.wait(nthreads);

  // Phase 4: Parallel weighted combine partitioned across column slices [c0, c1) (zero race!)
  {
    const int D = d.D;
    const int k = st->k;
    const int blocks8 = D >> 3;
    const int b0 = (blocks8 * tid) / nthreads;
    const int b1 = (blocks8 * (tid + 1)) / nthreads;
    const int c0 = b0 << 3;
    const int c1 = (tid == nthreads - 1) ? D : (b1 << 3);
    for (int i = 0; i < st->num_active; ++i) {
      const int s = st->active_slots[i];
      const int t = s / k;
      const float w = st->weights[s];
      const float* y = st->dn_out + size_t(s) * D;
      float* o = st->out_f32 + size_t(t) * D;
      int c = c0;
#if defined(__AVX2__) && defined(__FMA__)
      __m256 vw = _mm256_set1_ps(w);
      for (; c + 8 <= c1; c += 8) {
        __m256 vo = _mm256_loadu_ps(o + c);
        __m256 vy = _mm256_loadu_ps(y + c);
        _mm256_storeu_ps(o + c, _mm256_fmadd_ps(vy, vw, vo));
      }
#endif
      for (; c < c1; ++c) o[c] += y[c] * w;
    }
  }
}

static void execute_fused_moe_host(const LayerMoEDesc* desc, const uint16_t* x_bf16,
                                   const int32_t* ids, const float* weights, float* out_f32,
                                   int T, int k, int pass_index, int act_is_fp16 = 0) {
  auto& st = shared_work_state();
  st.desc = desc;
  st.x_bf16 = x_bf16;
  st.ids = ids;
  st.weights = weights;
  st.out_f32 = out_f32;
  st.T = T;
  st.k = k;
  st.pass_index = pass_index;
  st.act_is_fp16 = act_is_fp16;

  const int D = desc->D;
  const int R = T * k;

  // Build active slot list, active token list, and expert groups (reuses DDR4 weights across tokens!)
  st.num_active = 0;
  st.num_groups = 0;
  st.num_active_toks = 0;
  int16_t e_to_grp[256];
  std::memset(e_to_grp, -1, sizeof(e_to_grp));
  bool tok_active[kMaxBatchT];
  std::memset(tok_active, 0, sizeof(tok_active));

  for (int s = 0; s < R; ++s) {
    const int e = ids[s];
    if (e < 0 || e >= desc->gu.E) continue;
    if (desc->cpu_mask != nullptr && desc->cpu_mask[e] == 0) continue;
    const int t = s / k;
    if (!tok_active[t]) {
      tok_active[t] = true;
      st.active_toks[st.num_active_toks++] = t;
    }
    st.active_slots[st.num_active++] = s;
    int g = (e < 256) ? e_to_grp[e] : -1;
    if (g < 0 || st.groups[g].count >= 16) {
      g = st.num_groups++;
      st.groups[g].e = e;
      st.groups[g].count = 0;
      if (e < 256) e_to_grp[e] = static_cast<int16_t>(g);
    }
    int c = st.groups[g].count++;
    st.groups[g].slots[c] = s;
    st.groups[g].toks[c] = t;
  }

  // Zero output (even if 0 CPU experts active this step, partial-offload expects clean 0s)
  std::memset(out_f32, 0, size_t(T) * D * sizeof(float));
  if (st.num_active == 0) return;

  // Single pool().run() launch across ALL phases with adaptive yield-safe SpinBarrier!
  static const bool prof = (std::getenv("KAILLM_OFFLOAD_PROFILE_CPU") != nullptr &&
                            std::getenv("KAILLM_OFFLOAD_PROFILE_CPU")[0] == '1');
  auto t_start = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  st.next_prep.store(0, std::memory_order_relaxed);
  st.next_gu.store(0, std::memory_order_relaxed);
  st.next_mid.store(0, std::memory_order_relaxed);
  st.next_dn.store(0, std::memory_order_relaxed);
  st.next_post.store(0, std::memory_order_relaxed);
  st.bar.reset();
  pool().run(run_fused_layer_all_phases, &st);
  if (prof) {
    static std::atomic<uint64_t> calls{0}, total_us{0}, max_us{0}, total_act{0};
    uint64_t us = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t_start).count());
    uint64_t c = calls.fetch_add(1, std::memory_order_relaxed) + 1;
    uint64_t tu = total_us.fetch_add(us, std::memory_order_relaxed) + us;
    uint64_t ta = total_act.fetch_add(static_cast<uint64_t>(st.num_active), std::memory_order_relaxed) + st.num_active;
    uint64_t prev = max_us.load(std::memory_order_relaxed);
    while (us > prev && !max_us.compare_exchange_weak(prev, us, std::memory_order_relaxed)) {}
    if (c % 250 == 0) {
      std::fprintf(stderr,
                   "kaiLLM offload_cpu_prof: calls=%llu avg=%.2fms max=%.2fms avg_slots=%.2f T=%d thr=%d\n",
                   (unsigned long long)c, double(tu) / (1000.0 * c),
                   double(max_us.load(std::memory_order_relaxed)) / 1000.0,
                   double(ta) / double(c), T, pool().num_threads());
      std::fflush(stderr);
    }
  }
}

struct HostMoEJob {
  const LayerMoEDesc* desc;
  uint16_t* x_host;
  int32_t* ids_host;
  float* w_host;
  float* out_host;
  int32_t T;
  int32_t k;
  int32_t pass_index;
  int32_t act_is_fp16;
};

static void host_moe_trampoline(void* user_data) {
  const auto* job = static_cast<const HostMoEJob*>(user_data);
  execute_fused_moe_host(job->desc, job->x_host, job->ids_host, job->w_host, job->out_host,
                         job->T, job->k, job->pass_index, job->act_is_fp16);
}

// ============================================================================
// 7. Standalone single-stage CPU test harness (for unit tests on all 21 types)
// ============================================================================
struct SingleStageCtx {
  const StageDesc* sg;
  const IqTables* iq;
  const float* x_f32;
  const int8_t* xq_plain;
  const int8_t* xq_v4;
  const int8_t* xq_v2;
  const float* xs;
  const int32_t* ids;
  float* out;
  int T, k, shared, pass_index;
  std::atomic<int> next_task{0};
};

static void run_single_stage_worker(int tid, int nthreads, void* ctx) {
  (void)tid;
  (void)nthreads;
  auto* c = static_cast<SingleStageCtx*>(ctx);
  const StageDesc& sg = *c->sg;
  const int R = c->T * c->k;
  const int n_rb = (sg.kind == STAGE_ITQ) ? (sg.rows / 16) : ((sg.rows + 63) / 64);
  const int total = R * n_rb;
  const int n32 = sg.cols >> 5;
  const int ct = sg.cols >> 4;
  while (true) {
    int idx = c->next_task.fetch_add(1, std::memory_order_relaxed);
    if (idx >= total) break;
    const int s = idx / n_rb;
    const int rb = idx - s * n_rb;
    const int e = c->ids[s];
    if (e < 0 || e >= sg.E) continue;
    const int x_idx = c->shared ? (s / c->k) : s;
    if (sg.kind == STAGE_ITQ) {
      const int f = sg.fmt[e];
      if (f == 0 && sg.nv_data != nullptr) {
        const int nv_idx = sg.nv_slot[e];
        const uint8_t* wbase = sg.nv_data + size_t(nv_idx) * sg.rows * sg.nv_row_bytes;
        gguf_rows_dot_m1(40, wbase, sg.nv_row_bytes, rb * 16, rb * 16 + 16, sg.cols,
                         c->x_f32 + size_t(x_idx) * sg.cols,
                         c->out + size_t(s) * sg.rows, *c->iq);
      } else {
        const int lay = itq_xq_layout(f);
        const int8_t* xq_base = (lay == 0) ? c->xq_plain : ((lay == 1) ? c->xq_v4 : c->xq_v2);
        const int8_t* xqs[1] = {xq_base + size_t(x_idx) * sg.cols};
        const float* xss[1] = {c->xs + size_t(x_idx) * n32};
        float* ys[1] = {c->out + size_t(s) * sg.rows + rb * 16};
        itq_gemv_rb_dispatch(f, sg.words + sg.woff[e], rb, ct, sg.t4, sg.t2, sg.wscale[e], xqs, xss, 1, ys);
      }
    } else {
      const int r0 = rb * 64;
      const int r1 = (r0 + 64 < sg.rows) ? (r0 + 64) : sg.rows;
      const int hidx = sg.host_slot ? sg.host_slot[e] : e;
      const uint8_t* wbase = sg.data + size_t(hidx) * sg.rows * sg.row_bytes;
      gguf_rows_dot_m1(sg.ggml_type, wbase, sg.row_bytes, r0, r1, sg.cols,
                       c->x_f32 + size_t(x_idx) * sg.cols,
                       c->out + size_t(s) * sg.rows, *c->iq);
    }
  }
}

}  // namespace

extern "C" {

KAI_OFFLOAD_EXPORT int offload_num_threads() { return pool().num_threads(); }

KAI_OFFLOAD_EXPORT int offload_has_cuda_bridge() { return g_cuda.ensure() ? 1 : 0; }

// Synchronous CPU execution (works without CUDA, great for unit tests and profiling)
KAI_OFFLOAD_EXPORT int offload_fused_moe_cpu_sync(const void* desc_ptr, const void* x_bf16, const void* ids,
                               const void* weights, void* out_f32, int T, int k, int pass_index) {
  if (T <= 0 || T > kMaxBatchT || k <= 0 || k > kMaxTopK) return -1;
  execute_fused_moe_host(static_cast<const LayerMoEDesc*>(desc_ptr),
                         static_cast<const uint16_t*>(x_bf16),
                         static_cast<const int32_t*>(ids),
                         static_cast<const float*>(weights),
                         static_cast<float*>(out_f32), T, k, pass_index, 0);
  return 0;
}

KAI_OFFLOAD_EXPORT int offload_fused_moe_cpu_sync_f16(const void* desc_ptr, const void* x_fp16, const void* ids,
                                   const void* weights, void* out_f32, int T, int k, int pass_index) {
  if (T <= 0 || T > kMaxBatchT || k <= 0 || k > kMaxTopK) return -1;
  execute_fused_moe_host(static_cast<const LayerMoEDesc*>(desc_ptr),
                         static_cast<const uint16_t*>(x_fp16),
                         static_cast<const int32_t*>(ids),
                         static_cast<const float*>(weights),
                         static_cast<float*>(out_f32), T, k, pass_index, 1);
  return 0;
}

// Asynchronous CUDA-stream / CUDA-graph-capturable launch!
// `job_ptr` must remain valid for the lifetime of any captured CUDA graph (caller caches per (layer, pass, T, k)).
KAI_OFFLOAD_EXPORT int offload_fused_moe_cuda_async(void* job_ptr, const void* x_dev, const void* ids_dev,
                                 const void* w_dev, void* out_dev, void* stream) {
  if (!g_cuda.ensure()) return -100;
  auto* job = static_cast<HostMoEJob*>(job_ptr);
  const int T = job->T;
  const int k = job->k;
  const int D = job->desc->D;
  if (T <= 0 || T > kMaxBatchT || k <= 0 || k > kMaxTopK) return -1;

  int rc = g_cuda.memcpy_async(job->x_host, x_dev, size_t(T) * D * sizeof(uint16_t), kCudaMemcpyDeviceToHost, stream);
  if (rc) return rc;
  rc = g_cuda.memcpy_async(job->ids_host, ids_dev, size_t(T) * k * sizeof(int32_t), kCudaMemcpyDeviceToHost, stream);
  if (rc) return rc;
  rc = g_cuda.memcpy_async(job->w_host, w_dev, size_t(T) * k * sizeof(float), kCudaMemcpyDeviceToHost, stream);
  if (rc) return rc;
  rc = g_cuda.launch_host_func(stream, host_moe_trampoline, job);
  if (rc) return rc;
  rc = g_cuda.memcpy_async(out_dev, job->out_host, size_t(T) * D * sizeof(float), kCudaMemcpyHostToDevice, stream);
  return rc;
}

}  // extern "C"

namespace {

int offload_single_stage_cpu_impl(const void* stage_ptr, const void* iq_ptr, const void* x_16,
                                  const void* ids, void* out_f32, int T, int k, int shared,
                                  int pass_index, int act_is_fp16) {
  const auto* sg = static_cast<const StageDesc*>(stage_ptr);
  const auto* iq = static_cast<const IqTables*>(iq_ptr);
  const int n_act = shared ? T : (T * k);
  std::vector<float> xf(size_t(n_act) * sg->cols);
  const auto* xb = static_cast<const uint16_t*>(x_16);
  for (int a = 0; a < n_act; ++a) {
    act16_row_to_f32(xb + size_t(a) * sg->cols, xf.data() + size_t(a) * sg->cols, sg->cols, act_is_fp16);
  }

  std::vector<int8_t> xq_plain, xq_v4, xq_v2;
  std::vector<float> xs;
  if (sg->kind == STAGE_ITQ) {
    xq_plain.resize(size_t(n_act) * sg->cols);
    xq_v4.resize(size_t(n_act) * sg->cols);
    xq_v2.resize(size_t(n_act) * sg->cols);
    xs.resize(size_t(n_act) * (sg->cols >> 5));
    for (int a = 0; a < n_act; ++a) {
      const float* pis_a = nullptr;
      if (sg->pis) {
        if (sg->pis_per_expert) {
          int e = static_cast<const int32_t*>(ids)[a];
          if (e >= 0) pis_a = sg->pis + size_t(e) * sg->cols;
        } else {
          pis_a = sg->pis;
        }
      }
      itq_prep_row_cpu(xf.data() + size_t(a) * sg->cols, pis_a, sg->su, sg->cols, sg->block_in,
                       xq_plain.data() + size_t(a) * sg->cols,
                       xq_v4.data() + size_t(a) * sg->cols,
                       xq_v2.data() + size_t(a) * sg->cols,
                       xs.data() + size_t(a) * (sg->cols >> 5));
    }
  }

  SingleStageCtx ctx;
  ctx.sg = sg;
  ctx.iq = iq;
  ctx.x_f32 = xf.data();
  ctx.xq_plain = xq_plain.empty() ? nullptr : xq_plain.data();
  ctx.xq_v4 = xq_v4.empty() ? nullptr : xq_v4.data();
  ctx.xq_v2 = xq_v2.empty() ? nullptr : xq_v2.data();
  ctx.xs = xs.empty() ? nullptr : xs.data();
  ctx.ids = static_cast<const int32_t*>(ids);
  ctx.out = static_cast<float*>(out_f32);
  ctx.T = T;
  ctx.k = k;
  ctx.shared = shared;
  ctx.pass_index = pass_index;
  ctx.next_task.store(0, std::memory_order_relaxed);
  std::memset(ctx.out, 0, size_t(T) * k * sg->rows * sizeof(float));
  pool().run(run_single_stage_worker, &ctx);

  // If ITQ, finish post-rotation + scales
  if (sg->kind == STAGE_ITQ) {
    const float inv_sqrt_out = 1.0f / std::sqrt(float(sg->block_out));
    const int R = T * k;
    for (int s = 0; s < R; ++s) {
      const int e = ctx.ids[s];
      if (e < 0 || e >= sg->E) continue;
      float* y = ctx.out + size_t(s) * sg->rows;
      const float* pos_e = sg->pos ? (sg->pos + size_t(e) * sg->rows) : nullptr;
      const float* ps_e = (sg->pass_scale && pass_index >= 0)
                              ? (sg->pass_scale + (size_t(pass_index) * sg->E + e) * sg->rows)
                              : nullptr;
      if (sg->fmt[e] == 0) {
        const float ws = sg->wscale[e];
        for (int i = 0; i < sg->rows; ++i) {
          float v = y[i] * ws;
          if (pos_e) v *= pos_e[i];
          if (ps_e) v *= ps_e[i];
          y[i] = v;
        }
      } else {
        for (int b0 = 0; b0 < sg->rows; b0 += sg->block_out) fwht_inplace(y + b0, sg->block_out);
        itq_post_row_avx2(y, sg->rows, inv_sqrt_out, sg->sv, pos_e, ps_e);
      }
    }
  }
  return 0;
}

}  // namespace

extern "C" {

// Standalone single-stage sync CPU calls (for testing individual GGUF/ITQ stages in BF16 or FP16)
KAI_OFFLOAD_EXPORT int offload_single_stage_cpu_sync(const void* stage_ptr, const void* iq_ptr, const void* x_bf16,
                                  const void* ids, void* out_f32, int T, int k, int shared, int pass_index) {
  return offload_single_stage_cpu_impl(stage_ptr, iq_ptr, x_bf16, ids, out_f32, T, k, shared, pass_index, 0);
}

KAI_OFFLOAD_EXPORT int offload_single_stage_cpu_sync_f16(const void* stage_ptr, const void* iq_ptr, const void* x_fp16,
                                      const void* ids, void* out_f32, int T, int k, int shared, int pass_index) {
  return offload_single_stage_cpu_impl(stage_ptr, iq_ptr, x_fp16, ids, out_f32, T, k, shared, pass_index, 1);
}

}  // extern "C"
