// SPDX-License-Identifier: Apache-2.0
// Fast CUDA ITQ MoE Kernels:
//   1. itq_decode_i8_all_128b: WARPS=4, 128B cache-line coalesced streaming stores
//   2. itq_moe_gemv_splitk: intra-CTA Split-K (WARPS=4, SK=2, PF=2) decode GEMV
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace {

constexpr uint32_t HASH_MUL = 0x9E3779B1u;

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

bool use_pdl() {
  static int cached = -1;
  if (cached < 0) {
    const char* env = std::getenv("ITQ_PDL");
    int on = !(env != nullptr && env[0] == '0');
    if (on) {
      int device = 0, major = 0;
      cudaGetDevice(&device);
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
      on = major >= 9;
    }
    cached = on;
  }
  return cached == 1;
}

int sm_count() {
  static int cached = 0;
  if (!cached) {
    int device = 0;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&cached, cudaDevAttrMultiProcessorCount, device);
    if (cached <= 0) cached = 1;
  }
  return cached;
}

template <typename... KArgs, typename... Args>
int launch_k(void (*kern)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream, Args... args) {
  if (!use_pdl()) {
    kern<<<grid, block, smem, stream>>>(args...);
    return int(cudaGetLastError());
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  return int(cudaLaunchKernelEx(&cfg, kern, args...));
}

template <int TB>
__device__ __forceinline__ int lut(const int* __restrict__ table, uint32_t s) {
  return table[(s * HASH_MUL) >> (32 - TB)];
}

__host__ __device__ constexpr bool fmt_v2(int F) { return F >= 32; }
__host__ __device__ constexpr int fmt_step_bits(int F) { return F >= 32 ? F - 32 : F; }
__host__ __device__ constexpr int fmt_steps_per_row(int F) { return F >= 32 ? 8 : 4; }
__host__ __device__ constexpr int fmt_words(int F) { return F >= 32 ? 4 * (F - 32) : 2 * F; }

template <int BPS>
__host__ __device__ constexpr bool two_words() {
  constexpr int B = fmt_step_bits(BPS), SPR = fmt_steps_per_row(BPS), TBITS = 32 * fmt_words(BPS);
  for (int r = 0; r < 16; ++r)
    if (((((SPR * r + 1) * B - 16 + TBITS) % TBITS) & 31) + (SPR - 1) * B + 16 > 64) return false;
  return true;
}

template <int BPS>
__device__ __forceinline__ int window_start(int r) {
  constexpr int B = fmt_step_bits(BPS), SPR = fmt_steps_per_row(BPS), TBITS = 32 * fmt_words(BPS);
  return ((SPR * r + 1) * B - 16 + TBITS) % TBITS;
}

template <int BPS>
struct TileWords {
  uint32_t w0, w1;
};

template <int BPS>
__device__ __forceinline__ TileWords<BPS> load_tile_words(const uint32_t* __restrict__ tile, int r, bool valid) {
  constexpr int TW = fmt_words(BPS);
  TileWords<BPS> t;
  t.w0 = (valid && r < TW) ? __ldg(tile + r) : 0u;
  t.w1 = (TW > 16 && valid && r + 16 < TW) ? __ldg(tile + r + 16) : 0u;
  return t;
}

template <int BPS, int TB>
__device__ __forceinline__ void decode_row_words(const TileWords<BPS>& t, int r, int lane_base,
                                                 const int* __restrict__ table, int (&w)[4]) {
  if constexpr (!fmt_v2(BPS)) {
    uint32_t st[4];
    if constexpr (BPS == 8) {
      const uint32_t prev = __shfl_sync(0xffffffffu, t.w0, lane_base | ((r + 15) & 15));
      st[0] = __funnelshift_r(prev, t.w0, 24) & 0xffffu;
      st[1] = t.w0 & 0xffffu;
      st[2] = (t.w0 >> 8) & 0xffffu;
      st[3] = (t.w0 >> 16) & 0xffffu;
    } else if constexpr (BPS == 4) {
      const uint32_t ww = __shfl_sync(0xffffffffu, t.w0, lane_base | (r >> 1));
      const uint32_t mine = (r & 1) ? (ww >> 16) : (ww & 0xffffu);
      const uint32_t prev = __shfl_sync(0xffffffffu, mine, lane_base | ((r + 15) & 15));
      const uint32_t win = (mine << 16) | prev;
      st[0] = (win >> 4) & 0xffffu;
      st[1] = (win >> 8) & 0xffffu;
      st[2] = (win >> 12) & 0xffffu;
      st[3] = win >> 16;
    } else {
      constexpr int TW = fmt_words(BPS);
      const int ws = window_start<BPS>(r);
      const int wi = ws >> 5, o = ws & 31;
      uint32_t v[3] = {0u, 0u, 0u};
      constexpr int NW = two_words<BPS>() ? 2 : 3;
#pragma unroll
      for (int j = 0; j < NW; ++j) {
        const int idx = (wi + j) % TW;
        const uint32_t a = __shfl_sync(0xffffffffu, t.w0, lane_base | (idx & 15));
        if constexpr (TW > 16) {
          const uint32_t b = __shfl_sync(0xffffffffu, t.w1, lane_base | (idx & 15));
          v[j] = idx < 16 ? a : b;
        } else {
          v[j] = a;
        }
      }
      const uint32_t x0 = __funnelshift_r(v[0], v[1], o);
      const uint32_t x1 = __funnelshift_r(v[1], v[2], o);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int s = k * BPS;
        const uint32_t win = s + 16 <= 32 ? x0 >> s : s >= 32 ? x1 >> (s - 32) : __funnelshift_r(x0, x1, s);
        st[k] = win & 0xffffu;
      }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = lut<TB>(table, st[k]);
  } else {
    constexpr int B = fmt_step_bits(BPS), TW = fmt_words(BPS);
    const int ws = window_start<BPS>(r);
    const int wi = ws >> 5, o = ws & 31;
    uint32_t v[3] = {0u, 0u, 0u};
    constexpr int NW = two_words<BPS>() ? 2 : 3;
#pragma unroll
    for (int j = 0; j < NW; ++j) {
      const int idx = (wi + j) % TW;
      const uint32_t a = __shfl_sync(0xffffffffu, t.w0, lane_base | (idx & 15));
      if constexpr (TW > 16) {
        const uint32_t b = __shfl_sync(0xffffffffu, t.w1, lane_base | (idx & 15));
        v[j] = idx < 16 ? a : b;
      } else {
        v[j] = a;
      }
    }
    const uint32_t x0 = __funnelshift_r(v[0], v[1], o);
    const uint32_t x1 = __funnelshift_r(v[1], v[2], o);
    const uint32_t x2 = (7 * B + 16 > 64) ? __funnelshift_r(v[2], 0u, o) : 0u;
    int e[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int s = k * B;
      const uint32_t win = s + 16 <= 32 ? x0 >> s
                         : s + 16 <= 64 ? (s >= 32 ? x1 >> (s - 32) : __funnelshift_r(x0, x1, s))
                         : s >= 64 ? x2 >> (s - 64) : __funnelshift_r(x1, x2, s - 32);
      e[k] = lut<TB>(table, win & 0xffffu);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = int(__byte_perm(uint32_t(e[2 * k]), uint32_t(e[2 * k + 1]), 0x5410));
  }
}

// ============================================================================
// 1. itq_decode_i8_all_128b: WARPS=4, 128B full-cache-line streaming stores
// ============================================================================
template <int BPS, int TB>
__device__ __forceinline__ void decode_oct_item(const uint32_t* __restrict__ ebase, int base_tile,
                                                int r, int half, int lane_base, const int* __restrict__ table,
                                                uint4* my_stile) {
  constexpr int TW = fmt_words(BPS);
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    const TileWords<BPS> tw = load_tile_words<BPS>(ebase + size_t(base_tile + g * 2 + half) * TW, r, true);
    int wd[4];
    decode_row_words<BPS, TB>(tw, r, lane_base, table, wd);
    my_stile[r * 8 + g * 2 + half] = make_uint4(uint32_t(wd[0]), uint32_t(wd[1]), uint32_t(wd[2]), uint32_t(wd[3]));
  }
}

__device__ __noinline__ void decode_oct_rare(int f, const uint32_t* __restrict__ ebase, int base_tile,
                                             int r, int half, int lane_base,
                                             const int* __restrict__ t4, const int* __restrict__ t2,
                                             uint4* my_stile) {
  switch (f) {
    case 10: decode_oct_item<10, 12>(ebase, base_tile, r, half, lane_base, t4, my_stile); break;
    case 12: decode_oct_item<12, 12>(ebase, base_tile, r, half, lane_base, t4, my_stile); break;
    case 35: decode_oct_item<35, 10>(ebase, base_tile, r, half, lane_base, t2, my_stile); break;
    case 36: decode_oct_item<36, 10>(ebase, base_tile, r, half, lane_base, t2, my_stile); break;
    default: break;
  }
}

template <bool USE_STCS>
__global__ void __launch_bounds__(128)
itq_decode_i8_all_128b_kernel(const uint32_t* __restrict__ words, const long long* __restrict__ woff,
                              const int* __restrict__ fmt, const int* __restrict__ table4_g,
                              const int* __restrict__ table2_g, int8_t* __restrict__ w8,
                              int E, int m, int n) {
  extern __shared__ int smem_raw[];
  int* t4 = smem_raw;
  int* t2 = t4 + (table4_g ? 4096 : 0);
  uint4* s_tiles = reinterpret_cast<uint4*>(t2 + (table2_g ? 1024 : 0));

  if (table4_g) for (int i = threadIdx.x; i < 4096; i += 128) t4[i] = table4_g[i];
  if (table2_g) for (int i = threadIdx.x; i < 1024; i += 128) t2[i] = table2_g[i];
  __syncthreads();

  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int r = lane & 15, half = lane >> 4, lane_base = lane & 16;
  const int rt = m >> 4, ct = n >> 4, octs = ct >> 3;
  const int octs_per_exp = rt * octs;
  const int total_octs = E * octs_per_exp;
  uint4* my_stile = s_tiles + warp * 128;

  for (int item = blockIdx.x * 4 + warp; item < total_octs; item += gridDim.x * 4) {
    const int e = item / octs_per_exp;
    const int rem = item - e * octs_per_exp;
    const int rb = rem / octs;
    const int o = rem - rb * octs;
    const int base_tile = rb * ct + o * 8;
    const int f = __ldg(fmt + e);
    if (f == 0) continue;
    const uint32_t* ebase = words + __ldg(woff + e);
    switch (f) {
      case 4:  decode_oct_item<4, 12>(ebase, base_tile, r, half, lane_base, t4, my_stile); break;
      case 5:  decode_oct_item<5, 12>(ebase, base_tile, r, half, lane_base, t4, my_stile); break;
      case 6:  decode_oct_item<6, 12>(ebase, base_tile, r, half, lane_base, t4, my_stile); break;
      case 7:  decode_oct_item<7, 12>(ebase, base_tile, r, half, lane_base, t4, my_stile); break;
      case 8:  decode_oct_item<8, 12>(ebase, base_tile, r, half, lane_base, t4, my_stile); break;
      case 9:  decode_oct_item<9, 12>(ebase, base_tile, r, half, lane_base, t4, my_stile); break;
      case 11: decode_oct_item<11, 12>(ebase, base_tile, r, half, lane_base, t4, my_stile); break;
      case 37: decode_oct_item<37, 10>(ebase, base_tile, r, half, lane_base, t2, my_stile); break;
      case 38: decode_oct_item<38, 10>(ebase, base_tile, r, half, lane_base, t2, my_stile); break;
      case 39: decode_oct_item<39, 10>(ebase, base_tile, r, half, lane_base, t2, my_stile); break;
      case 40: decode_oct_item<40, 10>(ebase, base_tile, r, half, lane_base, t2, my_stile); break;
      default: decode_oct_rare(f, ebase, base_tile, r, half, lane_base, t4, t2, my_stile); break;
    }
    __syncwarp();
    const int row_lo = lane >> 3;
    const int c8 = lane & 7;
    int8_t* dst = w8 + (size_t(e) * m + size_t(rb * 16 + row_lo)) * n + size_t(o * 8 + c8) * 16;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      uint4* dp = reinterpret_cast<uint4*>(dst + size_t(k * 4) * n);
      const uint4 val = my_stile[(row_lo + k * 4) * 8 + c8];
      if constexpr (USE_STCS) {
        __stcs(dp, val);
      } else {
        *dp = val;
      }
    }
  }
}

// ============================================================================
// 2. Intra-CTA Split-K Decode GEMV (WARPS=4, SK=2, PF=2 — bit-exact)
// ============================================================================
template <int BPS, int TB, int PF>
__device__ __forceinline__ float gemv_slice_single(const uint32_t* __restrict__ ebase, int rb, int ct,
                                                   int p_begin, int p_end, const int* __restrict__ table,
                                                   const int* __restrict__ xq, const float* __restrict__ xs,
                                                   int nb, int b, int lane) {
  constexpr int TW = fmt_words(BPS);
  const int r = lane & 15, half = lane >> 4, lane_base = lane & 16;
  const uint32_t* rowtiles = ebase + size_t(rb) * ct * TW;
  float acc = 0.f;
  for (int q = p_begin; q < p_end; q += 2 * PF) {
    TileWords<BPS> wbuf[PF][2];
    int pidx[PF];
    bool valid[PF];
#pragma unroll
    for (int i = 0; i < PF; ++i) {
      const int p = q + half + 2 * i;
      valid[i] = p < p_end;
      pidx[i] = valid[i] ? p : 0;
#pragma unroll
      for (int t = 0; t < 2; ++t)
        wbuf[i][t] = load_tile_words<BPS>(rowtiles + size_t(2 * pidx[i] + t) * TW, r, valid[i]);
    }
#pragma unroll
    for (int i = 0; i < PF; ++i) {
      int part = 0;
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        int w[4];
        decode_row_words<BPS, TB>(wbuf[i][t], r, lane_base, table, w);
        const int4 xv = __ldg(reinterpret_cast<const int4*>(xq) + (size_t(pidx[i]) * nb + b) * 2 + t);
        part = __dp4a(w[0], xv.x, part);
        part = __dp4a(w[1], xv.y, part);
        part = __dp4a(w[2], xv.z, part);
        part = __dp4a(w[3], xv.w, part);
      }
      if (valid[i]) acc += float(part) * __ldg(xs + size_t(pidx[i]) * nb + b);
    }
  }
  return acc;
}

__device__ __noinline__ float gemv_slice_rare(int f, const uint32_t* __restrict__ ebase, int rb, int ct,
                                              int p_begin, int p_end, const int* __restrict__ t4,
                                              const int* __restrict__ t2, const int* __restrict__ xq,
                                              const float* __restrict__ xs, int nb, int b, int lane) {
  switch (f) {
    case 10: return gemv_slice_single<10, 12, 2>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane);
    case 12: return gemv_slice_single<12, 12, 2>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane);
    case 35: return gemv_slice_single<35, 10, 2>(ebase, rb, ct, p_begin, p_end, t2, xq, xs, nb, b, lane);
    case 36: return gemv_slice_single<36, 10, 2>(ebase, rb, ct, p_begin, p_end, t2, xq, xs, nb, b, lane);
    default: return 0.f;
  }
}

__global__ void __launch_bounds__(128)
itq_moe_gemv_sk2_kernel(const uint32_t* __restrict__ words, const long long* __restrict__ woff,
                        const int* __restrict__ fmt, const float* __restrict__ wscale, const int* __restrict__ ids,
                        int rows, int act_div, const int* __restrict__ table4_g, const int* __restrict__ table2_g,
                        const int* __restrict__ xq, const float* __restrict__ xs, int nb, float* __restrict__ y,
                        int m, int n) {
  extern __shared__ int smem_raw[];
  int* t4 = smem_raw;
  int* t2 = t4 + (table4_g ? 4096 : 0);
  float* red = reinterpret_cast<float*>(t2 + (table2_g ? 1024 : 0));  // [2 groups][2 sk][16]

  if (table4_g) for (int i = threadIdx.x; i < 4096; i += 128) t4[i] = table4_g[i];
  if (table2_g) for (int i = threadIdx.x; i < 1024; i += 128) t2[i] = table2_g[i];
  __syncthreads();
  pdl_trigger();
  pdl_wait();

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int grp = warp >> 1;  // 0..1
  const int ks = warp & 1;    // 0..1
  const int r = lane & 15, half = lane >> 4;
  const int rt = m >> 4, ct = n >> 4, pairs = ct >> 1;
  const int items = rows * rt;

  const int chunk = (pairs + 1) >> 1;
  const int p_begin = ks * chunk;
  const int p_end = (ks == 0) ? (chunk < pairs ? chunk : pairs) : pairs;

  const int total_iters = (items + gridDim.x * 2 - 1) / (gridDim.x * 2);
  for (int it = 0; it < total_iters; ++it) {
    const int item = (it * gridDim.x + blockIdx.x) * 2 + grp;
    float total = 0.f;
    int row = 0, rb = 0, e = -1, f = 0;
    if (item < items) {
      row = item / rt;
      rb = item - row * rt;
      e = __ldg(ids + row);
      if (e >= 0) {
        f = __ldg(fmt + e);
        if (f != 0 && p_begin < p_end) {
          const int b = row / act_div;
          const uint32_t* ebase = words + __ldg(woff + e);
          float acc = 0.f;
          switch (f) {
            case 4:  acc = gemv_slice_single<4, 12, 2>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane); break;
            case 5:  acc = gemv_slice_single<5, 12, 2>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane); break;
            case 6:  acc = gemv_slice_single<6, 12, 2>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane); break;
            case 7:  acc = gemv_slice_single<7, 12, 2>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane); break;
            case 8:  acc = gemv_slice_single<8, 12, 2>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane); break;
            case 9:  acc = gemv_slice_single<9, 12, 2>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane); break;
            case 11: acc = gemv_slice_single<11, 12, 2>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane); break;
            case 37: acc = gemv_slice_single<37, 10, 2>(ebase, rb, ct, p_begin, p_end, t2, xq, xs, nb, b, lane); break;
            case 38: acc = gemv_slice_single<38, 10, 2>(ebase, rb, ct, p_begin, p_end, t2, xq, xs, nb, b, lane); break;
            case 39: acc = gemv_slice_single<39, 10, 2>(ebase, rb, ct, p_begin, p_end, t2, xq, xs, nb, b, lane); break;
            case 40: acc = gemv_slice_single<40, 10, 2>(ebase, rb, ct, p_begin, p_end, t2, xq, xs, nb, b, lane); break;
            default: acc = gemv_slice_rare(f, ebase, rb, ct, p_begin, p_end, t4, t2, xq, xs, nb, b, lane); break;
          }
          total = acc + __shfl_xor_sync(0xffffffffu, acc, 16);
        }
      }
    }
    if (half == 0) red[(grp * 2 + ks) * 16 + r] = total;
    __syncthreads();
    if (ks == 0 && half == 0 && item < items && e >= 0 && f != 0) {
      const float sum = red[(grp * 2 + 0) * 16 + r] + red[(grp * 2 + 1) * 16 + r];
      y[size_t(row) * m + rb * 16 + r] = sum * __ldg(wscale + e);
    }
    if (it + 1 < total_iters) __syncthreads();
  }
}

// 2b. Intra-CTA Split-K=4 Decode GEMV (WARPS=4, SK=4, 1 row-tile/CTA — ideal for small R <= 8)
__global__ void __launch_bounds__(128)
itq_moe_gemv_sk4_kernel(const uint32_t* __restrict__ words, const long long* __restrict__ woff,
                        const int* __restrict__ fmt, const float* __restrict__ wscale, const int* __restrict__ ids,
                        int rows, int act_div, const int* __restrict__ table4_g, const int* __restrict__ table2_g,
                        const int* __restrict__ xq, const float* __restrict__ xs, int nb, float* __restrict__ y,
                        int m, int n) {
  extern __shared__ int smem_raw[];
  int* t4 = smem_raw;
  int* t2 = t4 + (table4_g ? 4096 : 0);
  float* red = reinterpret_cast<float*>(t2 + (table2_g ? 1024 : 0));  // [4 sk][16]

  if (table4_g) for (int i = threadIdx.x; i < 4096; i += 128) t4[i] = table4_g[i];
  if (table2_g) for (int i = threadIdx.x; i < 1024; i += 128) t2[i] = table2_g[i];
  __syncthreads();
  pdl_trigger();
  pdl_wait();

  const int lane = threadIdx.x & 31;
  const int ks = threadIdx.x >> 5;  // 0..3
  const int r = lane & 15, half = lane >> 4;
  const int rt = m >> 4, ct = n >> 4, pairs = ct >> 1;
  const int items = rows * rt;

  const int chunk = (pairs + 3) >> 2;
  const int p_begin = ks * chunk;
  const int p_end = (ks == 3) ? pairs : min(pairs, p_begin + chunk);

  const int total_iters = (items + gridDim.x - 1) / gridDim.x;
  for (int it = 0; it < total_iters; ++it) {
    const int item = it * gridDim.x + blockIdx.x;
    float total = 0.f;
    int row = 0, rb = 0, e = -1, f = 0;
    if (item < items) {
      row = item / rt;
      rb = item - row * rt;
      e = __ldg(ids + row);
      if (e >= 0) {
        f = __ldg(fmt + e);
        if (f != 0 && p_begin < p_end) {
          const int b = row / act_div;
          const uint32_t* ebase = words + __ldg(woff + e);
          float acc = 0.f;
          switch (f) {
            case 4:  acc = gemv_slice_single<4, 12, 2>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane); break;
            case 5:  acc = gemv_slice_single<5, 12, 2>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane); break;
            case 6:  acc = gemv_slice_single<6, 12, 2>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane); break;
            case 7:  acc = gemv_slice_single<7, 12, 2>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane); break;
            case 8:  acc = gemv_slice_single<8, 12, 2>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane); break;
            case 9:  acc = gemv_slice_single<9, 12, 2>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane); break;
            case 11: acc = gemv_slice_single<11, 12, 2>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane); break;
            case 37: acc = gemv_slice_single<37, 10, 2>(ebase, rb, ct, p_begin, p_end, t2, xq, xs, nb, b, lane); break;
            case 38: acc = gemv_slice_single<38, 10, 2>(ebase, rb, ct, p_begin, p_end, t2, xq, xs, nb, b, lane); break;
            case 39: acc = gemv_slice_single<39, 10, 2>(ebase, rb, ct, p_begin, p_end, t2, xq, xs, nb, b, lane); break;
            case 40: acc = gemv_slice_single<40, 10, 2>(ebase, rb, ct, p_begin, p_end, t2, xq, xs, nb, b, lane); break;
            default: acc = gemv_slice_rare(f, ebase, rb, ct, p_begin, p_end, t4, t2, xq, xs, nb, b, lane); break;
          }
          total = acc + __shfl_xor_sync(0xffffffffu, acc, 16);
        }
      }
    }
    if (half == 0) red[ks * 16 + r] = total;
    __syncthreads();
    if (ks == 0 && half == 0 && item < items && e >= 0 && f != 0) {
      const float sum = (red[0 * 16 + r] + red[1 * 16 + r]) + (red[2 * 16 + r] + red[3 * 16 + r]);
      y[size_t(row) * m + rb * 16 + r] = sum * __ldg(wscale + e);
    }
    if (it + 1 < total_iters) __syncthreads();
  }
}

// 2c. Single-warp-per-row-tile Decode GEMV (WARPS=4, PF=2 or PF=4, inlined case 4, skips f==0/e<0 without writing y)
//     Bit-exact with itq_moe_gemv_all_pdl AND safe for concurrent hybrid ITQ+NVFP4 side-stream execution!
template <int PF>
__global__ void __launch_bounds__(128)
itq_moe_gemv_all_fast_kernel(const uint32_t* __restrict__ words, const long long* __restrict__ woff,
                             const int* __restrict__ fmt, const float* __restrict__ wscale, const int* __restrict__ ids,
                             int rows, int act_div, const int* __restrict__ table4_g, const int* __restrict__ table2_g,
                             const int* __restrict__ xq, const float* __restrict__ xs, int nb, float* __restrict__ y,
                             int m, int n) {
  extern __shared__ int smem_raw[];
  int* t4 = smem_raw;
  int* t2 = t4 + (table4_g ? 4096 : 0);

  if (table4_g) for (int i = threadIdx.x; i < 4096; i += 128) t4[i] = table4_g[i];
  if (table2_g) for (int i = threadIdx.x; i < 1024; i += 128) t2[i] = table2_g[i];
  __syncthreads();
  pdl_trigger();
  pdl_wait();

  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int r = lane & 15, half = lane >> 4;
  const int rt = m >> 4, ct = n >> 4, pairs = ct >> 1;
  const int items = rows * rt;

  for (int item = blockIdx.x * 4 + warp; item < items; item += gridDim.x * 4) {
    const int row = item / rt;
    const int rb = item - row * rt;
    const int e = __ldg(ids + row);
    if (e < 0) continue;
    const int f = __ldg(fmt + e);
    if (f == 0) continue;
    const int b = row / act_div;
    const uint32_t* ebase = words + __ldg(woff + e);
    float acc = 0.f;
    switch (f) {
      case 4:  acc = gemv_slice_single<4, 12, PF>(ebase, rb, ct, 0, pairs, t4, xq, xs, nb, b, lane); break;
      case 5:  acc = gemv_slice_single<5, 12, PF>(ebase, rb, ct, 0, pairs, t4, xq, xs, nb, b, lane); break;
      case 6:  acc = gemv_slice_single<6, 12, PF>(ebase, rb, ct, 0, pairs, t4, xq, xs, nb, b, lane); break;
      case 7:  acc = gemv_slice_single<7, 12, PF>(ebase, rb, ct, 0, pairs, t4, xq, xs, nb, b, lane); break;
      case 8:  acc = gemv_slice_single<8, 12, PF>(ebase, rb, ct, 0, pairs, t4, xq, xs, nb, b, lane); break;
      case 9:  acc = gemv_slice_single<9, 12, PF>(ebase, rb, ct, 0, pairs, t4, xq, xs, nb, b, lane); break;
      case 11: acc = gemv_slice_single<11, 12, PF>(ebase, rb, ct, 0, pairs, t4, xq, xs, nb, b, lane); break;
      case 37: acc = gemv_slice_single<37, 10, PF>(ebase, rb, ct, 0, pairs, t2, xq, xs, nb, b, lane); break;
      case 38: acc = gemv_slice_single<38, 10, PF>(ebase, rb, ct, 0, pairs, t2, xq, xs, nb, b, lane); break;
      case 39: acc = gemv_slice_single<39, 10, PF>(ebase, rb, ct, 0, pairs, t2, xq, xs, nb, b, lane); break;
      case 40: acc = gemv_slice_single<40, 10, PF>(ebase, rb, ct, 0, pairs, t2, xq, xs, nb, b, lane); break;
      default: acc = gemv_slice_rare(f, ebase, rb, ct, 0, pairs, t4, t2, xq, xs, nb, b, lane); break;
    }
    const float total = acc + __shfl_xor_sync(0xffffffffu, acc, 16);
    if (half == 0) y[size_t(row) * m + rb * 16 + r] = total * __ldg(wscale + e);
  }
}

// ============================================================================
// 3. Expert-Grouped BM=4 / BM=8 Decode/Verify GEMV (shares weight decode across <=BM tokens)
//    Bit-exact with itq_moe_gemv_all_pdl, zero extra workspace VRAM!
// ============================================================================
template <int BPS, int TB, int BM>
__device__ __forceinline__ void gemv_grouped_tile(const uint32_t* __restrict__ ebase, int rb, int ct,
                                                  const int* __restrict__ table,
                                                  const int* __restrict__ xq, const float* __restrict__ xs,
                                                  int nb, const int (&b_idx)[BM], int cnt, int lane,
                                                  float (&acc)[BM]) {
  constexpr int TW = fmt_words(BPS);
  const int r = lane & 15, half = lane >> 4, lane_base = lane & 16;
  const int pairs = ct >> 1;
  const uint32_t* rowtiles = ebase + size_t(rb) * ct * TW;
#pragma unroll
  for (int g = 0; g < BM; ++g) acc[g] = 0.f;

  for (int q = 0; q < pairs; q += 4) {
    TileWords<BPS> wbuf[2][2];
    int pidx[2];
    bool valid[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int p = q + half + 2 * i;
      valid[i] = p < pairs;
      pidx[i] = valid[i] ? p : 0;
#pragma unroll
      for (int t = 0; t < 2; ++t)
        wbuf[i][t] = load_tile_words<BPS>(rowtiles + size_t(2 * pidx[i] + t) * TW, r, valid[i]);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      int w0[4], w1[4];
      decode_row_words<BPS, TB>(wbuf[i][0], r, lane_base, table, w0);
      decode_row_words<BPS, TB>(wbuf[i][1], r, lane_base, table, w1);
      if (valid[i]) {
        const size_t p_nb = size_t(pidx[i]) * nb;
#pragma unroll
        for (int g = 0; g < BM; ++g) {
          if (g < cnt) {
            const int b = b_idx[g];
            const int4 xv0 = __ldg(reinterpret_cast<const int4*>(xq) + (p_nb + b) * 2 + 0);
            const int4 xv1 = __ldg(reinterpret_cast<const int4*>(xq) + (p_nb + b) * 2 + 1);
            int part = 0;
            part = __dp4a(w0[0], xv0.x, part);
            part = __dp4a(w0[1], xv0.y, part);
            part = __dp4a(w0[2], xv0.z, part);
            part = __dp4a(w0[3], xv0.w, part);
            part = __dp4a(w1[0], xv1.x, part);
            part = __dp4a(w1[1], xv1.y, part);
            part = __dp4a(w1[2], xv1.z, part);
            part = __dp4a(w1[3], xv1.w, part);
            acc[g] += float(part) * __ldg(xs + p_nb + b);
          }
        }
      }
    }
  }
}

template <int BM>
__device__ __noinline__ void gemv_grouped_rare(int f, const uint32_t* __restrict__ ebase, int rb, int ct,
                                               const int* __restrict__ t4, const int* __restrict__ t2,
                                               const int* __restrict__ xq, const float* __restrict__ xs,
                                               int nb, const int (&b_idx)[BM], int cnt, int lane, float (&acc)[BM]) {
  switch (f) {
    case 10: gemv_grouped_tile<10, 12, BM>(ebase, rb, ct, t4, xq, xs, nb, b_idx, cnt, lane, acc); break;
    case 12: gemv_grouped_tile<12, 12, BM>(ebase, rb, ct, t4, xq, xs, nb, b_idx, cnt, lane, acc); break;
    case 35: gemv_grouped_tile<35, 10, BM>(ebase, rb, ct, t2, xq, xs, nb, b_idx, cnt, lane, acc); break;
    case 36: gemv_grouped_tile<36, 10, BM>(ebase, rb, ct, t2, xq, xs, nb, b_idx, cnt, lane, acc); break;
    default:
#pragma unroll
      for (int g = 0; g < BM; ++g) acc[g] = 0.f;
      break;
  }
}

template <int BM>
__global__ void __launch_bounds__(128)
itq_moe_gemv_grouped_kernel(const uint32_t* __restrict__ words, const long long* __restrict__ woff,
                            const int* __restrict__ fmt, const float* __restrict__ wscale,
                            const int* __restrict__ perm, const int* __restrict__ tile_row0,
                            const int* __restrict__ tile_row_end, const int* __restrict__ tile_expert,
                            int max_tiles, int act_div,
                            const int* __restrict__ table4_g, const int* __restrict__ table2_g,
                            const int* __restrict__ xq, const float* __restrict__ xs, int nb,
                            float* __restrict__ y, int m, int n) {
  extern __shared__ int smem_raw[];
  int* t4 = smem_raw;
  int* t2 = t4 + (table4_g ? 4096 : 0);

  if (table4_g) for (int i = threadIdx.x; i < 4096; i += 128) t4[i] = table4_g[i];
  if (table2_g) for (int i = threadIdx.x; i < 1024; i += 128) t2[i] = table2_g[i];
  __syncthreads();
  pdl_wait();

  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int r = lane & 15, half = lane >> 4;
  const int rt = m >> 4, ct = n >> 4;
  const int items = max_tiles * rt;

  for (int item = blockIdx.x * 4 + warp; item < items; item += gridDim.x * 4) {
    const int tile = item / rt;
    const int rb = item - tile * rt;
    const int e = __ldg(tile_expert + tile);
    if (e < 0) continue;
    const int f = __ldg(fmt + e);
    if (f == 0) continue;
    const int r0 = __ldg(tile_row0 + tile);
    const int r1 = __ldg(tile_row_end + tile);
    const int cnt = r1 - r0;
    if (cnt <= 0) continue;
    int ridx[BM], b_idx[BM];
#pragma unroll
    for (int g = 0; g < BM; ++g) {
      if (g < cnt) {
        ridx[g] = __ldg(perm + r0 + g);
        b_idx[g] = ridx[g] / act_div;
      } else {
        ridx[g] = 0;
        b_idx[g] = 0;
      }
    }
    const uint32_t* ebase = words + __ldg(woff + e);
    float acc[BM];
    switch (f) {
      case 4:  gemv_grouped_tile<4, 12, BM>(ebase, rb, ct, t4, xq, xs, nb, b_idx, cnt, lane, acc); break;
      case 5:  gemv_grouped_tile<5, 12, BM>(ebase, rb, ct, t4, xq, xs, nb, b_idx, cnt, lane, acc); break;
      case 6:  gemv_grouped_tile<6, 12, BM>(ebase, rb, ct, t4, xq, xs, nb, b_idx, cnt, lane, acc); break;
      case 7:  gemv_grouped_tile<7, 12, BM>(ebase, rb, ct, t4, xq, xs, nb, b_idx, cnt, lane, acc); break;
      case 8:  gemv_grouped_tile<8, 12, BM>(ebase, rb, ct, t4, xq, xs, nb, b_idx, cnt, lane, acc); break;
      case 9:  gemv_grouped_tile<9, 12, BM>(ebase, rb, ct, t4, xq, xs, nb, b_idx, cnt, lane, acc); break;
      case 11: gemv_grouped_tile<11, 12, BM>(ebase, rb, ct, t4, xq, xs, nb, b_idx, cnt, lane, acc); break;
      case 37: gemv_grouped_tile<37, 10, BM>(ebase, rb, ct, t2, xq, xs, nb, b_idx, cnt, lane, acc); break;
      case 38: gemv_grouped_tile<38, 10, BM>(ebase, rb, ct, t2, xq, xs, nb, b_idx, cnt, lane, acc); break;
      case 39: gemv_grouped_tile<39, 10, BM>(ebase, rb, ct, t2, xq, xs, nb, b_idx, cnt, lane, acc); break;
      case 40: gemv_grouped_tile<40, 10, BM>(ebase, rb, ct, t2, xq, xs, nb, b_idx, cnt, lane, acc); break;
      default: gemv_grouped_rare<BM>(f, ebase, rb, ct, t4, t2, xq, xs, nb, b_idx, cnt, lane, acc); break;
    }
    const float ws = __ldg(wscale + e);
#pragma unroll
    for (int g = 0; g < BM; ++g) {
      if (g < cnt) {
        const float total = acc[g] + __shfl_xor_sync(0xffffffffu, acc[g], 16);
        if (half == 0) y[size_t(ridx[g]) * m + rb * 16 + r] = total * ws;
      }
    }
  }
}

// ============================================================================
// 4. Hybrid ITQ + NVFP4 (itq-moe v2) Fused Epilogue Kernels (Bit-Exact!)
//    - itq_moe_hybrid_post_situ_prep:
//      Reads unified y_gu [R, 2304] (ITQ rotated + NVFP4 unrotated in-place!),
//      applies ITQ FWHT+sv+bf16+pos OR NVFP4 wscale+pos, computes SITU -> BF16,
//      and writes EITHER x_dn_nv [R, 1152] BF16 (for NVFP4 down experts)
//      OR rotated quantized (out_q, out_s) (for ITQ down experts).
//    - itq_moe_hybrid_post_combine:
//      Reads unified y_dn [R, 2304], applies ITQ FWHT+sv+bf16+pos OR NVFP4
//      wscale+pos per slot, and reduces weighted k=8 sum -> [T, 2304] FP32.
// ============================================================================
__device__ __forceinline__ size_t pm_word_h(int b, int c, int nb) {
  return (size_t(c >> 5) * nb + b) * 8 + ((c >> 2) & 7);
}

__device__ __forceinline__ size_t pm_scale_h(int b, int c, int nb) {
  return size_t(c >> 5) * nb + b;
}

__device__ __forceinline__ float round_bf16_f32_h(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ void load8_f32_h(const float* p, float (&v)[8]) {
  const float4 a = reinterpret_cast<const float4*>(p)[0];
  const float4 c = reinterpret_cast<const float4*>(p)[1];
  v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
  v[4] = c.x; v[5] = c.y; v[6] = c.z; v[7] = c.w;
}

__device__ __forceinline__ void fwht256_regs8_h(float (&v)[8]) {
#pragma unroll
  for (int h = 1; h < 8; h <<= 1)
#pragma unroll
    for (int r = 0; r < 8; ++r)
      if ((r & h) == 0) {
        const float a = v[r], c = v[r + h];
        v[r] = a + c;
        v[r + h] = a - c;
      }
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int mk = 1; mk < 32; mk <<= 1) {
    const bool upper = (lane & mk) != 0;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const float o = __shfl_xor_sync(0xffffffffu, v[r], mk);
      v[r] = upper ? o - v[r] : v[r] + o;
    }
  }
}

__device__ __forceinline__ void fwht128_regs4_h(float (&v)[4]) {
  {
    float a0 = v[0], b0 = v[1], a1 = v[2], b1 = v[3];
    v[0] = a0 + b0; v[1] = a0 - b0;
    v[2] = a1 + b1; v[3] = a1 - b1;
  }
  {
    float a0 = v[0], b0 = v[2], a1 = v[1], b1 = v[3];
    v[0] = a0 + b0; v[2] = a0 - b0;
    v[1] = a1 + b1; v[3] = a1 - b1;
  }
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int mk = 1; mk < 32; mk <<= 1) {
    const bool upper = (lane & mk) != 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float o = __shfl_xor_sync(0xffffffffu, v[i], mk);
      v[i] = upper ? o - v[i] : v[i] + o;
    }
  }
}

template <int OUT_MODE>
__global__ void __launch_bounds__(288)
itq_moe_hybrid_post_situ_prep_kernel(
    const float* __restrict__ y,
    const int8_t* __restrict__ sv_gu,
    const float* __restrict__ pos_gu,
    const float* __restrict__ wscale_gu,
    const uint8_t* __restrict__ nv_is_gu,
    const int* __restrict__ ids,
    const int8_t* __restrict__ su_dn,
    const uint8_t* __restrict__ nv_is_dn,
    void* __restrict__ out_q,
    float* __restrict__ out_s,
    void* __restrict__ x_dn_nv,
    float beta, float lb, int R) {
  __shared__ float sm[2304];

  const int r = blockIdx.x;
  const int warp = threadIdx.x >> 5;  // 0..8
  const int lane = threadIdx.x & 31;  // 0..31

  const int e0_gu = warp * 256 + lane * 8;
  const uint2 sv8 = *reinterpret_cast<const uint2*>(sv_gu + e0_gu);
  const int e0_dn = warp * 128 + lane * 4;
  const uint32_t su4 = *reinterpret_cast<const uint32_t*>(su_dn + e0_dn);

  pdl_wait();
  pdl_trigger();

  const int e = __ldg(ids + r);
  if (e < 0) return;

  const bool gu_is_nv = (nv_is_gu != nullptr && __ldg(nv_is_gu + e) != 0);

  float v[8];
  load8_f32_h(y + size_t(r) * 2304 + e0_gu, v);
  float pos8[8];
  if (pos_gu) load8_f32_h(pos_gu + size_t(e) * 2304 + e0_gu, pos8);

  if (gu_is_nv) {
    const float ws = __ldg(wscale_gu + e);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float val = v[i] * ws;
      if (pos_gu) val *= pos8[i];
      sm[e0_gu + i] = val;
    }
  } else {
    fwht256_regs8_h(v);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float val = round_bf16_f32_h(
          v[i] * 0.0625f * float(int8_t(((i < 4 ? sv8.x : sv8.y) >> (8 * (i & 3))) & 0xffu)));
      if (pos_gu) val *= pos8[i];
      sm[e0_gu + i] = val;
    }
  }
  __syncthreads();

  const float inv_beta = 1.0f / beta;
  const float inv_lb = lb > 0.0f ? (1.0f / lb) : 0.0f;
  const bool dn_is_nv = (nv_is_dn != nullptr && __ldg(nv_is_dn + e) != 0);

  float hv[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int c = e0_dn + i;
    const float g = sm[c];
    const float u = sm[c + 1152];
    const float act = beta * tanhf(g * inv_beta) * (1.0f / (1.0f + expf(-g)));
    const float upv = lb > 0.0f ? (lb * tanhf(u * inv_lb)) : u;
    hv[i] = round_bf16_f32_h(act * upv);
  }

  if (dn_is_nv) {
    if constexpr (OUT_MODE == 3 || OUT_MODE == 4) {
      __half2 out2[2];
      out2[0] = __floats2half2_rn(hv[0], hv[1]);
      out2[1] = __floats2half2_rn(hv[2], hv[3]);
      *reinterpret_cast<uint2*>(reinterpret_cast<__half*>(x_dn_nv) + size_t(r) * 1152 + e0_dn) =
          *reinterpret_cast<const uint2*>(out2);
    } else {
      __nv_bfloat162 out2[2];
      out2[0] = __floats2bfloat162_rn(hv[0], hv[1]);
      out2[1] = __floats2bfloat162_rn(hv[2], hv[3]);
      *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(x_dn_nv) + size_t(r) * 1152 + e0_dn) =
          *reinterpret_cast<const uint2*>(out2);
    }
    return;
  }

  float h[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    h[i] = hv[i] * float(int8_t((su4 >> (8 * i)) & 0xffu));
  }
  fwht128_regs4_h(h);

  if constexpr (OUT_MODE == 0 || OUT_MODE == 4) {
    float amax = fmaxf(fmaxf(fabsf(h[0]), fabsf(h[1])), fmaxf(fabsf(h[2]), fabsf(h[3])));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    const float scale = amax > 0.f ? amax / 127.f : 1.f;
    const float inv_s = 1.f / scale;
    unsigned word = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) word |= (unsigned(__float2int_rn(h[i] * inv_s)) & 0xffu) << (8 * i);
    reinterpret_cast<int*>(out_q)[pm_word_h(r, e0_dn, R)] = int(word);
    if ((lane & 7) == 0) out_s[pm_scale_h(r, e0_dn, R)] = scale * 0.08838834764831845f;
  } else if constexpr (OUT_MODE == 1) {
    float amax = fmaxf(fmaxf(fabsf(h[0]), fabsf(h[1])), fmaxf(fabsf(h[2]), fabsf(h[3])));
#pragma unroll
    for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float sc = amax > 0.f ? amax / 127.f : 1.f;
    const float inv_sc = 1.f / sc;
    unsigned word = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) word |= (unsigned(__float2int_rn(h[i] * inv_sc)) & 0xffu) << (8 * i);
    *reinterpret_cast<uint32_t*>(reinterpret_cast<int8_t*>(out_q) + size_t(r) * 1152 + e0_dn) = word;
    if (lane == 0) out_s[size_t(r) * 9 + warp] = sc * 0.08838834764831845f;
  } else if constexpr (OUT_MODE == 3) {
    __half2 out2[2];
    out2[0] = __floats2half2_rn(h[0] * 0.08838834764831845f, h[1] * 0.08838834764831845f);
    out2[1] = __floats2half2_rn(h[2] * 0.08838834764831845f, h[3] * 0.08838834764831845f);
    *reinterpret_cast<uint2*>(reinterpret_cast<__half*>(out_q) + size_t(r) * 1152 + e0_dn) =
        *reinterpret_cast<const uint2*>(out2);
  } else {
    __nv_bfloat162 out2[2];
    out2[0] = __floats2bfloat162_rn(h[0] * 0.08838834764831845f, h[1] * 0.08838834764831845f);
    out2[1] = __floats2bfloat162_rn(h[2] * 0.08838834764831845f, h[3] * 0.08838834764831845f);
    *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(out_q) + size_t(r) * 1152 + e0_dn) =
        *reinterpret_cast<const uint2*>(out2);
  }
}

__global__ void __launch_bounds__(256)
itq_moe_hybrid_post_combine_kernel(
    const float* __restrict__ y,
    const int8_t* __restrict__ sv,
    const float* __restrict__ pos,
    const float* __restrict__ wscale,
    const uint8_t* __restrict__ nv_is,
    const int* __restrict__ ids,
    const float* __restrict__ weights,
    float* __restrict__ out,
    int k_slots) {
  __shared__ float sm[8][256];

  const int blk = blockIdx.x;
  const int t = blockIdx.y;
  const int s = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int e0 = blk * 256 + lane * 8;

  const uint2 sv8 = *reinterpret_cast<const uint2*>(sv + e0);

  pdl_wait();
  pdl_trigger();

  if (s >= k_slots) {
#pragma unroll
    for (int i = 0; i < 8; ++i) sm[s][lane * 8 + i] = 0.0f;
  } else {
    const int r = t * k_slots + s;
    const int e = __ldg(ids + r);
    if (e < 0) {
#pragma unroll
      for (int i = 0; i < 8; ++i) sm[s][lane * 8 + i] = 0.0f;
    } else {
      const float w = __ldg(weights + r);
      const bool is_nv = (nv_is != nullptr && __ldg(nv_is + e) != 0);
      float v[8];
      load8_f32_h(y + size_t(r) * 2304 + e0, v);
      float pos8[8];
      if (pos) load8_f32_h(pos + size_t(e) * 2304 + e0, pos8);

      if (is_nv) {
        const float ws = __ldg(wscale + e);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          float val = v[i] * ws;
          if (pos) val *= pos8[i];
          sm[s][lane * 8 + i] = val * w;
        }
      } else {
        fwht256_regs8_h(v);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          float val = round_bf16_f32_h(
              v[i] * 0.0625f * float(int8_t(((i < 4 ? sv8.x : sv8.y) >> (8 * (i & 3))) & 0xffu)));
          if (pos) val *= pos8[i];
          sm[s][lane * 8 + i] = val * w;
        }
      }
    }
  }
  __syncthreads();

  if (s == 0) {
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = sm[0][lane * 8 + i];
    for (int k = 1; k < k_slots; ++k) {
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] += sm[k][lane * 8 + i];
    }
    float4* dst = reinterpret_cast<float4*>(out + size_t(t) * 2304 + e0);
    dst[0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    dst[1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
  }
}

// ============================================================================
// 5. Qwen4-Exp (m_gu=1024, n_dn=512, m_dn=2048, block=256) Fused SwiGLU ITQ
// ============================================================================
template <int OUT_MODE>
__global__ void __launch_bounds__(128)
itq_moe_qwen4_post_swiglu_prep_kernel(
    const float* __restrict__ y,
    const int8_t* __restrict__ sv_gu,
    const float* __restrict__ pos_gu,
    const int* __restrict__ ids,
    const int8_t* __restrict__ su_dn,
    void* __restrict__ out_q,
    float* __restrict__ out_s,
    int R) {
  __shared__ float sm[1024];
  __shared__ float sm_max[2];

  const int r = blockIdx.x;
  const int warp = threadIdx.x >> 5;  // 0..3
  const int lane = threadIdx.x & 31;  // 0..31

  const int e0_gu = warp * 256 + lane * 8;
  const uint2 sv8 = *reinterpret_cast<const uint2*>(sv_gu + e0_gu);

  pdl_wait();
  pdl_trigger();

  const int e = __ldg(ids + r);
  if (e < 0) return;

  float v[8];
  load8_f32_h(y + size_t(r) * 1024 + e0_gu, v);
  float pos8[8];
  if (pos_gu) load8_f32_h(pos_gu + size_t(e) * 1024 + e0_gu, pos8);

  fwht256_regs8_h(v);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float val = round_bf16_f32_h(
        v[i] * 0.0625f * float(int8_t(((i < 4 ? sv8.x : sv8.y) >> (8 * (i & 3))) & 0xffu)));
    if (pos_gu) val *= pos8[i];
    sm[e0_gu + i] = val;
  }
  __syncthreads();

  if constexpr (OUT_MODE != 3) {
    if (warp >= 2) return;
  }

  const int e0_dn = warp * 256 + lane * 8;
  float h[8];
  if (warp < 2) {
    const uint2 su8 = *reinterpret_cast<const uint2*>(su_dn + e0_dn);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int c = e0_dn + i;
      const float g = sm[c];
      const float u = sm[c + 512];
      const float act = round_bf16_f32_h((g / (1.0f + expf(-g))) * u);
      h[i] = act * float(int8_t(((i < 4 ? su8.x : su8.y) >> (8 * (i & 3))) & 0xffu));
    }
    fwht256_regs8_h(h);
  }

  if constexpr (OUT_MODE == 3) {
    // Fused single-pass per-row INT8 (512 elems across warps 0 & 1, zero BF16 staging!)
    if (warp < 2) {
      float amax = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(h[i]));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
      if (lane == 0) sm_max[warp] = amax;
    }
    __syncthreads();
    if (warp >= 2) return;
    const float amax = fmaxf(sm_max[0], sm_max[1]);
    const float sc = amax > 0.f ? amax / 127.f : 1.f;
    const float inv_sc = 1.f / sc;
    unsigned w0 = 0u, w1 = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      w0 |= (unsigned(__float2int_rn(h[i] * inv_sc)) & 0xffu) << (8 * i);
      w1 |= (unsigned(__float2int_rn(h[i + 4] * inv_sc)) & 0xffu) << (8 * i);
    }
    *reinterpret_cast<uint2*>(reinterpret_cast<int8_t*>(out_q) + size_t(r) * 512 + e0_dn) = make_uint2(w0, w1);
    if (warp == 0 && lane == 0) out_s[r] = sc * 0.0625f;
  } else if constexpr (OUT_MODE == 0) {
    // 4 lanes x 8 elems = 32 elems per quantization group
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(h[i]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const float scale = amax > 0.f ? amax / 127.f : 1.f;
    const float inv_s = 1.f / scale;
    unsigned w0 = 0u, w1 = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      w0 |= (unsigned(__float2int_rn(h[i] * inv_s)) & 0xffu) << (8 * i);
      w1 |= (unsigned(__float2int_rn(h[i + 4] * inv_s)) & 0xffu) << (8 * i);
    }
    reinterpret_cast<int*>(out_q)[pm_word_h(r, e0_dn, R)] = int(w0);
    reinterpret_cast<int*>(out_q)[pm_word_h(r, e0_dn + 4, R)] = int(w1);
    if ((lane & 3) == 0) out_s[pm_scale_h(r, e0_dn, R)] = scale * 0.0625f;
  } else if constexpr (OUT_MODE == 1) {
    // 16 lanes x 8 elems = 128 elems per quantization group
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(h[i]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
    const float sc = amax > 0.f ? amax / 127.f : 1.f;
    const float inv_sc = 1.f / sc;
    unsigned w0 = 0u, w1 = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      w0 |= (unsigned(__float2int_rn(h[i] * inv_sc)) & 0xffu) << (8 * i);
      w1 |= (unsigned(__float2int_rn(h[i + 4] * inv_sc)) & 0xffu) << (8 * i);
    }
    *reinterpret_cast<uint2*>(reinterpret_cast<int8_t*>(out_q) + size_t(r) * 512 + e0_dn) = make_uint2(w0, w1);
    if ((lane & 15) == 0) out_s[size_t(r) * 4 + warp * 2 + (lane >> 4)] = sc * 0.0625f;
  } else {
    __nv_bfloat162 out2[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
      out2[i] = __floats2bfloat162_rn(h[2 * i] * 0.0625f, h[2 * i + 1] * 0.0625f);
    *reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(out_q) + size_t(r) * 512 + e0_dn) =
        *reinterpret_cast<const uint4*>(out2);
  }
}

__global__ void __launch_bounds__(256)
itq_moe_qwen4_post_combine_kernel(
    const float* __restrict__ y,
    const int8_t* __restrict__ sv,
    const float* __restrict__ pos,
    const int* __restrict__ ids,
    const float* __restrict__ weights,
    float* __restrict__ out,
    int k_slots) {
  __shared__ float sm[8][256];

  const int blk = blockIdx.x;  // 0..7 (8 * 256 = 2048)
  const int t = blockIdx.y;
  const int s = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int e0 = blk * 256 + lane * 8;

  const uint2 sv8 = *reinterpret_cast<const uint2*>(sv + e0);

  pdl_wait();
  pdl_trigger();

  if (s >= k_slots) {
#pragma unroll
    for (int i = 0; i < 8; ++i) sm[s][lane * 8 + i] = 0.0f;
  } else {
    const int r = t * k_slots + s;
    const int e = __ldg(ids + r);
    if (e < 0) {
#pragma unroll
      for (int i = 0; i < 8; ++i) sm[s][lane * 8 + i] = 0.0f;
    } else {
      const float w = __ldg(weights + r);
      float v[8];
      load8_f32_h(y + size_t(r) * 2048 + e0, v);
      float pos8[8];
      if (pos) load8_f32_h(pos + size_t(e) * 2048 + e0, pos8);
      fwht256_regs8_h(v);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float val = round_bf16_f32_h(
            v[i] * 0.0625f * float(int8_t(((i < 4 ? sv8.x : sv8.y) >> (8 * (i & 3))) & 0xffu)));
        if (pos) val *= pos8[i];
        sm[s][lane * 8 + i] = val * w;
      }
    }
  }
  __syncthreads();

  if (s == 0) {
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = sm[0][lane * 8 + i];
    for (int k = 1; k < k_slots; ++k) {
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] += sm[k][lane * 8 + i];
    }
    float4* dst = reinterpret_cast<float4*>(out + size_t(t) * 2048 + e0);
    dst[0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    dst[1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
  }
}

}  // namespace

extern "C" int itq_decode_i8_all_128b(const void* words, const void* woff, const void* fmt,
                                      const void* table4, const void* table2, void* w8,
                                      int E, int m, int n, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (m % 16 || n % 128 || E < 1 || (!table4 && !table2)) return int(cudaErrorInvalidValue);
  const size_t smem = sizeof(int) * ((table4 ? 4096 : 0) + (table2 ? 1024 : 0)) + sizeof(uint4) * 4 * 128;
  const int total_octs = E * (m >> 4) * (n >> 7);
  const int blocks = std::max(1, std::min(sm_count() * 6, (total_octs + 3) / 4));
  // Small L2-resident expert chunks (E <= 16): write-allocate into L2 so the immediately following GEMM hits L2!
  if (E <= 16) {
    itq_decode_i8_all_128b_kernel<false><<<blocks, 128, smem, stream>>>(
        reinterpret_cast<const uint32_t*>(words), reinterpret_cast<const long long*>(woff),
        reinterpret_cast<const int*>(fmt), reinterpret_cast<const int*>(table4),
        reinterpret_cast<const int*>(table2), reinterpret_cast<int8_t*>(w8), E, m, n);
  } else {
    itq_decode_i8_all_128b_kernel<true><<<blocks, 128, smem, stream>>>(
        reinterpret_cast<const uint32_t*>(words), reinterpret_cast<const long long*>(woff),
        reinterpret_cast<const int*>(fmt), reinterpret_cast<const int*>(table4),
        reinterpret_cast<const int*>(table2), reinterpret_cast<int8_t*>(w8), E, m, n);
  }
  return int(cudaGetLastError());
}

extern "C" int itq_moe_gemv_sk2(const void* words, const void* woff, const void* fmt, const void* wscale,
                                const void* ids, int rows, int act_div, const void* table4, const void* table2,
                                const void* xq, const void* xs, int nb, void* y, int m, int n,
                                void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (m % 16 || n % 32 || rows < 1 || act_div < 1 || nb < 1 || (!table4 && !table2)) return int(cudaErrorInvalidValue);
  const int items = rows * (m >> 4);
  const size_t smem = sizeof(int) * ((table4 ? 4096 : 0) + (table2 ? 1024 : 0)) + sizeof(float) * 64;
  const int blocks = std::max(1, std::min(sm_count() * 4, (items + 1) / 2));
  return launch_k(itq_moe_gemv_sk2_kernel, dim3(blocks), dim3(128), smem, stream,
                  reinterpret_cast<const uint32_t*>(words), reinterpret_cast<const long long*>(woff),
                  reinterpret_cast<const int*>(fmt), reinterpret_cast<const float*>(wscale),
                  reinterpret_cast<const int*>(ids), rows, act_div,
                  reinterpret_cast<const int*>(table4), reinterpret_cast<const int*>(table2),
                  reinterpret_cast<const int*>(xq), reinterpret_cast<const float*>(xs), nb,
                  reinterpret_cast<float*>(y), m, n);
}

extern "C" int itq_moe_gemv_sk4(const void* words, const void* woff, const void* fmt, const void* wscale,
                                const void* ids, int rows, int act_div, const void* table4, const void* table2,
                                const void* xq, const void* xs, int nb, void* y, int m, int n,
                                void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (m % 16 || n % 32 || rows < 1 || act_div < 1 || nb < 1 || (!table4 && !table2)) return int(cudaErrorInvalidValue);
  const int items = rows * (m >> 4);
  const size_t smem = sizeof(int) * ((table4 ? 4096 : 0) + (table2 ? 1024 : 0)) + sizeof(float) * 64;
  const int blocks = std::max(1, std::min(sm_count() * 4, items));
  return launch_k(itq_moe_gemv_sk4_kernel, dim3(blocks), dim3(128), smem, stream,
                  reinterpret_cast<const uint32_t*>(words), reinterpret_cast<const long long*>(woff),
                  reinterpret_cast<const int*>(fmt), reinterpret_cast<const float*>(wscale),
                  reinterpret_cast<const int*>(ids), rows, act_div,
                  reinterpret_cast<const int*>(table4), reinterpret_cast<const int*>(table2),
                  reinterpret_cast<const int*>(xq), reinterpret_cast<const float*>(xs), nb,
                  reinterpret_cast<float*>(y), m, n);
}

extern "C" int itq_moe_gemv_all_fast(const void* words, const void* woff, const void* fmt, const void* wscale,
                                     const void* ids, int rows, int act_div, const void* table4, const void* table2,
                                     const void* xq, const void* xs, int nb, void* y, int m, int n, int pf,
                                     void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (m % 16 || n % 32 || rows < 1 || act_div < 1 || nb < 1 || (!table4 && !table2)) return int(cudaErrorInvalidValue);
  const int items = rows * (m >> 4);
  const size_t smem = sizeof(int) * ((table4 ? 4096 : 0) + (table2 ? 1024 : 0));
  const int blocks = std::max(1, std::min(sm_count() * 4, (items + 3) / 4));
  auto wp = reinterpret_cast<const uint32_t*>(words);
  auto wop = reinterpret_cast<const long long*>(woff);
  auto fp = reinterpret_cast<const int*>(fmt);
  auto wsp = reinterpret_cast<const float*>(wscale);
  auto idp = reinterpret_cast<const int*>(ids);
  auto t4p = reinterpret_cast<const int*>(table4);
  auto t2p = reinterpret_cast<const int*>(table2);
  auto xqp = reinterpret_cast<const int*>(xq);
  auto xsp = reinterpret_cast<const float*>(xs);
  auto yp = reinterpret_cast<float*>(y);
  if (pf >= 4) {
    return launch_k(itq_moe_gemv_all_fast_kernel<4>, dim3(blocks), dim3(128), smem, stream,
                    wp, wop, fp, wsp, idp, rows, act_div, t4p, t2p, xqp, xsp, nb, yp, m, n);
  }
  return launch_k(itq_moe_gemv_all_fast_kernel<2>, dim3(blocks), dim3(128), smem, stream,
                  wp, wop, fp, wsp, idp, rows, act_div, t4p, t2p, xqp, xsp, nb, yp, m, n);
}

extern "C" int itq_moe_gemv_grouped(const void* words, const void* woff, const void* fmt, const void* wscale,
                                    const void* perm, const void* tile_row0, const void* tile_row_end,
                                    const void* tile_expert, int max_tiles, int act_div,
                                    const void* table4, const void* table2,
                                    const void* xq, const void* xs, int nb, void* y, int m, int n,
                                    void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (m % 16 || n % 32 || max_tiles < 1 || act_div < 1 || nb < 1 || (!table4 && !table2))
    return int(cudaErrorInvalidValue);
  const int items = max_tiles * (m >> 4);
  const size_t smem = sizeof(int) * ((table4 ? 4096 : 0) + (table2 ? 1024 : 0));
  const int blocks = std::max(1, std::min(sm_count() * 4, (items + 3) / 4));
  return launch_k(itq_moe_gemv_grouped_kernel<4>, dim3(blocks), dim3(128), smem, stream,
                  reinterpret_cast<const uint32_t*>(words), reinterpret_cast<const long long*>(woff),
                  reinterpret_cast<const int*>(fmt), reinterpret_cast<const float*>(wscale),
                  reinterpret_cast<const int*>(perm), reinterpret_cast<const int*>(tile_row0),
                  reinterpret_cast<const int*>(tile_row_end), reinterpret_cast<const int*>(tile_expert),
                  max_tiles, act_div,
                  reinterpret_cast<const int*>(table4), reinterpret_cast<const int*>(table2),
                  reinterpret_cast<const int*>(xq), reinterpret_cast<const float*>(xs), nb,
                  reinterpret_cast<float*>(y), m, n);
}

extern "C" int itq_moe_gemv_grouped_bm8(const void* words, const void* woff, const void* fmt, const void* wscale,
                                        const void* perm, const void* tile_row0, const void* tile_row_end,
                                        const void* tile_expert, int max_tiles, int act_div,
                                        const void* table4, const void* table2,
                                        const void* xq, const void* xs, int nb, void* y, int m, int n,
                                        void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (m % 16 || n % 32 || max_tiles < 1 || act_div < 1 || nb < 1 || (!table4 && !table2))
    return int(cudaErrorInvalidValue);
  const int items = max_tiles * (m >> 4);
  const size_t smem = sizeof(int) * ((table4 ? 4096 : 0) + (table2 ? 1024 : 0));
  const int blocks = std::max(1, std::min(sm_count() * 4, (items + 3) / 4));
  return launch_k(itq_moe_gemv_grouped_kernel<8>, dim3(blocks), dim3(128), smem, stream,
                  reinterpret_cast<const uint32_t*>(words), reinterpret_cast<const long long*>(woff),
                  reinterpret_cast<const int*>(fmt), reinterpret_cast<const float*>(wscale),
                  reinterpret_cast<const int*>(perm), reinterpret_cast<const int*>(tile_row0),
                  reinterpret_cast<const int*>(tile_row_end), reinterpret_cast<const int*>(tile_expert),
                  max_tiles, act_div,
                  reinterpret_cast<const int*>(table4), reinterpret_cast<const int*>(table2),
                  reinterpret_cast<const int*>(xq), reinterpret_cast<const float*>(xs), nb,
                  reinterpret_cast<float*>(y), m, n);
}

extern "C" int itq_moe_hybrid_post_situ_prep(
    const void* y, const void* sv_gu, const void* pos_gu, const void* wscale_gu, const void* nv_is_gu,
    const void* ids, const void* su_dn, const void* nv_is_dn,
    void* out_q, void* out_s, void* x_dn_nv,
    float beta, float lb, int R, int out_mode, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (R < 1) return int(cudaErrorInvalidValue);
  auto yp = reinterpret_cast<const float*>(y);
  auto svp = reinterpret_cast<const int8_t*>(sv_gu);
  auto posp = reinterpret_cast<const float*>(pos_gu);
  auto wsp = reinterpret_cast<const float*>(wscale_gu);
  auto nvg = reinterpret_cast<const uint8_t*>(nv_is_gu);
  auto idp = reinterpret_cast<const int*>(ids);
  auto sup = reinterpret_cast<const int8_t*>(su_dn);
  auto nvd = reinterpret_cast<const uint8_t*>(nv_is_dn);
  auto sp = reinterpret_cast<float*>(out_s);
  if (out_mode == 0)
    return launch_k(itq_moe_hybrid_post_situ_prep_kernel<0>, dim3(R), dim3(288), 0, stream,
                    yp, svp, posp, wsp, nvg, idp, sup, nvd, out_q, sp, x_dn_nv, beta, lb, R);
  if (out_mode == 1)
    return launch_k(itq_moe_hybrid_post_situ_prep_kernel<1>, dim3(R), dim3(288), 0, stream,
                    yp, svp, posp, wsp, nvg, idp, sup, nvd, out_q, sp, x_dn_nv, beta, lb, R);
  if (out_mode == 2)
    return launch_k(itq_moe_hybrid_post_situ_prep_kernel<2>, dim3(R), dim3(288), 0, stream,
                    yp, svp, posp, wsp, nvg, idp, sup, nvd, out_q, sp, x_dn_nv, beta, lb, R);
  if (out_mode == 3)
    return launch_k(itq_moe_hybrid_post_situ_prep_kernel<3>, dim3(R), dim3(288), 0, stream,
                    yp, svp, posp, wsp, nvg, idp, sup, nvd, out_q, sp, x_dn_nv, beta, lb, R);
  if (out_mode == 4)
    return launch_k(itq_moe_hybrid_post_situ_prep_kernel<4>, dim3(R), dim3(288), 0, stream,
                    yp, svp, posp, wsp, nvg, idp, sup, nvd, out_q, sp, x_dn_nv, beta, lb, R);
  return int(cudaErrorInvalidValue);
}

extern "C" int itq_moe_hybrid_post_combine(
    const void* y, const void* sv, const void* pos, const void* wscale, const void* nv_is,
    const void* ids, const void* weights, void* out, int T, int k_slots, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (T < 1 || k_slots < 1 || k_slots > 8) return int(cudaErrorInvalidValue);
  return launch_k(itq_moe_hybrid_post_combine_kernel, dim3(9, T), dim3(256), 0, stream,
                  reinterpret_cast<const float*>(y), reinterpret_cast<const int8_t*>(sv),
                  reinterpret_cast<const float*>(pos), reinterpret_cast<const float*>(wscale),
                  reinterpret_cast<const uint8_t*>(nv_is), reinterpret_cast<const int*>(ids),
                  reinterpret_cast<const float*>(weights), reinterpret_cast<float*>(out), k_slots);
}

extern "C" int itq_moe_qwen4_post_swiglu_prep(
    const void* y, const void* sv_gu, const void* pos_gu, const void* ids, const void* su_dn,
    void* out_q, void* out_s, int R, int out_mode, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (R < 1) return int(cudaErrorInvalidValue);
  auto yp = reinterpret_cast<const float*>(y);
  auto svp = reinterpret_cast<const int8_t*>(sv_gu);
  auto posp = reinterpret_cast<const float*>(pos_gu);
  auto idp = reinterpret_cast<const int*>(ids);
  auto sup = reinterpret_cast<const int8_t*>(su_dn);
  auto sp = reinterpret_cast<float*>(out_s);
  if (out_mode == 0)
    return launch_k(itq_moe_qwen4_post_swiglu_prep_kernel<0>, dim3(R), dim3(128), 0, stream,
                    yp, svp, posp, idp, sup, out_q, sp, R);
  if (out_mode == 1)
    return launch_k(itq_moe_qwen4_post_swiglu_prep_kernel<1>, dim3(R), dim3(128), 0, stream,
                    yp, svp, posp, idp, sup, out_q, sp, R);
  if (out_mode == 2)
    return launch_k(itq_moe_qwen4_post_swiglu_prep_kernel<2>, dim3(R), dim3(128), 0, stream,
                    yp, svp, posp, idp, sup, out_q, sp, R);
  if (out_mode == 3)
    return launch_k(itq_moe_qwen4_post_swiglu_prep_kernel<3>, dim3(R), dim3(128), 0, stream,
                    yp, svp, posp, idp, sup, out_q, sp, R);
  return int(cudaErrorInvalidValue);
}

extern "C" int itq_moe_qwen4_post_combine(
    const void* y, const void* sv, const void* pos, const void* ids, const void* weights,
    void* out, int T, int k_slots, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (T < 1 || k_slots < 1 || k_slots > 8) return int(cudaErrorInvalidValue);
  return launch_k(itq_moe_qwen4_post_combine_kernel, dim3(8, T), dim3(256), 0, stream,
                  reinterpret_cast<const float*>(y), reinterpret_cast<const int8_t*>(sv),
                  reinterpret_cast<const float*>(pos), reinterpret_cast<const int*>(ids),
                  reinterpret_cast<const float*>(weights), reinterpret_cast<float*>(out), k_slots);
}
