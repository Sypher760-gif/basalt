// src/kernels/cuda/nvfp4_planes.cu - see include/basalt/kernels/nvfp4_planes.hpp.
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/hadamard.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdlib>

#include "basalt/log.hpp"

namespace basalt::kernels::nvfp4p {
namespace {

// One thread per (row, 64-value block): 32 code bytes re-paired, 4 scale bytes to their tile slots.
__global__ void from_blocks_kernel(const uint8_t* __restrict__ src, int64_t rows, int64_t K, uint8_t* __restrict__ dst) {
    const int64_t nb = K / 64;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * nb) return;
    const int64_t r = i / nb, b = i - r * nb;
    const uint8_t* blk = src + i * 36;
    const uint8_t* qs = blk + 4;
    // value v of the block: sub-block s = v / 16, j = v % 16: low nibble of qs[8s + j] (j < 8) or high of qs[8s + j - 8]
    auto value = [&](int v) -> unsigned {
        const int s = v >> 4, j = v & 15;
        const unsigned q = qs[8 * s + (j & 7)];
        return j < 8 ? (q & 15u) : (q >> 4);
    };
    uint32_t out[8];
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        uint32_t word = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int byte = 4 * w + k;   // values 2 byte, 2 byte + 1
            word |= (value(2 * byte) | (value(2 * byte + 1) << 4)) << (8 * k);
        }
        out[w] = word;
    }
    uint4* cd = reinterpret_cast<uint4*>(dst + r * (K / 2) + b * 32);
    cd[0] = make_uint4(out[0], out[1], out[2], out[3]);
    cd[1] = make_uint4(out[4], out[5], out[6], out[7]);
    uint8_t* sc = dst + scale_offset(rows, K);
#pragma unroll
    for (int s = 0; s < 4; ++s) sc[scale_index(r, 4 * b + s, K)] = blk[s];
}

// The inverse: one thread per (row, 64-value block).
__global__ void to_blocks_kernel(const uint8_t* __restrict__ src, int64_t rows, int64_t K, uint8_t* __restrict__ dst) {
    const int64_t nb = K / 64;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * nb) return;
    const int64_t r = i / nb, b = i - r * nb;
    const uint8_t* codes = src + r * (K / 2) + b * 32;   // byte c: values 2c (low), 2c + 1 (high)
    auto value = [&](int v) -> unsigned { const unsigned q = codes[v >> 1]; return (v & 1) ? (q >> 4) : (q & 15u); };
    uint8_t* blk = dst + i * 36;
    const uint8_t* sc = src + scale_offset(rows, K);
#pragma unroll
    for (int s = 0; s < 4; ++s) blk[s] = sc[scale_index(r, 4 * b + s, K)];
#pragma unroll
    for (int s = 0; s < 4; ++s)
#pragma unroll
        for (int j = 0; j < 8; ++j) blk[4 + 8 * s + j] = (uint8_t) (value(16 * s + j) | (value(16 * s + j + 8) << 4));
}


// A matrix to NVFP4 planes: the largest |value| (as uint bits: they order like the floats when non-negative), then one thread
// a 16-value group.  V reads value i (row-major) of the source.
struct Q8Values {   // Q8_0 blocks
    const uint8_t* blocks;
    __device__ __forceinline__ float operator()(int64_t i, int64_t) const {
        const uint8_t* blk = blocks + (i / 32) * 34;
        const float d = __half2float(*reinterpret_cast<const __half*>(blk));
        return d * (float) (int8_t) blk[2 + i % 32];
    }
};
struct F8Values {   // E4M3 codes [rows][K] times a scale per row
    const uint8_t* codes;
    const float* row_scales;
    __device__ __forceinline__ float operator()(int64_t i, int64_t K) const {
        const float v = __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) codes[i], __NV_E4M3)));
        return v * row_scales[i / K];
    }
};
template <class V>
__global__ void amax_kernel(V val, int64_t n, int64_t K, unsigned* __restrict__ amax) {
    float m = 0.0f;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        m = fmaxf(m, fabsf(val(i, K)));
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) atomicMax(amax, __float_as_uint(m));
}
__global__ void gs_kernel(const unsigned* __restrict__ amax, float* __restrict__ scale) {
    const float a = __uint_as_float(*amax);
    *scale = a > 0.0f ? a / (6.0f * 448.0f) : 1.0f;
}
template <class V>
__global__ void to_planes_kernel(V val, int64_t rows, int64_t K, const float* __restrict__ scale, uint8_t* __restrict__ dst) {
    const int64_t ng = K / 16;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * ng) return;
    const int64_t r = i / ng, g = i - r * ng;
    const float gs = *scale;
    float v[16], m = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        v[j] = val(r * K + g * 16 + j, K);
        m = fmaxf(m, fabsf(v[j]));
    }
    const __nv_fp8_storage_t sb = __nv_cvt_float_to_fp8(m / (6.0f * gs), __NV_SATFINITE, __NV_E4M3);
    const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
    const float inv = sd > 0.0f ? 1.0f / (sd * gs) : 0.0f;
    // E2M1 to nearest, ties to the even code, saturating (this file builds for sm_120, without the FP4 converts)
    auto e2m1 = [](float x) -> uint32_t {
        const float a = fabsf(x);
        const uint32_t c = a <= 0.25f ? 0 : a < 0.75f ? 1 : a <= 1.25f ? 2 : a < 1.75f ? 3 : a <= 2.5f ? 4 : a < 3.5f ? 5 : a <= 5.0f ? 6 : 7;
        return c | (x < 0.0f && c ? 8u : 0u);
    };
    uint32_t w[2] = {0, 0};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t c = e2m1(v[2 * j] * inv) | (e2m1(v[2 * j + 1] * inv) << 4);   // value 2j low nibble, 2j + 1 high
        w[j >> 2] |= c << (8 * (j & 3));
    }
    *reinterpret_cast<uint2*>(dst + r * (K / 2) + g * 8) = make_uint2(w[0], w[1]);
    dst[scale_offset(rows, K) + scale_index(r, g, K)] = (uint8_t) sb;
}
template <class V>
void round_planes(V val, int64_t rows, int64_t K, void* planes, float* scale, cudaStream_t s) {
    unsigned* amax = reinterpret_cast<unsigned*>(scale);   // the scale's word holds the maximum first
    cudaMemsetAsync(amax, 0, sizeof(unsigned), s);
    amax_kernel<<<1024, 256, 0, s>>>(val, rows * K, K, amax);
    gs_kernel<<<1, 1, 0, s>>>(amax, scale);
    const int64_t n = rows * (K / 16);
    to_planes_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(val, rows, K, scale, (uint8_t*) planes);
}

__device__ __forceinline__ uint32_t e2m1_rtne(float x) {
    const float a = fabsf(x);
    const uint32_t c = a <= 0.25f ? 0 : a < 0.75f ? 1 : a <= 1.25f ? 2 : a < 1.75f ? 3 : a <= 2.5f ? 4 : a < 3.5f ? 5 : a <= 5.0f ? 6 : 7;
    return c | (x < 0.0f && c ? 8u : 0u);
}

// Loads 4 contiguous values starting at `row_off + c0` (aligned to 4 inside a single Q8_0 block of 32).
__device__ __forceinline__ void load_q8_4(const uint8_t* blocks, int64_t row_off, int c0, float (&v)[4]) {
    const int64_t idx = row_off + c0;
    const uint8_t* blk = blocks + (idx / 32) * 34;
    const float d = __half2float(*reinterpret_cast<const __half*>(blk));
    const int off = (int) (idx & 31);
#pragma unroll
    for (int u = 0; u < 4; ++u) v[u] = d * (float) (int8_t) blk[2 + off + u];
}

template <int B>
__global__ void q8_hadamard_amax_kernel(const uint8_t* __restrict__ blocks, int64_t rows, int64_t K,
                                        unsigned* __restrict__ amax) {
    constexpr int kChunk = B == 128 ? 128 : 64;
    constexpr int kLanes = kChunk / 4;
    constexpr int kPerWarp = 32 / kLanes;
    const int lane = threadIdx.x & 31;
    const int sub_lane = lane & (kLanes - 1);
    const int64_t nc = K / kChunk;
    const int64_t total_chunks = rows * nc;
    const int64_t loop_end = (total_chunks + kPerWarp - 1) & ~(int64_t) (kPerWarp - 1);
    const int64_t chunks_per_block = blockDim.x / kLanes;
    const int64_t stride = (int64_t) gridDim.x * chunks_per_block;
    float m = 0.0f;
    for (int64_t ci = (int64_t) blockIdx.x * chunks_per_block + (threadIdx.x / kLanes); ci < loop_end; ci += stride) {
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (ci < total_chunks) {
            const int64_t r = ci / nc;
            const int64_t c0 = (ci - r * nc) * kChunk;
            load_q8_4(blocks, r * K, (int) (c0 + 4 * sub_lane), v);
        }
        hadamard_warp4<B>(v, lane);
        if (ci < total_chunks) {
            m = fmaxf(m, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) atomicMax(amax, __float_as_uint(m));
}

template <int B>
__global__ void q8_hadamard_to_planes_kernel(const uint8_t* __restrict__ blocks, int64_t rows, int64_t K,
                                             const float* __restrict__ scale, uint8_t* __restrict__ dst) {
    constexpr int kChunk = B == 128 ? 128 : 64;
    constexpr int kLanes = kChunk / 4;
    const int lane = threadIdx.x & 31;
    const int sub_lane = lane & (kLanes - 1);
    const int64_t nc = K / kChunk;
    const int64_t total_chunks = rows * nc;
    const int64_t ci = (int64_t) blockIdx.x * (blockDim.x / kLanes) + (threadIdx.x / kLanes);
    const int64_t warp_ci0 = ci & ~(int64_t) ((32 / kLanes) - 1);
    if (warp_ci0 >= total_chunks) return;
    const bool live = ci < total_chunks;
    const int64_t r = live ? (ci / nc) : 0;
    const int64_t c0 = live ? ((ci - r * nc) * kChunk) : 0;
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (live) load_q8_4(blocks, r * K, (int) (c0 + 4 * sub_lane), v);
    hadamard_warp4<B>(v, lane);
    const float gs = *scale;
    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    if (!live) return;
    const __nv_fp8_storage_t sb = __nv_cvt_float_to_fp8(m / (6.0f * gs), __NV_SATFINITE, __NV_E4M3);
    const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
    const float inv = sd > 0.0f ? 1.0f / (sd * gs) : 0.0f;
    const uint32_t b0 = e2m1_rtne(v[0] * inv) | (e2m1_rtne(v[1] * inv) << 4);
    const uint32_t b1 = e2m1_rtne(v[2] * inv) | (e2m1_rtne(v[3] * inv) << 4);
    const uint16_t packed = (uint16_t) (b0 | (b1 << 8));
    *reinterpret_cast<uint16_t*>(dst + r * (K / 2) + (c0 >> 1) + sub_lane * 2) = packed;
    if ((sub_lane & 3) == 0) {
        const int64_t g = (c0 >> 4) + (sub_lane >> 2);
        dst[scale_offset(rows, K) + scale_index(r, g, K)] = (uint8_t) sb;
    }
}

template <class Elem, int B>
__global__ void hadamard_rows_kernel(Elem* __restrict__ data, int64_t rows, int64_t K) {
    constexpr int kChunk = B == 128 ? 128 : 64;
    constexpr int kLanes = kChunk / 4;
    const int lane = threadIdx.x & 31;
    const int sub_lane = lane & (kLanes - 1);
    const int64_t nc = K / kChunk;
    const int64_t total_chunks = rows * nc;
    const int64_t ci = (int64_t) blockIdx.x * (blockDim.x / kLanes) + (threadIdx.x / kLanes);
    const int64_t warp_ci0 = ci & ~(int64_t) ((32 / kLanes) - 1);
    if (warp_ci0 >= total_chunks) return;
    const bool live = ci < total_chunks;
    Elem* ptr = nullptr;
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (live) {
        const int64_t r = ci / nc;
        const int64_t c0 = (ci - r * nc) * kChunk;
        ptr = data + r * K + c0 + 4 * sub_lane;
        if constexpr (std::is_same_v<Elem, uint16_t>) {
            const uint2 u = *reinterpret_cast<const uint2*>(ptr);
            const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            v[0] = p0.x; v[1] = p0.y; v[2] = p1.x; v[3] = p1.y;
        } else {
            const float4 f = *reinterpret_cast<const float4*>(ptr);
            v[0] = f.x; v[1] = f.y; v[2] = f.z; v[3] = f.w;
        }
    }
    hadamard_warp4<B>(v, lane);
    if (!live) return;
    if constexpr (std::is_same_v<Elem, uint16_t>) {
        const __nv_bfloat162 o0 = __floats2bfloat162_rn(v[0], v[1]);
        const __nv_bfloat162 o1 = __floats2bfloat162_rn(v[2], v[3]);
        *reinterpret_cast<uint2*>(ptr) = make_uint2(*reinterpret_cast<const unsigned*>(&o0), *reinterpret_cast<const unsigned*>(&o1));
    } else {
        *reinterpret_cast<float4*>(ptr) = make_float4(v[0], v[1], v[2], v[3]);
    }
}

template <class Elem>
void launch_hadamard_rows(Elem* data, int64_t rows, int64_t K, int hadamard, void* stream, const char* caller) {
    if (hadamard == 0 || rows <= 0) return;
    if (!valid_hadamard_block(hadamard) || K <= 0 || K % 64 != 0 || K % hadamard != 0) {
        basalt::log::error("basalt", "%s: %lld x %lld, hadamard=%d", caller, (long long) rows, (long long) K, hadamard);
        std::exit(1);
    }
    const cudaStream_t s = (cudaStream_t) stream;
    auto run = [&]<int B>() {
        constexpr int kChunk = B == 128 ? 128 : 64;
        constexpr int kChunksPerBlock = 256 / (kChunk / 4);
        const int64_t total_chunks = rows * (K / kChunk);
        const unsigned grid = (unsigned) ((total_chunks + kChunksPerBlock - 1) / kChunksPerBlock);
        hadamard_rows_kernel<Elem, B><<<grid, 256, 0, s>>>(data, rows, K);
    };
    if (hadamard == 16) run.operator()<16>();
    else if (hadamard == 32) run.operator()<32>();
    else if (hadamard == 64) run.operator()<64>();
    else run.operator()<128>();
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", caller, cudaGetErrorString(e));
        std::exit(1);
    }
}
}  // namespace

void to_blocks(const void* planes, int64_t rows, int64_t K, void* blocks, void* stream) {
    if (!fits(rows, K)) {
        basalt::log::error("basalt", "nvfp4 planes: a [%lld x %lld] matrix", (long long) rows, (long long) K);
        std::exit(1);
    }
    const int64_t n = rows * (K / 64);
    to_blocks_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>((const uint8_t*) planes, rows, K,
                                                                                      (uint8_t*) blocks);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "nvfp4 planes: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

void from_blocks(const void* blocks, int64_t rows, int64_t K, void* planes, void* stream) {
    if (!fits(rows, K)) {
        basalt::log::error("basalt", "nvfp4 planes: a [%lld x %lld] matrix", (long long) rows, (long long) K);
        std::exit(1);
    }
    const int64_t n = rows * (K / 64);
    from_blocks_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>((const uint8_t*) blocks, rows, K,
                                                                                        (uint8_t*) planes);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "nvfp4 planes: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

void from_q8(const void* q8_blocks, int64_t rows, int64_t K, void* planes, float* scale, void* stream) {
    if (!fits(rows, K) || K % 32 != 0) {
        basalt::log::error("basalt", "nvfp4p::from_q8: %lld x %lld", (long long) rows, (long long) K);
        std::exit(1);
    }
    round_planes(Q8Values{(const uint8_t*) q8_blocks}, rows, K, planes, scale, (cudaStream_t) stream);
}

void from_f8(const void* codes, const float* row_scales, int64_t rows, int64_t K, void* planes, float* scale, void* stream) {
    if (!fits(rows, K)) {
        basalt::log::error("basalt", "nvfp4p::from_f8: %lld x %lld", (long long) rows, (long long) K);
        std::exit(1);
    }
    round_planes(F8Values{(const uint8_t*) codes, row_scales}, rows, K, planes, scale, (cudaStream_t) stream);
}

void from_q8_hadamard(const void* q8_blocks, int64_t rows, int64_t K, int hadamard, void* planes, float* scale, void* stream) {
    if (hadamard == 0) {
        from_q8(q8_blocks, rows, K, planes, scale, stream);
        return;
    }
    if (!fits(rows, K) || !valid_hadamard_block(hadamard) || K % hadamard != 0) {
        basalt::log::error("basalt", "nvfp4p::from_q8_hadamard: %lld x %lld, hadamard=%d", (long long) rows, (long long) K, hadamard);
        std::exit(1);
    }
    const cudaStream_t s = (cudaStream_t) stream;
    unsigned* amax = reinterpret_cast<unsigned*>(scale);
    cudaMemsetAsync(amax, 0, sizeof(unsigned), s);
    auto run = [&]<int B>() {
        constexpr int kChunk = B == 128 ? 128 : 64;
        constexpr int kChunksPerBlock = 256 / (kChunk / 4);
        const int64_t total_chunks = rows * (K / kChunk);
        const unsigned grid_a = (unsigned) (total_chunks < 1024 * kChunksPerBlock ? (total_chunks + kChunksPerBlock - 1) / kChunksPerBlock : 1024);
        q8_hadamard_amax_kernel<B><<<grid_a, 256, 0, s>>>((const uint8_t*) q8_blocks, rows, K, amax);
        gs_kernel<<<1, 1, 0, s>>>(amax, scale);
        const unsigned grid_q = (unsigned) ((total_chunks + kChunksPerBlock - 1) / kChunksPerBlock);
        q8_hadamard_to_planes_kernel<B><<<grid_q, 256, 0, s>>>((const uint8_t*) q8_blocks, rows, K, scale, (uint8_t*) planes);
    };
    if (hadamard == 16) run.operator()<16>();
    else if (hadamard == 32) run.operator()<32>();
    else if (hadamard == 64) run.operator()<64>();
    else run.operator()<128>();
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "nvfp4p::from_q8_hadamard: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

void hadamard_bf16_rows(uint16_t* data, int64_t rows, int64_t K, int hadamard, void* stream) {
    launch_hadamard_rows(data, rows, K, hadamard, stream, "nvfp4p::hadamard_bf16_rows");
}

void hadamard_f32_rows(float* data, int64_t rows, int64_t K, int hadamard, void* stream) {
    launch_hadamard_rows(data, rows, K, hadamard, stream, "nvfp4p::hadamard_f32_rows");
}

}  // namespace basalt::kernels::nvfp4p
