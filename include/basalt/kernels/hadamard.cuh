// include/basalt/kernels/hadamard.cuh - normalized block-wise Walsh-Hadamard transform (FHT) helpers for NVFP4 weight
// and activation outlier diffusion on CPU and CUDA (sm_120 / sm_120a).
//
// Supported block sizes: 0 (identity / off), 16, 32, 64, 128.
// Every transform is orthonormal, symmetric, and self-inverse: H_B^T = H_B, H_B^2 = I, so
// (x H)(W H)^T = x W^T exactly in infinite precision while diffusing channel outliers across 16-element NVFP4 blocks.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace basalt::kernels {

#if defined(__CUDACC__)
#define BASALT_HADAMARD_HD __host__ __device__
#else
#define BASALT_HADAMARD_HD
#endif

BASALT_HADAMARD_HD inline constexpr bool valid_hadamard_block(int b) {
    return b == 0 || b == 16 || b == 32 || b == 64 || b == 128;
}

template <int B>
BASALT_HADAMARD_HD inline constexpr float hadamard_inv_sqrt() {
    static_assert(B == 16 || B == 32 || B == 64 || B == 128, "supported Hadamard block sizes are 16, 32, 64, 128");
    if constexpr (B == 16) return 0.25f;
    if constexpr (B == 32) return 0.17677669529663688f;   // 1 / sqrt(32)
    if constexpr (B == 64) return 0.125f;
    return 0.08838834764831845f;                          // 1 / sqrt(128)
}

/// Parses a Hadamard env var value: "0"/empty -> 0; "1" -> default_block (128); "16"/"32"/"64"/"128" -> that size.
inline int parse_hadamard_env(const char* env, int default_block = 128) {
    if (!env || !env[0] || std::strcmp(env, "0") == 0) return 0;
    if (std::strcmp(env, "1") == 0) return default_block;
    const int v = std::atoi(env);
    if (v == 16 || v == 32 || v == 64 || v == 128) return v;
    return default_block;
}

/// In-place normalized block-wise Walsh-Hadamard transform on CPU for `rows` rows of length `K` (`K % B == 0`).
template <typename Real>
inline void hadamard_rows_cpu(Real* data, int64_t rows, int64_t K, int B) {
    if (B <= 1 || rows <= 0 || K <= 0) return;
    const Real inv = static_cast<Real>(1.0 / std::sqrt(static_cast<double>(B)));
    for (int64_t r = 0; r < rows; ++r) {
        Real* row = data + r * K;
        for (int64_t off = 0; off < K; off += B) {
            Real* blk = row + off;
            for (int h = 1; h < B; h <<= 1) {
                for (int i = 0; i < B; i += (h << 1)) {
                    for (int j = 0; j < h; ++j) {
                        const Real a = blk[i + j];
                        const Real b = blk[i + j + h];
                        blk[i + j] = a + b;
                        blk[i + j + h] = a - b;
                    }
                }
            }
            for (int i = 0; i < B; ++i) blk[i] *= inv;
        }
    }
}

#if defined(__CUDACC__)

/// In-register warp-shuffle normalized FHT for B in {16, 32, 64, 128}.
/// Lane `lane` (0..31) holds 4 contiguous channels 4*lane .. 4*lane + 3 of a 128-element chunk.
/// Zero shared memory, zero __syncthreads(), zero bank conflicts.
template <int B>
__device__ __forceinline__ void hadamard_warp4(float (&v)[4], int lane) {
    static_assert(B == 16 || B == 32 || B == 64 || B == 128, "supported Hadamard block sizes are 16, 32, 64, 128");
    const float a0 = __fadd_rn(v[0], v[1]), a1 = __fsub_rn(v[0], v[1]);
    const float a2 = __fadd_rn(v[2], v[3]), a3 = __fsub_rn(v[2], v[3]);
    v[0] = __fadd_rn(a0, a2);
    v[2] = __fsub_rn(a0, a2);
    v[1] = __fadd_rn(a1, a3);
    v[3] = __fsub_rn(a1, a3);
    constexpr int kMaxOff = B / 4;
#pragma unroll
    for (int off = 1; off < kMaxOff; off <<= 1) {
        const bool hi = (lane & off) != 0;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const float other = __shfl_xor_sync(0xffffffffu, v[u], off);
            v[u] = hi ? __fsub_rn(other, v[u]) : __fadd_rn(v[u], other);
        }
    }
    constexpr float inv = hadamard_inv_sqrt<B>();
#pragma unroll
    for (int u = 0; u < 4; ++u) v[u] = __fmul_rn(v[u], inv);
}

/// In-register warp-shuffle normalized FHT for B in {16, 32} where lane `lane` (0..31) holds 1 channel.
/// Zero shared memory, zero __syncthreads().
template <int B>
__device__ __forceinline__ void hadamard_warp1(float& v, int lane) {
    static_assert(B == 16 || B == 32, "hadamard_warp1 supports B = 16 or 32");
#pragma unroll
    for (int off = 1; off < B; off <<= 1) {
        const bool hi = (lane & off) != 0;
        const float other = __shfl_xor_sync(0xffffffffu, v, off);
        v = hi ? __fsub_rn(other, v) : __fadd_rn(v, other);
    }
    v = __fmul_rn(v, hadamard_inv_sqrt<B>());
}

/// Block-wide normalized FHT for B in {16, 32, 64, 128} where thread `tid` holds 1 contiguous channel in a CTA
/// whose thread count is a multiple of B. Uses `smem` of size `blockDim.x` floats only when B >= 64 (zero bank conflicts:
/// lane `tid & 31` accesses bank `tid & 31`). All threads in the CTA must execute this call uniformly when B >= 64.
template <int B>
__device__ __forceinline__ void hadamard_block1(float& v, int tid, float* smem) {
    static_assert(B == 16 || B == 32 || B == 64 || B == 128, "supported Hadamard block sizes are 16, 32, 64, 128");
    const int lane = tid & 31;
    constexpr int kWarpMax = B < 32 ? B : 32;
#pragma unroll
    for (int off = 1; off < kWarpMax; off <<= 1) {
        const bool hi = (lane & off) != 0;
        const float other = __shfl_xor_sync(0xffffffffu, v, off);
        v = hi ? __fsub_rn(other, v) : __fadd_rn(v, other);
    }
    if constexpr (B >= 64) {
        smem[tid] = v;
        __syncthreads();
        const float other32 = smem[tid ^ 32];
        v = (tid & 32) ? __fsub_rn(other32, v) : __fadd_rn(v, other32);
        __syncthreads();
    }
    if constexpr (B == 128) {
        smem[tid] = v;
        __syncthreads();
        const float other64 = smem[tid ^ 64];
        v = (tid & 64) ? __fsub_rn(other64, v) : __fadd_rn(v, other64);
        __syncthreads();
    }
    v = __fmul_rn(v, hadamard_inv_sqrt<B>());
}

#endif  // __CUDACC__

}  // namespace basalt::kernels
