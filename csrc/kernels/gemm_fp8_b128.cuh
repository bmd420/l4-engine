// csrc/kernels/gemm_fp8_b128.cuh
// Bare-metal sm_89 Block-128 FP8 E4M3 Linear: Y[M, N] = X[M, K] @ dequant(W_fp8, scale_inv)^T.
// Exact match to willyb23/Qwen4-35B-A3B-NVFP4-FP8-Dense (scale_inv [N/128, K/128] F32).
//   - M <= 4: Vectorized uint4 (16 FP8 bytes/lane = 512 cols/warp/iter) GEMV.
//   - M > 4:  Tiled mma.sync.m16n8k16 Tensor Core GEMM (each 64x32 W tile shares ONE scalar scale_inv!).
#pragma once

#include "../core/cuda_utils.cuh"
#include "../core/qwen4_weights.hpp"

namespace l4 {

namespace detail {

// Fast decode GEMV for M in 1..4. Assumes K % 128 == 0 (true for all Qwen4 FP8 projections).
template <int MAX_M>
__global__ void fp8_b128_gemv_kernel(
    const __nv_bfloat16* __restrict__ X,     // [M, K]
    const uint8_t* __restrict__ W,           // [N, K] F8_E4M3
    const float* __restrict__ scale_inv,     // [N/128, K/128]
    __nv_bfloat16* __restrict__ Y,           // [M, N]
    int M, int N, int K)
{
    constexpr int WARPS = 8;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int row = blockIdx.x * WARPS + warp_id;
    if (row >= N) return;

    const int n_blk = row >> 7;
    const int k_blks = K >> 7;
    const float* s_row = scale_inv + (size_t)n_blk * k_blks;
    const uint4* w_v16 = reinterpret_cast<const uint4*>(W + (size_t)row * K);

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const int k_vec16 = K >> 4; // 16 FP8 bytes = 1 uint4; 8 lanes = 128 elements = 1 scale block!
    for (int k16 = lane_id; k16 < k_vec16; k16 += 32) {
        const float sc = s_row[k16 >> 3];
        const uint4 wq = w_v16[k16];
        const uint16_t* w2 = reinterpret_cast<const uint16_t*>(&wq);

        // Unpack 16 FP8 bytes -> 8 float2 registers via native sm_89 cvt.f16x2.e4m3x2
        float2 wf[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            wf[j] = __half22float2(fp8x2_e4m3_to_half2(w2[j]));
        }

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m >= M) break;
            const uint4* x_ptr = reinterpret_cast<const uint4*>(X + (size_t)m * K + (k16 << 4));
            uint4 x0 = x_ptr[0];
            uint4 x1 = x_ptr[1];
            const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
            const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
            float blk_dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(xp0[j]);
                blk_dot += wf[j].x * xf.x + wf[j].y * xf.y;
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(xp1[j]);
                blk_dot += wf[j + 4].x * xf.x + wf[j + 4].y * xf.y;
            }
            acc[m] += blk_dot * sc;
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m >= M) break;
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane_id == 0) {
            Y[(size_t)m * N + row] = __float2bfloat16(v);
        }
    }
}

// Tiled sm_89 Tensor Core Block-128 FP8 GEMM for prefill (M > 4).
// BM=64, BN=64, BK=32 -> entire 64x32 W tile falls inside ONE 128x128 FP8 scale block!
__global__ void fp8_b128_mma_gemm_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W,
    const float* __restrict__ scale_inv,
    __nv_bfloat16* __restrict__ Y,
    int M, int N, int K)
{
    constexpr int BM = 64, BN = 64, BK = 32;
    constexpr int STRIDE = BK + 8;
    __shared__ __nv_bfloat16 As[BM * STRIDE];
    __shared__ __nv_bfloat16 Bs[BN * STRIDE];

    const int cta_m = blockIdx.y * BM;
    const int cta_n = blockIdx.x * BN;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int warp_m = (warp_id >> 1) * 32;
    const int warp_n = (warp_id & 1) * 32;
    const int group_id = lane_id >> 2;
    const int tid = lane_id & 3;
    const int k_blks = K >> 7;
    const int n_blk = cta_n >> 7;

    float d[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            d[i][j][0] = d[i][j][1] = d[i][j][2] = d[i][j][3] = 0.0f;

    const __nv_bfloat16 zero_bf16 = __float2bfloat16(0.0f);

    for (int k0 = 0; k0 < K; k0 += BK) {
        const float tile_scale = scale_inv[(size_t)n_blk * k_blks + (k0 >> 7)];

        // Load X tile [64, 32] BF16
        for (int idx = threadIdx.x; idx < BM * (BK / 2); idx += 128) {
            int r = idx / (BK / 2);
            int c2 = (idx % (BK / 2)) * 2;
            int gm = cta_m + r;
            __nv_bfloat162 val = __bfloat162bfloat162(zero_bf16);
            if (gm < M) {
                val = *reinterpret_cast<const __nv_bfloat162*>(X + (size_t)gm * K + k0 + c2);
            }
            *reinterpret_cast<__nv_bfloat162*>(As + r * STRIDE + c2) = val;
        }
        // Load W tile [64, 32] FP8 -> dequant with ONE tile_scale -> BF16 SMEM
        for (int idx = threadIdx.x; idx < BN * (BK / 2); idx += 128) {
            int r = idx / (BK / 2);
            int c2 = (idx % (BK / 2)) * 2;
            int gn = cta_n + r;
            __nv_bfloat162 val = __bfloat162bfloat162(zero_bf16);
            if (gn < N) {
                uint16_t raw2 = *reinterpret_cast<const uint16_t*>(W + (size_t)gn * K + k0 + c2);
                float2 f = __half22float2(fp8x2_e4m3_to_half2(raw2));
                val = __floats2bfloat162_rn(f.x * tile_scale, f.y * tile_scale);
            }
            *reinterpret_cast<__nv_bfloat162*>(Bs + r * STRIDE + c2) = val;
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int kb = ks * 16;
            uint32_t a_frag[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r0 = warp_m + mi * 16 + group_id;
                int r1 = r0 + 8;
                a_frag[mi][0] = *reinterpret_cast<const uint32_t*>(As + r0 * STRIDE + kb + tid * 2);
                a_frag[mi][1] = *reinterpret_cast<const uint32_t*>(As + r1 * STRIDE + kb + tid * 2);
                a_frag[mi][2] = *reinterpret_cast<const uint32_t*>(As + r0 * STRIDE + kb + tid * 2 + 8);
                a_frag[mi][3] = *reinterpret_cast<const uint32_t*>(As + r1 * STRIDE + kb + tid * 2 + 8);
            }
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                int nr = warp_n + nj * 8 + group_id;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(Bs + nr * STRIDE + kb + tid * 2);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(Bs + nr * STRIDE + kb + tid * 2 + 8);
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(d[mi][nj][0]), "+f"(d[mi][nj][1]), "+f"(d[mi][nj][2]), "+f"(d[mi][nj][3])
                        : "r"(a_frag[mi][0]), "r"(a_frag[mi][1]), "r"(a_frag[mi][2]), "r"(a_frag[mi][3]),
                          "r"(b0), "r"(b1));
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = cta_m + warp_m + mi * 16 + group_id;
        int r1 = r0 + 8;
        #pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
            int c0 = cta_n + warp_n + nj * 8 + tid * 2;
            int c1 = c0 + 1;
            if (r0 < M) {
                if (c0 < N) Y[(size_t)r0 * N + c0] = __float2bfloat16(d[mi][nj][0]);
                if (c1 < N) Y[(size_t)r0 * N + c1] = __float2bfloat16(d[mi][nj][1]);
            }
            if (r1 < M) {
                if (c0 < N) Y[(size_t)r1 * N + c0] = __float2bfloat16(d[mi][nj][2]);
                if (c1 < N) Y[(size_t)r1 * N + c1] = __float2bfloat16(d[mi][nj][3]);
            }
        }
    }
}

} // namespace detail

inline void launch_gemm_fp8_b128(
    const __nv_bfloat16* X,
    const FP8Block128Weight& W,
    __nv_bfloat16* Y,
    int M,
    cudaStream_t stream)
{
    if (M <= 4) {
        int blocks = (W.N + 7) / 8;
        if (M == 1) {
            detail::fp8_b128_gemv_kernel<1><<<blocks, 256, 0, stream>>>(
                X, W.w, W.scale_inv, Y, M, W.N, W.K);
        } else {
            detail::fp8_b128_gemv_kernel<4><<<blocks, 256, 0, stream>>>(
                X, W.w, W.scale_inv, Y, M, W.N, W.K);
        }
    } else {
        dim3 grid((W.N + 63) / 64, (M + 63) / 64);
        detail::fp8_b128_mma_gemm_kernel<<<grid, 128, 0, stream>>>(
            X, W.w, W.scale_inv, Y, M, W.N, W.K);
    }
    CHECK_CUDA(cudaGetLastError());
}

} // namespace l4
