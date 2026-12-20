// csrc/kernels/gemm_bf16.cuh
// Bare-metal sm_89 BF16 Linear: Y[M, N] = X[M, K] @ W[N, K]^T (zero cuBLAS workspace bloat).
//   - M <= 4 or N < 64: Warp-per-row vectorized uint4 GEMV (saturates L4 264 GB/s GDDR6).
//   - M > 4 and N >= 64: Tiled mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 Tensor Core GEMM.
#pragma once

#include "../core/cuda_utils.cuh"

namespace l4 {

namespace detail {

// Fast vectorized BF16 GEMV for small M (1..8) or narrow N (e.g. N=1, 4, 32).
// Grid: [ceil(N / WARPS)], Block: 256 (8 warps, 1 row per warp).
template <int MAX_M, bool OUT_F32>
__global__ void bf16_gemv_kernel(
    const __nv_bfloat16* __restrict__ X, // [M, K]
    const __nv_bfloat16* __restrict__ W, // [N, K]
    void* __restrict__ Y,                // [M, N] BF16 or FP32
    int M,
    int N,
    int K,
    float scale_out)
{
    constexpr int WARPS = 8;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int row = blockIdx.x * WARPS + warp_id;
    if (row >= N) return;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const __nv_bfloat16* w_row = W + (size_t)row * K;
    const int k_vec8 = K >> 3; // 8 BF16 elements = 16 bytes (uint4)
    const uint4* w_v = reinterpret_cast<const uint4*>(w_row);

    for (int k8 = lane_id; k8 < k_vec8; k8 += 32) {
        uint4 wq = w_v[k8];
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wq);
        float2 wf0 = __bfloat1622float2(wp[0]);
        float2 wf1 = __bfloat1622float2(wp[1]);
        float2 wf2 = __bfloat1622float2(wp[2]);
        float2 wf3 = __bfloat1622float2(wp[3]);

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m >= M) break;
            uint4 xq = reinterpret_cast<const uint4*>(X + (size_t)m * K)[k8];
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xq);
            float2 xf0 = __bfloat1622float2(xp[0]);
            float2 xf1 = __bfloat1622float2(xp[1]);
            float2 xf2 = __bfloat1622float2(xp[2]);
            float2 xf3 = __bfloat1622float2(xp[3]);
            acc[m] += wf0.x * xf0.x + wf0.y * xf0.y + wf1.x * xf1.x + wf1.y * xf1.y +
                      wf2.x * xf2.x + wf2.y * xf2.y + wf3.x * xf3.x + wf3.y * xf3.y;
        }
    }

    // Handle tail if K is not a multiple of 8
    for (int k = (k_vec8 << 3) + lane_id; k < K; k += 32) {
        float wv = __bfloat162float(w_row[k]);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m >= M) break;
            acc[m] += wv * __bfloat162float(X[(size_t)m * K + k]);
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m >= M) break;
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane_id == 0) {
            v *= scale_out;
            if constexpr (OUT_F32) {
                reinterpret_cast<float*>(Y)[(size_t)m * N + row] = v;
            } else {
                reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)m * N + row] = __float2bfloat16(v);
            }
        }
    }
}

// Cooperative 1-row-per-CTA BF16 GEMV for tiny N (e.g. block_inject [4x8192], shared_gate [1x2048])!
// All 8 warps (256 threads) split K collaboratively, avoiding 1-CTA starvation on L4.
template <int MAX_M, bool OUT_F32>
__global__ void bf16_gemv_coop_row_kernel(
    const __nv_bfloat16* __restrict__ X, // [M, K]
    const __nv_bfloat16* __restrict__ W, // [N, K]
    void* __restrict__ Y,                // [M, N]
    int M, int N, int K, float scale_out)
{
    constexpr int WARPS = 8;
    const int row = blockIdx.x;
    if (row >= N) return;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;

    __shared__ float s_red[WARPS][MAX_M];

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const int k_vec8 = K >> 3;
    const uint4* w_v = reinterpret_cast<const uint4*>(W + (size_t)row * K);

    for (int k8 = threadIdx.x; k8 < k_vec8; k8 += blockDim.x) {
        uint4 wq = w_v[k8];
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wq);
        float2 wf0 = __bfloat1622float2(wp[0]);
        float2 wf1 = __bfloat1622float2(wp[1]);
        float2 wf2 = __bfloat1622float2(wp[2]);
        float2 wf3 = __bfloat1622float2(wp[3]);

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m >= M) break;
            uint4 xq = reinterpret_cast<const uint4*>(X + (size_t)m * K)[k8];
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xq);
            float2 xf0 = __bfloat1622float2(xp[0]);
            float2 xf1 = __bfloat1622float2(xp[1]);
            float2 xf2 = __bfloat1622float2(xp[2]);
            float2 xf3 = __bfloat1622float2(xp[3]);
            acc[m] += wf0.x * xf0.x + wf0.y * xf0.y + wf1.x * xf1.x + wf1.y * xf1.y +
                      wf2.x * xf2.x + wf2.y * xf2.y + wf3.x * xf3.x + wf3.y * xf3.y;
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m >= M) break;
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane_id == 0) s_red[warp_id][m] = v;
    }
    __syncthreads();

    if (threadIdx.x < M) {
        int m = threadIdx.x;
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) sum += s_red[w][m];
        sum *= scale_out;
        if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)m * N + row] = sum;
        else reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)m * N + row] = __float2bfloat16(sum);
    }
}

// Tiled sm_89 Tensor Core BF16 GEMM (BM=64, BN=64, BK=32, 4 warps = 128 threads).
// Each warp computes 32x32 (2 M-subtiles x 4 N-subtiles of mma.sync.m16n8k16).
template <bool OUT_F32>
__global__ void bf16_mma_gemm_kernel(
    const __nv_bfloat16* __restrict__ X, // [M, K]
    const __nv_bfloat16* __restrict__ W, // [N, K]
    void* __restrict__ Y,                // [M, N]
    int M,
    int N,
    int K,
    float scale_out)
{
    constexpr int BM = 64, BN = 64, BK = 32;
    constexpr int STRIDE = BK + 8; // bank-conflict-free padding
    __shared__ __nv_bfloat16 As[BM * STRIDE];
    __shared__ __nv_bfloat16 Bs[BN * STRIDE];

    const int cta_m = blockIdx.y * BM;
    const int cta_n = blockIdx.x * BN;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int warp_m = (warp_id >> 1) * 32; // 0 or 32
    const int warp_n = (warp_id & 1) * 32;  // 0 or 32
    const int group_id = lane_id >> 2;      // 0..7
    const int tid = lane_id & 3;            // 0..3

    float d[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            d[i][j][0] = d[i][j][1] = d[i][j][2] = d[i][j][3] = 0.0f;

    const __nv_bfloat16 zero_bf16 = __float2bfloat16(0.0f);

    for (int k0 = 0; k0 < K; k0 += BK) {
        // Cooperative load of As [64, 32] and Bs [64, 32] (128 threads x 16 elems = 2048 elems)
        for (int idx = threadIdx.x; idx < BM * (BK / 2); idx += 128) {
            int r = idx / (BK / 2);
            int c2 = (idx % (BK / 2)) * 2;
            int gm = cta_m + r;
            int gk = k0 + c2;
            __nv_bfloat162 val = __bfloat162bfloat162(zero_bf16);
            if (gm < M && gk + 1 < K) {
                val = *reinterpret_cast<const __nv_bfloat162*>(X + (size_t)gm * K + gk);
            } else if (gm < M && gk < K) {
                val.x = X[(size_t)gm * K + gk];
            }
            *reinterpret_cast<__nv_bfloat162*>(As + r * STRIDE + c2) = val;
        }
        for (int idx = threadIdx.x; idx < BN * (BK / 2); idx += 128) {
            int r = idx / (BK / 2);
            int c2 = (idx % (BK / 2)) * 2;
            int gn = cta_n + r;
            int gk = k0 + c2;
            __nv_bfloat162 val = __bfloat162bfloat162(zero_bf16);
            if (gn < N && gk + 1 < K) {
                val = *reinterpret_cast<const __nv_bfloat162*>(W + (size_t)gn * K + gk);
            } else if (gn < N && gk < K) {
                val.x = W[(size_t)gn * K + gk];
            }
            *reinterpret_cast<__nv_bfloat162*>(Bs + r * STRIDE + c2) = val;
        }
        __syncthreads();

        // Two K=16 MMA steps across BK=32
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

    // Store output tile
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = cta_m + warp_m + mi * 16 + group_id;
        int r1 = r0 + 8;
        #pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
            int c0 = cta_n + warp_n + nj * 8 + tid * 2;
            int c1 = c0 + 1;
            if (r0 < M) {
                if (c0 < N) {
                    float v = d[mi][nj][0] * scale_out;
                    if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)r0 * N + c0] = v;
                    else reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)r0 * N + c0] = __float2bfloat16(v);
                }
                if (c1 < N) {
                    float v = d[mi][nj][1] * scale_out;
                    if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)r0 * N + c1] = v;
                    else reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)r0 * N + c1] = __float2bfloat16(v);
                }
            }
            if (r1 < M) {
                if (c0 < N) {
                    float v = d[mi][nj][2] * scale_out;
                    if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)r1 * N + c0] = v;
                    else reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)r1 * N + c0] = __float2bfloat16(v);
                }
                if (c1 < N) {
                    float v = d[mi][nj][3] * scale_out;
                    if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)r1 * N + c1] = v;
                    else reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)r1 * N + c1] = __float2bfloat16(v);
                }
            }
        }
    }
}

// Single-launch prefill kernel for M > 8 && N < 64 (eliminates 11,520 serial launches/PP512 chunk).
// Grid: dim3((M + 7) / 8, N), Block: 256 threads. Loads W[row] once per 8 tokens with uint4.
template <bool OUT_F32>
__global__ void bf16_small_n_prefill_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    void* __restrict__ Y,
    int M, int N, int K,
    float scale_out)
{
    const int m0 = blockIdx.x * 8;
    const int row = blockIdx.y;
    if (row >= N || m0 >= M) return;

    const int mc = (M - m0 < 8) ? (M - m0) : 8;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const __nv_bfloat16* w_row = W + (size_t)row * K;

    const int K8 = K & ~7;
    for (int k = tid * 8; k < K8; k += 256 * 8) {
        uint4 wv = *reinterpret_cast<const uint4*>(w_row + k);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf0 = __bfloat1622float2(wp[0]);
        float2 wf1 = __bfloat1622float2(wp[1]);
        float2 wf2 = __bfloat1622float2(wp[2]);
        float2 wf3 = __bfloat1622float2(wp[3]);

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j < mc) {
                uint4 xv = *reinterpret_cast<const uint4*>(X + (size_t)(m0 + j) * K + k);
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float2 xf0 = __bfloat1622float2(xp[0]);
                float2 xf1 = __bfloat1622float2(xp[1]);
                float2 xf2 = __bfloat1622float2(xp[2]);
                float2 xf3 = __bfloat1622float2(xp[3]);
                acc[j] = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, acc[j]));
                acc[j] = fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y, acc[j]));
                acc[j] = fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y, acc[j]));
                acc[j] = fmaf(wf3.x, xf3.x, fmaf(wf3.y, xf3.y, acc[j]));
            }
        }
    }
    for (int k = K8 + tid; k < K; k += 256) {
        float wv = __bfloat162float(w_row[k]);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j < mc) {
                acc[j] = fmaf(wv, __bfloat162float(X[(size_t)(m0 + j) * K + k]), acc[j]);
            }
        }
    }

    __shared__ float s_red[8][8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float v = acc[j];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, off);
        }
        if (lane_id == 0) s_red[j][warp_id] = v;
    }
    __syncthreads();

    if (tid < mc) {
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sum += s_red[tid][w];
        float out_v = sum * scale_out;
        size_t idx = (size_t)(m0 + tid) * N + row;
        if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[idx] = out_v;
        else reinterpret_cast<__nv_bfloat16*>(Y)[idx] = __float2bfloat16(out_v);
    }
}

} // namespace detail

// Computes Y[M, N] = scale_out * (X[M, K] @ W[N, K]^T) into BF16 output.
inline void launch_gemm_bf16(
    const __nv_bfloat16* X,
    const __nv_bfloat16* W,
    __nv_bfloat16* Y,
    int M, int N, int K,
    cudaStream_t stream,
    float scale_out = 1.0f)
{
    if (M <= 8) {
        if (N <= 640 && K >= 1024 && (K % 8 == 0)) {
            if (M == 1) {
                detail::bf16_gemv_coop_row_kernel<1, false><<<N, 256, 0, stream>>>(X, W, Y, M, N, K, scale_out);
            } else {
                detail::bf16_gemv_coop_row_kernel<8, false><<<N, 256, 0, stream>>>(X, W, Y, M, N, K, scale_out);
            }
        } else {
            int blocks = (N + 7) / 8;
            if (M == 1) {
                detail::bf16_gemv_kernel<1, false><<<blocks, 256, 0, stream>>>(X, W, Y, M, N, K, scale_out);
            } else if (M <= 4) {
                detail::bf16_gemv_kernel<4, false><<<blocks, 256, 0, stream>>>(X, W, Y, M, N, K, scale_out);
            } else {
                detail::bf16_gemv_kernel<8, false><<<blocks, 256, 0, stream>>>(X, W, Y, M, N, K, scale_out);
            }
        }
    } else if (N < 64) {
        dim3 grid((M + 7) / 8, N);
        detail::bf16_small_n_prefill_kernel<false><<<grid, 256, 0, stream>>>(X, W, Y, M, N, K, scale_out);
    } else {
        dim3 grid((N + 63) / 64, (M + 63) / 64);
        detail::bf16_mma_gemm_kernel<false><<<grid, 128, 0, stream>>>(X, W, Y, M, N, K, scale_out);
    }
    CHECK_CUDA(cudaGetLastError());
}

// Same as above, outputting FP32 (ideal for router logits, a/b, injection weights).
inline void launch_gemm_bf16_f32out(
    const __nv_bfloat16* X,
    const __nv_bfloat16* W,
    float* Y,
    int M, int N, int K,
    cudaStream_t stream,
    float scale_out = 1.0f)
{
    if (M <= 8) {
        if (N <= 640 && K >= 1024 && (K % 8 == 0)) {
            if (M == 1) {
                detail::bf16_gemv_coop_row_kernel<1, true><<<N, 256, 0, stream>>>(X, W, Y, M, N, K, scale_out);
            } else {
                detail::bf16_gemv_coop_row_kernel<8, true><<<N, 256, 0, stream>>>(X, W, Y, M, N, K, scale_out);
            }
        } else {
            int blocks = (N + 7) / 8;
            if (M == 1) {
                detail::bf16_gemv_kernel<1, true><<<blocks, 256, 0, stream>>>(X, W, Y, M, N, K, scale_out);
            } else if (M <= 4) {
                detail::bf16_gemv_kernel<4, true><<<blocks, 256, 0, stream>>>(X, W, Y, M, N, K, scale_out);
            } else {
                detail::bf16_gemv_kernel<8, true><<<blocks, 256, 0, stream>>>(X, W, Y, M, N, K, scale_out);
            }
        }
    } else if (N < 64) {
        dim3 grid((M + 7) / 8, N);
        detail::bf16_small_n_prefill_kernel<true><<<grid, 256, 0, stream>>>(X, W, Y, M, N, K, scale_out);
    } else {
        dim3 grid((N + 63) / 64, (M + 63) / 64);
        detail::bf16_mma_gemm_kernel<true><<<grid, 128, 0, stream>>>(X, W, Y, M, N, K, scale_out);
    }
    CHECK_CUDA(cudaGetLastError());
}

} // namespace l4
