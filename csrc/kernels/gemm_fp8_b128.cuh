// csrc/kernels/gemm_fp8_b128.cuh
// Bare-metal sm_89 Block-128 FP8 E4M3 Linear: Y[M, N] = scale_out * (X[M, K] @ dequant(W_fp8, scale_inv)^T).
//   - M <= 8: Vectorized uint4 (16 FP8 bytes/lane = 512 cols/warp/iter) GEMV (fast decode + spec verify!).
//   - M > 8 (fp8_tc=true):  Native sm_89 FP8 Tensor Core mma.sync.m16n8k32.f32.e4m3.e4m3.f32 (240 TFLOPS!)
//                           with dynamic per-(row, K=128) FP8 activation scaling in SMEM (18 KiB total!).
//   - M > 8 (fp8_tc=false): Tiled BF16 mma.sync.m16n8k16 dequant-to-SMEM fallback (exact A/B parity).
#pragma once

#include "../core/cuda_utils.cuh"
#include "../core/qwen4_weights.hpp"

namespace l4 {

namespace detail {

// Fast decode / speculative-verify GEMV for M in 1..8. Assumes K % 128 == 0.
// M=1 uses L2::evict_first on W and caches X in SMEM when K <= 4096 (<= 8 KiB SMEM).
template <int MAX_M>
__global__ void fp8_b128_gemv_kernel(
    const __nv_bfloat16* __restrict__ X,     // [M, K]
    const uint8_t* __restrict__ W,           // [N, K] F8_E4M3
    const float* __restrict__ scale_inv,     // [N/128, K/128]
    __nv_bfloat16* __restrict__ Y,           // [M, N]
    int M, int N, int K, float scale_out)
{
    constexpr int WARPS = 8;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int row = blockIdx.x * WARPS + warp_id;

    uint64_t evict_pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(evict_pol));

    extern __shared__ __nv_bfloat16 smem_x[];
    const bool use_smem_x = (MAX_M == 1) && (K <= 4096);
    if (use_smem_x) {
        const int k_u4 = K >> 3;
        for (int i = threadIdx.x; i < k_u4; i += blockDim.x) {
            reinterpret_cast<uint4*>(smem_x)[i] = reinterpret_cast<const uint4*>(X)[i];
        }
        __syncthreads();
    }
    if (row >= N) return;

    const int n_blk = row >> 7;
    const int k_blks = K >> 7;
    const float* s_row = scale_inv + (size_t)n_blk * k_blks;
    const uint4* w_v16 = reinterpret_cast<const uint4*>(W + (size_t)row * K);

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const int k_vec16 = K >> 4; // 16 FP8 bytes = 1 uint4; 8 lanes = 128 elems = 1 scale block!
    for (int k16 = lane_id; k16 < k_vec16; k16 += 32) {
        const float sc = s_row[k16 >> 3];
        uint4 wq;
        asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
                     : "=r"(wq.x), "=r"(wq.y), "=r"(wq.z), "=r"(wq.w)
                     : "l"(w_v16 + k16), "l"(evict_pol));
        const uint16_t* w2 = reinterpret_cast<const uint16_t*>(&wq);

        float2 wf[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            wf[j] = __half22float2(fp8x2_e4m3_to_half2(w2[j]));
        }

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m >= M) break;
            const __nv_bfloat16* x_src = (use_smem_x && m == 0) ? (smem_x + (k16 << 4))
                                                                : (X + (size_t)m * K + (k16 << 4));
            const uint4* x_ptr = reinterpret_cast<const uint4*>(x_src);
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
            Y[(size_t)m * N + row] = __float2bfloat16(v * scale_out);
        }
    }
}

// Persistent SMEM-cached FP8 Block-128 GEMV (M=2..8, K <= 2048) with L2::evict_first on W.
// Caches X[M, K] BF16 (<= 32 KiB) once per CTA across 116 persistent CTAs (2 x 58 L4 SMs).
template <int MAX_M>
__global__ void fp8_b128_gemv_smem_evict_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W,
    const float* __restrict__ scale_inv,
    __nv_bfloat16* __restrict__ Y,
    int M, int N, int K, float scale_out)
{
    constexpr int WARPS = 8;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;

    uint64_t evict_pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(evict_pol));

    extern __shared__ __nv_bfloat16 smem_x[];
    int tot_u4 = (M * K) >> 3;
    for (int i = threadIdx.x; i < tot_u4; i += blockDim.x) {
        reinterpret_cast<uint4*>(smem_x)[i] = reinterpret_cast<const uint4*>(X)[i];
    }
    __syncthreads();

    const int k_blks = K >> 7;
    const int k_vec16 = K >> 4;
    const int total_tiles = (N + WARPS - 1) / WARPS;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int row = tile * WARPS + warp_id;
        if (row >= N) continue;
        const float* s_row = scale_inv + (size_t)(row >> 7) * k_blks;
        const uint4* w_v16 = reinterpret_cast<const uint4*>(W + (size_t)row * K);

        float acc[MAX_M];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

        for (int k16 = lane_id; k16 < k_vec16; k16 += 32) {
            const float sc = s_row[k16 >> 3];
            uint4 wq;
            asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
                         : "=r"(wq.x), "=r"(wq.y), "=r"(wq.z), "=r"(wq.w)
                         : "l"(w_v16 + k16), "l"(evict_pol));
            const uint16_t* w2 = reinterpret_cast<const uint16_t*>(&wq);
            float2 wf[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) wf[j] = __half22float2(fp8x2_e4m3_to_half2(w2[j]));

            const int kb = k16 << 4;
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m >= M) break;
                const uint4 x0 = *reinterpret_cast<const uint4*>(smem_x + (size_t)m * K + kb);
                const uint4 x1 = *reinterpret_cast<const uint4*>(smem_x + (size_t)m * K + kb + 8);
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
            if (lane_id == 0) Y[(size_t)m * N + row] = __float2bfloat16(v * scale_out);
        }
    }
}

// Persistent 4-warp-per-row cooperative FP8 Block-128 GEMV with L2::evict_first on W.
// Ideal for wide-K projections (e.g. out_proj/o_proj [2048x4096], df2 down [2048x6144], mHC down [256x8192]).
template <int MAX_M>
__global__ void fp8_b128_gemv_coop_row_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W,
    const float* __restrict__ scale_inv,
    __nv_bfloat16* __restrict__ Y,
    int M, int N, int K, float scale_out)
{
    constexpr int WARPS = 4;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;

    uint64_t evict_pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(evict_pol));

    __shared__ float s_red[WARPS][MAX_M];

    const int k_blks = K >> 7;
    const int k_vec16 = K >> 4;
    for (int row = blockIdx.x; row < N; row += gridDim.x) {
        const float* s_row = scale_inv + (size_t)(row >> 7) * k_blks;
        const uint4* w_v16 = reinterpret_cast<const uint4*>(W + (size_t)row * K);

        float acc[MAX_M];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

        for (int k16 = threadIdx.x; k16 < k_vec16; k16 += blockDim.x) {
            const float sc = s_row[k16 >> 3];
            uint4 wq;
            asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
                         : "=r"(wq.x), "=r"(wq.y), "=r"(wq.z), "=r"(wq.w)
                         : "l"(w_v16 + k16), "l"(evict_pol));
            const uint16_t* w2 = reinterpret_cast<const uint16_t*>(&wq);

            float2 wf[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) wf[j] = __half22float2(fp8x2_e4m3_to_half2(w2[j]));

            const int kb = k16 << 4;
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m >= M) break;
                const uint4* x_ptr = reinterpret_cast<const uint4*>(X + (size_t)m * K + kb);
                uint4 x0 = __ldg(x_ptr);
                uint4 x1 = __ldg(x_ptr + 1);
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
            if (lane_id == 0) s_red[warp_id][m] = v;
        }
        __syncthreads();
        if (threadIdx.x < M) {
            int m = threadIdx.x;
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS; ++w) sum += s_red[w][m];
            Y[(size_t)m * N + row] = __float2bfloat16(sum * scale_out);
        }
        __syncthreads();
    }
}

// Half-warp-per-row FP8 Block-128 GEMV for exact K=256 (e.g. mHC up [8192x256])!
// 16 lanes x 16 FP8 bytes = 256 -> ZERO idle lanes (vs 50% dead lanes in full-warp GEMV!)
template <int MAX_M>
__global__ void fp8_b128_gemv_k256_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W,
    const float* __restrict__ scale_inv,
    __nv_bfloat16* __restrict__ Y,
    int M, int N, float scale_out)
{
    constexpr int ROWS_PER_CTA = 16;
    const int sub_row = threadIdx.x >> 4; // 0..15
    const int lane16 = threadIdx.x & 15;  // 0..15 -> 16 FP8 bytes/lane = 256 total!
    const int row = blockIdx.x * ROWS_PER_CTA + sub_row;
    if (row >= N) return;

    const float sc = scale_inv[(size_t)(row >> 7) * 2 + (lane16 >> 3)];
    uint64_t evict_pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(evict_pol));
    uint4 wq;
    asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
                 : "=r"(wq.x), "=r"(wq.y), "=r"(wq.z), "=r"(wq.w)
                 : "l"(reinterpret_cast<const uint4*>(W + (size_t)row * 256) + lane16), "l"(evict_pol));
    const uint16_t* w2 = reinterpret_cast<const uint16_t*>(&wq);

    float2 wf[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) wf[j] = __half22float2(fp8x2_e4m3_to_half2(w2[j]));

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m >= M) break;
        const uint4* x_ptr = reinterpret_cast<const uint4*>(X + (size_t)m * 256 + (lane16 << 4));
        uint4 x0 = x_ptr[0];
        uint4 x1 = x_ptr[1];
        const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
        const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(xp0[j]);
            dot += wf[j].x * xf.x + wf[j].y * xf.y;
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(xp1[j]);
            dot += wf[j + 4].x * xf.x + wf[j + 4].y * xf.y;
        }
        dot *= sc;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off, 16);
        if (lane16 == 0) Y[(size_t)m * N + row] = __float2bfloat16(dot * scale_out);
    }
}

// Swapped Register-Direct Tensor Core GEMM for M in 2..8: computes Y^T = W(m16) @ X^T(n8)
// using sm_89 mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 (120 TFLOPS FP16->FP32!).
//   - Zero SMEM for W: 16 rows of W loaded directly from GDDR6 via uint4 L2::evict_first into regs!
//   - Exact n=8 utilization for M <= 8 tokens, tiled in BK=128 (2 KiB SMEM -> 8+ CTAs/SM!).
//   - Contiguous K-permutation: 100% coalesced W loads, zero warp shuffles, 1-op fp8x2->half2 unpack.
//   - Requires N % 16 == 0, K % 128 == 0.
__global__ void fp8_b128_swapped_tc_m8_kernel(
    const __nv_bfloat16* __restrict__ X,     // [M, K]
    const uint8_t* __restrict__ W,           // [N, K] F8_E4M3
    const float* __restrict__ scale_inv,     // [N/128, K/128]
    __nv_bfloat16* __restrict__ Y,           // [M, N]
    int M, int N, int K, float scale_out)
{
    // 128 threads (4 warps) -> 64 rows of W per CTA tile
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int g = lane_id >> 2; // 0..7 (row offset within 8, and token m for B)
    const int t = lane_id & 3;  // 0..3 (quarter-64 chunk within BK=128)

    uint64_t evict_pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(evict_pol));

    __shared__ half smem_x[8][128]; // 2 KiB static SMEM!

    const int k_blks = K >> 7;
    const int total_tiles = (N + 63) >> 6;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int row0 = tile * 64 + warp_id * 16;
        const bool warp_active = (row0 < N);
        const int r0 = row0 + g;
        const int r1 = r0 + 8;
        const float* s_row = warp_active ? (scale_inv + (size_t)(row0 >> 7) * k_blks) : nullptr;

        float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;

        for (int kb = 0; kb < k_blks; ++kb) {
            const int k_base = kb << 7;
            // All 128 threads load X[0..M-1, k_base..k_base+127] into half smem_x[8][128]
            // 8 * 128 = 1024 halfs -> 128 threads x 8 halfs each (1 uint4 of BF16 per thread!)
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < M) {
                    const __nv_bfloat16 v = X[(size_t)m * K + k_base + tid];
                    float fv = __bfloat162float(v);
                    fv = fminf(fmaxf(fv, -65504.0f), 65504.0f);
                    smem_x[m][tid] = __float2half(fv);
                } else {
                    smem_x[m][tid] = __float2half(0.0f);
                }
            }
            __syncthreads();

            if (warp_active) {
                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                const uint4* w0_base = reinterpret_cast<const uint4*>(W + (size_t)r0 * K + k_base);
                const uint4* w1_base = reinterpret_cast<const uint4*>(W + (size_t)r1 * K + k_base);

                #pragma unroll
                for (int half_idx = 0; half_idx < 2; ++half_idx) {
                    const int u4_idx = half_idx * 4 + t; // 0..7 -> 16 bytes each = 128 bytes!
                    uint4 wq0, wq1;
                    asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
                                 : "=r"(wq0.x), "=r"(wq0.y), "=r"(wq0.z), "=r"(wq0.w)
                                 : "l"(w0_base + u4_idx), "l"(evict_pol));
                    asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
                                 : "=r"(wq1.x), "=r"(wq1.y), "=r"(wq1.z), "=r"(wq1.w)
                                 : "l"(w1_base + u4_idx), "l"(evict_pol));
                    const uint16_t* p0 = reinterpret_cast<const uint16_t*>(&wq0);
                    const uint16_t* p1 = reinterpret_cast<const uint16_t*>(&wq1);
                    const uint32_t* xb = reinterpret_cast<const uint32_t*>(&smem_x[g][u4_idx << 4]);

                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        half2 h_a0 = fp8x2_e4m3_to_half2(p0[s * 2 + 0]);
                        half2 h_a2 = fp8x2_e4m3_to_half2(p0[s * 2 + 1]);
                        half2 h_a1 = fp8x2_e4m3_to_half2(p1[s * 2 + 0]);
                        half2 h_a3 = fp8x2_e4m3_to_half2(p1[s * 2 + 1]);
                        uint32_t a0 = *reinterpret_cast<const uint32_t*>(&h_a0);
                        uint32_t a1 = *reinterpret_cast<const uint32_t*>(&h_a1);
                        uint32_t a2 = *reinterpret_cast<const uint32_t*>(&h_a2);
                        uint32_t a3 = *reinterpret_cast<const uint32_t*>(&h_a3);
                        uint32_t b0 = xb[s * 2 + 0];
                        uint32_t b1 = xb[s * 2 + 1];
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                            : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                    }
                }
                const float sc = s_row[kb];
                tot0 += c0 * sc;
                tot1 += c1 * sc;
                tot2 += c2 * sc;
                tot3 += c3 * sc;
            }
            __syncthreads();
        }

        if (warp_active) {
            const int m0 = t * 2;
            const int m1 = m0 + 1;
            if (m0 < M) {
                Y[(size_t)m0 * N + r0] = __float2bfloat16(tot0 * scale_out);
                Y[(size_t)m0 * N + r1] = __float2bfloat16(tot2 * scale_out);
            }
            if (m1 < M) {
                Y[(size_t)m1 * N + r0] = __float2bfloat16(tot1 * scale_out);
                Y[(size_t)m1 * N + r1] = __float2bfloat16(tot3 * scale_out);
            }
        }
    }
}

// Native sm_89 FP8 Tensor Core GEMM (240 TFLOPS FP8->FP32!):
//   BM=64, BN=64, BK=128 (matches 128x128 FP8 block scale EXACTLY -> 4x K=32 MMA steps/block!)
//   4 warps (128 threads), each warp computes 32x32 (2 M-tiles x 4 N-tiles of m16n8k32).
//   SMEM: As[64, 144] u8 (9 KiB) + Bs[64, 144] u8 (9 KiB) + sx[64] f32 = 18.25 KiB -> 4+ CTAs/SM!
__global__ void fp8_b128_mma_e4m3_gemm_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W,
    const float* __restrict__ scale_inv,
    __nv_bfloat16* __restrict__ Y,
    int M, int N, int K, float scale_out)
{
    constexpr int BM = 64, BN = 64, BK = 128;
    constexpr int STRIDE = BK + 16; // 144B: 16B aligned & avoids bank conflicts!
    __shared__ alignas(16) uint8_t As[BM * STRIDE];
    __shared__ alignas(16) uint8_t Bs[BN * STRIDE];
    __shared__ float sx[BM];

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

    for (int kb = 0; kb < k_blks; ++kb) {
        const int k0 = kb << 7;
        const float w_scale = scale_inv[(size_t)n_blk * k_blks + kb];

        // 1. Cooperative load X [64, 128] BF16 -> per-row dynamic FP8 E4M3 quantization in SMEM!
        //    4 warps -> each warp quantizes 16 rows (1 row per iter x 16 iters; 32 lanes x 4 elems = 128!)
        for (int r = warp_id; r < BM; r += 4) {
            int gm = cta_m + r;
            float vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (gm < M) {
                const uint2 v = *reinterpret_cast<const uint2*>(X + (size_t)gm * K + k0 + lane_id * 4);
                const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&v);
                float2 f0 = __bfloat1622float2(bp[0]);
                float2 f1 = __bfloat1622float2(bp[1]);
                vals[0] = f0.x; vals[1] = f0.y; vals[2] = f1.x; vals[3] = f1.y;
            }
            float amax = fmaxf(fmaxf(fabsf(vals[0]), fabsf(vals[1])),
                               fmaxf(fabsf(vals[2]), fabsf(vals[3])));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            }
            float sc = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 1.0f;
            float inv_sc = 1.0f / sc;
            if (lane_id == 0) sx[r] = sc;
            uint32_t packed =
                ((uint32_t)f32_to_fp8_e4m3_dev(vals[0] * inv_sc)) |
                ((uint32_t)f32_to_fp8_e4m3_dev(vals[1] * inv_sc) << 8) |
                ((uint32_t)f32_to_fp8_e4m3_dev(vals[2] * inv_sc) << 16) |
                ((uint32_t)f32_to_fp8_e4m3_dev(vals[3] * inv_sc) << 24);
            *reinterpret_cast<uint32_t*>(As + r * STRIDE + lane_id * 4) = packed;
        }

        // 2. Vectorized uint4 (16B) load W [64, 128] FP8 -> SMEM (128 threads x 4 uint4 = 512 uint4 = 8 KiB)
        for (int idx = threadIdx.x; idx < BN * (BK / 16); idx += 128) {
            int r = idx >> 3;          // / 8
            int c16 = (idx & 7) << 4;  // * 16
            int gn = cta_n + r;
            uint4 wq = {0, 0, 0, 0};
            if (gn < N) {
                wq = *reinterpret_cast<const uint4*>(W + (size_t)gn * K + k0 + c16);
            }
            *reinterpret_cast<uint4*>(Bs + r * STRIDE + c16) = wq;
        }
        __syncthreads();

        // 3. Accumulate 4x K=32 FP8 Tensor Core steps in local block accumulator
        float b_acc[2][4][4];
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                b_acc[i][j][0] = b_acc[i][j][1] = b_acc[i][j][2] = b_acc[i][j][3] = 0.0f;

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k_off = ks * 32;
            uint32_t a_frag[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r0 = warp_m + mi * 16 + group_id;
                int r1 = r0 + 8;
                a_frag[mi][0] = *reinterpret_cast<const uint32_t*>(As + r0 * STRIDE + k_off + tid * 4);
                a_frag[mi][1] = *reinterpret_cast<const uint32_t*>(As + r1 * STRIDE + k_off + tid * 4);
                a_frag[mi][2] = *reinterpret_cast<const uint32_t*>(As + r0 * STRIDE + k_off + tid * 4 + 16);
                a_frag[mi][3] = *reinterpret_cast<const uint32_t*>(As + r1 * STRIDE + k_off + tid * 4 + 16);
            }
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                int nr = warp_n + nj * 8 + group_id;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(Bs + nr * STRIDE + k_off + tid * 4);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(Bs + nr * STRIDE + k_off + tid * 4 + 16);
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(b_acc[mi][nj][0]), "+f"(b_acc[mi][nj][1]),
                          "+f"(b_acc[mi][nj][2]), "+f"(b_acc[mi][nj][3])
                        : "r"(a_frag[mi][0]), "r"(a_frag[mi][1]), "r"(a_frag[mi][2]), "r"(a_frag[mi][3]),
                          "r"(b0), "r"(b1));
                }
            }
        }

        // 4. Fuse per-row activation scale * block-128 weight scale into outer FP32 accumulators
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            float sc0 = sx[warp_m + mi * 16 + group_id] * w_scale;
            float sc1 = sx[warp_m + mi * 16 + group_id + 8] * w_scale;
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                d[mi][nj][0] += b_acc[mi][nj][0] * sc0;
                d[mi][nj][1] += b_acc[mi][nj][1] * sc0;
                d[mi][nj][2] += b_acc[mi][nj][2] * sc1;
                d[mi][nj][3] += b_acc[mi][nj][3] * sc1;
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
                if (c0 < N) Y[(size_t)r0 * N + c0] = __float2bfloat16(d[mi][nj][0] * scale_out);
                if (c1 < N) Y[(size_t)r0 * N + c1] = __float2bfloat16(d[mi][nj][1] * scale_out);
            }
            if (r1 < M) {
                if (c0 < N) Y[(size_t)r1 * N + c0] = __float2bfloat16(d[mi][nj][2] * scale_out);
                if (c1 < N) Y[(size_t)r1 * N + c1] = __float2bfloat16(d[mi][nj][3] * scale_out);
            }
        }
    }
}

// BF16-dequant fallback Tensor Core GEMM (m16n8k16) for A/B parity comparisons
__global__ void fp8_b128_mma_gemm_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W,
    const float* __restrict__ scale_inv,
    __nv_bfloat16* __restrict__ Y,
    int M, int N, int K, float scale_out)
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
                if (c0 < N) Y[(size_t)r0 * N + c0] = __float2bfloat16(d[mi][nj][0] * scale_out);
                if (c1 < N) Y[(size_t)r0 * N + c1] = __float2bfloat16(d[mi][nj][1] * scale_out);
            }
            if (r1 < M) {
                if (c0 < N) Y[(size_t)r1 * N + c0] = __float2bfloat16(d[mi][nj][2] * scale_out);
                if (c1 < N) Y[(size_t)r1 * N + c1] = __float2bfloat16(d[mi][nj][3] * scale_out);
            }
        }
    }
}

// Pre-quantize BF16 activations X[M, K] -> FP8 E4M3 Xq[M, K] + Sx[M, K/128] ONCE per GEMM call
// (eliminates 4x-128x redundant BF16->FP8 conversions across N-tiles!).
__global__ void fp8_quant_x_b128_kernel(
    const __nv_bfloat16* __restrict__ X,
    uint8_t* __restrict__ Xq,
    float* __restrict__ Sx,
    int M, int K)
{
    const int kb = blockIdx.x;
    const int m = blockIdx.y;
    const int lane = threadIdx.x; // 0..31 -> 4 elems each = 128
    const int k0 = (kb << 7) + (lane << 2);
    const uint2 v = *reinterpret_cast<const uint2*>(X + (size_t)m * K + k0);
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&v);
    float2 f0 = __bfloat1622float2(bp[0]);
    float2 f1 = __bfloat1622float2(bp[1]);
    float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
    }
    const float sc = (am > 0.0f) ? (am * (1.0f / 448.0f)) : 1.0f;
    const float inv = 1.0f / sc;
    if (lane == 0) Sx[(size_t)m * (K >> 7) + kb] = sc;
    const uint32_t pk =
        ((uint32_t)f32_to_fp8_e4m3_dev(f0.x * inv)) |
        ((uint32_t)f32_to_fp8_e4m3_dev(f0.y * inv) << 8) |
        ((uint32_t)f32_to_fp8_e4m3_dev(f1.x * inv) << 16) |
        ((uint32_t)f32_to_fp8_e4m3_dev(f1.y * inv) << 24);
    *reinterpret_cast<uint32_t*>(Xq + (size_t)m * K + k0) = pk;
}

// Double-buffered uint4 pre-quantized FP8 E4M3 Tensor Core GEMM (m16n8k32, BK=128) with deterministic Split-K!
// 1.3x-3.3x faster on standard Qwen4 shapes; 5.82x faster on mhc_d [256x8192] (44.88 -> 7.71 ms)!
template <int SPLIT_K>
__global__ void fp8_b128_pq_mma_64x64_kernel(
    const uint8_t* __restrict__ Xq,
    const float* __restrict__ Sx,
    const uint8_t* __restrict__ W,
    const float* __restrict__ scale_inv,
    __nv_bfloat16* __restrict__ Y,
    float* __restrict__ Y_part, // [SPLIT_K, M, N] when SPLIT_K > 1
    int M, int N, int K, float scale_out)
{
    constexpr int BM = 64, BN = 64, BK = 128;
    constexpr int STR = BK + 16; // 144 B
    constexpr int NT = 128;      // 4 warps (2x2 tiles of 32x32)
    __shared__ alignas(16) uint8_t As[2][BM * STR];
    __shared__ alignas(16) uint8_t Bs[2][BN * STR];
    __shared__ float sx_s[2][BM];

    const int cta_n = blockIdx.x * BN;
    const int cta_m = blockIdx.y * BM;
    const int sk_id = blockIdx.z;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int group_id = lane_id >> 2;
    const int tid = lane_id & 3;
    const int wm = (warp_id >> 1) * 32;
    const int wn = (warp_id & 1) * 32;
    const int k_blks = K >> 7;
    const int kb_per = (k_blks + SPLIT_K - 1) / SPLIT_K;
    const int kb_start = sk_id * kb_per;
    const int kb_end = min(k_blks, kb_start + kb_per);
    const int n_blk = cta_n >> 7;

    float d[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            d[i][j][0] = d[i][j][1] = d[i][j][2] = d[i][j][3] = 0.0f;

    if (kb_start < kb_end) {
        auto load_stage = [&](int buf, int kb) {
            const int k0 = kb << 7;
            for (int idx = threadIdx.x; idx < BM * (BK / 16); idx += NT) {
                int r = idx >> 3;
                int c16 = (idx & 7) << 4;
                int gm = cta_m + r;
                uint4 v = (gm < M) ? *reinterpret_cast<const uint4*>(Xq + (size_t)gm * K + k0 + c16)
                                   : make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(As[buf] + r * STR + c16) = v;
            }
            for (int idx = threadIdx.x; idx < BN * (BK / 16); idx += NT) {
                int r = idx >> 3;
                int c16 = (idx & 7) << 4;
                int gn = cta_n + r;
                uint4 v = (gn < N) ? *reinterpret_cast<const uint4*>(W + (size_t)gn * K + k0 + c16)
                                   : make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(Bs[buf] + r * STR + c16) = v;
            }
            if (threadIdx.x < BM) {
                int gm = cta_m + threadIdx.x;
                sx_s[buf][threadIdx.x] = (gm < M) ? Sx[(size_t)gm * k_blks + kb] : 0.0f;
            }
        };

        load_stage(0, kb_start);
        __syncthreads();

        for (int kb = kb_start; kb < kb_end; ++kb) {
            const int cur = (kb - kb_start) & 1;
            const int nxt = cur ^ 1;
            if (kb + 1 < kb_end) load_stage(nxt, kb + 1);

            const float w_scale = scale_inv[(size_t)n_blk * k_blks + kb];
            float b_acc[2][4][4];
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    b_acc[i][j][0] = b_acc[i][j][1] = b_acc[i][j][2] = b_acc[i][j][3] = 0.0f;

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int ko = ks * 32;
                uint32_t af[2][4];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int r0 = wm + mi * 16 + group_id;
                    int r1 = r0 + 8;
                    af[mi][0] = *reinterpret_cast<const uint32_t*>(As[cur] + r0 * STR + ko + tid * 4);
                    af[mi][1] = *reinterpret_cast<const uint32_t*>(As[cur] + r1 * STR + ko + tid * 4);
                    af[mi][2] = *reinterpret_cast<const uint32_t*>(As[cur] + r0 * STR + ko + tid * 4 + 16);
                    af[mi][3] = *reinterpret_cast<const uint32_t*>(As[cur] + r1 * STR + ko + tid * 4 + 16);
                }
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    int nr = wn + nj * 8 + group_id;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(Bs[cur] + nr * STR + ko + tid * 4);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(Bs[cur] + nr * STR + ko + tid * 4 + 16);
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                            : "+f"(b_acc[mi][nj][0]), "+f"(b_acc[mi][nj][1]),
                              "+f"(b_acc[mi][nj][2]), "+f"(b_acc[mi][nj][3])
                            : "r"(af[mi][0]), "r"(af[mi][1]), "r"(af[mi][2]), "r"(af[mi][3]),
                              "r"(b0), "r"(b1));
                    }
                }
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const float sc0 = sx_s[cur][wm + mi * 16 + group_id] * w_scale;
                const float sc1 = sx_s[cur][wm + mi * 16 + group_id + 8] * w_scale;
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    d[mi][nj][0] += b_acc[mi][nj][0] * sc0;
                    d[mi][nj][1] += b_acc[mi][nj][1] * sc0;
                    d[mi][nj][2] += b_acc[mi][nj][2] * sc1;
                    d[mi][nj][3] += b_acc[mi][nj][3] * sc1;
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = cta_m + wm + mi * 16 + group_id;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
            const int c0 = cta_n + wn + nj * 8 + tid * 2;
            const int c1 = c0 + 1;
            if constexpr (SPLIT_K > 1) {
                const size_t base = (size_t)sk_id * M * N;
                if (r0 < M) {
                    if (c0 < N) Y_part[base + (size_t)r0 * N + c0] = d[mi][nj][0] * scale_out;
                    if (c1 < N) Y_part[base + (size_t)r0 * N + c1] = d[mi][nj][1] * scale_out;
                }
                if (r1 < M) {
                    if (c0 < N) Y_part[base + (size_t)r1 * N + c0] = d[mi][nj][2] * scale_out;
                    if (c1 < N) Y_part[base + (size_t)r1 * N + c1] = d[mi][nj][3] * scale_out;
                }
            } else {
                if (r0 < M) {
                    if (c0 < N) Y[(size_t)r0 * N + c0] = __float2bfloat16(d[mi][nj][0] * scale_out);
                    if (c1 < N) Y[(size_t)r0 * N + c1] = __float2bfloat16(d[mi][nj][1] * scale_out);
                }
                if (r1 < M) {
                    if (c0 < N) Y[(size_t)r1 * N + c0] = __float2bfloat16(d[mi][nj][2] * scale_out);
                    if (c1 < N) Y[(size_t)r1 * N + c1] = __float2bfloat16(d[mi][nj][3] * scale_out);
                }
            }
        }
    }
}

template <int SPLIT_K>
__global__ void fp8_reduce_splitk_bf16_kernel(
    const float* __restrict__ Y_part,
    __nv_bfloat16* __restrict__ Y,
    int mn)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= mn) return;
    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < SPLIT_K; ++s) acc += Y_part[(size_t)s * mn + i];
    Y[i] = __float2bfloat16(acc);
}

} // namespace detail

// Runner-owned static slab scratch for pre-quantized FP8 TC prefill (no process-global singleton).
struct FP8PrefillScratch {
    uint8_t* xq = nullptr;
    float* sx = nullptr;
    float* splitk = nullptr;
    size_t xq_cap = 0;
    size_t sx_cap = 0;
    size_t splitk_cap = 0;
};

inline void launch_gemm_fp8_b128(
    const __nv_bfloat16* X,
    const FP8Block128Weight& W,
    __nv_bfloat16* Y,
    int M,
    cudaStream_t stream,
    float scale_out = 1.0f,
    bool use_fp8_tc = true,
    const FP8PrefillScratch* scratch = nullptr)
{
    if (M <= 8) {
        // Measured cold-L2 L4 shootout (probe_m8): swapped_tc wins ONLY on small-K wide-N
        // (mhc_up [8192x256] -0.27ms, sh_dn [2048x512] -0.03ms). For K >= 1024 or N < 2048,
        // coop_row / smem_evict achieve full 58-SM saturation without 2-barriers/128B overhead.
        if (M >= 2 && (W.N % 16 == 0) && (W.K % 128 == 0) && W.N >= 2048 && W.K <= 512 && W.K >= 256) {
            int grid = std::min((W.N + 63) / 64, L4_SM_COUNT * 4);
            detail::fp8_b128_swapped_tc_m8_kernel<<<grid, 128, 0, stream>>>(
                X, W.w, W.scale_inv, Y, M, W.N, W.K, scale_out);
        } else if (W.K == 256) {
            int blocks = (W.N + 15) / 16;
            if (M == 1) detail::fp8_b128_gemv_k256_kernel<1><<<blocks, 256, 0, stream>>>(X, W.w, W.scale_inv, Y, M, W.N, scale_out);
            else if (M <= 4) detail::fp8_b128_gemv_k256_kernel<4><<<blocks, 256, 0, stream>>>(X, W.w, W.scale_inv, Y, M, W.N, scale_out);
            else detail::fp8_b128_gemv_k256_kernel<8><<<blocks, 256, 0, stream>>>(X, W.w, W.scale_inv, Y, M, W.N, scale_out);
        } else if ((W.N <= 512 && W.K >= 2048) || (M > 1 && W.K >= 4096)) {
            int grid_n = (W.N <= 512) ? W.N : (L4_SM_COUNT * 4);
            if (M == 1) detail::fp8_b128_gemv_coop_row_kernel<1><<<grid_n, 128, 0, stream>>>(X, W.w, W.scale_inv, Y, M, W.N, W.K, scale_out);
            else if (M <= 4) detail::fp8_b128_gemv_coop_row_kernel<4><<<grid_n, 128, 0, stream>>>(X, W.w, W.scale_inv, Y, M, W.N, W.K, scale_out);
            else detail::fp8_b128_gemv_coop_row_kernel<8><<<grid_n, 128, 0, stream>>>(X, W.w, W.scale_inv, Y, M, W.N, W.K, scale_out);
        } else if (M > 1 && W.K <= 2048 && (W.K % 16 == 0)) {
            size_t smem = (size_t)M * W.K * sizeof(__nv_bfloat16);
            if (M <= 4) detail::fp8_b128_gemv_smem_evict_kernel<4><<<L4_SM_COUNT * 2, 256, smem, stream>>>(X, W.w, W.scale_inv, Y, M, W.N, W.K, scale_out);
            else detail::fp8_b128_gemv_smem_evict_kernel<8><<<L4_SM_COUNT * 2, 256, smem, stream>>>(X, W.w, W.scale_inv, Y, M, W.N, W.K, scale_out);
        } else {
            int blocks = (W.N + 7) / 8;
            if (M == 1) {
                size_t smem = (W.K <= 4096) ? ((size_t)W.K * sizeof(__nv_bfloat16)) : 0;
                detail::fp8_b128_gemv_kernel<1><<<blocks, 256, smem, stream>>>(
                    X, W.w, W.scale_inv, Y, M, W.N, W.K, scale_out);
            } else if (M <= 4) {
                detail::fp8_b128_gemv_kernel<4><<<blocks, 256, 0, stream>>>(
                    X, W.w, W.scale_inv, Y, M, W.N, W.K, scale_out);
            } else {
                detail::fp8_b128_gemv_kernel<8><<<blocks, 256, 0, stream>>>(
                    X, W.w, W.scale_inv, Y, M, W.N, W.K, scale_out);
            }
        }
    } else {
        const size_t need_xq = (size_t)M * W.K;
        const size_t need_sx = (size_t)M * (W.K >> 7);
        if (use_fp8_tc && (W.K % 128 == 0) && scratch && scratch->xq && scratch->sx &&
            need_xq <= scratch->xq_cap && need_sx <= scratch->sx_cap) {
            detail::fp8_quant_x_b128_kernel<<<dim3(W.K >> 7, M), 32, 0, stream>>>(X, scratch->xq, scratch->sx, M, W.K);
            CHECK_CUDA(cudaGetLastError());
            const int gn = (W.N + 63) / 64;
            const int gm = (M + 63) / 64;
            const size_t mn = (size_t)M * W.N;
            if (W.N <= 512 && W.K >= 8192 && scratch->splitk && (mn * 8) <= scratch->splitk_cap) {
                detail::fp8_b128_pq_mma_64x64_kernel<8><<<dim3(gn, gm, 8), 128, 0, stream>>>(
                    scratch->xq, scratch->sx, W.w, W.scale_inv, Y, scratch->splitk, M, W.N, W.K, scale_out);
                CHECK_CUDA(cudaGetLastError());
                detail::fp8_reduce_splitk_bf16_kernel<8><<<(int)((mn + 255) / 256), 256, 0, stream>>>(scratch->splitk, Y, (int)mn);
            } else if (W.N <= 512 && W.K >= 2048 && scratch->splitk && (mn * 4) <= scratch->splitk_cap) {
                detail::fp8_b128_pq_mma_64x64_kernel<4><<<dim3(gn, gm, 4), 128, 0, stream>>>(
                    scratch->xq, scratch->sx, W.w, W.scale_inv, Y, scratch->splitk, M, W.N, W.K, scale_out);
                CHECK_CUDA(cudaGetLastError());
                detail::fp8_reduce_splitk_bf16_kernel<4><<<(int)((mn + 255) / 256), 256, 0, stream>>>(scratch->splitk, Y, (int)mn);
            } else {
                detail::fp8_b128_pq_mma_64x64_kernel<1><<<dim3(gn, gm, 1), 128, 0, stream>>>(
                    scratch->xq, scratch->sx, W.w, W.scale_inv, Y, nullptr, M, W.N, W.K, scale_out);
            }
        } else if (use_fp8_tc && (W.K % 128 == 0)) {
            dim3 grid((W.N + 63) / 64, (M + 63) / 64);
            detail::fp8_b128_mma_e4m3_gemm_kernel<<<grid, 128, 0, stream>>>(
                X, W.w, W.scale_inv, Y, M, W.N, W.K, scale_out);
        } else {
            dim3 grid((W.N + 63) / 64, (M + 63) / 64);
            detail::fp8_b128_mma_gemm_kernel<<<grid, 128, 0, stream>>>(
                X, W.w, W.scale_inv, Y, M, W.N, W.K, scale_out);
        }
    }
    CHECK_CUDA(cudaGetLastError());
}

} // namespace l4
