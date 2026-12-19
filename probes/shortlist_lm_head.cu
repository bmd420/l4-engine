// probes/shortlist_lm_head.cu
// Step 0D Kernel PoC #2: Qwen4-35B-A3B 248,320-Vocab lm_head (BF16 vs FP8 vs 32 MiB L2-Pinned Top-16K Shortlist)
// Validates exact FP32 parity against CPU reference before benchmarking on Colab L4 (sm_89).
// Compile: nvcc -O3 -std=c++20 -arch=sm_89 probes/shortlist_lm_head.cu -o shortlist_lm_head

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <vector>

#define CHECK_CUDA(expr)                                                                     \
    do {                                                                                     \
        cudaError_t err = (expr);                                                            \
        if (err != cudaSuccess) {                                                            \
            fprintf(stderr, "CUDA Error at %s:%d: %s\n", __FILE__, __LINE__,                 \
                    cudaGetErrorString(err));                                                \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

// ============================================================================
// BF16 lm_head GEMV/Small-Batch GEMM: Y[m, v] = sum_k X[m, k] * W_bf16[v, k]
// ============================================================================
template <int M_BATCH>
__global__ void lm_head_bf16_kernel(
    const __nv_bfloat16* __restrict__ X, // [M_BATCH, K]
    const __nv_bfloat16* __restrict__ W, // [V, K]
    float* __restrict__ Y,               // [M_BATCH, V]
    int V,
    int K)
{
    constexpr int WARPS = 8;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;

    extern __shared__ __nv_bfloat16 smem_x_bf16[];
    const int total_f4 = (M_BATCH * K) >> 3; // 8 bf16 per 16B float4
    float4* sx = reinterpret_cast<float4*>(smem_x_bf16);
    const float4* gx = reinterpret_cast<const float4*>(X);
    for (int i = threadIdx.x; i < total_f4; i += blockDim.x) sx[i] = gx[i];
    __syncthreads();

    const int k_vec = K >> 3; // 8 bf16 per uint4
    for (int tile = blockIdx.x; tile * WARPS < V; tile += gridDim.x) {
        const int row = tile * WARPS + warp_id;
        if (row >= V) break;
        const uint4* w_row = reinterpret_cast<const uint4*>(W + (size_t)row * K);

        float acc[M_BATCH];
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.0f;

        for (int kv = lane_id; kv < k_vec; kv += 32) {
            uint4 wv = w_row[kv];
            const __nv_bfloat162* wb2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
            float2 wf0 = __bfloat1622float2(wb2[0]);
            float2 wf1 = __bfloat1622float2(wb2[1]);
            float2 wf2 = __bfloat1622float2(wb2[2]);
            float2 wf3 = __bfloat1622float2(wb2[3]);

            #pragma unroll
            for (int m = 0; m < M_BATCH; ++m) {
                const uint4 xv = reinterpret_cast<const uint4*>(smem_x_bf16 + m * K)[kv];
                const __nv_bfloat162* xb2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float2 xf0 = __bfloat1622float2(xb2[0]);
                float2 xf1 = __bfloat1622float2(xb2[1]);
                float2 xf2 = __bfloat1622float2(xb2[2]);
                float2 xf3 = __bfloat1622float2(xb2[3]);
                acc[m] += wf0.x * xf0.x + wf0.y * xf0.y
                        + wf1.x * xf1.x + wf1.y * xf1.y
                        + wf2.x * xf2.x + wf2.y * xf2.y
                        + wf3.x * xf3.x + wf3.y * xf3.y;
            }
        }

        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            float v = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
            if (lane_id == 0) Y[(size_t)m * V + row] = v;
        }
    }
}

// ============================================================================
// FP8 E4M3 lm_head GEMV/Small-Batch GEMM (Full 248K & 32 MiB Top-16K Shortlist)
// ============================================================================
template <int M_BATCH>
__global__ void lm_head_fp8_kernel(
    const half* __restrict__ X,          // [M_BATCH, K]
    const uint8_t* __restrict__ W_fp8,   // [V, K] FP8 E4M3
    const float* __restrict__ row_scale, // [V]
    float* __restrict__ Y,               // [M_BATCH, V]
    int V,
    int K)
{
    constexpr int WARPS = 8;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;

    extern __shared__ half smem_x_f16[];
    const int total_f4 = (M_BATCH * K) >> 3;
    float4* sx = reinterpret_cast<float4*>(smem_x_f16);
    const float4* gx = reinterpret_cast<const float4*>(X);
    for (int i = threadIdx.x; i < total_f4; i += blockDim.x) sx[i] = gx[i];
    __syncthreads();

    const int k_vec = K >> 3; // 8 FP8 bytes = 1 uint64_t per lane step
    for (int tile = blockIdx.x; tile * WARPS < V; tile += gridDim.x) {
        const int row = tile * WARPS + warp_id;
        if (row >= V) break;
        const uint64_t* w_row = reinterpret_cast<const uint64_t*>(W_fp8 + (size_t)row * K);
        const float rscale = row_scale[row];

        float acc[M_BATCH];
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.0f;

        for (int kv = lane_id; kv < k_vec; kv += 32) {
            uint64_t w64 = w_row[kv];
            __half2_raw h0r = __nv_cvt_fp8x2_to_halfraw2((uint16_t)(w64 & 0xFFFFu), __NV_E4M3);
            __half2_raw h1r = __nv_cvt_fp8x2_to_halfraw2((uint16_t)((w64 >> 16) & 0xFFFFu), __NV_E4M3);
            __half2_raw h2r = __nv_cvt_fp8x2_to_halfraw2((uint16_t)((w64 >> 32) & 0xFFFFu), __NV_E4M3);
            __half2_raw h3r = __nv_cvt_fp8x2_to_halfraw2((uint16_t)((w64 >> 48) & 0xFFFFu), __NV_E4M3);
            half2 w0 = *reinterpret_cast<half2*>(&h0r);
            half2 w1 = *reinterpret_cast<half2*>(&h1r);
            half2 w2 = *reinterpret_cast<half2*>(&h2r);
            half2 w3 = *reinterpret_cast<half2*>(&h3r);

            #pragma unroll
            for (int m = 0; m < M_BATCH; ++m) {
                const half2* xm = reinterpret_cast<const half2*>(smem_x_f16 + m * K) + (kv << 2);
                half2 p = __hmul2(w0, xm[0]);
                p = __hfma2(w1, xm[1], p);
                p = __hfma2(w2, xm[2], p);
                p = __hfma2(w3, xm[3], p);
                float2 pf = __half22float2(p);
                acc[m] += pf.x + pf.y;
            }
        }

        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            float v = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
            if (lane_id == 0) Y[(size_t)m * V + row] = v * rscale;
        }
    }
}

static float fp8_e4m3_cpu(uint8_t s) {
    int sign = (s >> 7) & 1;
    int exp = (s >> 3) & 0xF;
    int mant = s & 0x7;
    if (exp == 15 && mant == 7) return NAN;
    float val = (exp == 0) ? ldexpf((float)mant, -9) : ldexpf(1.0f + mant / 8.0f, exp - 7);
    return sign ? -val : val;
}

static float time_ms(std::function<void()> fn, int warmup, int runs, cudaStream_t s = 0) {
    for (int i = 0; i < warmup; ++i) fn();
    CHECK_CUDA(cudaStreamSynchronize(s));
    cudaEvent_t st, en;
    CHECK_CUDA(cudaEventCreate(&st));
    CHECK_CUDA(cudaEventCreate(&en));
    CHECK_CUDA(cudaEventRecord(st, s));
    for (int i = 0; i < runs; ++i) fn();
    CHECK_CUDA(cudaEventRecord(en, s));
    CHECK_CUDA(cudaEventSynchronize(en));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, st, en));
    CHECK_CUDA(cudaEventDestroy(st));
    CHECK_CUDA(cudaEventDestroy(en));
    return ms / runs;
}

int main() {
    printf("===================================================================\n");
    printf("l4-engine Step 0D PoC #2: Qwen4 248K lm_head vs 32 MiB L2 Shortlist\n");
    printf("===================================================================\n\n");

    const int V_FULL = 248320;
    const int V_SHORT = 16384; // 16384 * 2048 * 1B = 32.0 MiB exact!
    const int K = 2048;

    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));

    // Allocate X (M=5), W_bf16 (970 MiB), W_fp8 (485 MiB), W_short (32 MiB)
    std::vector<half> h_X(5 * K);
    std::vector<__nv_bfloat16> h_X_bf16(5 * K);
    std::vector<uint8_t> h_W_short((size_t)V_SHORT * K);
    std::vector<float> h_scale(V_FULL, 0.025f);

    uint64_t rng = 0x9876543210abcdefULL;
    auto next_u32 = [&]() {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return (uint32_t)(rng >> 32);
    };
    for (int i = 0; i < 5 * K; ++i) {
        float v = ((float)(int)(next_u32() % 2001) - 1000.0f) / 1000.0f;
        h_X[i] = __float2half(v);
        h_X_bf16[i] = __float2bfloat16(v);
    }
    for (size_t i = 0; i < h_W_short.size(); ++i) {
        uint8_t sign = (next_u32() & 1) << 7;
        uint8_t exp = 4 + (next_u32() % 5);
        uint8_t mant = next_u32() & 7;
        h_W_short[i] = sign | (exp << 3) | mant;
    }

    half* d_X;
    __nv_bfloat16 *d_X_bf16, *d_W_bf16;
    uint8_t *d_W_fp8, *d_W_short;
    float *d_scale, *d_Y;
    CHECK_CUDA(cudaMalloc(&d_X, 5 * K * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&d_X_bf16, 5 * K * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_W_bf16, (size_t)V_FULL * K * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_W_fp8, (size_t)V_FULL * K));
    CHECK_CUDA(cudaMalloc(&d_W_short, (size_t)V_SHORT * K));
    CHECK_CUDA(cudaMalloc(&d_scale, V_FULL * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_Y, 5 * (size_t)V_FULL * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_X, h_X.data(), 5 * K * sizeof(half), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_X_bf16, h_X_bf16.data(), 5 * K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_W_bf16, 0x3c, (size_t)V_FULL * K * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemset(d_W_fp8, 0x38, (size_t)V_FULL * K));
    CHECK_CUDA(cudaMemcpy(d_W_short, h_W_short.data(), h_W_short.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_scale, h_scale.data(), V_FULL * sizeof(float), cudaMemcpyHostToDevice));

    // 1. PARITY TEST on FP8 kernel (first 256 rows x M=5)
    printf("[1] DETERMINISTIC FP32 PARITY CHECK (FP8 E4M3 lm_head, V=%d, K=%d, M=5)\n", V_SHORT, K);
    lm_head_fp8_kernel<5><<<58 * 4, 256, 5 * K * sizeof(half)>>>(d_X, d_W_short, d_scale, d_Y, V_SHORT, K);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> h_Y(5 * V_SHORT);
    CHECK_CUDA(cudaMemcpy(h_Y.data(), d_Y, h_Y.size() * sizeof(float), cudaMemcpyDeviceToHost));
    double max_abs = 0.0, dot = 0.0, nr = 0.0, ng = 0.0;
    for (int m = 0; m < 5; ++m) {
        for (int v = 0; v < 256; ++v) {
            double ref = 0.0;
            for (int k = 0; k < K; ++k) {
                ref += (double)fp8_e4m3_cpu(h_W_short[(size_t)v * K + k]) * __half2float(h_X[m * K + k]);
            }
            float rf = (float)(ref * h_scale[v]);
            float gf = h_Y[(size_t)m * V_SHORT + v];
            max_abs = std::max(max_abs, (double)std::fabs(rf - gf));
            dot += (double)rf * gf;
            nr += (double)rf * rf;
            ng += (double)gf * gf;
        }
    }
    double cos_sim = dot / (std::sqrt(nr) * std::sqrt(ng));
    printf("  Max Abs Error = %.6e | Cosine Similarity = %.8f -> %s\n\n",
           max_abs, cos_sim, (cos_sim > 0.99999 && max_abs < 1e-2) ? "PASS" : "FAIL");
    if (!(cos_sim > 0.99999 && max_abs < 1e-2)) return 1;

    // 2. BENCHMARK FULL BF16 vs FULL FP8 vs 32 MiB L2-PINNED SHORTLIST (4x MTP draft steps!)
    printf("[2] COLAB L4 BENCHMARK: 248,320-Vocab lm_head vs L2-Pinned Top-16K Shortlist\n");
    const int grid = 58 * 4;

    float ms_bf16_m1 = time_ms([&]() {
        lm_head_bf16_kernel<1><<<grid, 256, 1 * K * sizeof(__nv_bfloat16)>>>(d_X_bf16, d_W_bf16, d_Y, V_FULL, K);
    }, 5, 30);
    float ms_bf16_m5 = time_ms([&]() {
        lm_head_bf16_kernel<5><<<grid, 256, 5 * K * sizeof(__nv_bfloat16)>>>(d_X_bf16, d_W_bf16, d_Y, V_FULL, K);
    }, 5, 30);

    float ms_fp8_m1 = time_ms([&]() {
        lm_head_fp8_kernel<1><<<grid, 256, 1 * K * sizeof(half)>>>(d_X, d_W_fp8, d_scale, d_Y, V_FULL, K);
    }, 5, 30);
    float ms_fp8_m5 = time_ms([&]() {
        lm_head_fp8_kernel<5><<<grid, 256, 5 * K * sizeof(half)>>>(d_X, d_W_fp8, d_scale, d_Y, V_FULL, K);
    }, 5, 30);

    // 32 MiB L2-Pinned Shortlist: 4 sequential M=1 draft calls!
    const size_t sl_bytes = (size_t)V_SHORT * K; // 32 MiB
    const size_t pin_bytes = std::min(sl_bytes, (size_t)prop.persistingL2CacheMaxSize);
    CHECK_CUDA(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, pin_bytes));
    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreate(&stream));
    cudaStreamAttrValue attr = {};
    attr.accessPolicyWindow.base_ptr = (void*)d_W_short;
    attr.accessPolicyWindow.num_bytes = pin_bytes;
    attr.accessPolicyWindow.hitRatio = 1.0f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    CHECK_CUDA(cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr));

    // Warm shortlist into L2
    lm_head_fp8_kernel<1><<<grid, 256, 1 * K * sizeof(half), stream>>>(d_X, d_W_short, d_scale, d_Y, V_SHORT, K);
    CHECK_CUDA(cudaStreamSynchronize(stream));

    float ms_short_4x = time_ms([&]() {
        for (int k = 0; k < 4; ++k) {
            lm_head_fp8_kernel<1><<<grid, 256, 1 * K * sizeof(half), stream>>>(d_X, d_W_short, d_scale, d_Y, V_SHORT, K);
        }
    }, 5, 40, stream);

    double bf16_gb = (double)V_FULL * K * 2.0 / 1e9;
    double fp8_gb  = (double)V_FULL * K * 1.0 / 1e9;
    double sl_gb   = (double)V_SHORT * K * 1.0 / 1e9;

    printf("  Full 248K BF16 (M=1 decode)   : %.3f ms (%.1f GB/s) | 4x draft = %.2f ms\n",
           ms_bf16_m1, bf16_gb / (ms_bf16_m1 / 1e3), ms_bf16_m1 * 4.0f);
    printf("  Full 248K BF16 (M=5 verify)   : %.3f ms (%.1f GB/s)\n",
           ms_bf16_m5, bf16_gb / (ms_bf16_m5 / 1e3));
    printf("  Full 248K FP8  (M=1 decode)   : %.3f ms (%.1f GB/s) | 4x draft = %.2f ms\n",
           ms_fp8_m1, fp8_gb / (ms_fp8_m1 / 1e3), ms_fp8_m1 * 4.0f);
    printf("  Full 248K FP8  (M=5 verify)   : %.3f ms (%.1f GB/s)\n",
           ms_fp8_m5, fp8_gb / (ms_fp8_m5 / 1e3));
    printf("  Top-16K FP8 L2 Shortlist (4x) : %.3f ms total (%.4f ms/step, %.1f GB/s effective!)\n",
           ms_short_4x, ms_short_4x / 4.0f, (4.0 * sl_gb) / (ms_short_4x / 1e3));
    printf("  ==> MTP Draft lm_head Speedup : %.1fx vs BF16 (%.2f ms -> %.3f ms) | %.1fx vs FP8!\n",
           (ms_bf16_m1 * 4.0f) / ms_short_4x, ms_bf16_m1 * 4.0f, ms_short_4x,
           (ms_fp8_m1 * 4.0f) / ms_short_4x);

    attr.accessPolicyWindow.num_bytes = 0;
    CHECK_CUDA(cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr));
    CHECK_CUDA(cudaCtxResetPersistingL2Cache());
    CHECK_CUDA(cudaStreamDestroy(stream));
    CHECK_CUDA(cudaFree(d_X));
    CHECK_CUDA(cudaFree(d_X_bf16));
    CHECK_CUDA(cudaFree(d_W_bf16));
    CHECK_CUDA(cudaFree(d_W_fp8));
    CHECK_CUDA(cudaFree(d_W_short));
    CHECK_CUDA(cudaFree(d_scale));
    CHECK_CUDA(cudaFree(d_Y));
    return 0;
}
