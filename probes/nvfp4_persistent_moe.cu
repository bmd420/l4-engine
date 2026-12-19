// probes/nvfp4_persistent_moe.cu
// Step 0D Kernel PoC #1: 58-SM Persistent Native NVFP4 (block-16) -> FP16 Coalesced MoE Kernel
// Validates exact FP32 parity against CPU reference before benchmarking on Colab L4 (sm_89).
// Compile: nvcc -O3 -std=c++20 -arch=sm_89 probes/nvfp4_persistent_moe.cu -o nvfp4_persistent_moe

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
// Exact FP4 E2M1 -> FP16 Register Unpack using sm_89 prmt.b32 (zero LUT memory)
// ============================================================================
// Unpacks 4 FP4 E2M1 nibbles in low 16 bits of q -> two half2 registers (r01, r23).
// Magnitudes 0..7 in FP16 have low byte 0x00 and high bytes:
//   0:0x00, 1:0x38, 2:0x3C, 3:0x3E  (packed: 0x3E3C3800)
//   4:0x40, 5:0x42, 6:0x44, 7:0x46  (packed: 0x46444240)
__device__ __forceinline__ void unpack_fp4x4_to_half2x2(uint32_t q16, half2& r01, half2& r23) {
    uint32_t mag = q16 & 0x7777u;
    uint32_t hi_bytes;
    asm volatile("prmt.b32 %0, %1, %2, %3;\n"
                 : "=r"(hi_bytes)
                 : "r"(0x3E3C3800u), "r"(0x46444240u), "r"(mag));

    uint32_t u01, u23;
    asm volatile("prmt.b32 %0, 0, %1, 0x5040;\n" : "=r"(u01) : "r"(hi_bytes));
    asm volatile("prmt.b32 %0, 0, %1, 0x7060;\n" : "=r"(u23) : "r"(hi_bytes));

    u01 |= ((q16 & 0x0008u) << 12) | ((q16 & 0x0080u) << 24);
    u23 |= ((q16 & 0x0800u) << 4)  | ((q16 & 0x8000u) << 16);

    r01 = *reinterpret_cast<half2*>(&u01);
    r23 = *reinterpret_cast<half2*>(&u23);
}

__device__ __forceinline__ half fp8_e4m3_to_half(uint8_t s) {
    __half_raw hr = __nv_cvt_fp8_to_halfraw(s, __NV_E4M3);
    return *reinterpret_cast<half*>(&hr);
}

// ============================================================================
// Baseline (Non-Persistent 64-CTA) vs 58-SM Persistent Coalesced NVFP4 MoE GEMM
// Computes Y[t, n] = sum_k X[t, k] * dequant(W[e, n, k]) for active (expert, tokens)
// Shape per expert: N_out x K_in (e.g. gate_up: N=1024, K=2048; down: N=2048, K=512)
// ============================================================================

struct ExpertTask {
    int expert_id;
    int token_offset; // start index in sorted token_ids
    int num_tokens;   // M_e tokens sharing this expert (1..8)
};

// Persistent 58-SM (or non-persistent grid) kernel:
// Each CTA processes tiles of `TILE_N = 16` output rows (2 warps x 8 rows/warp, or 4 warps x 4 rows/warp).
// Every warp processes 4 output rows across K (32 lanes x 16 elements/lane = 512 elements per iter!).
// Exact 16-element alignment per lane means each lane reads ONE uint64_t (16 FP4 weights) + ONE uint8_t FP8 scale!
// Zero cross-lane scale sharing, 100% coalesced 128-byte transactions, supports M=1..8 tokens per expert in registers!
template <int MAX_M, bool EVICT_FIRST>
__global__ void nvfp4_moe_linear_kernel(
    const half* __restrict__ X,              // [total_tokens, K]
    const uint8_t* __restrict__ W_packed,    // [E, N, K/2]
    const uint8_t* __restrict__ W_scale,     // [E, N, K/16] (FP8 E4M3)
    const float* __restrict__ W_scale2,      // [E] (per-expert tensor scale)
    const ExpertTask* __restrict__ tasks,    // [num_active_experts]
    const int* __restrict__ sorted_tok_ids,  // [sum(num_tokens)]
    const float* __restrict__ sorted_weights,// [sum(num_tokens)] routing weights (or 1.0)
    float* __restrict__ Y_out,               // [num_active_pairs, N]
    int num_tasks,
    int N,
    int K,
    int tiles_per_expert)
{
    constexpr int WARPS_PER_BLOCK = 8; // 256 threads/CTA, 1 row per warp -> 8 rows per tile
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;

    uint64_t cache_policy = 0;
    if constexpr (EVICT_FIRST) {
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(cache_policy));
    }

    // Shared memory holds X[0..MAX_M-1, 0..K-1] for the active expert's tokens
    // For K=2048, MAX_M=8: 8 * 2048 * 2B = 32 KiB (fits cleanly in Ada SMEM!)
    extern __shared__ half smem_x[];

    const int total_tiles = num_tasks * tiles_per_expert;
    int cached_task_idx = -1;

    for (int tile_idx = blockIdx.x; tile_idx < total_tiles; tile_idx += gridDim.x) {
        const int task_idx = tile_idx / tiles_per_expert;
        const int n_tile = tile_idx % tiles_per_expert;
        const ExpertTask task = tasks[task_idx];
        const int M_e = task.num_tokens;

        // Cooperative load of X for this expert's M_e tokens into SMEM only when task changes
        if (task_idx != cached_task_idx) {
            __syncthreads();
            const int total_h2 = (M_e * K) >> 1;
            half2* smem_h2 = reinterpret_cast<half2*>(smem_x);
            for (int idx = threadIdx.x; idx < total_h2; idx += blockDim.x) {
                int m = idx / (K >> 1);
                int k2 = idx % (K >> 1);
                int tok = sorted_tok_ids[task.token_offset + m];
                const half2* src = reinterpret_cast<const half2*>(X + (size_t)tok * K);
                smem_h2[idx] = src[k2];
            }
            __syncthreads();
            cached_task_idx = task_idx;
        }

        const int row = n_tile * WARPS_PER_BLOCK + warp_id;
        if (row >= N) continue;

        const size_t expert_w_stride = (size_t)N * (K >> 1);
        const size_t expert_s_stride = (size_t)N * (K >> 4);
        const uint64_t* w_row = reinterpret_cast<const uint64_t*>(
            W_packed + (size_t)task.expert_id * expert_w_stride + (size_t)row * (K >> 1));
        const uint8_t* s_row = W_scale + (size_t)task.expert_id * expert_s_stride + (size_t)row * (K >> 4);
        const float scale2 = W_scale2[task.expert_id];

        float acc[MAX_M];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

        const int k_blocks16 = K >> 4; // number of 16-element NVFP4 blocks along K
        for (int b = lane_id; b < k_blocks16; b += 32) {
            uint64_t w64;
            uint8_t s_u8;
            if constexpr (EVICT_FIRST) {
                uint32_t s_tmp;
                asm volatile("ld.global.L2::cache_hint.u64 %0, [%1], %2;\n"
                             : "=l"(w64) : "l"(w_row + b), "l"(cache_policy));
                asm volatile("ld.global.L2::cache_hint.u8 %0, [%1], %2;\n"
                             : "=r"(s_tmp) : "l"(s_row + b), "l"(cache_policy));
                s_u8 = (uint8_t)s_tmp;
            } else {
                w64 = w_row[b];
                s_u8 = s_row[b];
            }

            // Unpack 16 FP4 weights -> 8 half2 registers
            half2 w0, w1, w2, w3, w4, w5, w6, w7;
            uint32_t lo32 = (uint32_t)(w64 & 0xFFFFFFFFULL);
            uint32_t hi32 = (uint32_t)(w64 >> 32);
            unpack_fp4x4_to_half2x2(lo32 & 0xFFFFu, w0, w1);
            unpack_fp4x4_to_half2x2(lo32 >> 16,     w2, w3);
            unpack_fp4x4_to_half2x2(hi32 & 0xFFFFu, w4, w5);
            unpack_fp4x4_to_half2x2(hi32 >> 16,     w6, w7);

            const float blk_scale = __half2float(fp8_e4m3_to_half(s_u8));
            const int k_h2_base = b << 3; // 16 elems = 8 half2

            // Multiply-accumulate across all M_e tokens sharing this expert (reusing W in registers!)
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m >= M_e) break;
                const half2* xm = reinterpret_cast<const half2*>(smem_x + m * K) + k_h2_base;
                half2 p = __hmul2(w0, xm[0]);
                p = __hfma2(w1, xm[1], p);
                p = __hfma2(w2, xm[2], p);
                p = __hfma2(w3, xm[3], p);
                p = __hfma2(w4, xm[4], p);
                p = __hfma2(w5, xm[5], p);
                p = __hfma2(w6, xm[6], p);
                p = __hfma2(w7, xm[7], p);
                float2 pf = __half22float2(p);
                acc[m] += (pf.x + pf.y) * blk_scale;
            }
        }

        // Warp shuffle reduction across 32 lanes
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m >= M_e) break;
            float v = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, off);
            }
            if (lane_id == 0) {
                int out_idx = task.token_offset + m;
                Y_out[(size_t)out_idx * N + row] = v * scale2 * sorted_weights[out_idx];
            }
        }
    }
}

// ============================================================================
// Deterministic CPU FP32 Reference Verification + L4 Roofline Benchmark
// ============================================================================

static float e2m1_cpu(uint8_t nib) {
    static const float lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return lut[nib & 0xF];
}

static float fp8_e4m3_cpu(uint8_t s) {
    int sign = (s >> 7) & 1;
    int exp = (s >> 3) & 0xF;
    int mant = s & 0x7;
    if (exp == 15 && mant == 7) return NAN;
    float val;
    if (exp == 0) {
        val = ldexpf((float)mant, -9); // subnormal: mant * 2^-9
    } else {
        val = ldexpf(1.0f + mant / 8.0f, exp - 7);
    }
    return sign ? -val : val;
}

static float time_ms(std::function<void()> fn, int warmup, int runs) {
    for (int i = 0; i < warmup; ++i) fn();
    CHECK_CUDA(cudaDeviceSynchronize());
    cudaEvent_t st, en;
    CHECK_CUDA(cudaEventCreate(&st));
    CHECK_CUDA(cudaEventCreate(&en));
    CHECK_CUDA(cudaEventRecord(st));
    for (int i = 0; i < runs; ++i) fn();
    CHECK_CUDA(cudaEventRecord(en));
    CHECK_CUDA(cudaEventSynchronize(en));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, st, en));
    CHECK_CUDA(cudaEventDestroy(st));
    CHECK_CUDA(cudaEventDestroy(en));
    return ms / runs;
}

int main() {
    printf("===================================================================\n");
    printf("l4-engine Step 0D PoC #1: 58-SM Persistent NVFP4->FP16 MoE Kernel\n");
    printf("===================================================================\n\n");

    // Qwen4-35B-A3B exact single-layer MoE dimensions:
    // 256 routed experts, gate+up fused [N=1024, K=2048] + down [N=2048, K=512]
    const int E = 256;
    const int N_gu = 1024, K_gu = 2048;
    const int N_dn = 2048, K_dn = 512;
    const int MAX_TOKS = 8;

    // Deterministic synthetic weights (1 full Qwen4 layer: 256 experts ~ 453 MiB)
    std::vector<uint8_t> h_W_gu((size_t)E * N_gu * (K_gu / 2));
    std::vector<uint8_t> h_S_gu((size_t)E * N_gu * (K_gu / 16));
    std::vector<float>   h_S2_gu(E);
    std::vector<half>    h_X(MAX_TOKS * K_gu);

    uint64_t rng = 0xdeadbeef12345678ULL;
    auto next_u32 = [&]() {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return (uint32_t)(rng >> 32);
    };
    for (size_t i = 0; i < h_W_gu.size(); ++i) h_W_gu[i] = (uint8_t)(next_u32() & 0xFF);
    for (size_t i = 0; i < h_S_gu.size(); ++i) {
        // Valid positive FP8 E4M3 scales in [0.125, 2.0] (exp 4..8, mant 0..7)
        uint8_t exp = 4 + (next_u32() % 5);
        uint8_t mant = next_u32() & 7;
        h_S_gu[i] = (exp << 3) | mant;
    }
    for (int e = 0; e < E; ++e) h_S2_gu[e] = 0.01f + 0.0001f * e;
    for (size_t i = 0; i < h_X.size(); ++i) {
        float v = ((float)(int)(next_u32() % 2001) - 1000.0f) / 1000.0f;
        h_X[i] = __float2half(v);
    }

    uint8_t *d_W_gu, *d_S_gu;
    float *d_S2_gu, *d_Y;
    half *d_X;
    CHECK_CUDA(cudaMalloc(&d_W_gu, h_W_gu.size()));
    CHECK_CUDA(cudaMalloc(&d_S_gu, h_S_gu.size()));
    CHECK_CUDA(cudaMalloc(&d_S2_gu, h_S2_gu.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_X, h_X.size() * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&d_Y, 64 * N_gu * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_W_gu, h_W_gu.data(), h_W_gu.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_S_gu, h_S_gu.data(), h_S_gu.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_S2_gu, h_S2_gu.data(), h_S2_gu.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(half), cudaMemcpyHostToDevice));

    // 1. PARITY TEST: 8 active experts, mixed M_e in [1..4], verified against exact FP32 CPU reference
    printf("[1] DETERMINISTIC FP32 PARITY CHECK (gate_up: N=%d, K=%d)\n", N_gu, K_gu);
    std::vector<ExpertTask> p_tasks;
    std::vector<int> p_tok_ids;
    std::vector<float> p_weights;
    int offset = 0;
    for (int i = 0; i < 8; ++i) {
        int m_e = (i % 4) + 1;
        p_tasks.push_back({(i * 31) % E, offset, m_e});
        for (int m = 0; m < m_e; ++m) {
            p_tok_ids.push_back((i + m) % MAX_TOKS);
            p_weights.push_back(0.125f);
        }
        offset += m_e;
    }

    ExpertTask* d_tasks;
    int* d_tok_ids;
    float* d_rweights;
    CHECK_CUDA(cudaMalloc(&d_tasks, 64 * sizeof(ExpertTask)));
    CHECK_CUDA(cudaMalloc(&d_tok_ids, 64 * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_rweights, 64 * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_tasks, p_tasks.data(), p_tasks.size() * sizeof(ExpertTask), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_tok_ids, p_tok_ids.data(), p_tok_ids.size() * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_rweights, p_weights.data(), p_weights.size() * sizeof(float), cudaMemcpyHostToDevice));

    int tiles_per_exp = (N_gu + 7) / 8;
    size_t smem_bytes = 8 * K_gu * sizeof(half);
    nvfp4_moe_linear_kernel<8, false><<<58 * 2, 256, smem_bytes>>>(
        d_X, d_W_gu, d_S_gu, d_S2_gu, d_tasks, d_tok_ids, d_rweights, d_Y,
        (int)p_tasks.size(), N_gu, K_gu, tiles_per_exp);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> h_Y(offset * N_gu);
    CHECK_CUDA(cudaMemcpy(h_Y.data(), d_Y, h_Y.size() * sizeof(float), cudaMemcpyDeviceToHost));

    double max_abs = 0.0, dot = 0.0, n_ref = 0.0, n_gpu = 0.0;
    for (const auto& t : p_tasks) {
        size_t e_w = (size_t)t.expert_id * N_gu * (K_gu / 2);
        size_t e_s = (size_t)t.expert_id * N_gu * (K_gu / 16);
        float s2 = h_S2_gu[t.expert_id];
        for (int m = 0; m < t.num_tokens; ++m) {
            int tok = p_tok_ids[t.token_offset + m];
            float rw = p_weights[t.token_offset + m];
            for (int n = 0; n < N_gu; ++n) {
                double ref = 0.0;
                for (int b = 0; b < K_gu / 16; ++b) {
                    float bs = fp8_e4m3_cpu(h_S_gu[e_s + (size_t)n * (K_gu / 16) + b]);
                    double blk_sum = 0.0;
                    for (int j = 0; j < 8; ++j) {
                        uint8_t byte = h_W_gu[e_w + (size_t)n * (K_gu / 2) + b * 8 + j];
                        float w0 = e2m1_cpu(byte & 0xF);
                        float w1 = e2m1_cpu(byte >> 4);
                        float x0 = __half2float(h_X[tok * K_gu + b * 16 + 2 * j]);
                        float x1 = __half2float(h_X[tok * K_gu + b * 16 + 2 * j + 1]);
                        blk_sum += (double)w0 * x0 + (double)w1 * x1;
                    }
                    ref += blk_sum * bs;
                }
                float ref_f = (float)(ref * s2 * rw);
                float gpu_f = h_Y[(t.token_offset + m) * N_gu + n];
                max_abs = std::max(max_abs, (double)std::fabs(ref_f - gpu_f));
                dot += (double)ref_f * gpu_f;
                n_ref += (double)ref_f * ref_f;
                n_gpu += (double)gpu_f * gpu_f;
            }
        }
    }
    double cos_sim = dot / (std::sqrt(n_ref) * std::sqrt(n_gpu));
    printf("  Max Abs Error = %.6e | Cosine Similarity = %.8f -> %s\n\n",
           max_abs, cos_sim, (cos_sim > 0.99999 && max_abs < 1e-2) ? "PASS" : "FAIL");
    if (!(cos_sim > 0.99999 && max_abs < 1e-2)) return 1;

    // 2. BENCHMARK: M=1 decode (8 unique experts) vs Speculative Coalesced M=4 (18 unique experts) & M=8 (28 unique experts)
    // Also compare non-persistent grid (num_tasks * tiles_per_exp) vs 58-SM / 116-CTA persistent + evict_first!
    printf("[2] COLAB L4 BENCHMARK: gate_up_proj [N=1024, K=2048] (1.18 MiB / expert)\n");
    struct Scenario { const char* name; int total_tokens; int unique_experts; };
    Scenario scenarios[] = {
        {"M=1 Decode (8 unique experts)",       1,  8},
        {"M=4 Spec Coalesced (18 unique exp)",  4, 18},
        {"M=4 Spec Coalesced (24 unique exp)",  4, 24},
        {"M=8 Spec Coalesced (28 unique exp)",  8, 28},
        {"M=8 Spec Coalesced (40 unique exp)",  8, 40},
    };

    for (const auto& sc : scenarios) {
        std::vector<ExpertTask> tasks;
        std::vector<int> toks;
        std::vector<float> rws;
        int total_pairs = sc.total_tokens * 8;
        int off = 0;
        for (int i = 0; i < sc.unique_experts; ++i) {
            int rem_exp = sc.unique_experts - i;
            int rem_pairs = total_pairs - off;
            int m_e = std::max(1, std::min(sc.total_tokens, (rem_pairs + rem_exp - 1) / rem_exp));
            if (off + m_e > total_pairs) m_e = total_pairs - off;
            if (m_e <= 0) m_e = 1;
            tasks.push_back({(i * 7 + 3) % E, off, m_e});
            for (int m = 0; m < m_e; ++m) {
                toks.push_back(m % sc.total_tokens);
                rws.push_back(0.125f);
            }
            off += m_e;
        }
        CHECK_CUDA(cudaMemcpy(d_tasks, tasks.data(), tasks.size() * sizeof(ExpertTask), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_tok_ids, toks.data(), toks.size() * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_rweights, rws.data(), rws.size() * sizeof(float), cudaMemcpyHostToDevice));

        int total_tiles = (int)tasks.size() * tiles_per_exp;
        double bytes_read = (double)tasks.size() * N_gu * (K_gu / 2 + K_gu / 16);

        float ms_nonp = time_ms([&]() {
            if (sc.total_tokens == 1)
                nvfp4_moe_linear_kernel<1, false><<<total_tiles, 256, smem_bytes>>>(
                    d_X, d_W_gu, d_S_gu, d_S2_gu, d_tasks, d_tok_ids, d_rweights, d_Y,
                    (int)tasks.size(), N_gu, K_gu, tiles_per_exp);
            else if (sc.total_tokens == 4)
                nvfp4_moe_linear_kernel<4, false><<<total_tiles, 256, smem_bytes>>>(
                    d_X, d_W_gu, d_S_gu, d_S2_gu, d_tasks, d_tok_ids, d_rweights, d_Y,
                    (int)tasks.size(), N_gu, K_gu, tiles_per_exp);
            else
                nvfp4_moe_linear_kernel<8, false><<<total_tiles, 256, smem_bytes>>>(
                    d_X, d_W_gu, d_S_gu, d_S2_gu, d_tasks, d_tok_ids, d_rweights, d_Y,
                    (int)tasks.size(), N_gu, K_gu, tiles_per_exp);
        }, 10, 100);

        float ms_p116 = time_ms([&]() {
            if (sc.total_tokens == 1)
                nvfp4_moe_linear_kernel<1, false><<<116, 256, smem_bytes>>>(
                    d_X, d_W_gu, d_S_gu, d_S2_gu, d_tasks, d_tok_ids, d_rweights, d_Y,
                    (int)tasks.size(), N_gu, K_gu, tiles_per_exp);
            else if (sc.total_tokens == 4)
                nvfp4_moe_linear_kernel<4, false><<<116, 256, smem_bytes>>>(
                    d_X, d_W_gu, d_S_gu, d_S2_gu, d_tasks, d_tok_ids, d_rweights, d_Y,
                    (int)tasks.size(), N_gu, K_gu, tiles_per_exp);
            else
                nvfp4_moe_linear_kernel<8, false><<<116, 256, smem_bytes>>>(
                    d_X, d_W_gu, d_S_gu, d_S2_gu, d_tasks, d_tok_ids, d_rweights, d_Y,
                    (int)tasks.size(), N_gu, K_gu, tiles_per_exp);
        }, 10, 100);

        float ms_p116_ev = time_ms([&]() {
            if (sc.total_tokens == 1)
                nvfp4_moe_linear_kernel<1, true><<<116, 256, smem_bytes>>>(
                    d_X, d_W_gu, d_S_gu, d_S2_gu, d_tasks, d_tok_ids, d_rweights, d_Y,
                    (int)tasks.size(), N_gu, K_gu, tiles_per_exp);
            else if (sc.total_tokens == 4)
                nvfp4_moe_linear_kernel<4, true><<<116, 256, smem_bytes>>>(
                    d_X, d_W_gu, d_S_gu, d_S2_gu, d_tasks, d_tok_ids, d_rweights, d_Y,
                    (int)tasks.size(), N_gu, K_gu, tiles_per_exp);
            else
                nvfp4_moe_linear_kernel<8, true><<<116, 256, smem_bytes>>>(
                    d_X, d_W_gu, d_S_gu, d_S2_gu, d_tasks, d_tok_ids, d_rweights, d_Y,
                    (int)tasks.size(), N_gu, K_gu, tiles_per_exp);
        }, 10, 100);

        printf("  %-36s | NonP: %.4f ms (%5.1f GB/s) | 116-CTA: %.4f ms (%5.1f GB/s) | +evict: %.4f ms (%5.1f GB/s) | %.2f us/tok\n",
               sc.name,
               ms_nonp, (bytes_read / 1e9) / (ms_nonp / 1e3),
               ms_p116, (bytes_read / 1e9) / (ms_p116 / 1e3),
               ms_p116_ev, (bytes_read / 1e9) / (ms_p116_ev / 1e3),
               (ms_p116 * 1000.0f) / sc.total_tokens);
    }

    CHECK_CUDA(cudaFree(d_W_gu));
    CHECK_CUDA(cudaFree(d_S_gu));
    CHECK_CUDA(cudaFree(d_S2_gu));
    CHECK_CUDA(cudaFree(d_X));
    CHECK_CUDA(cudaFree(d_Y));
    CHECK_CUDA(cudaFree(d_tasks));
    CHECK_CUDA(cudaFree(d_tok_ids));
    CHECK_CUDA(cudaFree(d_rweights));
    return 0;
}
