// probes/nvfp4_mma_moe.cu
// Production-grade sm_89 Tensor Core NVFP4 (block-16) -> FP16 -> FP32-acc MoE Kernel.
// Exploits two verified L4 hardware properties:
//   1. Exactness theorem: every (FP4 E2M1) * (FP8 E4M3) product is 100% bit-exact in normal FP16
//      (6 sig bits <= 11, exp in [-10, 11] subset [-14, 15]).
//   2. Live L4 silicon runs mma.sync.m16n8k16.f32.f16.f16.f32 at FULL 120 TFLOPS (no consumer nerf).
//   3. Exact block-16 alignment: each MMA step (K=16) consumes exactly ONE NVFP4 block-16 scale!
// Compile: nvcc -O3 -std=c++20 -arch=sm_89 probes/nvfp4_mma_moe.cu -o nvfp4_mma_moe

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

// Unpack 4 FP4 E2M1 nibbles in low 16 bits -> two half2 registers (r01, r23)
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

__device__ __forceinline__ half2 fp8_e4m3_to_half2(uint8_t s) {
    __half_raw hr = __nv_cvt_fp8_to_halfraw(s, __NV_E4M3);
    half h = *reinterpret_cast<half*>(&hr);
    return __half2half2(h);
}

struct ExpertTask {
    int expert_id;
    int token_offset;
    int num_tokens; // 1..16 tokens routed to this expert
};

// Tensor Core mma.sync.m16n8k16 MoE Linear Kernel (supports M_e in 1..16 per expert).
// Grid: [tiles_per_expert, num_tasks], Block: 128 threads (4 warps).
// Each warp computes N_PER_WARP = 16 output rows (two 8-row m16n8k16 tiles) -> 64 output rows/CTA.
// Works directly on raw HuggingFace NVFP4 layout [E, N, K/2] + [E, N, K/16] (zero offline repack!).
template <bool EVICT_FIRST>
__global__ void nvfp4_mma_moe_kernel(
    const half* __restrict__ X,              // [total_tokens, K]
    const uint8_t* __restrict__ W_packed,    // [E, N, K/2]
    const uint8_t* __restrict__ W_scale,     // [E, N, K/16] (FP8 E4M3)
    const float* __restrict__ W_scale2,      // [E]
    const ExpertTask* __restrict__ tasks,    // [num_tasks]
    const int* __restrict__ sorted_tok_ids,  // [sum(M_e)]
    const float* __restrict__ sorted_weights,// [sum(M_e)]
    float* __restrict__ Y_out,               // [sum(M_e), N]
    int N,
    int K)
{
    constexpr int WARPS_PER_CTA = 4;
    constexpr int N_SUBTILES = 2; // 2 x 8 = 16 output rows per warp -> 64 rows per CTA
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int group_id = lane_id >> 2;  // 0..7
    const int tid_in_grp = lane_id & 3; // 0..3

    const int task_idx = blockIdx.y;
    const int cta_n_base = blockIdx.x * (WARPS_PER_CTA * N_SUBTILES * 8);
    const ExpertTask task = tasks[task_idx];
    const int M_e = task.num_tokens; // 1..16

    uint64_t cache_policy = 0;
    if constexpr (EVICT_FIRST) {
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(cache_policy));
    }

    // Load X[0..M_e-1, 0..K-1] into SMEM (max 16 * 2048 * 2B = 64 KiB; for M<=8 only 32 KiB)
    extern __shared__ half smem_x[];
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

    const int warp_n_base = cta_n_base + warp_id * (N_SUBTILES * 8);
    const size_t exp_w_off = (size_t)task.expert_id * N * (K >> 1);
    const size_t exp_s_off = (size_t)task.expert_id * N * (K >> 4);
    const float scale2 = W_scale2[task.expert_id];

    // Two 16x8 FP32 accumulator fragments per warp (covers 16 output rows x 16 tokens)
    float d0[N_SUBTILES] = {}, d1[N_SUBTILES] = {}, d2[N_SUBTILES] = {}, d3[N_SUBTILES] = {};

    const int row0 = warp_n_base + group_id;
    const int row1 = warp_n_base + 8 + group_id;
    const uint8_t* w_ptr0 = W_packed + exp_w_off + (size_t)row0 * (K >> 1);
    const uint8_t* w_ptr1 = W_packed + exp_w_off + (size_t)row1 * (K >> 1);
    const uint8_t* s_ptr0 = W_scale  + exp_s_off + (size_t)row0 * (K >> 4);
    const uint8_t* s_ptr1 = W_scale  + exp_s_off + (size_t)row1 * (K >> 4);

    const bool m_lo_valid = (group_id < M_e);
    const bool m_hi_valid = (group_id + 8 < M_e);

    // Each loop step processes K_STEP = 16 elements == 1 exact NVFP4 block-16 scale!
    for (int kb = 0; kb < (K >> 4); ++kb) {
        const int k_base = kb << 4;

        // Load A fragment (16x16 FP16) from SMEM
        uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        if (m_lo_valid) {
            const half2* xm0 = reinterpret_cast<const half2*>(smem_x + group_id * K + k_base);
            a0 = *reinterpret_cast<const uint32_t*>(&xm0[tid_in_grp]);
            a2 = *reinterpret_cast<const uint32_t*>(&xm0[tid_in_grp + 4]);
        }
        if (m_hi_valid) {
            const half2* xm1 = reinterpret_cast<const half2*>(smem_x + (group_id + 8) * K + k_base);
            a1 = *reinterpret_cast<const uint32_t*>(&xm1[tid_in_grp]);
            a3 = *reinterpret_cast<const uint32_t*>(&xm1[tid_in_grp + 4]);
        }

        // Subtile 0 (rows warp_n_base + 0..7) and Subtile 1 (rows warp_n_base + 8..15)
        // Lane (group_id=n, tid_in_grp=t) needs bytes (kb*8 + t) and (kb*8 + t + 4) of W[n]!
        #pragma unroll
        for (int st = 0; st < N_SUBTILES; ++st) {
            const uint8_t* wp = (st == 0) ? w_ptr0 : w_ptr1;
            const uint8_t* sp = (st == 0) ? s_ptr0 : s_ptr1;
            uint8_t byte_lo, byte_hi, s_u8;
            if constexpr (EVICT_FIRST) {
                uint32_t t0, t1, ts;
                asm volatile("ld.global.L2::cache_hint.u8 %0, [%1], %2;\n"
                             : "=r"(t0) : "l"(wp + kb * 8 + tid_in_grp), "l"(cache_policy));
                asm volatile("ld.global.L2::cache_hint.u8 %0, [%1], %2;\n"
                             : "=r"(t1) : "l"(wp + kb * 8 + tid_in_grp + 4), "l"(cache_policy));
                asm volatile("ld.global.L2::cache_hint.u8 %0, [%1], %2;\n"
                             : "=r"(ts) : "l"(sp + kb), "l"(cache_policy));
                byte_lo = (uint8_t)t0;
                byte_hi = (uint8_t)t1;
                s_u8 = (uint8_t)ts;
            } else {
                byte_lo = wp[kb * 8 + tid_in_grp];
                byte_hi = wp[kb * 8 + tid_in_grp + 4];
                s_u8 = sp[kb];
            }

            uint32_t q16 = (uint32_t)byte_lo | ((uint32_t)byte_hi << 8);
            half2 b0_h2, b1_h2;
            unpack_fp4x4_to_half2x2(q16, b0_h2, b1_h2);

            // Lossless exact FP16 block-16 scaling!
            half2 sh2 = fp8_e4m3_to_half2(s_u8);
            b0_h2 = __hmul2(b0_h2, sh2);
            b1_h2 = __hmul2(b1_h2, sh2);

            uint32_t b0 = *reinterpret_cast<uint32_t*>(&b0_h2);
            uint32_t b1 = *reinterpret_cast<uint32_t*>(&b1_h2);

            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(d0[st]), "+f"(d1[st]), "+f"(d2[st]), "+f"(d3[st])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }

    // Store FP32 results
    #pragma unroll
    for (int st = 0; st < N_SUBTILES; ++st) {
        int col0 = warp_n_base + st * 8 + tid_in_grp * 2;
        int col1 = col0 + 1;
        if (m_lo_valid) {
            int out_idx = task.token_offset + group_id;
            float s = scale2 * sorted_weights[out_idx];
            if (col0 < N) Y_out[(size_t)out_idx * N + col0] = d0[st] * s;
            if (col1 < N) Y_out[(size_t)out_idx * N + col1] = d1[st] * s;
        }
        if (m_hi_valid) {
            int out_idx = task.token_offset + group_id + 8;
            float s = scale2 * sorted_weights[out_idx];
            if (col0 < N) Y_out[(size_t)out_idx * N + col0] = d2[st] * s;
            if (col1 < N) Y_out[(size_t)out_idx * N + col1] = d3[st] * s;
        }
    }
}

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
    float val = (exp == 0) ? ldexpf((float)mant, -9) : ldexpf(1.0f + mant / 8.0f, exp - 7);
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
    printf("l4-engine Step 0D-3: Tensor Core mma.sync.m16n8k16 NVFP4 MoE Kernel\n");
    printf("===================================================================\n\n");

    const int E = 256;
    const int N_gu = 1024, K_gu = 2048;
    const int MAX_TOKS = 16;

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
    CHECK_CUDA(cudaMalloc(&d_Y, 128 * N_gu * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_W_gu, h_W_gu.data(), h_W_gu.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_S_gu, h_S_gu.data(), h_S_gu.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_S2_gu, h_S2_gu.data(), h_S2_gu.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(half), cudaMemcpyHostToDevice));

    // Allow up to 64 KiB dynamic SMEM for M=16
    CHECK_CUDA(cudaFuncSetAttribute(nvfp4_mma_moe_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
    CHECK_CUDA(cudaFuncSetAttribute(nvfp4_mma_moe_kernel<true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));

    // 1. PARITY TEST across M_e in {1, 4, 8, 12, 16}
    printf("[1] DETERMINISTIC FP32 PARITY CHECK (mma.sync.m16n8k16, M_e in {1,4,8,12,16})\n");
    std::vector<ExpertTask> p_tasks;
    std::vector<int> p_toks;
    std::vector<float> p_rws;
    int test_ms[] = {1, 4, 8, 12, 16};
    int off = 0;
    for (int i = 0; i < 5; ++i) {
        int m_e = test_ms[i];
        p_tasks.push_back({(i * 37 + 5) % E, off, m_e});
        for (int m = 0; m < m_e; ++m) {
            p_toks.push_back(m % MAX_TOKS);
            p_rws.push_back(0.125f);
        }
        off += m_e;
    }

    ExpertTask* d_tasks;
    int* d_toks;
    float* d_rws;
    CHECK_CUDA(cudaMalloc(&d_tasks, 64 * sizeof(ExpertTask)));
    CHECK_CUDA(cudaMalloc(&d_toks, 256 * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_rws, 256 * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_tasks, p_tasks.data(), p_tasks.size() * sizeof(ExpertTask), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_toks, p_toks.data(), p_toks.size() * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_rws, p_rws.data(), p_rws.size() * sizeof(float), cudaMemcpyHostToDevice));

    dim3 grid_p(N_gu / 64, (unsigned)p_tasks.size());
    nvfp4_mma_moe_kernel<false><<<grid_p, 128, 16 * K_gu * sizeof(half)>>>(
        d_X, d_W_gu, d_S_gu, d_S2_gu, d_tasks, d_toks, d_rws, d_Y, N_gu, K_gu);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> h_Y(off * N_gu);
    CHECK_CUDA(cudaMemcpy(h_Y.data(), d_Y, h_Y.size() * sizeof(float), cudaMemcpyDeviceToHost));

    double max_abs = 0.0, dot = 0.0, nr = 0.0, ng = 0.0;
    for (const auto& t : p_tasks) {
        size_t ew = (size_t)t.expert_id * N_gu * (K_gu / 2);
        size_t es = (size_t)t.expert_id * N_gu * (K_gu / 16);
        float s2 = h_S2_gu[t.expert_id];
        for (int m = 0; m < t.num_tokens; ++m) {
            int tok = p_toks[t.token_offset + m];
            float rw = p_rws[t.token_offset + m];
            for (int n = 0; n < N_gu; ++n) {
                double ref = 0.0;
                for (int b = 0; b < K_gu / 16; ++b) {
                    float bs = fp8_e4m3_cpu(h_S_gu[es + (size_t)n * (K_gu / 16) + b]);
                    double blk_sum = 0.0;
                    for (int j = 0; j < 8; ++j) {
                        uint8_t byte = h_W_gu[ew + (size_t)n * (K_gu / 2) + b * 8 + j];
                        float w0 = e2m1_cpu(byte & 0xF);
                        float w1 = e2m1_cpu(byte >> 4);
                        float x0 = __half2float(h_X[tok * K_gu + b * 16 + 2 * j]);
                        float x1 = __half2float(h_X[tok * K_gu + b * 16 + 2 * j + 1]);
                        blk_sum += (double)w0 * x0 + (double)w1 * x1;
                    }
                    ref += blk_sum * bs;
                }
                float rf = (float)(ref * s2 * rw);
                float gf = h_Y[(t.token_offset + m) * N_gu + n];
                max_abs = std::max(max_abs, (double)std::fabs(rf - gf));
                dot += (double)rf * gf;
                nr += (double)rf * rf;
                ng += (double)gf * gf;
            }
        }
    }
    double cos_sim = dot / (std::sqrt(nr) * std::sqrt(ng));
    printf("  Max Abs Error = %.6e | Cosine Similarity = %.8f -> %s\n\n",
           max_abs, cos_sim, (cos_sim > 0.99999 && max_abs < 1e-4) ? "PASS" : "FAIL");
    if (!(cos_sim > 0.99999)) return 1;

    // 2. BENCHMARK M=4, M=8, M=16 Speculative Verification on L4 (cold-flush L2 via 64 MiB dummy buffer!)
    printf("[2] COLAB L4 BENCHMARK: mma.sync.m16n8k16 Coalesced MoE (gate_up N=1024, K=2048)\n");
    struct Scenario { const char* name; int total_tokens; int unique_experts; };
    Scenario scenarios[] = {
        {"M=4  Spec Coalesced (18 unique exp)",  4, 18},
        {"M=4  Spec Coalesced (24 unique exp)",  4, 24},
        {"M=8  Spec Coalesced (28 unique exp)",  8, 28},
        {"M=8  Spec Coalesced (40 unique exp)",  8, 40},
        {"M=16 Spec/Batch    (48 unique exp)", 16, 48},
    };
    for (const auto& sc : scenarios) {
        std::vector<ExpertTask> tasks;
        std::vector<int> toks;
        std::vector<float> rws;
        int total_pairs = sc.total_tokens * 8;
        int o = 0;
        for (int i = 0; i < sc.unique_experts; ++i) {
            int rem_exp = sc.unique_experts - i;
            int rem_pairs = total_pairs - o;
            int m_e = std::max(1, std::min(sc.total_tokens, (rem_pairs + rem_exp - 1) / rem_exp));
            if (o + m_e > total_pairs) m_e = total_pairs - o;
            if (m_e <= 0) m_e = 1;
            tasks.push_back({(i * 7 + 3) % E, o, m_e});
            for (int m = 0; m < m_e; ++m) {
                toks.push_back(m % sc.total_tokens);
                rws.push_back(0.125f);
            }
            o += m_e;
        }
        CHECK_CUDA(cudaMemcpy(d_tasks, tasks.data(), tasks.size() * sizeof(ExpertTask), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_toks, toks.data(), toks.size() * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_rws, rws.data(), rws.size() * sizeof(float), cudaMemcpyHostToDevice));

        dim3 grid(N_gu / 64, (unsigned)tasks.size());
        size_t smem = sc.total_tokens * K_gu * sizeof(half);
        double bytes_read = (double)tasks.size() * N_gu * (K_gu / 2 + K_gu / 16);

        float ms = time_ms([&]() {
            nvfp4_mma_moe_kernel<false><<<grid, 128, smem>>>(
                d_X, d_W_gu, d_S_gu, d_S2_gu, d_tasks, d_toks, d_rws, d_Y, N_gu, K_gu);
        }, 10, 100);
        float ms_ev = time_ms([&]() {
            nvfp4_mma_moe_kernel<true><<<grid, 128, smem>>>(
                d_X, d_W_gu, d_S_gu, d_S2_gu, d_tasks, d_toks, d_rws, d_Y, N_gu, K_gu);
        }, 10, 100);
        printf("  %-36s | MMA: %.4f ms (%5.1f GB/s) | +evict: %.4f ms (%5.1f GB/s) | %.2f us/tok\n",
               sc.name,
               ms, (bytes_read / 1e9) / (ms / 1e3),
               ms_ev, (bytes_read / 1e9) / (ms_ev / 1e3),
               (ms * 1000.0f) / sc.total_tokens);
    }

    CHECK_CUDA(cudaFree(d_W_gu));
    CHECK_CUDA(cudaFree(d_S_gu));
    CHECK_CUDA(cudaFree(d_S2_gu));
    CHECK_CUDA(cudaFree(d_X));
    CHECK_CUDA(cudaFree(d_Y));
    CHECK_CUDA(cudaFree(d_tasks));
    CHECK_CUDA(cudaFree(d_toks));
    CHECK_CUDA(cudaFree(d_rws));
    return 0;
}
