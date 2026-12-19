// csrc/kernels/nvfp4_moe.cuh
// Exact Qwen4-35B-A3B Sparse MoE Block (256 NVFP4 routed experts, top-8 + 1 FP8 shared expert).
//   - Zero CPU-GPU sync for BOTH M=1 decode and M>1 prefill!
//   - M=1 Decode: 116-CTA (2x58 L4 SMs) persistent fused gate_up+SiLU and down+shared reduction
//     with L2::evict_first cache bypass so routed experts never pollute L2 cache.
//   - M>1 Prefill: GPU counting-sort into <=16-token expert tasks + sm_89 Tensor Core
//     mma.sync.m16n8k16.f32.bf16.bf16.f32 with exact prmt.b32 NVFP4->BF16 register unpack!
#pragma once

#include "../core/cuda_utils.cuh"
#include "../core/qwen4_weights.hpp"
#include "gemm_bf16.cuh"
#include "gemm_fp8_b128.cuh"

namespace l4 {

struct MoEExpertTask {
    int expert_id;
    int pair_offset;
    int num_tokens; // 1..16
};

namespace detail {

// Softmax over 256 router logits + deterministic top-8 selection + renormalization.
// Grid: [M], Block: 256 (1 thread per expert!).
__global__ void router_softmax_topk8_kernel(
    const float* __restrict__ logits,  // [M, 256]
    int32_t* __restrict__ topk_ids,    // [M, 8]
    float* __restrict__ topk_weights,  // [M, 8]
    bool norm_topk_prob)
{
    const int m = blockIdx.x;
    const int e = threadIdx.x; // 0..255
    const int warp_id = e >> 5;
    const int lane_id = e & 31;

    __shared__ float s_val[256];
    __shared__ float s_red[8];
    __shared__ int   s_idx[8];

    float x = logits[(size_t)m * 256 + e];

    // 1. Softmax max
    float mx = x;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
    if (lane_id == 0) s_red[warp_id] = mx;
    __syncthreads();
    if (threadIdx.x == 0) {
        float gmx = s_red[0];
        for (int w = 1; w < 8; ++w) gmx = fmaxf(gmx, s_red[w]);
        s_red[0] = gmx;
    }
    __syncthreads();
    float max_val = s_red[0];

    // 2. Softmax sum
    float ex = expf(x - max_val);
    float sm = ex;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sm += __shfl_down_sync(0xffffffffu, sm, off);
    if (lane_id == 0) s_red[warp_id] = sm;
    __syncthreads();
    if (threadIdx.x == 0) {
        float gsm = 0.0f;
        for (int w = 0; w < 8; ++w) gsm += s_red[w];
        s_red[0] = 1.0f / gsm;
    }
    __syncthreads();
    s_val[e] = ex * s_red[0];
    __syncthreads();

    // 3. Exact deterministic top-8 extraction
    float w_sum = 0.0f;
    for (int k = 0; k < 8; ++k) {
        float bv = s_val[e];
        int bi = e;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, bv, off);
            int oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane_id == 0) { s_red[warp_id] = bv; s_idx[warp_id] = bi; }
        __syncthreads();
        if (threadIdx.x == 0) {
            float gb = s_red[0]; int gi = s_idx[0];
            for (int w = 1; w < 8; ++w) {
                if (s_red[w] > gb || (s_red[w] == gb && s_idx[w] < gi)) {
                    gb = s_red[w]; gi = s_idx[w];
                }
            }
            topk_ids[(size_t)m * 8 + k] = gi;
            topk_weights[(size_t)m * 8 + k] = gb;
            w_sum += gb;
            s_val[gi] = -1.0f;
        }
        __syncthreads();
    }

    if (threadIdx.x < 8 && norm_topk_prob) {
        // Compute sum in register across thread 0..7
        float w = topk_weights[(size_t)m * 8 + threadIdx.x];
        float s = w;
        s += __shfl_xor_sync(0xFFu, s, 1);
        s += __shfl_xor_sync(0xFFu, s, 2);
        s += __shfl_xor_sync(0xFFu, s, 4);
        // Match modeling_qwen4_moe.py line 716: cast routing weights to BF16
        topk_weights[(size_t)m * 8 + threadIdx.x] = __bfloat162float(__float2bfloat16(w / s));
    }
}

// Fused SiLU(gate) * up for shared expert
__global__ void silu_mul_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = __float2bfloat16(silu_f32(__bfloat162float(gate[i])) * __bfloat162float(up[i]));
    }
}

// ============================================================================
// M=1 DECODE FAST PATH: 116-CTA (2 x 58 SMs) Persistent Fused NVFP4 MoE
// ============================================================================

// Fused gate_up + SiLU*up for M=1 (8 active experts, I=512, H=2048).
// Each warp computes ONE (slot in 0..7, i in 0..511) using BOTH gate[i] and up[512+i],
// reading X[2048] ONCE into SMEM (4 KiB)! Uses L2::evict_first to keep L2 clean!
__global__ void nvfp4_moe_gate_up_silu_m1_kernel(
    const __nv_bfloat16* __restrict__ X,     // [2048]
    const uint8_t* __restrict__ W_packed,    // [256, 1024, 1024]
    const uint8_t* __restrict__ W_scale,     // [256, 1024, 128]
    const float* __restrict__ W_scale2,      // [256, 2]
    const int32_t* __restrict__ topk_ids,    // [8]
    __nv_bfloat16* __restrict__ inter_out)   // [8, 512]
{
    constexpr int WARPS = 8;
    constexpr int I = 512;
    constexpr int H = 2048;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;

    uint64_t evict_pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(evict_pol));

    __shared__ float smem_x[H]; // 8 KiB FP32 (fast, zero BF16 conversion inside inner loop!)
    for (int k = threadIdx.x; k < H; k += blockDim.x) {
        smem_x[k] = __bfloat162float(X[k]);
    }
    __syncthreads();

    const int total_rows = 8 * I; // 4096 rows -> 512 tiles of 8 warps
    const int total_tiles = total_rows / WARPS;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int g_row = tile * WARPS + warp_id;
        const int slot = g_row / I;
        const int row_i = g_row % I;
        const int exp_id = topk_ids[slot];

        const size_t exp_w_off = (size_t)exp_id * (2 * I) * (H >> 1);
        const size_t exp_s_off = (size_t)exp_id * (2 * I) * (H >> 4);
        const uint64_t* wg_row = reinterpret_cast<const uint64_t*>(W_packed + exp_w_off + (size_t)row_i * (H >> 1));
        const uint64_t* wu_row = reinterpret_cast<const uint64_t*>(W_packed + exp_w_off + (size_t)(row_i + I) * (H >> 1));
        const uint8_t*  sg_row = W_scale + exp_s_off + (size_t)row_i * (H >> 4);
        const uint8_t*  su_row = W_scale + exp_s_off + (size_t)(row_i + I) * (H >> 4);

        float acc_g = 0.0f;
        float acc_u = 0.0f;

        // K = 2048 -> 128 blocks of 16 -> 4 iterations per 32-lane warp
        #pragma unroll
        for (int b = lane_id; b < (H >> 4); b += 32) {
            uint64_t wg64, wu64;
            uint32_t sg_u, su_u;
            asm volatile("ld.global.L2::cache_hint.u64 %0, [%1], %2;\n" : "=l"(wg64) : "l"(wg_row + b), "l"(evict_pol));
            asm volatile("ld.global.L2::cache_hint.u64 %0, [%1], %2;\n" : "=l"(wu64) : "l"(wu_row + b), "l"(evict_pol));
            asm volatile("ld.global.L2::cache_hint.u8  %0, [%1], %2;\n" : "=r"(sg_u) : "l"(sg_row + b), "l"(evict_pol));
            asm volatile("ld.global.L2::cache_hint.u8  %0, [%1], %2;\n" : "=r"(su_u) : "l"(su_row + b), "l"(evict_pol));

            const float* xb = smem_x + (b << 4);
            float sg = fp8_e4m3_to_float((uint8_t)sg_u);
            float su = fp8_e4m3_to_float((uint8_t)su_u);

            auto dot16 = [&](uint64_t w64) -> float {
                half2 h[8];
                uint32_t lo = (uint32_t)(w64 & 0xFFFFFFFFULL);
                uint32_t hi = (uint32_t)(w64 >> 32);
                unpack_fp4x4_to_half2x2(lo & 0xFFFFu, h[0], h[1]);
                unpack_fp4x4_to_half2x2(lo >> 16,     h[2], h[3]);
                unpack_fp4x4_to_half2x2(hi & 0xFFFFu, h[4], h[5]);
                unpack_fp4x4_to_half2x2(hi >> 16,     h[6], h[7]);
                float sum = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float2 f = __half22float2(h[j]);
                    sum += f.x * xb[j * 2] + f.y * xb[j * 2 + 1];
                }
                return sum;
            };

            acc_g += dot16(wg64) * sg;
            acc_u += dot16(wu64) * su;
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc_g += __shfl_down_sync(0xffffffffu, acc_g, off);
            acc_u += __shfl_down_sync(0xffffffffu, acc_u, off);
        }

        if (lane_id == 0) {
            float gv = acc_g * W_scale2[exp_id * 2 + 0];
            float uv = acc_u * W_scale2[exp_id * 2 + 1];
            inter_out[(size_t)slot * I + row_i] = __float2bfloat16(silu_f32(gv) * uv);
        }
    }
}

// Fused down_proj + top-8 weighted reduction + sigmoid(shared_gate) * shared_out for M=1!
// Zero atomics! Each warp computes ONE output row n in [0, 2048) across all 8 active experts!
__global__ void nvfp4_moe_down_reduce_m1_kernel(
    const __nv_bfloat16* __restrict__ inter,      // [8, 512]
    const uint8_t* __restrict__ W_packed,         // [256, 2048, 256]
    const uint8_t* __restrict__ W_scale,          // [256, 2048, 32]
    const float* __restrict__ W_scale2,           // [256]
    const int32_t* __restrict__ topk_ids,         // [8]
    const float* __restrict__ topk_weights,       // [8]
    const __nv_bfloat16* __restrict__ shared_out, // [2048]
    const float* __restrict__ shared_gate_logit,  // [1]
    __nv_bfloat16* __restrict__ out)              // [2048]
{
    constexpr int WARPS = 8;
    constexpr int H = 2048;
    constexpr int I = 512;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;

    uint64_t evict_pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(evict_pol));

    // Load all 8 intermediate vectors [8, 512] into 16 KiB FP32 SMEM once!
    __shared__ float smem_inter[8 * I];
    __shared__ int s_exp[8];
    __shared__ float s_rw[8];
    for (int i = threadIdx.x; i < 8 * I; i += blockDim.x) {
        smem_inter[i] = __bfloat162float(inter[i]);
    }
    if (threadIdx.x < 8) {
        int e = topk_ids[threadIdx.x];
        s_exp[threadIdx.x] = e;
        s_rw[threadIdx.x] = topk_weights[threadIdx.x] * W_scale2[e];
    }
    __syncthreads();

    const float sg = sigmoid_f32(shared_gate_logit[0]);
    const int total_tiles = H / WARPS; // 256 tiles

    // K = 512 -> 32 blocks of 16 -> EXACTLY 1 block per lane in a 32-lane warp!!
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int row = tile * WARPS + warp_id;
        float total_acc = 0.0f;

        #pragma unroll
        for (int slot = 0; slot < 8; ++slot) {
            const int exp_id = s_exp[slot];
            const size_t w_off = ((size_t)exp_id * H + row) * (I >> 1);
            const size_t s_off = ((size_t)exp_id * H + row) * (I >> 4);
            const uint64_t* w_ptr = reinterpret_cast<const uint64_t*>(W_packed + w_off);
            const uint8_t*  s_ptr = W_scale + s_off;

            uint64_t w64;
            uint32_t s_u;
            asm volatile("ld.global.L2::cache_hint.u64 %0, [%1], %2;\n" : "=l"(w64) : "l"(w_ptr + lane_id), "l"(evict_pol));
            asm volatile("ld.global.L2::cache_hint.u8  %0, [%1], %2;\n" : "=r"(s_u) : "l"(s_ptr + lane_id), "l"(evict_pol));

            half2 h[8];
            uint32_t lo = (uint32_t)(w64 & 0xFFFFFFFFULL);
            uint32_t hi = (uint32_t)(w64 >> 32);
            unpack_fp4x4_to_half2x2(lo & 0xFFFFu, h[0], h[1]);
            unpack_fp4x4_to_half2x2(lo >> 16,     h[2], h[3]);
            unpack_fp4x4_to_half2x2(hi & 0xFFFFu, h[4], h[5]);
            unpack_fp4x4_to_half2x2(hi >> 16,     h[6], h[7]);

            const float* xb = smem_inter + slot * I + (lane_id << 4);
            float blk_sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float2 f = __half22float2(h[j]);
                blk_sum += f.x * xb[j * 2] + f.y * xb[j * 2 + 1];
            }
            total_acc += blk_sum * fp8_e4m3_to_float((uint8_t)s_u) * s_rw[slot];
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            total_acc += __shfl_down_sync(0xffffffffu, total_acc, off);
        }
        if (lane_id == 0) {
            float final_v = total_acc + sg * __bfloat162float(shared_out[row]);
            out[row] = __float2bfloat16(final_v);
        }
    }
}

// ============================================================================
// M > 1 PREFILL PATH: Zero-Sync GPU Task Builder + sm_89 Tensor Core MMA MoE
// ============================================================================

// Single-CTA GPU counting sort over 256 experts (M <= 512 -> <= 4096 pairs).
// Chunks any expert with > 16 tokens into multiple <= 16-token tasks!
__global__ void build_moe_tasks_kernel(
    const int32_t* __restrict__ topk_ids,    // [M, 8]
    const float* __restrict__ topk_weights,  // [M, 8]
    MoEExpertTask* __restrict__ tasks,       // [max_tasks]
    int32_t* __restrict__ sorted_tok_ids,    // [M * 8]
    int32_t* __restrict__ sorted_pair_ids,   // [M * 8] (original m*8 + k index!)
    float* __restrict__ sorted_weights,      // [M * 8]
    int32_t* __restrict__ num_tasks_out,     // [1]
    int M)
{
    __shared__ int counts[256];
    __shared__ int cursors[256];

    const int tid = threadIdx.x; // 0..255
    counts[tid] = 0;
    __syncthreads();

    const int total_pairs = M * 8;
    for (int p = tid; p < total_pairs; p += 256) {
        atomicAdd(&counts[topk_ids[p]], 1);
    }
    __syncthreads();

    // Exclusive prefix sum + build <=16-token task descriptors on thread 0 (256 iterations = ~1 us!)
    if (tid == 0) {
        int off = 0;
        int nt = 0;
        for (int e = 0; e < 256; ++e) {
            cursors[e] = off;
            int c = counts[e];
            int rem = c;
            int cur = off;
            while (rem > 0) {
                int chunk = (rem > 16) ? 16 : rem;
                tasks[nt++] = {e, cur, chunk};
                cur += chunk;
                rem -= chunk;
            }
            off += c;
        }
        *num_tasks_out = nt;
    }
    __syncthreads();

    // Scatter pairs into expert-grouped order
    for (int p = tid; p < total_pairs; p += 256) {
        int e = topk_ids[p];
        int dst = atomicAdd(&cursors[e], 1);
        sorted_tok_ids[dst] = p >> 3;
        sorted_pair_ids[dst] = p;
        sorted_weights[dst] = topk_weights[p];
    }
}

// Tensor Core sm_89 mma.sync.m16n8k16.f32.bf16.bf16.f32 NVFP4 MoE Linear Kernel!
// Supports BOTH gate_up (DUAL_SCALE2=true, writes Y_pair[pair_offset+m, N] BF16)
// and down (DUAL_SCALE2=false, writes Y_pair[sorted_pair_id, N] BF16 weighted by sorted_weight)!
// Persistent grid over num_tasks (reads *num_tasks_ptr directly on GPU -> ZERO CPU sync!).
template <bool DUAL_SCALE2, bool APPLY_ROUTING_WEIGHT>
__global__ void nvfp4_mma_moe_prefill_kernel(
    const __nv_bfloat16* __restrict__ X,          // [M, K] (gate_up) or [M*8, K] (down, indexed by pair_offset+m)
    const uint8_t* __restrict__ W_packed,         // [256, N, K/2]
    const uint8_t* __restrict__ W_scale,          // [256, N, K/16]
    const float* __restrict__ W_scale2,           // [256, 2] or [256]
    const MoEExpertTask* __restrict__ tasks,
    const int32_t* __restrict__ num_tasks_ptr,    // [1]
    const int32_t* __restrict__ sorted_tok_ids,   // [M*8] (used when !APPLY_ROUTING_WEIGHT -> X indexed by tok_id)
    const int32_t* __restrict__ sorted_pair_ids,  // [M*8] (used when APPLY_ROUTING_WEIGHT -> output indexed by orig pair)
    const float* __restrict__ sorted_weights,     // [M*8]
    __nv_bfloat16* __restrict__ Y_out,            // [M*8, N]
    int N, int K)
{
    constexpr int N_SUB = 2; // 16 rows/warp -> 64 rows/CTA (4 warps)
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int group_id = lane_id >> 2;  // 0..7
    const int tid = lane_id & 3;        // 0..3

    const int num_tasks = *num_tasks_ptr;
    const int n_tiles = N / 64;
    const int total_tiles = num_tasks * n_tiles;

    // SMEM holds up to 16 tokens x K BF16 (max 16 * 2048 * 2B = 64 KiB for gate_up; 16 KiB for down!)
    extern __shared__ __nv_bfloat16 smem_x[];
    int cached_task = -1;

    for (int tile_idx = blockIdx.x; tile_idx < total_tiles; tile_idx += gridDim.x) {
        const int task_idx = tile_idx / n_tiles;
        const int n_tile = tile_idx % n_tiles;
        const MoEExpertTask task = tasks[task_idx];
        const int M_e = task.num_tokens; // 1..16

        if (task_idx != cached_task) {
            __syncthreads();
            const int total_b2 = (M_e * K) >> 1;
            __nv_bfloat162* smem_b2 = reinterpret_cast<__nv_bfloat162*>(smem_x);
            for (int idx = threadIdx.x; idx < total_b2; idx += blockDim.x) {
                int m = idx / (K >> 1);
                int k2 = idx % (K >> 1);
                int src_row = APPLY_ROUTING_WEIGHT ? (task.pair_offset + m)
                                                   : sorted_tok_ids[task.pair_offset + m];
                smem_b2[idx] = reinterpret_cast<const __nv_bfloat162*>(X + (size_t)src_row * K)[k2];
            }
            __syncthreads();
            cached_task = task_idx;
        }

        const int warp_n = n_tile * 64 + warp_id * 16;
        const size_t exp_w = (size_t)task.expert_id * N * (K >> 1);
        const size_t exp_s = (size_t)task.expert_id * N * (K >> 4);
        const int half_n = N >> 1;

        float d0[N_SUB] = {}, d1[N_SUB] = {}, d2[N_SUB] = {}, d3[N_SUB] = {};

        const int row0 = warp_n + group_id;
        const int row1 = warp_n + 8 + group_id;
        const uint8_t* wp0 = W_packed + exp_w + (size_t)row0 * (K >> 1);
        const uint8_t* wp1 = W_packed + exp_w + (size_t)row1 * (K >> 1);
        const uint8_t* sp0 = W_scale  + exp_s + (size_t)row0 * (K >> 4);
        const uint8_t* sp1 = W_scale  + exp_s + (size_t)row1 * (K >> 4);

        const bool m_lo = (group_id < M_e);
        const bool m_hi = (group_id + 8 < M_e);

        for (int kb = 0; kb < (K >> 4); ++kb) {
            const int k_base = kb << 4;
            uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            if (m_lo) {
                const uint32_t* xm0 = reinterpret_cast<const uint32_t*>(smem_x + group_id * K + k_base);
                a0 = xm0[tid];
                a2 = xm0[tid + 4];
            }
            if (m_hi) {
                const uint32_t* xm1 = reinterpret_cast<const uint32_t*>(smem_x + (group_id + 8) * K + k_base);
                a1 = xm1[tid];
                a3 = xm1[tid + 4];
            }

            #pragma unroll
            for (int st = 0; st < N_SUB; ++st) {
                const uint8_t* wp = (st == 0) ? wp0 : wp1;
                const uint8_t* sp = (st == 0) ? sp0 : sp1;
                uint32_t q16 = (uint32_t)wp[kb * 8 + tid] | ((uint32_t)wp[kb * 8 + tid + 4] << 8);
                __nv_bfloat162 b0_bf, b1_bf;
                unpack_fp4x4_to_bf16x2(q16, b0_bf, b1_bf);

                // Bit-exact BF16 block-16 scaling (FP4_E2M1 * FP8_E4M3 has <=6 sig bits <= 8 BF16 bits!)
                __nv_bfloat162 sh2 = __float2bfloat162_rn(fp8_e4m3_to_float(sp[kb]));
                b0_bf = __hmul2(b0_bf, sh2);
                b1_bf = __hmul2(b1_bf, sh2);

                uint32_t b0 = *reinterpret_cast<uint32_t*>(&b0_bf);
                uint32_t b1 = *reinterpret_cast<uint32_t*>(&b1_bf);

                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(d0[st]), "+f"(d1[st]), "+f"(d2[st]), "+f"(d3[st])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }

        // Write outputs
        #pragma unroll
        for (int st = 0; st < N_SUB; ++st) {
            int col0 = warp_n + st * 8 + tid * 2;
            int col1 = col0 + 1;
            float s2_0, s2_1;
            if constexpr (DUAL_SCALE2) {
                s2_0 = W_scale2[task.expert_id * 2 + (col0 >= half_n ? 1 : 0)];
                s2_1 = W_scale2[task.expert_id * 2 + (col1 >= half_n ? 1 : 0)];
            } else {
                s2_0 = s2_1 = W_scale2[task.expert_id];
            }
            if (m_lo) {
                int p_sorted = task.pair_offset + group_id;
                float rw = APPLY_ROUTING_WEIGHT ? sorted_weights[p_sorted] : 1.0f;
                int dst_row = APPLY_ROUTING_WEIGHT ? sorted_pair_ids[p_sorted] : p_sorted;
                Y_out[(size_t)dst_row * N + col0] = __float2bfloat16(d0[st] * s2_0 * rw);
                Y_out[(size_t)dst_row * N + col1] = __float2bfloat16(d1[st] * s2_1 * rw);
            }
            if (m_hi) {
                int p_sorted = task.pair_offset + group_id + 8;
                float rw = APPLY_ROUTING_WEIGHT ? sorted_weights[p_sorted] : 1.0f;
                int dst_row = APPLY_ROUTING_WEIGHT ? sorted_pair_ids[p_sorted] : p_sorted;
                Y_out[(size_t)dst_row * N + col0] = __float2bfloat16(d2[st] * s2_0 * rw);
                Y_out[(size_t)dst_row * N + col1] = __float2bfloat16(d3[st] * s2_1 * rw);
            }
        }
    }
}

// Fused SiLU(gate) * up on gate_up_out [num_pairs, 1024] -> inter [num_pairs, 512]
__global__ void moe_gate_up_act_prefill_kernel(
    const __nv_bfloat16* __restrict__ gate_up, // [num_pairs, 1024]
    __nv_bfloat16* __restrict__ inter,         // [num_pairs, 512]
    int num_pairs, int I)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_pairs * I) return;
    int p = idx / I;
    int i = idx % I;
    float g = __bfloat162float(gate_up[(size_t)p * (2 * I) + i]);
    float u = __bfloat162float(gate_up[(size_t)p * (2 * I) + I + i]);
    inter[idx] = __float2bfloat16(silu_f32(g) * u);
}

// Deterministic reduction of 8 routed expert outputs + sigmoid(shared_gate) * shared_out for M > 1
__global__ void moe_reduce_prefill_kernel(
    const __nv_bfloat16* __restrict__ pair_down,  // [M * 8, H] (indexed by original m*8 + k)
    const __nv_bfloat16* __restrict__ shared_out, // [M, H]
    const float* __restrict__ shared_gate_logit,  // [M]
    __nv_bfloat16* __restrict__ out,              // [M, H]
    int M, int H)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * H) return;
    int m = idx / H;
    int h = idx % H;
    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        sum += __bfloat162float(pair_down[((size_t)m * 8 + k) * H + h]);
    }
    float sg = sigmoid_f32(shared_gate_logit[m]);
    sum += sg * __bfloat162float(shared_out[idx]);
    out[idx] = __float2bfloat16(sum);
}

} // namespace detail

inline void init_nvfp4_moe_kernel_attrs() {
    static bool initialized = false;
    if (!initialized) {
        CHECK_CUDA(cudaFuncSetAttribute(
            detail::nvfp4_mma_moe_prefill_kernel<true, false>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
        CHECK_CUDA(cudaFuncSetAttribute(
            detail::nvfp4_mma_moe_prefill_kernel<false, true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
        initialized = true;
    }
}

// Full Sparse MoE block forward: routed (256 NVFP4 top-8) + shared (FP8 + sigmoid scalar gate).
inline void launch_moe_layer(
    const __nv_bfloat16* x,              // [M, 2048]
    const MoEWeights& w,
    __nv_bfloat16* out,                  // [M, 2048]
    // Scratch buffers
    float* scratch_router_logits,        // [M, 256]
    int32_t* scratch_topk_ids,           // [M, 8]
    float* scratch_topk_weights,         // [M, 8]
    float* scratch_shared_gate_logit,    // [M]
    __nv_bfloat16* scratch_shared_g,     // [M, 512]
    __nv_bfloat16* scratch_shared_u,     // [M, 512]
    __nv_bfloat16* scratch_shared_out,   // [M, 2048]
    __nv_bfloat16* scratch_pair_gu,      // [M * 8, 1024] (prefill only)
    __nv_bfloat16* scratch_pair_inter,   // [M * 8, 512]
    __nv_bfloat16* scratch_pair_down,    // [M * 8, 2048] (prefill only)
    MoEExpertTask* scratch_tasks,        // [M * 8]
    int32_t* scratch_sorted_toks,        // [M * 8]
    int32_t* scratch_sorted_pairs,       // [M * 8]
    float* scratch_sorted_weights,       // [M * 8]
    int32_t* scratch_num_tasks,          // [1]
    int M, bool norm_topk_prob,
    cudaStream_t stream)
{
    init_nvfp4_moe_kernel_attrs();

    // 1. Shared expert + scalar gate logit
    launch_gemm_bf16_f32out(x, w.shared_gate_w, scratch_shared_gate_logit, M, 1, 2048, stream);
    launch_gemm_fp8_b128(x, w.shared_gate, scratch_shared_g, M, stream);
    launch_gemm_fp8_b128(x, w.shared_up,   scratch_shared_u, M, stream);
    int n_sh = M * 512;
    detail::silu_mul_bf16_kernel<<<(n_sh + 255) / 256, 256, 0, stream>>>(
        scratch_shared_g, scratch_shared_u, scratch_shared_g, n_sh);
    CHECK_CUDA(cudaGetLastError());
    launch_gemm_fp8_b128(scratch_shared_g, w.shared_down, scratch_shared_out, M, stream);

    // 2. Router logits + Softmax Top-8
    launch_gemm_bf16_f32out(x, w.router_w, scratch_router_logits, M, 256, 2048, stream);
    detail::router_softmax_topk8_kernel<<<M, 256, 0, stream>>>(
        scratch_router_logits, scratch_topk_ids, scratch_topk_weights, norm_topk_prob);
    CHECK_CUDA(cudaGetLastError());

    // 3. Routed NVFP4 Experts + Fused Reduction with Shared Expert
    if (M == 1) {
        // 116-CTA (2x58 L4 SMs) persistent zero-atomic decode path!
        detail::nvfp4_moe_gate_up_silu_m1_kernel<<<L4_SM_COUNT * 2, 256, 0, stream>>>(
            x, w.experts.gate_up_w, w.experts.gate_up_s, w.experts.gate_up_s2,
            scratch_topk_ids, scratch_pair_inter);
        CHECK_CUDA(cudaGetLastError());

        detail::nvfp4_moe_down_reduce_m1_kernel<<<L4_SM_COUNT * 2, 256, 0, stream>>>(
            scratch_pair_inter, w.experts.down_w, w.experts.down_s, w.experts.down_s2,
            scratch_topk_ids, scratch_topk_weights,
            scratch_shared_out, scratch_shared_gate_logit, out);
        CHECK_CUDA(cudaGetLastError());
    } else {
        // Zero-sync GPU task sort + Tensor Core mma.sync.m16n8k16 prefill path!
        detail::build_moe_tasks_kernel<<<1, 256, 0, stream>>>(
            scratch_topk_ids, scratch_topk_weights,
            scratch_tasks, scratch_sorted_toks, scratch_sorted_pairs, scratch_sorted_weights,
            scratch_num_tasks, M);
        CHECK_CUDA(cudaGetLastError());

        // gate_up: [E, 1024, 2048], SMEM = 16 * 2048 * 2B = 64 KiB
        detail::nvfp4_mma_moe_prefill_kernel<true, false><<<L4_SM_COUNT * 2, 128, 16 * 2048 * 2, stream>>>(
            x, w.experts.gate_up_w, w.experts.gate_up_s, w.experts.gate_up_s2,
            scratch_tasks, scratch_num_tasks, scratch_sorted_toks, scratch_sorted_pairs, scratch_sorted_weights,
            scratch_pair_gu, 1024, 2048);
        CHECK_CUDA(cudaGetLastError());

        int n_act = M * 8 * 512;
        detail::moe_gate_up_act_prefill_kernel<<<(n_act + 255) / 256, 256, 0, stream>>>(
            scratch_pair_gu, scratch_pair_inter, M * 8, 512);
        CHECK_CUDA(cudaGetLastError());

        // down: [E, 2048, 512], SMEM = 16 * 512 * 2B = 16 KiB
        detail::nvfp4_mma_moe_prefill_kernel<false, true><<<L4_SM_COUNT * 2, 128, 16 * 512 * 2, stream>>>(
            scratch_pair_inter, w.experts.down_w, w.experts.down_s, w.experts.down_s2,
            scratch_tasks, scratch_num_tasks, scratch_sorted_toks, scratch_sorted_pairs, scratch_sorted_weights,
            scratch_pair_down, 2048, 512);
        CHECK_CUDA(cudaGetLastError());

        int n_out = M * 2048;
        detail::moe_reduce_prefill_kernel<<<(n_out + 255) / 256, 256, 0, stream>>>(
            scratch_pair_down, scratch_shared_out, scratch_shared_gate_logit, out, M, 2048);
        CHECK_CUDA(cudaGetLastError());
    }
}

} // namespace l4
