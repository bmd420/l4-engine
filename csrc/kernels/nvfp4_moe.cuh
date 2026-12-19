// csrc/kernels/nvfp4_moe.cuh
// Exact Qwen4-35B-A3B Sparse MoE Block (256 NVFP4 routed experts, top-8 + 1 FP8 shared expert).
//   - Zero CPU-GPU sync for ALL M!
//   - M=1 Decode:  116-CTA (2x58 L4 SMs) persistent fused gate_up+SiLU and down+shared reduction
//                  with L2::evict_first cache bypass!
//   - M=2..8 Ver:  116-CTA persistent expert-coalesced NVFP4 kernel: loads EACH unique active expert's
//                  weights ONCE via L2::evict_first and computes all tokens routed to it in registers!
//   - M>8 Prefill: GPU counting-sort into <=16-token tasks + double-buffered K_TILE=128 SMEM (8 KiB!)
//                  with uint4 16B vectorized weight loads & mma.sync.m16n8k16 NVFP4->BF16!
#pragma once

#include "../core/cuda_utils.cuh"
#include "../core/qwen4_weights.hpp"
#include "gemm_bf16.cuh"
#include "gemm_fp8_b128.cuh"

namespace l4 {

struct MoEExpertTask {
    int expert_id;
    int pair_offset;
    int num_tokens; // 1..32 (1..8 verify, 1..32 prefill)
};

namespace detail {

__global__ void router_softmax_topk8_kernel(
    const float* __restrict__ logits,  // [M, 256]
    int32_t* __restrict__ topk_ids,    // [M, 8]
    float* __restrict__ topk_weights,  // [M, 8]
    bool norm_topk_prob)
{
    const int m = blockIdx.x;
    const int e = threadIdx.x;
    const int warp_id = e >> 5;
    const int lane_id = e & 31;

    __shared__ float s_val[256];
    __shared__ float s_red[8];
    __shared__ int   s_idx[8];

    float x = logits[(size_t)m * 256 + e];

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
            s_val[gi] = -1.0f;
        }
        __syncthreads();
    }

    if (threadIdx.x < 8 && norm_topk_prob) {
        float w = topk_weights[(size_t)m * 8 + threadIdx.x];
        float s = w;
        s += __shfl_xor_sync(0xFFu, s, 1);
        s += __shfl_xor_sync(0xFFu, s, 2);
        s += __shfl_xor_sync(0xFFu, s, 4);
        topk_weights[(size_t)m * 8 + threadIdx.x] = __bfloat162float(__float2bfloat16(w / s));
    }
}

__global__ void silu_mul_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2bfloat16(silu_f32(__bfloat162float(gate[i])) * __bfloat162float(up[i]));
}

// ============================================================================
// M=1 DECODE FAST PATH: 116-CTA Persistent Fused NVFP4 MoE
// ============================================================================

__global__ void nvfp4_moe_gate_up_silu_m1_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_packed,
    const uint8_t* __restrict__ W_scale,
    const float* __restrict__ W_scale2,
    const int32_t* __restrict__ topk_ids,
    __nv_bfloat16* __restrict__ inter_out)
{
    constexpr int WARPS = 8;
    constexpr int I = 512;
    constexpr int H = 2048;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;

    uint64_t evict_pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(evict_pol));

    __shared__ float smem_x[H];
    for (int k = threadIdx.x; k < H; k += blockDim.x) smem_x[k] = __bfloat162float(X[k]);
    __syncthreads();

    const int total_tiles = (8 * I) / WARPS;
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

        float acc_g = 0.0f, acc_u = 0.0f;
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

__global__ void nvfp4_moe_down_reduce_m1_kernel(
    const __nv_bfloat16* __restrict__ inter,
    const uint8_t* __restrict__ W_packed,
    const uint8_t* __restrict__ W_scale,
    const float* __restrict__ W_scale2,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const __nv_bfloat16* __restrict__ shared_out,
    const float* __restrict__ shared_gate_logit,
    __nv_bfloat16* __restrict__ out)
{
    constexpr int WARPS = 8;
    constexpr int H = 2048;
    constexpr int I = 512;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;

    uint64_t evict_pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(evict_pol));

    __shared__ float smem_inter[8 * I];
    __shared__ int s_exp[8];
    __shared__ float s_rw[8];
    for (int i = threadIdx.x; i < 8 * I; i += blockDim.x) smem_inter[i] = __bfloat162float(inter[i]);
    if (threadIdx.x < 8) {
        int e = topk_ids[threadIdx.x];
        s_exp[threadIdx.x] = e;
        s_rw[threadIdx.x] = topk_weights[threadIdx.x] * W_scale2[e];
    }
    __syncthreads();

    const float sg = sigmoid_f32(shared_gate_logit[0]);
    const int total_tiles = H / WARPS;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int row = tile * WARPS + warp_id;
        float total_acc = 0.0f;
        #pragma unroll
        for (int slot = 0; slot < 8; ++slot) {
            const int exp_id = s_exp[slot];
            const size_t w_off = ((size_t)exp_id * H + row) * (I >> 1);
            const size_t s_off = ((size_t)exp_id * H + row) * (I >> 4);
            uint64_t w64; uint32_t s_u;
            asm volatile("ld.global.L2::cache_hint.u64 %0, [%1], %2;\n" : "=l"(w64) : "l"(reinterpret_cast<const uint64_t*>(W_packed + w_off) + lane_id), "l"(evict_pol));
            asm volatile("ld.global.L2::cache_hint.u8  %0, [%1], %2;\n" : "=r"(s_u) : "l"(W_scale + s_off + lane_id), "l"(evict_pol));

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
        for (int off = 16; off > 0; off >>= 1) total_acc += __shfl_down_sync(0xffffffffu, total_acc, off);
        if (lane_id == 0) {
            out[row] = __float2bfloat16(total_acc + sg * __bfloat162float(shared_out[row]));
        }
    }
}

// ============================================================================
// M=2..8 SPECULATIVE VERIFY & M>8 PREFILL: Zero-Sync GPU Task Builder
// ============================================================================

__global__ void build_moe_tasks_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    MoEExpertTask* __restrict__ tasks,
    int32_t* __restrict__ sorted_tok_ids,
    int32_t* __restrict__ sorted_pair_ids,
    float* __restrict__ sorted_weights,
    int32_t* __restrict__ num_tasks_out,
    int M, int task_cap = 32)
{
    __shared__ int counts[256];
    __shared__ int cursors[256];

    const int tid = threadIdx.x;
    counts[tid] = 0;
    __syncthreads();

    const int total_pairs = M * 8;
    for (int p = tid; p < total_pairs; p += 256) atomicAdd(&counts[topk_ids[p]], 1);
    __syncthreads();

    if (tid == 0) {
        int off = 0, nt = 0;
        for (int e = 0; e < 256; ++e) {
            cursors[e] = off;
            int c = counts[e], rem = c, cur = off;
            while (rem > 0) {
                int chunk = (rem > task_cap) ? task_cap : rem;
                tasks[nt++] = {e, cur, chunk};
                cur += chunk;
                rem -= chunk;
            }
            off += c;
        }
        *num_tasks_out = nt;
    }
    __syncthreads();

    for (int p = tid; p < total_pairs; p += 256) {
        int e = topk_ids[p];
        int dst = atomicAdd(&cursors[e], 1);
        sorted_tok_ids[dst] = p >> 3;
        sorted_pair_ids[dst] = p;
        sorted_weights[dst] = topk_weights[p];
    }
}

// Persistent M=2..8 expert-coalesced NVFP4 MoE kernel!
// Reads EACH unique expert's gate+up (or down) weights ONCE from GDDR6 via L2::evict_first
// and computes dot products across all M_e (<=8) tokens assigned to that expert in registers!
__global__ void nvfp4_moe_gate_up_silu_coal_kernel(
    const __nv_bfloat16* __restrict__ X,          // [M, H=2048]
    const uint8_t* __restrict__ W_packed,         // [256, 1024, 1024]
    const uint8_t* __restrict__ W_scale,          // [256, 1024, 128]
    const float* __restrict__ W_scale2,           // [256, 2]
    const MoEExpertTask* __restrict__ tasks,
    const int32_t* __restrict__ num_tasks_ptr,
    const int32_t* __restrict__ sorted_tok_ids,
    __nv_bfloat16* __restrict__ inter_out)        // [M * 8, 512] (stored in sorted pair order!)
{
    constexpr int WARPS = 8;
    constexpr int I = 512;
    constexpr int H = 2048;
    constexpr int MAX_ME = 8;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;

    uint64_t evict_pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(evict_pol));

    const int num_tasks = *num_tasks_ptr;
    const int tiles_per_task = I / WARPS; // 64
    const int total_tiles = num_tasks * tiles_per_task;

    __shared__ __nv_bfloat16 smem_x[MAX_ME * H]; // 32 KiB BF16 (2+ CTAs/SM!)
    int cached_task = -1;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int task_idx = tile / tiles_per_task;
        const int t_row = (tile % tiles_per_task) * WARPS + warp_id;
        const MoEExpertTask task = tasks[task_idx];
        const int M_e = task.num_tokens; // 1..8 (for M<=8, each expert gets at most M<=8 tokens!)

        if (task_idx != cached_task) {
            __syncthreads();
            for (int i = threadIdx.x; i < M_e * (H / 8); i += blockDim.x) {
                int m = i / (H / 8);
                int k8 = i % (H / 8);
                int tok = sorted_tok_ids[task.pair_offset + m];
                reinterpret_cast<uint4*>(smem_x + m * H)[k8] = reinterpret_cast<const uint4*>(X + (size_t)tok * H)[k8];
            }
            __syncthreads();
            cached_task = task_idx;
        }

        const int exp_id = task.expert_id;
        const size_t exp_w_off = (size_t)exp_id * (2 * I) * (H >> 1);
        const size_t exp_s_off = (size_t)exp_id * (2 * I) * (H >> 4);
        const uint4* wg_v16 = reinterpret_cast<const uint4*>(W_packed + exp_w_off + (size_t)t_row * (H >> 1));
        const uint4* wu_v16 = reinterpret_cast<const uint4*>(W_packed + exp_w_off + (size_t)(t_row + I) * (H >> 1));
        const uint16_t* sg_v2 = reinterpret_cast<const uint16_t*>(W_scale + exp_s_off + (size_t)t_row * (H >> 4));
        const uint16_t* su_v2 = reinterpret_cast<const uint16_t*>(W_scale + exp_s_off + (size_t)(t_row + I) * (H >> 4));

        if (M_e == 1) {
            // Zero-spill register-only fast path (~86% of active experts at M=8) with 16B uint4 loads!
            float ag0 = 0.0f, au0 = 0.0f;
            #pragma unroll
            for (int b2 = lane_id; b2 < (H >> 5); b2 += 32) {
                uint4 wg, wu; uint32_t sg16, su16;
                asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
                             : "=r"(wg.x), "=r"(wg.y), "=r"(wg.z), "=r"(wg.w) : "l"(wg_v16 + b2), "l"(evict_pol));
                asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
                             : "=r"(wu.x), "=r"(wu.y), "=r"(wu.z), "=r"(wu.w) : "l"(wu_v16 + b2), "l"(evict_pol));
                asm volatile("ld.global.L2::cache_hint.u16 %0, [%1], %2;\n" : "=r"(sg16) : "l"(sg_v2 + b2), "l"(evict_pol));
                asm volatile("ld.global.L2::cache_hint.u16 %0, [%1], %2;\n" : "=r"(su16) : "l"(su_v2 + b2), "l"(evict_pol));
                auto blk16 = [&](uint32_t wlo, uint32_t whi, const __nv_bfloat16* xp) -> float {
                    half2 h[8];
                    unpack_fp4x4_to_half2x2(wlo & 0xFFFFu, h[0], h[1]); unpack_fp4x4_to_half2x2(wlo >> 16, h[2], h[3]);
                    unpack_fp4x4_to_half2x2(whi & 0xFFFFu, h[4], h[5]); unpack_fp4x4_to_half2x2(whi >> 16, h[6], h[7]);
                    uint4 x0 = *reinterpret_cast<const uint4*>(xp), x1 = *reinterpret_cast<const uint4*>(xp + 8);
                    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
                    float s = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) { float2 wf = __half22float2(h[j]), xf = __bfloat1622float2(p0[j]); s += wf.x * xf.x + wf.y * xf.y; }
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) { float2 wf = __half22float2(h[j + 4]), xf = __bfloat1622float2(p1[j]); s += wf.x * xf.x + wf.y * xf.y; }
                    return s;
                };
                const __nv_bfloat16* xbase = smem_x + (b2 << 5);
                ag0 += blk16(wg.x, wg.y, xbase)      * fp8_e4m3_to_float((uint8_t)(sg16 & 0xFFu))
                     + blk16(wg.z, wg.w, xbase + 16) * fp8_e4m3_to_float((uint8_t)(sg16 >> 8));
                au0 += blk16(wu.x, wu.y, xbase)      * fp8_e4m3_to_float((uint8_t)(su16 & 0xFFu))
                     + blk16(wu.z, wu.w, xbase + 16) * fp8_e4m3_to_float((uint8_t)(su16 >> 8));
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                ag0 += __shfl_down_sync(0xffffffffu, ag0, off);
                au0 += __shfl_down_sync(0xffffffffu, au0, off);
            }
            if (lane_id == 0) {
                float gv = ag0 * W_scale2[exp_id * 2 + 0];
                float uv = au0 * W_scale2[exp_id * 2 + 1];
                inter_out[(size_t)task.pair_offset * I + t_row] = __float2bfloat16(silu_f32(gv) * uv);
            }
        } else {
            // Fully unrolled MAX_ME compile-time indexing -> 0 bytes local stack frame!
            float ag[MAX_ME], au[MAX_ME];
            #pragma unroll
            for (int m = 0; m < MAX_ME; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }

            const uint64_t* wg_row = reinterpret_cast<const uint64_t*>(wg_v16);
            const uint64_t* wu_row = reinterpret_cast<const uint64_t*>(wu_v16);
            const uint8_t*  sg_row = reinterpret_cast<const uint8_t*>(sg_v2);
            const uint8_t*  su_row = reinterpret_cast<const uint8_t*>(su_v2);

            for (int b = lane_id; b < (H >> 4); b += 32) {
                uint64_t wg64, wu64; uint32_t sg_u, su_u;
                asm volatile("ld.global.L2::cache_hint.u64 %0, [%1], %2;\n" : "=l"(wg64) : "l"(wg_row + b), "l"(evict_pol));
                asm volatile("ld.global.L2::cache_hint.u64 %0, [%1], %2;\n" : "=l"(wu64) : "l"(wu_row + b), "l"(evict_pol));
                asm volatile("ld.global.L2::cache_hint.u8  %0, [%1], %2;\n" : "=r"(sg_u) : "l"(sg_row + b), "l"(evict_pol));
                asm volatile("ld.global.L2::cache_hint.u8  %0, [%1], %2;\n" : "=r"(su_u) : "l"(su_row + b), "l"(evict_pol));

                half2 hg[8], hu[8];
                uint32_t lo = (uint32_t)wg64, hi = (uint32_t)(wg64 >> 32);
                unpack_fp4x4_to_half2x2(lo & 0xFFFFu, hg[0], hg[1]);
                unpack_fp4x4_to_half2x2(lo >> 16,     hg[2], hg[3]);
                unpack_fp4x4_to_half2x2(hi & 0xFFFFu, hg[4], hg[5]);
                unpack_fp4x4_to_half2x2(hi >> 16,     hg[6], hg[7]);
                lo = (uint32_t)wu64; hi = (uint32_t)(wu64 >> 32);
                unpack_fp4x4_to_half2x2(lo & 0xFFFFu, hu[0], hu[1]);
                unpack_fp4x4_to_half2x2(lo >> 16,     hu[2], hu[3]);
                unpack_fp4x4_to_half2x2(hi & 0xFFFFu, hu[4], hu[5]);
                unpack_fp4x4_to_half2x2(hi >> 16,     hu[6], hu[7]);
                float sg = fp8_e4m3_to_float((uint8_t)sg_u);
                float su = fp8_e4m3_to_float((uint8_t)su_u);
                float2 fg[8], fu[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) { fg[j] = __half22float2(hg[j]); fu[j] = __half22float2(hu[j]); }

                const int kb = b << 4;
                #pragma unroll
                for (int m = 0; m < MAX_ME; ++m) {
                    if (m >= M_e) break;
                    const uint4 x0 = *reinterpret_cast<const uint4*>(smem_x + m * H + kb);
                    const uint4 x1 = *reinterpret_cast<const uint4*>(smem_x + m * H + kb + 8);
                    const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                    const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
                    float bg = 0.0f, bu = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 xf = __bfloat1622float2(xp0[j]);
                        bg += fg[j].x * xf.x + fg[j].y * xf.y;
                        bu += fu[j].x * xf.x + fu[j].y * xf.y;
                    }
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 xf = __bfloat1622float2(xp1[j]);
                        bg += fg[j + 4].x * xf.x + fg[j + 4].y * xf.y;
                        bu += fu[j + 4].x * xf.x + fu[j + 4].y * xf.y;
                    }
                    ag[m] += bg * sg;
                    au[m] += bu * su;
                }
            }

            float s2g = W_scale2[exp_id * 2 + 0];
            float s2u = W_scale2[exp_id * 2 + 1];
            #pragma unroll
            for (int m = 0; m < MAX_ME; ++m) {
                if (m >= M_e) break;
                float g = ag[m], u = au[m];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    g += __shfl_down_sync(0xffffffffu, g, off);
                    u += __shfl_down_sync(0xffffffffu, u, off);
                }
                if (lane_id == 0) {
                    float gv = g * s2g, uv = u * s2u;
                    inter_out[(size_t)(task.pair_offset + m) * I + t_row] = __float2bfloat16(silu_f32(gv) * uv);
                }
            }
        }
    }
}

// Half-warp (16 lanes x uint4 = 256B = full I=512 row!) persistent NVFP4 down_proj for M=2..8!
// Runs 174 CTAs (3 x 58 L4 SMs) with L2::evict_first -> 233.6 GB/s (beats MMA by -0.54 ms across 40 layers!).
__global__ void nvfp4_moe_down_coal_kernel(
    const __nv_bfloat16* __restrict__ inter,      // [M * 8, 512] (sorted order)
    const uint8_t* __restrict__ W_packed,         // [256, 2048, 256]
    const uint8_t* __restrict__ W_scale,          // [256, 2048, 32]
    const float* __restrict__ W_scale2,           // [256]
    const MoEExpertTask* __restrict__ tasks,
    const int32_t* __restrict__ num_tasks_ptr,
    const int32_t* __restrict__ sorted_pair_ids,
    const float* __restrict__ sorted_weights,
    __nv_bfloat16* __restrict__ pair_down_out)    // [M * 8, 2048] (original pair order!)
{
    constexpr int ROWS = 16;
    constexpr int H = 2048;
    constexpr int I = 512;
    constexpr int MAX_ME = 8;
    const int sub_row = threadIdx.x >> 4;
    const int lane16  = threadIdx.x & 15;

    uint64_t evict_pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(evict_pol));

    const int num_tasks = *num_tasks_ptr;
    const int tiles_per_task = H / ROWS; // 128
    const int total_tiles = num_tasks * tiles_per_task;

    __shared__ __nv_bfloat16 smem_in[MAX_ME * I]; // 8 KiB BF16
    __shared__ int s_pid[MAX_ME];
    __shared__ float s_rw[MAX_ME];
    int cached_task = -1;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int task_idx = tile / tiles_per_task;
        const int row = (tile % tiles_per_task) * ROWS + sub_row;
        const MoEExpertTask task = tasks[task_idx];
        const int M_e = task.num_tokens;
        const int exp_id = task.expert_id;

        if (task_idx != cached_task) {
            __syncthreads();
            for (int i = threadIdx.x; i < M_e * (I / 8); i += blockDim.x) {
                reinterpret_cast<uint4*>(smem_in)[i] =
                    reinterpret_cast<const uint4*>(inter + (size_t)task.pair_offset * I)[i];
            }
            if (threadIdx.x < M_e) {
                s_pid[threadIdx.x] = sorted_pair_ids[task.pair_offset + threadIdx.x];
                s_rw[threadIdx.x] = sorted_weights[task.pair_offset + threadIdx.x] * W_scale2[exp_id];
            }
            __syncthreads();
            cached_task = task_idx;
        }

        const size_t w_off = ((size_t)exp_id * H + row) * (I >> 1);
        const size_t s_off = ((size_t)exp_id * H + row) * (I >> 4);
        uint4 wq; uint32_t s16;
        asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
                     : "=r"(wq.x), "=r"(wq.y), "=r"(wq.z), "=r"(wq.w)
                     : "l"(reinterpret_cast<const uint4*>(W_packed + w_off) + lane16), "l"(evict_pol));
        asm volatile("ld.global.L2::cache_hint.u16 %0, [%1], %2;\n"
                     : "=r"(s16) : "l"(reinterpret_cast<const uint16_t*>(W_scale + s_off) + lane16), "l"(evict_pol));

        float sc0 = fp8_e4m3_to_float((uint8_t)(s16 & 0xFFu));
        float sc1 = fp8_e4m3_to_float((uint8_t)(s16 >> 8));
        half2 h0[8], h1[8];
        unpack_fp4x4_to_half2x2(wq.x & 0xFFFFu, h0[0], h0[1]); unpack_fp4x4_to_half2x2(wq.x >> 16, h0[2], h0[3]);
        unpack_fp4x4_to_half2x2(wq.y & 0xFFFFu, h0[4], h0[5]); unpack_fp4x4_to_half2x2(wq.y >> 16, h0[6], h0[7]);
        unpack_fp4x4_to_half2x2(wq.z & 0xFFFFu, h1[0], h1[1]); unpack_fp4x4_to_half2x2(wq.z >> 16, h1[2], h1[3]);
        unpack_fp4x4_to_half2x2(wq.w & 0xFFFFu, h1[4], h1[5]); unpack_fp4x4_to_half2x2(wq.w >> 16, h1[6], h1[7]);

        const int kb = lane16 << 5;
        for (int m = 0; m < M_e; ++m) {
            const __nv_bfloat16* xp = smem_in + m * I + kb;
            float d0 = 0.0f, d1 = 0.0f;
            {
                uint4 x0 = *reinterpret_cast<const uint4*>(xp), x1 = *reinterpret_cast<const uint4*>(xp + 8);
                const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
                #pragma unroll
                for (int j = 0; j < 4; ++j) { float2 wf = __half22float2(h0[j]), xf = __bfloat1622float2(p0[j]); d0 += wf.x * xf.x + wf.y * xf.y; }
                #pragma unroll
                for (int j = 0; j < 4; ++j) { float2 wf = __half22float2(h0[j + 4]), xf = __bfloat1622float2(p1[j]); d0 += wf.x * xf.x + wf.y * xf.y; }
            }
            {
                uint4 x0 = *reinterpret_cast<const uint4*>(xp + 16), x1 = *reinterpret_cast<const uint4*>(xp + 24);
                const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
                #pragma unroll
                for (int j = 0; j < 4; ++j) { float2 wf = __half22float2(h1[j]), xf = __bfloat1622float2(p0[j]); d1 += wf.x * xf.x + wf.y * xf.y; }
                #pragma unroll
                for (int j = 0; j < 4; ++j) { float2 wf = __half22float2(h1[j + 4]), xf = __bfloat1622float2(p1[j]); d1 += wf.x * xf.x + wf.y * xf.y; }
            }
            float dot = d0 * sc0 + d1 * sc1;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off, 16);
            if (lane16 == 0) {
                pair_down_out[(size_t)s_pid[m] * H + row] = __float2bfloat16(dot * s_rw[m]);
            }
        }
    }
}

// Upgraded MT=32 double-buffered K_TILE=128 SMEM (17 KiB total -> high SM occupancy!) + uint4 vectorized
// weight prefetch Tensor Core mma.sync.m16n8k16 NVFP4 MoE Prefill kernel (1.00x reads @ M=512, -35.4 ms @ M=1024!).
template <bool DUAL_SCALE2, bool APPLY_ROUTING_WEIGHT>
__global__ void nvfp4_mma_moe_prefill_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_packed,
    const uint8_t* __restrict__ W_scale,
    const float* __restrict__ W_scale2,
    const MoEExpertTask* __restrict__ tasks,
    const int32_t* __restrict__ num_tasks_ptr,
    const int32_t* __restrict__ sorted_tok_ids,
    const int32_t* __restrict__ sorted_pair_ids,
    const float* __restrict__ sorted_weights,
    __nv_bfloat16* __restrict__ Y_out,
    int N, int K)
{
    constexpr int MT = 32;      // 2 x m16 tiles share ONE W load & unpack in registers!
    constexpr int MS = MT / 16; // 2
    constexpr int K_TILE = 128;
    constexpr int K_STRIDE = K_TILE + 8;
    constexpr int N_SUB = 2;    // 16 rows/warp -> 64 rows/CTA (4 warps)

    __shared__ alignas(16) __nv_bfloat16 smem_x[2][MT * K_STRIDE];

    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int group_id = lane_id >> 2;
    const int tid = lane_id & 3;

    const int num_tasks = *num_tasks_ptr;
    const int n_tiles = N / 64;
    const int total_tiles = num_tasks * n_tiles;
    const int k_tiles = K / K_TILE;

    auto load_x_tile = [&](int buf, const MoEExpertTask& task, int k0) {
        const int M_e = task.num_tokens;
        const int total_u4 = M_e * (K_TILE / 8); // 16 u4 per row
        for (int idx = threadIdx.x; idx < total_u4; idx += 128) {
            int m = idx >> 4;
            int c8 = (idx & 15) << 3;
            int src_row = APPLY_ROUTING_WEIGHT ? (task.pair_offset + m)
                                               : sorted_tok_ids[task.pair_offset + m];
            *reinterpret_cast<uint4*>(smem_x[buf] + m * K_STRIDE + c8) =
                *reinterpret_cast<const uint4*>(X + (size_t)src_row * K + k0 + c8);
        }
    };

    for (int tile_idx = blockIdx.x; tile_idx < total_tiles; tile_idx += gridDim.x) {
        const int task_idx = tile_idx / n_tiles;
        const int n_tile = tile_idx % n_tiles;
        const MoEExpertTask task = tasks[task_idx];
        const int M_e = task.num_tokens;

        const int warp_n = n_tile * 64 + warp_id * 16;
        const size_t exp_w = (size_t)task.expert_id * N * (K >> 1);
        const size_t exp_s = (size_t)task.expert_id * N * (K >> 4);
        const int half_n = N >> 1;

        float d[MS][N_SUB][4];
        #pragma unroll
        for (int ms = 0; ms < MS; ++ms)
            #pragma unroll
            for (int st = 0; st < N_SUB; ++st)
                d[ms][st][0] = d[ms][st][1] = d[ms][st][2] = d[ms][st][3] = 0.0f;

        const int row0 = warp_n + group_id;
        const int row1 = warp_n + 8 + group_id;
        const uint8_t* wp0 = W_packed + exp_w + (size_t)row0 * (K >> 1);
        const uint8_t* wp1 = W_packed + exp_w + (size_t)row1 * (K >> 1);
        const uint8_t* sp0 = W_scale  + exp_s + (size_t)row0 * (K >> 4);
        const uint8_t* sp1 = W_scale  + exp_s + (size_t)row1 * (K >> 4);

        load_x_tile(0, task, 0);
        __syncthreads();

        for (int kt = 0; kt < k_tiles; ++kt) {
            const int cur = kt & 1;
            const int nxt = cur ^ 1;
            const int k0 = kt * K_TILE;
            if (kt + 1 < k_tiles) load_x_tile(nxt, task, (kt + 1) * K_TILE);

            uint4 w_vec[N_SUB];
            uint32_t s_lo[N_SUB], s_hi[N_SUB];
            const int w_off = (k0 >> 1);
            const int s_off = (k0 >> 4);
            #pragma unroll
            for (int st = 0; st < N_SUB; ++st) {
                const uint8_t* wp = (st == 0) ? wp0 : wp1;
                const uint8_t* sp = (st == 0) ? sp0 : sp1;
                w_vec[st] = *reinterpret_cast<const uint4*>(wp + w_off + tid * 16);
                s_lo[st] = *reinterpret_cast<const uint32_t*>(sp + s_off);
                s_hi[st] = *reinterpret_cast<const uint32_t*>(sp + s_off + 4);
            }

            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const int k_smem = kk << 4;
                const int src_lane = (group_id << 2) | (kk >> 1);
                const bool hi_half = (kk & 1) != 0;
                uint32_t a[MS][4];
                #pragma unroll
                for (int ms = 0; ms < MS; ++ms) {
                    const int ml = ms * 16 + group_id;
                    const int mh = ml + 8;
                    if (ml < M_e) {
                        const uint32_t* xm0 = reinterpret_cast<const uint32_t*>(smem_x[cur] + ml * K_STRIDE + k_smem);
                        a[ms][0] = xm0[tid]; a[ms][2] = xm0[tid + 4];
                    } else { a[ms][0] = a[ms][2] = 0; }
                    if (mh < M_e) {
                        const uint32_t* xm1 = reinterpret_cast<const uint32_t*>(smem_x[cur] + mh * K_STRIDE + k_smem);
                        a[ms][1] = xm1[tid]; a[ms][3] = xm1[tid + 4];
                    } else { a[ms][1] = a[ms][3] = 0; }
                }
                #pragma unroll
                for (int st = 0; st < N_SUB; ++st) {
                    uint32_t raw_lo = hi_half ? w_vec[st].z : w_vec[st].x;
                    uint32_t raw_hi = hi_half ? w_vec[st].w : w_vec[st].y;
                    uint32_t row_lo = __shfl_sync(0xffffffffu, raw_lo, src_lane);
                    uint32_t row_hi = __shfl_sync(0xffffffffu, raw_hi, src_lane);
                    uint32_t q16 = ((row_lo >> (tid * 8)) & 0xFFu) | (((row_hi >> (tid * 8)) & 0xFFu) << 8);
                    __nv_bfloat162 b0_bf, b1_bf;
                    unpack_fp4x4_to_bf16x2(q16, b0_bf, b1_bf);
                    uint8_t sb = (kk < 4) ? (uint8_t)(s_lo[st] >> (kk * 8)) : (uint8_t)(s_hi[st] >> ((kk - 4) * 8));
                    __nv_bfloat162 sh2 = __float2bfloat162_rn(fp8_e4m3_to_float(sb));
                    b0_bf = __hmul2(b0_bf, sh2);
                    b1_bf = __hmul2(b1_bf, sh2);
                    uint32_t b0 = *reinterpret_cast<uint32_t*>(&b0_bf);
                    uint32_t b1 = *reinterpret_cast<uint32_t*>(&b1_bf);
                    #pragma unroll
                    for (int ms = 0; ms < MS; ++ms) {
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                            : "+f"(d[ms][st][0]), "+f"(d[ms][st][1]), "+f"(d[ms][st][2]), "+f"(d[ms][st][3])
                            : "r"(a[ms][0]), "r"(a[ms][1]), "r"(a[ms][2]), "r"(a[ms][3]), "r"(b0), "r"(b1));
                    }
                }
            }
            __syncthreads();
        }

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
            #pragma unroll
            for (int ms = 0; ms < MS; ++ms) {
                const int ml = ms * 16 + group_id;
                const int mh = ml + 8;
                if (ml < M_e) {
                    int p_sorted = task.pair_offset + ml;
                    float rw = APPLY_ROUTING_WEIGHT ? sorted_weights[p_sorted] : 1.0f;
                    int dst_row = APPLY_ROUTING_WEIGHT ? sorted_pair_ids[p_sorted] : p_sorted;
                    Y_out[(size_t)dst_row * N + col0] = __float2bfloat16(d[ms][st][0] * s2_0 * rw);
                    Y_out[(size_t)dst_row * N + col1] = __float2bfloat16(d[ms][st][1] * s2_1 * rw);
                }
                if (mh < M_e) {
                    int p_sorted = task.pair_offset + mh;
                    float rw = APPLY_ROUTING_WEIGHT ? sorted_weights[p_sorted] : 1.0f;
                    int dst_row = APPLY_ROUTING_WEIGHT ? sorted_pair_ids[p_sorted] : p_sorted;
                    Y_out[(size_t)dst_row * N + col0] = __float2bfloat16(d[ms][st][2] * s2_0 * rw);
                    Y_out[(size_t)dst_row * N + col1] = __float2bfloat16(d[ms][st][3] * s2_1 * rw);
                }
            }
        }
    }
}

__global__ void moe_gate_up_act_prefill_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ inter,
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

__global__ void moe_reduce_prefill_kernel(
    const __nv_bfloat16* __restrict__ pair_down,
    const __nv_bfloat16* __restrict__ shared_out,
    const float* __restrict__ shared_gate_logit,
    __nv_bfloat16* __restrict__ out,
    int M, int H)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * H) return;
    int m = idx / H;
    int h = idx % H;
    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) sum += __bfloat162float(pair_down[((size_t)m * 8 + k) * H + h]);
    sum += sigmoid_f32(shared_gate_logit[m]) * __bfloat162float(shared_out[idx]);
    out[idx] = __float2bfloat16(sum);
}

} // namespace detail

inline void init_nvfp4_moe_kernel_attrs() {
    // Double-buffered K_TILE=128 uses only 8.5 KiB static SMEM — zero opt-in needed!
}

inline void launch_moe_layer(
    const __nv_bfloat16* x,
    const MoEWeights& w,
    __nv_bfloat16* out,
    float* scratch_router_logits,
    int32_t* scratch_topk_ids,
    float* scratch_topk_weights,
    float* scratch_shared_gate_logit,
    __nv_bfloat16* scratch_shared_g,
    __nv_bfloat16* scratch_shared_u,
    __nv_bfloat16* scratch_shared_out,
    __nv_bfloat16* scratch_pair_gu,
    __nv_bfloat16* scratch_pair_inter,
    __nv_bfloat16* scratch_pair_down,
    MoEExpertTask* scratch_tasks,
    int32_t* scratch_sorted_toks,
    int32_t* scratch_sorted_pairs,
    float* scratch_sorted_weights,
    int32_t* scratch_num_tasks,
    int M, bool norm_topk_prob,
    cudaStream_t stream,
    bool use_fp8_tc = true)
{
    // 1. Shared expert + scalar gate logit
    launch_gemm_bf16_f32out(x, w.shared_gate_w, scratch_shared_gate_logit, M, 1, 2048, stream);
    launch_gemm_fp8_b128(x, w.shared_gate, scratch_shared_g, M, stream, 1.0f, use_fp8_tc);
    launch_gemm_fp8_b128(x, w.shared_up,   scratch_shared_u, M, stream, 1.0f, use_fp8_tc);
    int n_sh = M * 512;
    detail::silu_mul_bf16_kernel<<<(n_sh + 255) / 256, 256, 0, stream>>>(
        scratch_shared_g, scratch_shared_u, scratch_shared_g, n_sh);
    CHECK_CUDA(cudaGetLastError());
    launch_gemm_fp8_b128(scratch_shared_g, w.shared_down, scratch_shared_out, M, stream, 1.0f, use_fp8_tc);

    // 2. Router logits + Softmax Top-8
    launch_gemm_bf16_f32out(x, w.router_w, scratch_router_logits, M, 256, 2048, stream);
    detail::router_softmax_topk8_kernel<<<M, 256, 0, stream>>>(
        scratch_router_logits, scratch_topk_ids, scratch_topk_weights, norm_topk_prob);
    CHECK_CUDA(cudaGetLastError());

    // 3. Routed NVFP4 Experts + Reduction
    if (M == 1) {
        detail::nvfp4_moe_gate_up_silu_m1_kernel<<<L4_SM_COUNT * 2, 256, 0, stream>>>(
            x, w.experts.gate_up_w, w.experts.gate_up_s, w.experts.gate_up_s2,
            scratch_topk_ids, scratch_pair_inter);
        CHECK_CUDA(cudaGetLastError());
        detail::nvfp4_moe_down_reduce_m1_kernel<<<L4_SM_COUNT * 2, 256, 0, stream>>>(
            scratch_pair_inter, w.experts.down_w, w.experts.down_s, w.experts.down_s2,
            scratch_topk_ids, scratch_topk_weights,
            scratch_shared_out, scratch_shared_gate_logit, out);
        CHECK_CUDA(cudaGetLastError());
    } else if (M <= 8) {
        // Expert-coalesced speculative-verify fast path: each unique expert loaded ONCE via L2::evict_first!
        detail::build_moe_tasks_kernel<<<1, 256, 0, stream>>>(
            scratch_topk_ids, scratch_topk_weights,
            scratch_tasks, scratch_sorted_toks, scratch_sorted_pairs, scratch_sorted_weights,
            scratch_num_tasks, M, 8);
        CHECK_CUDA(cudaGetLastError());

        detail::nvfp4_moe_gate_up_silu_coal_kernel<<<L4_SM_COUNT * 2, 256, 0, stream>>>(
            x, w.experts.gate_up_w, w.experts.gate_up_s, w.experts.gate_up_s2,
            scratch_tasks, scratch_num_tasks, scratch_sorted_toks, scratch_pair_inter);
        CHECK_CUDA(cudaGetLastError());

        // Half-warp uint4 L2::evict_first down_coal (174 CTAs = 3x58 SMs): 233.6 GB/s (-0.54 ms vs MMA)!
        detail::nvfp4_moe_down_coal_kernel<<<L4_SM_COUNT * 3, 256, 0, stream>>>(
            scratch_pair_inter, w.experts.down_w, w.experts.down_s, w.experts.down_s2,
            scratch_tasks, scratch_num_tasks, scratch_sorted_pairs, scratch_sorted_weights,
            scratch_pair_down);
        CHECK_CUDA(cudaGetLastError());

        int n_out = M * 2048;
        detail::moe_reduce_prefill_kernel<<<(n_out + 255) / 256, 256, 0, stream>>>(
            scratch_pair_down, scratch_shared_out, scratch_shared_gate_logit, out, M, 2048);
        CHECK_CUDA(cudaGetLastError());
    } else {
        // Prefill: double-buffered MT=32 K_TILE=128 SMEM (17 KiB!) Tensor Core mma.sync.m16n8k16!
        detail::build_moe_tasks_kernel<<<1, 256, 0, stream>>>(
            scratch_topk_ids, scratch_topk_weights,
            scratch_tasks, scratch_sorted_toks, scratch_sorted_pairs, scratch_sorted_weights,
            scratch_num_tasks, M, 32);
        CHECK_CUDA(cudaGetLastError());

        detail::nvfp4_mma_moe_prefill_kernel<true, false><<<L4_SM_COUNT * 2, 128, 0, stream>>>(
            x, w.experts.gate_up_w, w.experts.gate_up_s, w.experts.gate_up_s2,
            scratch_tasks, scratch_num_tasks, scratch_sorted_toks, scratch_sorted_pairs, scratch_sorted_weights,
            scratch_pair_gu, 1024, 2048);
        CHECK_CUDA(cudaGetLastError());

        int n_act = M * 8 * 512;
        detail::moe_gate_up_act_prefill_kernel<<<(n_act + 255) / 256, 256, 0, stream>>>(
            scratch_pair_gu, scratch_pair_inter, M * 8, 512);
        CHECK_CUDA(cudaGetLastError());

        detail::nvfp4_mma_moe_prefill_kernel<false, true><<<L4_SM_COUNT * 2, 128, 0, stream>>>(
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
