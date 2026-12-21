// csrc/kernels/dflash2_drafter.cuh
// Bare-metal sm_89 implementation of RadixArk/Qwen4-35B-A3B-Dflash2 block-diffusion drafter:
//   - 5 dense causal sliding-window (W=2048) GQA layers (H=2048, I=6144, 16Q/2KV, head_dim=128)
//   - Grouped dynamic 2-tap depthwise convs (attention_conv + mlp_conv, group_size=16)
//   - Optional FP8 block-128 backbone (255 MiB VRAM vs 510 MiB BF16 -> ~1.0 ms draft pass!)
//   - Host-RAM candidate_selector codebooks (saves 242.5 MiB VRAM; ~113 KiB/step DMA!)
//   - Supports BOTH 32 MiB L2-pinned Top-16K FP8 Vocab Shortlist AND full 248K FP8 draft lm_head!
#pragma once

#include "../core/cuda_utils.cuh"
#include "../core/dflash2_weights.hpp"
#include "gemm_bf16.cuh"
#include "gemm_fp8_b128.cuh"
#include "lm_head.cuh"
#include "rmsnorm.cuh"
#include "rope.cuh"

namespace l4 {

namespace detail {

// Grouped dynamic K=2 causal depthwise conv within one draft block (matches dflash_sglang.py line 838).
// Vectorized uint4 (8 BF16s/thread) fast path when H % 8 == 0 && group_size % 8 == 0.
// coeff_proj: [M, 2(side), 2(tap), num_groups] BF16
// base_kernel: [2(side), 2(tap), H] BF16
__global__ void dflash2_grouped_conv_kernel(
    const __nv_bfloat16* __restrict__ x,          // [M, H]
    const __nv_bfloat16* __restrict__ coeff_proj, // [M, 2 * 2 * num_groups]
    const __nv_bfloat16* __restrict__ base_kernel,// [2, 2, H]
    __nv_bfloat16* __restrict__ out,              // [M, H]
    int M, int H, int side, int num_groups, int group_size, int block_size)
{
    if ((H & 7) == 0 && (group_size & 7) == 0) {
        const int idx8 = blockIdx.x * blockDim.x + threadIdx.x;
        const int h8 = H >> 3;
        if (idx8 >= M * h8) return;
        const int t = idx8 / h8;
        const int c8 = idx8 % h8;
        const int c0 = c8 << 3;
        const int g = c0 / group_size;
        const int pos_in_blk = t % block_size;

        const __nv_bfloat16* delta_t = coeff_proj + ((size_t)t * 2 + side) * (2 * num_groups);
        const __nv_bfloat16* base_s  = base_kernel + (size_t)side * (2 * H);

        const float d0 = __bfloat162float(delta_t[0 * num_groups + g]);
        uint4 xv = reinterpret_cast<const uint4*>(x)[idx8];
        uint4 b0v = reinterpret_cast<const uint4*>(base_s + 0 * H)[c8];
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* b0p = reinterpret_cast<const __nv_bfloat162*>(&b0v);

        float acc[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(xp[j]);
            float2 bf = __bfloat1622float2(b0p[j]);
            acc[j * 2 + 0] = (bf.x + d0) * xf.x;
            acc[j * 2 + 1] = (bf.y + d0) * xf.y;
        }
        if (pos_in_blk >= 1) {
            const float d1 = __bfloat162float(delta_t[1 * num_groups + g]);
            uint4 xpv = reinterpret_cast<const uint4*>(x)[(size_t)(t - 1) * h8 + c8];
            uint4 b1v = reinterpret_cast<const uint4*>(base_s + 1 * H)[c8];
            const __nv_bfloat162* xpp = reinterpret_cast<const __nv_bfloat162*>(&xpv);
            const __nv_bfloat162* b1p = reinterpret_cast<const __nv_bfloat162*>(&b1v);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(xpp[j]);
                float2 bf = __bfloat1622float2(b1p[j]);
                acc[j * 2 + 0] += (bf.x + d1) * xf.x;
                acc[j * 2 + 1] += (bf.y + d1) * xf.y;
            }
        }
        uint4 ov;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            op[j] = __floats2bfloat162_rn(acc[j * 2 + 0], acc[j * 2 + 1]);
        }
        reinterpret_cast<uint4*>(out)[idx8] = ov;
        return;
    }

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * H) return;
    int t = idx / H;
    int c = idx % H;
    int g = c / group_size;
    int pos_in_blk = t % block_size;

    const __nv_bfloat16* delta_t = coeff_proj + ((size_t)t * 2 + side) * (2 * num_groups);
    const __nv_bfloat16* base_s  = base_kernel + (size_t)side * (2 * H);

    float c0 = __bfloat162float(base_s[0 * H + c]) + __bfloat162float(delta_t[0 * num_groups + g]);
    float acc = c0 * __bfloat162float(x[(size_t)t * H + c]);
    if (pos_in_blk >= 1) {
        float c1 = __bfloat162float(base_s[1 * H + c]) + __bfloat162float(delta_t[1 * num_groups + g]);
        acc += c1 * __bfloat162float(x[(size_t)(t - 1) * H + c]);
    }
    out[idx] = __float2bfloat16(acc);
}

// Fused grouped_conv(side=1) + residual add (in-place) + 1-centered RMSNorm!
// Eliminates intermediate sc_x_conv write/read and saves 10 kernel launches per draft block.
// Grid: [m_count], Block: 256 threads (for H=2048, each thread handles 1 uint4 = 8 BF16s!).
__global__ void dflash2_grouped_conv_side1_rmsnorm_res_kernel(
    const __nv_bfloat16* __restrict__ x,          // [M, H]
    const __nv_bfloat16* __restrict__ coeff_proj, // [M, 2 * 2 * num_groups]
    const __nv_bfloat16* __restrict__ base_kernel,// [2, 2, H]
    const __nv_bfloat16* __restrict__ norm_w,     // [H] (1-centered)
    __nv_bfloat16* __restrict__ residual_inout,   // [M, H] (updated in-place!)
    __nv_bfloat16* __restrict__ out,              // [m_count, H]
    int m_start, int H, int num_groups, int group_size, int block_size, float eps)
{
    const int row_out = blockIdx.x;
    const int t = m_start + row_out;
    const int tid = threadIdx.x;
    const int h8 = H >> 3;
    const int pos_in_blk = t % block_size;

    const __nv_bfloat16* delta_t = coeff_proj + ((size_t)t * 2 + 1) * (2 * num_groups);
    const __nv_bfloat16* base_s  = base_kernel + (size_t)1 * (2 * H);
    const uint4* x8 = reinterpret_cast<const uint4*>(x);
    const uint4* b0_8 = reinterpret_cast<const uint4*>(base_s + 0 * H);
    const uint4* b1_8 = reinterpret_cast<const uint4*>(base_s + 1 * H);
    const uint4* nw8 = reinterpret_cast<const uint4*>(norm_w);
    uint4* r8 = reinterpret_cast<uint4*>(residual_inout + (size_t)t * H);
    uint4* o8 = reinterpret_cast<uint4*>(out + (size_t)row_out * H);

    __shared__ float s_red[8];
    float sum_sq = 0.0f;
    if (h8 == 256) {
        const float d0 = __bfloat162float(delta_t[0 * num_groups + (tid * 8) / group_size]);
        const float d1 = (pos_in_blk >= 1) ? __bfloat162float(delta_t[1 * num_groups + (tid * 8) / group_size]) : 0.0f;
        uint4 xv = x8[(size_t)t * h8 + tid];
        uint4 b0v = b0_8[tid];
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* b0p = reinterpret_cast<const __nv_bfloat162*>(&b0v);
        float acc[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(xp[j]);
            float2 bf = __bfloat1622float2(b0p[j]);
            acc[j * 2 + 0] = (bf.x + d0) * xf.x;
            acc[j * 2 + 1] = (bf.y + d0) * xf.y;
        }
        if (pos_in_blk >= 1) {
            uint4 xpv = x8[(size_t)(t - 1) * h8 + tid];
            uint4 b1v = b1_8[tid];
            const __nv_bfloat162* xpp = reinterpret_cast<const __nv_bfloat162*>(&xpv);
            const __nv_bfloat162* b1p = reinterpret_cast<const __nv_bfloat162*>(&b1v);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(xpp[j]);
                float2 bf = __bfloat1622float2(b1p[j]);
                acc[j * 2 + 0] += (bf.x + d1) * xf.x;
                acc[j * 2 + 1] += (bf.y + d1) * xf.y;
            }
        }
        uint4 rv = r8[tid];
        __nv_bfloat162* rp = reinterpret_cast<__nv_bfloat162*>(&rv);
        float r_vals[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            __nv_bfloat162 conv_b = __floats2bfloat162_rn(acc[j * 2 + 0], acc[j * 2 + 1]);
            float2 cf = __bfloat1622float2(conv_b);
            float2 rf = __bfloat1622float2(rp[j]);
            float v0 = rf.x + cf.x, v1 = rf.y + cf.y;
            __nv_bfloat162 up = __floats2bfloat162_rn(v0, v1);
            rp[j] = up;
            float2 uf = __bfloat1622float2(up);
            r_vals[j * 2 + 0] = uf.x;
            r_vals[j * 2 + 1] = uf.y;
            sum_sq += uf.x * uf.x + uf.y * uf.y;
        }
        r8[tid] = rv;

        const int warp_id = tid >> 5;
        const int lane_id = tid & 31;
        sum_sq = warp_reduce_sum(sum_sq);
        if (lane_id == 0) s_red[warp_id] = sum_sq;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_red[w];
            s_red[0] = rsqrtf(tot / (float)H + eps);
        }
        __syncthreads();
        const float inv_rms = s_red[0];

        uint4 nwv = nw8[tid];
        const __nv_bfloat162* nwp = reinterpret_cast<const __nv_bfloat162*>(&nwv);
        uint4 ov;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __bfloat1622float2(nwp[j]);
            op[j] = __floats2bfloat162_rn(r_vals[j * 2 + 0] * inv_rms * wf.x,
                                          r_vals[j * 2 + 1] * inv_rms * wf.y);
        }
        o8[tid] = ov;
    } else {
        for (int c8 = tid; c8 < h8; c8 += blockDim.x) {
            int g = (c8 * 8) / group_size;
            float dd0 = __bfloat162float(delta_t[0 * num_groups + g]);
            uint4 xv = x8[(size_t)t * h8 + c8];
            uint4 b0v = b0_8[c8];
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const __nv_bfloat162* b0p = reinterpret_cast<const __nv_bfloat162*>(&b0v);
            float acc[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(xp[j]);
                float2 bf = __bfloat1622float2(b0p[j]);
                acc[j * 2 + 0] = (bf.x + dd0) * xf.x;
                acc[j * 2 + 1] = (bf.y + dd0) * xf.y;
            }
            if (pos_in_blk >= 1) {
                float dd1 = __bfloat162float(delta_t[1 * num_groups + g]);
                uint4 xpv = x8[(size_t)(t - 1) * h8 + c8];
                uint4 b1v = b1_8[c8];
                const __nv_bfloat162* xpp = reinterpret_cast<const __nv_bfloat162*>(&xpv);
                const __nv_bfloat162* b1p = reinterpret_cast<const __nv_bfloat162*>(&b1v);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(xpp[j]);
                    float2 bf = __bfloat1622float2(b1p[j]);
                    acc[j * 2 + 0] += (bf.x + dd1) * xf.x;
                    acc[j * 2 + 1] += (bf.y + dd1) * xf.y;
                }
            }
            uint4 rv = r8[c8];
            __nv_bfloat162* rp = reinterpret_cast<__nv_bfloat162*>(&rv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                __nv_bfloat162 conv_b = __floats2bfloat162_rn(acc[j * 2 + 0], acc[j * 2 + 1]);
                float2 cf = __bfloat1622float2(conv_b);
                float2 rf = __bfloat1622float2(rp[j]);
                __nv_bfloat162 up = __floats2bfloat162_rn(rf.x + cf.x, rf.y + cf.y);
                rp[j] = up;
                float2 uf = __bfloat1622float2(up);
                sum_sq += uf.x * uf.x + uf.y * uf.y;
            }
            r8[c8] = rv;
        }
        const int warp_id = tid >> 5;
        const int lane_id = tid & 31;
        sum_sq = warp_reduce_sum(sum_sq);
        if (lane_id == 0) s_red[warp_id] = sum_sq;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_red[w];
            s_red[0] = rsqrtf(tot / (float)H + eps);
        }
        __syncthreads();
        const float inv_rms = s_red[0];
        for (int c8 = tid; c8 < h8; c8 += blockDim.x) {
            uint4 rv = r8[c8];
            uint4 nwv = nw8[c8];
            const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&rv);
            const __nv_bfloat162* nwp = reinterpret_cast<const __nv_bfloat162*>(&nwv);
            uint4 ov;
            __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 uf = __bfloat1622float2(rp[j]);
                float2 wf = __bfloat1622float2(nwp[j]);
                op[j] = __floats2bfloat162_rn(uf.x * inv_rms * wf.x, uf.y * inv_rms * wf.y);
            }
            o8[c8] = ov;
        }
    }
}

// Fused split packed QKV [M, 2560] -> Q [M, 16, 128] (norm+RoPE), K [M, 2, 128] (norm+RoPE), V [M, 2, 128].
// Turns 3 GEMVs + 4 norm/rope kernels into 1 GEMV + 1 tiny fused kernel!
// Grid: dim3(20, M), Block: 128 threads (1 thread per head_dim element).
__global__ void dflash2_split_qkv_norm_rope_kernel(
    const __nv_bfloat16* __restrict__ qkv,       // [M, 2560]
    const __nv_bfloat16* __restrict__ q_norm_w,  // [128] (1-centered)
    const __nv_bfloat16* __restrict__ k_norm_w,  // [128] (1-centered)
    __nv_bfloat16* __restrict__ q_out,           // [M, 16, 128]
    __nv_bfloat16* __restrict__ k_out,           // [M, 2, 128]
    __nv_bfloat16* __restrict__ v_out,           // [M, 2, 128]
    int pos_anchor, const int32_t* __restrict__ d_pos_ptr,
    double rope_theta, float eps)
{
    constexpr int D = 128;
    constexpr int HALF_ROT = 64;
    constexpr int QKV_STRIDE = 2560;
    const int head_id = blockIdx.x; // 0..15=Q, 16..17=K, 18..19=V
    const int m = blockIdx.y;
    const int d = threadIdx.x;

    const __nv_bfloat16* row = qkv + (size_t)m * QKV_STRIDE;
    if (head_id >= 18) {
        int vh = head_id - 18;
        v_out[((size_t)m * 2 + vh) * D + d] = row[2304 + vh * D + d];
        return;
    }

    const bool is_q = (head_id < 16);
    const __nv_bfloat16* src = is_q ? (row + head_id * D) : (row + 2048 + (head_id - 16) * D);
    const __nv_bfloat16* nw = is_q ? q_norm_w : k_norm_w;
    __nv_bfloat16* dst = is_q ? (q_out + ((size_t)m * 16 + head_id) * D)
                              : (k_out + ((size_t)m * 2 + (head_id - 16)) * D);

    __shared__ float s_red[4];
    __shared__ float s_norm[D];
    const int warp_id = d >> 5;
    const int lane_id = d & 31;

    float xv = __bfloat162float(src[d]);
    float sq = warp_reduce_sum(xv * xv);
    if (lane_id == 0) s_red[warp_id] = sq;
    __syncthreads();
    float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    float inv_rms = rsqrtf(tot / (float)D + eps);
    float normed = __bfloat162float(__float2bfloat16(xv * inv_rms * __bfloat162float(nw[d])));
    s_norm[d] = normed;
    __syncthreads();

    const int base_pos = d_pos_ptr ? *d_pos_ptr : pos_anchor;
    const double pos = (double)(base_pos + m);
    const int i = (d < HALF_ROT) ? d : (d - HALF_ROT);
    const double inv_freq = 1.0 / pow(rope_theta, (double)(2 * i) / (double)D);
    const double angle = pos * inv_freq;
    const float c = __bfloat162float(__float2bfloat16((float)cos(angle)));
    const float s = __bfloat162float(__float2bfloat16((float)sin(angle)));
    const float x1 = s_norm[i];
    const float x2 = s_norm[i + HALF_ROT];
    dst[d] = __float2bfloat16((d < HALF_ROT) ? (x1 * c - x2 * s) : (x2 * c + x1 * s));
}

// Store [M, 2, 128] K/V into sliding-window ring buffer [W=2048, 2, 128]
__global__ void dflash2_store_ctx_kv_kernel(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    __nv_bfloat16* __restrict__ k_ring,
    __nv_bfloat16* __restrict__ v_ring,
    int M, int pos_offset, int window_size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr int KV_DIM = 2 * 128;
    if (idx >= M * KV_DIM) return;
    int m = idx / KV_DIM;
    int c = idx % KV_DIM;
    int slot = (pos_offset + m) % window_size;
    k_ring[(size_t)slot * KV_DIM + c] = k_in[idx];
    v_ring[(size_t)slot * KV_DIM + c] = v_in[idx];
}

// Causal sliding-window GQA for DFlash2 block pass (M=8, 16 Q heads, 2 KV heads, head_dim=128).
// Each token t in [0..7] attends to context KV [max(0, pos_anchor + t - (W-1)) .. pos_anchor - 1]
// PLUS block KV [0 .. t]!
// Grid: (16, M=8), Block: 128 (1 thread per head_dim element).
constexpr int DF_GQA_SPLITS = 29; // 2 KV heads x 29 splits = 58 CTAs = 100% L4 SMs (fits s_qsa_part_* [8*16*29]!)

// 8x-Deduplicated Multi-Query FlashDecoding Split-K causal sliding-window GQA for DFlash2 (M=8, 16 Q, 2 KV, D=128).
// Loads each K/V vector ONCE into SMEM across ALL 8 query tokens x 8 Q heads (= 64 queries per KV load!).
__global__ void dflash2_block_gqa_flash_stage1_kernel(
    const __nv_bfloat16* __restrict__ q,      // [M=8, 16, 128]
    const __nv_bfloat16* __restrict__ k_ring, // [W, 2, 128]
    const __nv_bfloat16* __restrict__ v_ring, // [W, 2, 128]
    const __nv_bfloat16* __restrict__ k_blk,  // [M=8, 2, 128]
    const __nv_bfloat16* __restrict__ v_blk,  // [M=8, 2, 128]
    float* __restrict__ part_m,               // [M=8, 16, num_splits]
    float* __restrict__ part_l,               // [M=8, 16, num_splits]
    float* __restrict__ part_o,               // [M=8, 16, num_splits, 128]
    int pos_anchor, const int32_t* __restrict__ d_pos_ptr,
    int window_size, int num_splits, int M)
{
    constexpr int D = 128;
    constexpr int KV_DIM = 2 * D;
    constexpr int TILE_P = 8;
    constexpr int MAX_M = 8;

    const int kvh = blockIdx.x;
    const int sp = blockIdx.y;
    const int warp_id = threadIdx.x >> 5; // 0..7 -> 8 Q heads sharing kvh
    const int lane_id = threadIdx.x & 31; // 0..31 -> 4 dims/lane
    const int qh = kvh * 8 + warp_id;

    const int base_anchor = d_pos_ptr ? *d_pos_ptr : pos_anchor;
    const int min_ctx_start = max(0, base_anchor - (window_size - 1));
    const int union_len = (base_anchor + M) - min_ctx_start;

    const int per_split = (union_len + num_splits - 1) / num_splits;
    const int li_start = sp * per_split;
    const int li_end = min(union_len, li_start + per_split);

    if (li_start >= li_end) {
        if (lane_id == 0) {
            for (int m = 0; m < M; ++m) {
                size_t ml_idx = ((size_t)m * 16 + qh) * num_splits + sp;
                part_m[ml_idx] = -1e30f;
                part_l[ml_idx] = 0.0f;
            }
        }
        return;
    }

    __shared__ float s_k[TILE_P][D];
    __shared__ float s_v[TILE_P][D];

    const float scale = rsqrtf((float)D);
    float q_reg[MAX_M][4];
    float m_max[MAX_M];
    float l_sum[MAX_M];
    float acc[MAX_M][4];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        m_max[m] = -1e30f;
        l_sum[m] = 0.0f;
        acc[m][0] = acc[m][1] = acc[m][2] = acc[m][3] = 0.0f;
        if (m < M) {
            const size_t q_base = ((size_t)m * 16 + qh) * D + lane_id * 4;
            #pragma unroll
            for (int j = 0; j < 4; ++j) q_reg[m][j] = __bfloat162float(q[q_base + j]) * scale;
        }
    }

    for (int li0 = li_start; li0 < li_end; li0 += TILE_P) {
        int cnt = min(TILE_P, li_end - li0);
        const int row_t = threadIdx.x >> 5;   // 0..7
        const int col_l = threadIdx.x & 31;   // 0..31 -> 4 dims/thread
        if (row_t < cnt) {
            int p = min_ctx_start + li0 + row_t;
            const __nv_bfloat16* kp;
            const __nv_bfloat16* vp;
            if (p < base_anchor) {
                int slot = p % window_size;
                size_t off = (size_t)slot * KV_DIM + kvh * D + col_l * 4;
                kp = k_ring + off;
                vp = v_ring + off;
            } else {
                int t = p - base_anchor;
                size_t off = (size_t)t * KV_DIM + kvh * D + col_l * 4;
                kp = k_blk + off;
                vp = v_blk + off;
            }
            uint2 kv = *reinterpret_cast<const uint2*>(kp);
            uint2 vv = *reinterpret_cast<const uint2*>(vp);
            const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kv);
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv);
            float2 kf0 = __bfloat1622float2(k2[0]), kf1 = __bfloat1622float2(k2[1]);
            float2 vf0 = __bfloat1622float2(v2[0]), vf1 = __bfloat1622float2(v2[1]);
            int db = col_l * 4;
            s_k[row_t][db + 0] = kf0.x; s_k[row_t][db + 1] = kf0.y;
            s_k[row_t][db + 2] = kf1.x; s_k[row_t][db + 3] = kf1.y;
            s_v[row_t][db + 0] = vf0.x; s_v[row_t][db + 1] = vf0.y;
            s_v[row_t][db + 2] = vf1.x; s_v[row_t][db + 3] = vf1.y;
        }
        __syncthreads();

        const int db = lane_id * 4;
        for (int t = 0; t < cnt; ++t) {
            const int p = min_ctx_start + li0 + t;
            const float k0 = s_k[t][db + 0], k1 = s_k[t][db + 1], k2 = s_k[t][db + 2], k3 = s_k[t][db + 3];
            const float v0 = s_v[t][db + 0], v1 = s_v[t][db + 1], v2 = s_v[t][db + 2], v3 = s_v[t][db + 3];

            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m >= M) break;
                const int my_pos = base_anchor + m;
                if (p > my_pos || p < my_pos - (window_size - 1)) continue;
                float dot = q_reg[m][0] * k0 + q_reg[m][1] * k1 + q_reg[m][2] * k2 + q_reg[m][3] * k3;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
                float nm = fmaxf(m_max[m], dot);
                float al = expf(m_max[m] - nm);
                float w = expf(dot - nm);
                l_sum[m] = l_sum[m] * al + w;
                acc[m][0] = acc[m][0] * al + w * v0;
                acc[m][1] = acc[m][1] * al + w * v1;
                acc[m][2] = acc[m][2] * al + w * v2;
                acc[m][3] = acc[m][3] * al + w * v3;
                m_max[m] = nm;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m >= M) break;
        size_t ml_idx = ((size_t)m * 16 + qh) * num_splits + sp;
        if (lane_id == 0) {
            part_m[ml_idx] = m_max[m];
            part_l[ml_idx] = l_sum[m];
        }
        size_t o_base = ml_idx * D + lane_id * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) part_o[o_base + j] = acc[m][j];
    }
}

__global__ void dflash2_block_gqa_flash_stage2_kernel(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    __nv_bfloat16* __restrict__ out,
    int num_splits)
{
    constexpr int D = 128;
    const int qh = blockIdx.x;
    const int m = blockIdx.y;
    const int d = threadIdx.x;
    const size_t base = ((size_t)m * 16 + qh) * num_splits;

    float m_max = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
        if (part_l[base + s] > 0.0f) m_max = fmaxf(m_max, part_m[base + s]);
    }
    float l_sum = 0.0f, acc = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        float ls = part_l[base + s];
        if (ls <= 0.0f) continue;
        float w = expf(part_m[base + s] - m_max);
        l_sum += ls * w;
        acc += part_o[(base + s) * D + d] * w;
    }
    out[((size_t)m * 16 + qh) * D + d] = __float2bfloat16((l_sum > 0.0f) ? (acc / l_sum) : 0.0f);
}

// Legacy naive kernel kept only if caller passes no FlashDecoding scratch pointers.
__global__ void dflash2_block_gqa_kernel(
    const __nv_bfloat16* __restrict__ q,      // [M, 16, 128]
    const __nv_bfloat16* __restrict__ k_ring, // [W, 2, 128]
    const __nv_bfloat16* __restrict__ v_ring, // [W, 2, 128]
    const __nv_bfloat16* __restrict__ k_blk,  // [M, 2, 128]
    const __nv_bfloat16* __restrict__ v_blk,  // [M, 2, 128]
    __nv_bfloat16* __restrict__ out,          // [M, 16, 128]
    int pos_anchor, const int32_t* __restrict__ d_pos_ptr, int window_size)
{
    constexpr int D = 128;
    constexpr int KV_DIM = 2 * D;
    const int qh = blockIdx.x;
    const int m = blockIdx.y;
    const int kvh = qh >> 3;
    const int d = threadIdx.x;

    __shared__ float smem[32];
    const float scale = rsqrtf((float)D);
    size_t q_off = ((size_t)m * 16 + qh) * D + d;
    float q_reg = __bfloat162float(q[q_off]) * scale;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;

    auto step_kv = [&](const __nv_bfloat16* kp, const __nv_bfloat16* vp) {
        float kv = __bfloat162float(*kp);
        float sc = block_reduce_sum(q_reg * kv, smem);
        float nm = fmaxf(m_max, sc);
        float al = expf(m_max - nm);
        float w = expf(sc - nm);
        l_sum = l_sum * al + w;
        acc = acc * al + w * __bfloat162float(*vp);
        m_max = nm;
    };

    const int base_anchor = d_pos_ptr ? *d_pos_ptr : pos_anchor;
    int my_pos = base_anchor + m;
    int ctx_start = max(0, my_pos - (window_size - 1));
    for (int p = ctx_start; p < base_anchor; ++p) {
        int slot = p % window_size;
        size_t off = (size_t)slot * KV_DIM + kvh * D + d;
        step_kv(k_ring + off, v_ring + off);
    }
    for (int t = 0; t <= m; ++t) {
        size_t off = (size_t)t * KV_DIM + kvh * D + d;
        step_kv(k_blk + off, v_blk + off);
    }

    out[q_off] = __float2bfloat16((l_sum > 0.0f) ? (acc / l_sum) : 0.0f);
}

__global__ void dflash2_swiglu_kernel(
    const __nv_bfloat16* __restrict__ g,
    const __nv_bfloat16* __restrict__ u,
    __nv_bfloat16* __restrict__ out,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2bfloat16(silu_f32(__bfloat162float(g[i])) * __bfloat162float(u[i]));
}

// Vectorized (uint4 = 8 BF16s/thread) SwiGLU over packed gate_up [M, 2*I] -> out [M, I] (out-of-place!).
__global__ void dflash2_swiglu_packed_kernel(
    const __nv_bfloat16* __restrict__ gu,   // [M, 2*I]
    __nv_bfloat16* __restrict__ out,        // [M, I]
    int M, int I)
{
    const int i8 = I >> 3;
    const int idx8 = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx8 >= M * i8) return;
    const int m = idx8 / i8;
    const int c8 = idx8 % i8;
    const uint4* row = reinterpret_cast<const uint4*>(gu + (size_t)m * (2 * I));
    uint4 gv = row[c8];
    uint4 uv = row[i8 + c8];
    const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
    const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&uv);
    uint4 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 gf = __bfloat1622float2(gp[j]);
        float2 uf = __bfloat1622float2(up[j]);
        op[j] = __floats2bfloat162_rn(silu_f32(gf.x) * uf.x, silu_f32(gf.y) * uf.y);
    }
    reinterpret_cast<uint4*>(out)[idx8] = ov;
}

inline void dflash2_linear(
    const __nv_bfloat16* X,
    const FP8Block128Weight& wf,
    const __nv_bfloat16* wb,
    bool is_fp8,
    __nv_bfloat16* Y,
    int M, int N, int K,
    cudaStream_t stream,
    bool use_fp8_tc = true,
    const FP8PrefillScratch* fp8_scratch = nullptr)
{
    if (is_fp8) {
        launch_gemm_fp8_b128(X, wf, Y, M, stream, 1.0f, use_fp8_tc, fp8_scratch);
    } else {
        launch_gemm_bf16(X, wb, Y, M, N, K, stream);
    }
}

} // namespace detail

// Materialize target aux_hidden [n_tok, 10240] -> draft sliding-window KV rings [5][2048, 2, 128].
inline void launch_dflash2_materialize_ctx_kv(
    const __nv_bfloat16* aux_hidden,      // [n_tok, 10240]
    const DFlash2Weights& D,
    __nv_bfloat16* const* k_rings,        // [5]
    __nv_bfloat16* const* v_rings,        // [5]
    __nv_bfloat16* sc_ctx_h,              // [n_tok, 2048]
    __nv_bfloat16* sc_k,                  // [n_tok, 256]
    __nv_bfloat16* sc_v,                  // [n_tok, 256]
    int n_tok, int pos_offset,
    cudaStream_t stream,
    bool use_fp8_tc = true,
    const FP8PrefillScratch* fp8_scratch = nullptr)
{
    if (n_tok <= 0) return;
    const auto& c = D.cfg;
    const int H = c.hidden_size;
    detail::dflash2_linear(aux_hidden, D.fc_fp8, D.fc_bf16, D.is_fp8, sc_ctx_h, n_tok, H, c.num_target_layers * H, stream, use_fp8_tc, fp8_scratch);
    launch_rmsnorm_1centered(sc_ctx_h, D.hidden_norm, sc_ctx_h, n_tok, H, c.rms_norm_eps, stream);

    for (int l = 0; l < c.num_hidden_layers; ++l) {
        const auto& lw = D.layers[l];
        detail::dflash2_linear(sc_ctx_h, lw.k_proj_fp8, lw.k_proj_bf16, D.is_fp8, sc_k, n_tok, 256, H, stream, use_fp8_tc, fp8_scratch);
        detail::dflash2_linear(sc_ctx_h, lw.v_proj_fp8, lw.v_proj_bf16, D.is_fp8, sc_v, n_tok, 256, H, stream, use_fp8_tc, fp8_scratch);
        launch_rmsnorm_1centered(sc_k, lw.k_norm, sc_k, n_tok * 2, 128, c.rms_norm_eps, stream);
        launch_partial_rope(sc_k, n_tok, 2, 128, 128, pos_offset, c.rope_theta, stream);
        int tot = n_tok * 256;
        detail::dflash2_store_ctx_kv_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
            sc_k, sc_v, k_rings[l], v_rings[l], n_tok, pos_offset, c.sliding_window);
        CHECK_CUDA(cudaGetLastError());
    }
}

// Execute 5-layer DFlash2 draft block forward pass on [block_size=8, 2048] embeddings.
// Outputs final hidden states for the 7 proposal positions [1..7] -> `out_pred_h [7, 2048]`.
// Optional `sc_qkv [8, 2560]` and `sc_gu [8, 12288]` enable packed single-GEMV QKV and gate_up paths!
inline void launch_dflash2_draft_block(
    __nv_bfloat16* d_block_embeds,    // [8, 2048] (overwritten as residual stream!)
    const DFlash2Weights& D,
    __nv_bfloat16* const* k_rings,    // [5]
    __nv_bfloat16* const* v_rings,    // [5]
    __nv_bfloat16* sc_x,              // [8, 2048]
    __nv_bfloat16* sc_x_conv,         // [8, 2048]
    __nv_bfloat16* sc_coeff,          // [8, 512]
    __nv_bfloat16* sc_q,              // [8, 2048]
    __nv_bfloat16* sc_k,              // [8, 256]
    __nv_bfloat16* sc_v,              // [8, 256]
    __nv_bfloat16* sc_g,              // [8, 6144]
    __nv_bfloat16* sc_u,              // [8, 6144]
    __nv_bfloat16* out_pred_h,        // [7, 2048] (slots 1..7!)
    int pos_anchor,
    cudaStream_t stream,
    float* sc_part_m = nullptr,       // [8 * 16 * 29]
    float* sc_part_l = nullptr,       // [8 * 16 * 29]
    float* sc_part_o = nullptr,       // [8 * 16 * 29 * 128]
    const int32_t* d_pos_ptr = nullptr,
    __nv_bfloat16* sc_qkv = nullptr,  // optional [8, 2560] for packed QKV GEMV
    __nv_bfloat16* sc_gu = nullptr)   // optional [8, 12288] for packed gate_up GEMV
{
    const auto& c = D.cfg;
    const int M = c.block_size; // 8
    const int H = c.hidden_size; // 2048
    const int I = c.intermediate_size; // 6144
    const int conv_out = 2 * c.conv_kernel_size * c.conv_num_groups; // 512
    const bool vec_conv = ((H & 7) == 0) && ((c.conv_group_size & 7) == 0);
    const int conv_grid = vec_conv ? ((M * (H >> 3) + 255) / 256) : ((M * H + 255) / 256);

    __nv_bfloat16* res = d_block_embeds;

    // Pre-attn norm for layer 0 (layers 1..4 fuse mlp_conv(side=1) + res + next input_layernorm!)
    launch_rmsnorm_1centered(res, D.layers[0].input_layernorm, sc_x, M, H, c.rms_norm_eps, stream, nullptr);

    for (int l = 0; l < c.num_hidden_layers; ++l) {
        const auto& lw = D.layers[l];

        // 1. attention_conv.prepare
        detail::dflash2_linear(sc_x, lw.attn_conv.kernel_proj_fp8, lw.attn_conv.kernel_proj_bf16, D.is_fp8,
                               sc_coeff, M, conv_out, H, stream);
        detail::dflash2_grouped_conv_kernel<<<conv_grid, 256, 0, stream>>>(
            sc_x, sc_coeff, lw.attn_conv.base_kernel, sc_x_conv, M, H, 0, c.conv_num_groups, c.conv_group_size, M);
        CHECK_CUDA(cudaGetLastError());

        // 2. Q, K, V -> QK norm -> RoPE -> causal sliding-window GQA -> o_proj
        if (D.is_fp8 && lw.qkv_proj_fp8.w != nullptr && sc_qkv != nullptr && H == 2048 && c.head_dim == 128 &&
            c.num_attention_heads == 16 && c.num_key_value_heads == 2) {
            detail::dflash2_linear(sc_x_conv, lw.qkv_proj_fp8, nullptr, true, sc_qkv, M, 2560, H, stream);
            detail::dflash2_split_qkv_norm_rope_kernel<<<dim3(20, M), 128, 0, stream>>>(
                sc_qkv, lw.q_norm, lw.k_norm, sc_q, sc_k, sc_v,
                pos_anchor, d_pos_ptr, (double)c.rope_theta, c.rms_norm_eps);
            CHECK_CUDA(cudaGetLastError());
        } else {
            detail::dflash2_linear(sc_x_conv, lw.q_proj_fp8, lw.q_proj_bf16, D.is_fp8, sc_q, M, H, H, stream);
            detail::dflash2_linear(sc_x_conv, lw.k_proj_fp8, lw.k_proj_bf16, D.is_fp8, sc_k, M, 256, H, stream);
            detail::dflash2_linear(sc_x_conv, lw.v_proj_fp8, lw.v_proj_bf16, D.is_fp8, sc_v, M, 256, H, stream);
            launch_rmsnorm_1centered(sc_q, lw.q_norm, sc_q, M * 16, 128, c.rms_norm_eps, stream);
            launch_rmsnorm_1centered(sc_k, lw.k_norm, sc_k, M * 2,  128, c.rms_norm_eps, stream);
            launch_partial_rope(sc_q, M, 16, 128, 128, pos_anchor, c.rope_theta, stream, 1, d_pos_ptr);
            launch_partial_rope(sc_k, M,  2, 128, 128, pos_anchor, c.rope_theta, stream, 1, d_pos_ptr);
        }

        if (sc_part_m && sc_part_l && sc_part_o) {
            detail::dflash2_block_gqa_flash_stage1_kernel<<<dim3(2, detail::DF_GQA_SPLITS), 256, 0, stream>>>(
                sc_q, k_rings[l], v_rings[l], sc_k, sc_v,
                sc_part_m, sc_part_l, sc_part_o, pos_anchor, d_pos_ptr, c.sliding_window, detail::DF_GQA_SPLITS, M);
            CHECK_CUDA(cudaGetLastError());
            detail::dflash2_block_gqa_flash_stage2_kernel<<<dim3(16, M), 128, 0, stream>>>(
                sc_part_m, sc_part_l, sc_part_o, sc_x_conv, detail::DF_GQA_SPLITS);
            CHECK_CUDA(cudaGetLastError());
        } else {
            detail::dflash2_block_gqa_kernel<<<dim3(16, M), 128, 0, stream>>>(
                sc_q, k_rings[l], v_rings[l], sc_k, sc_v, sc_x_conv, pos_anchor, d_pos_ptr, c.sliding_window);
            CHECK_CUDA(cudaGetLastError());
        }

        detail::dflash2_linear(sc_x_conv, lw.o_proj_fp8, lw.o_proj_bf16, D.is_fp8, sc_x, M, H, H, stream);

        // 3. Fused attention_conv.finish (side=1) + residual add + post_attention_layernorm!
        if (vec_conv) {
            detail::dflash2_grouped_conv_side1_rmsnorm_res_kernel<<<M, 256, 0, stream>>>(
                sc_x, sc_coeff, lw.attn_conv.base_kernel, lw.post_attention_layernorm,
                res, sc_x, 0, H, c.conv_num_groups, c.conv_group_size, M, c.rms_norm_eps);
            CHECK_CUDA(cudaGetLastError());
        } else {
            detail::dflash2_grouped_conv_kernel<<<conv_grid, 256, 0, stream>>>(
                sc_x, sc_coeff, lw.attn_conv.base_kernel, sc_x_conv, M, H, 1, c.conv_num_groups, c.conv_group_size, M);
            CHECK_CUDA(cudaGetLastError());
            launch_rmsnorm_1centered(sc_x_conv, lw.post_attention_layernorm, sc_x, M, H, c.rms_norm_eps, stream, res);
        }

        // 4. mlp_conv.prepare -> SwiGLU -> mlp_conv.finish
        detail::dflash2_linear(sc_x, lw.mlp_conv.kernel_proj_fp8, lw.mlp_conv.kernel_proj_bf16, D.is_fp8,
                               sc_coeff, M, conv_out, H, stream);
        detail::dflash2_grouped_conv_kernel<<<conv_grid, 256, 0, stream>>>(
            sc_x, sc_coeff, lw.mlp_conv.base_kernel, sc_x_conv, M, H, 0, c.conv_num_groups, c.conv_group_size, M);
        CHECK_CUDA(cudaGetLastError());

        if (D.is_fp8 && lw.gate_up_proj_fp8.w != nullptr && sc_gu != nullptr && ((I & 7) == 0)) {
            detail::dflash2_linear(sc_x_conv, lw.gate_up_proj_fp8, nullptr, true, sc_gu, M, 2 * I, H, stream);
            detail::dflash2_swiglu_packed_kernel<<<(M * (I >> 3) + 255) / 256, 256, 0, stream>>>(
                sc_gu, sc_g, M, I);
            CHECK_CUDA(cudaGetLastError());
        } else {
            detail::dflash2_linear(sc_x_conv, lw.gate_proj_fp8, lw.gate_proj_bf16, D.is_fp8, sc_g, M, I, H, stream);
            detail::dflash2_linear(sc_x_conv, lw.up_proj_fp8,   lw.up_proj_bf16,   D.is_fp8, sc_u, M, I, H, stream);
            detail::dflash2_swiglu_kernel<<<(M * I + 255) / 256, 256, 0, stream>>>(sc_g, sc_u, sc_g, M * I);
            CHECK_CUDA(cudaGetLastError());
        }
        detail::dflash2_linear(sc_g, lw.down_proj_fp8, lw.down_proj_bf16, D.is_fp8, sc_x, M, H, I, stream);

        // 5. Fused mlp_conv.finish (side=1) + residual add + next layer's input_layernorm (or final norm on rows 1..7!)
        if (vec_conv) {
            if (l + 1 < c.num_hidden_layers) {
                detail::dflash2_grouped_conv_side1_rmsnorm_res_kernel<<<M, 256, 0, stream>>>(
                    sc_x, sc_coeff, lw.mlp_conv.base_kernel, D.layers[l + 1].input_layernorm,
                    res, sc_x, 0, H, c.conv_num_groups, c.conv_group_size, M, c.rms_norm_eps);
            } else {
                detail::dflash2_grouped_conv_side1_rmsnorm_res_kernel<<<M - 1, 256, 0, stream>>>(
                    sc_x, sc_coeff, lw.mlp_conv.base_kernel, D.norm,
                    res, out_pred_h, 1, H, c.conv_num_groups, c.conv_group_size, M, c.rms_norm_eps);
            }
            CHECK_CUDA(cudaGetLastError());
        } else {
            detail::dflash2_grouped_conv_kernel<<<conv_grid, 256, 0, stream>>>(
                sc_x, sc_coeff, lw.mlp_conv.base_kernel, sc_x_conv, M, H, 1, c.conv_num_groups, c.conv_group_size, M);
            CHECK_CUDA(cudaGetLastError());
            if (l + 1 < c.num_hidden_layers) {
                launch_rmsnorm_1centered(sc_x_conv, D.layers[l + 1].input_layernorm, sc_x, M, H, c.rms_norm_eps, stream, res);
            } else {
                launch_rmsnorm_1centered(sc_x_conv + H, D.norm, out_pred_h, M - 1, H, c.rms_norm_eps, stream, res + H);
            }
        }
    }
}

// Host-side exact CandidateSelector greedy path walk (tiny: 7 slots x 16 x 16 x 256 = 0.05 ms on CPU!).
// Reads only 1 + 6*16 + 7*16 = 209 rows from the Host-RAM codebooks (~104 KiB total, zero VRAM!).
// Optionally outputs `out_conf_7[0..6]`: softmax probability of chosen greedy token among Top-16.
inline void dflash2_selector_greedy_walk_cpu(
    const DFlash2Weights& D,
    int64_t anchor_id,
    const int32_t* cand_ids,   // [7, 16]
    const float* unary_logits, // [7, 16]
    const float* h_sel_f32,    // [7, 256]
    int64_t* out_draft_7,      // [7]
    float* out_conf_7 = nullptr)
{
    constexpr int SLOTS = 7;
    constexpr int K = 16;
    constexpr int R = 256;
    const uint16_t* A = D.pred_codebook_bf16.data();
    const uint16_t* B = D.succ_codebook_bf16.data();

    int prev_idx = 0; // only index 0 used for slot 0 (anchor)
    for (int e = 0; e < SLOTS; ++e) {
        int64_t pred_tok = (e == 0) ? anchor_id : (int64_t)cand_ids[(e - 1) * K + prev_idx];
        const uint16_t* a_row = A + (size_t)pred_tok * R;
        const float* h_row = h_sel_f32 + (size_t)e * R;

        float q[R];
        for (int r = 0; r < R; ++r) q[r] = bf16_bits_to_f32(a_row[r]) * h_row[r];

        float scores[K];
        float best_sc = -1e38f;
        int best_c = 0;
        for (int c = 0; c < K; ++c) {
            int64_t cid = cand_ids[e * K + c];
            const uint16_t* b_row = B + (size_t)cid * R;
            float dot = 0.0f;
            for (int r = 0; r < R; ++r) dot += q[r] * bf16_bits_to_f32(b_row[r]);
            float sc = unary_logits[e * K + c] + dot;
            scores[c] = sc;
            if (sc > best_sc) { best_sc = sc; best_c = c; }
        }
        if (out_conf_7) {
            float sum_e = 0.0f;
            for (int c = 0; c < K; ++c) sum_e += expf(scores[c] - best_sc);
            out_conf_7[e] = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
        }
        prev_idx = best_c;
        out_draft_7[e] = (int64_t)cand_ids[e * K + best_c];
    }
}

// Host-side exact CandidateSelector stochastic proposal walk (temperature + top_k + top_p).
// Outputs sampled `out_draft_7[0..6]` and exact normalized proposal weights `out_q_probs[7][16]`
// aligned with `cand_ids[7][16]` for exact Leviathan/Chen rejection sampling.
inline void dflash2_selector_sample_walk_cpu(
    const DFlash2Weights& D,
    int64_t anchor_id,
    const int32_t* cand_ids,   // [7, 16]
    const float* unary_logits, // [7, 16]
    const float* h_sel_f32,    // [7, 256]
    float temperature,
    float top_p,
    int top_k,
    uint64_t& rng_state,
    int64_t* out_draft_7,      // [7]
    float* out_q_probs,        // [7, 16]
    float* out_conf_7 = nullptr)
{
    constexpr int SLOTS = 7;
    constexpr int K = 16;
    constexpr int R = 256;
    const uint16_t* A = D.pred_codebook_bf16.data();
    const uint16_t* B = D.succ_codebook_bf16.data();
    const float inv_t = 1.0f / ((temperature > 1e-5f) ? temperature : 1e-5f);
    const int k_keep = (top_k > 0 && top_k < K) ? top_k : K;
    const double p_cut = (top_p > 1e-6f) ? ((top_p < 1.0f) ? (double)top_p : 1.0) : 1e-6;

    auto next_u01 = [&]() -> double {
        if (rng_state == 0) rng_state = 0x9E3779B97F4A7C15ULL;
        rng_state ^= rng_state >> 12;
        rng_state ^= rng_state << 25;
        rng_state ^= rng_state >> 27;
        uint64_t r = rng_state * 2685821657736338717ULL;
        return (double)(r >> 11) * (1.0 / 9007199254740992.0);
    };

    int prev_idx = 0;
    for (int e = 0; e < SLOTS; ++e) {
        int64_t pred_tok = (e == 0) ? anchor_id : (int64_t)cand_ids[(e - 1) * K + prev_idx];
        const uint16_t* a_row = A + (size_t)pred_tok * R;
        const float* h_row = h_sel_f32 + (size_t)e * R;

        float q_vec[R];
        for (int r = 0; r < R; ++r) q_vec[r] = bf16_bits_to_f32(a_row[r]) * h_row[r];

        float scores[K];
        int order[K];
        int n_valid = 0;
        for (int c = 0; c < K; ++c) {
            int64_t cid = cand_ids[e * K + c];
            if (cid < 0) {
                scores[c] = -1e38f;
                out_q_probs[e * K + c] = 0.0f;
                continue;
            }
            const uint16_t* b_row = B + (size_t)cid * R;
            float dot = 0.0f;
            for (int r = 0; r < R; ++r) dot += q_vec[r] * bf16_bits_to_f32(b_row[r]);
            scores[c] = unary_logits[e * K + c] + dot;
            out_q_probs[e * K + c] = 0.0f;
            order[n_valid++] = c;
        }
        if (n_valid == 0) {
            prev_idx = 0;
            out_draft_7[e] = 0;
            continue;
        }
        for (int i = 0; i < n_valid; ++i) {
            for (int j = i + 1; j < n_valid; ++j) {
                if (scores[order[j]] > scores[order[i]]) {
                    int tmp = order[i]; order[i] = order[j]; order[j] = tmp;
                }
            }
        }
        const int lim = (k_keep < n_valid) ? k_keep : n_valid;
        const float max_sc = scores[order[0]];
        double p_tmp[K];
        double sum_p = 0.0;
        for (int i = 0; i < lim; ++i) {
            double v = exp((double)((scores[order[i]] - max_sc) * inv_t));
            p_tmp[i] = v;
            sum_p += v;
        }
        double cum = 0.0;
        int keep = 0;
        for (int i = 0; i < lim; ++i) {
            p_tmp[i] /= (sum_p > 0.0 ? sum_p : 1.0);
            cum += p_tmp[i];
            keep = i + 1;
            if (cum >= p_cut) break;
        }
        double norm = 0.0;
        for (int i = 0; i < keep; ++i) norm += p_tmp[i];
        if (norm <= 0.0) norm = 1.0;
        for (int i = 0; i < keep; ++i) {
            out_q_probs[e * K + order[i]] = (float)(p_tmp[i] / norm);
        }

        double u = next_u01();
        double acc = 0.0;
        int chosen = order[keep - 1];
        for (int i = 0; i < keep; ++i) {
            acc += out_q_probs[e * K + order[i]];
            if (u <= acc) { chosen = order[i]; break; }
        }
        prev_idx = chosen;
        out_draft_7[e] = (int64_t)cand_ids[e * K + chosen];
        if (out_conf_7) out_conf_7[e] = out_q_probs[e * K + chosen];
    }
}

} // namespace l4
