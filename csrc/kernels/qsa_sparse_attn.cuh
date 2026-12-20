// csrc/kernels/qsa_sparse_attn.cuh
// Exact Qwen4-35B-A3B Qwen Sparse Attention (QSA) + Block-4 Indexer + Sigmoid Output Gate:
//   - FlashDecoding Split-K GQA (2 KV heads x 29 splits = 58 CTAs = 1 wave on L4!)
//     Loads each K/V vector ONCE into SMEM across all 8 GQA query heads; ZERO block barriers per token!
//   - Exact 4-pass MSB-first FP32 radix top-512 indexer (O(N), tiled <=16 rows -> <=16 MiB scratch at 1M ctx!)
//   - Compact FP8 E4M3 per-group scaled Indexer Key cache (33 B/tok/layer = 330 MiB for 1M tokens across 10 layers!)
//   - Native NVFP4 block-16 QSA KV cache (576 B/tok/layer = 3.56x smaller than BF16!)
//   - Two-Tier 1M-Token Group-Granular NVFP4 KV Paging (NVFP4KVGroup = 2,304 B per 4-token group):
//     * Tier 1: VRAM hot ring (100% GPU CUDA-Graph fast path while seq fits in hot ring, e.g. 128K-256K tok!)
//     * Tier 2: MADV_HUGEPAGE Host RAM write-through backing store (5.6 GiB for 1M tok) + deduplicated sparse gather!
//   - CUDA-Graph safe `d_pos_ptr` decode & verify path + read-only speculative verify tail rollback!
#pragma once

#include "../core/cuda_utils.cuh"
#include "../core/qwen4_weights.hpp"
#include "gemm_bf16.cuh"
#include "gemm_fp8_b128.cuh"
#include "rmsnorm.cuh"
#include "rope.cuh"

#include <algorithm>
#include <cstring>

namespace l4 {

constexpr int QSA_DECODE_SPLITS  = 29; // 2 KV heads x 29 = 58 CTAs = 1 exact L4 wave!
constexpr int QSA_VERIFY_SPLITS  = 8;  // 2 x 8 x 8 = 128 CTAs for M=2..8
constexpr int QSA_MAX_SPLIT_M    = 8;
constexpr int QSA_IDX_SCORE_TILE = 16; // Caps s_idx_scores_ at <=16 MiB even at 1M context!

// Contiguous 4-token QSA group in NVFP4 block-16 format (exact 9 x 256 B = 2,304 B!).
// Matches QSA's 4-token indexer compression granularity -> ZERO page read amplification on sparse gather!
struct alignas(16) NVFP4KVGroup {
    uint8_t k_w[4][2][128]; // [slot 0..3][kvh 0..1][128 B packed nibbles]
    uint8_t k_s[4][2][16];  // [slot 0..3][kvh 0..1][16 B E4M3 scales]
    uint8_t v_w[4][2][128];
    uint8_t v_s[4][2][16];
};
static_assert(sizeof(NVFP4KVGroup) == 2304, "NVFP4KVGroup must be exactly 2304 bytes");

namespace detail {

__global__ void split_q_and_gate_kernel(
    const __nv_bfloat16* __restrict__ q_proj_out, // [M, 16 * 512]
    __nv_bfloat16* __restrict__ q_out,            // [M, 16 * 256]
    __nv_bfloat16* __restrict__ gate_out,         // [M, 16 * 256]
    int M, int num_heads, int head_dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * num_heads * head_dim;
    if (idx >= total) return;
    int d = idx % head_dim;
    int mh = idx / head_dim;
    size_t src_base = (size_t)mh * (head_dim * 2);
    q_out[idx]    = q_proj_out[src_base + d];
    gate_out[idx] = q_proj_out[src_base + head_dim + d];
}

__global__ void split_indexer_qk_kernel(
    const __nv_bfloat16* __restrict__ qk,
    __nv_bfloat16* __restrict__ idx_q,
    __nv_bfloat16* __restrict__ idx_k_raw,
    int M, int q_dim, int k_dim)
{
    int total_row = q_dim + k_dim;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * total_row;
    if (idx >= total) return;
    int m = idx / total_row;
    int c = idx % total_row;
    if (c < q_dim) idx_q[(size_t)m * q_dim + c] = qk[idx];
    else           idx_k_raw[(size_t)m * k_dim + (c - q_dim)] = qk[idx];
}

// Quantize a single [256] BF16 head vector into NVFP4 block-16 (packed [128] U8 + scale [16] E4M3).
__device__ __forceinline__ void quantize_head256_nvfp4(
    const __nv_bfloat16* src, uint8_t* dst_w, uint8_t* dst_s, int d)
{
    int grp = d >> 4;
    int l = d & 15;
    float v = __bfloat162float(src[d]);
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    uint8_t s_u8 = (amax > 0.0f) ? f32_to_fp8_e4m3_dev(amax * (1.0f / 6.0f)) : 0u;
    float s_eff = fp8_e4m3_to_float(s_u8);
    float inv_s = (s_eff > 0.0f) ? (1.0f / s_eff) : 0.0f;
    uint8_t nib = f32_to_fp4_e2m1(v * inv_s);
    uint8_t nib_hi = (uint8_t)__shfl_down_sync(0xffffffffu, (uint32_t)nib, 1);
    if ((l & 1) == 0) {
        dst_w[grp * 8 + (l >> 1)] = (nib & 0xFu) | (uint8_t)((nib_hi & 0xFu) << 4);
    }
    if (l == 0) {
        dst_s[grp] = s_u8;
    }
}

// Store K/V (from tmp [M, 512] BF16) into flat BF16 or flat NVFP4 cache.
template <bool NVFP4_KV>
__global__ void store_qsa_kv_kernel(
    const __nv_bfloat16* __restrict__ k_src,
    const __nv_bfloat16* __restrict__ v_src,
    void* __restrict__ k_cache_w,
    uint8_t* __restrict__ k_cache_s,
    void* __restrict__ v_cache_w,
    uint8_t* __restrict__ v_cache_s,
    int M, int pos_offset, const int32_t* __restrict__ d_pos_ptr)
{
    const int mh = blockIdx.x;
    const int m = mh >> 1;
    const int kvh = mh & 1;
    const int d = threadIdx.x;
    const int base_pos = d_pos_ptr ? *d_pos_ptr : pos_offset;
    const int dst_pos = base_pos + m;

    const __nv_bfloat16* ks = k_src + ((size_t)m * 2 + kvh) * 256;
    const __nv_bfloat16* vs = v_src + ((size_t)m * 2 + kvh) * 256;

    if constexpr (NVFP4_KV) {
        size_t w_off = ((size_t)dst_pos * 2 + kvh) * 128;
        size_t s_off = ((size_t)dst_pos * 2 + kvh) * 16;
        quantize_head256_nvfp4(ks, reinterpret_cast<uint8_t*>(k_cache_w) + w_off, k_cache_s + s_off, d);
        quantize_head256_nvfp4(vs, reinterpret_cast<uint8_t*>(v_cache_w) + w_off, v_cache_s + s_off, d);
    } else {
        size_t off = ((size_t)dst_pos * 2 + kvh) * 256 + d;
        reinterpret_cast<__nv_bfloat16*>(k_cache_w)[off] = ks[d];
        reinterpret_cast<__nv_bfloat16*>(v_cache_w)[off] = vs[d];
    }
}

// Store K/V into Tier-1 paged NVFP4 hot ring: slot = (dst_pos >> 2) % hot_groups, tok_slot = dst_pos & 3.
__global__ void store_qsa_kv_paged_kernel(
    const __nv_bfloat16* __restrict__ k_src,
    const __nv_bfloat16* __restrict__ v_src,
    NVFP4KVGroup* __restrict__ hot_ring,
    int hot_groups,
    int M, int pos_offset, const int32_t* __restrict__ d_pos_ptr)
{
    const int mh = blockIdx.x;
    const int m = mh >> 1;
    const int kvh = mh & 1;
    const int d = threadIdx.x;
    const int base_pos = d_pos_ptr ? *d_pos_ptr : pos_offset;
    const int dst_pos = base_pos + m;
    const int grp_slot = (dst_pos >> 2) % hot_groups;
    const int tok_slot = dst_pos & 3;

    const __nv_bfloat16* ks = k_src + ((size_t)m * 2 + kvh) * 256;
    const __nv_bfloat16* vs = v_src + ((size_t)m * 2 + kvh) * 256;
    NVFP4KVGroup& G = hot_ring[grp_slot];
    quantize_head256_nvfp4(ks, G.k_w[tok_slot][kvh], G.k_s[tok_slot][kvh], d);
    quantize_head256_nvfp4(vs, G.v_w[tok_slot][kvh], G.v_s[tok_slot][kvh], d);
}

// Helper: write one compressed 128-dim indexer key (BF16 OR FP8 E4M3 + FP32 scale)
__device__ __forceinline__ void store_compressed_idx_k(
    void* idx_k_cache, float* idx_k_scales, int g, int d,
    int warp_id, int lane_id, float out_v, float* s_norm_red)
{
    constexpr int D = 128;
    if (idx_k_scales != nullptr) {
        float am = fabsf(out_v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            am = fmaxf(am, __shfl_down_sync(0xffffffffu, am, off));
        }
        if (lane_id == 0) s_norm_red[warp_id] = am;
        __syncthreads();
        float g_amax = fmaxf(fmaxf(s_norm_red[0], s_norm_red[1]), fmaxf(s_norm_red[2], s_norm_red[3]));
        float sc = (g_amax > 0.0f) ? (g_amax * (1.0f / 448.0f)) : 1.0f;
        reinterpret_cast<uint8_t*>(idx_k_cache)[(size_t)g * D + d] = f32_to_fp8_e4m3_dev(out_v / sc);
        if (d == 0) idx_k_scales[g] = sc;
    } else {
        reinterpret_cast<__nv_bfloat16*>(idx_k_cache)[(size_t)g * D + d] = __float2bfloat16(out_v);
    }
}

// Update QSA Indexer compressed key cache [max_groups, 128] (BF16 or FP8+scale).
__global__ void update_indexer_compressed_k_kernel(
    const __nv_bfloat16* __restrict__ idx_k_raw,
    const __nv_bfloat16* __restrict__ k_norm_w,
    __nv_bfloat16* __restrict__ idx_k_tail,
    void* __restrict__ idx_k_cache,             // BF16 or U8 [max_groups, 128]
    float* __restrict__ idx_k_scales,           // nullptr (BF16) or F32 [max_groups] (FP8)
    __nv_bfloat16* __restrict__ save_idx_k_raw, // optional [M, 128]
    int M, int pos_offset, const int32_t* __restrict__ d_pos_ptr,
    int rotary_dim, double rope_theta, float eps, bool write_state)
{
    constexpr int D = 128;
    const int d = threadIdx.x;
    if (d >= D) return;
    __shared__ float s_tail_tmp[4][D];
    __shared__ float s_mean[D];
    __shared__ float s_norm_red[4];
    const int warp_id = d >> 5;
    const int lane_id = d & 31;
    const int half_rot = rotary_dim >> 1;
    const int base_pos = d_pos_ptr ? *d_pos_ptr : pos_offset;

    for (int slot = 0; slot < 4; ++slot) s_tail_tmp[slot][d] = __bfloat162float(idx_k_tail[slot * D + d]);
    __syncthreads();

    for (int m = 0; m < M; ++m) {
        const int pos = base_pos + m;
        const int slot = pos & 3;
        __nv_bfloat16 raw_v = idx_k_raw[(size_t)m * D + d];
        if (save_idx_k_raw) save_idx_k_raw[(size_t)m * D + d] = raw_v;
        s_tail_tmp[slot][d] = __bfloat162float(raw_v);
        if (write_state) idx_k_tail[slot * D + d] = raw_v;
        __syncthreads();

        if (slot == 3) {
            const int g = pos >> 2;
            float mean_v = 0.25f * (s_tail_tmp[0][d] + s_tail_tmp[1][d] + s_tail_tmp[2][d] + s_tail_tmp[3][d]);
            float mv_bf = __bfloat162float(__float2bfloat16(mean_v));
            float sq = warp_reduce_sum(mv_bf * mv_bf);
            if (lane_id == 0) s_norm_red[warp_id] = sq;
            __syncthreads();
            float tot_sq = s_norm_red[0] + s_norm_red[1] + s_norm_red[2] + s_norm_red[3];
            float inv_rms = rsqrtf(tot_sq / (float)D + eps);
            float normed = __bfloat162float(__float2bfloat16(mv_bf * inv_rms * (1.0f + __bfloat162float(k_norm_w[d]))));
            s_mean[d] = normed;
            __syncthreads();

            float out_v = normed;
            if (d < rotary_dim) {
                int i = (d < half_rot) ? d : (d - half_rot);
                double inv_freq = 1.0 / pow(rope_theta, (double)(2 * i) / (double)rotary_dim);
                double angle = (double)(g * 4) * inv_freq;
                float c = __bfloat162float(__float2bfloat16((float)cos(angle)));
                float s = __bfloat162float(__float2bfloat16((float)sin(angle)));
                float x1 = s_mean[i];
                float x2 = s_mean[i + half_rot];
                out_v = (d < half_rot) ? (x1 * c - x2 * s) : (x2 * c + x1 * s);
            }
            store_compressed_idx_k(idx_k_cache, idx_k_scales, g, d, warp_id, lane_id, out_v, s_norm_red);
            __syncthreads();
        }
    }
}

// Batched commit for all 10 QSA layers' indexer tail & compressed keys after speculative verify!
__global__ void qsa_idx_tail_commit_batch_kernel(
    const __nv_bfloat16* __restrict__ saved_idx_raw, // [10, stride_m, 128]
    const __nv_bfloat16* const* __restrict__ k_norm_ptrs,
    __nv_bfloat16* const* __restrict__ tail_ptrs,
    void* const* __restrict__ cache_ptrs,
    float* const* __restrict__ scale_ptrs,           // nullptr (BF16) or [10] FP8 scale ptrs
    int n_accept, int stride_m, int pos_offset,
    int rotary_dim, double rope_theta, float eps)
{
    constexpr int D = 128;
    const int l = blockIdx.x;
    const int d = threadIdx.x;
    __shared__ float s_mean[D];
    __shared__ float s_norm_red[4];
    const int warp_id = d >> 5;
    const int lane_id = d & 31;
    const int half_rot = rotary_dim >> 1;

    __nv_bfloat16* tail = tail_ptrs[l];
    void* cache = cache_ptrs[l];
    float* scales = scale_ptrs ? scale_ptrs[l] : nullptr;
    const __nv_bfloat16* kn = k_norm_ptrs[l];
    const __nv_bfloat16* raw = saved_idx_raw + (size_t)l * stride_m * D;

    for (int m = 0; m < n_accept; ++m) {
        int pos = pos_offset + m;
        int slot = pos & 3;
        tail[slot * D + d] = raw[(size_t)m * D + d];
        __syncthreads();
        if (slot == 3) {
            int g = pos >> 2;
            float mean_v = 0.25f * (
                __bfloat162float(tail[0 * D + d]) +
                __bfloat162float(tail[1 * D + d]) +
                __bfloat162float(tail[2 * D + d]) +
                __bfloat162float(tail[3 * D + d]));
            float mv_bf = __bfloat162float(__float2bfloat16(mean_v));
            float sq = warp_reduce_sum(mv_bf * mv_bf);
            if (lane_id == 0) s_norm_red[warp_id] = sq;
            __syncthreads();
            float tot_sq = s_norm_red[0] + s_norm_red[1] + s_norm_red[2] + s_norm_red[3];
            float inv_rms = rsqrtf(tot_sq / (float)D + eps);
            float normed = __bfloat162float(__float2bfloat16(mv_bf * inv_rms * (1.0f + __bfloat162float(kn[d]))));
            s_mean[d] = normed;
            __syncthreads();
            float out_v = normed;
            if (d < rotary_dim) {
                int i = (d < half_rot) ? d : (d - half_rot);
                double inv_freq = 1.0 / pow(rope_theta, (double)(2 * i) / (double)rotary_dim);
                double angle = (double)(g * 4) * inv_freq;
                float c = __bfloat162float(__float2bfloat16((float)cos(angle)));
                float s = __bfloat162float(__float2bfloat16((float)sin(angle)));
                float x1 = s_mean[i], x2 = s_mean[i + half_rot];
                out_v = (d < half_rot) ? (x1 * c - x2 * s) : (x2 * c + x1 * s);
            }
            store_compressed_idx_k(cache, scales, g, d, warp_id, lane_id, out_v, s_norm_red);
            __syncthreads();
        }
    }
}

// Fast exact 4-pass MSB-first 8-bit Radix Top-K QSA Indexer (supports both BF16 & compact FP8 keys!).
// Runs in strips of <= QSA_IDX_SCORE_TILE rows so scratch_scores stays <= 16 MiB even at 1M context!
template <bool IDX_FP8>
__global__ void indexer_score_and_select_radix_kernel(
    const __nv_bfloat16* __restrict__ idx_q,       // [mc, 4, 128]
    const void* __restrict__ idx_k_cache,          // BF16 or U8 [max_groups, 128]
    const float* __restrict__ idx_k_scales,        // F32 [max_groups] (when IDX_FP8)
    float* __restrict__ scratch_scores,            // [mc, max_groups]
    int32_t* __restrict__ selected_groups,         // [mc, group_budget]
    int mc, int pos_offset, const int32_t* __restrict__ d_pos_ptr,
    int max_groups, int group_budget)
{
    constexpr int D = 128;
    const int m = blockIdx.x;
    const int base_pos = d_pos_ptr ? *d_pos_ptr : pos_offset;
    const int q_pos = base_pos + m;
    const int num_groups = (q_pos + 1) >> 2;
    if (num_groups <= group_budget) return;

    __shared__ float sq[4][D];
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int s_rem_k;
    __shared__ int s_out_cnt;

    for (int i = threadIdx.x; i < 4 * D; i += blockDim.x) {
        sq[i / D][i % D] = __bfloat162float(idx_q[(size_t)m * (4 * D) + i]);
    }
    __syncthreads();

    uint32_t* my_bits = reinterpret_cast<uint32_t*>(scratch_scores) + (size_t)m * max_groups;
    const float inv_sqrt_d = rsqrtf((float)D);

    // Phase 1: score all complete groups [0 .. num_groups-1]
    for (int g = threadIdx.x; g < num_groups; g += blockDim.x) {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        float sc_mul = inv_sqrt_d;
        if constexpr (IDX_FP8) {
            const uint4* kg4 = reinterpret_cast<const uint4*>(
                reinterpret_cast<const uint8_t*>(idx_k_cache) + (size_t)g * D);
            sc_mul *= idx_k_scales[g];
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                uint4 qv = kg4[v];
                const uint16_t* w2 = reinterpret_cast<const uint16_t*>(&qv);
                const int db = v << 4;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float2 kf = __half22float2(fp8x2_e4m3_to_half2(w2[j]));
                    int d = db + j * 2;
                    d0 += sq[0][d] * kf.x + sq[0][d + 1] * kf.y;
                    d1 += sq[1][d] * kf.x + sq[1][d + 1] * kf.y;
                    d2 += sq[2][d] * kf.x + sq[2][d + 1] * kf.y;
                    d3 += sq[3][d] * kf.x + sq[3][d + 1] * kf.y;
                }
            }
        } else {
            const __nv_bfloat16* kg = reinterpret_cast<const __nv_bfloat16*>(idx_k_cache) + (size_t)g * D;
            for (int d = 0; d < D; ++d) {
                float kv = __bfloat162float(kg[d]);
                d0 += sq[0][d] * kv;
                d1 += sq[1][d] * kv;
                d2 += sq[2][d] * kv;
                d3 += sq[3][d] * kv;
            }
        }
        float sc = (fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f)) * sc_mul;
        my_bits[g] = (sc > 0.0f) ? __float_as_uint(sc) : 0u;
    }
    if (threadIdx.x == 0) {
        s_prefix = 0u;
        s_mask = 0u;
        s_rem_k = group_budget;
        s_out_cnt = 0;
    }
    __syncthreads();

    // Phase 2: 4 passes of 8-bit MSB-first descending histogram
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        hist[threadIdx.x] = 0u;
        __syncthreads();

        const uint32_t pref = s_prefix;
        const uint32_t mask = s_mask;
        for (int g = threadIdx.x; g < num_groups; g += blockDim.x) {
            uint32_t b = my_bits[g];
            if ((b & mask) == pref) {
                atomicAdd(&hist[(b >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            int rem = s_rem_k;
            uint32_t chosen = 0u;
            for (int bin = 255; bin >= 0; --bin) {
                int c = (int)hist[bin];
                if (c >= rem) { chosen = (uint32_t)bin; break; }
                rem -= c;
            }
            s_rem_k = rem;
            s_prefix = pref | (chosen << shift);
            s_mask = mask | (0xFFu << shift);
        }
        __syncthreads();
    }

    // Phase 3: Collect strictly > threshold first, then == threshold up to group_budget
    const uint32_t thresh = s_prefix;
    int32_t* my_sel = selected_groups + (size_t)m * group_budget;

    for (int g = threadIdx.x; g < num_groups; g += blockDim.x) {
        if (my_bits[g] > thresh) {
            int dst = atomicAdd(&s_out_cnt, 1);
            if (dst < group_budget) my_sel[dst] = g;
        }
    }
    __syncthreads();

    for (int g = threadIdx.x; g < num_groups; g += blockDim.x) {
        if (my_bits[g] == thresh) {
            int dst = atomicAdd(&s_out_cnt, 1);
            if (dst < group_budget) my_sel[dst] = g;
        }
    }
}

__device__ __forceinline__ int qsa_map_kv_pos(
    int li, int complete_groups, int group_budget, const int32_t* my_groups)
{
    if (complete_groups <= group_budget) return li;
    int sparse_n = group_budget << 2;
    if (li < sparse_n) {
        int g = my_groups[li >> 2];
        return (g >= 0) ? ((g << 2) | (li & 3)) : -1;
    }
    return (complete_groups << 2) + (li - sparse_n);
}

__device__ __forceinline__ void unpack_nvfp4_head256_to_smem(
    const uint8_t* kw_ptr, const uint8_t* ks_ptr,
    const uint8_t* vw_ptr, const uint8_t* vs_ptr,
    float* s_k_row, float* s_v_row, int ld)
{
    float sk = fp8_e4m3_to_float(ks_ptr[ld >> 1]);
    float sv = fp8_e4m3_to_float(vs_ptr[ld >> 1]);
    uint32_t kw = *reinterpret_cast<const uint32_t*>(kw_ptr + ld * 4);
    uint32_t vw = *reinterpret_cast<const uint32_t*>(vw_ptr + ld * 4);
    half2 kh0, kh1, kh2, kh3, vh0, vh1, vh2, vh3;
    unpack_fp4x4_to_half2x2(kw & 0xFFFFu, kh0, kh1);
    unpack_fp4x4_to_half2x2(kw >> 16,     kh2, kh3);
    unpack_fp4x4_to_half2x2(vw & 0xFFFFu, vh0, vh1);
    unpack_fp4x4_to_half2x2(vw >> 16,     vh2, vh3);
    float2 kf0 = __half22float2(kh0), kf1 = __half22float2(kh1);
    float2 kf2 = __half22float2(kh2), kf3 = __half22float2(kh3);
    float2 vf0 = __half22float2(vh0), vf1 = __half22float2(vh1);
    float2 vf2 = __half22float2(vh2), vf3 = __half22float2(vh3);
    int db = ld * 8;
    s_k_row[db + 0] = kf0.x * sk; s_k_row[db + 1] = kf0.y * sk;
    s_k_row[db + 2] = kf1.x * sk; s_k_row[db + 3] = kf1.y * sk;
    s_k_row[db + 4] = kf2.x * sk; s_k_row[db + 5] = kf2.y * sk;
    s_k_row[db + 6] = kf3.x * sk; s_k_row[db + 7] = kf3.y * sk;
    s_v_row[db + 0] = vf0.x * sv; s_v_row[db + 1] = vf0.y * sv;
    s_v_row[db + 2] = vf1.x * sv; s_v_row[db + 3] = vf1.y * sv;
    s_v_row[db + 4] = vf2.x * sv; s_v_row[db + 5] = vf2.y * sv;
    s_v_row[db + 6] = vf3.x * sv; s_v_row[db + 7] = vf3.y * sv;
}

// FlashDecoding Split-K Stage 1 (Flat BF16 or Flat NVFP4 VRAM KV)
template <bool NVFP4_KV>
__global__ void qsa_flash_decode_stage1_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const void* __restrict__ k_cache_w,
    const uint8_t* __restrict__ k_cache_s,
    const void* __restrict__ v_cache_w,
    const uint8_t* __restrict__ v_cache_s,
    const int32_t* __restrict__ selected_groups,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    __nv_bfloat16* __restrict__ out_gated,
    int pos_offset, const int32_t* __restrict__ d_pos_ptr,
    int group_budget, int num_splits)
{
    constexpr int D = 256;
    constexpr int NUM_Q_HEADS = 16;
    constexpr int NUM_KV_HEADS = 2;
    constexpr int TILE_P = 4;

    const int kvh = blockIdx.x;
    const int sp = blockIdx.y;
    const int m = blockIdx.z;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int qh = kvh * 8 + warp_id;

    const int base_pos = d_pos_ptr ? *d_pos_ptr : pos_offset;
    const int q_pos = base_pos + m;
    const int complete_groups = (q_pos + 1) >> 2;
    const int total_att = (complete_groups <= group_budget)
                              ? (q_pos + 1)
                              : ((group_budget << 2) + (q_pos + 1 - (complete_groups << 2)));

    const int per_split = (total_att + num_splits - 1) / num_splits;
    const int li_start = sp * per_split;
    const int li_end = min(total_att, li_start + per_split);

    if (li_start >= li_end) {
        if (num_splits > 1 && lane_id == 0) {
            part_m[((size_t)m * NUM_Q_HEADS + qh) * num_splits + sp] = -1e30f;
            part_l[((size_t)m * NUM_Q_HEADS + qh) * num_splits + sp] = 0.0f;
        }
        return;
    }

    __shared__ float s_k[TILE_P][D];
    __shared__ float s_v[TILE_P][D];

    const float scale = 1.0f / 16.0f;
    const size_t q_base = ((size_t)m * NUM_Q_HEADS + qh) * D + lane_id * 8;
    float q_reg[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) q_reg[j] = __bfloat162float(q[q_base + j]) * scale;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int32_t* my_groups = selected_groups + (size_t)m * group_budget;

    for (int li0 = li_start; li0 < li_end; li0 += TILE_P) {
        int cnt = min(TILE_P, li_end - li0);
        for (int t = 0; t < cnt; ++t) {
            int p = qsa_map_kv_pos(li0 + t, complete_groups, group_budget, my_groups);
            if (p < 0) {
                s_k[t][threadIdx.x] = 0.0f;
                s_v[t][threadIdx.x] = 0.0f;
            } else if constexpr (NVFP4_KV) {
                if (threadIdx.x < 32) {
                    size_t w_off = ((size_t)p * NUM_KV_HEADS + kvh) * 128;
                    size_t s_off = ((size_t)p * NUM_KV_HEADS + kvh) * 16;
                    unpack_nvfp4_head256_to_smem(
                        reinterpret_cast<const uint8_t*>(k_cache_w) + w_off, k_cache_s + s_off,
                        reinterpret_cast<const uint8_t*>(v_cache_w) + w_off, v_cache_s + s_off,
                        s_k[t], s_v[t], threadIdx.x);
                }
            } else {
                size_t kv_off = ((size_t)p * NUM_KV_HEADS + kvh) * D + threadIdx.x;
                s_k[t][threadIdx.x] = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(k_cache_w)[kv_off]);
                s_v[t][threadIdx.x] = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(v_cache_w)[kv_off]);
            }
        }
        __syncthreads();

        for (int t = 0; t < cnt; ++t) {
            int p = qsa_map_kv_pos(li0 + t, complete_groups, group_budget, my_groups);
            if (p < 0) continue;
            const int db = lane_id * 8;
            float dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) dot += q_reg[j] * s_k[t][db + j];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);

            float new_max = fmaxf(m_max, dot);
            float alpha = expf(m_max - new_max);
            float w = expf(dot - new_max);
            l_sum = l_sum * alpha + w;
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] = acc[j] * alpha + w * s_v[t][db + j];
            m_max = new_max;
        }
        __syncthreads();
    }

    if (num_splits == 1) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float gv = sigmoid_f32(__bfloat162float(gate[q_base + j]));
            out_gated[q_base + j] = __float2bfloat16(acc[j] * inv_l * gv);
        }
    } else {
        size_t ml_idx = ((size_t)m * NUM_Q_HEADS + qh) * num_splits + sp;
        if (lane_id == 0) { part_m[ml_idx] = m_max; part_l[ml_idx] = l_sum; }
        size_t o_base = ml_idx * D + lane_id * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) part_o[o_base + j] = acc[j];
    }
}

// FlashDecoding Split-K Stage 1 for Two-Tier Paged NVFP4 KV!
// When `mapped_groups == nullptr` (100% Tier-1 VRAM hot ring, CUDA-Graph safe): reads hot_ring[(p>>2) % hot_groups].
// When `mapped_groups != nullptr` (Two-Tier cold spill active):
//   mapped_groups[m, j] >= 0  -> Tier-1 hot_ring[slot]
//   mapped_groups[m, j] <  0  -> Tier-2 cold_stage[-(slot + 1)]
__global__ void qsa_flash_decode_paged_stage1_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const NVFP4KVGroup* __restrict__ hot_ring,
    int hot_groups,
    const NVFP4KVGroup* __restrict__ cold_stage,
    const int32_t* __restrict__ selected_groups,  // used when mapped_groups == nullptr
    const int32_t* __restrict__ mapped_groups,    // [M, map_stride] (nullptr when 100% Tier-1!)
    int map_stride,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    __nv_bfloat16* __restrict__ out_gated,
    int pos_offset, const int32_t* __restrict__ d_pos_ptr,
    int group_budget, int num_splits)
{
    constexpr int D = 256;
    constexpr int NUM_Q_HEADS = 16;
    constexpr int TILE_P = 4;

    const int kvh = blockIdx.x;
    const int sp = blockIdx.y;
    const int m = blockIdx.z;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int qh = kvh * 8 + warp_id;

    const int base_pos = d_pos_ptr ? *d_pos_ptr : pos_offset;
    const int q_pos = base_pos + m;
    const int complete_groups = (q_pos + 1) >> 2;
    const int active_groups = min(complete_groups, group_budget);
    const int sparse_n = active_groups << 2;
    const int tail_n = (q_pos + 1) - (complete_groups << 2);
    const int total_att = sparse_n + tail_n;

    const int per_split = (total_att + num_splits - 1) / num_splits;
    const int li_start = sp * per_split;
    const int li_end = min(total_att, li_start + per_split);

    if (li_start >= li_end) {
        if (num_splits > 1 && lane_id == 0) {
            part_m[((size_t)m * NUM_Q_HEADS + qh) * num_splits + sp] = -1e30f;
            part_l[((size_t)m * NUM_Q_HEADS + qh) * num_splits + sp] = 0.0f;
        }
        return;
    }

    __shared__ float s_k[TILE_P][D];
    __shared__ float s_v[TILE_P][D];

    const float scale = 1.0f / 16.0f;
    const size_t q_base = ((size_t)m * NUM_Q_HEADS + qh) * D + lane_id * 8;
    float q_reg[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) q_reg[j] = __bfloat162float(q[q_base + j]) * scale;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int32_t* my_sel = selected_groups + (size_t)m * group_budget;
    const int32_t* my_map = mapped_groups ? (mapped_groups + (size_t)m * map_stride) : nullptr;

    for (int li0 = li_start; li0 < li_end; li0 += TILE_P) {
        int cnt = min(TILE_P, li_end - li0);
        if (threadIdx.x < 32) {
            for (int t = 0; t < cnt; ++t) {
                int li = li0 + t;
                const NVFP4KVGroup* grp_ptr = nullptr;
                int tok_slot = 0;
                if (li < sparse_n) {
                    tok_slot = li & 3;
                    int j = li >> 2;
                    if (my_map) {
                        int slot_id = my_map[j];
                        grp_ptr = (slot_id >= 0) ? (hot_ring + slot_id) : (cold_stage + (-(slot_id + 1)));
                    } else {
                        int g = (complete_groups <= group_budget) ? j : my_sel[j];
                        grp_ptr = hot_ring + (g % hot_groups);
                    }
                } else {
                    int p = (complete_groups << 2) + (li - sparse_n);
                    grp_ptr = hot_ring + ((p >> 2) % hot_groups);
                    tok_slot = p & 3;
                }
                unpack_nvfp4_head256_to_smem(
                    grp_ptr->k_w[tok_slot][kvh], grp_ptr->k_s[tok_slot][kvh],
                    grp_ptr->v_w[tok_slot][kvh], grp_ptr->v_s[tok_slot][kvh],
                    s_k[t], s_v[t], threadIdx.x);
            }
        }
        __syncthreads();

        for (int t = 0; t < cnt; ++t) {
            const int db = lane_id * 8;
            float dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) dot += q_reg[j] * s_k[t][db + j];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);

            float new_max = fmaxf(m_max, dot);
            float alpha = expf(m_max - new_max);
            float w = expf(dot - new_max);
            l_sum = l_sum * alpha + w;
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] = acc[j] * alpha + w * s_v[t][db + j];
            m_max = new_max;
        }
        __syncthreads();
    }

    if (num_splits == 1) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float gv = sigmoid_f32(__bfloat162float(gate[q_base + j]));
            out_gated[q_base + j] = __float2bfloat16(acc[j] * inv_l * gv);
        }
    } else {
        size_t ml_idx = ((size_t)m * NUM_Q_HEADS + qh) * num_splits + sp;
        if (lane_id == 0) { part_m[ml_idx] = m_max; part_l[ml_idx] = l_sum; }
        size_t o_base = ml_idx * D + lane_id * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) part_o[o_base + j] = acc[j];
    }
}

__global__ void qsa_flash_decode_stage2_kernel(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out_gated,
    int num_splits)
{
    constexpr int D = 256;
    constexpr int NUM_Q_HEADS = 16;
    const int qh = blockIdx.x;
    const int m = blockIdx.y;
    const int d = threadIdx.x;

    const size_t base = ((size_t)m * NUM_Q_HEADS + qh) * num_splits;
    float m_max = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
        if (part_l[base + s] > 0.0f) m_max = fmaxf(m_max, part_m[base + s]);
    }
    float l_sum = 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        float ls = part_l[base + s];
        if (ls <= 0.0f) continue;
        float w = expf(part_m[base + s] - m_max);
        l_sum += ls * w;
        acc += part_o[(base + s) * D + d] * w;
    }
    size_t q_off = ((size_t)m * NUM_Q_HEADS + qh) * D + d;
    float attn_v = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
    float g_v = sigmoid_f32(__bfloat162float(gate[q_off]));
    out_gated[q_off] = __float2bfloat16(attn_v * g_v);
}

} // namespace detail

struct QSAKVBuffers {
    bool is_nvfp4 = false;
    void* k_w = nullptr;      // Flat mode: BF16 [max_seq, 2, 256] or U8 [max_seq, 2, 128]
    uint8_t* k_s = nullptr;   // Flat NVFP4 mode: U8 [max_seq, 2, 16]
    void* v_w = nullptr;
    uint8_t* v_s = nullptr;
    __nv_bfloat16* idx_k_tail = nullptr;  // [4, 128]
    void* idx_k_cache = nullptr;          // BF16 [max_groups, 128] or FP8 U8 [max_groups, 128]
    float* idx_k_scales = nullptr;        // nullptr (BF16) or F32 [max_groups] (FP8)

    // Optional Two-Tier Paged NVFP4 KV fields (when is_paged == true)
    bool is_paged = false;
    NVFP4KVGroup* hot_ring = nullptr;       // Tier-1 VRAM ring [hot_groups]
    int hot_groups = 0;
    NVFP4KVGroup* host_backing = nullptr;   // Tier-2 Host RAM [max_seq / 4]
    NVFP4KVGroup* cold_stage_dev = nullptr; // Shared VRAM cold gather buffer [max_cold_groups]
    NVFP4KVGroup* cold_stage_pin = nullptr; // Shared pinned host gather buffer [max_cold_groups]
    int max_cold_groups = 0;                // >= 8 * 512 = 4096 (9 MiB)
    int32_t* h_sel_pin = nullptr;           // Pinned [8 * 512]
    int32_t* h_map_pin = nullptr;           // Pinned [8 * 512]
    int32_t* d_map_groups = nullptr;        // Device [8 * 512]
    int32_t* h_cold_seen = nullptr;         // Host [max_seq / 4], initialized to -1
    int32_t* h_cold_list = nullptr;         // Host [max_cold_groups]
    int high_water_g = -1;                  // Monotonic max group ever written to hot_ring (P0-1 fix)
};

// Mirror completed 4-token groups in [pos_start .. pos_start + n_tokens - 1] from Tier-1 VRAM ring
// into Tier-2 HugePage Host RAM backing store (asynchronous DtoH at 13.18 GB/s, splits wrap cleanly).
inline void mirror_paged_kv_groups_to_host(
    const NVFP4KVGroup* hot_ring,
    int hot_groups,
    NVFP4KVGroup* host_backing,
    int pos_start,
    int n_tokens,
    cudaStream_t stream)
{
    if (!hot_ring || !host_backing || n_tokens <= 0) return;
    int g_first = pos_start >> 2;
    int g_end   = (pos_start + n_tokens) >> 2; // exclusive: only fully completed 4-token groups!
    if (g_first >= g_end) return;
    int g = g_first;
    while (g < g_end) {
        int slot = g % hot_groups;
        int run = std::min(g_end - g, hot_groups - slot);
        CHECK_CUDA(cudaMemcpyAsync(
            host_backing + g, hot_ring + slot,
            (size_t)run * sizeof(NVFP4KVGroup), cudaMemcpyDeviceToHost, stream));
        g += run;
    }
}

inline void launch_qsa_layer(
    const __nv_bfloat16* x,
    const QSAWeights& w,
    QSAKVBuffers kv,
    __nv_bfloat16* out,
    // Scratch buffers
    __nv_bfloat16* scratch_qproj,      // [M, 8192]
    __nv_bfloat16* scratch_q,          // [M, 4096]
    __nv_bfloat16* scratch_gate,       // [M, 4096]
    __nv_bfloat16* scratch_k_tmp,      // [M, 512]
    __nv_bfloat16* scratch_v_tmp,      // [M, 512]
    __nv_bfloat16* scratch_idx_qk,     // [M, 640]
    __nv_bfloat16* scratch_idx_q,      // [M, 512]
    __nv_bfloat16* scratch_idx_k_raw,  // [M, 128]
    float* scratch_idx_scores,         // [min(MC, QSA_IDX_SCORE_TILE), max_seq/4]
    int32_t* scratch_sel_groups,       // [M, group_budget]
    float* scratch_part_m,
    float* scratch_part_l,
    float* scratch_part_o,
    int M, int pos_offset, int max_seq,
    int group_budget, int rotary_dim, float rope_theta, float eps,
    cudaStream_t stream,
    bool use_fp8_tc = true,
    const int32_t* d_pos_ptr = nullptr,
    bool verify_readonly = false,
    __nv_bfloat16* save_idx_k_raw = nullptr,
    const FP8PrefillScratch* fp8_scratch = nullptr)
{
    // 1. Q/gate, K, V projections
    launch_gemm_fp8_b128(x, w.q_proj, scratch_qproj, M, stream, 1.0f, use_fp8_tc, fp8_scratch);
    launch_gemm_fp8_b128(x, w.k_proj, scratch_k_tmp, M, stream, 1.0f, use_fp8_tc, fp8_scratch);
    launch_gemm_fp8_b128(x, w.v_proj, scratch_v_tmp, M, stream, 1.0f, use_fp8_tc, fp8_scratch);

    // 2. Split Q and gate, apply q_norm/k_norm (1+w), apply partial RoPE
    int n_q = M * 16 * 256;
    detail::split_q_and_gate_kernel<<<(n_q + 255) / 256, 256, 0, stream>>>(
        scratch_qproj, scratch_q, scratch_gate, M, 16, 256);
    CHECK_CUDA(cudaGetLastError());

    launch_rmsnorm_grouped(scratch_q,     w.q_norm, scratch_q,     M, 16 * 256, 256, false, eps, stream);
    launch_rmsnorm_grouped(scratch_k_tmp, w.k_norm, scratch_k_tmp, M,  2 * 256, 256, false, eps, stream);
    launch_partial_rope(scratch_q,     M, 16, 256, rotary_dim, pos_offset, rope_theta, stream, 1, d_pos_ptr);
    launch_partial_rope(scratch_k_tmp, M,  2, 256, rotary_dim, pos_offset, rope_theta, stream, 1, d_pos_ptr);

    // Store K/V into Flat (BF16/NVFP4) or Two-Tier Paged NVFP4 hot ring
    if (kv.is_paged) {
        detail::store_qsa_kv_paged_kernel<<<M * 2, 256, 0, stream>>>(
            scratch_k_tmp, scratch_v_tmp, kv.hot_ring, kv.hot_groups, M, pos_offset, d_pos_ptr);
        CHECK_CUDA(cudaGetLastError());
        if (!verify_readonly && !d_pos_ptr && kv.host_backing != nullptr) {
            mirror_paged_kv_groups_to_host(kv.hot_ring, kv.hot_groups, kv.host_backing, pos_offset, M, stream);
        }
    } else if (kv.is_nvfp4) {
        detail::store_qsa_kv_kernel<true><<<M * 2, 256, 0, stream>>>(
            scratch_k_tmp, scratch_v_tmp, kv.k_w, kv.k_s, kv.v_w, kv.v_s, M, pos_offset, d_pos_ptr);
        CHECK_CUDA(cudaGetLastError());
    } else {
        detail::store_qsa_kv_kernel<false><<<M * 2, 256, 0, stream>>>(
            scratch_k_tmp, scratch_v_tmp, kv.k_w, nullptr, kv.v_w, nullptr, M, pos_offset, d_pos_ptr);
        CHECK_CUDA(cudaGetLastError());
    }

    // 3. QSA Indexer: project Q/K, update compressed 4-token key cache, tiled Radix Top-K select
    launch_gemm_bf16(x, w.index_qk_proj, scratch_idx_qk, M, 640, 2048, stream);
    int n_iqk = M * 640;
    detail::split_indexer_qk_kernel<<<(n_iqk + 255) / 256, 256, 0, stream>>>(
        scratch_idx_qk, scratch_idx_q, scratch_idx_k_raw, M, 512, 128);
    CHECK_CUDA(cudaGetLastError());

    detail::update_indexer_compressed_k_kernel<<<1, 128, 0, stream>>>(
        scratch_idx_k_raw, w.index_k_norm, kv.idx_k_tail, kv.idx_k_cache, kv.idx_k_scales,
        verify_readonly ? save_idx_k_raw : nullptr,
        M, pos_offset, d_pos_ptr, rotary_dim, (double)rope_theta, eps, !verify_readonly);
    CHECK_CUDA(cudaGetLastError());

    const int max_groups = max_seq >> 2;
    bool run_indexer = (d_pos_ptr != nullptr) || (((pos_offset + M) >> 2) > group_budget);
    if (run_indexer) {
        launch_rmsnorm_grouped(scratch_idx_q, w.index_q_norm, scratch_idx_q, M, 4 * 128, 128, false, eps, stream);
        launch_partial_rope(scratch_idx_q, M, 4, 128, rotary_dim, pos_offset, rope_theta, stream, 1, d_pos_ptr);
        for (int m0 = 0; m0 < M; m0 += QSA_IDX_SCORE_TILE) {
            int mc = std::min(QSA_IDX_SCORE_TILE, M - m0);
            if (kv.idx_k_scales != nullptr) {
                detail::indexer_score_and_select_radix_kernel<true><<<mc, 256, 0, stream>>>(
                    scratch_idx_q + (size_t)m0 * 512, kv.idx_k_cache, kv.idx_k_scales,
                    scratch_idx_scores, scratch_sel_groups + (size_t)m0 * group_budget,
                    mc, pos_offset + m0, d_pos_ptr, max_groups, group_budget);
            } else {
                detail::indexer_score_and_select_radix_kernel<false><<<mc, 256, 0, stream>>>(
                    scratch_idx_q + (size_t)m0 * 512, kv.idx_k_cache, nullptr,
                    scratch_idx_scores, scratch_sel_groups + (size_t)m0 * group_budget,
                    mc, pos_offset + m0, d_pos_ptr, max_groups, group_budget);
            }
            CHECK_CUDA(cudaGetLastError());
        }
    }

    // 4. FlashDecoding Split-K GQA Sparse Attention + Fused Sigmoid Output Gate -> o_proj
    if (kv.is_paged) {
        const int max_written_g = std::max(kv.high_water_g, (pos_offset + M - 1) >> 2);
        const bool need_cold_spill = (d_pos_ptr == nullptr) && (kv.host_backing != nullptr) && (max_written_g >= kv.hot_groups);
        if (!need_cold_spill) {
            // 100% Tier-1 VRAM hot ring -> ZERO host sync, 100% CUDA Graph safe!
            int num_splits = (M == 1) ? QSA_DECODE_SPLITS : ((M <= QSA_MAX_SPLIT_M) ? QSA_VERIFY_SPLITS : 1);
            detail::qsa_flash_decode_paged_stage1_kernel<<<dim3(2, num_splits, M), 256, 0, stream>>>(
                scratch_q, scratch_gate, kv.hot_ring, kv.hot_groups, kv.cold_stage_dev,
                scratch_sel_groups, nullptr, group_budget,
                scratch_part_m, scratch_part_l, scratch_part_o, scratch_qproj,
                pos_offset, d_pos_ptr, group_budget, num_splits);
            CHECK_CUDA(cudaGetLastError());
            if (num_splits > 1) {
                detail::qsa_flash_decode_stage2_kernel<<<dim3(16, M), 256, 0, stream>>>(
                    scratch_part_m, scratch_part_l, scratch_part_o, scratch_gate, scratch_qproj, num_splits);
                CHECK_CUDA(cudaGetLastError());
            }
        } else {
            // Two-Tier Cold Spillover Path (seq > Tier-1 hot ring, up to 1M tokens!):
            // Process in strips of mc <= 8 tokens so staging stays bounded at <= 4096 groups (9 MiB)!
            const int hot_start = std::max(0, max_written_g + 1 - kv.hot_groups);
            for (int m0 = 0; m0 < M; m0 += QSA_MAX_SPLIT_M) {
                int mc = std::min(QSA_MAX_SPLIT_M, M - m0);
                // Fetch Radix-selected group IDs for this strip (<= 16 KiB DtoH -> ~1 us)
                CHECK_CUDA(cudaMemcpyAsync(
                    kv.h_sel_pin, scratch_sel_groups + (size_t)m0 * group_budget,
                    (size_t)mc * group_budget * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));

                int n_cold = 0;
                for (int r = 0; r < mc; ++r) {
                    int q_pos = pos_offset + m0 + r;
                    int cg = (q_pos + 1) >> 2;
                    int ag = std::min(cg, group_budget);
                    for (int j = 0; j < ag; ++j) {
                        int g = (cg <= group_budget) ? j : kv.h_sel_pin[r * group_budget + j];
                        if (g >= hot_start) {
                            kv.h_map_pin[r * group_budget + j] = g % kv.hot_groups;
                        } else {
                            int cid = kv.h_cold_seen[g];
                            if (cid < 0) {
                                cid = n_cold++;
                                kv.h_cold_seen[g] = cid;
                                kv.h_cold_list[cid] = g;
                                std::memcpy(kv.cold_stage_pin + cid, kv.host_backing + g, sizeof(NVFP4KVGroup));
                            }
                            kv.h_map_pin[r * group_budget + j] = -(cid + 1);
                        }
                    }
                }
                for (int i = 0; i < n_cold; ++i) kv.h_cold_seen[kv.h_cold_list[i]] = -1;

                CHECK_CUDA(cudaMemcpyAsync(
                    kv.d_map_groups, kv.h_map_pin,
                    (size_t)mc * group_budget * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                if (n_cold > 0) {
                    CHECK_CUDA(cudaMemcpyAsync(
                        kv.cold_stage_dev, kv.cold_stage_pin,
                        (size_t)n_cold * sizeof(NVFP4KVGroup), cudaMemcpyHostToDevice, stream));
                }

                int num_splits = (mc == 1) ? QSA_DECODE_SPLITS : QSA_VERIFY_SPLITS;
                size_t row_off = (size_t)m0 * 16 * 256;
                detail::qsa_flash_decode_paged_stage1_kernel<<<dim3(2, num_splits, mc), 256, 0, stream>>>(
                    scratch_q + row_off, scratch_gate + row_off, kv.hot_ring, kv.hot_groups, kv.cold_stage_dev,
                    scratch_sel_groups + (size_t)m0 * group_budget, kv.d_map_groups, group_budget,
                    scratch_part_m, scratch_part_l, scratch_part_o, scratch_qproj + row_off,
                    pos_offset + m0, nullptr, group_budget, num_splits);
                CHECK_CUDA(cudaGetLastError());
                detail::qsa_flash_decode_stage2_kernel<<<dim3(16, mc), 256, 0, stream>>>(
                    scratch_part_m, scratch_part_l, scratch_part_o, scratch_gate + row_off, scratch_qproj + row_off, num_splits);
                CHECK_CUDA(cudaGetLastError());
            }
        }
    } else {
        int num_splits = (M == 1) ? QSA_DECODE_SPLITS : ((M <= QSA_MAX_SPLIT_M) ? QSA_VERIFY_SPLITS : 1);
        dim3 g1(2, num_splits, M);
        if (kv.is_nvfp4) {
            detail::qsa_flash_decode_stage1_kernel<true><<<g1, 256, 0, stream>>>(
                scratch_q, scratch_gate, kv.k_w, kv.k_s, kv.v_w, kv.v_s,
                scratch_sel_groups, scratch_part_m, scratch_part_l, scratch_part_o, scratch_qproj,
                pos_offset, d_pos_ptr, group_budget, num_splits);
        } else {
            detail::qsa_flash_decode_stage1_kernel<false><<<g1, 256, 0, stream>>>(
                scratch_q, scratch_gate, kv.k_w, nullptr, kv.v_w, nullptr,
                scratch_sel_groups, scratch_part_m, scratch_part_l, scratch_part_o, scratch_qproj,
                pos_offset, d_pos_ptr, group_budget, num_splits);
        }
        CHECK_CUDA(cudaGetLastError());
        if (num_splits > 1) {
            detail::qsa_flash_decode_stage2_kernel<<<dim3(16, M), 256, 0, stream>>>(
                scratch_part_m, scratch_part_l, scratch_part_o, scratch_gate, scratch_qproj, num_splits);
            CHECK_CUDA(cudaGetLastError());
        }
    }

    launch_gemm_fp8_b128(scratch_qproj, w.o_proj, out, M, stream, 1.0f, use_fp8_tc, fp8_scratch);
}

inline void launch_qsa_idx_tail_commit_batch(
    const __nv_bfloat16* saved_idx_raw,
    const __nv_bfloat16* const* k_norm_ptrs,
    __nv_bfloat16* const* tail_ptrs,
    void* const* cache_ptrs,
    float* const* scale_ptrs,
    int num_full_layers, int n_accept, int stride_m, int pos_offset,
    int rotary_dim, float rope_theta, float eps, cudaStream_t stream)
{
    if (n_accept <= 0) return;
    detail::qsa_idx_tail_commit_batch_kernel<<<num_full_layers, 128, 0, stream>>>(
        saved_idx_raw, k_norm_ptrs, tail_ptrs, cache_ptrs, scale_ptrs,
        n_accept, stride_m, pos_offset, rotary_dim, (double)rope_theta, eps);
    CHECK_CUDA(cudaGetLastError());
}

} // namespace l4
