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

// Helper: unpack one NVFP4 head-256 vector directly to BF16 (used by FA2 TC prefill).
__device__ __forceinline__ void unpack_nvfp4_head256_to_bf16(
    const uint8_t* kw_ptr, const uint8_t* ks_ptr,
    const uint8_t* vw_ptr, const uint8_t* vs_ptr,
    __nv_bfloat16* s_k_row, __nv_bfloat16* s_vt, int vt_stride, int t_col, int ld)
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
    __nv_bfloat162 k20 = __floats2bfloat162_rn(kf0.x * sk, kf0.y * sk);
    __nv_bfloat162 k21 = __floats2bfloat162_rn(kf1.x * sk, kf1.y * sk);
    __nv_bfloat162 k22 = __floats2bfloat162_rn(kf2.x * sk, kf2.y * sk);
    __nv_bfloat162 k23 = __floats2bfloat162_rn(kf3.x * sk, kf3.y * sk);
    uint4 kv;
    __nv_bfloat162* kp2 = reinterpret_cast<__nv_bfloat162*>(&kv);
    kp2[0] = k20; kp2[1] = k21; kp2[2] = k22; kp2[3] = k23;
    *reinterpret_cast<uint4*>(s_k_row + db) = kv;

    s_vt[(db + 0) * vt_stride + t_col] = __float2bfloat16(vf0.x * sv);
    s_vt[(db + 1) * vt_stride + t_col] = __float2bfloat16(vf0.y * sv);
    s_vt[(db + 2) * vt_stride + t_col] = __float2bfloat16(vf1.x * sv);
    s_vt[(db + 3) * vt_stride + t_col] = __float2bfloat16(vf1.y * sv);
    s_vt[(db + 4) * vt_stride + t_col] = __float2bfloat16(vf2.x * sv);
    s_vt[(db + 5) * vt_stride + t_col] = __float2bfloat16(vf2.y * sv);
    s_vt[(db + 6) * vt_stride + t_col] = __float2bfloat16(vf3.x * sv);
    s_vt[(db + 7) * vt_stride + t_col] = __float2bfloat16(vf3.y * sv);
}

// 8x-Deduplicated Multi-Query FlashDecoding Split-K Stage 1 for M=2..8!
// KV_MODE: 0 = Flat BF16, 1 = Flat NVFP4, 2 = Tier-1 Paged NVFP4 hot ring (CUDA-Graph safe).
// Grid: dim3(2, num_splits) (58 CTAs at num_splits=29 = 1 exact L4 SM wave!).
// Loads each K/V vector ONCE into SMEM across ALL M query tokens x 8 Q heads (= up to 64 queries/KV load!)
// whenever dense causal prefix applies ((base_pos + M) >> 2 <= group_budget).
// Automatically falls back to exact per-token sparse group iteration when (base_pos + M) >> 2 > group_budget
// so CUDA Graphs remain 100% exact across the 2048-token boundary!
template <int KV_MODE, int MAX_M>
__global__ void qsa_flash_m8_dedup_stage1_kernel(
    const __nv_bfloat16* __restrict__ q,          // [M, 16, 256]
    const void* __restrict__ k_cache_w,           // Flat BF16 / Flat NVFP4 w / hot_ring
    const uint8_t* __restrict__ k_cache_s,        // Flat NVFP4 s (unused for mode 0, 2)
    const void* __restrict__ v_cache_w,           // Flat BF16 / Flat NVFP4 w (unused for mode 2)
    const uint8_t* __restrict__ v_cache_s,        // Flat NVFP4 s (unused for mode 0, 2)
    int hot_groups,                               // used when KV_MODE == 2
    const int32_t* __restrict__ selected_groups,  // [M, group_budget]
    float* __restrict__ part_m,                   // [M, 16, num_splits]
    float* __restrict__ part_l,                   // [M, 16, num_splits]
    float* __restrict__ part_o,                   // [M, 16, num_splits, 256]
    int pos_offset, const int32_t* __restrict__ d_pos_ptr,
    int group_budget, int num_splits, int M)
{
    constexpr int D = 256;
    constexpr int NUM_Q_HEADS = 16;
    constexpr int NUM_KV_HEADS = 2;
    constexpr int TILE_P = 4;

    const int kvh = blockIdx.x;
    const int sp = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int qh = kvh * 8 + warp_id;
    const int db = lane_id * 8;
    const float scale = 1.0f / 16.0f;

    const int base_pos = d_pos_ptr ? *d_pos_ptr : pos_offset;
    const int max_cg = (base_pos + M) >> 2;

    __shared__ float s_k[TILE_P][D];
    __shared__ float s_v[TILE_P][D];

    auto load_kv_pos = [&](int t, int p) {
        if constexpr (KV_MODE == 2) {
            if (threadIdx.x < 32) {
                const NVFP4KVGroup* grp = reinterpret_cast<const NVFP4KVGroup*>(k_cache_w) + ((p >> 2) % hot_groups);
                int tok_slot = p & 3;
                unpack_nvfp4_head256_to_smem(
                    grp->k_w[tok_slot][kvh], grp->k_s[tok_slot][kvh],
                    grp->v_w[tok_slot][kvh], grp->v_s[tok_slot][kvh],
                    s_k[t], s_v[t], threadIdx.x);
            }
        } else if constexpr (KV_MODE == 1) {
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
    };

    if (max_cg <= group_budget) {
        // --- FAST PATH: 8x-Deduplicated Dense Causal Prefix (1 KV load serves ALL M x 8 Q heads!) ---
        const int union_len = base_pos + M;
        const int per_split = (union_len + num_splits - 1) / num_splits;
        const int li_start = sp * per_split;
        const int li_end = min(union_len, li_start + per_split);

        if (li_start >= li_end) {
            if (lane_id == 0) {
                for (int m = 0; m < M; ++m) {
                    size_t ml_idx = ((size_t)m * NUM_Q_HEADS + qh) * num_splits + sp;
                    part_m[ml_idx] = -1e30f;
                    part_l[ml_idx] = 0.0f;
                }
            }
            return;
        }

        // Pack Q in BF16 uint4 (32 regs for MAX_M=8 instead of 64 FP32 regs!)
        uint4 q_reg[MAX_M];
        float m_max[MAX_M];
        float l_sum[MAX_M];
        float acc[MAX_M][8];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            m_max[m] = -1e30f;
            l_sum[m] = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[m][j] = 0.0f;
            if (m < M) {
                q_reg[m] = *reinterpret_cast<const uint4*>(q + ((size_t)m * NUM_Q_HEADS + qh) * D + db);
            }
        }

        for (int p0 = li_start; p0 < li_end; p0 += TILE_P) {
            const int cnt = min(TILE_P, li_end - p0);
            for (int t = 0; t < cnt; ++t) load_kv_pos(t, p0 + t);
            __syncthreads();

            for (int t = 0; t < cnt; ++t) {
                const int p = p0 + t;
                float kv[8], vv[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    kv[j] = s_k[t][db + j];
                    vv[j] = s_v[t][db + j];
                }
                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m >= M) break;
                    if (p > base_pos + m) continue;
                    const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&q_reg[m]);
                    float dot = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 qf = __bfloat1622float2(qp[j]);
                        dot = fmaf(qf.x, kv[j * 2 + 0], fmaf(qf.y, kv[j * 2 + 1], dot));
                    }
                    dot *= scale;
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
                    float nm = fmaxf(m_max[m], dot);
                    float al = expf(m_max[m] - nm);
                    float w = expf(dot - nm);
                    l_sum[m] = l_sum[m] * al + w;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) acc[m][j] = acc[m][j] * al + w * vv[j];
                    m_max[m] = nm;
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m >= M) break;
            size_t ml_idx = ((size_t)m * NUM_Q_HEADS + qh) * num_splits + sp;
            if (lane_id == 0) { part_m[ml_idx] = m_max[m]; part_l[ml_idx] = l_sum[m]; }
            size_t o_base = ml_idx * D + db;
            #pragma unroll
            for (int j = 0; j < 8; ++j) part_o[o_base + j] = acc[m][j];
        }
    } else {
        // --- SPARSE PATH (seq > 2048): exact per-token selected_groups inside same 58-CTA grid ---
        for (int m = 0; m < M; ++m) {
            const int q_pos = base_pos + m;
            const int complete_groups = (q_pos + 1) >> 2;
            const int total_att = (complete_groups <= group_budget)
                                      ? (q_pos + 1)
                                      : ((group_budget << 2) + (q_pos + 1 - (complete_groups << 2)));
            const int per_split = (total_att + num_splits - 1) / num_splits;
            const int li_start = sp * per_split;
            const int li_end = min(total_att, li_start + per_split);
            size_t ml_idx = ((size_t)m * NUM_Q_HEADS + qh) * num_splits + sp;

            if (li_start >= li_end) {
                if (lane_id == 0) { part_m[ml_idx] = -1e30f; part_l[ml_idx] = 0.0f; }
                continue;
            }

            const size_t q_base = ((size_t)m * NUM_Q_HEADS + qh) * D + db;
            float q_reg[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) q_reg[j] = __bfloat162float(q[q_base + j]) * scale;

            float mm = -1e30f, ls = 0.0f;
            float oa[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            const int32_t* my_groups = selected_groups + (size_t)m * group_budget;

            for (int li0 = li_start; li0 < li_end; li0 += TILE_P) {
                int cnt = min(TILE_P, li_end - li0);
                for (int t = 0; t < cnt; ++t) {
                    int p = qsa_map_kv_pos(li0 + t, complete_groups, group_budget, my_groups);
                    if (p < 0) {
                        s_k[t][threadIdx.x] = 0.0f;
                        s_v[t][threadIdx.x] = 0.0f;
                    } else {
                        load_kv_pos(t, p);
                    }
                }
                __syncthreads();
                for (int t = 0; t < cnt; ++t) {
                    int p = qsa_map_kv_pos(li0 + t, complete_groups, group_budget, my_groups);
                    if (p < 0) continue;
                    float dot = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) dot += q_reg[j] * s_k[t][db + j];
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
                    float nm = fmaxf(mm, dot);
                    float al = expf(mm - nm);
                    float w = expf(dot - nm);
                    ls = ls * al + w;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) oa[j] = oa[j] * al + w * s_v[t][db + j];
                    mm = nm;
                }
                __syncthreads();
            }
            if (lane_id == 0) { part_m[ml_idx] = mm; part_l[ml_idx] = ls; }
            size_t o_base = ml_idx * D + db;
            #pragma unroll
            for (int j = 0; j < 8; ++j) part_o[o_base + j] = oa[j];
        }
    }
}

// BF16 Tensor Core FlashAttention-2 QSA Prefill Kernel (BQ=16, BKV=16, D=256, causal dense prefix).
//   - Uses sm_89 mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 for Q@K^T and P@V!
//   - KV_MODE: 0 = Flat BF16, 1 = Flat NVFP4, 2 = Tier-1 Paged NVFP4 hot ring.
//   - Static SMEM: 31,040 B (30.31 KiB -> 3 CTAs/SM on L4!).
//   - Preserves exact online softmax + fused sigmoid output gate!
//   - Grid: dim3(16, (num_q + 15) / 16), Block: 128 threads (4 warps).
template <int KV_MODE>
__global__ void qsa_fa2_tc_prefill_kernel(
    const __nv_bfloat16* __restrict__ q,          // [M, 16, 256]
    const __nv_bfloat16* __restrict__ gate,       // [M, 16, 256]
    const void* __restrict__ k_cache_w,           // Flat BF16 / Flat NVFP4 w / hot_ring
    const uint8_t* __restrict__ k_cache_s,        // Flat NVFP4 s
    const void* __restrict__ v_cache_w,           // Flat BF16 / Flat NVFP4 w
    const uint8_t* __restrict__ v_cache_s,        // Flat NVFP4 s
    int hot_groups,                               // used when KV_MODE == 2
    __nv_bfloat16* __restrict__ out_gated,        // [M, 16, 256]
    int pos_offset, int num_q)
{
    constexpr int BQ = 16;
    constexpr int BKV = 16;
    constexpr int D = 256;
    constexpr int NUM_Q_HEADS = 16;
    constexpr int NUM_KV_HEADS = 2;
    constexpr int STR_D = D + 8;     // 264 BF16 = 528 B (16B aligned)
    constexpr int STR_BKV = BKV + 2; //  18 BF16 =  36 B (4B aligned, bank-conflict-free!)

    __shared__ alignas(16) __nv_bfloat16 s_Q[BQ * STR_D];       //  8,448 B
    __shared__ alignas(16) __nv_bfloat16 s_K[BKV * STR_D];      //  8,448 B
    __shared__ alignas(16) __nv_bfloat16 s_V_T[D * STR_BKV];    //  9,216 B
    __shared__ alignas(16) __nv_bfloat16 s_P[BQ * STR_BKV];     //    576 B
    __shared__ alignas(16) float         s_S_part[4][BQ * BKV]; //  4,096 B
    __shared__ float s_m[BQ];                                   //     64 B
    __shared__ float s_l[BQ];                                   //     64 B
    __shared__ float s_alpha[BQ];                               //     64 B

    const int qh = blockIdx.x;
    const int kvh = qh >> 3;
    const int q_start = blockIdx.y * BQ;
    const int q_cnt = min(BQ, num_q - q_start);
    if (q_cnt <= 0) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int g = lane_id >> 2;
    const int t_lane = lane_id & 3;
    const float scale = 1.0f / 16.0f;

    // 1. Load Q [16, 256] once into s_Q (128 threads x 4 uint4 = 512 uint4 = 8 KiB)
    for (int r = warp_id; r < BQ; r += 4) {
        uint4 qv = make_uint4(0u, 0u, 0u, 0u);
        if (r < q_cnt) {
            qv = *reinterpret_cast<const uint4*>(
                q + ((size_t)(q_start + r) * NUM_Q_HEADS + qh) * D + lane_id * 8);
        }
        *reinterpret_cast<uint4*>(s_Q + r * STR_D + lane_id * 8) = qv;
    }
    if (tid < BQ) {
        s_m[tid] = -1e30f;
        s_l[tid] = 0.0f;
        s_alpha[tid] = 0.0f;
    }

    float o_acc[8][4];
    #pragma unroll
    for (int nj = 0; nj < 8; ++nj) o_acc[nj][0] = o_acc[nj][1] = o_acc[nj][2] = o_acc[nj][3] = 0.0f;
    __syncthreads();

    const int q_max_pos = pos_offset + q_start + q_cnt - 1;
    const int d_warp = warp_id * 64;

    for (int k0 = 0; k0 <= q_max_pos; k0 += BKV) {
        const int kv_cnt = min(BKV, q_max_pos + 1 - k0);

        // 2. Cooperatively load K [16, 256] -> s_K and V [16, 256] -> s_V_T [256, 18]
        for (int t = warp_id; t < BKV; t += 4) {
            if (t < kv_cnt) {
                const int p = k0 + t;
                if constexpr (KV_MODE == 2) {
                    const NVFP4KVGroup* grp = reinterpret_cast<const NVFP4KVGroup*>(k_cache_w) + ((p >> 2) % hot_groups);
                    int tok_slot = p & 3;
                    unpack_nvfp4_head256_to_bf16(
                        grp->k_w[tok_slot][kvh], grp->k_s[tok_slot][kvh],
                        grp->v_w[tok_slot][kvh], grp->v_s[tok_slot][kvh],
                        s_K + t * STR_D, s_V_T, STR_BKV, t, lane_id);
                } else if constexpr (KV_MODE == 1) {
                    size_t w_off = ((size_t)p * NUM_KV_HEADS + kvh) * 128;
                    size_t s_off = ((size_t)p * NUM_KV_HEADS + kvh) * 16;
                    unpack_nvfp4_head256_to_bf16(
                        reinterpret_cast<const uint8_t*>(k_cache_w) + w_off, k_cache_s + s_off,
                        reinterpret_cast<const uint8_t*>(v_cache_w) + w_off, v_cache_s + s_off,
                        s_K + t * STR_D, s_V_T, STR_BKV, t, lane_id);
                } else {
                    size_t kv_off = ((size_t)p * NUM_KV_HEADS + kvh) * D + lane_id * 8;
                    uint4 kv = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(k_cache_w) + kv_off);
                    uint4 vv = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(v_cache_w) + kv_off);
                    *reinterpret_cast<uint4*>(s_K + t * STR_D + lane_id * 8) = kv;
                    const __nv_bfloat16* vp = reinterpret_cast<const __nv_bfloat16*>(&vv);
                    int db = lane_id * 8;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) s_V_T[(db + j) * STR_BKV + t] = vp[j];
                }
            } else {
                *reinterpret_cast<uint4*>(s_K + t * STR_D + lane_id * 8) = make_uint4(0u, 0u, 0u, 0u);
                int db = lane_id * 8;
                #pragma unroll
                for (int j = 0; j < 8; ++j) s_V_T[(db + j) * STR_BKV + t] = __float2bfloat16(0.0f);
            }
        }
        __syncthreads();

        // 3. TC S = Q @ K^T (4 warps split D=256 into 64-dim slices -> s_S_part[4][16][16])
        float s_acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int ko = d_warp + ks * 16;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_Q + g * STR_D + ko + t_lane * 2);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_Q + (g + 8) * STR_D + ko + t_lane * 2);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(s_Q + g * STR_D + ko + t_lane * 2 + 8);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(s_Q + (g + 8) * STR_D + ko + t_lane * 2 + 8);
            #pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                int kr = nj * 8 + g;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_K + kr * STR_D + ko + t_lane * 2);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_K + kr * STR_D + ko + t_lane * 2 + 8);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(s_acc[nj][0]), "+f"(s_acc[nj][1]), "+f"(s_acc[nj][2]), "+f"(s_acc[nj][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        #pragma unroll
        for (int nj = 0; nj < 2; ++nj) {
            int c0 = nj * 8 + t_lane * 2;
            s_S_part[warp_id][g * BKV + c0]         = s_acc[nj][0];
            s_S_part[warp_id][g * BKV + c0 + 1]     = s_acc[nj][1];
            s_S_part[warp_id][(g + 8) * BKV + c0]   = s_acc[nj][2];
            s_S_part[warp_id][(g + 8) * BKV + c0 + 1] = s_acc[nj][3];
        }
        __syncthreads();

        // 4. Online softmax over [16, 16]: 4 warps x 4 rows (2 half-warps x 2 passes)
        const int hw = lane_id >> 4;   // 0 or 1
        const int c_loc = lane_id & 15;// 0..15
        const int k_pos = k0 + c_loc;
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int r_loc = warp_id * 4 + pass * 2 + hw;
            int q_pos = pos_offset + q_start + r_loc;
            float sv = -1e30f;
            if (r_loc < q_cnt && c_loc < kv_cnt && k_pos <= q_pos) {
                int idx = r_loc * BKV + c_loc;
                sv = (s_S_part[0][idx] + s_S_part[1][idx] + s_S_part[2][idx] + s_S_part[3][idx]) * scale;
            }
            float rmax = sv;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off, 16));
            }
            float m_old = s_m[r_loc];
            float m_new = fmaxf(m_old, rmax);
            float alpha = (m_old > -1e29f) ? expf(m_old - m_new) : 0.0f;
            if (rmax <= -1e29f) { alpha = 1.0f; m_new = m_old; }
            float pv = (sv > -1e29f) ? expf(sv - m_new) : 0.0f;
            float rsum = pv;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                rsum += __shfl_xor_sync(0xffffffffu, rsum, off, 16);
            }
            s_P[r_loc * STR_BKV + c_loc] = __float2bfloat16(pv);
            if (c_loc == 0) {
                s_alpha[r_loc] = alpha;
                s_m[r_loc] = m_new;
                s_l[r_loc] = s_l[r_loc] * alpha + rsum;
            }
        }
        __syncthreads();

        // 5. Rescale O and accumulate TC O += P[16, 16] @ V[16, 256] (4 warps split D=256 into 64-col slices)
        const float al0 = s_alpha[g];
        const float al1 = s_alpha[g + 8];
        #pragma unroll
        for (int nj = 0; nj < 8; ++nj) {
            o_acc[nj][0] *= al0; o_acc[nj][1] *= al0;
            o_acc[nj][2] *= al1; o_acc[nj][3] *= al1;
        }
        uint32_t ap0 = *reinterpret_cast<const uint32_t*>(s_P + g * STR_BKV + t_lane * 2);
        uint32_t ap1 = *reinterpret_cast<const uint32_t*>(s_P + (g + 8) * STR_BKV + t_lane * 2);
        uint32_t ap2 = *reinterpret_cast<const uint32_t*>(s_P + g * STR_BKV + t_lane * 2 + 8);
        uint32_t ap3 = *reinterpret_cast<const uint32_t*>(s_P + (g + 8) * STR_BKV + t_lane * 2 + 8);
        #pragma unroll
        for (int nj = 0; nj < 8; ++nj) {
            int vr = d_warp + nj * 8 + g;
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_V_T + vr * STR_BKV + t_lane * 2);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_V_T + vr * STR_BKV + t_lane * 2 + 8);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(o_acc[nj][0]), "+f"(o_acc[nj][1]), "+f"(o_acc[nj][2]), "+f"(o_acc[nj][3])
                : "r"(ap0), "r"(ap1), "r"(ap2), "r"(ap3), "r"(b0), "r"(b1));
        }
        __syncthreads();
    }

    // 6. Normalize by 1/l_sum and apply fused sigmoid output gate -> out_gated
    const float inv_l0 = (s_l[g] > 0.0f) ? (1.0f / s_l[g]) : 0.0f;
    const float inv_l1 = (s_l[g + 8] > 0.0f) ? (1.0f / s_l[g + 8]) : 0.0f;
    const int m0 = q_start + g;
    const int m1 = m0 + 8;
    #pragma unroll
    for (int nj = 0; nj < 8; ++nj) {
        int d0 = d_warp + nj * 8 + t_lane * 2;
        if (g < q_cnt) {
            size_t o0 = ((size_t)m0 * NUM_Q_HEADS + qh) * D + d0;
            float gv0 = sigmoid_f32(__bfloat162float(gate[o0]));
            float gv1 = sigmoid_f32(__bfloat162float(gate[o0 + 1]));
            out_gated[o0]     = __float2bfloat16(o_acc[nj][0] * inv_l0 * gv0);
            out_gated[o0 + 1] = __float2bfloat16(o_acc[nj][1] * inv_l0 * gv1);
        }
        if (g + 8 < q_cnt) {
            size_t o1 = ((size_t)m1 * NUM_Q_HEADS + qh) * D + d0;
            float gv0 = sigmoid_f32(__bfloat162float(gate[o1]));
            float gv1 = sigmoid_f32(__bfloat162float(gate[o1 + 1]));
            out_gated[o1]     = __float2bfloat16(o_acc[nj][2] * inv_l1 * gv0);
            out_gated[o1 + 1] = __float2bfloat16(o_acc[nj][3] * inv_l1 * gv1);
        }
    }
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
    const FP8PrefillScratch* fp8_scratch = nullptr,
    cudaStream_t side_stream = nullptr,
    cudaEvent_t ev_fork = nullptr,
    cudaEvent_t ev_join = nullptr,
    bool use_qsa_fa2 = true)
{
    const bool do_fork = (M <= 8 && side_stream != nullptr && ev_fork != nullptr && ev_join != nullptr);
    if (do_fork) {
        CHECK_CUDA(cudaEventRecord(ev_fork, stream));
        CHECK_CUDA(cudaStreamWaitEvent(side_stream, ev_fork, 0));
        // Disjoint indexer branch on side_stream (uses sc_iqk, sc_iq, sc_ik, kv.idx_k_*, w.index_*)
        launch_gemm_bf16(x, w.index_qk_proj, scratch_idx_qk, M, 640, 2048, side_stream);
        int n_iqk = M * 640;
        detail::split_indexer_qk_kernel<<<(n_iqk + 255) / 256, 256, 0, side_stream>>>(
            scratch_idx_qk, scratch_idx_q, scratch_idx_k_raw, M, 512, 128);
        CHECK_CUDA(cudaGetLastError());
        detail::update_indexer_compressed_k_kernel<<<1, 128, 0, side_stream>>>(
            scratch_idx_k_raw, w.index_k_norm, kv.idx_k_tail, kv.idx_k_cache, kv.idx_k_scales,
            verify_readonly ? save_idx_k_raw : nullptr,
            M, pos_offset, d_pos_ptr, rotary_dim, (double)rope_theta, eps, !verify_readonly);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaEventRecord(ev_join, side_stream));
    }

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

    // 3. QSA Indexer (join side_stream if forked; else run inline on stream)
    if (do_fork) {
        CHECK_CUDA(cudaStreamWaitEvent(stream, ev_join, 0));
    } else {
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
    }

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

    // 4. QSA Attention:
    //   - M == 1 decode: FlashDecoding Split-K (2 x 29 = 58 CTAs)
    //   - M in 2..8 verify: FlashDecoding Split-K (40-63 regs, 4-6 CTAs/SM -> beats 185-reg dedup by 1.1-1.6x on L4!)
    //   - M > 8 prefill (no cold spill): BF16 TC FlashAttention-2 (3.70x-4.74x speedup!) + exact sparse tail!
    if (kv.is_paged) {
        const int max_written_g = std::max(kv.high_water_g, (pos_offset + M - 1) >> 2);
        const bool need_cold_spill = (d_pos_ptr == nullptr) && (kv.host_backing != nullptr) && (max_written_g >= kv.hot_groups);
        if (!need_cold_spill) {
            // 100% Tier-1 VRAM hot ring -> ZERO host sync, 100% CUDA Graph safe!
            if (M > QSA_MAX_SPLIT_M && d_pos_ptr == nullptr && use_qsa_fa2) {
                const int dense_end = std::max(0, std::min(M, (group_budget << 2) + 3 - pos_offset));
                if (dense_end > 0) {
                    detail::qsa_fa2_tc_prefill_kernel<2><<<dim3(16, (dense_end + 15) / 16), 128, 0, stream>>>(
                        scratch_q, scratch_gate, kv.hot_ring, nullptr, nullptr, nullptr,
                        kv.hot_groups, scratch_qproj, pos_offset, dense_end);
                    CHECK_CUDA(cudaGetLastError());
                }
                if (dense_end < M) {
                    int rem = M - dense_end;
                    size_t row_off = (size_t)dense_end * 16 * 256;
                    detail::qsa_flash_decode_paged_stage1_kernel<<<dim3(2, 1, rem), 256, 0, stream>>>(
                        scratch_q + row_off, scratch_gate + row_off, kv.hot_ring, kv.hot_groups, kv.cold_stage_dev,
                        scratch_sel_groups + (size_t)dense_end * group_budget, nullptr, group_budget,
                        scratch_part_m, scratch_part_l, scratch_part_o, scratch_qproj + row_off,
                        pos_offset + dense_end, nullptr, group_budget, 1);
                    CHECK_CUDA(cudaGetLastError());
                }
            } else {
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
    } else if (M > QSA_MAX_SPLIT_M && d_pos_ptr == nullptr && use_qsa_fa2) {
        const int dense_end = std::max(0, std::min(M, (group_budget << 2) + 3 - pos_offset));
        if (dense_end > 0) {
            if (kv.is_nvfp4) {
                detail::qsa_fa2_tc_prefill_kernel<1><<<dim3(16, (dense_end + 15) / 16), 128, 0, stream>>>(
                    scratch_q, scratch_gate, kv.k_w, kv.k_s, kv.v_w, kv.v_s,
                    0, scratch_qproj, pos_offset, dense_end);
            } else {
                detail::qsa_fa2_tc_prefill_kernel<0><<<dim3(16, (dense_end + 15) / 16), 128, 0, stream>>>(
                    scratch_q, scratch_gate, kv.k_w, nullptr, kv.v_w, nullptr,
                    0, scratch_qproj, pos_offset, dense_end);
            }
            CHECK_CUDA(cudaGetLastError());
        }
        if (dense_end < M) {
            int rem = M - dense_end;
            size_t row_off = (size_t)dense_end * 16 * 256;
            if (kv.is_nvfp4) {
                detail::qsa_flash_decode_stage1_kernel<true><<<dim3(2, 1, rem), 256, 0, stream>>>(
                    scratch_q + row_off, scratch_gate + row_off, kv.k_w, kv.k_s, kv.v_w, kv.v_s,
                    scratch_sel_groups + (size_t)dense_end * group_budget,
                    scratch_part_m, scratch_part_l, scratch_part_o, scratch_qproj + row_off,
                    pos_offset + dense_end, nullptr, group_budget, 1);
            } else {
                detail::qsa_flash_decode_stage1_kernel<false><<<dim3(2, 1, rem), 256, 0, stream>>>(
                    scratch_q + row_off, scratch_gate + row_off, kv.k_w, nullptr, kv.v_w, nullptr,
                    scratch_sel_groups + (size_t)dense_end * group_budget,
                    scratch_part_m, scratch_part_l, scratch_part_o, scratch_qproj + row_off,
                    pos_offset + dense_end, nullptr, group_budget, 1);
            }
            CHECK_CUDA(cudaGetLastError());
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
