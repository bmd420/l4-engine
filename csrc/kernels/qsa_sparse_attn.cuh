// csrc/kernels/qsa_sparse_attn.cuh
// Exact Qwen4-35B-A3B Qwen Sparse Attention (QSA) + Block-4 Indexer + Sigmoid Output Gate.
// Matches modeling_qwen4_moe.py Qwen4MoeTextAttention & Qwen4MoeTextQSAIndexer (lines 1177-1508).
#pragma once

#include "../core/cuda_utils.cuh"
#include "../core/qwen4_weights.hpp"
#include "gemm_bf16.cuh"
#include "gemm_fp8_b128.cuh"
#include "rmsnorm.cuh"
#include "rope.cuh"

namespace l4 {

namespace detail {

// Split interleaved q_proj output [M, 16, 512] -> Q [M, 16, 256] and gate [M, 16, 256]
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

// Split index_qk_proj [M, 640] -> idx_q [M, 4*128] and idx_k_raw [M, 128]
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
    if (c < q_dim) {
        idx_q[(size_t)m * q_dim + c] = qk[idx];
    } else {
        idx_k_raw[(size_t)m * k_dim + (c - q_dim)] = qk[idx];
    }
}

// Update QSA Indexer compressed key cache [max_groups, 128] with mean->norm->rope(group_start)
// for every complete 4-token block formed across [pos_offset .. pos_offset + M - 1].
// Uses a 4-token rolling tail buffer `idx_k_tail [4, 128]` BF16 per QSA layer.
// Single block of 128 threads handles all new tokens sequentially (tiny: M <= 512, D=128).
__global__ void update_indexer_compressed_k_kernel(
    const __nv_bfloat16* __restrict__ idx_k_raw, // [M, 128]
    const __nv_bfloat16* __restrict__ k_norm_w,  // [128] (1+w)
    __nv_bfloat16* __restrict__ idx_k_tail,      // [4, 128]
    __nv_bfloat16* __restrict__ idx_k_cache,     // [max_groups, 128]
    int M, int pos_offset, int rotary_dim, double rope_theta, float eps)
{
    constexpr int D = 128;
    const int d = threadIdx.x;
    if (d >= D) return;
    __shared__ float s_mean[D];
    __shared__ float s_norm_red[4];
    const int warp_id = d >> 5;
    const int lane_id = d & 31;
    const int half_rot = rotary_dim >> 1;

    for (int m = 0; m < M; ++m) {
        const int pos = pos_offset + m;
        const int slot = pos & 3; // 0..3 within current 4-token group
        idx_k_tail[slot * D + d] = idx_k_raw[(size_t)m * D + d];
        __syncthreads();

        if (slot == 3) {
            // Complete group g = pos / 4 -> mean -> BF16 -> (1+w) RMSNorm -> RoPE at pos = g*4
            const int g = pos >> 2;
            float mean_v = 0.25f * (
                __bfloat162float(idx_k_tail[0 * D + d]) +
                __bfloat162float(idx_k_tail[1 * D + d]) +
                __bfloat162float(idx_k_tail[2 * D + d]) +
                __bfloat162float(idx_k_tail[3 * D + d]));
            // Cast mean to BF16 to match modeling_qwen4_moe.py line 1369: keys.float().mean(dim=2).to(k.dtype)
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
            idx_k_cache[(size_t)g * D + d] = __float2bfloat16(out_v);
            __syncthreads();
        }
    }
}

// Compute QSA Indexer group scores for query token m when num_complete_groups > 512,
// and select top-512 group indices per query token!
// Grid: [M], Block: 256 threads. Only launched when (pos_offset + M) / 4 > 512.
__global__ void indexer_score_and_select_kernel(
    const __nv_bfloat16* __restrict__ idx_q,       // [M, 4, 128]
    const __nv_bfloat16* __restrict__ idx_k_cache, // [max_groups, 128]
    float* __restrict__ scratch_scores,            // [M, max_groups]
    int32_t* __restrict__ selected_groups,         // [M, 512]
    int M, int pos_offset, int max_groups, int group_budget)
{
    constexpr int D = 128;
    const int m = blockIdx.x;
    const int q_pos = pos_offset + m;
    const int num_groups = (q_pos + 1) >> 2;
    if (num_groups <= group_budget) return; // exact full causal path handles this directly!

    __shared__ float sq[4][D];
    for (int i = threadIdx.x; i < 4 * D; i += blockDim.x) {
        sq[i / D][i % D] = __bfloat162float(idx_q[(size_t)m * (4 * D) + i]);
    }
    __syncthreads();

    float* my_scores = scratch_scores + (size_t)m * max_groups;
    const float inv_sqrt_d = rsqrtf((float)D);

    // Phase 1: score all complete groups [0 .. num_groups-1]
    for (int g = threadIdx.x; g < num_groups; g += blockDim.x) {
        const __nv_bfloat16* kg = idx_k_cache + (size_t)g * D;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (int d = 0; d < D; ++d) {
            float kv = __bfloat162float(kg[d]);
            d0 += sq[0][d] * kv;
            d1 += sq[1][d] * kv;
            d2 += sq[2][d] * kv;
            d3 += sq[3][d] * kv;
        }
        float sc = (fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f)) * inv_sqrt_d;
        my_scores[g] = sc;
    }
    __syncthreads();

    // Phase 2: exact top-512 selection using iterative parallel argmax (exact, simple, 256 threads)
    // For seq_len <= 16K (num_groups <= 4096), 512 passes x 16 elems/thread takes ~0.12 ms total!
    __shared__ float s_best_val[8];
    __shared__ int s_best_idx[8];
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    int32_t* my_sel = selected_groups + (size_t)m * group_budget;

    for (int k = 0; k < group_budget; ++k) {
        float best_v = -1e30f;
        int best_g = -1;
        for (int g = threadIdx.x; g < num_groups; g += blockDim.x) {
            float v = my_scores[g];
            if (v > best_v || (v == best_v && (best_g < 0 || g < best_g))) {
                best_v = v;
                best_g = g;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, best_v, off);
            int og = __shfl_down_sync(0xffffffffu, best_g, off);
            if (ov > best_v || (ov == best_v && og >= 0 && (best_g < 0 || og < best_g))) {
                best_v = ov; best_g = og;
            }
        }
        if (lane_id == 0) {
            s_best_val[warp_id] = best_v;
            s_best_idx[warp_id] = best_g;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float bv = s_best_val[0];
            int bg = s_best_idx[0];
            for (int w = 1; w < 8; ++w) {
                if (s_best_val[w] > bv || (s_best_val[w] == bv && s_best_idx[w] >= 0 && (bg < 0 || s_best_idx[w] < bg))) {
                    bv = s_best_val[w]; bg = s_best_idx[w];
                }
            }
            my_sel[k] = bg;
            if (bg >= 0) my_scores[bg] = -1e38f;
        }
        __syncthreads();
    }
}

// Online-softmax GQA Sparse Attention + Fused Sigmoid Output Gate!
// Grid: (num_q_heads=16, M), Block: 256 threads (1 thread per head_dim=256 element!).
// Handles BOTH exact full causal (when complete_groups <= 512) AND sparse top-512 groups + tail!
__global__ void qsa_gqa_attention_gated_kernel(
    const __nv_bfloat16* __restrict__ q,               // [M, 16, 256]
    const __nv_bfloat16* __restrict__ gate,            // [M, 16, 256]
    const __nv_bfloat16* __restrict__ k_cache,         // [max_seq, 2, 256]
    const __nv_bfloat16* __restrict__ v_cache,         // [max_seq, 2, 256]
    const int32_t* __restrict__ selected_groups,       // [M, 512] (used only if complete_groups > 512)
    __nv_bfloat16* __restrict__ out_gated,             // [M, 16 * 256]
    int pos_offset, int group_budget)
{
    constexpr int D = 256;
    constexpr int NUM_Q_HEADS = 16;
    constexpr int NUM_KV_HEADS = 2;
    constexpr int GQA_GROUP = NUM_Q_HEADS / NUM_KV_HEADS; // 8

    const int qh = blockIdx.x;
    const int m = blockIdx.y;
    const int kvh = qh / GQA_GROUP;
    const int d = threadIdx.x; // 0..255

    __shared__ float smem_red[32];

    const float scale = 1.0f / 16.0f; // head_dim^-0.5 = 256^-0.5
    const size_t q_off = ((size_t)m * NUM_Q_HEADS + qh) * D + d;
    const float q_reg = __bfloat162float(q[q_off]) * scale;

    const int q_pos = pos_offset + m;
    const int complete_groups = (q_pos + 1) >> 2;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;

    auto attend_pos = [&](int p) {
        const size_t kv_off = ((size_t)p * NUM_KV_HEADS + kvh) * D + d;
        float k_v = __bfloat162float(k_cache[kv_off]);
        float score = block_reduce_sum(q_reg * k_v, smem_red);
        float new_max = fmaxf(m_max, score);
        float alpha = expf(m_max - new_max);
        float w = expf(score - new_max);
        l_sum = l_sum * alpha + w;
        acc = acc * alpha + w * __bfloat162float(v_cache[kv_off]);
        m_max = new_max;
    };

    if (complete_groups <= group_budget) {
        // Exact causal full attention over [0 .. q_pos]
        for (int p = 0; p <= q_pos; ++p) {
            attend_pos(p);
        }
    } else {
        // Sparse QSA: top-512 selected groups (4 tokens each) + unfinished tail tokens
        const int32_t* my_groups = selected_groups + (size_t)m * group_budget;
        for (int gi = 0; gi < group_budget; ++gi) {
            int g = my_groups[gi];
            if (g < 0) continue;
            int base = g << 2;
            attend_pos(base + 0);
            attend_pos(base + 1);
            attend_pos(base + 2);
            attend_pos(base + 3);
        }
        for (int p = (complete_groups << 2); p <= q_pos; ++p) {
            attend_pos(p);
        }
    }

    float attn_v = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
    float g_v = sigmoid_f32(__bfloat162float(gate[q_off]));
    out_gated[q_off] = __float2bfloat16(attn_v * g_v);
}

} // namespace detail

inline void launch_qsa_layer(
    const __nv_bfloat16* x,            // [M, 2048]
    const QSAWeights& w,
    __nv_bfloat16* k_cache,            // [max_seq, 2, 256]
    __nv_bfloat16* v_cache,            // [max_seq, 2, 256]
    __nv_bfloat16* idx_k_tail,         // [4, 128]
    __nv_bfloat16* idx_k_cache,        // [max_seq/4, 128]
    __nv_bfloat16* out,                // [M, 2048]
    // Scratch buffers
    __nv_bfloat16* scratch_qproj,      // [M, 8192]
    __nv_bfloat16* scratch_q,          // [M, 4096]
    __nv_bfloat16* scratch_gate,       // [M, 4096]
    __nv_bfloat16* scratch_idx_qk,     // [M, 640]
    __nv_bfloat16* scratch_idx_q,      // [M, 512]
    __nv_bfloat16* scratch_idx_k_raw,  // [M, 128]
    float* scratch_idx_scores,         // [M, max_seq/4]
    int32_t* scratch_sel_groups,       // [M, 512]
    int M, int pos_offset, int max_seq,
    int group_budget, int rotary_dim, float rope_theta, float eps,
    cudaStream_t stream)
{
    // 1. Q/gate, K, V projections (K, V write straight into KV cache at pos_offset!)
    launch_gemm_fp8_b128(x, w.q_proj, scratch_qproj, M, stream);
    __nv_bfloat16* k_dst = k_cache + (size_t)pos_offset * 512;
    __nv_bfloat16* v_dst = v_cache + (size_t)pos_offset * 512;
    launch_gemm_fp8_b128(x, w.k_proj, k_dst, M, stream);
    launch_gemm_fp8_b128(x, w.v_proj, v_dst, M, stream);

    // 2. Split Q and gate, apply q_norm/k_norm (1+w), apply partial RoPE (rotary_dim=64)
    int n_q = M * 16 * 256;
    detail::split_q_and_gate_kernel<<<(n_q + 255) / 256, 256, 0, stream>>>(
        scratch_qproj, scratch_q, scratch_gate, M, 16, 256);
    CHECK_CUDA(cudaGetLastError());

    launch_rmsnorm_grouped(scratch_q, w.q_norm, scratch_q, M, 16 * 256, 256, false, eps, stream);
    launch_rmsnorm_grouped(k_dst,     w.k_norm, k_dst,     M,  2 * 256, 256, false, eps, stream);
    launch_partial_rope(scratch_q, M, 16, 256, rotary_dim, pos_offset, rope_theta, stream);
    launch_partial_rope(k_dst,     M,  2, 256, rotary_dim, pos_offset, rope_theta, stream);

    // 3. QSA Indexer: project Q/K, update compressed 4-token key cache, select top-512 if >2048 tokens
    launch_gemm_bf16(x, w.index_qk_proj, scratch_idx_qk, M, 640, 2048, stream);
    int n_iqk = M * 640;
    detail::split_indexer_qk_kernel<<<(n_iqk + 255) / 256, 256, 0, stream>>>(
        scratch_idx_qk, scratch_idx_q, scratch_idx_k_raw, M, 512, 128);
    CHECK_CUDA(cudaGetLastError());

    detail::update_indexer_compressed_k_kernel<<<1, 128, 0, stream>>>(
        scratch_idx_k_raw, w.index_k_norm, idx_k_tail, idx_k_cache,
        M, pos_offset, rotary_dim, (double)rope_theta, eps);
    CHECK_CUDA(cudaGetLastError());

    int max_complete_groups = (pos_offset + M) >> 2;
    if (max_complete_groups > group_budget) {
        launch_rmsnorm_grouped(scratch_idx_q, w.index_q_norm, scratch_idx_q, M, 4 * 128, 128, false, eps, stream);
        launch_partial_rope(scratch_idx_q, M, 4, 128, rotary_dim, pos_offset, rope_theta, stream);
        detail::indexer_score_and_select_kernel<<<M, 256, 0, stream>>>(
            scratch_idx_q, idx_k_cache, scratch_idx_scores, scratch_sel_groups,
            M, pos_offset, max_seq >> 2, group_budget);
        CHECK_CUDA(cudaGetLastError());
    }

    // 4. Online-softmax GQA sparse attention + fused sigmoid output gate -> o_proj
    dim3 attn_grid(16, M);
    // Reuse scratch_qproj [M, 4096] as attn_gated output buffer
    detail::qsa_gqa_attention_gated_kernel<<<attn_grid, 256, 0, stream>>>(
        scratch_q, scratch_gate, k_cache, v_cache, scratch_sel_groups,
        scratch_qproj, pos_offset, group_budget);
    CHECK_CUDA(cudaGetLastError());

    launch_gemm_fp8_b128(scratch_qproj, w.o_proj, out, M, stream);
}

} // namespace l4
