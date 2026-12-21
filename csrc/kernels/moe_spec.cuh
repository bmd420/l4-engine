// csrc/kernels/moe_spec.cuh
// Milestone 4D Priority 1: Opt-In MoE-Spec Tail-Budgeting for M=2..8 Speculative Verification.
//   - Default OFF (budget <= 0): 100% bit-exact passthrough, zero extra graph recapture.
//   - When budget > 0 (e.g. 24, 32, 40):
//       * Always locks ALL 8 experts of Token 0 (and slots 0..exact_slots-1) 100% exact.
//       * Ranks remaining experts for draft slots exact_slots..M-1 by position/confidence-weighted
//         cumulative router probability sum_{m >= exact_slots} slot_weight[m] * topk_weights[m, k].
//       * Caps total unique active experts/layer at max(budget, n_locked).
//       * Renormalizes surviving routing weights for pruned draft tokens so routed MoE activation
//         scale stays calibrated, and writes eff_pair_weights[M*8] (0.0f for pruned pairs) so
//         moe_reduce_prefill_kernel skips pruned slots with zero stale reads and zero memset!
#pragma once

#include "../core/cuda_utils.cuh"

#include <cmath>
#include <cstdint>

namespace l4 {

struct MoEExpertTask {
    int expert_id;
    int pair_offset;
    int num_tokens; // 1..32 (1..8 verify, 1..32 prefill)
};

// 40-byte device control struct uploaded async per verify step (100% CUDA Graph safe!).
struct MoESpecDeviceCfg {
    int32_t budget = 0;          // 0 = OFF (exact); >0 = max unique experts/layer
    int32_t exact_slots = 1;     // >= 1 (Token 0 always exact; >1 for confidence-gated prefix)
    float   slot_weight[8] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
};

namespace detail {

// Single-block (256 threads = 1 thread per expert) CUDA-Graph-safe MoE-Spec task builder for M <= 8.
__global__ void build_moe_tasks_spec_kernel(
    const int32_t* __restrict__ topk_ids,          // [M, 8]
    const float* __restrict__ topk_weights,        // [M, 8]
    const MoESpecDeviceCfg* __restrict__ cfg,      // [1] device control struct (nullable -> exact)
    MoEExpertTask* __restrict__ tasks,             // [M * 8]
    int32_t* __restrict__ sorted_tok_ids,          // [M * 8]
    int32_t* __restrict__ sorted_pair_ids,         // [M * 8]
    float* __restrict__ sorted_weights,            // [M * 8]
    float* __restrict__ eff_pair_weights,          // [M * 8] (0.0f for pruned pairs; exact/renorm for kept)
    int32_t* __restrict__ num_tasks_out,           // [1]
    unsigned long long* __restrict__ stats_out,    // optional [3]: {active_exp, total_unique_exp, calls}
    int M, int task_cap = 8)
{
    __shared__ int   s_counts[256];
    __shared__ int   s_cursors[256];
    __shared__ int   s_locked[256];
    __shared__ int   s_selected[256];
    __shared__ float s_score[256];
    __shared__ float s_red_val[8];
    __shared__ int   s_red_idx[8];
    __shared__ float s_orig_sum[8];
    __shared__ float s_kept_sum[8];
    __shared__ int   s_n_unique;
    __shared__ int   s_n_locked;

    const int e = threadIdx.x;
    const int warp_id = e >> 5;
    const int lane_id = e & 31;
    const int total_pairs = M * 8;

    const int budget = (cfg != nullptr) ? cfg->budget : 0;
    int exact_slots = (cfg != nullptr) ? cfg->exact_slots : 1;
    if (exact_slots < 1) exact_slots = 1;
    if (exact_slots > M) exact_slots = M;

    s_counts[e] = 0;
    s_locked[e] = 0;
    s_selected[e] = 0;
    s_score[e] = 0.0f;
    if (e < 8) {
        s_orig_sum[e] = 0.0f;
        s_kept_sum[e] = 0.0f;
    }
    __syncthreads();

    // 1. Histogram all M * 8 routing pairs, lock exact_slots, and score draft experts
    if (e < total_pairs) {
        const int m = e >> 3;
        const int exp = topk_ids[e];
        const float w = topk_weights[e];
        atomicAdd(&s_counts[exp], 1);
        atomicAdd(&s_orig_sum[m], w);
        if (m < exact_slots) {
            atomicOr(&s_locked[exp], 1);
        } else {
            const float sw = (cfg != nullptr) ? cfg->slot_weight[m] : 1.0f;
            atomicAdd(&s_score[exp], sw * w);
        }
    }
    __syncthreads();

    // 2. Count total unique experts and locked exact experts across the 256 experts
    int my_u = (s_counts[e] > 0) ? 1 : 0;
    int my_l = (s_locked[e] != 0) ? 1 : 0;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        my_u += __shfl_down_sync(0xffffffffu, my_u, off);
        my_l += __shfl_down_sync(0xffffffffu, my_l, off);
    }
    if (lane_id == 0) {
        s_red_idx[warp_id] = my_u;
        s_red_val[warp_id] = (float)my_l;
    }
    __syncthreads();
    if (e == 0) {
        int nu = 0, nl = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            nu += s_red_idx[w];
            nl += (int)s_red_val[w];
        }
        s_n_unique = nu;
        s_n_locked = nl;
    }
    __syncthreads();

    // 3. Exact passthrough vs greedy budget selection
    if (budget <= 0 || M <= 1 || s_n_unique <= budget) {
        s_selected[e] = (s_counts[e] > 0) ? 1 : 0;
        if (e < total_pairs) {
            eff_pair_weights[e] = topk_weights[e];
        }
        __syncthreads();
    } else {
        // Lock all experts from exact_slots (always includes all 8 of Token 0!)
        s_selected[e] = (s_locked[e] != 0) ? 1 : 0;
        __syncthreads();

        const int rem_picks = (budget > s_n_locked) ? (budget - s_n_locked) : 0;
        for (int pick = 0; pick < rem_picks; ++pick) {
            float bv = (s_counts[e] > 0 && s_selected[e] == 0) ? s_score[e] : -1.0f;
            int bi = e;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xffffffffu, bv, off);
                int oi = __shfl_down_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane_id == 0) {
                s_red_val[warp_id] = bv;
                s_red_idx[warp_id] = bi;
            }
            __syncthreads();
            if (e == 0) {
                float gb = s_red_val[0];
                int gi = s_red_idx[0];
                #pragma unroll
                for (int w = 1; w < 8; ++w) {
                    if (s_red_val[w] > gb || (s_red_val[w] == gb && s_red_idx[w] < gi)) {
                        gb = s_red_val[w];
                        gi = s_red_idx[w];
                    }
                }
                if (gb >= 0.0f) s_selected[gi] = 1;
            }
            __syncthreads();
        }

        // Recount only kept pairs and sum surviving routing weights per token
        s_counts[e] = 0;
        __syncthreads();
        if (e < total_pairs) {
            const int m = e >> 3;
            const int exp = topk_ids[e];
            if (s_selected[exp]) {
                atomicAdd(&s_counts[exp], 1);
                atomicAdd(&s_kept_sum[m], topk_weights[e]);
            }
        }
        __syncthreads();

        if (e < total_pairs) {
            const int m = e >> 3;
            const int exp = topk_ids[e];
            if (!s_selected[exp]) {
                eff_pair_weights[e] = 0.0f;
            } else if (m < exact_slots) {
                eff_pair_weights[e] = topk_weights[e]; // Bit-exact for Token 0 / exact_slots
            } else {
                const float ks = s_kept_sum[m];
                const float os = s_orig_sum[m];
                // Preserve exact weights if all 8 experts survived; otherwise renormalize to preserve scale
                if (fabsf(os - ks) > 1e-7f && ks > 1e-12f) {
                    eff_pair_weights[e] = topk_weights[e] * (os / ks);
                } else {
                    eff_pair_weights[e] = topk_weights[e];
                }
            }
        }
        __syncthreads();
    }

    // 4. Build MoEExpertTask list strictly for selected experts
    if (e == 0) {
        int off = 0, nt = 0, n_act_exp = 0;
        for (int exp = 0; exp < 256; ++exp) {
            s_cursors[exp] = off;
            int c = s_counts[exp];
            if (c > 0) ++n_act_exp;
            int rem = c, cur = off;
            while (rem > 0) {
                int chunk = (rem > task_cap) ? task_cap : rem;
                tasks[nt++] = {exp, cur, chunk};
                cur += chunk;
                rem -= chunk;
            }
            off += c;
        }
        *num_tasks_out = nt;
        if (stats_out != nullptr) {
            atomicAdd(&stats_out[0], (unsigned long long)n_act_exp);
            atomicAdd(&stats_out[1], (unsigned long long)s_n_unique);
            atomicAdd(&stats_out[2], 1ULL);
        }
    }
    __syncthreads();

    // 5. Scatter only selected pairs (matches s_counts 1-to-1 even if a weight is 0.0f)
    if (e < total_pairs) {
        const int exp = topk_ids[e];
        if (s_selected[exp]) {
            const int dst = atomicAdd(&s_cursors[exp], 1);
            sorted_tok_ids[dst] = e >> 3;
            sorted_pair_ids[dst] = e;
            sorted_weights[dst] = eff_pair_weights[e];
        }
    }
}

} // namespace detail

} // namespace l4
