// csrc/kernels/gdn_linear_attn.cuh
// Exact Qwen4-35B-A3B Gated DeltaNet (linear_attention):
//   - Causal depthwise conv1d (k=4, d=1, SiLU) with [3, 8192] time-major rolling state
//   - Register-resident FP32 Gated Delta Rule across 32 value heads x (128x128) state:
//     * Loads 2 MiB FP32 state ONCE per layer (both M=1 decode and M=512 prefill!)
//     * Read-only speculative verify mode (`write_state=false`) + exact batched 30-layer replay commit!
//   - 1-centered GatedRMSNorm with sigmoid output gate (config.output_gate_type == "sigmoid")
#pragma once

#include "../core/cuda_utils.cuh"
#include "../core/qwen4_weights.hpp"
#include "gemm_bf16.cuh"
#include "gemm_fp8_b128.cuh"
#include "rmsnorm.cuh"

namespace l4 {

namespace detail {

// Causal depthwise conv1d (k=4, d=1, silu) in-place on mixed_qkv [M, C=8192].
// conv_state: [3, C] BF16 storing last 3 pre-conv inputs.
// If `save_pre_conv` is non-null, saves raw pre-conv x [M, C] for exact speculative rollback.
// If `write_state` is false, conv_state is left untouched (read-only speculative verify!).
__global__ void gdn_causal_conv1d_silu_kernel(
    __nv_bfloat16* __restrict__ x,              // [M, C] (overwritten with SiLU(conv(x)) if out_post==nullptr)
    const __nv_bfloat16* __restrict__ w,        // [C, 4]
    __nv_bfloat16* __restrict__ conv_state,     // [3, C]
    __nv_bfloat16* __restrict__ save_pre_conv,  // optional [M, C]
    __nv_bfloat16* __restrict__ out_post_conv,  // optional [M, C] (if non-null, writes post-conv directly here!)
    int M, int C, bool write_state)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const float w0 = __bfloat162float(w[(size_t)c * 4 + 0]);
    const float w1 = __bfloat162float(w[(size_t)c * 4 + 1]);
    const float w2 = __bfloat162float(w[(size_t)c * 4 + 2]);
    const float w3 = __bfloat162float(w[(size_t)c * 4 + 3]);

    float h0 = __bfloat162float(conv_state[(size_t)0 * C + c]);
    float h1 = __bfloat162float(conv_state[(size_t)1 * C + c]);
    float h2 = __bfloat162float(conv_state[(size_t)2 * C + c]);
    __nv_bfloat16* dst = out_post_conv ? out_post_conv : x;

    for (int t = 0; t < M; ++t) {
        __nv_bfloat16 raw_b = x[(size_t)t * C + c];
        if (save_pre_conv) save_pre_conv[(size_t)t * C + c] = raw_b;
        float cur = __bfloat162float(raw_b);
        float y = w0 * h0 + w1 * h1 + w2 * h2 + w3 * cur;
        dst[(size_t)t * C + c] = __float2bfloat16(silu_f32(y));
        h0 = h1;
        h1 = h2;
        h2 = cur;
    }

    if (write_state) {
        conv_state[(size_t)0 * C + c] = __float2bfloat16(h0);
        conv_state[(size_t)1 * C + c] = __float2bfloat16(h1);
        conv_state[(size_t)2 * C + c] = __float2bfloat16(h2);
    }
}

// Parallel-in-time uint4-vectorized causal depthwise conv1d (k=4, d=1, SiLU) for prefill (M > 8).
// Out-of-place (reads x [M, C], writes out_post [M, C]) -> 100% parallel across BOTH M and C!
// Grid: dim3(C / (256 * 8), (M + 15) / 16) = (4, 32) = 128 CTAs at PP512!
__global__ void gdn_causal_conv1d_silu_prefill_kernel(
    const __nv_bfloat16* __restrict__ x,        // [M, C]
    const __nv_bfloat16* __restrict__ w,        // [C, 4]
    __nv_bfloat16* __restrict__ conv_state,     // [3, C]
    __nv_bfloat16* __restrict__ out_post,       // [M, C]
    int M, int C)
{
    const int c8 = (blockIdx.x * blockDim.x + threadIdx.x);
    const int c0 = c8 << 3;
    if (c0 >= C) return;

    const int t0 = blockIdx.y * 16;
    const int t1 = (t0 + 16 < M) ? (t0 + 16) : M;
    const int C8 = C >> 3;

    // Load 8 channels x 4 weights once into registers
    float w0[8], w1[8], w2[8], w3[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const __nv_bfloat16* wp = w + (size_t)(c0 + j) * 4;
        w0[j] = __bfloat162float(wp[0]);
        w1[j] = __bfloat162float(wp[1]);
        w2[j] = __bfloat162float(wp[2]);
        w3[j] = __bfloat162float(wp[3]);
    }

    auto load_f32x8 = [&](const __nv_bfloat16* base, int row, float dst[8]) {
        uint4 v = reinterpret_cast<const uint4*>(base)[(size_t)row * C8 + c8];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            dst[j * 2 + 0] = f.x;
            dst[j * 2 + 1] = f.y;
        }
    };

    float h0[8], h1[8], h2[8];
    // Initialize rolling 3-step history at t0
    if (t0 >= 3) {
        load_f32x8(x, t0 - 3, h0);
        load_f32x8(x, t0 - 2, h1);
        load_f32x8(x, t0 - 1, h2);
    } else {
        auto load_hist = [&](int idx, float dst[8]) {
            if (idx < 0) load_f32x8(conv_state, idx + 3, dst);
            else         load_f32x8(x, idx, dst);
        };
        load_hist(t0 - 3, h0);
        load_hist(t0 - 2, h1);
        load_hist(t0 - 1, h2);
    }

    for (int t = t0; t < t1; ++t) {
        float cur[8];
        load_f32x8(x, t, cur);
        uint4 ov;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int j0 = j * 2, j1 = j * 2 + 1;
            float y0 = w0[j0] * h0[j0] + w1[j0] * h1[j0] + w2[j0] * h2[j0] + w3[j0] * cur[j0];
            float y1 = w0[j1] * h0[j1] + w1[j1] * h1[j1] + w2[j1] * h2[j1] + w3[j1] * cur[j1];
            op[j] = __floats2bfloat162_rn(silu_f32(y0), silu_f32(y1));
        }
        reinterpret_cast<uint4*>(out_post)[(size_t)t * C8 + c8] = ov;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            h0[j] = h1[j];
            h1[j] = h2[j];
            h2[j] = cur[j];
        }
    }
}

// Update conv_state [3, C] with the final 3 pre-conv inputs from x [M, C] (1 tiny launch after parallel conv1d).
__global__ void gdn_conv_state_update_prefill_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ conv_state,
    int M, int C)
{
    const int c8 = blockIdx.x * blockDim.x + threadIdx.x;
    const int C8 = C >> 3;
    if (c8 >= C8) return;
    uint4* st8 = reinterpret_cast<uint4*>(conv_state);
    const uint4* x8 = reinterpret_cast<const uint4*>(x);
    if (M >= 3) {
        st8[0 * C8 + c8] = x8[(size_t)(M - 3) * C8 + c8];
        st8[1 * C8 + c8] = x8[(size_t)(M - 2) * C8 + c8];
        st8[2 * C8 + c8] = x8[(size_t)(M - 1) * C8 + c8];
    } else if (M == 2) {
        uint4 old2 = st8[2 * C8 + c8];
        st8[0 * C8 + c8] = old2;
        st8[1 * C8 + c8] = x8[0 * C8 + c8];
        st8[2 * C8 + c8] = x8[1 * C8 + c8];
    } else if (M == 1) {
        uint4 old1 = st8[1 * C8 + c8];
        uint4 old2 = st8[2 * C8 + c8];
        st8[0 * C8 + c8] = old1;
        st8[1 * C8 + c8] = old2;
        st8[2 * C8 + c8] = x8[0 * C8 + c8];
    }
}

// Batched conv-state commit across all 30 GDN layers from saved pre-conv inputs [30, MAX_V, 8192].
__global__ void gdn_conv_commit_batch_kernel(
    const __nv_bfloat16* __restrict__ saved_pre_conv, // [30, stride_m, C]
    __nv_bfloat16* const* __restrict__ conv_states,   // [30] pointers to [3, C]
    int n_accept, int stride_m, int C)
{
    const int l = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    __nv_bfloat16* st = conv_states[l];
    const __nv_bfloat16* pre = saved_pre_conv + (size_t)l * stride_m * C;

    __nv_bfloat16 h0 = st[(size_t)0 * C + c];
    __nv_bfloat16 h1 = st[(size_t)1 * C + c];
    __nv_bfloat16 h2 = st[(size_t)2 * C + c];
    for (int t = 0; t < n_accept; ++t) {
        h0 = h1;
        h1 = h2;
        h2 = pre[(size_t)t * C + c];
    }
    st[(size_t)0 * C + c] = h0;
    st[(size_t)1 * C + c] = h1;
    st[(size_t)2 * C + c] = h2;
}

// Register-resident FP32 Gated Delta Rule kernel!
// If `write_state` is false (read-only speculative verify), recurrent state is untouched in VRAM!
__global__ void gdn_recurrent_step_kernel(
    const __nv_bfloat16* __restrict__ mixed_qkv, // [M, 8192]
    const float* __restrict__ a_proj,            // [M, 32]
    const float* __restrict__ b_proj,            // [M, 32]
    const float* __restrict__ A_log,             // [32]
    const float* __restrict__ dt_bias,           // [32]
    float* __restrict__ state,                   // [32, 128, 128] FP32
    __nv_bfloat16* __restrict__ core_out,        // [M, 32 * 128] (can be nullptr for commit-only!)
    int M, bool write_state)
{
    constexpr int K_DIM = 128;
    constexpr int V_DIM = 128;
    constexpr int QKV_STRIDE = 8192;
    constexpr int K_PER_WARP = 32;

    const int v_tile = blockIdx.x;
    const int vh = blockIdx.y;
    const int kh = vh >> 1;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int v_col = v_tile * 32 + lane_id;
    const int k_base = warp_id * K_PER_WARP;

    __shared__ float s_q[K_DIM];
    __shared__ float s_k[K_DIM];
    __shared__ float s_red_kv[4][32];
    __shared__ float s_red_out[4][32];
    __shared__ float s_norm_red[4];

    const float neg_exp_A = -expf(A_log[vh]);
    const float bias_vh = dt_bias[vh];
    float* S_head = state + (size_t)vh * K_DIM * V_DIM;

    float s_reg[K_PER_WARP];
    #pragma unroll
    for (int i = 0; i < K_PER_WARP; ++i) {
        s_reg[i] = S_head[(size_t)(k_base + i) * V_DIM + v_col];
    }

    const float q_scale = rsqrtf((float)K_DIM);

    for (int t = 0; t < M; ++t) {
        const __nv_bfloat16* tok_qkv = mixed_qkv + (size_t)t * QKV_STRIDE;

        float qv = core_out ? __bfloat162float(tok_qkv[kh * K_DIM + threadIdx.x]) : 0.0f;
        float kv = __bfloat162float(tok_qkv[2048 + kh * K_DIM + threadIdx.x]);

        if (core_out) {
            float q_sq = warp_reduce_sum(qv * qv);
            if (lane_id == 0) s_norm_red[warp_id] = q_sq;
            __syncthreads();
            float q_tot = s_norm_red[0] + s_norm_red[1] + s_norm_red[2] + s_norm_red[3];
            s_q[threadIdx.x] = qv * rsqrtf(q_tot + 1e-6f) * q_scale;
            __syncthreads();
        }

        float k_sq = warp_reduce_sum(kv * kv);
        if (lane_id == 0) s_norm_red[warp_id] = k_sq;
        __syncthreads();
        float k_tot = s_norm_red[0] + s_norm_red[1] + s_norm_red[2] + s_norm_red[3];
        s_k[threadIdx.x] = kv * rsqrtf(k_tot + 1e-6f);
        __syncthreads();

        float x_sp = a_proj[(size_t)t * 32 + vh] + bias_vh;
        float sp = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp));
        float decay = expf(neg_exp_A * sp);
        float beta = sigmoid_f32(b_proj[(size_t)t * 32 + vh]);

        float kv_part = 0.0f;
        #pragma unroll
        for (int i = 0; i < K_PER_WARP; ++i) {
            s_reg[i] *= decay;
            kv_part += s_reg[i] * s_k[k_base + i];
        }
        s_red_kv[warp_id][lane_id] = kv_part;
        __syncthreads();

        float kv_mem = s_red_kv[0][lane_id] + s_red_kv[1][lane_id] + s_red_kv[2][lane_id] + s_red_kv[3][lane_id];
        float v_val = __bfloat162float(tok_qkv[4096 + vh * V_DIM + v_col]);
        float delta = (v_val - kv_mem) * beta;

        if (core_out) {
            float out_part = 0.0f;
            #pragma unroll
            for (int i = 0; i < K_PER_WARP; ++i) {
                s_reg[i] += s_k[k_base + i] * delta;
                out_part += s_reg[i] * s_q[k_base + i];
            }
            s_red_out[warp_id][lane_id] = out_part;
            __syncthreads();
            if (warp_id == 0) {
                float o_val = s_red_out[0][lane_id] + s_red_out[1][lane_id] + s_red_out[2][lane_id] + s_red_out[3][lane_id];
                core_out[(size_t)t * 4096 + vh * V_DIM + v_col] = __float2bfloat16(o_val);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < K_PER_WARP; ++i) {
                s_reg[i] += s_k[k_base + i] * delta;
            }
        }
        __syncthreads();
    }

    if (write_state) {
        #pragma unroll
        for (int i = 0; i < K_PER_WARP; ++i) {
            S_head[(size_t)(k_base + i) * V_DIM + v_col] = s_reg[i];
        }
    }
}

// Chunkwise Parallel (C=16, Pure FP32 WY-representation) Gated Delta Rule Prefill Kernel!
// Eliminates 13.3x __syncthreads() barriers (2,560 -> 192 at PP512) and amortizes S_reg across 16 tokens
// while maintaining exact FP32 precision (cos >= 0.99999 vs sequential).
__global__ void gdn_chunk16_prefill_kernel(
    const __nv_bfloat16* __restrict__ mixed_qkv, // [M, 8192]
    const float* __restrict__ a_proj,            // [M, 32]
    const float* __restrict__ b_proj,            // [M, 32]
    const float* __restrict__ A_log,             // [32]
    const float* __restrict__ dt_bias,           // [32]
    float* __restrict__ state,                   // [32, 128, 128] FP32
    __nv_bfloat16* __restrict__ core_out,        // [M, 32 * 128]
    int M)
{
    constexpr int C = 16;
    constexpr int K_DIM = 128;
    constexpr int V_DIM = 128;
    constexpr int QKV_STRIDE = 8192;
    constexpr int K_PER_WARP = 32;

    const int v_tile = blockIdx.x;
    const int vh = blockIdx.y;
    const int kh = vh >> 1;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int v_col = v_tile * 32 + lane_id;
    const int k_base = warp_id * K_PER_WARP;

    __shared__ float s_q[C][K_DIM];      // 8 KiB
    __shared__ float s_k[C][K_DIM];      // 8 KiB
    __shared__ float s_w[C][K_DIM];      // 8 KiB
    __shared__ float s_u[C][32];         // 2 KiB (holds u -> v_tilde)
    __shared__ float s_A[C][C];          // 1 KiB (holds lower-tri A, reused for QK)
    __shared__ float s_red[4][C][32];    // 8 KiB (warp-reduce buffer for wS & qS)
    __shared__ float s_g[C];             // cumulative log-decay
    __shared__ float s_beta[C];

    const float neg_exp_A = -expf(A_log[vh]);
    const float bias_vh = dt_bias[vh];
    const float q_scale = rsqrtf((float)K_DIM);
    float* S_head = state + (size_t)vh * K_DIM * V_DIM;

    float s_reg[K_PER_WARP];
    #pragma unroll
    for (int i = 0; i < K_PER_WARP; ++i) {
        s_reg[i] = S_head[(size_t)(k_base + i) * V_DIM + v_col];
    }

    for (int t0 = 0; t0 < M; t0 += C) {
        const int clen = (t0 + C <= M) ? C : (M - t0);

        // 1. Warp-parallel L2-norm of Q & K (zero __syncthreads()!) + cumulative log-decay g & beta
        for (int t = warp_id; t < clen; t += 4) {
            const __nv_bfloat16* tok_qkv = mixed_qkv + (size_t)(t0 + t) * QKV_STRIDE;
            float qv[4], kv[4];
            float q_sq = 0.0f, k_sq = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int d = lane_id * 4 + j;
                qv[j] = __bfloat162float(tok_qkv[kh * K_DIM + d]);
                kv[j] = __bfloat162float(tok_qkv[2048 + kh * K_DIM + d]);
                q_sq += qv[j] * qv[j];
                k_sq += kv[j] * kv[j];
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                q_sq += __shfl_xor_sync(0xffffffffu, q_sq, off);
                k_sq += __shfl_xor_sync(0xffffffffu, k_sq, off);
            }
            float q_inv = rsqrtf(q_sq + 1e-6f) * q_scale;
            float k_inv = rsqrtf(k_sq + 1e-6f);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int d = lane_id * 4 + j;
                s_q[t][d] = qv[j] * q_inv;
                s_k[t][d] = kv[j] * k_inv;
            }
            float bv = sigmoid_f32(b_proj[(size_t)(t0 + t) * 32 + vh]);
            if (lane_id == 0) s_beta[t] = bv;
            s_u[t][lane_id] = bv * __bfloat162float(tok_qkv[4096 + vh * V_DIM + v_col]);
        }
        if (tid == 0) {
            float g_acc = 0.0f;
            for (int t = 0; t < clen; ++t) {
                float x_sp = a_proj[(size_t)(t0 + t) * 32 + vh] + bias_vh;
                float sp = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp));
                g_acc += neg_exp_A * sp;
                s_g[t] = g_acc;
            }
        }
        __syncthreads();

        // 2. Strictly lower-triangular A[t][s] = beta[t] * exp(g[t] - g[s]) * dot(k[t], k[s]) (s < t)
        // 16*16 = 256 entries -> 128 threads x 2 entries each
        for (int idx = tid; idx < C * C; idx += 128) {
            int t = idx >> 4;
            int s = idx & 15;
            float val = 0.0f;
            if (t < clen && s < t) {
                float dot = 0.0f;
                for (int d = 0; d < K_DIM; ++d) dot += s_k[t][d] * s_k[s][d];
                val = s_beta[t] * expf(s_g[t] - s_g[s]) * dot;
            }
            s_A[t][s] = val;
        }
        __syncthreads();

        // 3. Forward substitution (ZERO barriers! Each thread owns 1 independent column!)
        // Thread tid (0..127) computes s_w[0..clen-1][tid]
        {
            float w_col[C];
            for (int t = 0; t < clen; ++t) {
                float v = s_beta[t] * expf(s_g[t]) * s_k[t][tid];
                for (int s = 0; s < t; ++s) v -= s_A[t][s] * w_col[s];
                w_col[t] = v;
                s_w[t][tid] = v;
            }
        }
        // Threads 0..31 compute s_u[0..clen-1][tid]
        if (tid < 32) {
            float u_col[C];
            for (int t = 0; t < clen; ++t) {
                float v = s_u[t][tid];
                for (int s = 0; s < t; ++s) v -= s_A[t][s] * u_col[s];
                u_col[t] = v;
                s_u[t][tid] = v;
            }
        }
        __syncthreads();

        // 4. Compute wS[t][v_col] and qS[t][v_col] reading s_reg[0..31] ONCE!
        float ws_part[C], qs_part[C];
        #pragma unroll
        for (int t = 0; t < C; ++t) { ws_part[t] = 0.0f; qs_part[t] = 0.0f; }

        #pragma unroll
        for (int i = 0; i < K_PER_WARP; ++i) {
            float sr = s_reg[i];
            int k_idx = k_base + i;
            for (int t = 0; t < clen; ++t) {
                ws_part[t] = fmaf(sr, s_w[t][k_idx], ws_part[t]);
                qs_part[t] = fmaf(sr, s_q[t][k_idx], qs_part[t]);
            }
        }
        for (int t = 0; t < clen; ++t) s_red[warp_id][t][lane_id] = ws_part[t];
        __syncthreads();

        // Warp 0 finalizes v_tilde = u - wS into s_u[t][lane_id]
        if (warp_id == 0) {
            for (int t = 0; t < clen; ++t) {
                float ws = s_red[0][t][lane_id] + s_red[1][t][lane_id] + s_red[2][t][lane_id] + s_red[3][t][lane_id];
                s_u[t][lane_id] -= ws;
            }
        }
        // Also compute lower-triangular QK[t][s] = exp(g[t] - g[s]) * dot(q[t], k[s]) (s <= t) in s_A!
        // Note: wait for s_red before overwriting s_red with qs_part!
        __syncthreads();

        for (int t = 0; t < clen; ++t) s_red[warp_id][t][lane_id] = qs_part[t];
        for (int idx = tid; idx < C * C; idx += 128) {
            int t = idx >> 4;
            int s = idx & 15;
            float val = 0.0f;
            if (t < clen && s <= t) {
                float dot = 0.0f;
                for (int d = 0; d < K_DIM; ++d) dot += s_q[t][d] * s_k[s][d];
                val = expf(s_g[t] - s_g[s]) * dot;
            }
            s_A[t][s] = val;
        }
        __syncthreads();

        // 5. Write outputs (Warp 0) + Update S_reg (ALL 4 warps)!
        if (warp_id == 0) {
            for (int t = 0; t < clen; ++t) {
                float qs = s_red[0][t][lane_id] + s_red[1][t][lane_id] + s_red[2][t][lane_id] + s_red[3][t][lane_id];
                float o_val = expf(s_g[t]) * qs;
                for (int s = 0; s <= t; ++s) {
                    o_val = fmaf(s_A[t][s], s_u[s][lane_id], o_val);
                }
                core_out[(size_t)(t0 + t) * 4096 + vh * V_DIM + v_col] = __float2bfloat16(o_val);
            }
        }

        const float g_last = s_g[clen - 1];
        const float decay_chunk = expf(g_last);
        float vt_loc[C];
        float dk_scale[C];
        for (int t = 0; t < clen; ++t) {
            vt_loc[t] = s_u[t][lane_id];
            dk_scale[t] = expf(g_last - s_g[t]);
        }
        #pragma unroll
        for (int i = 0; i < K_PER_WARP; ++i) {
            float sr = s_reg[i] * decay_chunk;
            int k_idx = k_base + i;
            for (int t = 0; t < clen; ++t) {
                sr = fmaf(s_k[t][k_idx] * dk_scale[t], vt_loc[t], sr);
            }
            s_reg[i] = sr;
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < K_PER_WARP; ++i) {
        S_head[(size_t)(k_base + i) * V_DIM + v_col] = s_reg[i];
    }
}

// Single-launch batched commit of ALL 30 GDN recurrent states after speculative verify!
// Grid: (4 v-tiles, 32 v-heads, 30 layers) = 3,840 CTAs; Block: 128 threads.
__global__ void gdn_recurrent_commit_batch_kernel(
    const __nv_bfloat16* __restrict__ saved_qkv,      // [30, stride_m, 8192] (post-conv!)
    const float* __restrict__ saved_a,                // [30, stride_m, 32]
    const float* __restrict__ saved_b,                // [30, stride_m, 32]
    const float* const* __restrict__ A_log_ptrs,      // [30]
    const float* const* __restrict__ dt_bias_ptrs,    // [30]
    float* const* __restrict__ state_ptrs,            // [30]
    int n_accept, int stride_m)
{
    constexpr int K_DIM = 128;
    constexpr int V_DIM = 128;
    constexpr int QKV_STRIDE = 8192;
    constexpr int K_PER_WARP = 32;

    const int v_tile = blockIdx.x;
    const int vh = blockIdx.y;
    const int l = blockIdx.z;
    const int kh = vh >> 1;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int v_col = v_tile * 32 + lane_id;
    const int k_base = warp_id * K_PER_WARP;

    __shared__ float s_k[K_DIM];
    __shared__ float s_red_kv[4][32];
    __shared__ float s_norm_red[4];

    const float neg_exp_A = -expf(A_log_ptrs[l][vh]);
    const float bias_vh = dt_bias_ptrs[l][vh];
    float* S_head = state_ptrs[l] + (size_t)vh * K_DIM * V_DIM;

    float s_reg[K_PER_WARP];
    #pragma unroll
    for (int i = 0; i < K_PER_WARP; ++i) {
        s_reg[i] = S_head[(size_t)(k_base + i) * V_DIM + v_col];
    }

    const __nv_bfloat16* l_qkv = saved_qkv + (size_t)l * stride_m * QKV_STRIDE;
    const float* l_a = saved_a + (size_t)l * stride_m * 32;
    const float* l_b = saved_b + (size_t)l * stride_m * 32;

    for (int t = 0; t < n_accept; ++t) {
        const __nv_bfloat16* tok_qkv = l_qkv + (size_t)t * QKV_STRIDE;
        float kv = __bfloat162float(tok_qkv[2048 + kh * K_DIM + threadIdx.x]);
        float k_sq = warp_reduce_sum(kv * kv);
        if (lane_id == 0) s_norm_red[warp_id] = k_sq;
        __syncthreads();
        float k_tot = s_norm_red[0] + s_norm_red[1] + s_norm_red[2] + s_norm_red[3];
        s_k[threadIdx.x] = kv * rsqrtf(k_tot + 1e-6f);
        __syncthreads();

        float x_sp = l_a[(size_t)t * 32 + vh] + bias_vh;
        float sp = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp));
        float decay = expf(neg_exp_A * sp);
        float beta = sigmoid_f32(l_b[(size_t)t * 32 + vh]);

        float kv_part = 0.0f;
        #pragma unroll
        for (int i = 0; i < K_PER_WARP; ++i) {
            s_reg[i] *= decay;
            kv_part += s_reg[i] * s_k[k_base + i];
        }
        s_red_kv[warp_id][lane_id] = kv_part;
        __syncthreads();

        float kv_mem = s_red_kv[0][lane_id] + s_red_kv[1][lane_id] + s_red_kv[2][lane_id] + s_red_kv[3][lane_id];
        float v_val = __bfloat162float(tok_qkv[4096 + vh * V_DIM + v_col]);
        float delta = (v_val - kv_mem) * beta;

        #pragma unroll
        for (int i = 0; i < K_PER_WARP; ++i) {
            s_reg[i] += s_k[k_base + i] * delta;
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < K_PER_WARP; ++i) {
        S_head[(size_t)(k_base + i) * V_DIM + v_col] = s_reg[i];
    }
}

} // namespace detail

inline void launch_gdn_layer(
    const __nv_bfloat16* x,         // [M, 2048]
    const GDNWeights& w,
    __nv_bfloat16* conv_state,      // [3, 8192]
    float* recurrent_state,         // [32, 128, 128] FP32
    __nv_bfloat16* out,             // [M, 2048]
    __nv_bfloat16* scratch_qkv,     // [M, 8192]
    __nv_bfloat16* scratch_z,       // [M, 4096]
    __nv_bfloat16* scratch_core,    // [M, 4096]
    float* scratch_a,               // [M, 32]
    float* scratch_b,               // [M, 32]
    int M, float eps, bool gate_is_sigmoid,
    cudaStream_t stream,
    bool use_fp8_tc = true,
    bool verify_readonly = false,
    __nv_bfloat16* save_pre_conv = nullptr,
    __nv_bfloat16* save_post_conv = nullptr,
    float* save_a = nullptr,
    float* save_b = nullptr,
    const FP8PrefillScratch* fp8_scratch = nullptr,
    __nv_bfloat16* scratch_qkv_post = nullptr)
{
    // 1. Projections (FP8 block-128 for qkv/z, BF16 for a/b -> write straight into save_a/save_b during verify!)
    float* dst_a = (verify_readonly && save_a) ? save_a : scratch_a;
    float* dst_b = (verify_readonly && save_b) ? save_b : scratch_b;
    launch_gemm_fp8_b128(x, w.in_proj_qkv, scratch_qkv, M, stream, 1.0f, use_fp8_tc, fp8_scratch);
    launch_gemm_fp8_b128(x, w.in_proj_z,   scratch_z,   M, stream, 1.0f, use_fp8_tc, fp8_scratch);
    launch_gemm_bf16_f32out(x, w.in_proj_a, dst_a, M, 32, 2048, stream);
    launch_gemm_bf16_f32out(x, w.in_proj_b, dst_b, M, 32, 2048, stream);

    // 2. Causal depthwise conv1d + SiLU
    __nv_bfloat16* qkv_post = (verify_readonly && save_post_conv) ? save_post_conv : scratch_qkv;
    if (M > 8 && !verify_readonly && scratch_qkv_post != nullptr) {
        qkv_post = scratch_qkv_post;
        dim3 cgrid((8192 / 8 + 255) / 256, (M + 15) / 16);
        detail::gdn_causal_conv1d_silu_prefill_kernel<<<cgrid, 256, 0, stream>>>(
            scratch_qkv, w.conv1d_w, conv_state, qkv_post, M, 8192);
        CHECK_CUDA(cudaGetLastError());
        detail::gdn_conv_state_update_prefill_kernel<<<(8192 / 8 + 255) / 256, 256, 0, stream>>>(
            scratch_qkv, conv_state, M, 8192);
        CHECK_CUDA(cudaGetLastError());
    } else {
        detail::gdn_causal_conv1d_silu_kernel<<<(8192 + 255) / 256, 256, 0, stream>>>(
            scratch_qkv, w.conv1d_w, conv_state,
            verify_readonly ? save_pre_conv : nullptr,
            (verify_readonly && save_post_conv) ? save_post_conv : nullptr,
            M, 8192, !verify_readonly);
        CHECK_CUDA(cudaGetLastError());
    }

    // 3. Exact FP32 Gated Delta Rule recurrence (chunk=16 WY prefill for M > 16, sequential for decode/verify!)
    dim3 grid(4, 32);
    if (M > 16 && !verify_readonly) {
        detail::gdn_chunk16_prefill_kernel<<<grid, 128, 0, stream>>>(
            qkv_post, dst_a, dst_b, w.A_log, w.dt_bias,
            recurrent_state, scratch_core, M);
    } else {
        detail::gdn_recurrent_step_kernel<<<grid, 128, 0, stream>>>(
            qkv_post, dst_a, dst_b, w.A_log, w.dt_bias,
            recurrent_state, scratch_core, M, !verify_readonly);
    }
    CHECK_CUDA(cudaGetLastError());

    // 4. 1-centered GatedRMSNorm (sigmoid gate on Qwen4!) -> out_proj
    launch_rmsnorm_gated(scratch_core, scratch_z, w.norm_w, scratch_core, M * 32, 128, eps, gate_is_sigmoid, stream);
    launch_gemm_fp8_b128(scratch_core, w.out_proj, out, M, stream, 1.0f, use_fp8_tc, fp8_scratch);
}

// Replay `n_accept` accepted tokens across ALL 30 GDN layers in two tiny batched launches!
inline void launch_gdn_commit_batch(
    const __nv_bfloat16* saved_pre_conv,  // [30, stride_m, 8192]
    const __nv_bfloat16* saved_post_conv, // [30, stride_m, 8192]
    const float* saved_a,                 // [30, stride_m, 32]
    const float* saved_b,                 // [30, stride_m, 32]
    __nv_bfloat16* const* conv_state_ptrs,
    const float* const* A_log_ptrs,
    const float* const* dt_bias_ptrs,
    float* const* state_ptrs,
    int num_lin_layers, int n_accept, int stride_m,
    cudaStream_t stream)
{
    if (n_accept <= 0) return;
    detail::gdn_conv_commit_batch_kernel<<<dim3(8192 / 256, num_lin_layers), 256, 0, stream>>>(
        saved_pre_conv, conv_state_ptrs, n_accept, stride_m, 8192);
    CHECK_CUDA(cudaGetLastError());
    detail::gdn_recurrent_commit_batch_kernel<<<dim3(4, 32, num_lin_layers), 128, 0, stream>>>(
        saved_post_conv, saved_a, saved_b, A_log_ptrs, dt_bias_ptrs, state_ptrs, n_accept, stride_m);
    CHECK_CUDA(cudaGetLastError());
}

} // namespace l4
