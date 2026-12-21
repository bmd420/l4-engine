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

// Tensor Core Chunkwise Parallel (C=32, WY-representation with decay) Gated Delta Rule Prefill Kernel!
//   - Uses sm_89 mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 (120 TFLOPS BF16->FP32!) for ALL 6 matmuls:
//       K@K^T, Q@K^T, W_tilde@S^T, Q@S^T, A_qk@U, and U_T@K_dec_T^T!
//   - Exact FP32 forward substitution in SMEM (0 B local-memory register spills!).
//   - Exact 2-term BF16 split (S_hi + S_lo) on register-resident FP32 state S (~16-bit mantissa precision!).
//   - Static SMEM: 48,384 B (47.25 KiB <= 48 KiB default limit -> 2 CTAs/SM on L4!).
//   - Grid: dim3(4, 32) = 128 CTAs (2.2 waves on 58 SMs), Block: 128 threads (4 warps).
__device__ __forceinline__ void mma_bf16_m16n8k16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__global__ void gdn_chunk32_tc_prefill_kernel(
    const __nv_bfloat16* __restrict__ mixed_qkv, // [M, 8192]
    const float* __restrict__ a_proj,            // [M, 32]
    const float* __restrict__ b_proj,            // [M, 32]
    const float* __restrict__ A_log,             // [32]
    const float* __restrict__ dt_bias,           // [32]
    float* __restrict__ state,                   // [32, 128, 128] FP32
    __nv_bfloat16* __restrict__ core_out,        // [M, 32 * 128]
    int M)
{
    constexpr int C = 32;
    constexpr int K_DIM = 128;
    constexpr int V_DIM = 128;
    constexpr int V_TILE = 32;
    constexpr int QKV_STRIDE = 8192;
    constexpr int STR_K = K_DIM + 8;  // 136 BF16 = 272 B (16B aligned)
    constexpr int STR_C = C + 4;      //  36 elems (144 B F32 / 72 B BF16)
    constexpr int STR_KT = C + 2;     //  34 BF16 =  68 B (4B aligned, 128*34*2 = 8704 B == sizeof(s_q)!)

    // Total static SMEM = 4*8704 + 2304 + 4096 + 4608 + 2304 + 256 = 48,384 B (47.25 KiB <= 48 KiB!)
    __shared__ alignas(16) __nv_bfloat16 s_q[C * STR_K];         //  8,704 B (reused as s_Kdec_T[128*34] in Step 7)
    __shared__ alignas(16) __nv_bfloat16 s_k[C * STR_K];         //  8,704 B
    __shared__ alignas(16) __nv_bfloat16 s_w[C * STR_K];         //  8,704 B
    __shared__ alignas(16) __nv_bfloat16 s_S_bf[V_TILE * STR_K]; //  8,704 B (reused as FP32 w_f32[32*64] in Step 3!)
    __shared__ alignas(16) __nv_bfloat16 s_u_bf[V_TILE * STR_C]; //  2,304 B (U_T[v][t] in BF16 for Steps 6 & 7!)
    __shared__ alignas(16) float         s_u_f32[C * V_TILE];    //  4,096 B (FP32 U_0[t][v] during forward sub)
    __shared__ alignas(16) float         s_M[C * STR_C];         //  4,608 B (lower-tri M[t][s] in Steps 2-3)
    __shared__ alignas(16) __nv_bfloat16 s_A_bf[C * STR_C];      //  2,304 B (lower-tri BF16 A_qk[t][s] in Step 4/6)
    __shared__ float s_g[C];                                     //    128 B
    __shared__ float s_beta[C];                                  //    128 B

    const int v_tile = blockIdx.x;
    const int vh = blockIdx.y;
    const int kh = vh >> 1;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int g = lane_id >> 2; // 0..7
    const int t_lane = lane_id & 3; // 0..3

    // Layout 1 (2x2 warps for [32, 32] matmuls): mw in {0, 16}, nw in {0, 16}
    const int mw = (warp_id >> 1) * 16;
    const int nw = (warp_id & 1) * 16;
    // Layout 2 (2x2 warps for S_T [32 (v), 128 (k)]): sw_v in {0, 16}, sw_k in {0, 64}
    const int sw_v = (warp_id >> 1) * 16;
    const int sw_k = (warp_id & 1) * 64;
    const int v_reg0 = sw_v + g;
    const int v_reg1 = v_reg0 + 8;

    const float neg_exp_A = -expf(A_log[vh]);
    const float bias_vh = dt_bias[vh];
    const float q_scale = rsqrtf((float)K_DIM);
    float* S_head = state + (size_t)vh * K_DIM * V_DIM;

    // Load S_T[32 (v), 128 (k)] directly into mma.sync.m16n8k16 accumulator register layout (0 B spills!).
    float s_reg[8][4];
    #pragma unroll
    for (int nj = 0; nj < 8; ++nj) {
        int k0 = sw_k + nj * 8 + t_lane * 2;
        int k1 = k0 + 1;
        s_reg[nj][0] = S_head[(size_t)k0 * V_DIM + v_tile * V_TILE + v_reg0];
        s_reg[nj][1] = S_head[(size_t)k1 * V_DIM + v_tile * V_TILE + v_reg0];
        s_reg[nj][2] = S_head[(size_t)k0 * V_DIM + v_tile * V_TILE + v_reg1];
        s_reg[nj][3] = S_head[(size_t)k1 * V_DIM + v_tile * V_TILE + v_reg1];
    }

    for (int t0 = 0; t0 < M; t0 += C) {
        const int clen = (t0 + C <= M) ? C : (M - t0);

        // --- 1. Load & L2-normalize Q, K; load beta*V -> s_u_f32; compute cumulative log-decay s_g ---
        for (int t = warp_id; t < C; t += 4) {
            if (t < clen) {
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
                __nv_bfloat162 q20 = __floats2bfloat162_rn(qv[0] * q_inv, qv[1] * q_inv);
                __nv_bfloat162 q21 = __floats2bfloat162_rn(qv[2] * q_inv, qv[3] * q_inv);
                __nv_bfloat162 k20 = __floats2bfloat162_rn(kv[0] * k_inv, kv[1] * k_inv);
                __nv_bfloat162 k21 = __floats2bfloat162_rn(kv[2] * k_inv, kv[3] * k_inv);
                *reinterpret_cast<uint2*>(s_q + t * STR_K + lane_id * 4) =
                    make_uint2(*reinterpret_cast<const uint32_t*>(&q20), *reinterpret_cast<const uint32_t*>(&q21));
                *reinterpret_cast<uint2*>(s_k + t * STR_K + lane_id * 4) =
                    make_uint2(*reinterpret_cast<const uint32_t*>(&k20), *reinterpret_cast<const uint32_t*>(&k21));
                float bv = sigmoid_f32(b_proj[(size_t)(t0 + t) * 32 + vh]);
                if (lane_id == 0) s_beta[t] = bv;
                s_u_f32[t * V_TILE + lane_id] = bv * __bfloat162float(tok_qkv[4096 + vh * V_DIM + v_tile * V_TILE + lane_id]);
            } else {
                *reinterpret_cast<uint2*>(s_q + t * STR_K + lane_id * 4) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(s_k + t * STR_K + lane_id * 4) = make_uint2(0u, 0u);
                if (lane_id == 0) s_beta[t] = 0.0f;
                s_u_f32[t * V_TILE + lane_id] = 0.0f;
            }
        }
        if (tid == 0) {
            float g_acc = 0.0f;
            for (int t = 0; t < C; ++t) {
                if (t < clen) {
                    float x_sp = a_proj[(size_t)(t0 + t) * 32 + vh] + bias_vh;
                    float sp = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp));
                    g_acc += neg_exp_A * sp;
                }
                s_g[t] = g_acc;
            }
        }
        __syncthreads();

        // --- 2. TC K @ K^T -> strictly lower-triangular s_M[r][c] = beta[r] * exp(g[r] - g[c]) * (k_r . k_c) ---
        {
            float m_acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
            #pragma unroll
            for (int ko = 0; ko < K_DIM; ko += 16) {
                const int r0 = mw + g;
                const int r1 = r0 + 8;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_k + r0 * STR_K + ko + t_lane * 2);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_k + r1 * STR_K + ko + t_lane * 2);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(s_k + r0 * STR_K + ko + t_lane * 2 + 8);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(s_k + r1 * STR_K + ko + t_lane * 2 + 8);
                #pragma unroll
                for (int nj = 0; nj < 2; ++nj) {
                    int nr = nw + nj * 8 + g;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_k + nr * STR_K + ko + t_lane * 2);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_k + nr * STR_K + ko + t_lane * 2 + 8);
                    mma_bf16_m16n8k16_f32(m_acc[nj][0], m_acc[nj][1], m_acc[nj][2], m_acc[nj][3],
                                          a0, a1, a2, a3, b0, b1);
                }
            }
            const int r0 = mw + g;
            const int r1 = r0 + 8;
            const float br0 = s_beta[r0], br1 = s_beta[r1];
            const float gr0 = s_g[r0],    gr1 = s_g[r1];
            #pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                int c0 = nw + nj * 8 + t_lane * 2;
                int c1 = c0 + 1;
                s_M[r0 * STR_C + c0] = (r0 < clen && c0 < r0) ? (br0 * expf(gr0 - s_g[c0]) * m_acc[nj][0]) : 0.0f;
                s_M[r0 * STR_C + c1] = (r0 < clen && c1 < r0) ? (br0 * expf(gr0 - s_g[c1]) * m_acc[nj][1]) : 0.0f;
                s_M[r1 * STR_C + c0] = (r1 < clen && c0 < r1) ? (br1 * expf(gr1 - s_g[c0]) * m_acc[nj][2]) : 0.0f;
                s_M[r1 * STR_C + c1] = (r1 < clen && c1 < r1) ? (br1 * expf(gr1 - s_g[c1]) * m_acc[nj][3]) : 0.0f;
            }
        }
        __syncthreads();

        // --- 3. Exact FP32 forward substitution in SMEM (0 B register spills!) ---
        // Reuses s_S_bf (8,704 B) as float s_wf[32 * 64] (8,192 B) for 2 passes over W_tilde cols!
        {
            float* s_wf = reinterpret_cast<float*>(s_S_bf);
            if (tid < 64) {
                for (int t = 0; t < clen; ++t) {
                    float v = s_beta[t] * expf(s_g[t]) * __bfloat162float(s_k[t * STR_K + tid]);
                    const float* mrow = s_M + t * STR_C;
                    for (int s = 0; s < t; ++s) v = fmaf(-mrow[s], s_wf[s * 64 + tid], v);
                    s_wf[t * 64 + tid] = v;
                    s_w[t * STR_K + tid] = __float2bfloat16(v);
                }
            } else if (tid < 96) {
                int vc = tid - 64;
                for (int t = 0; t < clen; ++t) {
                    float v = s_u_f32[t * V_TILE + vc];
                    const float* mrow = s_M + t * STR_C;
                    for (int s = 0; s < t; ++s) v = fmaf(-mrow[s], s_u_f32[s * V_TILE + vc], v);
                    s_u_f32[t * V_TILE + vc] = v;
                }
            }
            __syncthreads();

            if (tid < 64) {
                int kc = tid + 64;
                for (int t = 0; t < clen; ++t) {
                    float v = s_beta[t] * expf(s_g[t]) * __bfloat162float(s_k[t * STR_K + kc]);
                    const float* mrow = s_M + t * STR_C;
                    for (int s = 0; s < t; ++s) v = fmaf(-mrow[s], s_wf[s * 64 + tid], v);
                    s_wf[t * 64 + tid] = v;
                    s_w[t * STR_K + kc] = __float2bfloat16(v);
                }
            }
            if (clen < C) {
                for (int t = clen; t < C; ++t) s_w[t * STR_K + tid] = __float2bfloat16(0.0f);
            }
        }
        __syncthreads();

        // --- 4. TC Q @ K^T -> lower-triangular BF16 s_A_bf[r][c] = exp(g[r] - g[c]) * (q_r . k_c) ---
        {
            float qk_acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
            #pragma unroll
            for (int ko = 0; ko < K_DIM; ko += 16) {
                const int r0 = mw + g;
                const int r1 = r0 + 8;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_q + r0 * STR_K + ko + t_lane * 2);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_q + r1 * STR_K + ko + t_lane * 2);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(s_q + r0 * STR_K + ko + t_lane * 2 + 8);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(s_q + r1 * STR_K + ko + t_lane * 2 + 8);
                #pragma unroll
                for (int nj = 0; nj < 2; ++nj) {
                    int nr = nw + nj * 8 + g;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_k + nr * STR_K + ko + t_lane * 2);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_k + nr * STR_K + ko + t_lane * 2 + 8);
                    mma_bf16_m16n8k16_f32(qk_acc[nj][0], qk_acc[nj][1], qk_acc[nj][2], qk_acc[nj][3],
                                          a0, a1, a2, a3, b0, b1);
                }
            }
            const int r0 = mw + g;
            const int r1 = r0 + 8;
            const float gr0 = s_g[r0], gr1 = s_g[r1];
            #pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                int c0 = nw + nj * 8 + t_lane * 2;
                int c1 = c0 + 1;
                float v00 = (r0 < clen && c0 <= r0) ? (expf(gr0 - s_g[c0]) * qk_acc[nj][0]) : 0.0f;
                float v01 = (r0 < clen && c1 <= r0) ? (expf(gr0 - s_g[c1]) * qk_acc[nj][1]) : 0.0f;
                float v10 = (r1 < clen && c0 <= r1) ? (expf(gr1 - s_g[c0]) * qk_acc[nj][2]) : 0.0f;
                float v11 = (r1 < clen && c1 <= r1) ? (expf(gr1 - s_g[c1]) * qk_acc[nj][3]) : 0.0f;
                s_A_bf[r0 * STR_C + c0] = __float2bfloat16(v00);
                s_A_bf[r0 * STR_C + c1] = __float2bfloat16(v01);
                s_A_bf[r1 * STR_C + c0] = __float2bfloat16(v10);
                s_A_bf[r1 * STR_C + c1] = __float2bfloat16(v11);
            }
        }

        // --- 5. TC W_tilde @ S^T and Q @ S^T via 2-term BF16 split (S_hi + S_lo) for ~16-bit mantissa precision! ---
        float ws_acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
        float qs_acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            #pragma unroll
            for (int nj = 0; nj < 8; ++nj) {
                int k0 = sw_k + nj * 8 + t_lane * 2;
                __nv_bfloat16 h00 = __float2bfloat16(s_reg[nj][0]);
                __nv_bfloat16 h01 = __float2bfloat16(s_reg[nj][1]);
                __nv_bfloat16 h10 = __float2bfloat16(s_reg[nj][2]);
                __nv_bfloat16 h11 = __float2bfloat16(s_reg[nj][3]);
                if (pass == 1) {
                    h00 = __float2bfloat16(s_reg[nj][0] - __bfloat162float(h00));
                    h01 = __float2bfloat16(s_reg[nj][1] - __bfloat162float(h01));
                    h10 = __float2bfloat16(s_reg[nj][2] - __bfloat162float(h10));
                    h11 = __float2bfloat16(s_reg[nj][3] - __bfloat162float(h11));
                }
                *reinterpret_cast<__nv_bfloat162*>(s_S_bf + v_reg0 * STR_K + k0) =
                    __halves2bfloat162(h00, h01);
                *reinterpret_cast<__nv_bfloat162*>(s_S_bf + v_reg1 * STR_K + k0) =
                    __halves2bfloat162(h10, h11);
            }
            __syncthreads();

            #pragma unroll
            for (int ko = 0; ko < K_DIM; ko += 16) {
                const int r0 = mw + g;
                const int r1 = r0 + 8;
                uint32_t aw0 = *reinterpret_cast<const uint32_t*>(s_w + r0 * STR_K + ko + t_lane * 2);
                uint32_t aw1 = *reinterpret_cast<const uint32_t*>(s_w + r1 * STR_K + ko + t_lane * 2);
                uint32_t aw2 = *reinterpret_cast<const uint32_t*>(s_w + r0 * STR_K + ko + t_lane * 2 + 8);
                uint32_t aw3 = *reinterpret_cast<const uint32_t*>(s_w + r1 * STR_K + ko + t_lane * 2 + 8);
                uint32_t aq0 = *reinterpret_cast<const uint32_t*>(s_q + r0 * STR_K + ko + t_lane * 2);
                uint32_t aq1 = *reinterpret_cast<const uint32_t*>(s_q + r1 * STR_K + ko + t_lane * 2);
                uint32_t aq2 = *reinterpret_cast<const uint32_t*>(s_q + r0 * STR_K + ko + t_lane * 2 + 8);
                uint32_t aq3 = *reinterpret_cast<const uint32_t*>(s_q + r1 * STR_K + ko + t_lane * 2 + 8);
                #pragma unroll
                for (int nj = 0; nj < 2; ++nj) {
                    int vr = nw + nj * 8 + g;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_S_bf + vr * STR_K + ko + t_lane * 2);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_S_bf + vr * STR_K + ko + t_lane * 2 + 8);
                    mma_bf16_m16n8k16_f32(ws_acc[nj][0], ws_acc[nj][1], ws_acc[nj][2], ws_acc[nj][3],
                                          aw0, aw1, aw2, aw3, b0, b1);
                    mma_bf16_m16n8k16_f32(qs_acc[nj][0], qs_acc[nj][1], qs_acc[nj][2], qs_acc[nj][3],
                                          aq0, aq1, aq2, aq3, b0, b1);
                }
            }
            __syncthreads();
        }

        // Finalize U = U_0 - W_tilde @ S -> store transposed U_T[v][t] into s_u_bf (shared by Steps 6 & 7!)
        {
            const int r0 = mw + g;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                int c0 = nw + nj * 8 + t_lane * 2;
                int c1 = c0 + 1;
                float u00 = (r0 < clen) ? (s_u_f32[r0 * V_TILE + c0] - ws_acc[nj][0]) : 0.0f;
                float u01 = (r0 < clen) ? (s_u_f32[r0 * V_TILE + c1] - ws_acc[nj][1]) : 0.0f;
                float u10 = (r1 < clen) ? (s_u_f32[r1 * V_TILE + c0] - ws_acc[nj][2]) : 0.0f;
                float u11 = (r1 < clen) ? (s_u_f32[r1 * V_TILE + c1] - ws_acc[nj][3]) : 0.0f;
                s_u_bf[c0 * STR_C + r0] = __float2bfloat16(u00);
                s_u_bf[c1 * STR_C + r0] = __float2bfloat16(u01);
                s_u_bf[c0 * STR_C + r1] = __float2bfloat16(u10);
                s_u_bf[c1 * STR_C + r1] = __float2bfloat16(u11);
            }
        }
        __syncthreads();

        // --- 6. TC O = exp(g) * (Q @ S) + A_qk @ U -> write core_out ---
        {
            const int r0 = mw + g;
            const int r1 = r0 + 8;
            const float eg0 = expf(s_g[r0]);
            const float eg1 = expf(s_g[r1]);
            float o_acc[2][4];
            #pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                o_acc[nj][0] = qs_acc[nj][0] * eg0;
                o_acc[nj][1] = qs_acc[nj][1] * eg0;
                o_acc[nj][2] = qs_acc[nj][2] * eg1;
                o_acc[nj][3] = qs_acc[nj][3] * eg1;
            }
            #pragma unroll
            for (int ko = 0; ko < C; ko += 16) {
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_A_bf + r0 * STR_C + ko + t_lane * 2);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_A_bf + r1 * STR_C + ko + t_lane * 2);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(s_A_bf + r0 * STR_C + ko + t_lane * 2 + 8);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(s_A_bf + r1 * STR_C + ko + t_lane * 2 + 8);
                #pragma unroll
                for (int nj = 0; nj < 2; ++nj) {
                    int vr = nw + nj * 8 + g;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_u_bf + vr * STR_C + ko + t_lane * 2);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_u_bf + vr * STR_C + ko + t_lane * 2 + 8);
                    mma_bf16_m16n8k16_f32(o_acc[nj][0], o_acc[nj][1], o_acc[nj][2], o_acc[nj][3],
                                          a0, a1, a2, a3, b0, b1);
                }
            }
            #pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                int vc0 = v_tile * V_TILE + nw + nj * 8 + t_lane * 2;
                int vc1 = vc0 + 1;
                if (r0 < clen) {
                    size_t off0 = (size_t)(t0 + r0) * 4096 + vh * V_DIM;
                    core_out[off0 + vc0] = __float2bfloat16(o_acc[nj][0]);
                    core_out[off0 + vc1] = __float2bfloat16(o_acc[nj][1]);
                }
                if (r1 < clen) {
                    size_t off1 = (size_t)(t0 + r1) * 4096 + vh * V_DIM;
                    core_out[off1 + vc0] = __float2bfloat16(o_acc[nj][2]);
                    core_out[off1 + vc1] = __float2bfloat16(o_acc[nj][3]);
                }
            }
        }

        // --- 7. Update register-resident S_T in-place via TC: S_T = exp(g_last)*S_T + U_T @ K_dec_T^T ---
        const float g_last = s_g[clen - 1];
        const float decay_chunk = expf(g_last);
        __syncthreads(); // Ensure Step 6 finished reading s_g!
        if (tid < 32) {
            s_g[tid] = (tid < clen) ? expf(g_last - s_g[tid]) : 0.0f;
        }
        __syncthreads();

        // Reuse dead s_q (8,704 B) as s_Kdec_T[K_DIM=128][STR_KT=34] (exact 8,704 B!)
        __nv_bfloat16* s_Kdec_T = s_q;
        for (int t = 0; t < C; ++t) {
            float kv = (t < clen) ? (__bfloat162float(s_k[t * STR_K + tid]) * s_g[t]) : 0.0f;
            s_Kdec_T[tid * STR_KT + t] = __float2bfloat16(kv);
        }
        __syncthreads();

        #pragma unroll
        for (int nj = 0; nj < 8; ++nj) {
            s_reg[nj][0] *= decay_chunk;
            s_reg[nj][1] *= decay_chunk;
            s_reg[nj][2] *= decay_chunk;
            s_reg[nj][3] *= decay_chunk;
        }
        #pragma unroll
        for (int ko = 0; ko < C; ko += 16) {
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_u_bf + v_reg0 * STR_C + ko + t_lane * 2);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_u_bf + v_reg1 * STR_C + ko + t_lane * 2);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(s_u_bf + v_reg0 * STR_C + ko + t_lane * 2 + 8);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(s_u_bf + v_reg1 * STR_C + ko + t_lane * 2 + 8);
            #pragma unroll
            for (int nj = 0; nj < 8; ++nj) {
                int kr = sw_k + nj * 8 + g;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_Kdec_T + kr * STR_KT + ko + t_lane * 2);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_Kdec_T + kr * STR_KT + ko + t_lane * 2 + 8);
                mma_bf16_m16n8k16_f32(s_reg[nj][0], s_reg[nj][1], s_reg[nj][2], s_reg[nj][3],
                                      a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    // Write final FP32 state S_head[k, v]
    #pragma unroll
    for (int nj = 0; nj < 8; ++nj) {
        int k0 = sw_k + nj * 8 + t_lane * 2;
        int k1 = k0 + 1;
        S_head[(size_t)k0 * V_DIM + v_tile * V_TILE + v_reg0] = s_reg[nj][0];
        S_head[(size_t)k1 * V_DIM + v_tile * V_TILE + v_reg0] = s_reg[nj][1];
        S_head[(size_t)k0 * V_DIM + v_tile * V_TILE + v_reg1] = s_reg[nj][2];
        S_head[(size_t)k1 * V_DIM + v_tile * V_TILE + v_reg1] = s_reg[nj][3];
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
    __nv_bfloat16* scratch_qkv_post = nullptr,
    cudaStream_t side_stream = nullptr,
    cudaEvent_t ev_fork = nullptr,
    cudaEvent_t ev_join = nullptr,
    bool use_gdn_tc = true)
{
    // 1. Projections (FP8 block-128 for qkv/z, BF16 for a/b -> optional fork-join onto side_stream for M <= 8!)
    float* dst_a = (verify_readonly && save_a) ? save_a : scratch_a;
    float* dst_b = (verify_readonly && save_b) ? save_b : scratch_b;
    const bool do_fork = (M <= 8 && side_stream != nullptr && ev_fork != nullptr && ev_join != nullptr);
    if (do_fork) {
        CHECK_CUDA(cudaEventRecord(ev_fork, stream));
        CHECK_CUDA(cudaStreamWaitEvent(side_stream, ev_fork, 0));
        launch_gemm_bf16_f32out(x, w.in_proj_a, dst_a, M, 32, 2048, side_stream);
        launch_gemm_bf16_f32out(x, w.in_proj_b, dst_b, M, 32, 2048, side_stream);
        CHECK_CUDA(cudaEventRecord(ev_join, side_stream));
    }
    launch_gemm_fp8_b128(x, w.in_proj_qkv, scratch_qkv, M, stream, 1.0f, use_fp8_tc, fp8_scratch);
    launch_gemm_fp8_b128(x, w.in_proj_z,   scratch_z,   M, stream, 1.0f, use_fp8_tc, fp8_scratch);
    if (!do_fork) {
        launch_gemm_bf16_f32out(x, w.in_proj_a, dst_a, M, 32, 2048, stream);
        launch_gemm_bf16_f32out(x, w.in_proj_b, dst_b, M, 32, 2048, stream);
    }

    // 2. Causal depthwise conv1d + SiLU (overlaps with side_stream in_proj_a/b when do_fork is active!)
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

    if (do_fork) {
        CHECK_CUDA(cudaStreamWaitEvent(stream, ev_join, 0));
    }

    // 3. Exact Gated Delta Rule: BF16 TC chunk-32 WY for prefill (M >= 64), sequential FP32 otherwise.
    dim3 grid(4, 32);
    if (M >= 64 && !verify_readonly && scratch_core != nullptr && use_gdn_tc) {
        detail::gdn_chunk32_tc_prefill_kernel<<<grid, 128, 0, stream>>>(
            qkv_post, dst_a, dst_b, w.A_log, w.dt_bias, recurrent_state, scratch_core, M);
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
