// csrc/kernels/gdn_linear_attn.cuh
// Exact Qwen4-35B-A3B Gated DeltaNet (linear_attention):
//   - Causal depthwise conv1d (k=4, d=1, SiLU) with [3, 8192] time-major rolling state
//   - Register-resident FP32 Gated Delta Rule across 32 value heads x (128x128) state:
//     * Loads 2 MiB FP32 state ONCE per layer (both M=1 decode and M=512 prefill!)
//     * Exact FP32 L2 Q/K normalization, 1/sqrt(128) query scaling, GVA repeat_interleave(2)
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
__global__ void gdn_causal_conv1d_silu_kernel(
    __nv_bfloat16* __restrict__ x,          // [M, C] (overwritten with SiLU(conv(x)))
    const __nv_bfloat16* __restrict__ w,    // [C, 4]
    __nv_bfloat16* __restrict__ conv_state, // [3, C]
    int M, int C)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const float w0 = __bfloat162float(w[(size_t)c * 4 + 0]); // lag 3
    const float w1 = __bfloat162float(w[(size_t)c * 4 + 1]); // lag 2
    const float w2 = __bfloat162float(w[(size_t)c * 4 + 2]); // lag 1
    const float w3 = __bfloat162float(w[(size_t)c * 4 + 3]); // lag 0

    float h0 = __bfloat162float(conv_state[(size_t)0 * C + c]);
    float h1 = __bfloat162float(conv_state[(size_t)1 * C + c]);
    float h2 = __bfloat162float(conv_state[(size_t)2 * C + c]);

    for (int t = 0; t < M; ++t) {
        float cur = __bfloat162float(x[(size_t)t * C + c]);
        float y = w0 * h0 + w1 * h1 + w2 * h2 + w3 * cur;
        x[(size_t)t * C + c] = __float2bfloat16(silu_f32(y));
        h0 = h1;
        h1 = h2;
        h2 = cur;
    }

    conv_state[(size_t)0 * C + c] = __float2bfloat16(h0);
    conv_state[(size_t)1 * C + c] = __float2bfloat16(h1);
    conv_state[(size_t)2 * C + c] = __float2bfloat16(h2);
}

// Register-resident FP32 Gated Delta Rule kernel!
// Layout of mixed_qkv: [M, key_dim(2048) + key_dim(2048) + value_dim(4096)]
//   Q: offset 0,    16 heads x 128
//   K: offset 2048, 16 heads x 128
//   V: offset 4096, 32 heads x 128
// Layout of recurrent_state: [32, 128_k, 128_v] FP32 (contiguous along v for 128B coalescing!)
// Grid: (4 v-tiles, 32 v-heads) = 128 CTAs; Block: 128 threads (4 warps).
//   - Each lane (0..31) owns 1 contiguous v-column: v = v_tile * 32 + lane_id.
//   - Each warp (0..3) owns 32 k-rows: k = warp_id * 32 .. warp_id * 32 + 31 (32 float regs/thread!).
//   - State is loaded ONCE from VRAM, stepped through all M tokens in registers, and stored ONCE!
__global__ void gdn_recurrent_step_kernel(
    const __nv_bfloat16* __restrict__ mixed_qkv, // [M, 8192]
    const float* __restrict__ a_proj,            // [M, 32]
    const float* __restrict__ b_proj,            // [M, 32]
    const float* __restrict__ A_log,             // [32]
    const float* __restrict__ dt_bias,           // [32]
    float* __restrict__ state,                   // [32, 128, 128] FP32
    __nv_bfloat16* __restrict__ core_out,        // [M, 32 * 128]
    int M)
{
    constexpr int K_DIM = 128;
    constexpr int V_DIM = 128;
    constexpr int QKV_STRIDE = 8192;
    constexpr int K_PER_WARP = 32;

    const int v_tile = blockIdx.x;  // 0..3
    const int vh = blockIdx.y;      // 0..31
    const int kh = vh >> 1;         // repeat_interleave(2): 0..15
    const int warp_id = threadIdx.x >> 5; // 0..3
    const int lane_id = threadIdx.x & 31; // 0..31
    const int v_col = v_tile * 32 + lane_id;
    const int k_base = warp_id * K_PER_WARP;

    __shared__ float s_q[K_DIM];
    __shared__ float s_k[K_DIM];
    __shared__ float s_red_kv[4][32];  // 4-warp partial reductions for kv_mem
    __shared__ float s_red_out[4][32]; // separate buffer avoids race with kv_mem reads
    __shared__ float s_norm_red[4];

    const float neg_exp_A = -expf(A_log[vh]);
    const float bias_vh = dt_bias[vh];
    float* S_head = state + (size_t)vh * K_DIM * V_DIM;

    // 1. Load this thread's 32 state rows [k_base..k_base+31, v_col] into registers (coalesced!)
    float s_reg[K_PER_WARP];
    #pragma unroll
    for (int i = 0; i < K_PER_WARP; ++i) {
        s_reg[i] = S_head[(size_t)(k_base + i) * V_DIM + v_col];
    }

    const float q_scale = rsqrtf((float)K_DIM);

    // 2. Step across all M tokens with ZERO VRAM state traffic!
    for (int t = 0; t < M; ++t) {
        const __nv_bfloat16* tok_qkv = mixed_qkv + (size_t)t * QKV_STRIDE;

        // Cooperative load + FP32 L2-norm of Q[kh] and K[kh] (128 threads = 1 elem/thread!)
        float qv = __bfloat162float(tok_qkv[kh * K_DIM + threadIdx.x]);
        float kv = __bfloat162float(tok_qkv[2048 + kh * K_DIM + threadIdx.x]);

        float q_sq = warp_reduce_sum(qv * qv);
        float k_sq = warp_reduce_sum(kv * kv);
        if (lane_id == 0) s_norm_red[warp_id] = q_sq;
        __syncthreads();
        float q_tot = s_norm_red[0] + s_norm_red[1] + s_norm_red[2] + s_norm_red[3];
        __syncthreads();
        if (lane_id == 0) s_norm_red[warp_id] = k_sq;
        __syncthreads();
        float k_tot = s_norm_red[0] + s_norm_red[1] + s_norm_red[2] + s_norm_red[3];

        s_q[threadIdx.x] = qv * rsqrtf(q_tot + 1e-6f) * q_scale;
        s_k[threadIdx.x] = kv * rsqrtf(k_tot + 1e-6f);
        __syncthreads();

        // Decay & learning rate (beta) in FP32
        float x_sp = a_proj[(size_t)t * 32 + vh] + bias_vh;
        float sp = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp));
        float decay = expf(neg_exp_A * sp);
        float beta = sigmoid_f32(b_proj[(size_t)t * 32 + vh]);

        // Step A: decay state and compute partial kv_mem = sum_k (S[k, v] * k[k])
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

        // Step B: rank-1 delta update + partial attention output = sum_k (S[k, v] * q[k])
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
        __syncthreads();
    }

    // 3. Store updated state back to VRAM ONCE (coalesced!)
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
    cudaStream_t stream)
{
    // 1. Projections (FP8 block-128 for qkv/z, BF16 for a/b)
    launch_gemm_fp8_b128(x, w.in_proj_qkv, scratch_qkv, M, stream);
    launch_gemm_fp8_b128(x, w.in_proj_z,   scratch_z,   M, stream);
    launch_gemm_bf16_f32out(x, w.in_proj_a, scratch_a, M, 32, 2048, stream);
    launch_gemm_bf16_f32out(x, w.in_proj_b, scratch_b, M, 32, 2048, stream);

    // 2. Causal depthwise conv1d + SiLU
    detail::gdn_causal_conv1d_silu_kernel<<<(8192 + 255) / 256, 256, 0, stream>>>(
        scratch_qkv, w.conv1d_w, conv_state, M, 8192);
    CHECK_CUDA(cudaGetLastError());

    // 3. Exact FP32 Gated Delta Rule recurrence (register-resident across M tokens!)
    dim3 grid(4, 32);
    detail::gdn_recurrent_step_kernel<<<grid, 128, 0, stream>>>(
        scratch_qkv, scratch_a, scratch_b, w.A_log, w.dt_bias,
        recurrent_state, scratch_core, M);
    CHECK_CUDA(cudaGetLastError());

    // 4. 1-centered GatedRMSNorm (sigmoid gate on Qwen4!) -> out_proj
    launch_rmsnorm_gated(scratch_core, scratch_z, w.norm_w, scratch_core, M * 32, 128, eps, gate_is_sigmoid, stream);
    launch_gemm_fp8_b128(scratch_core, w.out_proj, out, M, stream);
}

} // namespace l4
