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
    float* save_b = nullptr)
{
    // 1. Projections (FP8 block-128 for qkv/z, BF16 for a/b -> write straight into save_a/save_b during verify!)
    float* dst_a = (verify_readonly && save_a) ? save_a : scratch_a;
    float* dst_b = (verify_readonly && save_b) ? save_b : scratch_b;
    launch_gemm_fp8_b128(x, w.in_proj_qkv, scratch_qkv, M, stream, 1.0f, use_fp8_tc);
    launch_gemm_fp8_b128(x, w.in_proj_z,   scratch_z,   M, stream, 1.0f, use_fp8_tc);
    launch_gemm_bf16_f32out(x, w.in_proj_a, dst_a, M, 32, 2048, stream);
    launch_gemm_bf16_f32out(x, w.in_proj_b, dst_b, M, 32, 2048, stream);

    // 2. Causal depthwise conv1d + SiLU (writes directly to save_post_conv during verify -> zero DtoD memcpy!)
    __nv_bfloat16* qkv_post = (verify_readonly && save_post_conv) ? save_post_conv : scratch_qkv;
    detail::gdn_causal_conv1d_silu_kernel<<<(8192 + 255) / 256, 256, 0, stream>>>(
        scratch_qkv, w.conv1d_w, conv_state,
        verify_readonly ? save_pre_conv : nullptr,
        (verify_readonly && save_post_conv) ? save_post_conv : nullptr,
        M, 8192, !verify_readonly);
    CHECK_CUDA(cudaGetLastError());

    // 3. Exact FP32 Gated Delta Rule recurrence (read-only during speculative verify!)
    dim3 grid(4, 32);
    detail::gdn_recurrent_step_kernel<<<grid, 128, 0, stream>>>(
        qkv_post, dst_a, dst_b, w.A_log, w.dt_bias,
        recurrent_state, scratch_core, M, !verify_readonly);
    CHECK_CUDA(cudaGetLastError());

    // 4. 1-centered GatedRMSNorm (sigmoid gate on Qwen4!) -> out_proj
    launch_rmsnorm_gated(scratch_core, scratch_z, w.norm_w, scratch_core, M * 32, 128, eps, gate_is_sigmoid, stream);
    launch_gemm_fp8_b128(scratch_core, w.out_proj, out, M, stream, 1.0f, use_fp8_tc);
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
