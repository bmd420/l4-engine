// csrc/kernels/ple_engram.cuh
// Exact Layer 1 PLE / Engram device projection, signed-sqrt gating, and dilated causal conv1d (k=4, d=3).
// Matches modeling_qwen4_moe.py Qwen4MoeTextPLELayer (lines 905-985).
#pragma once

#include "../core/cuda_utils.cuh"
#include "../core/qwen4_weights.hpp"
#include "gemm_bf16.cuh"
#include "rmsnorm.cuh"

namespace l4 {

namespace detail {

// Computes per-(token, stream) signed-sqrt dot gate and broadcasts value:
//   dot = sum_d(key_normed[m, c, d] * query_normed[m, c, d]) / sqrt(H)
//   gate = sqrt(max(|dot|, 1e-6)) * sign(dot)
//   gated_value[m, c, d] = sigmoid(gate) * value[m, d]
// Grid: [M * hc_count], Block: 256.
__global__ void ple_gate_value_kernel(
    const __nv_bfloat16* __restrict__ key_normed,   // [M, hc_count, H]
    const __nv_bfloat16* __restrict__ query_normed, // [M, hc_count, H]
    const __nv_bfloat16* __restrict__ value,        // [M, H]
    __nv_bfloat16* __restrict__ gated_value,        // [M, hc_count, H]
    int H, int hc_count)
{
    __shared__ float smem[32];
    const int mc = blockIdx.x;
    const int m = mc / hc_count;

    const __nv_bfloat16* k_row = key_normed + (size_t)mc * H;
    const __nv_bfloat16* q_row = query_normed + (size_t)mc * H;
    const __nv_bfloat16* v_row = value + (size_t)m * H;
    __nv_bfloat16* o_row = gated_value + (size_t)mc * H;

    float dot = 0.0f;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        dot += __bfloat162float(k_row[d]) * __bfloat162float(q_row[d]);
    }
    float total = block_reduce_sum(dot, smem);
    float g = total * rsqrtf((float)H);
    float sgn = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
    float g_ssqrt = sqrtf(fmaxf(fabsf(g), 1e-6f)) * sgn;
    float sig = sigmoid_f32(g_ssqrt);

    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        o_row[d] = __float2bfloat16(sig * __bfloat162float(v_row[d]));
    }
}

// Exact causal depthwise conv1d (kernel_size=4, dilation=3, silu) + residual add to hyper_state.
// conv_state layout: [9, C] BF16 (time-major so channel accesses are 100% coalesced across threads!).
// Updates conv_state in-place with the last 9 tokens of concat(old_state[0..8], x_normed[0..M-1]).
__global__ void ple_dilated_conv1d_add_kernel(
    __nv_bfloat16* __restrict__ hyper_state,          // [M, C] (added in-place)
    const __nv_bfloat16* __restrict__ gated_value,    // [M, C]
    const __nv_bfloat16* __restrict__ gated_normed,   // [M, C]
    const __nv_bfloat16* __restrict__ conv_w,         // [C, 4]
    __nv_bfloat16* __restrict__ conv_state,           // [9, C]
    __nv_bfloat16* __restrict__ save_gated_normed,    // optional [M, C] for spec commit
    int M, int C, bool write_state)
{
    constexpr int STATE_LEN = 9; // (4 - 1) * 3
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const float w0 = __bfloat162float(conv_w[(size_t)c * 4 + 0]); // lag 9
    const float w1 = __bfloat162float(conv_w[(size_t)c * 4 + 1]); // lag 6
    const float w2 = __bfloat162float(conv_w[(size_t)c * 4 + 2]); // lag 3
    const float w3 = __bfloat162float(conv_w[(size_t)c * 4 + 3]); // lag 0

    // Load the 9-element rolling state into registers
    float hist[STATE_LEN];
    #pragma unroll
    for (int s = 0; s < STATE_LEN; ++s) {
        hist[s] = __bfloat162float(conv_state[(size_t)s * C + c]);
    }

    auto get_val = [&](int idx) -> float {
        if (idx < STATE_LEN) return hist[idx];
        return __bfloat162float(gated_normed[(size_t)(idx - STATE_LEN) * C + c]);
    };

    for (int t = 0; t < M; ++t) {
        if (save_gated_normed) {
            save_gated_normed[(size_t)t * C + c] = gated_normed[(size_t)t * C + c];
        }
        float acc = w0 * get_val(t + 0) +
                    w1 * get_val(t + 3) +
                    w2 * get_val(t + 6) +
                    w3 * get_val(t + 9);
        float conv_out = silu_f32(acc);
        float gv = __bfloat162float(gated_value[(size_t)t * C + c]);
        float hs = __bfloat162float(hyper_state[(size_t)t * C + c]);
        hyper_state[(size_t)t * C + c] = __float2bfloat16(hs + gv + conv_out);
    }

    if (write_state) {
        for (int s = 0; s < STATE_LEN; ++s) {
            conv_state[(size_t)s * C + c] = __float2bfloat16(get_val(M + s));
        }
    }
}

__global__ void ple_conv_commit_kernel(
    const __nv_bfloat16* __restrict__ saved_gated_normed, // [stride_m, C]
    __nv_bfloat16* __restrict__ conv_state,               // [9, C]
    int n_accept, int C)
{
    constexpr int STATE_LEN = 9;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    __nv_bfloat16 hist[STATE_LEN];
    #pragma unroll
    for (int s = 0; s < STATE_LEN; ++s) hist[s] = conv_state[(size_t)s * C + c];
    for (int s = 0; s < STATE_LEN; ++s) {
        int idx = n_accept + s;
        conv_state[(size_t)s * C + c] = (idx < STATE_LEN)
            ? hist[idx]
            : saved_gated_normed[(size_t)(idx - STATE_LEN) * C + c];
    }
}

} // namespace detail

// Full Layer 1 PLE forward: hyper_state += PLE(hyper_state, ple_emb, conv_state)
inline void launch_ple_layer(
    __nv_bfloat16* hyper_state,     // [M, 8192] updated in-place
    const __nv_bfloat16* ple_emb,   // [M, 2048] gathered from host RAM
    const PLEDeviceWeights& ple,
    __nv_bfloat16* conv_state,      // [9, 8192]
    __nv_bfloat16* scratch_key,     // [M, 8192]
    __nv_bfloat16* scratch_query,   // [M, 8192]
    __nv_bfloat16* scratch_val,     // [M, 2048]
    __nv_bfloat16* scratch_gv,      // [M, 8192]
    __nv_bfloat16* scratch_gv_norm, // [M, 8192]
    int M, int H, int hc_count, float eps,
    cudaStream_t stream,
    bool verify_readonly = false,
    __nv_bfloat16* save_gv_norm = nullptr)
{
    const int C = hc_count * H; // 8192

    launch_gemm_bf16(ple_emb, ple.key_proj, scratch_key, M, C, H, stream);
    launch_rmsnorm_grouped(scratch_key, ple.norm_key, scratch_key, M, C, H, true, eps, stream);
    launch_gemm_bf16(ple_emb, ple.value_proj, scratch_val, M, H, H, stream);
    launch_rmsnorm_grouped(hyper_state, ple.norm_query, scratch_query, M, C, H, true, eps, stream);

    detail::ple_gate_value_kernel<<<M * hc_count, 256, 0, stream>>>(
        scratch_key, scratch_query, scratch_val, scratch_gv, H, hc_count);
    CHECK_CUDA(cudaGetLastError());

    launch_rmsnorm_grouped(scratch_gv, ple.norm_conv, scratch_gv_norm, M, C, H, true, eps, stream);
    detail::ple_dilated_conv1d_add_kernel<<<(C + 255) / 256, 256, 0, stream>>>(
        hyper_state, scratch_gv, scratch_gv_norm, ple.conv1d_w, conv_state,
        verify_readonly ? save_gv_norm : nullptr, M, C, !verify_readonly);
    CHECK_CUDA(cudaGetLastError());
}

inline void launch_ple_conv_commit(
    const __nv_bfloat16* saved_gv_norm,
    __nv_bfloat16* conv_state,
    int n_accept, int C,
    cudaStream_t stream)
{
    if (n_accept <= 0) return;
    detail::ple_conv_commit_kernel<<<(C + 255) / 256, 256, 0, stream>>>(saved_gv_norm, conv_state, n_accept, C);
    CHECK_CUDA(cudaGetLastError());
}

} // namespace l4
