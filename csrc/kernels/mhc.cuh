// csrc/kernels/mhc.cuh
// Exact Qwen4-35B-A3B 4-stream Gated Residual (Hyper-Connections): Qwen4MoeTextGatedResidual.
// Matches modeling_qwen4_moe.py lines 1511-1539, 1584-1591, 1682.
#pragma once

#include "../core/cuda_utils.cuh"
#include "../core/qwen4_weights.hpp"
#include "gemm_bf16.cuh"
#include "gemm_fp8_b128.cuh"
#include "rmsnorm.cuh"

namespace l4 {

namespace detail {

// Expand single-stream [M, H] embed_tokens into 4-stream [M, 4*H] = [x, x, x, x]
__global__ void expand_4stream_bf16_kernel(
    const __nv_bfloat16* __restrict__ in,
    __nv_bfloat16* __restrict__ out,
    int M, int H, int hc_count)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * hc_count * H;
    if (idx >= total) return;
    int m = idx / (hc_count * H);
    int d = idx % H;
    out[idx] = in[(size_t)m * H + d];
}

__global__ void silu_inplace_bf16_kernel(__nv_bfloat16* __restrict__ x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] = __float2bfloat16(silu_f32(__bfloat162float(x[i])));
    }
}

// Compute mixed_input[m, d] = mean_{c=0..hc_count-1}(sigmoid(up[m, c, d]) * normed[m, c, d])
__global__ void hc_mix_mean_bf16_kernel(
    const __nv_bfloat16* __restrict__ up_logits, // [M, hc_count * H]
    const __nv_bfloat16* __restrict__ normed,    // [M, hc_count * H]
    __nv_bfloat16* __restrict__ mixed_out,       // [M, H]
    int M, int H, int hc_count)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * H;
    if (idx >= total) return;
    int m = idx / H;
    int d = idx % H;
    float sum = 0.0f;
    for (int c = 0; c < hc_count; ++c) {
        size_t off = ((size_t)m * hc_count + c) * H + d;
        float w = sigmoid_f32(__bfloat162float(up_logits[off]));
        float x = __bfloat162float(normed[off]);
        sum += w * x;
    }
    mixed_out[idx] = __float2bfloat16(sum / (float)hc_count);
}

// Compute inject_weights[m, c] = 2.0f * sigmoid(raw_inject[m, c]) in-place
__global__ void hc_inject_act_f32_kernel(float* __restrict__ w, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        w[i] = 2.0f * sigmoid_f32(w[i]);
    }
}

// Residual update: hyper_state[m, c, d] += bf16(block_out[m, d] * inject_weights[m, c])
__global__ void hc_inject_add_bf16_kernel(
    __nv_bfloat16* __restrict__ hyper_state,    // [M, hc_count * H]
    const __nv_bfloat16* __restrict__ block_out,// [M, H]
    const float* __restrict__ inject_weights,   // [M, hc_count]
    int M, int H, int hc_count)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * hc_count * H;
    if (idx >= total) return;
    int m = idx / (hc_count * H);
    int rem = idx % (hc_count * H);
    int c = rem / H;
    int d = rem % H;
    float base = __bfloat162float(hyper_state[idx]);
    float add = __bfloat162float(block_out[(size_t)m * H + d]) * inject_weights[(size_t)m * hc_count + c];
    hyper_state[idx] = __float2bfloat16(base + add);
}

} // namespace detail

inline void launch_expand_4stream(
    const __nv_bfloat16* embed,
    __nv_bfloat16* hyper_state,
    int M, int H, int hc_count,
    cudaStream_t stream)
{
    int total = M * hc_count * H;
    detail::expand_4stream_bf16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        embed, hyper_state, M, H, hc_count);
    CHECK_CUDA(cudaGetLastError());
}

// Execute Qwen4MoeTextGatedResidual pre-block mixing (+ optional injection weights).
// Scratch buffers:
//   scratch_normed: [M, hc_count * H] BF16
//   scratch_down:   [M, hc_lowrank]   BF16
//   scratch_up:     [M, hc_count * H] BF16
inline void launch_hc_mix(
    const __nv_bfloat16* hyper_in,
    const HyperConnWeights& hc,
    __nv_bfloat16* mixed_out,      // [M, H]
    float* inject_weights_out,     // [M, hc_count] (nullptr when hc.block_inject == nullptr)
    __nv_bfloat16* scratch_normed, // [M, hc_count * H]
    __nv_bfloat16* scratch_down,   // [M, hc_lowrank]
    __nv_bfloat16* scratch_up,     // [M, hc_count * H]
    int M, int H, int hc_count, int hc_lowrank, float eps,
    cudaStream_t stream,
    bool use_fp8_tc = true)
{
    const int hc_dim = hc_count * H;
    const float inv_hc = 1.0f / (float)hc_count;

    // 1. Group-wise (1+w) RMSNorm across each 2048-dim stream
    launch_rmsnorm_grouped(hyper_in, hc.hc_norm, scratch_normed, M, hc_dim, H, true, eps, stream);

    // 2. input_mix_weight_down / hc_count -> silu
    if (hc.is_fp8) {
        launch_gemm_fp8_b128(scratch_normed, hc.mix_down_fp8, scratch_down, M, stream, inv_hc, use_fp8_tc);
    } else {
        launch_gemm_bf16(scratch_normed, hc.mix_down, scratch_down, M, hc_lowrank, hc_dim, stream, inv_hc);
    }
    int n_down = M * hc_lowrank;
    detail::silu_inplace_bf16_kernel<<<(n_down + 255) / 256, 256, 0, stream>>>(scratch_down, n_down);
    CHECK_CUDA(cudaGetLastError());

    // 3. input_mix_weight_up -> sigmoid * normed -> mean across hc_count
    if (hc.is_fp8) {
        launch_gemm_fp8_b128(scratch_down, hc.mix_up_fp8, scratch_up, M, stream, 1.0f, use_fp8_tc);
    } else {
        launch_gemm_bf16(scratch_down, hc.mix_up, scratch_up, M, hc_dim, hc_lowrank, stream, 1.0f);
    }
    int n_out = M * H;
    detail::hc_mix_mean_bf16_kernel<<<(n_out + 255) / 256, 256, 0, stream>>>(
        scratch_up, scratch_normed, mixed_out, M, H, hc_count);
    CHECK_CUDA(cudaGetLastError());

    // 4. injection_weights = 2 * sigmoid(block_inject_weight(normed) / hc_count)
    if (hc.block_inject != nullptr && inject_weights_out != nullptr) {
        launch_gemm_bf16_f32out(scratch_normed, hc.block_inject, inject_weights_out, M, hc_count, hc_dim, stream, inv_hc);
        int n_inj = M * hc_count;
        detail::hc_inject_act_f32_kernel<<<(n_inj + 127) / 128, 128, 0, stream>>>(inject_weights_out, n_inj);
        CHECK_CUDA(cudaGetLastError());
    }
}

inline void launch_hc_inject(
    __nv_bfloat16* hyper_state,
    const __nv_bfloat16* block_out,
    const float* inject_weights,
    int M, int H, int hc_count,
    cudaStream_t stream)
{
    int total = M * hc_count * H;
    detail::hc_inject_add_bf16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        hyper_state, block_out, inject_weights, M, H, hc_count);
    CHECK_CUDA(cudaGetLastError());
}

} // namespace l4
