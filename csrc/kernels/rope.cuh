// csrc/kernels/rope.cuh
// Exact Qwen4-35B-A3B partial RoPE (rotary_dim = 64 inside head_dim = 256 or 128).
// For text-only sequences, T=H=W positions are equal so mRoPE recomposition reduces cleanly to 1D RoPE.
#pragma once

#include "../core/cuda_utils.cuh"

namespace l4 {

namespace detail {

// In-place partial RoPE on x[M, num_heads, head_dim] (rotates first `rotary_dim` dims with rotate_half).
// Token m gets position `pos_offset + m * pos_step` (pos_step=4 for QSA indexer compressed key groups).
__global__ void apply_partial_rope_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    int M,
    int num_heads,
    int head_dim,
    int rotary_dim,
    int pos_offset,
    const int32_t* __restrict__ d_pos_ptr, // if non-null, overrides pos_offset (CUDA Graph safe!)
    int pos_step,
    double rope_theta)
{
    const int half_rot = rotary_dim >> 1;
    const int mh = blockIdx.x;
    const int m = mh / num_heads;
    const int h = mh % num_heads;
    const int i = threadIdx.x;
    if (i >= half_rot || m >= M) return;

    const int base_pos = d_pos_ptr ? *d_pos_ptr : pos_offset;
    const double pos = (double)(base_pos + m * pos_step);
    const double inv_freq = 1.0 / pow(rope_theta, (double)(2 * i) / (double)rotary_dim);
    const double angle = pos * inv_freq;
    // Match modeling_qwen4_moe.py: cos/sin cast to bf16 before apply_rotary_pos_emb
    const float c = __bfloat162float(__float2bfloat16((float)cos(angle)));
    const float s = __bfloat162float(__float2bfloat16((float)sin(angle)));

    __nv_bfloat16* ptr = x + ((size_t)m * num_heads + h) * head_dim;
    const float x1 = __bfloat162float(ptr[i]);
    const float x2 = __bfloat162float(ptr[i + half_rot]);

    ptr[i]            = __float2bfloat16(x1 * c - x2 * s);
    ptr[i + half_rot] = __float2bfloat16(x2 * c + x1 * s);
}

} // namespace detail

inline void launch_partial_rope(
    __nv_bfloat16* x,
    int M,
    int num_heads,
    int head_dim,
    int rotary_dim,
    int pos_offset,
    float rope_theta,
    cudaStream_t stream,
    int pos_step = 1,
    const int32_t* d_pos_ptr = nullptr)
{
    int blocks = M * num_heads;
    int threads = rotary_dim >> 1; // 32 threads for rotary_dim=64, 64 for rotary_dim=128
    detail::apply_partial_rope_bf16_kernel<<<blocks, threads, 0, stream>>>(
        x, M, num_heads, head_dim, rotary_dim, pos_offset, d_pos_ptr, pos_step, (double)rope_theta);
    CHECK_CUDA(cudaGetLastError());
}

} // namespace l4
