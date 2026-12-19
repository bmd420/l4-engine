// csrc/kernels/rmsnorm.cuh
// Exact Qwen4-35B-A3B RMSNorm primitives:
//   1. Qwen4MoeTextRMSNorm: zero-centered (1.0 + weight), optional group_size (e.g. 2048 inside 8192).
//   2. Qwen4MoeTextRMSNormGated: 1-centered weight, sigmoid (or silu) gate for Gated DeltaNet.
#pragma once

#include "../core/cuda_utils.cuh"

namespace l4 {

namespace detail {

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v, float* smem_buf) {
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int num_warps = blockDim.x >> 5;
    v = warp_reduce_sum(v);
    if (lane_id == 0) smem_buf[warp_id] = v;
    __syncthreads();
    float out = 0.0f;
    if (warp_id == 0) {
        out = (lane_id < num_warps) ? smem_buf[lane_id] : 0.0f;
        out = warp_reduce_sum(out);
        if (lane_id == 0) smem_buf[0] = out;
    }
    __syncthreads();
    return smem_buf[0];
}

// Each CTA normalizes one group of length `group_size` inside row `m`.
// Grid: [M * num_groups], Block: 128 or 256 threads.
__global__ void rmsnorm_grouped_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int num_groups,
    int group_size,
    bool weight_per_group,
    float eps)
{
    __shared__ float smem[32];
    const int row_group = blockIdx.x;
    const int g = row_group % num_groups;

    const __nv_bfloat16* x_row = x + (size_t)row_group * group_size;
    __nv_bfloat16* o_row = out + (size_t)row_group * group_size;
    const __nv_bfloat16* w_row = weight_per_group ? (w + (size_t)g * group_size) : w;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
        float v = __bfloat162float(x_row[i]);
        sum_sq += v * v;
    }
    float total_sq = block_reduce_sum(sum_sq, smem);
    float inv_rms = rsqrtf(total_sq / (float)group_size + eps);

    for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
        float v = __bfloat162float(x_row[i]) * inv_rms;
        float sc = 1.0f + __bfloat162float(w_row[i]); // Qwen4MoeTextRMSNorm: (1 + w)
        o_row[i] = __float2bfloat16(v * sc);
    }
}

// Exact Qwen4MoeTextRMSNormGated (modeling_qwen4_moe.py lines 106-115):
//   normed = bf16(x_f32 * rsqrt(mean(x_f32^2) + eps))
//   scaled = w * normed  (1-centered w!)
//   out = bf16(scaled * act(z_f32))
__global__ void rmsnorm_gated_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ z,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int dim,
    float eps,
    bool use_sigmoid)
{
    __shared__ float smem[32];
    const int row = blockIdx.x;
    const __nv_bfloat16* x_row = x + (size_t)row * dim;
    const __nv_bfloat16* z_row = z + (size_t)row * dim;
    __nv_bfloat16* o_row = out + (size_t)row * dim;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = __bfloat162float(x_row[i]);
        sum_sq += v * v;
    }
    float total_sq = block_reduce_sum(sum_sq, smem);
    float inv_rms = rsqrtf(total_sq / (float)dim + eps);

    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float xn = __bfloat162float(__float2bfloat16(__bfloat162float(x_row[i]) * inv_rms));
        float scaled = __bfloat162float(w[i]) * xn;
        float zv = __bfloat162float(z_row[i]);
        float g = use_sigmoid ? sigmoid_f32(zv) : silu_f32(zv);
        o_row[i] = __float2bfloat16(scaled * g);
    }
}

// Plain 1-centered RMSNorm (Qwen3 / DFlash2): out = w * x * rsqrt(mean(x^2) + eps)
// Optional fused residual add: residual += x_add; out = rmsnorm(residual)
__global__ void rmsnorm_1centered_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    __nv_bfloat16* __restrict__ residual_inout, // nullptr = no residual add
    int dim,
    float eps)
{
    __shared__ float smem[32];
    const int row = blockIdx.x;
    const __nv_bfloat16* x_row = x + (size_t)row * dim;
    __nv_bfloat16* o_row = out + (size_t)row * dim;
    __nv_bfloat16* r_row = residual_inout ? (residual_inout + (size_t)row * dim) : nullptr;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = __bfloat162float(x_row[i]);
        if (r_row) {
            v = __bfloat162float(r_row[i]) + v;
            r_row[i] = __float2bfloat16(v);
        }
        sum_sq += v * v;
    }
    float total_sq = block_reduce_sum(sum_sq, smem);
    float inv_rms = rsqrtf(total_sq / (float)dim + eps);

    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = r_row ? __bfloat162float(r_row[i]) : __bfloat162float(x_row[i]);
        o_row[i] = __float2bfloat16(v * inv_rms * __bfloat162float(w[i]));
    }
}

} // namespace detail

// Grouped (1 + w) RMSNorm: total_dim = num_groups * group_size.
// - For hc_norm / norm_key / norm_query / norm_conv: total_dim=8192, group_size=2048, weight_per_group=true.
// - For q_norm / k_norm / index_q_norm / index_k_norm: total_dim=H*D, group_size=D, weight_per_group=false.
inline void launch_rmsnorm_grouped(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* out,
    int M,
    int total_dim,
    int group_size,
    bool weight_per_group,
    float eps,
    cudaStream_t stream)
{
    int num_groups = total_dim / group_size;
    int blocks = M * num_groups;
    int threads = (group_size >= 512) ? 256 : 128;
    detail::rmsnorm_grouped_bf16_kernel<<<blocks, threads, 0, stream>>>(
        x, w, out, num_groups, group_size, weight_per_group, eps);
    CHECK_CUDA(cudaGetLastError());
}

inline void launch_rmsnorm_gated(
    const __nv_bfloat16* x,
    const __nv_bfloat16* z,
    const __nv_bfloat16* w,
    __nv_bfloat16* out,
    int num_rows,
    int dim,
    float eps,
    bool use_sigmoid,
    cudaStream_t stream)
{
    int threads = (dim >= 256) ? 256 : 128;
    detail::rmsnorm_gated_bf16_kernel<<<num_rows, threads, 0, stream>>>(
        x, z, w, out, dim, eps, use_sigmoid);
    CHECK_CUDA(cudaGetLastError());
}

inline void launch_rmsnorm_1centered(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* out,
    int num_rows,
    int dim,
    float eps,
    cudaStream_t stream,
    __nv_bfloat16* residual_inout = nullptr)
{
    int threads = (dim >= 512) ? 256 : 128;
    detail::rmsnorm_1centered_bf16_kernel<<<num_rows, threads, 0, stream>>>(
        x, w, out, residual_inout, dim, eps);
    CHECK_CUDA(cudaGetLastError());
}

} // namespace l4
