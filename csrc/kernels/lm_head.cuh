// csrc/kernels/lm_head.cuh
// Full 248,320 x 2,048 FP8 (per-row scaled) or BF16 lm_head + deterministic GPU argmax.
// Uses 116-CTA (2x58 L4 SMs) persistent warp-per-row uint4 vectorized GEMV.
#pragma once

#include "../core/cuda_utils.cuh"

namespace l4 {

namespace detail {

// Persistent FP8 per-row scaled lm_head: logits[row] = scale[row] * dot(x[2048], W_fp8[row, 2048])
__global__ void lm_head_fp8_kernel(
    const __nv_bfloat16* __restrict__ x,     // [H=2048]
    const uint8_t* __restrict__ W_fp8,       // [V, H]
    const float* __restrict__ W_scale,       // [V]
    float* __restrict__ logits,              // [V]
    int V, int H)
{
    constexpr int WARPS = 8;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;

    __shared__ float smem_x[2048];
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        smem_x[i] = __bfloat162float(x[i]);
    }
    __syncthreads();

    const int k_vec16 = H >> 4; // 128 uint4 loads per row -> 4 iters/warp
    const int total_tiles = (V + WARPS - 1) / WARPS;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int row = tile * WARPS + warp_id;
        if (row >= V) continue;

        const uint4* w_v = reinterpret_cast<const uint4*>(W_fp8 + (size_t)row * H);
        float acc = 0.0f;
        #pragma unroll
        for (int k16 = lane_id; k16 < k_vec16; k16 += 32) {
            uint4 wq = w_v[k16];
            const uint16_t* w2 = reinterpret_cast<const uint16_t*>(&wq);
            const float* xb = smem_x + (k16 << 4);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float2 wf = __half22float2(fp8x2_e4m3_to_half2(w2[j]));
                acc += wf.x * xb[j * 2] + wf.y * xb[j * 2 + 1];
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_down_sync(0xffffffffu, acc, off);
        }
        if (lane_id == 0) {
            logits[row] = acc * W_scale[row];
        }
    }
}

// Persistent BF16 lm_head (exact parity debugging mode)
__global__ void lm_head_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,      // [H=2048]
    const __nv_bfloat16* __restrict__ W_bf16, // [V, H]
    float* __restrict__ logits,               // [V]
    int V, int H)
{
    constexpr int WARPS = 8;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;

    __shared__ float smem_x[2048];
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        smem_x[i] = __bfloat162float(x[i]);
    }
    __syncthreads();

    const int k_vec8 = H >> 3; // 256 uint4 loads per row -> 8 iters/warp
    const int total_tiles = (V + WARPS - 1) / WARPS;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int row = tile * WARPS + warp_id;
        if (row >= V) continue;

        const uint4* w_v = reinterpret_cast<const uint4*>(W_bf16 + (size_t)row * H);
        float acc = 0.0f;
        #pragma unroll
        for (int k8 = lane_id; k8 < k_vec8; k8 += 32) {
            uint4 wq = w_v[k8];
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wq);
            const float* xb = smem_x + (k8 << 3);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 wf = __bfloat1622float2(w2[j]);
                acc += wf.x * xb[j * 2] + wf.y * xb[j * 2 + 1];
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_down_sync(0xffffffffu, acc, off);
        }
        if (lane_id == 0) {
            logits[row] = acc;
        }
    }
}

// Deterministic 2-stage GPU argmax over V=248,320 FP32 logits
__global__ void argmax_stage1_kernel(
    const float* __restrict__ logits,
    float* __restrict__ block_vals,
    int32_t* __restrict__ block_ids,
    int V)
{
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;

    float bv = -1e38f;
    int32_t bi = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < V; i += gridDim.x * blockDim.x) {
        float v = logits[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, bv, off);
        int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane_id == 0) { sv[warp_id] = bv; si[warp_id] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float gb = sv[0]; int32_t gi = si[0];
        for (int w = 1; w < 8; ++w) {
            if (sv[w] > gb || (sv[w] == gb && si[w] < gi)) { gb = sv[w]; gi = si[w]; }
        }
        block_vals[blockIdx.x] = gb;
        block_ids[blockIdx.x] = gi;
    }
}

__global__ void argmax_stage2_kernel(
    const float* __restrict__ block_vals,
    const int32_t* __restrict__ block_ids,
    int32_t* __restrict__ out_id,
    int num_blocks)
{
    if (threadIdx.x == 0) {
        float gb = block_vals[0];
        int32_t gi = block_ids[0];
        for (int b = 1; b < num_blocks; ++b) {
            if (block_vals[b] > gb || (block_vals[b] == gb && block_ids[b] < gi)) {
                gb = block_vals[b];
                gi = block_ids[b];
            }
        }
        *out_id = gi;
    }
}

} // namespace detail

inline void launch_lm_head_fp8(
    const __nv_bfloat16* x,
    const uint8_t* W_fp8,
    const float* W_scale,
    float* logits,
    int V, int H,
    cudaStream_t stream)
{
    detail::lm_head_fp8_kernel<<<L4_SM_COUNT * 2, 256, 0, stream>>>(x, W_fp8, W_scale, logits, V, H);
    CHECK_CUDA(cudaGetLastError());
}

inline void launch_lm_head_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* W_bf16,
    float* logits,
    int V, int H,
    cudaStream_t stream)
{
    detail::lm_head_bf16_kernel<<<L4_SM_COUNT * 2, 256, 0, stream>>>(x, W_bf16, logits, V, H);
    CHECK_CUDA(cudaGetLastError());
}

inline void launch_argmax_f32(
    const float* logits,
    float* scratch_vals,    // [116]
    int32_t* scratch_ids,   // [116]
    int32_t* out_id,        // [1]
    int V,
    cudaStream_t stream)
{
    constexpr int NB = L4_SM_COUNT * 2; // 116 blocks
    detail::argmax_stage1_kernel<<<NB, 256, 0, stream>>>(logits, scratch_vals, scratch_ids, V);
    CHECK_CUDA(cudaGetLastError());
    detail::argmax_stage2_kernel<<<1, 1, 0, stream>>>(scratch_vals, scratch_ids, out_id, NB);
    CHECK_CUDA(cudaGetLastError());
}

} // namespace l4
