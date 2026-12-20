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

// Vectorized (uint4 = 8 BF16s/thread) expand single-stream [M, H] into 4-stream [M, 4*H]
__global__ void expand_4stream_bf16_kernel(
    const __nv_bfloat16* __restrict__ in,
    __nv_bfloat16* __restrict__ out,
    int M, int H, int hc_count)
{
    const int idx8 = blockIdx.x * blockDim.x + threadIdx.x;
    const int h8 = H >> 3;
    const int total8 = M * hc_count * h8;
    if (idx8 >= total8) return;
    const int m = idx8 / (hc_count * h8);
    const int d8 = idx8 % h8;
    reinterpret_cast<uint4*>(out)[idx8] = reinterpret_cast<const uint4*>(in)[(size_t)m * h8 + d8];
}

__global__ void silu_inplace_bf16_kernel(__nv_bfloat16* __restrict__ x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] = __float2bfloat16(silu_f32(__bfloat162float(x[i])));
    }
}

// Vectorized (uint4 = 8 BF16s/thread): mixed_out[m, d] = mean_{c}(sigmoid(up[m, c, d]) * normed[m, c, d])
__global__ void hc_mix_mean_bf16_kernel(
    const __nv_bfloat16* __restrict__ up_logits, // [M, hc_count * H]
    const __nv_bfloat16* __restrict__ normed,    // [M, hc_count * H]
    __nv_bfloat16* __restrict__ mixed_out,       // [M, H]
    int M, int H, int hc_count)
{
    const int idx8 = blockIdx.x * blockDim.x + threadIdx.x;
    const int h8 = H >> 3;
    if (idx8 >= M * h8) return;
    const int m = idx8 / h8;
    const int d8 = idx8 % h8;
    const float inv_hc = 1.0f / (float)hc_count;

    float sum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int c = 0; c < hc_count; ++c) {
        size_t off8 = ((size_t)m * hc_count + c) * h8 + d8;
        uint4 uv = reinterpret_cast<const uint4*>(up_logits)[off8];
        uint4 nv = reinterpret_cast<const uint4*>(normed)[off8];
        const __nv_bfloat162* up2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
        const __nv_bfloat162* np2 = reinterpret_cast<const __nv_bfloat162*>(&nv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 uf = __bfloat1622float2(up2[j]);
            float2 nf = __bfloat1622float2(np2[j]);
            sum[j * 2 + 0] += sigmoid_f32(uf.x) * nf.x;
            sum[j * 2 + 1] += sigmoid_f32(uf.y) * nf.y;
        }
    }
    uint4 out_v;
    __nv_bfloat162* op2 = reinterpret_cast<__nv_bfloat162*>(&out_v);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        op2[j] = __floats2bfloat162_rn(sum[j * 2 + 0] * inv_hc, sum[j * 2 + 1] * inv_hc);
    }
    reinterpret_cast<uint4*>(mixed_out)[idx8] = out_v;
}

// Compute inject_weights[m, c] = 2.0f * sigmoid(raw_inject[m, c]) in-place
__global__ void hc_inject_act_f32_kernel(float* __restrict__ w, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        w[i] = 2.0f * sigmoid_f32(w[i]);
    }
}

// Fused block_inject GEMV + 2*sigmoid for M <= 8, N=4, K=8192 (eliminates 80 tiny hc_inject_act launches!)
__global__ void hc_block_inject_2sigmoid_m8_kernel(
    const __nv_bfloat16* __restrict__ normed, // [M, K]
    const __nv_bfloat16* __restrict__ W,      // [N=4, K]
    float* __restrict__ out,                  // [M, N=4]
    int M, int N, int K, float inv_hc)
{
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const uint4* w_v = reinterpret_cast<const uint4*>(W + (size_t)row * K);
    const int k8 = K >> 3;
    for (int k = tid; k < k8; k += blockDim.x) {
        uint4 wv = w_v[k];
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf0 = __bfloat1622float2(wp[0]);
        float2 wf1 = __bfloat1622float2(wp[1]);
        float2 wf2 = __bfloat1622float2(wp[2]);
        float2 wf3 = __bfloat1622float2(wp[3]);
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m >= M) break;
            uint4 xv = reinterpret_cast<const uint4*>(normed + (size_t)m * K)[k];
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float2 xf0 = __bfloat1622float2(xp[0]);
            float2 xf1 = __bfloat1622float2(xp[1]);
            float2 xf2 = __bfloat1622float2(xp[2]);
            float2 xf3 = __bfloat1622float2(xp[3]);
            acc[m] = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, acc[m]));
            acc[m] = fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y, acc[m]));
            acc[m] = fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y, acc[m]));
            acc[m] = fmaf(wf3.x, xf3.x, fmaf(wf3.y, xf3.y, acc[m]));
        }
    }
    __shared__ float s_red[8][8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m >= M) break;
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane_id == 0) s_red[m][warp_id] = v;
    }
    __syncthreads();
    if (tid < M) {
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sum += s_red[tid][w];
        out[(size_t)tid * N + row] = 2.0f * sigmoid_f32(sum * inv_hc);
    }
}

// Vectorized (uint4 = 8 BF16s/thread) residual update: hyper_state[m, c, d] += bf16(block_out[m, d] * inject_w[m, c])
__global__ void hc_inject_add_bf16_kernel(
    __nv_bfloat16* __restrict__ hyper_state,    // [M, hc_count * H]
    const __nv_bfloat16* __restrict__ block_out,// [M, H]
    const float* __restrict__ inject_weights,   // [M, hc_count]
    int M, int H, int hc_count)
{
    const int idx8 = blockIdx.x * blockDim.x + threadIdx.x;
    const int h8 = H >> 3;
    const int total8 = M * hc_count * h8;
    if (idx8 >= total8) return;
    const int mc = idx8 / h8;
    const int d8 = idx8 % h8;
    const int m = mc / hc_count;
    const float w = inject_weights[mc];

    uint4 hv = reinterpret_cast<const uint4*>(hyper_state)[idx8];
    uint4 bv = reinterpret_cast<const uint4*>(block_out)[(size_t)m * h8 + d8];
    __nv_bfloat162* hp2 = reinterpret_cast<__nv_bfloat162*>(&hv);
    const __nv_bfloat162* bp2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 hf = __bfloat1622float2(hp2[j]);
        float2 bf = __bfloat1622float2(bp2[j]);
        hp2[j] = __floats2bfloat162_rn(hf.x + bf.x * w, hf.y + bf.y * w);
    }
    reinterpret_cast<uint4*>(hyper_state)[idx8] = hv;
}

// Fused hc_inject_add + next block's grouped (1+w) RMSNorm (eliminates 79 launches + 79x hyper_state round-trips!)
// Grid: dim3(M * hc_count), Block: 256 threads (each thread handles H/256 = 8 BF16s = 1 uint4!).
__global__ void hc_inject_add_and_norm_bf16_kernel(
    __nv_bfloat16* __restrict__ hyper_state,    // [M, hc_count * H] (updated in-place!)
    const __nv_bfloat16* __restrict__ block_out,// [M, H]
    const float* __restrict__ inject_weights,   // [M, hc_count]
    const __nv_bfloat16* __restrict__ next_norm_w, // [hc_count * H]
    __nv_bfloat16* __restrict__ next_normed_out,// [M, hc_count * H]
    int M, int H, int hc_count, float eps)
{
    const int mc = blockIdx.x;
    if (mc >= M * hc_count) return;
    const int m = mc / hc_count;
    const int c = mc % hc_count;
    const int tid = threadIdx.x;
    const int h8 = H >> 3;
    const float w_inj = inject_weights[mc];

    // Each thread processes h8 / 256 vectors (for H=2048, h8=256 -> exactly 1 uint4 per thread!)
    float sum_sq = 0.0f;
    uint4* h_row = reinterpret_cast<uint4*>(hyper_state + (size_t)mc * H);
    const uint4* b_row = reinterpret_cast<const uint4*>(block_out + (size_t)m * H);
    const uint4* nw_row = reinterpret_cast<const uint4*>(next_norm_w + (size_t)c * H);
    uint4* out_row = reinterpret_cast<uint4*>(next_normed_out + (size_t)mc * H);

    // Fast path for H == 2048 (h8 == 256 == blockDim.x): keep updated values in registers!
    if (h8 == 256) {
        uint4 hv = h_row[tid];
        uint4 bv = b_row[tid];
        __nv_bfloat162* hp2 = reinterpret_cast<__nv_bfloat162*>(&hv);
        const __nv_bfloat162* bp2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
        float vals[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 hf = __bfloat1622float2(hp2[j]);
            float2 bf = __bfloat1622float2(bp2[j]);
            __nv_bfloat162 up = __floats2bfloat162_rn(hf.x + bf.x * w_inj, hf.y + bf.y * w_inj);
            hp2[j] = up;
            float2 uf = __bfloat1622float2(up);
            vals[j * 2 + 0] = uf.x;
            vals[j * 2 + 1] = uf.y;
            sum_sq += uf.x * uf.x + uf.y * uf.y;
        }
        h_row[tid] = hv;

        // Block reduction of sum_sq
        const int warp_id = tid >> 5;
        const int lane_id = tid & 31;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_down_sync(0xffffffffu, sum_sq, off);
        __shared__ float s_w[8];
        if (lane_id == 0) s_w[warp_id] = sum_sq;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_w[w];
            s_w[0] = rsqrtf(tot / (float)H + eps);
        }
        __syncthreads();
        const float rstd = s_w[0];

        uint4 nwv = nw_row[tid];
        const __nv_bfloat162* nwp = reinterpret_cast<const __nv_bfloat162*>(&nwv);
        uint4 ov;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 nwf = __bfloat1622float2(nwp[j]);
            op[j] = __floats2bfloat162_rn(vals[j * 2 + 0] * rstd * (1.0f + nwf.x),
                                          vals[j * 2 + 1] * rstd * (1.0f + nwf.y));
        }
        out_row[tid] = ov;
    } else {
        for (int d = tid; d < h8; d += blockDim.x) {
            uint4 hv = h_row[d];
            uint4 bv = b_row[d];
            __nv_bfloat162* hp2 = reinterpret_cast<__nv_bfloat162*>(&hv);
            const __nv_bfloat162* bp2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 hf = __bfloat1622float2(hp2[j]);
                float2 bf = __bfloat1622float2(bp2[j]);
                __nv_bfloat162 up = __floats2bfloat162_rn(hf.x + bf.x * w_inj, hf.y + bf.y * w_inj);
                hp2[j] = up;
                float2 uf = __bfloat1622float2(up);
                sum_sq += uf.x * uf.x + uf.y * uf.y;
            }
            h_row[d] = hv;
        }
        const int warp_id = tid >> 5;
        const int lane_id = tid & 31;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_down_sync(0xffffffffu, sum_sq, off);
        __shared__ float s_w[8];
        if (lane_id == 0) s_w[warp_id] = sum_sq;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_w[w];
            s_w[0] = rsqrtf(tot / (float)H + eps);
        }
        __syncthreads();
        const float rstd = s_w[0];
        for (int d = tid; d < h8; d += blockDim.x) {
            uint4 hv = h_row[d];
            uint4 nwv = nw_row[d];
            const __nv_bfloat162* hp2 = reinterpret_cast<const __nv_bfloat162*>(&hv);
            const __nv_bfloat162* nwp = reinterpret_cast<const __nv_bfloat162*>(&nwv);
            uint4 ov;
            __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 uf = __bfloat1622float2(hp2[j]);
                float2 nwf = __bfloat1622float2(nwp[j]);
                op[j] = __floats2bfloat162_rn(uf.x * rstd * (1.0f + nwf.x),
                                              uf.y * rstd * (1.0f + nwf.y));
            }
            out_row[d] = ov;
        }
    }
}

} // namespace detail

inline void launch_expand_4stream(
    const __nv_bfloat16* embed,
    __nv_bfloat16* hyper_state,
    int M, int H, int hc_count,
    cudaStream_t stream)
{
    int total8 = M * hc_count * (H >> 3);
    detail::expand_4stream_bf16_kernel<<<(total8 + 255) / 256, 256, 0, stream>>>(
        embed, hyper_state, M, H, hc_count);
    CHECK_CUDA(cudaGetLastError());
}

// Execute Qwen4MoeTextGatedResidual pre-block mixing (+ optional injection weights).
// When `pre_normed == true`, assumes `scratch_normed` was already produced by `launch_hc_inject_and_norm`!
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
    bool use_fp8_tc = true,
    const FP8PrefillScratch* fp8_scratch = nullptr,
    bool pre_normed = false)
{
    const int hc_dim = hc_count * H;
    const float inv_hc = 1.0f / (float)hc_count;

    // 1. Group-wise (1+w) RMSNorm across each 2048-dim stream (skipped when fused with prior inject!)
    if (!pre_normed) {
        launch_rmsnorm_grouped(hyper_in, hc.hc_norm, scratch_normed, M, hc_dim, H, true, eps, stream);
    }

    // 2. input_mix_weight_down / hc_count -> silu
    if (hc.is_fp8) {
        launch_gemm_fp8_b128(scratch_normed, hc.mix_down_fp8, scratch_down, M, stream, inv_hc, use_fp8_tc, fp8_scratch);
    } else {
        launch_gemm_bf16(scratch_normed, hc.mix_down, scratch_down, M, hc_lowrank, hc_dim, stream, inv_hc);
    }
    int n_down = M * hc_lowrank;
    detail::silu_inplace_bf16_kernel<<<(n_down + 255) / 256, 256, 0, stream>>>(scratch_down, n_down);
    CHECK_CUDA(cudaGetLastError());

    // 3. input_mix_weight_up -> sigmoid * normed -> mean across hc_count
    if (hc.is_fp8) {
        launch_gemm_fp8_b128(scratch_down, hc.mix_up_fp8, scratch_up, M, stream, 1.0f, use_fp8_tc, fp8_scratch);
    } else {
        launch_gemm_bf16(scratch_down, hc.mix_up, scratch_up, M, hc_dim, hc_lowrank, stream, 1.0f);
    }
    int n_out8 = M * (H >> 3);
    detail::hc_mix_mean_bf16_kernel<<<(n_out8 + 255) / 256, 256, 0, stream>>>(
        scratch_up, scratch_normed, mixed_out, M, H, hc_count);
    CHECK_CUDA(cudaGetLastError());

    // 4. injection_weights = 2 * sigmoid(block_inject_weight(normed) / hc_count)
    if (hc.block_inject != nullptr && inject_weights_out != nullptr) {
        if (M <= 8 && (hc_dim % 8 == 0)) {
            detail::hc_block_inject_2sigmoid_m8_kernel<<<hc_count, 256, 0, stream>>>(
                scratch_normed, hc.block_inject, inject_weights_out, M, hc_count, hc_dim, inv_hc);
            CHECK_CUDA(cudaGetLastError());
        } else {
            launch_gemm_bf16_f32out(scratch_normed, hc.block_inject, inject_weights_out, M, hc_count, hc_dim, stream, inv_hc);
            int n_inj = M * hc_count;
            detail::hc_inject_act_f32_kernel<<<(n_inj + 127) / 128, 128, 0, stream>>>(inject_weights_out, n_inj);
            CHECK_CUDA(cudaGetLastError());
        }
    }
}

inline void launch_hc_inject(
    __nv_bfloat16* hyper_state,
    const __nv_bfloat16* block_out,
    const float* inject_weights,
    int M, int H, int hc_count,
    cudaStream_t stream)
{
    int total8 = M * hc_count * (H >> 3);
    detail::hc_inject_add_bf16_kernel<<<(total8 + 255) / 256, 256, 0, stream>>>(
        hyper_state, block_out, inject_weights, M, H, hc_count);
    CHECK_CUDA(cudaGetLastError());
}

inline void launch_hc_inject_and_norm(
    __nv_bfloat16* hyper_state,
    const __nv_bfloat16* block_out,
    const float* inject_weights,
    const __nv_bfloat16* next_norm_w,
    __nv_bfloat16* next_normed_out,
    int M, int H, int hc_count, float eps,
    cudaStream_t stream)
{
    detail::hc_inject_add_and_norm_bf16_kernel<<<M * hc_count, 256, 0, stream>>>(
        hyper_state, block_out, inject_weights, next_norm_w, next_normed_out, M, H, hc_count, eps);
    CHECK_CUDA(cudaGetLastError());
}

} // namespace l4
