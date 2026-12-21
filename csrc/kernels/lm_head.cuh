// csrc/kernels/lm_head.cuh
// Full 248,320 x 2,048 FP8 (per-row scaled) or BF16 lm_head:
//   - M=1 decode (116-CTA persistent uint4 GEMV)
//   - Batched M=2..8 verify/draft (reads W_fp8 ONCE across all M tokens!)
//   - Top-16 candidate extractor (exact FP32 iterative warp/block reduction)
//   - Deterministic 2-stage GPU argmax over V=248,320 (per row for batched verify!)
#pragma once

#include "../core/cuda_utils.cuh"

namespace l4 {

namespace detail {

// Batched persistent FP8 per-row scaled lm_head: Y[m, row] = scale[row] * dot(X[m, H], W_fp8[row, H]).
// Works for BOTH full 248,320 vocab (EVICT_FIRST=true) AND 32 MiB L2-pinned shortlist (EVICT_FIRST=false)!
template <int MAX_M, bool EVICT_FIRST = true>
__global__ void lm_head_fp8_batch_kernel(
    const __nv_bfloat16* __restrict__ X,     // [M, H=2048]
    const uint8_t* __restrict__ W_fp8,       // [V, H]
    const float* __restrict__ W_scale,       // [V]
    float* __restrict__ logits,              // [M, V]
    int M, int V, int H)
{
    constexpr int WARPS = 8;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;

    // Cache X in BF16 SMEM (for MAX_M=8, H=2048 -> 32 KiB, fits cleanly with 2+ CTAs/SM!)
    // For MAX_M=1, use FP32 SMEM (8 KiB) for ultra-fast inner loop!
    extern __shared__ char smem_raw[];
    if constexpr (MAX_M == 1) {
        float* smem_x = reinterpret_cast<float*>(smem_raw);
        for (int i = threadIdx.x; i < H; i += blockDim.x) smem_x[i] = __bfloat162float(X[i]);
        __syncthreads();

        uint64_t evict_pol = 0;
        if constexpr (EVICT_FIRST) {
            asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(evict_pol));
        }
        const int k_vec16 = H >> 4;
        const int total_tiles = (V + WARPS - 1) / WARPS;
        for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
            const int row = tile * WARPS + warp_id;
            if (row >= V) continue;
            const uint4* w_v = reinterpret_cast<const uint4*>(W_fp8 + (size_t)row * H);
            float acc = 0.0f;
            #pragma unroll
            for (int k16 = lane_id; k16 < k_vec16; k16 += 32) {
                uint4 wq;
                if constexpr (EVICT_FIRST) {
                    asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
                                 : "=r"(wq.x), "=r"(wq.y), "=r"(wq.z), "=r"(wq.w)
                                 : "l"(w_v + k16), "l"(evict_pol));
                } else {
                    wq = w_v[k16];
                }
                const uint16_t* w2 = reinterpret_cast<const uint16_t*>(&wq);
                const float* xb = smem_x + (k16 << 4);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float2 wf = __half22float2(fp8x2_e4m3_to_half2(w2[j]));
                    acc += wf.x * xb[j * 2] + wf.y * xb[j * 2 + 1];
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
            if (lane_id == 0) logits[row] = acc * W_scale[row];
        }
    } else {
        __nv_bfloat16* smem_x = reinterpret_cast<__nv_bfloat16*>(smem_raw);
        int tot_u4 = (M * H) >> 3;
        for (int i = threadIdx.x; i < tot_u4; i += blockDim.x) {
            reinterpret_cast<uint4*>(smem_x)[i] = reinterpret_cast<const uint4*>(X)[i];
        }
        __syncthreads();

        uint64_t evict_pol = 0;
        if constexpr (EVICT_FIRST) {
            asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(evict_pol));
        }
        const int k_vec16 = H >> 4;
        const int total_tiles = (V + WARPS - 1) / WARPS;
        for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
            const int row = tile * WARPS + warp_id;
            if (row >= V) continue;
            const uint4* w_v = reinterpret_cast<const uint4*>(W_fp8 + (size_t)row * H);
            float sc = W_scale[row];
            float acc[MAX_M];
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

            for (int k16 = lane_id; k16 < k_vec16; k16 += 32) {
                uint4 wq;
                if constexpr (EVICT_FIRST) {
                    asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
                                 : "=r"(wq.x), "=r"(wq.y), "=r"(wq.z), "=r"(wq.w)
                                 : "l"(w_v + k16), "l"(evict_pol));
                } else {
                    wq = w_v[k16];
                }
                const uint16_t* w2 = reinterpret_cast<const uint16_t*>(&wq);
                float2 wf[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) wf[j] = __half22float2(fp8x2_e4m3_to_half2(w2[j]));

                const int k_base = k16 << 4;
                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m >= M) break;
                    uint4 x0 = *reinterpret_cast<const uint4*>(smem_x + (size_t)m * H + k_base);
                    uint4 x1 = *reinterpret_cast<const uint4*>(smem_x + (size_t)m * H + k_base + 8);
                    const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                    const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 xf = __bfloat1622float2(xp0[j]);
                        acc[m] += wf[j].x * xf.x + wf[j].y * xf.y;
                    }
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 xf = __bfloat1622float2(xp1[j]);
                        acc[m] += wf[j + 4].x * xf.x + wf[j + 4].y * xf.y;
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m >= M) break;
                float v = acc[m];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
                if (lane_id == 0) logits[(size_t)m * V + row] = v * sc;
            }
        }
    }
}

// Swapped Register-Direct FP16 Tensor Core lm_head for M in 2..8 (V % 16 == 0, H % 128 == 0).
// Eliminates scalar ALU bottleneck on both 248K full head (EVICT_FIRST=true) and 32 MiB L2 shortlist (EVICT_FIRST=false)!
template <bool EVICT_FIRST>
__global__ void lm_head_fp8_swapped_tc_m8_kernel(
    const __nv_bfloat16* __restrict__ X,     // [M, H]
    const uint8_t* __restrict__ W_fp8,       // [V, H]
    const float* __restrict__ W_scale,       // [V]
    float* __restrict__ logits,              // [M, V]
    int M, int V, int H)
{
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int g = lane_id >> 2;
    const int t = lane_id & 3;

    uint64_t evict_pol = 0;
    if constexpr (EVICT_FIRST) {
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(evict_pol));
    }

    __shared__ half smem_x[8][128]; // 2 KiB static SMEM
    const int k_blks = H >> 7;
    const int total_tiles = (V + 63) >> 6;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int row0 = tile * 64 + warp_id * 16;
        const bool warp_active = (row0 < V);
        const int r0 = row0 + g;
        const int r1 = r0 + 8;

        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

        for (int kb = 0; kb < k_blks; ++kb) {
            const int k_base = kb << 7;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < M) {
                    float fv = __bfloat162float(X[(size_t)m * H + k_base + tid]);
                    fv = fminf(fmaxf(fv, -65504.0f), 65504.0f);
                    smem_x[m][tid] = __float2half(fv);
                } else {
                    smem_x[m][tid] = __float2half(0.0f);
                }
            }
            __syncthreads();

            if (warp_active) {
                const uint4* w0_base = reinterpret_cast<const uint4*>(W_fp8 + (size_t)r0 * H + k_base);
                const uint4* w1_base = reinterpret_cast<const uint4*>(W_fp8 + (size_t)r1 * H + k_base);

                #pragma unroll
                for (int half_idx = 0; half_idx < 2; ++half_idx) {
                    const int u4_idx = half_idx * 4 + t;
                    uint4 wq0, wq1;
                    if constexpr (EVICT_FIRST) {
                        asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
                                     : "=r"(wq0.x), "=r"(wq0.y), "=r"(wq0.z), "=r"(wq0.w)
                                     : "l"(w0_base + u4_idx), "l"(evict_pol));
                        asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
                                     : "=r"(wq1.x), "=r"(wq1.y), "=r"(wq1.z), "=r"(wq1.w)
                                     : "l"(w1_base + u4_idx), "l"(evict_pol));
                    } else {
                        wq0 = w0_base[u4_idx];
                        wq1 = w1_base[u4_idx];
                    }
                    const uint16_t* p0 = reinterpret_cast<const uint16_t*>(&wq0);
                    const uint16_t* p1 = reinterpret_cast<const uint16_t*>(&wq1);
                    const uint32_t* xb = reinterpret_cast<const uint32_t*>(&smem_x[g][u4_idx << 4]);

                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        half2 h_a0 = fp8x2_e4m3_to_half2(p0[s * 2 + 0]);
                        half2 h_a2 = fp8x2_e4m3_to_half2(p0[s * 2 + 1]);
                        half2 h_a1 = fp8x2_e4m3_to_half2(p1[s * 2 + 0]);
                        half2 h_a3 = fp8x2_e4m3_to_half2(p1[s * 2 + 1]);
                        uint32_t a0 = *reinterpret_cast<const uint32_t*>(&h_a0);
                        uint32_t a1 = *reinterpret_cast<const uint32_t*>(&h_a1);
                        uint32_t a2 = *reinterpret_cast<const uint32_t*>(&h_a2);
                        uint32_t a3 = *reinterpret_cast<const uint32_t*>(&h_a3);
                        uint32_t b0 = xb[s * 2 + 0];
                        uint32_t b1 = xb[s * 2 + 1];
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                            : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                    }
                }
            }
            __syncthreads();
        }

        if (warp_active) {
            const float sc0 = W_scale[r0];
            const float sc1 = W_scale[r1];
            const int m0 = t * 2;
            const int m1 = m0 + 1;
            if (m0 < M) {
                logits[(size_t)m0 * V + r0] = c0 * sc0;
                logits[(size_t)m0 * V + r1] = c2 * sc1;
            }
            if (m1 < M) {
                logits[(size_t)m1 * V + r0] = c1 * sc0;
                logits[(size_t)m1 * V + r1] = c3 * sc1;
            }
        }
    }
}

__global__ void lm_head_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ W_bf16,
    float* __restrict__ logits,
    int V, int H)
{
    constexpr int WARPS = 8;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;

    __shared__ float smem_x[2048];
    for (int i = threadIdx.x; i < H; i += blockDim.x) smem_x[i] = __bfloat162float(x[i]);
    __syncthreads();

    const int k_vec8 = H >> 3;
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
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (lane_id == 0) logits[row] = acc;
    }
}

__global__ void argmax_stage1_batch_kernel(
    const float* __restrict__ logits,     // [M, V]
    float* __restrict__ block_vals,       // [M, NB]
    int32_t* __restrict__ block_ids,      // [M, NB]
    int V)
{
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    const int m = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const float* row = logits + (size_t)m * V;

    float bv = -1e38f;
    int32_t bi = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < V; i += gridDim.x * blockDim.x) {
        float v = row[i];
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
        block_vals[(size_t)m * gridDim.x + blockIdx.x] = gb;
        block_ids[(size_t)m * gridDim.x + blockIdx.x] = gi;
    }
}

__global__ void argmax_stage2_batch_kernel(
    const float* __restrict__ block_vals,
    const int32_t* __restrict__ block_ids,
    int32_t* __restrict__ out_ids, // [M]
    int num_blocks)
{
    const int m = blockIdx.x;
    if (threadIdx.x == 0) {
        const float* bv = block_vals + (size_t)m * num_blocks;
        const int32_t* bi = block_ids + (size_t)m * num_blocks;
        float gb = bv[0]; int32_t gi = bi[0];
        for (int b = 1; b < num_blocks; ++b) {
            if (bv[b] > gb || (bv[b] == gb && bi[b] < gi)) { gb = bv[b]; gi = bi[b]; }
        }
        out_ids[m] = gi;
    }
}

// Exact Top-K (K=16) over [M, V] logits (optionally mapped via vocab_map[idx] for L2 shortlist!).
// Grid: [M], Block: 256. For V=16384 or V=248320, 16 passes takes ~0.01 ms (16K) / ~0.08 ms (248K)!
// Fast 2-stage exact Top-K (K <= 32) over [M, V] logits (optionally mapped via vocab_map!).
// Stage 1: Grid (32, M) -> 224 CTAs for M=7 (saturates L4 SMs instead of 7 CTAs!), picks chunk Top-K.
// Stage 2: Grid (M) -> picks global Top-K from 32 * K candidates (<= 1024).
__global__ void topk_logits_stage1_kernel(
    const float* __restrict__ logits,       // [M, V]
    int32_t* __restrict__ part_ids,         // [M, 32 * K]
    float* __restrict__ part_vals,          // [M, 32 * K]
    int V, int K, int num_chunks)
{
    const int c = blockIdx.x;
    const int m = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const float* row = logits + (size_t)m * V;

    const int chunk = (V + num_chunks - 1) / num_chunks;
    const int start = c * chunk;
    const int end = min(V, start + chunk);

    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    __shared__ int32_t picked[64];

    for (int k = 0; k < K; ++k) {
        float bv = -1e38f;
        int32_t bi = -1;
        for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
            float v = row[i];
            if (v > bv || (v == bv && (bi < 0 || i < bi))) {
                bool dup = false;
                for (int p = 0; p < k; ++p) {
                    if (picked[p] == i) { dup = true; break; }
                }
                if (!dup) { bv = v; bi = i; }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, bv, off);
            int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) { bv = ov; bi = oi; }
        }
        if (lane_id == 0) { s_v[warp_id] = bv; s_i[warp_id] = bi; }
        __syncthreads();
        if (threadIdx.x == 0) {
            float gb = s_v[0]; int32_t gi = s_i[0];
            for (int w = 1; w < 8; ++w) {
                if (s_v[w] > gb || (s_v[w] == gb && s_i[w] >= 0 && (gi < 0 || s_i[w] < gi))) {
                    gb = s_v[w]; gi = s_i[w];
                }
            }
            picked[k] = gi;
            size_t out_off = ((size_t)m * num_chunks + c) * K + k;
            part_ids[out_off] = gi;
            part_vals[out_off] = gb;
        }
        __syncthreads();
    }
}

__global__ void topk_logits_stage2_kernel(
    const int32_t* __restrict__ part_ids,   // [M, num_chunks * K]
    const float* __restrict__ part_vals,    // [M, num_chunks * K]
    const int32_t* __restrict__ vocab_map,  // optional [V] -> global vocab ID
    int32_t* __restrict__ topk_ids,         // [M, K]
    float* __restrict__ topk_vals,          // [M, K]
    int total_cands, int K)
{
    const int m = blockIdx.x;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int32_t* cids = part_ids + (size_t)m * total_cands;
    const float* cvals = part_vals + (size_t)m * total_cands;

    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    __shared__ int32_t s_p[8];
    __shared__ int32_t picked[64];

    for (int k = 0; k < K; ++k) {
        float bv = -1e38f;
        int32_t bi = -1;
        int32_t bp = -1;
        for (int p = threadIdx.x; p < total_cands; p += blockDim.x) {
            int32_t id = cids[p];
            if (id < 0) continue;
            float v = cvals[p];
            if (v > bv || (v == bv && (bi < 0 || id < bi))) {
                bool dup = false;
                for (int j = 0; j < k; ++j) {
                    if (picked[j] == p) { dup = true; break; }
                }
                if (!dup) { bv = v; bi = id; bp = p; }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, bv, off);
            int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
            int32_t op = __shfl_down_sync(0xffffffffu, bp, off);
            if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) { bv = ov; bi = oi; bp = op; }
        }
        if (lane_id == 0) { s_v[warp_id] = bv; s_i[warp_id] = bi; s_p[warp_id] = bp; }
        __syncthreads();
        if (threadIdx.x == 0) {
            float gb = s_v[0]; int32_t gi = s_i[0]; int32_t gp = s_p[0];
            for (int w = 1; w < 8; ++w) {
                if (s_v[w] > gb || (s_v[w] == gb && s_i[w] >= 0 && (gi < 0 || s_i[w] < gi))) {
                    gb = s_v[w]; gi = s_i[w]; gp = s_p[w];
                }
            }
            picked[k] = gp;
            topk_ids[(size_t)m * K + k] = (gi >= 0 && vocab_map) ? vocab_map[gi] : gi;
            topk_vals[(size_t)m * K + k] = gb;
        }
        __syncthreads();
    }
}

__global__ void topk_logits_batch_kernel(
    const float* __restrict__ logits,       // [M, V] (note: mutates logits? NO -> read-only, skips already picked!)
    const int32_t* __restrict__ vocab_map,  // optional [V] -> global vocab ID (nullptr = identity)
    int32_t* __restrict__ topk_ids,         // [M, K]
    float* __restrict__ topk_vals,          // [M, K]
    int V, int K)
{
    const int m = blockIdx.x;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const float* row = logits + (size_t)m * V;

    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    __shared__ int32_t picked[64]; // K <= 32

    for (int k = 0; k < K; ++k) {
        float bv = -1e38f;
        int32_t bi = -1;
        for (int i = threadIdx.x; i < V; i += blockDim.x) {
            float v = row[i];
            if (v > bv || (v == bv && (bi < 0 || i < bi))) {
                bool dup = false;
                for (int p = 0; p < k; ++p) {
                    if (picked[p] == i) { dup = true; break; }
                }
                if (!dup) { bv = v; bi = i; }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, bv, off);
            int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) { bv = ov; bi = oi; }
        }
        if (lane_id == 0) { s_v[warp_id] = bv; s_i[warp_id] = bi; }
        __syncthreads();
        if (threadIdx.x == 0) {
            float gb = s_v[0]; int32_t gi = s_i[0];
            for (int w = 1; w < 8; ++w) {
                if (s_v[w] > gb || (s_v[w] == gb && s_i[w] >= 0 && (gi < 0 || s_i[w] < gi))) {
                    gb = s_v[w]; gi = s_i[w];
                }
            }
            picked[k] = gi;
            topk_ids[(size_t)m * K + k] = vocab_map ? vocab_map[gi] : gi;
            topk_vals[(size_t)m * K + k] = gb;
        }
        __syncthreads();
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
    size_t smem = (size_t)H * sizeof(float);
    detail::lm_head_fp8_batch_kernel<1><<<L4_SM_COUNT * 2, 256, smem, stream>>>(
        x, W_fp8, W_scale, logits, 1, V, H);
    CHECK_CUDA(cudaGetLastError());
}

// Scatter-gather specific vocab rows into L2-pinned shortlist slots:
// For each i in [0, count): dst_w[slots[i]] = src_w[toks[i]], dst_s[slots[i]] = src_s[toks[i]], dst_map[slots[i]] = toks[i].
__global__ void scatter_shortlist_rows_kernel(
    const uint8_t* __restrict__ src_w,
    const float* __restrict__ src_s,
    uint8_t* __restrict__ dst_w,
    float* __restrict__ dst_s,
    int32_t* __restrict__ dst_map,
    const int32_t* __restrict__ slots,
    const int32_t* __restrict__ toks,
    int count, int H)
{
    const int i = blockIdx.x;
    if (i >= count) return;
    const int slot = slots[i];
    const int tok = toks[i];
    const int h_u4 = H >> 4;
    const uint4* s_ptr = reinterpret_cast<const uint4*>(src_w + (size_t)tok * H);
    uint4* d_ptr = reinterpret_cast<uint4*>(dst_w + (size_t)slot * H);
    for (int k = threadIdx.x; k < h_u4; k += blockDim.x) {
        d_ptr[k] = s_ptr[k];
    }
    if (threadIdx.x == 0) {
        dst_s[slot] = src_s[tok];
        dst_map[slot] = tok;
    }
}

inline void launch_lm_head_fp8_batch(
    const __nv_bfloat16* X,
    const uint8_t* W_fp8,
    const float* W_scale,
    float* logits,
    int M, int V, int H,
    cudaStream_t stream,
    bool evict_first = true)
{
    if (M == 1) {
        size_t smem = (size_t)H * sizeof(float);
        if (evict_first) {
            detail::lm_head_fp8_batch_kernel<1, true><<<L4_SM_COUNT * 2, 256, smem, stream>>>(
                X, W_fp8, W_scale, logits, 1, V, H);
        } else {
            detail::lm_head_fp8_batch_kernel<1, false><<<L4_SM_COUNT * 2, 256, smem, stream>>>(
                X, W_fp8, W_scale, logits, 1, V, H);
        }
        CHECK_CUDA(cudaGetLastError());
        return;
    }
    // Measured L4 shootout (probe_m8):
    //   - L2-pinned 16K shortlist (evict_first=false): swapped_tc hits 0.0424 ms (791 GB/s, 2.35x faster than batch_no!).
    //   - Full 248K GDDR6 head (evict_first=true): batch_ev hits 2.0420 ms (249 GB/s, beats swapped_tc 2.2095 ms!).
    if (!evict_first && M >= 2 && M <= 8 && (V % 16 == 0) && (H % 128 == 0)) {
        int grid = std::min((V + 63) / 64, L4_SM_COUNT * 4);
        detail::lm_head_fp8_swapped_tc_m8_kernel<false><<<grid, 128, 0, stream>>>(
            X, W_fp8, W_scale, logits, M, V, H);
        CHECK_CUDA(cudaGetLastError());
        return;
    }
    size_t smem = (size_t)8 * H * sizeof(__nv_bfloat16);
    if (evict_first) {
        detail::lm_head_fp8_batch_kernel<8, true><<<L4_SM_COUNT * 2, 256, smem, stream>>>(
            X, W_fp8, W_scale, logits, M, V, H);
    } else {
        detail::lm_head_fp8_batch_kernel<8, false><<<L4_SM_COUNT * 2, 256, smem, stream>>>(
            X, W_fp8, W_scale, logits, M, V, H);
    }
    CHECK_CUDA(cudaGetLastError());
}

inline void launch_scatter_shortlist_rows(
    const uint8_t* src_w,
    const float* src_s,
    uint8_t* dst_w,
    float* dst_s,
    int32_t* dst_map,
    const int32_t* d_slots,
    const int32_t* d_toks,
    int count, int H,
    cudaStream_t stream)
{
    if (count <= 0) return;
    scatter_shortlist_rows_kernel<<<count, 128, 0, stream>>>(
        src_w, src_s, dst_w, dst_s, dst_map, d_slots, d_toks, count, H);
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
    float* scratch_vals,
    int32_t* scratch_ids,
    int32_t* out_id,
    int V,
    cudaStream_t stream)
{
    constexpr int NB = L4_SM_COUNT * 2;
    detail::argmax_stage1_batch_kernel<<<dim3(NB, 1), 256, 0, stream>>>(logits, scratch_vals, scratch_ids, V);
    CHECK_CUDA(cudaGetLastError());
    detail::argmax_stage2_batch_kernel<<<1, 1, 0, stream>>>(scratch_vals, scratch_ids, out_id, NB);
    CHECK_CUDA(cudaGetLastError());
}

inline void launch_argmax_f32_batch(
    const float* logits,
    float* scratch_vals,    // [M * 116]
    int32_t* scratch_ids,   // [M * 116]
    int32_t* out_ids,       // [M]
    int M, int V,
    cudaStream_t stream)
{
    constexpr int NB = L4_SM_COUNT * 2;
    detail::argmax_stage1_batch_kernel<<<dim3(NB, M), 256, 0, stream>>>(logits, scratch_vals, scratch_ids, V);
    CHECK_CUDA(cudaGetLastError());
    detail::argmax_stage2_batch_kernel<<<M, 1, 0, stream>>>(scratch_vals, scratch_ids, out_ids, NB);
    CHECK_CUDA(cudaGetLastError());
}

inline void launch_topk_logits_batch(
    const float* logits,
    const int32_t* vocab_map,
    int32_t* topk_ids,
    float* topk_vals,
    int M, int V, int K,
    cudaStream_t stream,
    int32_t* scratch_part_ids = nullptr,   // [M * 32 * K]
    float* scratch_part_vals = nullptr)    // [M * 32 * K]
{
    if (scratch_part_ids && scratch_part_vals && V >= 4096) {
        constexpr int NC = 32;
        detail::topk_logits_stage1_kernel<<<dim3(NC, M), 256, 0, stream>>>(
            logits, scratch_part_ids, scratch_part_vals, V, K, NC);
        CHECK_CUDA(cudaGetLastError());
        detail::topk_logits_stage2_kernel<<<M, 256, 0, stream>>>(
            scratch_part_ids, scratch_part_vals, vocab_map, topk_ids, topk_vals, NC * K, K);
        CHECK_CUDA(cudaGetLastError());
    } else {
        detail::topk_logits_batch_kernel<<<M, 256, 0, stream>>>(logits, vocab_map, topk_ids, topk_vals, V, K);
        CHECK_CUDA(cudaGetLastError());
    }
}

} // namespace l4
