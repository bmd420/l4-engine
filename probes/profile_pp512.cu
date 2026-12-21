// probes/profile_pp512.cu
// Standalone per-op cold-L2 profiler for Qwen4-35B-A3B prefill (M=512, M=1024, M=2048) on NVIDIA L4 (sm_89).
// Measures exact contribution of MoE gate_up/act/down/reduce, GDN conv1d/seq/TC-chunk32,
// QSA baseline/FA2-TC/indexer, DFlash2 materialize_ctx_kv, FP8 block-128 dense TC GEMMs,
// mHC projections + elementwise, and lm_head FP8 / NVFP4-28K shortlist.
#include "core/cuda_utils.cuh"
#include "core/dflash2_weights.hpp"
#include "kernels/dflash2_drafter.cuh"
#include "kernels/gdn_linear_attn.cuh"
#include "kernels/gemm_bf16.cuh"
#include "kernels/gemm_fp8_b128.cuh"
#include "kernels/lm_head.cuh"
#include "kernels/mhc.cuh"
#include "kernels/nvfp4_moe.cuh"
#include "kernels/qsa_sparse_attn.cuh"
#include "kernels/rmsnorm.cuh"

#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace l4;

__global__ void l2_ro_flush_kernel(const uint4* __restrict__ p, size_t n, uint32_t* sink) {
    uint32_t acc = 0;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        uint4 v = p[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0xDEADBEEFu && threadIdx.x == 0) *sink = acc;
}

template <typename F>
static float time_cold(int warmup, int iters, const uint4* d_flush, size_t flush_u4, uint32_t* d_sink, cudaStream_t s, F&& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    CHECK_CUDA(cudaStreamSynchronize(s));
    cudaEvent_t e0, e1;
    CHECK_CUDA(cudaEventCreate(&e0));
    CHECK_CUDA(cudaEventCreate(&e1));
    float tot = 0.0f;
    for (int i = 0; i < iters; ++i) {
        l2_ro_flush_kernel<<<116, 256, 0, s>>>(d_flush, flush_u4, d_sink);
        CHECK_CUDA(cudaEventRecord(e0, s));
        fn();
        CHECK_CUDA(cudaEventRecord(e1, s));
        CHECK_CUDA(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
        tot += ms;
    }
    CHECK_CUDA(cudaEventDestroy(e0));
    CHECK_CUDA(cudaEventDestroy(e1));
    return tot / (float)iters;
}

static void run_m(int M, const uint4* d_flush, size_t flush_u4, uint32_t* d_sink) {
    cudaStream_t s = 0;
    std::printf("\n=== PP%d COLD-L2 PER-OP BREAKDOWN (40 layers = 30 GDN + 10 QSA) ===\n", M);

    // Allocate synthetic tensors matching Qwen4-35B-A3B exact dims
    __nv_bfloat16 *dx, *dout, *d_gu, *d_inter, *d_dn, *d_sh, *d_qkv, *d_cw, *d_cs, *d_core, *d_y8k, *d_y4k, *d_y2k;
    float *d_a, *d_b, *d_A, *d_dt, *d_st, *d_sg, *d_sw, *d_tw;
    int32_t *d_tids, *d_stoks, *d_spairs, *d_nt;
    MoEExpertTask* d_tasks;
    uint8_t *d_guw, *d_gus, *d_dnw, *d_dns, *d_fp8_8k2k, *d_fp8_2k4k, *d_fp8_256_8k;
    float *d_gus2, *d_dns2, *d_sc_8k2k, *d_sc_2k4k, *d_sc_256_8k;

    CHECK_CUDA(cudaMalloc(&dx, (size_t)M * 2048 * 2));
    CHECK_CUDA(cudaMalloc(&dout, (size_t)M * 2048 * 2));
    CHECK_CUDA(cudaMalloc(&d_gu, (size_t)M * 8 * 1024 * 2));
    CHECK_CUDA(cudaMalloc(&d_inter, (size_t)M * 8 * 512 * 2));
    CHECK_CUDA(cudaMalloc(&d_dn, (size_t)M * 8 * 2048 * 2));
    CHECK_CUDA(cudaMalloc(&d_sh, (size_t)M * 2048 * 2));
    CHECK_CUDA(cudaMalloc(&d_qkv, (size_t)M * 8192 * 2));
    CHECK_CUDA(cudaMalloc(&d_cw, (size_t)8192 * 4 * 2));
    CHECK_CUDA(cudaMalloc(&d_cs, (size_t)3 * 8192 * 2));
    CHECK_CUDA(cudaMalloc(&d_core, (size_t)M * 4096 * 2));
    CHECK_CUDA(cudaMalloc(&d_y8k, (size_t)M * 8192 * 2));
    CHECK_CUDA(cudaMalloc(&d_y4k, (size_t)M * 4096 * 2));
    CHECK_CUDA(cudaMalloc(&d_y2k, (size_t)M * 2048 * 2));
    CHECK_CUDA(cudaMalloc(&d_a, (size_t)M * 32 * 4));
    CHECK_CUDA(cudaMalloc(&d_b, (size_t)M * 32 * 4));
    CHECK_CUDA(cudaMalloc(&d_A, 32 * 4));
    CHECK_CUDA(cudaMalloc(&d_dt, 32 * 4));
    CHECK_CUDA(cudaMalloc(&d_st, (size_t)32 * 128 * 128 * 4));
    CHECK_CUDA(cudaMalloc(&d_sg, (size_t)M * 4));
    CHECK_CUDA(cudaMalloc(&d_sw, (size_t)M * 8 * 4));
    CHECK_CUDA(cudaMalloc(&d_tw, (size_t)M * 8 * 4));
    CHECK_CUDA(cudaMalloc(&d_tids, (size_t)M * 8 * 4));
    CHECK_CUDA(cudaMalloc(&d_stoks, (size_t)M * 8 * 4));
    CHECK_CUDA(cudaMalloc(&d_spairs, (size_t)M * 8 * 4));
    CHECK_CUDA(cudaMalloc(&d_nt, 4));
    CHECK_CUDA(cudaMalloc(&d_tasks, (size_t)M * 8 * sizeof(MoEExpertTask)));
    CHECK_CUDA(cudaMalloc(&d_guw, (size_t)256 * 1024 * 1024));
    CHECK_CUDA(cudaMalloc(&d_gus, (size_t)256 * 1024 * 128));
    CHECK_CUDA(cudaMalloc(&d_gus2, (size_t)256 * 2 * 4));
    CHECK_CUDA(cudaMalloc(&d_dnw, (size_t)256 * 2048 * 256));
    CHECK_CUDA(cudaMalloc(&d_dns, (size_t)256 * 2048 * 32));
    CHECK_CUDA(cudaMalloc(&d_dns2, (size_t)256 * 4));
    CHECK_CUDA(cudaMalloc(&d_fp8_8k2k, (size_t)8192 * 2048));
    CHECK_CUDA(cudaMalloc(&d_sc_8k2k, (size_t)64 * 16 * 4));
    CHECK_CUDA(cudaMalloc(&d_fp8_2k4k, (size_t)2048 * 4096));
    CHECK_CUDA(cudaMalloc(&d_sc_2k4k, (size_t)16 * 32 * 4));
    CHECK_CUDA(cudaMalloc(&d_fp8_256_8k, (size_t)256 * 8192));
    CHECK_CUDA(cudaMalloc(&d_sc_256_8k, (size_t)2 * 64 * 4));

    // Zero everything then populate uniform random-ish topk expert IDs (0..255)
    std::vector<int32_t> h_tids((size_t)M * 8);
    std::vector<float> h_tw((size_t)M * 8, 0.125f);
    uint32_t rng = 1234567u;
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < 8; ++k) {
            rng = rng * 1664525u + 1013904223u;
            h_tids[(size_t)m * 8 + k] = (int32_t)((rng >> 16) & 255);
        }
    }
    CHECK_CUDA(cudaMemset(dx, 0, (size_t)M * 2048 * 2));
    CHECK_CUDA(cudaMemset(d_qkv, 0, (size_t)M * 8192 * 2));
    CHECK_CUDA(cudaMemset(d_cw, 0, (size_t)8192 * 4 * 2));
    CHECK_CUDA(cudaMemset(d_cs, 0, (size_t)3 * 8192 * 2));
    CHECK_CUDA(cudaMemset(d_a, 0, (size_t)M * 32 * 4));
    CHECK_CUDA(cudaMemset(d_b, 0, (size_t)M * 32 * 4));
    CHECK_CUDA(cudaMemset(d_A, 0, 32 * 4));
    CHECK_CUDA(cudaMemset(d_dt, 0, 32 * 4));
    CHECK_CUDA(cudaMemset(d_st, 0, (size_t)32 * 128 * 128 * 4));
    CHECK_CUDA(cudaMemset(d_guw, 0x11, (size_t)256 * 1024 * 1024));
    CHECK_CUDA(cudaMemset(d_gus, 0x38, (size_t)256 * 1024 * 128));
    CHECK_CUDA(cudaMemset(d_dnw, 0x11, (size_t)256 * 2048 * 256));
    CHECK_CUDA(cudaMemset(d_dns, 0x38, (size_t)256 * 2048 * 32));
    CHECK_CUDA(cudaMemset(d_sg, 0, (size_t)M * 4));
    CHECK_CUDA(cudaMemset(d_sh, 0, (size_t)M * 2048 * 2));
    CHECK_CUDA(cudaMemset(d_fp8_8k2k, 0x38, (size_t)8192 * 2048));
    CHECK_CUDA(cudaMemset(d_fp8_2k4k, 0x38, (size_t)2048 * 4096));
    CHECK_CUDA(cudaMemset(d_fp8_256_8k, 0x38, (size_t)256 * 8192));
    CHECK_CUDA(cudaMemcpy(d_tids, h_tids.data(), h_tids.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_tw, h_tw.data(), h_tw.size() * 4, cudaMemcpyHostToDevice));

    // Build tasks once and inspect num_tasks (shows exact expert-reload amplification!)
    detail::build_moe_tasks_kernel<<<1, 256, 0, s>>>(d_tids, d_tw, d_tasks, d_stoks, d_spairs, d_sw, d_nt, M);
    CHECK_CUDA(cudaStreamSynchronize(s));
    int32_t h_nt = 0;
    CHECK_CUDA(cudaMemcpy(&h_nt, d_nt, 4, cudaMemcpyDeviceToHost));
    std::printf("  [MoE tasks] M=%d pairs=%d -> num_tasks=%d (cap=16 -> %.2fx of 256 unique experts!)\n",
                M, M * 8, h_nt, h_nt / 256.0);

    float t_build = time_cold(2, 10, d_flush, flush_u4, d_sink, s, [&]() {
        detail::build_moe_tasks_kernel<<<1, 256, 0, s>>>(d_tids, d_tw, d_tasks, d_stoks, d_spairs, d_sw, d_nt, M);
    });
    float t_gu = time_cold(2, 6, d_flush, flush_u4, d_sink, s, [&]() {
        detail::nvfp4_mma_moe_prefill_kernel<true, false><<<L4_SM_COUNT * 4, 128, 0, s>>>(
            dx, d_guw, d_gus, d_gus2, d_tasks, d_nt, d_stoks, d_spairs, d_sw, d_gu, 1024, 2048);
    });
    float t_act = time_cold(2, 10, d_flush, flush_u4, d_sink, s, [&]() {
        int n8 = M * 8 * (512 >> 3);
        detail::moe_gate_up_act_prefill_kernel<<<(n8 + 255) / 256, 256, 0, s>>>(d_gu, d_inter, M * 8, 512);
    });
    float t_dn = time_cold(2, 6, d_flush, flush_u4, d_sink, s, [&]() {
        detail::nvfp4_mma_moe_prefill_kernel<false, true><<<L4_SM_COUNT * 4, 128, 0, s>>>(
            d_inter, d_dnw, d_dns, d_dns2, d_tasks, d_nt, d_stoks, d_spairs, d_sw, d_dn, 2048, 512);
    });
    float t_red = time_cold(2, 10, d_flush, flush_u4, d_sink, s, [&]() {
        int n8 = M * (2048 >> 3);
        detail::moe_reduce_prefill_kernel<<<(n8 + 255) / 256, 256, 0, s>>>(d_dn, d_sh, d_sg, dout, M, 2048);
    });
    float t_gdn_conv = time_cold(2, 10, d_flush, flush_u4, d_sink, s, [&]() {
        dim3 cgrid((8192 / 8 + 255) / 256, (M + 15) / 16);
        detail::gdn_causal_conv1d_silu_prefill_kernel<<<cgrid, 256, 0, s>>>(d_qkv, d_cw, d_cs, d_y8k, M, 8192);
        detail::gdn_conv_state_update_prefill_kernel<<<(8192 / 8 + 255) / 256, 256, 0, s>>>(d_qkv, d_cs, M, 8192);
    });
    float t_gdn_rec = time_cold(2, 6, d_flush, flush_u4, d_sink, s, [&]() {
        detail::gdn_recurrent_step_kernel<<<dim3(4, 32), 128, 0, s>>>(d_qkv, d_a, d_b, d_A, d_dt, d_st, d_core, M, true);
    });
    float t_gdn_tc = time_cold(2, 6, d_flush, flush_u4, d_sink, s, [&]() {
        detail::gdn_chunk32_tc_prefill_kernel<<<dim3(4, 32), 128, 0, s>>>(d_qkv, d_a, d_b, d_A, d_dt, d_st, d_core, M);
    });
    FP8Block128Weight w8k{d_fp8_8k2k, d_sc_8k2k, 8192, 2048};
    FP8Block128Weight w2k4k{d_fp8_2k4k, d_sc_2k4k, 2048, 4096};
    FP8Block128Weight wmhc{d_fp8_256_8k, d_sc_256_8k, 256, 8192};
    uint8_t* d_xq = nullptr; float *d_sx = nullptr, *d_sk = nullptr;
    CHECK_CUDA(cudaMalloc(&d_xq, (size_t)M * 10240));
    CHECK_CUDA(cudaMalloc(&d_sx, (size_t)M * 80 * 4));
    CHECK_CUDA(cudaMalloc(&d_sk, (size_t)8 * M * 512 * 4));
    FP8PrefillScratch fp8_sc{d_xq, d_sx, d_sk, (size_t)M * 10240, (size_t)M * 80, (size_t)8 * M * 512};

    __nv_bfloat16 *d_bf16_w = nullptr, *d_norm_w = nullptr;
    float* d_bf16_out = nullptr;
    CHECK_CUDA(cudaMalloc(&d_bf16_w, (size_t)32 * 8192 * 2));
    CHECK_CUDA(cudaMalloc(&d_norm_w, (size_t)8192 * 2));
    CHECK_CUDA(cudaMalloc(&d_bf16_out, (size_t)M * 32 * 4));
    CHECK_CUDA(cudaMemset(d_bf16_w, 0, (size_t)32 * 8192 * 2));
    CHECK_CUDA(cudaMemset(d_norm_w, 0, (size_t)8192 * 2));

    float t_fp8_8k = time_cold(2, 8, d_flush, flush_u4, d_sink, s, [&]() {
        launch_gemm_fp8_b128(dx, w8k, d_y8k, M, s, 1.0f, true, &fp8_sc);
    });
    float t_fp8_out = time_cold(2, 8, d_flush, flush_u4, d_sink, s, [&]() {
        launch_gemm_fp8_b128(d_core, w2k4k, d_y2k, M, s, 1.0f, true, &fp8_sc);
    });
    float t_mhc_d = time_cold(2, 8, d_flush, flush_u4, d_sink, s, [&]() {
        launch_gemm_fp8_b128(d_qkv, wmhc, d_y2k, M, s, 1.0f, true, &fp8_sc);
    });
    float t_bf16_inj = time_cold(2, 8, d_flush, flush_u4, d_sink, s, [&]() {
        launch_gemm_bf16_f32out(d_qkv, d_bf16_w, d_bf16_out, M, 4, 8192, s, 0.25f);
    });
    float t_bf16_ab = time_cold(2, 8, d_flush, flush_u4, d_sink, s, [&]() {
        launch_gemm_bf16_f32out(dx, d_bf16_w, d_bf16_out, M, 32, 2048, s, 1.0f);
    });
    float t_bf16_shg = time_cold(2, 8, d_flush, flush_u4, d_sink, s, [&]() {
        launch_gemm_bf16_f32out(dx, d_bf16_w, d_bf16_out, M, 1, 2048, s, 1.0f);
    });
    float t_hcnorm = time_cold(2, 8, d_flush, flush_u4, d_sink, s, [&]() {
        launch_rmsnorm_grouped(d_qkv, d_norm_w, d_y8k, M, 8192, 2048, true, 1e-6f, s);
    });
    float t_hc_inj_norm = time_cold(2, 8, d_flush, flush_u4, d_sink, s, [&]() {
        launch_hc_inject_and_norm(d_qkv, dout, d_sg, d_norm_w, d_y8k, M, 2048, 4, 1e-6f, s);
    });
    float t_hc_mix_mean = time_cold(2, 8, d_flush, flush_u4, d_sink, s, [&]() {
        detail::hc_mix_mean_bf16_kernel<<<(M * 256 + 255) / 256, 256, 0, s>>>(d_qkv, d_y8k, dout, M, 2048, 4);
    });

    // QSA prefill: baseline scalar vs FA2 TC (Flat BF16 & Flat NVFP4) + Indexer (FP8 K, max_groups=2048)
    __nv_bfloat16 *d_qq, *d_qg, *d_qout, *d_iq;
    uint8_t *d_kk_bf, *d_vv_bf, *d_kk_w, *d_kk_s, *d_vv_w, *d_vv_s, *d_idx_k;
    float *d_idx_ks, *d_idx_sc;
    int32_t *d_sel_g;
    constexpr int IDX_G = 2048, BUDGET = 512;
    CHECK_CUDA(cudaMalloc(&d_qq, (size_t)M * 16 * 256 * 2));
    CHECK_CUDA(cudaMalloc(&d_qg, (size_t)M * 16 * 256 * 2));
    CHECK_CUDA(cudaMalloc(&d_qout, (size_t)M * 16 * 256 * 2));
    CHECK_CUDA(cudaMalloc(&d_kk_bf, (size_t)M * 2 * 256 * 2));
    CHECK_CUDA(cudaMalloc(&d_vv_bf, (size_t)M * 2 * 256 * 2));
    CHECK_CUDA(cudaMalloc(&d_kk_w, (size_t)M * 2 * 128));
    CHECK_CUDA(cudaMalloc(&d_kk_s, (size_t)M * 2 * 16));
    CHECK_CUDA(cudaMalloc(&d_vv_w, (size_t)M * 2 * 128));
    CHECK_CUDA(cudaMalloc(&d_vv_s, (size_t)M * 2 * 16));
    CHECK_CUDA(cudaMalloc(&d_iq, (size_t)QSA_IDX_SCORE_TILE * 4 * 128 * 2));
    CHECK_CUDA(cudaMalloc(&d_idx_k, (size_t)IDX_G * 128));
    CHECK_CUDA(cudaMalloc(&d_idx_ks, (size_t)IDX_G * 4));
    CHECK_CUDA(cudaMalloc(&d_idx_sc, (size_t)QSA_IDX_SCORE_TILE * IDX_G * 4));
    CHECK_CUDA(cudaMalloc(&d_sel_g, (size_t)M * BUDGET * 4));
    CHECK_CUDA(cudaMemset(d_qq, 0, (size_t)M * 16 * 256 * 2));
    CHECK_CUDA(cudaMemset(d_qg, 0, (size_t)M * 16 * 256 * 2));
    CHECK_CUDA(cudaMemset(d_kk_bf, 0, (size_t)M * 2 * 256 * 2));
    CHECK_CUDA(cudaMemset(d_vv_bf, 0, (size_t)M * 2 * 256 * 2));
    CHECK_CUDA(cudaMemset(d_kk_w, 0x11, (size_t)M * 2 * 128));
    CHECK_CUDA(cudaMemset(d_kk_s, 0x38, (size_t)M * 2 * 16));
    CHECK_CUDA(cudaMemset(d_vv_w, 0x11, (size_t)M * 2 * 128));
    CHECK_CUDA(cudaMemset(d_vv_s, 0x38, (size_t)M * 2 * 16));
    CHECK_CUDA(cudaMemset(d_iq, 0, (size_t)QSA_IDX_SCORE_TILE * 4 * 128 * 2));
    CHECK_CUDA(cudaMemset(d_idx_k, 0x38, (size_t)IDX_G * 128));
    CHECK_CUDA(cudaMemset(d_idx_ks, 0, (size_t)IDX_G * 4));
    CHECK_CUDA(cudaMemset(d_sel_g, 0, (size_t)M * BUDGET * 4));

    float t_qsa_base_bf16 = time_cold(2, 6, d_flush, flush_u4, d_sink, s, [&]() {
        detail::qsa_flash_decode_stage1_kernel<false><<<dim3(2, 1, M), 256, 0, s>>>(
            d_qq, d_qg, d_kk_bf, nullptr, d_vv_bf, nullptr, d_sel_g,
            nullptr, nullptr, nullptr, d_qout, 0, nullptr, BUDGET, 1);
    });
    float t_qsa_fa2_bf16 = time_cold(2, 6, d_flush, flush_u4, d_sink, s, [&]() {
        detail::qsa_fa2_tc_prefill_kernel<0><<<dim3(16, (M + 15) / 16), 128, 0, s>>>(
            d_qq, d_qg, d_kk_bf, nullptr, d_vv_bf, nullptr, 0, d_qout, 0, M);
    });
    float t_qsa_fa2_nvfp4 = time_cold(2, 6, d_flush, flush_u4, d_sink, s, [&]() {
        detail::qsa_fa2_tc_prefill_kernel<1><<<dim3(16, (M + 15) / 16), 128, 0, s>>>(
            d_qq, d_qg, d_kk_w, d_kk_s, d_vv_w, d_vv_s, 0, d_qout, 0, M);
    });
    float t_qsa_idx = time_cold(2, 6, d_flush, flush_u4, d_sink, s, [&]() {
        detail::indexer_score_and_select_radix_kernel<true><<<QSA_IDX_SCORE_TILE, 256, 0, s>>>(
            d_iq, d_idx_k, d_idx_ks, d_idx_sc, d_sel_g,
            QSA_IDX_SCORE_TILE, IDX_G * 4 - QSA_IDX_SCORE_TILE, nullptr, IDX_G, BUDGET);
    });

    // DFlash2 materialize_ctx_kv (fc [2048x10240] + 5x k/v [256x2048] + norm/rope/ring store)
    __nv_bfloat16 *d_aux, *d_df_k, *d_df_v, *d_df_kr[5], *d_df_vr[5], *d_df_kn;
    uint8_t *d_fc_w, *d_kv_w; float *d_fc_s, *d_kv_s;
    CHECK_CUDA(cudaMalloc(&d_aux, (size_t)M * 10240 * 2));
    CHECK_CUDA(cudaMalloc(&d_df_k, (size_t)M * 256 * 2));
    CHECK_CUDA(cudaMalloc(&d_df_v, (size_t)M * 256 * 2));
    CHECK_CUDA(cudaMalloc(&d_df_kn, 128 * 2));
    CHECK_CUDA(cudaMalloc(&d_fc_w, (size_t)2048 * 10240));
    CHECK_CUDA(cudaMalloc(&d_fc_s, (size_t)16 * 80 * 4));
    CHECK_CUDA(cudaMalloc(&d_kv_w, (size_t)256 * 2048));
    CHECK_CUDA(cudaMalloc(&d_kv_s, (size_t)2 * 16 * 4));
    CHECK_CUDA(cudaMemset(d_aux, 0, (size_t)M * 10240 * 2));
    CHECK_CUDA(cudaMemset(d_df_kn, 0, 128 * 2));
    CHECK_CUDA(cudaMemset(d_fc_w, 0x38, (size_t)2048 * 10240));
    CHECK_CUDA(cudaMemset(d_fc_s, 0, (size_t)16 * 80 * 4));
    CHECK_CUDA(cudaMemset(d_kv_w, 0x38, (size_t)256 * 2048));
    CHECK_CUDA(cudaMemset(d_kv_s, 0, (size_t)2 * 16 * 4));
    for (int l = 0; l < 5; ++l) {
        CHECK_CUDA(cudaMalloc(&d_df_kr[l], (size_t)2048 * 256 * 2));
        CHECK_CUDA(cudaMalloc(&d_df_vr[l], (size_t)2048 * 256 * 2));
    }
    DFlash2Weights dfw;
    dfw.is_fp8 = true;
    dfw.fc_fp8 = {d_fc_w, d_fc_s, 2048, 10240};
    dfw.hidden_norm = d_norm_w;
    dfw.layers.resize(5);
    for (int l = 0; l < 5; ++l) {
        dfw.layers[l].k_proj_fp8 = {d_kv_w, d_kv_s, 256, 2048};
        dfw.layers[l].v_proj_fp8 = {d_kv_w, d_kv_s, 256, 2048};
        dfw.layers[l].k_norm = d_df_kn;
    }
    float t_df_mat = time_cold(2, 6, d_flush, flush_u4, d_sink, s, [&]() {
        launch_dflash2_materialize_ctx_kv(d_aux, dfw, d_df_kr, d_df_vr, d_y2k, d_df_k, d_df_v, M, 0, s, true, &fp8_sc);
    });

    // lm_head FP8 (V=248320, M=1)
    uint8_t* d_lm_w = nullptr; float *d_lm_s = nullptr, *d_logits = nullptr;
    constexpr int V_FULL = 248320;
    CHECK_CUDA(cudaMalloc(&d_lm_w, (size_t)V_FULL * 2048));
    CHECK_CUDA(cudaMalloc(&d_lm_s, (size_t)V_FULL * 4));
    CHECK_CUDA(cudaMalloc(&d_logits, (size_t)V_FULL * 4));
    CHECK_CUDA(cudaMemset(d_lm_w, 0x38, (size_t)V_FULL * 2048));
    CHECK_CUDA(cudaMemset(d_lm_s, 0, (size_t)V_FULL * 4));
    float t_lm_m1 = time_cold(2, 6, d_flush, flush_u4, d_sink, s, [&]() {
        launch_lm_head_fp8(dx, d_lm_w, d_lm_s, d_logits, V_FULL, 2048, s);
    });

    std::printf("  build_tasks : %.4f ms (x40 = %6.2f ms)\n", t_build, t_build * 40);
    std::printf("  moe_gate_up : %.4f ms (x40 = %6.2f ms)\n", t_gu, t_gu * 40);
    std::printf("  moe_act     : %.4f ms (x40 = %6.2f ms)\n", t_act, t_act * 40);
    std::printf("  moe_down    : %.4f ms (x40 = %6.2f ms)\n", t_dn, t_dn * 40);
    std::printf("  moe_reduce  : %.4f ms (x40 = %6.2f ms)\n", t_red, t_red * 40);
    std::printf("  gdn_conv1d  : %.4f ms (x30 = %6.2f ms)\n", t_gdn_conv, t_gdn_conv * 30);
    std::printf("  gdn_seq     : %.4f ms (x30 = %6.2f ms)\n", t_gdn_rec, t_gdn_rec * 30);
    std::printf("  gdn_tc32    : %.4f ms (x30 = %6.2f ms)  [%.2fx vs seq]\n", t_gdn_tc, t_gdn_tc * 30, t_gdn_rec / t_gdn_tc);
    std::printf("  qsa_base_bf : %.4f ms (x10 = %6.2f ms)\n", t_qsa_base_bf16, t_qsa_base_bf16 * 10);
    std::printf("  qsa_fa2_bf  : %.4f ms (x10 = %6.2f ms)  [%.2fx vs base]\n", t_qsa_fa2_bf16, t_qsa_fa2_bf16 * 10, t_qsa_base_bf16 / t_qsa_fa2_bf16);
    std::printf("  qsa_fa2_fp4 : %.4f ms (x10 = %6.2f ms)\n", t_qsa_fa2_nvfp4, t_qsa_fa2_nvfp4 * 10);
    std::printf("  qsa_idx16   : %.4f ms (tile=16, G=2048)\n", t_qsa_idx);
    std::printf("  df2_mat_kv  : %.4f ms (x1  = %6.2f ms)\n", t_df_mat, t_df_mat);
    std::printf("  fp8 8kx2k   : %.4f ms (x40 = %6.2f ms)\n", t_fp8_8k, t_fp8_8k * 40);
    std::printf("  fp8 2kx4k   : %.4f ms (x40 = %6.2f ms)\n", t_fp8_out, t_fp8_out * 40);
    std::printf("  fp8 mhc256  : %.4f ms (x80 = %6.2f ms)\n", t_mhc_d, t_mhc_d * 80);
    std::printf("  bf16 inj4x8k: %.4f ms (x80 = %6.2f ms)\n", t_bf16_inj, t_bf16_inj * 80);
    std::printf("  bf16 ab32x2k: %.4f ms (x60 = %6.2f ms)\n", t_bf16_ab, t_bf16_ab * 60);
    std::printf("  bf16 shg1x2k: %.4f ms (x40 = %6.2f ms)\n", t_bf16_shg, t_bf16_shg * 40);
    std::printf("  hc_norm 8k  : %.4f ms (x81 = %6.2f ms)\n", t_hcnorm, t_hcnorm * 81);
    std::printf("  hc_inj_norm : %.4f ms (x79 = %6.2f ms)\n", t_hc_inj_norm, t_hc_inj_norm * 79);
    std::printf("  hc_mix_mean : %.4f ms (x81 = %6.2f ms)\n", t_hc_mix_mean, t_hc_mix_mean * 81);
    std::printf("  lm_head_m1  : %.4f ms (248K FP8)\n", t_lm_m1);
    double sum_tc = (t_build + t_gu + t_act + t_dn + t_red) * 40 + (t_gdn_conv + t_gdn_tc) * 30 +
                    t_qsa_fa2_bf16 * 10 + t_df_mat +
                    (t_fp8_8k + t_fp8_out) * 40 + t_mhc_d * 80 + t_bf16_inj * 80 + t_bf16_ab * 60 +
                    t_bf16_shg * 40 + t_hc_inj_norm * 79 + t_hc_mix_mean * 81 + t_lm_m1;
    std::printf("  ACCOUNTED(TC): %6.2f ms (%.1f tok/s ceiling from these ops)\n", sum_tc, M / (sum_tc / 1000.0));

    CHECK_CUDA(cudaFree(d_lm_w)); CHECK_CUDA(cudaFree(d_lm_s)); CHECK_CUDA(cudaFree(d_logits));
    CHECK_CUDA(cudaFree(d_aux)); CHECK_CUDA(cudaFree(d_df_k)); CHECK_CUDA(cudaFree(d_df_v));
    CHECK_CUDA(cudaFree(d_df_kn)); CHECK_CUDA(cudaFree(d_fc_w)); CHECK_CUDA(cudaFree(d_fc_s));
    CHECK_CUDA(cudaFree(d_kv_w)); CHECK_CUDA(cudaFree(d_kv_s));
    for (int l = 0; l < 5; ++l) { CHECK_CUDA(cudaFree(d_df_kr[l])); CHECK_CUDA(cudaFree(d_df_vr[l])); }
    CHECK_CUDA(cudaFree(d_qq)); CHECK_CUDA(cudaFree(d_qg)); CHECK_CUDA(cudaFree(d_qout));
    CHECK_CUDA(cudaFree(d_kk_bf)); CHECK_CUDA(cudaFree(d_vv_bf));
    CHECK_CUDA(cudaFree(d_kk_w)); CHECK_CUDA(cudaFree(d_kk_s)); CHECK_CUDA(cudaFree(d_vv_w)); CHECK_CUDA(cudaFree(d_vv_s));
    CHECK_CUDA(cudaFree(d_iq)); CHECK_CUDA(cudaFree(d_idx_k)); CHECK_CUDA(cudaFree(d_idx_ks));
    CHECK_CUDA(cudaFree(d_idx_sc)); CHECK_CUDA(cudaFree(d_sel_g));
    CHECK_CUDA(cudaFree(d_xq)); CHECK_CUDA(cudaFree(d_sx)); CHECK_CUDA(cudaFree(d_sk));
    CHECK_CUDA(cudaFree(d_bf16_w)); CHECK_CUDA(cudaFree(d_norm_w)); CHECK_CUDA(cudaFree(d_bf16_out));

    CHECK_CUDA(cudaFree(dx)); CHECK_CUDA(cudaFree(dout)); CHECK_CUDA(cudaFree(d_gu)); CHECK_CUDA(cudaFree(d_inter));
    CHECK_CUDA(cudaFree(d_dn)); CHECK_CUDA(cudaFree(d_sh)); CHECK_CUDA(cudaFree(d_qkv)); CHECK_CUDA(cudaFree(d_cw));
    CHECK_CUDA(cudaFree(d_cs)); CHECK_CUDA(cudaFree(d_core)); CHECK_CUDA(cudaFree(d_y8k)); CHECK_CUDA(cudaFree(d_y4k));
    CHECK_CUDA(cudaFree(d_y2k)); CHECK_CUDA(cudaFree(d_a)); CHECK_CUDA(cudaFree(d_b)); CHECK_CUDA(cudaFree(d_A));
    CHECK_CUDA(cudaFree(d_dt)); CHECK_CUDA(cudaFree(d_st)); CHECK_CUDA(cudaFree(d_sg)); CHECK_CUDA(cudaFree(d_sw));
    CHECK_CUDA(cudaFree(d_tw)); CHECK_CUDA(cudaFree(d_tids)); CHECK_CUDA(cudaFree(d_stoks)); CHECK_CUDA(cudaFree(d_spairs));
    CHECK_CUDA(cudaFree(d_nt)); CHECK_CUDA(cudaFree(d_tasks)); CHECK_CUDA(cudaFree(d_guw)); CHECK_CUDA(cudaFree(d_gus));
    CHECK_CUDA(cudaFree(d_gus2)); CHECK_CUDA(cudaFree(d_dnw)); CHECK_CUDA(cudaFree(d_dns)); CHECK_CUDA(cudaFree(d_dns2));
    CHECK_CUDA(cudaFree(d_fp8_8k2k)); CHECK_CUDA(cudaFree(d_sc_8k2k)); CHECK_CUDA(cudaFree(d_fp8_2k4k));
    CHECK_CUDA(cudaFree(d_sc_2k4k)); CHECK_CUDA(cudaFree(d_fp8_256_8k)); CHECK_CUDA(cudaFree(d_sc_256_8k));
}

int main() {
    size_t flush_bytes = 64ULL * 1024 * 1024;
    uint4* d_flush = nullptr; uint32_t* d_sink = nullptr;
    CHECK_CUDA(cudaMalloc(&d_flush, flush_bytes));
    CHECK_CUDA(cudaMemset(d_flush, 0x55, flush_bytes));
    CHECK_CUDA(cudaMalloc(&d_sink, 4));
    run_m(512, d_flush, flush_bytes / 16, d_sink);
    run_m(1024, d_flush, flush_bytes / 16, d_sink);
    run_m(2048, d_flush, flush_bytes / 16, d_sink);
    CHECK_CUDA(cudaFree(d_flush)); CHECK_CUDA(cudaFree(d_sink));
    return 0;
}
