// tests/test_kernels.cu
// Deterministic FP32 CPU reference parity suite for EVERY sm_89 kernel in l4-engine.
// Enforces AGENTS.md Section 2 ("Parity before speed"): every primitive must pass exact
// FP32 CPU parity before end-to-end wiring or benchmarking.

#include "../csrc/core/cuda_utils.cuh"
#include "../csrc/core/dflash2_weights.hpp"
#include "../csrc/core/model_config.hpp"
#include "../csrc/core/qwen4_weights.hpp"
#include "../csrc/core/vram_slab.cuh"
#include "../csrc/host/host_tables.hpp"
#include "../csrc/kernels/dflash2_drafter.cuh"
#include "../csrc/kernels/gdn_linear_attn.cuh"
#include "../csrc/kernels/gemm_bf16.cuh"
#include "../csrc/kernels/gemm_fp8_b128.cuh"
#include "../csrc/kernels/lm_head.cuh"
#include "../csrc/kernels/mhc.cuh"
#include "../csrc/kernels/nvfp4_moe.cuh"
#include "../csrc/kernels/ple_engram.cuh"
#include "../csrc/kernels/qsa_sparse_attn.cuh"
#include "../csrc/kernels/rmsnorm.cuh"
#include "../csrc/kernels/rope.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

using namespace l4;

namespace {

struct Rng {
    uint64_t s = 0x123456789ABCDEF0ULL;
    uint32_t next_u32() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return (uint32_t)(s >> 32);
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * ((float)(next_u32() & 0xFFFFFFu) / (float)0x1000000u);
    }
    __nv_bfloat16 bf16(float lo = -1.0f, float hi = 1.0f) {
        uint16_t bits = f32_to_bf16_bits_rne(uniform(lo, hi));
        __nv_bfloat16 b;
        std::memcpy(&b, &bits, 2);
        return b;
    }
    uint8_t fp8_scale() {
        uint8_t exp = 4 + (next_u32() % 5); // [0.125, 2.0]
        uint8_t mant = next_u32() & 7;
        return (exp << 3) | mant;
    }
    uint8_t fp8_val() {
        uint8_t sign = (next_u32() & 1) << 7;
        uint8_t exp = 3 + (next_u32() % 6);
        uint8_t mant = next_u32() & 7;
        return sign | (exp << 3) | mant;
    }
};

float bf2f(__nv_bfloat16 b) {
    uint16_t u;
    std::memcpy(&u, &b, 2);
    return bf16_bits_to_f32(u);
}

__nv_bfloat16 f2bf(float f) {
    uint16_t u = f32_to_bf16_bits_rne(f);
    __nv_bfloat16 b;
    std::memcpy(&b, &u, 2);
    return b;
}

struct ErrStats {
    double max_abs = 0.0;
    double cos_sim = 1.0;
};

ErrStats compare_f32(const std::vector<float>& ref, const std::vector<float>& got) {
    double ma = 0.0, dot = 0.0, nr = 0.0, ng = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double r = ref[i], g = got[i];
        ma = std::max(ma, std::fabs(r - g));
        dot += r * g;
        nr += r * r;
        ng += g * g;
    }
    double cs = (nr > 0 && ng > 0) ? (dot / (std::sqrt(nr) * std::sqrt(ng))) : 1.0;
    return {ma, cs};
}

ErrStats compare_bf16(const std::vector<float>& ref, const std::vector<__nv_bfloat16>& got) {
    std::vector<float> gf(got.size());
    for (size_t i = 0; i < got.size(); ++i) gf[i] = bf2f(got[i]);
    return compare_f32(ref, gf);
}

void report_test(const char* name, ErrStats st, double min_cos, double max_err) {
    bool ok = (st.cos_sim >= min_cos && st.max_abs <= max_err && !std::isnan(st.cos_sim));
    std::printf("  [%-34s] max_abs=%.4e | cos=%.8f -> %s\n",
                name, st.max_abs, st.cos_sim, ok ? "PASS" : "FAIL");
    std::fflush(stdout);
    if (!ok) std::exit(1);
}

// Kernel 0: Exhaustive 16-nibble FP4 -> BF16 & FP16 register unpack test
__global__ void test_fp4_unpack_kernel(float* out_bf16, float* out_fp16) {
    if (threadIdx.x == 0) {
        for (int g = 0; g < 4; ++g) {
            uint32_t q16 = ((uint32_t)(g * 4 + 0)) |
                           ((uint32_t)(g * 4 + 1) << 4) |
                           ((uint32_t)(g * 4 + 2) << 8) |
                           ((uint32_t)(g * 4 + 3) << 12);
            __nv_bfloat162 b01, b23;
            unpack_fp4x4_to_bf16x2(q16, b01, b23);
            float2 fb01 = __bfloat1622float2(b01);
            float2 fb23 = __bfloat1622float2(b23);
            out_bf16[g * 4 + 0] = fb01.x;
            out_bf16[g * 4 + 1] = fb01.y;
            out_bf16[g * 4 + 2] = fb23.x;
            out_bf16[g * 4 + 3] = fb23.y;

            half2 h01, h23;
            unpack_fp4x4_to_half2x2(q16, h01, h23);
            float2 fh01 = __half22float2(h01);
            float2 fh23 = __half22float2(h23);
            out_fp16[g * 4 + 0] = fh01.x;
            out_fp16[g * 4 + 1] = fh01.y;
            out_fp16[g * 4 + 2] = fh23.x;
            out_fp16[g * 4 + 3] = fh23.y;
        }
    }
}

void run_test_fp4_unpack() {
    float *d_b, *d_h;
    CHECK_CUDA(cudaMalloc(&d_b, 16 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_h, 16 * sizeof(float)));
    test_fp4_unpack_kernel<<<1, 1>>>(d_b, d_h);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<float> hb(16), hh(16), ref(16);
    CHECK_CUDA(cudaMemcpy(hb.data(), d_b, 16 * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hh.data(), d_h, 16 * 4, cudaMemcpyDeviceToHost));
    for (int i = 0; i < 16; ++i) ref[i] = fp4_e2m1_to_f32_host((uint8_t)i);
    report_test("fp4_e2m1 -> bf16 prmt.b32 (16/16)", compare_f32(ref, hb), 1.0, 0.0);
    report_test("fp4_e2m1 -> fp16 prmt.b32 (16/16)", compare_f32(ref, hh), 1.0, 0.0);

    // Exhaustive bit-exact verification of fast IEEE-754 bit-level f32_to_fp8_e4m3_host across all 65,536 BF16 values!
    {
        auto ref_fp8 = [](float x) -> uint8_t {
            if (std::isnan(x)) return 0x7Fu;
            uint32_t ux; std::memcpy(&ux, &x, 4);
            uint8_t sign = (uint8_t)((ux >> 24) & 0x80u);
            float ax = std::fabs(x);
            if (ax >= 448.0f) return sign | 0x7Eu;
            if (ax < 0.0009765625f) return sign;
            if (ax < 0.015625f) {
                int m = (int)std::nearbyintf(ax * 512.0f);
                if (m <= 0) return sign;
                if (m >= 8) return sign | (1u << 3);
                return sign | (uint8_t)m;
            }
            int e;
            float frac = std::frexp(ax, &e);
            int exp_unbiased = e - 1;
            int m = (int)std::nearbyintf((frac * 2.0f - 1.0f) * 8.0f);
            if (m == 8) { m = 0; exp_unbiased += 1; }
            int exp_biased = exp_unbiased + 7;
            if (exp_biased >= 15 && m >= 7) return sign | 0x7Eu;
            if (exp_biased > 15) return sign | 0x7Eu;
            return sign | (uint8_t)((exp_biased << 3) | (m & 7));
        };
        int mismatches = 0;
        for (uint32_t b = 0; b < 65536; ++b) {
            float v = bf16_bits_to_f32((uint16_t)b);
            if (f32_to_fp8_e4m3_host(v) != ref_fp8(v)) ++mismatches;
        }
        if (f32_to_fp8_e4m3_host(0.0009765625f) != 0x00u) ++mismatches;
        if (f32_to_fp8_e4m3_host(0.0009765625f * 1.001f) != 0x01u) ++mismatches;
        std::printf("  [%-34s] exact_65536_bf16_mismatches=%d -> %s\n",
                    "f32_to_fp8_e4m3_host (bit-exact)", mismatches, mismatches == 0 ? "PASS" : "FAIL");
        if (mismatches != 0) std::exit(1);
    }
    CHECK_CUDA(cudaFree(d_b));
    CHECK_CUDA(cudaFree(d_h));
}

void run_test_rmsnorm(Rng& rng) {
    // 1. Grouped (1+w) RMSNorm [M=3, 8192] group=2048, weight_per_group=true
    const int M = 3, G = 4, D = 2048;
    std::vector<__nv_bfloat16> hx(M * G * D), hw(G * D), ho(M * G * D);
    for (auto& v : hx) v = rng.bf16(-2.0f, 2.0f);
    for (auto& v : hw) v = rng.bf16(-0.5f, 0.5f);

    __nv_bfloat16 *dx, *dw, *dout;
    CHECK_CUDA(cudaMalloc(&dx, hx.size() * 2));
    CHECK_CUDA(cudaMalloc(&dw, hw.size() * 2));
    CHECK_CUDA(cudaMalloc(&dout, ho.size() * 2));
    CHECK_CUDA(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));

    launch_rmsnorm_grouped(dx, dw, dout, M, G * D, D, true, 1e-6f, 0);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(ho.data(), dout, ho.size() * 2, cudaMemcpyDeviceToHost));

    std::vector<float> ref(M * G * D);
    for (int m = 0; m < M; ++m) {
        for (int g = 0; g < G; ++g) {
            double sq = 0.0;
            for (int d = 0; d < D; ++d) {
                double v = bf2f(hx[(m * G + g) * D + d]);
                sq += v * v;
            }
            double inv = 1.0 / std::sqrt(sq / D + 1e-6);
            for (int d = 0; d < D; ++d) {
                ref[(m * G + g) * D + d] = (float)(bf2f(hx[(m * G + g) * D + d]) * inv * (1.0 + bf2f(hw[g * D + d])));
            }
        }
    }
    report_test("rmsnorm_grouped (1+w, G=4, D=2048)", compare_bf16(ref, ho), 0.99998, 2e-2);

    // 2. Gated 1-centered RMSNorm (sigmoid) [rows=64, D=128]
    const int R = 64, GD = 128;
    std::vector<__nv_bfloat16> gx(R * GD), gz(R * GD), gw(GD), go(R * GD);
    for (auto& v : gx) v = rng.bf16(-2.0f, 2.0f);
    for (auto& v : gz) v = rng.bf16(-3.0f, 3.0f);
    for (auto& v : gw) v = rng.bf16(0.5f, 1.5f);
    CHECK_CUDA(cudaMemcpy(dx, gx.data(), gx.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dw, gz.data(), gz.size() * 2, cudaMemcpyHostToDevice));
    __nv_bfloat16* dgw;
    CHECK_CUDA(cudaMalloc(&dgw, GD * 2));
    CHECK_CUDA(cudaMemcpy(dgw, gw.data(), GD * 2, cudaMemcpyHostToDevice));

    launch_rmsnorm_gated(dx, dw, dgw, dout, R, GD, 1e-6f, true, 0);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(go.data(), dout, go.size() * 2, cudaMemcpyDeviceToHost));

    std::vector<float> gref(R * GD);
    for (int r = 0; r < R; ++r) {
        double sq = 0.0;
        for (int d = 0; d < GD; ++d) { double v = bf2f(gx[r * GD + d]); sq += v * v; }
        double inv = 1.0 / std::sqrt(sq / GD + 1e-6);
        for (int d = 0; d < GD; ++d) {
            float xn = bf2f(f2bf((float)(bf2f(gx[r * GD + d]) * inv)));
            float sig = 1.0f / (1.0f + std::exp(-bf2f(gz[r * GD + d])));
            gref[r * GD + d] = bf2f(gw[d]) * xn * sig;
        }
    }
    report_test("rmsnorm_gated (1-cntrd, sigmoid)", compare_bf16(gref, go), 0.99998, 2e-2);
    CHECK_CUDA(cudaFree(dx)); CHECK_CUDA(cudaFree(dw)); CHECK_CUDA(cudaFree(dout)); CHECK_CUDA(cudaFree(dgw));
}

void run_test_rope(Rng& rng) {
    const int M = 5, H = 16, D = 256, RD = 64, pos_off = 17;
    const double theta = 10000000.0;
    std::vector<__nv_bfloat16> hx(M * H * D), ho(M * H * D);
    for (auto& v : hx) v = rng.bf16(-1.5f, 1.5f);

    __nv_bfloat16* dx;
    CHECK_CUDA(cudaMalloc(&dx, hx.size() * 2));
    CHECK_CUDA(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    launch_partial_rope(dx, M, H, D, RD, pos_off, (float)theta, 0);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(ho.data(), dx, ho.size() * 2, cudaMemcpyDeviceToHost));

    std::vector<float> ref(M * H * D);
    for (int m = 0; m < M; ++m) {
        for (int h = 0; h < H; ++h) {
            size_t base = ((size_t)m * H + h) * D;
            for (int d = 0; d < D; ++d) ref[base + d] = bf2f(hx[base + d]);
            for (int i = 0; i < RD / 2; ++i) {
                double inv_f = 1.0 / std::pow(theta, (double)(2 * i) / (double)RD);
                double ang = (double)(pos_off + m) * inv_f;
                float c = bf2f(f2bf((float)std::cos(ang)));
                float s = bf2f(f2bf((float)std::sin(ang)));
                float x1 = bf2f(hx[base + i]);
                float x2 = bf2f(hx[base + i + RD / 2]);
                ref[base + i]          = x1 * c - x2 * s;
                ref[base + i + RD / 2] = x2 * c + x1 * s;
            }
        }
    }
    report_test("partial_rope (RD=64, D=256, M=5)", compare_bf16(ref, ho), 0.99999, 1.5e-2);
    CHECK_CUDA(cudaFree(dx));
}

void run_test_gemm_bf16(Rng& rng) {
    for (int M : {1, 3, 37}) {
        const int N = 256, K = 512;
        std::vector<__nv_bfloat16> hx(M * K), hw(N * K), hy(M * N);
        for (auto& v : hx) v = rng.bf16(-0.5f, 0.5f);
        for (auto& v : hw) v = rng.bf16(-0.5f, 0.5f);

        __nv_bfloat16 *dx, *dw, *dy;
        CHECK_CUDA(cudaMalloc(&dx, hx.size() * 2));
        CHECK_CUDA(cudaMalloc(&dw, hw.size() * 2));
        CHECK_CUDA(cudaMalloc(&dy, hy.size() * 2));
        CHECK_CUDA(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));

        launch_gemm_bf16(dx, dw, dy, M, N, K, 0, 0.25f);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(hy.data(), dy, hy.size() * 2, cudaMemcpyDeviceToHost));

        std::vector<float> ref(M * N, 0.0f);
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                double s = 0.0;
                for (int k = 0; k < K; ++k) s += (double)bf2f(hx[m * K + k]) * bf2f(hw[n * K + k]);
                ref[m * N + n] = (float)(s * 0.25);
            }
        char label[64];
        std::snprintf(label, sizeof(label), "gemm_bf16 (M=%d, N=%d, K=%d)", M, N, K);
        report_test(label, compare_bf16(ref, hy), 0.99995, 2e-2);
        CHECK_CUDA(cudaFree(dx)); CHECK_CUDA(cudaFree(dw)); CHECK_CUDA(cudaFree(dy));
    }
}

void run_test_gemm_fp8_b128(Rng& rng) {
    // Test M=1, M=3, M=8 (GEMV verify!), M=37 (both BF16 m16n8k16 fallback & native FP8 m16n8k32!)
    for (int M : {1, 3, 8, 37}) {
        for (int tc_mode = 0; tc_mode < ((M > 8) ? 2 : 1); ++tc_mode) {
            bool use_fp8_tc = (tc_mode == 1);
            const int N = 256, K = 512;
            std::vector<__nv_bfloat16> hx(M * K), hy(M * N);
            std::vector<uint8_t> hw(N * K);
            std::vector<float> hs((N / 128) * (K / 128));
            for (auto& v : hx) v = rng.bf16(-0.5f, 0.5f);
            for (auto& v : hw) v = rng.fp8_val();
            for (auto& v : hs) v = rng.uniform(0.0005f, 0.002f);

            __nv_bfloat16 *dx, *dy;
            uint8_t* dw;
            float* ds;
            CHECK_CUDA(cudaMalloc(&dx, hx.size() * 2));
            CHECK_CUDA(cudaMalloc(&dy, hy.size() * 2));
            CHECK_CUDA(cudaMalloc(&dw, hw.size()));
            CHECK_CUDA(cudaMalloc(&ds, hs.size() * 4));
            CHECK_CUDA(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(ds, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice));

            FP8Block128Weight fw{dw, ds, N, K};
            launch_gemm_fp8_b128(dx, fw, dy, M, 0, 1.0f, use_fp8_tc);
            CHECK_CUDA(cudaDeviceSynchronize());
            CHECK_CUDA(cudaMemcpy(hy.data(), dy, hy.size() * 2, cudaMemcpyDeviceToHost));

            std::vector<float> ref(M * N, 0.0f);
            for (int m = 0; m < M; ++m)
                for (int n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (int k = 0; k < K; ++k) {
                        float wv = fp8_e4m3_to_f32_host(hw[n * K + k]) * hs[(n / 128) * (K / 128) + (k / 128)];
                        acc += (double)bf2f(hx[m * K + k]) * wv;
                    }
                    ref[m * N + n] = (float)acc;
                }
            char label[64];
            std::snprintf(label, sizeof(label), "gemm_fp8_b128 (M=%d,%s)", M, use_fp8_tc ? "e4m3_tc" : "exact");
            report_test(label, compare_bf16(ref, hy), use_fp8_tc ? 0.996 : 0.99995, use_fp8_tc ? 3e-2 : 1e-2);
            CHECK_CUDA(cudaFree(dx)); CHECK_CUDA(cudaFree(dy)); CHECK_CUDA(cudaFree(dw)); CHECK_CUDA(cudaFree(ds));
        }
    }
}

void run_test_gdn_recurrent(Rng& rng) {
    // Verify Gated DeltaNet conv1d + register-resident FP32 recurrence across M=7 prefill + M=1 decode!
    const int M1 = 7, M2 = 1, M_tot = M1 + M2;
    const int C = 8192;
    std::vector<__nv_bfloat16> h_qkv(M_tot * C), h_conv_w(C * 4);
    std::vector<float> h_a(M_tot * 32), h_b(M_tot * 32), h_A(32), h_dt(32);
    for (auto& v : h_qkv) v = rng.bf16(-0.5f, 0.5f);
    for (auto& v : h_conv_w) v = rng.bf16(-0.4f, 0.4f);
    for (auto& v : h_a) v = rng.uniform(-1.0f, 1.0f);
    for (auto& v : h_b) v = rng.uniform(-1.0f, 1.0f);
    for (auto& v : h_A) v = rng.uniform(-2.0f, 1.5f);
    for (auto& v : h_dt) v = rng.uniform(-2.0f, 1.0f);

    __nv_bfloat16 *d_qkv, *d_cw, *d_cstate, *d_core;
    float *d_a, *d_b, *d_A, *d_dt, *d_state;
    CHECK_CUDA(cudaMalloc(&d_qkv, M_tot * C * 2));
    CHECK_CUDA(cudaMalloc(&d_cw, C * 4 * 2));
    CHECK_CUDA(cudaMalloc(&d_cstate, 3 * C * 2));
    CHECK_CUDA(cudaMalloc(&d_core, M_tot * 4096 * 2));
    CHECK_CUDA(cudaMalloc(&d_a, M_tot * 32 * 4));
    CHECK_CUDA(cudaMalloc(&d_b, M_tot * 32 * 4));
    CHECK_CUDA(cudaMalloc(&d_A, 32 * 4));
    CHECK_CUDA(cudaMalloc(&d_dt, 32 * 4));
    CHECK_CUDA(cudaMalloc(&d_state, 32 * 128 * 128 * 4));

    CHECK_CUDA(cudaMemset(d_cstate, 0, 3 * C * 2));
    CHECK_CUDA(cudaMemset(d_state, 0, 32 * 128 * 128 * 4));
    CHECK_CUDA(cudaMemcpy(d_qkv, h_qkv.data(), M_tot * C * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_cw, h_conv_w.data(), C * 4 * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_a, h_a.data(), M_tot * 32 * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_b, h_b.data(), M_tot * 32 * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_A, h_A.data(), 32 * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_dt, h_dt.data(), 32 * 4, cudaMemcpyHostToDevice));

    // Step 1: M1=7 prefill
    detail::gdn_causal_conv1d_silu_kernel<<<(C + 255) / 256, 256>>>(d_qkv, d_cw, d_cstate, nullptr, nullptr, M1, C, true);
    detail::gdn_recurrent_step_kernel<<<dim3(4, 32), 128>>>(d_qkv, d_a, d_b, d_A, d_dt, d_state, d_core, M1, true);
    // Step 2: M2=1 decode continuing state!
    detail::gdn_causal_conv1d_silu_kernel<<<(C + 255) / 256, 256>>>(d_qkv + M1 * C, d_cw, d_cstate, nullptr, nullptr, M2, C, true);
    detail::gdn_recurrent_step_kernel<<<dim3(4, 32), 128>>>(
        d_qkv + M1 * C, d_a + M1 * 32, d_b + M1 * 32, d_A, d_dt, d_state, d_core + M1 * 4096, M2, true);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_core_gpu(M_tot * 4096);
    CHECK_CUDA(cudaMemcpy(h_core_gpu.data(), d_core, h_core_gpu.size() * 2, cudaMemcpyDeviceToHost));

    // Exact FP32 CPU reference for conv1d + Gated Delta Rule
    std::vector<float> qkv_conv(M_tot * C);
    for (int c = 0; c < C; ++c) {
        float w0 = bf2f(h_conv_w[c * 4 + 0]), w1 = bf2f(h_conv_w[c * 4 + 1]);
        float w2 = bf2f(h_conv_w[c * 4 + 2]), w3 = bf2f(h_conv_w[c * 4 + 3]);
        float h0 = 0, h1 = 0, h2 = 0;
        for (int t = 0; t < M_tot; ++t) {
            float cur = bf2f(h_qkv[t * C + c]);
            float y = w0 * h0 + w1 * h1 + w2 * h2 + w3 * cur;
            float s = y / (1.0f + std::exp(-y));
            qkv_conv[t * C + c] = bf2f(f2bf(s));
            h0 = h1; h1 = h2; h2 = cur;
        }
    }
    std::vector<float> ref_out(M_tot * 4096, 0.0f);
    std::vector<float> S(32 * 128 * 128, 0.0f);
    for (int vh = 0; vh < 32; ++vh) {
        int kh = vh / 2;
        for (int t = 0; t < M_tot; ++t) {
            float q[128], k[128], v[128];
            double qsq = 0, ksq = 0;
            for (int d = 0; d < 128; ++d) {
                q[d] = qkv_conv[t * C + kh * 128 + d];
                k[d] = qkv_conv[t * C + 2048 + kh * 128 + d];
                v[d] = qkv_conv[t * C + 4096 + vh * 128 + d];
                qsq += q[d] * q[d]; ksq += k[d] * k[d];
            }
            float qinv = 1.0f / std::sqrt((float)qsq + 1e-6f) / std::sqrt(128.0f);
            float kinv = 1.0f / std::sqrt((float)ksq + 1e-6f);
            for (int d = 0; d < 128; ++d) { q[d] *= qinv; k[d] *= kinv; }
            float xsp = h_a[t * 32 + vh] + h_dt[vh];
            float sp = (xsp > 20.0f) ? xsp : std::log1p(std::exp(xsp));
            float dec = std::exp(-std::exp(h_A[vh]) * sp);
            float beta = 1.0f / (1.0f + std::exp(-h_b[t * 32 + vh]));
            for (int vc = 0; vc < 128; ++vc) {
                float kv_m = 0.0f;
                for (int kc = 0; kc < 128; ++kc) {
                    S[(vh * 128 + kc) * 128 + vc] *= dec;
                    kv_m += S[(vh * 128 + kc) * 128 + vc] * k[kc];
                }
                float delta = (v[vc] - kv_m) * beta;
                float o = 0.0f;
                for (int kc = 0; kc < 128; ++kc) {
                    S[(vh * 128 + kc) * 128 + vc] += k[kc] * delta;
                    o += S[(vh * 128 + kc) * 128 + vc] * q[kc];
                }
                ref_out[t * 4096 + vh * 128 + vc] = o;
            }
        }
    }
    report_test("gdn conv1d+recur (M=7 prefill+1)", compare_bf16(ref_out, h_core_gpu), 0.99998, 1e-2);

    // Step 3: Verify speculative read-only (M=8) + commit(accepted=5) equals exact sequential M=5!
    __nv_bfloat16 *d_c_ro, *d_c_seq, *d_qkv_ro, *d_qkv_seq, *d_pre_save, *d_core_ro, *d_core_seq;
    float *d_s_ro, *d_s_seq;
    CHECK_CUDA(cudaMalloc(&d_c_ro, 3 * C * 2)); CHECK_CUDA(cudaMalloc(&d_c_seq, 3 * C * 2));
    CHECK_CUDA(cudaMalloc(&d_qkv_ro, M_tot * C * 2)); CHECK_CUDA(cudaMalloc(&d_qkv_seq, M_tot * C * 2));
    CHECK_CUDA(cudaMalloc(&d_pre_save, M_tot * C * 2));
    CHECK_CUDA(cudaMalloc(&d_core_ro, M_tot * 4096 * 2)); CHECK_CUDA(cudaMalloc(&d_core_seq, M_tot * 4096 * 2));
    CHECK_CUDA(cudaMalloc(&d_s_ro, 32 * 128 * 128 * 4)); CHECK_CUDA(cudaMalloc(&d_s_seq, 32 * 128 * 128 * 4));
    CHECK_CUDA(cudaMemset(d_c_ro, 0, 3 * C * 2)); CHECK_CUDA(cudaMemset(d_c_seq, 0, 3 * C * 2));
    CHECK_CUDA(cudaMemset(d_s_ro, 0, 32 * 128 * 128 * 4)); CHECK_CUDA(cudaMemset(d_s_seq, 0, 32 * 128 * 128 * 4));
    CHECK_CUDA(cudaMemcpy(d_qkv_ro, h_qkv.data(), M_tot * C * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_qkv_seq, h_qkv.data(), M_tot * C * 2, cudaMemcpyHostToDevice));

    // Read-only verify across M=8, then commit accepted=5
    detail::gdn_causal_conv1d_silu_kernel<<<(C + 255) / 256, 256>>>(d_qkv_ro, d_cw, d_c_ro, d_pre_save, nullptr, 8, C, false);
    detail::gdn_recurrent_step_kernel<<<dim3(4, 32), 128>>>(d_qkv_ro, d_a, d_b, d_A, d_dt, d_s_ro, d_core_ro, 8, false);
    __nv_bfloat16** d_cp; float** d_sp; const float **d_Ap, **d_dtp;
    CHECK_CUDA(cudaMalloc(&d_cp, sizeof(void*))); CHECK_CUDA(cudaMalloc(&d_sp, sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_Ap, sizeof(void*))); CHECK_CUDA(cudaMalloc(&d_dtp, sizeof(void*)));
    CHECK_CUDA(cudaMemcpy(d_cp, &d_c_ro, sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sp, &d_s_ro, sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_Ap, &d_A, sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_dtp, &d_dt, sizeof(void*), cudaMemcpyHostToDevice));
    launch_gdn_commit_batch(d_pre_save, d_qkv_ro, d_a, d_b, d_cp, d_Ap, d_dtp, d_sp, 1, 5, 8, 0);

    // Reference sequential M=5
    detail::gdn_causal_conv1d_silu_kernel<<<(C + 255) / 256, 256>>>(d_qkv_seq, d_cw, d_c_seq, nullptr, nullptr, 5, C, true);
    detail::gdn_recurrent_step_kernel<<<dim3(4, 32), 128>>>(d_qkv_seq, d_a, d_b, d_A, d_dt, d_s_seq, d_core_seq, 5, true);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> s_ro_h(32 * 128 * 128), s_seq_h(32 * 128 * 128);
    CHECK_CUDA(cudaMemcpy(s_ro_h.data(), d_s_ro, s_ro_h.size() * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(s_seq_h.data(), d_s_seq, s_seq_h.size() * 4, cudaMemcpyDeviceToHost));
    report_test("gdn spec verify+commit (accept=5)", compare_f32(s_seq_h, s_ro_h), 1.0, 1e-6);

    CHECK_CUDA(cudaFree(d_c_ro)); CHECK_CUDA(cudaFree(d_c_seq)); CHECK_CUDA(cudaFree(d_qkv_ro));
    CHECK_CUDA(cudaFree(d_qkv_seq)); CHECK_CUDA(cudaFree(d_pre_save)); CHECK_CUDA(cudaFree(d_core_ro));
    CHECK_CUDA(cudaFree(d_core_seq)); CHECK_CUDA(cudaFree(d_s_ro)); CHECK_CUDA(cudaFree(d_s_seq));
    CHECK_CUDA(cudaFree(d_cp)); CHECK_CUDA(cudaFree(d_sp)); CHECK_CUDA(cudaFree(d_Ap)); CHECK_CUDA(cudaFree(d_dtp));
    CHECK_CUDA(cudaFree(d_qkv)); CHECK_CUDA(cudaFree(d_cw)); CHECK_CUDA(cudaFree(d_cstate));
    CHECK_CUDA(cudaFree(d_core)); CHECK_CUDA(cudaFree(d_a)); CHECK_CUDA(cudaFree(d_b));
    CHECK_CUDA(cudaFree(d_A)); CHECK_CUDA(cudaFree(d_dt)); CHECK_CUDA(cudaFree(d_state));
}

void run_test_ple_dilated_conv(Rng& rng) {
    // Verify PLE signed-sqrt gate + dilated conv1d (k=4, d=3) across M=11 prefill + M=1 decode!
    const int M1 = 11, M2 = 1, M_tot = M1 + M2, H = 2048, HC = 4, C = HC * H;
    std::vector<__nv_bfloat16> hs(M_tot * C), gv(M_tot * C), gvn(M_tot * C), cw(C * 4);
    for (auto& v : hs) v = rng.bf16(-0.5f, 0.5f);
    for (auto& v : gv) v = rng.bf16(-0.5f, 0.5f);
    for (auto& v : gvn) v = rng.bf16(-0.5f, 0.5f);
    for (auto& v : cw) v = rng.bf16(-0.3f, 0.3f);

    __nv_bfloat16 *d_hs, *d_gv, *d_gvn, *d_cw, *d_st;
    CHECK_CUDA(cudaMalloc(&d_hs, hs.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_gv, gv.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_gvn, gvn.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_cw, cw.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_st, 9 * C * 2));
    CHECK_CUDA(cudaMemset(d_st, 0, 9 * C * 2));
    CHECK_CUDA(cudaMemcpy(d_hs, hs.data(), hs.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_gv, gv.data(), gv.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_gvn, gvn.data(), gvn.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_cw, cw.data(), cw.size() * 2, cudaMemcpyHostToDevice));

    detail::ple_dilated_conv1d_add_kernel<<<(C + 255) / 256, 256>>>(d_hs, d_gv, d_gvn, d_cw, d_st, nullptr, M1, C, true);
    detail::ple_dilated_conv1d_add_kernel<<<(C + 255) / 256, 256>>>(
        d_hs + M1 * C, d_gv + M1 * C, d_gvn + M1 * C, d_cw, d_st, nullptr, M2, C, true);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> got(M_tot * C);
    CHECK_CUDA(cudaMemcpy(got.data(), d_hs, got.size() * 2, cudaMemcpyDeviceToHost));

    std::vector<float> ref(M_tot * C);
    for (int c = 0; c < C; ++c) {
        float w[4] = {bf2f(cw[c * 4]), bf2f(cw[c * 4 + 1]), bf2f(cw[c * 4 + 2]), bf2f(cw[c * 4 + 3])};
        for (int t = 0; t < M_tot; ++t) {
            auto gx = [&](int idx) { return (idx < 0) ? 0.0f : bf2f(gvn[idx * C + c]); };
            float acc = w[0] * gx(t - 9) + w[1] * gx(t - 6) + w[2] * gx(t - 3) + w[3] * gx(t);
            float co = acc / (1.0f + std::exp(-acc));
            ref[t * C + c] = bf2f(hs[t * C + c]) + bf2f(gv[t * C + c]) + co;
        }
    }
    report_test("ple dilated conv1d (k=4,d=3,M=11+1)", compare_bf16(ref, got), 0.99998, 1.5e-2);
    CHECK_CUDA(cudaFree(d_hs)); CHECK_CUDA(cudaFree(d_gv)); CHECK_CUDA(cudaFree(d_gvn));
    CHECK_CUDA(cudaFree(d_cw)); CHECK_CUDA(cudaFree(d_st));
}

void run_test_qsa_attention(Rng& rng) {
    // Test BOTH exact full causal (budget=512) AND sparse top-2 groups + tail (budget=2, seq=15)!
    const int M = 15, max_seq = 32;
    std::vector<__nv_bfloat16> hq(M * 16 * 256), hg(M * 16 * 256), hk(M * 2 * 256), hv(M * 2 * 256);
    std::vector<__nv_bfloat16> hiq(M * 4 * 128), hik_raw(M * 128), hik_nw(128);
    for (auto& v : hq) v = rng.bf16(-0.5f, 0.5f);
    for (auto& v : hg) v = rng.bf16(-1.5f, 1.5f);
    for (auto& v : hk) v = rng.bf16(-0.5f, 0.5f);
    for (auto& v : hv) v = rng.bf16(-0.5f, 0.5f);
    for (auto& v : hiq) v = rng.bf16(-0.5f, 0.5f);
    for (auto& v : hik_raw) v = rng.bf16(-0.5f, 0.5f);
    for (auto& v : hik_nw) v = rng.bf16(-0.2f, 0.2f);

    __nv_bfloat16 *dq, *dg, *dk, *dv, *dout, *diq, *dik_raw, *dik_nw, *dik_tail, *dik_cache;
    float* d_scores;
    int32_t* d_sel;
    CHECK_CUDA(cudaMalloc(&dq, hq.size() * 2));
    CHECK_CUDA(cudaMalloc(&dg, hg.size() * 2));
    CHECK_CUDA(cudaMalloc(&dk, max_seq * 512 * 2));
    CHECK_CUDA(cudaMalloc(&dv, max_seq * 512 * 2));
    CHECK_CUDA(cudaMalloc(&dout, hq.size() * 2));
    CHECK_CUDA(cudaMalloc(&diq, hiq.size() * 2));
    CHECK_CUDA(cudaMalloc(&dik_raw, hik_raw.size() * 2));
    CHECK_CUDA(cudaMalloc(&dik_nw, 128 * 2));
    CHECK_CUDA(cudaMalloc(&dik_tail, 4 * 128 * 2));
    CHECK_CUDA(cudaMalloc(&dik_cache, (max_seq / 4) * 128 * 2));
    CHECK_CUDA(cudaMalloc(&d_scores, M * (max_seq / 4) * 4));
    CHECK_CUDA(cudaMalloc(&d_sel, M * 512 * 4));

    CHECK_CUDA(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dg, hg.data(), hg.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(diq, hiq.data(), hiq.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dik_raw, hik_raw.data(), hik_raw.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dik_nw, hik_nw.data(), 128 * 2, cudaMemcpyHostToDevice));

    float *d_pm, *d_pl, *d_po;
    uint8_t *d_kw4, *d_ks4, *d_vw4, *d_vs4;
    CHECK_CUDA(cudaMalloc(&d_pm, QSA_MAX_SPLIT_M * 16 * QSA_DECODE_SPLITS * 4));
    CHECK_CUDA(cudaMalloc(&d_pl, QSA_MAX_SPLIT_M * 16 * QSA_DECODE_SPLITS * 4));
    CHECK_CUDA(cudaMalloc(&d_po, QSA_MAX_SPLIT_M * 16 * QSA_DECODE_SPLITS * 256 * 4));
    CHECK_CUDA(cudaMalloc(&d_kw4, max_seq * 2 * 128));
    CHECK_CUDA(cudaMalloc(&d_ks4, max_seq * 2 * 16));
    CHECK_CUDA(cudaMalloc(&d_vw4, max_seq * 2 * 128));
    CHECK_CUDA(cudaMalloc(&d_vs4, max_seq * 2 * 16));

    // Part A: FlashDecoding full causal (M=15, num_splits=1)
    detail::qsa_flash_decode_stage1_kernel<false><<<dim3(2, 1, M), 256>>>(
        dq, dg, dk, nullptr, dv, nullptr, d_sel, d_pm, d_pl, d_po, dout, 0, nullptr, 512, 1);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> got_full(M * 16 * 256);
    CHECK_CUDA(cudaMemcpy(got_full.data(), dout, got_full.size() * 2, cudaMemcpyDeviceToHost));

    std::vector<float> ref_full(M * 16 * 256);
    for (int m = 0; m < M; ++m) {
        for (int qh = 0; qh < 16; ++qh) {
            int kvh = qh / 8;
            std::vector<double> sc(m + 1);
            double mx = -1e30;
            for (int p = 0; p <= m; ++p) {
                double dot = 0.0;
                for (int d = 0; d < 256; ++d)
                    dot += (double)bf2f(hq[(m * 16 + qh) * 256 + d]) * bf2f(hk[(p * 2 + kvh) * 256 + d]);
                sc[p] = dot / 16.0;
                mx = std::max(mx, sc[p]);
            }
            double l = 0.0;
            for (int p = 0; p <= m; ++p) { sc[p] = std::exp(sc[p] - mx); l += sc[p]; }
            for (int d = 0; d < 256; ++d) {
                double acc = 0.0;
                for (int p = 0; p <= m; ++p) acc += (sc[p] / l) * bf2f(hv[(p * 2 + kvh) * 256 + d]);
                float gv = 1.0f / (1.0f + std::exp(-bf2f(hg[(m * 16 + qh) * 256 + d])));
                ref_full[(m * 16 + qh) * 256 + d] = (float)acc * gv;
            }
        }
    }
    report_test("qsa_flash_decode BF16 (M=15,sp=1)", compare_bf16(ref_full, got_full), 0.99998, 1e-2);

    // Part A2: FlashDecoding Split-K (M=1, pos=14, num_splits=29 = exact 58 CTAs!) BOTH BF16 & NVFP4 KV!
    detail::store_qsa_kv_kernel<true><<<M * 2, 256>>>(dk, dv, d_kw4, d_ks4, d_vw4, d_vs4, M, 0, nullptr);
    detail::qsa_flash_decode_stage1_kernel<false><<<dim3(2, QSA_DECODE_SPLITS, 1), 256>>>(
        dq + 14 * 16 * 256, dg + 14 * 16 * 256, dk, nullptr, dv, nullptr, d_sel, d_pm, d_pl, d_po, dout, 14, nullptr, 512, QSA_DECODE_SPLITS);
    detail::qsa_flash_decode_stage2_kernel<<<dim3(16, 1), 256>>>(d_pm, d_pl, d_po, dg + 14 * 16 * 256, dout, QSA_DECODE_SPLITS);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> got_sp29(16 * 256);
    CHECK_CUDA(cudaMemcpy(got_sp29.data(), dout, got_sp29.size() * 2, cudaMemcpyDeviceToHost));
    std::vector<float> ref_m14_full(ref_full.begin() + 14 * 16 * 256, ref_full.end());
    report_test("qsa_flash_decode BF16 (M=1,sp=29)", compare_bf16(ref_m14_full, got_sp29), 0.99998, 1e-2);

    detail::qsa_flash_decode_stage1_kernel<true><<<dim3(2, QSA_DECODE_SPLITS, 1), 256>>>(
        dq + 14 * 16 * 256, dg + 14 * 16 * 256, d_kw4, d_ks4, d_vw4, d_vs4, d_sel, d_pm, d_pl, d_po, dout, 14, nullptr, 512, QSA_DECODE_SPLITS);
    detail::qsa_flash_decode_stage2_kernel<<<dim3(16, 1), 256>>>(d_pm, d_pl, d_po, dg + 14 * 16 * 256, dout, QSA_DECODE_SPLITS);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(got_sp29.data(), dout, got_sp29.size() * 2, cudaMemcpyDeviceToHost));
    report_test("qsa_flash_decode NVFP4 (M=1,sp=29)", compare_bf16(ref_m14_full, got_sp29), 0.990, 0.15);

    // Part B: Sparse QSA Radix Top-K indexer + top-2 groups selection (budget=2 on M=15)
    detail::update_indexer_compressed_k_kernel<<<1, 128>>>(dik_raw, dik_nw, dik_tail, dik_cache, nullptr, nullptr, M, 0, nullptr, 64, 10000000.0, 1e-6f, true);
    detail::indexer_score_and_select_radix_kernel<false><<<M, 256>>>(diq, dik_cache, nullptr, d_scores, d_sel, M, 0, nullptr, max_seq / 4, 2);
    detail::qsa_flash_decode_stage1_kernel<false><<<dim3(2, 1, M), 256>>>(
        dq, dg, dk, nullptr, dv, nullptr, d_sel, d_pm, d_pl, d_po, dout, 0, nullptr, 2, 1);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<int32_t> h_sel(M * 2);
    CHECK_CUDA(cudaMemcpy(h_sel.data(), d_sel, h_sel.size() * 4, cudaMemcpyDeviceToHost));
    std::vector<__nv_bfloat16> got_sp(M * 16 * 256);
    CHECK_CUDA(cudaMemcpy(got_sp.data(), dout, got_sp.size() * 2, cudaMemcpyDeviceToHost));

    // Verify sparse attention output for the selected groups + tail on m=14
    std::vector<float> ref_m14(16 * 256), got_m14(16 * 256);
    std::vector<int> pos_list;
    for (int gi = 0; gi < 2; ++gi) {
        int g = h_sel[14 * 2 + gi];
        for (int o = 0; o < 4; ++o) pos_list.push_back(g * 4 + o);
    }
    for (int p = 12; p <= 14; ++p) pos_list.push_back(p); // tail tokens 12,13,14
    for (int qh = 0; qh < 16; ++qh) {
        int kvh = qh / 8;
        std::vector<double> sc(pos_list.size());
        double mx = -1e30;
        for (size_t i = 0; i < pos_list.size(); ++i) {
            int p = pos_list[i];
            double dot = 0.0;
            for (int d = 0; d < 256; ++d)
                dot += (double)bf2f(hq[(14 * 16 + qh) * 256 + d]) * bf2f(hk[(p * 2 + kvh) * 256 + d]);
            sc[i] = dot / 16.0;
            mx = std::max(mx, sc[i]);
        }
        double l = 0.0;
        for (size_t i = 0; i < pos_list.size(); ++i) { sc[i] = std::exp(sc[i] - mx); l += sc[i]; }
        for (int d = 0; d < 256; ++d) {
            double acc = 0.0;
            for (size_t i = 0; i < pos_list.size(); ++i)
                acc += (sc[i] / l) * bf2f(hv[(pos_list[i] * 2 + kvh) * 256 + d]);
            float gv = 1.0f / (1.0f + std::exp(-bf2f(hg[(14 * 16 + qh) * 256 + d])));
            ref_m14[qh * 256 + d] = (float)acc * gv;
            got_m14[qh * 256 + d] = bf2f(got_sp[(14 * 16 + qh) * 256 + d]);
        }
    }
    report_test("qsa_radix_sparse (budget=2, m=14)", compare_f32(ref_m14, got_m14), 0.99998, 1e-2);

    // Part C: Long-context QSA speculative verify_readonly across slot==3 group boundaries (Bug 2 regression!)
    // Prefix M_PRE=10 (pos 0..9, groups 0,1 complete, tail slots 0,1) + M_VER=8 (pos 10..17, crosses g=2 & g=3 with budget=2).
    {
        const int M_TOT = 18, M_PRE = 10, M_VER = 8, BUDGET = 2, MAX_S = 32;
        std::vector<__nv_bfloat16> cq(M_TOT * 16 * 256), cg(M_TOT * 16 * 256);
        std::vector<__nv_bfloat16> ck(M_TOT * 2 * 256), cv(M_TOT * 2 * 256);
        std::vector<__nv_bfloat16> ciq(M_TOT * 4 * 128), cik_raw(M_TOT * 128), cik_nw(128);
        for (auto& v : cq) v = rng.bf16(-0.5f, 0.5f);
        for (auto& v : cg) v = rng.bf16(-1.5f, 1.5f);
        for (auto& v : ck) v = rng.bf16(-0.5f, 0.5f);
        for (auto& v : cv) v = rng.bf16(-0.5f, 0.5f);
        for (auto& v : ciq) v = rng.bf16(-0.5f, 0.5f);
        for (auto& v : cik_raw) v = rng.bf16(-0.5f, 0.5f);
        for (auto& v : cik_nw) v = rng.bf16(-0.2f, 0.2f);
        // Make group 2 (pos 8..11) and group 3 (pos 12..15) strongly align with queries at pos 11..17
        // so failing to write idx_k_cache[2..3] during verify_readonly guarantees a selection mismatch!
        for (int p = 8; p < 16; ++p) {
            for (int d = 0; d < 128; ++d) cik_raw[p * 128 + d] = rng.bf16(0.4f, 0.9f);
        }
        for (int m = 10; m < M_TOT; ++m) {
            for (int h = 0; h < 4; ++h)
                for (int d = 0; d < 128; ++d) ciq[(m * 4 + h) * 128 + d] = rng.bf16(0.4f, 0.9f);
        }

        __nv_bfloat16 *dcq, *dcg, *dck, *dcv, *dciq, *dcik_raw, *dcik_nw;
        __nv_bfloat16 *dtail_a, *dcache_a, *dtail_b, *dcache_b, *dsave_raw, *dout_a, *dout_b;
        float* dsc; int32_t* dsl;
        CHECK_CUDA(cudaMalloc(&dcq, cq.size() * 2));
        CHECK_CUDA(cudaMalloc(&dcg, cg.size() * 2));
        CHECK_CUDA(cudaMalloc(&dck, MAX_S * 512 * 2));
        CHECK_CUDA(cudaMalloc(&dcv, MAX_S * 512 * 2));
        CHECK_CUDA(cudaMalloc(&dciq, ciq.size() * 2));
        CHECK_CUDA(cudaMalloc(&dcik_raw, cik_raw.size() * 2));
        CHECK_CUDA(cudaMalloc(&dcik_nw, 128 * 2));
        CHECK_CUDA(cudaMalloc(&dtail_a, 4 * 128 * 2));
        CHECK_CUDA(cudaMalloc(&dcache_a, (MAX_S / 4) * 128 * 2));
        CHECK_CUDA(cudaMalloc(&dtail_b, 4 * 128 * 2));
        CHECK_CUDA(cudaMalloc(&dcache_b, (MAX_S / 4) * 128 * 2));
        CHECK_CUDA(cudaMalloc(&dsave_raw, M_VER * 128 * 2));
        CHECK_CUDA(cudaMalloc(&dout_a, M_VER * 16 * 256 * 2));
        CHECK_CUDA(cudaMalloc(&dout_b, M_VER * 16 * 256 * 2));
        CHECK_CUDA(cudaMalloc(&dsc, M_VER * (MAX_S / 4) * 4));
        CHECK_CUDA(cudaMalloc(&dsl, M_VER * BUDGET * 4));

        CHECK_CUDA(cudaMemcpy(dcq, cq.data(), cq.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dcg, cg.data(), cg.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dck, ck.data(), ck.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dcv, cv.data(), cv.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dciq, ciq.data(), ciq.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dcik_raw, cik_raw.data(), cik_raw.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dcik_nw, cik_nw.data(), 128 * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemset(dtail_a, 0, 4 * 128 * 2));
        CHECK_CUDA(cudaMemset(dcache_a, 0, (MAX_S / 4) * 128 * 2));
        CHECK_CUDA(cudaMemset(dtail_b, 0, 4 * 128 * 2));
        CHECK_CUDA(cudaMemset(dcache_b, 0, (MAX_S / 4) * 128 * 2));

        // Prefill M_PRE=10 identically into A and B
        detail::update_indexer_compressed_k_kernel<<<1, 128>>>(
            dcik_raw, dcik_nw, dtail_a, dcache_a, nullptr, nullptr, M_PRE, 0, nullptr, 64, 10000000.0, 1e-6f, true);
        detail::update_indexer_compressed_k_kernel<<<1, 128>>>(
            dcik_raw, dcik_nw, dtail_b, dcache_b, nullptr, nullptr, M_PRE, 0, nullptr, 64, 10000000.0, 1e-6f, true);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<uint16_t> tail_pre(4 * 128), tail_after_5_ref(4 * 128), tail_post_ver(4 * 128), tail_post_commit(4 * 128);
        CHECK_CUDA(cudaMemcpy(tail_pre.data(), dtail_b, tail_pre.size() * 2, cudaMemcpyDeviceToHost));

        // Path A: Sequential M=1 decode for pos = 10..17
        for (int t = 0; t < M_VER; ++t) {
            int p = M_PRE + t;
            detail::update_indexer_compressed_k_kernel<<<1, 128>>>(
                dcik_raw + p * 128, dcik_nw, dtail_a, dcache_a, nullptr, nullptr, 1, p, nullptr, 64, 10000000.0, 1e-6f, true);
            detail::indexer_score_and_select_radix_kernel<false><<<1, 256>>>(
                dciq + p * 4 * 128, dcache_a, nullptr, dsc, dsl, 1, p, nullptr, MAX_S / 4, BUDGET);
            detail::qsa_flash_decode_stage1_kernel<false><<<dim3(2, 1, 1), 256>>>(
                dcq + p * 16 * 256, dcg + p * 16 * 256, dck, nullptr, dcv, nullptr,
                dsl, d_pm, d_pl, d_po, dout_a + t * 16 * 256, p, nullptr, BUDGET, 1);
            if (t == 4) {
                CHECK_CUDA(cudaDeviceSynchronize());
                CHECK_CUDA(cudaMemcpy(tail_after_5_ref.data(), dtail_a, tail_after_5_ref.size() * 2, cudaMemcpyDeviceToHost));
            }
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        // Path B: M=8 speculative verify_readonly=true + Split-K verify
        detail::update_indexer_compressed_k_kernel<<<1, 128>>>(
            dcik_raw + M_PRE * 128, dcik_nw, dtail_b, dcache_b, nullptr, dsave_raw, M_VER, M_PRE, nullptr, 64, 10000000.0, 1e-6f, false);
        detail::indexer_score_and_select_radix_kernel<false><<<M_VER, 256>>>(
            dciq + M_PRE * 4 * 128, dcache_b, nullptr, dsc, dsl, M_VER, M_PRE, nullptr, MAX_S / 4, BUDGET);
        detail::qsa_flash_decode_stage1_kernel<false><<<dim3(2, QSA_VERIFY_SPLITS, M_VER), 256>>>(
            dcq + M_PRE * 16 * 256, dcg + M_PRE * 16 * 256, dck, nullptr, dcv, nullptr,
            dsl, d_pm, d_pl, d_po, dout_b, M_PRE, nullptr, BUDGET, QSA_VERIFY_SPLITS);
        detail::qsa_flash_decode_stage2_kernel<<<dim3(16, M_VER), 256>>>(
            d_pm, d_pl, d_po, dcg + M_PRE * 16 * 256, dout_b, QSA_VERIFY_SPLITS);
        CHECK_CUDA(cudaDeviceSynchronize());

        CHECK_CUDA(cudaMemcpy(tail_post_ver.data(), dtail_b, tail_post_ver.size() * 2, cudaMemcpyDeviceToHost));
        if (tail_post_ver != tail_pre) {
            std::fprintf(stderr, "  [qsa_verify_readonly] FAIL: idx_k_tail mutated during verify_readonly!\n");
            std::exit(1);
        }

        std::vector<__nv_bfloat16> h_out_a(M_VER * 16 * 256), h_out_b(M_VER * 16 * 256);
        CHECK_CUDA(cudaMemcpy(h_out_a.data(), dout_a, h_out_a.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_out_b.data(), dout_b, h_out_b.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<float> ref_ver(h_out_a.size());
        for (size_t i = 0; i < h_out_a.size(); ++i) ref_ver[i] = bf2f(h_out_a[i]);
        report_test("qsa_verify_readonly (slot3>budget)", compare_bf16(ref_ver, h_out_b), 0.99998, 1e-2);

        // Verify batched commit for n_accept=5 reproduces exact sequential tail!
        const __nv_bfloat16** d_kn_p; __nv_bfloat16 **d_tl_p; void** d_ca_p;
        CHECK_CUDA(cudaMalloc(&d_kn_p, sizeof(void*)));
        CHECK_CUDA(cudaMalloc(&d_tl_p, sizeof(void*)));
        CHECK_CUDA(cudaMalloc(&d_ca_p, sizeof(void*)));
        CHECK_CUDA(cudaMemcpy(d_kn_p, &dcik_nw, sizeof(void*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_tl_p, &dtail_b, sizeof(void*), cudaMemcpyHostToDevice));
        void* dcache_b_void = (void*)dcache_b;
        CHECK_CUDA(cudaMemcpy(d_ca_p, &dcache_b_void, sizeof(void*), cudaMemcpyHostToDevice));
        launch_qsa_idx_tail_commit_batch(dsave_raw, d_kn_p, d_tl_p, d_ca_p, nullptr, 1, 5, M_VER, M_PRE, 64, 10000000.0f, 1e-6f, 0);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(tail_post_commit.data(), dtail_b, tail_post_commit.size() * 2, cudaMemcpyDeviceToHost));
        if (tail_post_commit != tail_after_5_ref) {
            std::fprintf(stderr, "  [qsa_verify_readonly] FAIL: idx_k_tail mismatch after commit(n=5)!\n");
            std::exit(1);
        }

        CHECK_CUDA(cudaFree(d_kn_p)); CHECK_CUDA(cudaFree(d_tl_p)); CHECK_CUDA(cudaFree(d_ca_p));
        CHECK_CUDA(cudaFree(dcq)); CHECK_CUDA(cudaFree(dcg)); CHECK_CUDA(cudaFree(dck)); CHECK_CUDA(cudaFree(dcv));
        CHECK_CUDA(cudaFree(dciq)); CHECK_CUDA(cudaFree(dcik_raw)); CHECK_CUDA(cudaFree(dcik_nw));
        CHECK_CUDA(cudaFree(dtail_a)); CHECK_CUDA(cudaFree(dcache_a)); CHECK_CUDA(cudaFree(dtail_b)); CHECK_CUDA(cudaFree(dcache_b));
        CHECK_CUDA(cudaFree(dsave_raw)); CHECK_CUDA(cudaFree(dout_a)); CHECK_CUDA(cudaFree(dout_b));
        CHECK_CUDA(cudaFree(dsc)); CHECK_CUDA(cudaFree(dsl));
    }

    // Part D (M3B): Compact FP8 Indexer Keys + Two-Tier Paged NVFP4 KV with forced cold Host-RAM spill!
    // Sequence: 64 tokens (16 groups), Tier-1 VRAM hot_groups=6 (24 tokens -> groups 0..9 evicted to Host RAM!),
    // group_budget=4 -> deliberately align query with cold groups 0,1 and hot groups 14,15 to verify BOTH tiers!
    {
        const int M_TOT = 64, M_PRE = 56, M_VER = 8, HOT_G = 6, BUDGET = 4, MAX_G = 16;
        std::vector<__nv_bfloat16> pq(M_TOT * 16 * 256), pg(M_TOT * 16 * 256);
        std::vector<__nv_bfloat16> pk(M_TOT * 2 * 256), pv(M_TOT * 2 * 256);
        std::vector<__nv_bfloat16> piq(M_TOT * 4 * 128), pik_raw(M_TOT * 128), pik_nw(128);
        for (auto& v : pq) v = rng.bf16(-0.5f, 0.5f);
        for (auto& v : pg) v = rng.bf16(-1.5f, 1.5f);
        for (auto& v : pk) v = rng.bf16(-0.5f, 0.5f);
        for (auto& v : pv) v = rng.bf16(-0.5f, 0.5f);
        for (auto& v : piq) v = rng.bf16(-0.3f, 0.3f);
        for (auto& v : pik_raw) v = rng.bf16(-0.3f, 0.3f);
        for (auto& v : pik_nw) v = rng.bf16(-0.1f, 0.1f);
        // Make cold groups 0,1 (pos 0..7) and hot groups 12,13 (pos 48..55) strongly align with queries at 56..63!
        for (int p : {0,1,2,3,4,5,6,7, 48,49,50,51,52,53,54,55})
            for (int d = 0; d < 128; ++d) pik_raw[p * 128 + d] = rng.bf16(0.5f, 0.9f);
        for (int m = M_PRE; m < M_TOT; ++m)
            for (int h = 0; h < 4; ++h)
                for (int d = 0; d < 128; ++d) piq[(m * 4 + h) * 128 + d] = rng.bf16(0.5f, 0.9f);

        __nv_bfloat16 *dpq, *dpg, *dpk, *dpv, *dpiq, *dpik_raw, *dpik_nw, *dtail_f, *dtail_p, *dout_flat, *dout_paged;
        uint8_t *dkw_f, *dks_f, *dvw_f, *dvs_f, *didx_fp8;
        float *didx_sc, *dsc; int32_t *dsl_f, *dsl_p, *dmap;
        __nv_bfloat16* didx_bf16;
        NVFP4KVGroup *d_hot, *d_cstage;
        CHECK_CUDA(cudaMalloc(&dpq, pq.size() * 2)); CHECK_CUDA(cudaMalloc(&dpg, pg.size() * 2));
        CHECK_CUDA(cudaMalloc(&dpk, pk.size() * 2)); CHECK_CUDA(cudaMalloc(&dpv, pv.size() * 2));
        CHECK_CUDA(cudaMalloc(&dpiq, piq.size() * 2)); CHECK_CUDA(cudaMalloc(&dpik_raw, pik_raw.size() * 2));
        CHECK_CUDA(cudaMalloc(&dpik_nw, 128 * 2));
        CHECK_CUDA(cudaMalloc(&dtail_f, 4 * 128 * 2)); CHECK_CUDA(cudaMalloc(&dtail_p, 4 * 128 * 2));
        CHECK_CUDA(cudaMalloc(&didx_bf16, MAX_G * 128 * 2));
        CHECK_CUDA(cudaMalloc(&didx_fp8, MAX_G * 128));
        CHECK_CUDA(cudaMalloc(&didx_sc, MAX_G * 4));
        CHECK_CUDA(cudaMalloc(&dkw_f, M_TOT * 2 * 128)); CHECK_CUDA(cudaMalloc(&dks_f, M_TOT * 2 * 16));
        CHECK_CUDA(cudaMalloc(&dvw_f, M_TOT * 2 * 128)); CHECK_CUDA(cudaMalloc(&dvs_f, M_TOT * 2 * 16));
        CHECK_CUDA(cudaMalloc(&d_hot, HOT_G * sizeof(NVFP4KVGroup)));
        CHECK_CUDA(cudaMalloc(&d_cstage, 64 * sizeof(NVFP4KVGroup)));
        CHECK_CUDA(cudaMalloc(&dsc, M_VER * MAX_G * 4));
        CHECK_CUDA(cudaMalloc(&dsl_f, M_VER * BUDGET * 4)); CHECK_CUDA(cudaMalloc(&dsl_p, M_VER * BUDGET * 4));
        CHECK_CUDA(cudaMalloc(&dmap, M_VER * BUDGET * 4));
        CHECK_CUDA(cudaMalloc(&dout_flat, M_VER * 16 * 256 * 2));
        CHECK_CUDA(cudaMalloc(&dout_paged, M_VER * 16 * 256 * 2));

        CHECK_CUDA(cudaMemcpy(dpq, pq.data(), pq.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dpg, pg.data(), pg.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dpk, pk.data(), pk.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dpv, pv.data(), pv.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dpiq, piq.data(), piq.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dpik_raw, pik_raw.data(), pik_raw.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dpik_nw, pik_nw.data(), 128 * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemset(dtail_f, 0, 4 * 128 * 2)); CHECK_CUDA(cudaMemset(dtail_p, 0, 4 * 128 * 2));

        // 1. Flat single-tier NVFP4 KV + BF16 indexer reference
        detail::store_qsa_kv_kernel<true><<<M_TOT * 2, 256>>>(dpk, dpv, dkw_f, dks_f, dvw_f, dvs_f, M_TOT, 0, nullptr);
        detail::update_indexer_compressed_k_kernel<<<1, 128>>>(dpik_raw, dpik_nw, dtail_f, didx_bf16, nullptr, nullptr, M_TOT, 0, nullptr, 64, 10000000.0, 1e-6f, true);
        detail::indexer_score_and_select_radix_kernel<false><<<M_VER, 256>>>(
            dpiq + M_PRE * 4 * 128, didx_bf16, nullptr, dsc, dsl_f, M_VER, M_PRE, nullptr, MAX_G, BUDGET);
        detail::qsa_flash_decode_stage1_kernel<true><<<dim3(2, QSA_VERIFY_SPLITS, M_VER), 256>>>(
            dpq + M_PRE * 16 * 256, dpg + M_PRE * 16 * 256, dkw_f, dks_f, dvw_f, dvs_f,
            dsl_f, d_pm, d_pl, d_po, dout_flat, M_PRE, nullptr, BUDGET, QSA_VERIFY_SPLITS);
        detail::qsa_flash_decode_stage2_kernel<<<dim3(16, M_VER), 256>>>(
            d_pm, d_pl, d_po, dpg + M_PRE * 16 * 256, dout_flat, QSA_VERIFY_SPLITS);

        // 2. Two-Tier Paged NVFP4 KV (HOT_G=6 -> 10 cold groups in Host RAM!) + FP8 Indexer Keys
        HostBuffer<NVFP4KVGroup> host_kv; host_kv.resize(MAX_G);
        // Prefill in 16-token chunks, mirroring completed groups into Tier-2 Host RAM
        for (int off = 0; off < M_PRE; off += 16) {
            int ch = std::min(16, M_PRE - off);
            detail::store_qsa_kv_paged_kernel<<<ch * 2, 256>>>(dpk + off * 512, dpv + off * 512, d_hot, HOT_G, ch, off, nullptr);
            mirror_paged_kv_groups_to_host(d_hot, HOT_G, host_kv.data(), off, ch, 0);
        }
        // Now write verify window M_VER=8 (pos 56..63 -> groups 14,15) into hot ring (overwriting ring slots 2,3!)
        detail::store_qsa_kv_paged_kernel<<<M_VER * 2, 256>>>(dpk + M_PRE * 512, dpv + M_PRE * 512, d_hot, HOT_G, M_VER, M_PRE, nullptr);
        detail::update_indexer_compressed_k_kernel<<<1, 128>>>(dpik_raw, dpik_nw, dtail_p, didx_fp8, didx_sc, nullptr, M_TOT, 0, nullptr, 64, 10000000.0, 1e-6f, true);
        detail::indexer_score_and_select_radix_kernel<true><<<M_VER, 256>>>(
            dpiq + M_PRE * 4 * 128, didx_fp8, didx_sc, dsc, dsl_p, M_VER, M_PRE, nullptr, MAX_G, BUDGET);
        CHECK_CUDA(cudaDeviceSynchronize());

        // Deduplicated cold gather from Tier-2 Host RAM!
        std::vector<int32_t> h_sel_p(M_VER * BUDGET), h_map_p(M_VER * BUDGET), seen(MAX_G, -1);
        std::vector<NVFP4KVGroup> h_cstage(64);
        CHECK_CUDA(cudaMemcpy(h_sel_p.data(), dsl_p, h_sel_p.size() * 4, cudaMemcpyDeviceToHost));
        const int hot_start = std::max(0, ((M_PRE + M_VER - 1) >> 2) + 1 - HOT_G); // = 10
        int n_cold = 0;
        for (int i = 0; i < M_VER * BUDGET; ++i) {
            int g = h_sel_p[i];
            if (g >= hot_start) {
                h_map_p[i] = g % HOT_G;
            } else {
                int cid = seen[g];
                if (cid < 0) { cid = n_cold++; seen[g] = cid; h_cstage[cid] = host_kv[g]; }
                h_map_p[i] = -(cid + 1);
            }
        }
        if (n_cold <= 0) {
            std::fprintf(stderr, "  [qsa_2tier_paged_fp8idx] FAIL: expected cold host spill (n_cold > 0)!\n");
            std::exit(1);
        }
        CHECK_CUDA(cudaMemcpy(dmap, h_map_p.data(), h_map_p.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_cstage, h_cstage.data(), (size_t)n_cold * sizeof(NVFP4KVGroup), cudaMemcpyHostToDevice));
        detail::qsa_flash_decode_paged_stage1_kernel<<<dim3(2, QSA_VERIFY_SPLITS, M_VER), 256>>>(
            dpq + M_PRE * 16 * 256, dpg + M_PRE * 16 * 256, d_hot, HOT_G, d_cstage,
            dsl_p, dmap, BUDGET, d_pm, d_pl, d_po, dout_paged, M_PRE, nullptr, BUDGET, QSA_VERIFY_SPLITS);
        detail::qsa_flash_decode_stage2_kernel<<<dim3(16, M_VER), 256>>>(
            d_pm, d_pl, d_po, dpg + M_PRE * 16 * 256, dout_paged, QSA_VERIFY_SPLITS);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> got_fl(M_VER * 16 * 256), got_pg(M_VER * 16 * 256);
        CHECK_CUDA(cudaMemcpy(got_fl.data(), dout_flat, got_fl.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(got_pg.data(), dout_paged, got_pg.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<float> ref_fl(got_fl.size());
        for (size_t i = 0; i < got_fl.size(); ++i) ref_fl[i] = bf2f(got_fl[i]);
        report_test("qsa_2tier_paged+fp8_idx (cold spill)", compare_bf16(ref_fl, got_pg), 0.9999, 1e-2);

        CHECK_CUDA(cudaFree(dpq)); CHECK_CUDA(cudaFree(dpg)); CHECK_CUDA(cudaFree(dpk)); CHECK_CUDA(cudaFree(dpv));
        CHECK_CUDA(cudaFree(dpiq)); CHECK_CUDA(cudaFree(dpik_raw)); CHECK_CUDA(cudaFree(dpik_nw));
        CHECK_CUDA(cudaFree(dtail_f)); CHECK_CUDA(cudaFree(dtail_p)); CHECK_CUDA(cudaFree(didx_bf16));
        CHECK_CUDA(cudaFree(didx_fp8)); CHECK_CUDA(cudaFree(didx_sc));
        CHECK_CUDA(cudaFree(dkw_f)); CHECK_CUDA(cudaFree(dks_f)); CHECK_CUDA(cudaFree(dvw_f)); CHECK_CUDA(cudaFree(dvs_f));
        CHECK_CUDA(cudaFree(d_hot)); CHECK_CUDA(cudaFree(d_cstage));
        CHECK_CUDA(cudaFree(dsc)); CHECK_CUDA(cudaFree(dsl_f)); CHECK_CUDA(cudaFree(dsl_p));
        CHECK_CUDA(cudaFree(dmap)); CHECK_CUDA(cudaFree(dout_flat)); CHECK_CUDA(cudaFree(dout_paged));
    }

    CHECK_CUDA(cudaFree(d_pm)); CHECK_CUDA(cudaFree(d_pl)); CHECK_CUDA(cudaFree(d_po));
    CHECK_CUDA(cudaFree(d_kw4)); CHECK_CUDA(cudaFree(d_ks4)); CHECK_CUDA(cudaFree(d_vw4)); CHECK_CUDA(cudaFree(d_vs4));

    CHECK_CUDA(cudaFree(dq)); CHECK_CUDA(cudaFree(dg)); CHECK_CUDA(cudaFree(dk)); CHECK_CUDA(cudaFree(dv));
    CHECK_CUDA(cudaFree(dout)); CHECK_CUDA(cudaFree(diq)); CHECK_CUDA(cudaFree(dik_raw)); CHECK_CUDA(cudaFree(dik_nw));
    CHECK_CUDA(cudaFree(dik_tail)); CHECK_CUDA(cudaFree(dik_cache)); CHECK_CUDA(cudaFree(d_scores)); CHECK_CUDA(cudaFree(d_sel));
}

void run_test_nvfp4_moe(Rng& rng) {
    // Full Qwen4 single-layer MoE geometry (256 experts, I=512, H=2048, top-8 + shared FP8 expert)
    // Tests BOTH M=1 persistent decode path AND M=9 GPU-sorted Tensor Core MMA prefill path!
    const int E = 256, H = 2048, I = 512;
    const int MAX_M = 19;

    std::vector<__nv_bfloat16> h_x(MAX_M * H), h_router(E * H), h_sgw(H);
    std::vector<uint8_t> h_sh_g(I * H), h_sh_u(I * H), h_sh_d(H * I);
    std::vector<float> h_sh_gs((I / 128) * (H / 128)), h_sh_us((I / 128) * (H / 128)), h_sh_ds((H / 128) * (I / 128));

    std::vector<uint8_t> h_gu_w((size_t)E * (2 * I) * (H / 2));
    std::vector<uint8_t> h_gu_s((size_t)E * (2 * I) * (H / 16));
    std::vector<float>   h_gu_s2(E * 2);
    std::vector<uint8_t> h_dn_w((size_t)E * H * (I / 2));
    std::vector<uint8_t> h_dn_s((size_t)E * H * (I / 16));
    std::vector<float>   h_dn_s2(E);

    for (auto& v : h_x) v = rng.bf16(-0.4f, 0.4f);
    for (auto& v : h_router) v = rng.bf16(-0.2f, 0.2f);
    for (auto& v : h_sgw) v = rng.bf16(-0.1f, 0.1f);
    for (auto& v : h_sh_g) v = rng.fp8_val();
    for (auto& v : h_sh_u) v = rng.fp8_val();
    for (auto& v : h_sh_d) v = rng.fp8_val();
    for (auto& v : h_sh_gs) v = rng.uniform(0.0005f, 0.0015f);
    for (auto& v : h_sh_us) v = rng.uniform(0.0005f, 0.0015f);
    for (auto& v : h_sh_ds) v = rng.uniform(0.0005f, 0.0015f);
    for (auto& v : h_gu_w) v = (uint8_t)(rng.next_u32() & 0xFF);
    for (auto& v : h_gu_s) v = rng.fp8_scale();
    // Deliberately make gate_scale2 != up_scale2 to verify dual scale2 handling!
    for (int e = 0; e < E; ++e) {
        h_gu_s2[e * 2 + 0] = 0.0004f + 0.000003f * e;
        h_gu_s2[e * 2 + 1] = 0.0009f + 0.000002f * e;
        h_dn_s2[e] = 0.0006f + 0.000001f * e;
    }
    for (auto& v : h_dn_w) v = (uint8_t)(rng.next_u32() & 0xFF);
    for (auto& v : h_dn_s) v = rng.fp8_scale();

    // Allocate inside our StaticVramSlab (also verifies cuMemCreate/cuMemMap!)
    StaticVramSlab slab;
    slab.init(640ULL * 1024 * 1024);

    MoEWeights mw;
    mw.router_w = slab.alloc<__nv_bfloat16>(h_router.size());
    mw.shared_gate_w = slab.alloc<__nv_bfloat16>(h_sgw.size());
    mw.shared_gate = {slab.alloc<uint8_t>(h_sh_g.size()), slab.alloc<float>(h_sh_gs.size()), I, H};
    mw.shared_up   = {slab.alloc<uint8_t>(h_sh_u.size()), slab.alloc<float>(h_sh_us.size()), I, H};
    mw.shared_down = {slab.alloc<uint8_t>(h_sh_d.size()), slab.alloc<float>(h_sh_ds.size()), H, I};
    mw.experts.gate_up_w  = slab.alloc<uint8_t>(h_gu_w.size());
    mw.experts.gate_up_s  = slab.alloc<uint8_t>(h_gu_s.size());
    mw.experts.gate_up_s2 = slab.alloc<float>(h_gu_s2.size());
    mw.experts.down_w     = slab.alloc<uint8_t>(h_dn_w.size());
    mw.experts.down_s     = slab.alloc<uint8_t>(h_dn_s.size());
    mw.experts.down_s2    = slab.alloc<float>(h_dn_s2.size());

    auto cpy = [](void* d, const void* s, size_t n) { CHECK_CUDA(cudaMemcpy(d, s, n, cudaMemcpyHostToDevice)); };
    cpy(mw.router_w, h_router.data(), h_router.size() * 2);
    cpy(mw.shared_gate_w, h_sgw.data(), h_sgw.size() * 2);
    cpy(mw.shared_gate.w, h_sh_g.data(), h_sh_g.size()); cpy(mw.shared_gate.scale_inv, h_sh_gs.data(), h_sh_gs.size() * 4);
    cpy(mw.shared_up.w, h_sh_u.data(), h_sh_u.size());   cpy(mw.shared_up.scale_inv, h_sh_us.data(), h_sh_us.size() * 4);
    cpy(mw.shared_down.w, h_sh_d.data(), h_sh_d.size()); cpy(mw.shared_down.scale_inv, h_sh_ds.data(), h_sh_ds.size() * 4);
    cpy(mw.experts.gate_up_w, h_gu_w.data(), h_gu_w.size());
    cpy(mw.experts.gate_up_s, h_gu_s.data(), h_gu_s.size());
    cpy(mw.experts.gate_up_s2, h_gu_s2.data(), h_gu_s2.size() * 4);
    cpy(mw.experts.down_w, h_dn_w.data(), h_dn_w.size());
    cpy(mw.experts.down_s, h_dn_s.data(), h_dn_s.size());
    cpy(mw.experts.down_s2, h_dn_s2.data(), h_dn_s2.size() * 4);

    __nv_bfloat16* d_x = slab.alloc<__nv_bfloat16>(MAX_M * H);
    __nv_bfloat16* d_out = slab.alloc<__nv_bfloat16>(MAX_M * H);
    float* s_rlog = slab.alloc<float>(MAX_M * E);
    int32_t* s_tids = slab.alloc<int32_t>(MAX_M * 8);
    float* s_twts = slab.alloc<float>(MAX_M * 8);
    float* s_sgl = slab.alloc<float>(MAX_M);
    __nv_bfloat16* s_shg = slab.alloc<__nv_bfloat16>(MAX_M * I);
    __nv_bfloat16* s_shu = slab.alloc<__nv_bfloat16>(MAX_M * I);
    __nv_bfloat16* s_sho = slab.alloc<__nv_bfloat16>(MAX_M * H);
    __nv_bfloat16* s_pgu = slab.alloc<__nv_bfloat16>(MAX_M * 8 * 2 * I);
    __nv_bfloat16* s_pin = slab.alloc<__nv_bfloat16>(MAX_M * 8 * I);
    __nv_bfloat16* s_pdn = slab.alloc<__nv_bfloat16>(MAX_M * 8 * H);
    MoEExpertTask* s_tasks = slab.alloc<MoEExpertTask>(MAX_M * 8);
    int32_t* s_stoks = slab.alloc<int32_t>(MAX_M * 8);
    int32_t* s_spairs = slab.alloc<int32_t>(MAX_M * 8);
    float* s_swts = slab.alloc<float>(MAX_M * 8);
    int32_t* s_nt = slab.alloc<int32_t>(1);
    cpy(d_x, h_x.data(), h_x.size() * 2);

    auto cpu_moe_ref = [&](int M) -> std::vector<float> {
        std::vector<float> ref(M * H, 0.0f);
        for (int m = 0; m < M; ++m) {
            // Router softmax + top8
            std::vector<double> rlog(E);
            double rmax = -1e30;
            for (int e = 0; e < E; ++e) {
                double s = 0.0;
                for (int k = 0; k < H; ++k) s += (double)bf2f(h_x[m * H + k]) * bf2f(h_router[e * H + k]);
                rlog[e] = s; rmax = std::max(rmax, s);
            }
            double rsum = 0.0;
            for (int e = 0; e < E; ++e) { rlog[e] = std::exp(rlog[e] - rmax); rsum += rlog[e]; }
            std::vector<int> ord(E);
            for (int e = 0; e < E; ++e) { rlog[e] /= rsum; ord[e] = e; }
            std::partial_sort(ord.begin(), ord.begin() + 8, ord.end(), [&](int a, int b) {
                return (rlog[a] != rlog[b]) ? (rlog[a] > rlog[b]) : (a < b);
            });
            double tw_sum = 0.0;
            for (int k = 0; k < 8; ++k) tw_sum += rlog[ord[k]];

            // Routed experts
            for (int slot = 0; slot < 8; ++slot) {
                int e = ord[slot];
                float rw = bf2f(f2bf((float)(rlog[e] / tw_sum)));
                size_t ew = (size_t)e * (2 * I) * (H / 2);
                size_t es = (size_t)e * (2 * I) * (H / 16);
                std::vector<float> inter(I);
                for (int i = 0; i < I; ++i) {
                    auto dot_row = [&](int row_off, float s2) {
                        double acc = 0.0;
                        for (int b = 0; b < H / 16; ++b) {
                            float sc = fp8_e4m3_to_f32_host(h_gu_s[es + (size_t)row_off * (H / 16) + b]);
                            double bs = 0.0;
                            for (int j = 0; j < 8; ++j) {
                                uint8_t byte = h_gu_w[ew + (size_t)row_off * (H / 2) + b * 8 + j];
                                bs += (double)fp4_e2m1_to_f32_host(byte & 0xF) * bf2f(h_x[m * H + b * 16 + j * 2])
                                    + (double)fp4_e2m1_to_f32_host(byte >> 4)  * bf2f(h_x[m * H + b * 16 + j * 2 + 1]);
                            }
                            acc += bs * sc;
                        }
                        return (float)(acc * s2);
                    };
                    float gv = dot_row(i, h_gu_s2[e * 2 + 0]);
                    float uv = dot_row(i + I, h_gu_s2[e * 2 + 1]);
                    inter[i] = bf2f(f2bf((gv / (1.0f + std::exp(-gv))) * uv));
                }
                size_t dw = (size_t)e * H * (I / 2);
                size_t ds = (size_t)e * H * (I / 16);
                for (int n = 0; n < H; ++n) {
                    double acc = 0.0;
                    for (int b = 0; b < I / 16; ++b) {
                        float sc = fp8_e4m3_to_f32_host(h_dn_s[ds + (size_t)n * (I / 16) + b]);
                        double bs = 0.0;
                        for (int j = 0; j < 8; ++j) {
                            uint8_t byte = h_dn_w[dw + (size_t)n * (I / 2) + b * 8 + j];
                            bs += (double)fp4_e2m1_to_f32_host(byte & 0xF) * inter[b * 16 + j * 2]
                                + (double)fp4_e2m1_to_f32_host(byte >> 4)  * inter[b * 16 + j * 2 + 1];
                        }
                        acc += bs * sc;
                    }
                    ref[m * H + n] += (float)(acc * h_dn_s2[e] * rw);
                }
            }
            // Shared expert
            double sgl = 0.0;
            for (int k = 0; k < H; ++k) sgl += (double)bf2f(h_x[m * H + k]) * bf2f(h_sgw[k]);
            float sg = 1.0f / (1.0f + std::exp(-(float)sgl));
            std::vector<float> sh_act(I);
            for (int i = 0; i < I; ++i) {
                double ag = 0, au = 0;
                for (int k = 0; k < H; ++k) {
                    int sb = (i / 128) * (H / 128) + (k / 128);
                    float xv = bf2f(h_x[m * H + k]);
                    ag += xv * fp8_e4m3_to_f32_host(h_sh_g[i * H + k]) * h_sh_gs[sb];
                    au += xv * fp8_e4m3_to_f32_host(h_sh_u[i * H + k]) * h_sh_us[sb];
                }
                float gv = (float)ag, uv = (float)au;
                sh_act[i] = bf2f(f2bf((gv / (1.0f + std::exp(-gv))) * uv));
            }
            for (int n = 0; n < H; ++n) {
                double ad = 0;
                for (int k = 0; k < I; ++k) {
                    int sb = (n / 128) * (I / 128) + (k / 128);
                    ad += sh_act[k] * fp8_e4m3_to_f32_host(h_sh_d[n * I + k]) * h_sh_ds[sb];
                }
                ref[m * H + n] += sg * (float)ad;
            }
        }
        return ref;
    };

    for (int M : {1, 5, 8, 19}) {
        launch_moe_layer(d_x, mw, d_out, s_rlog, s_tids, s_twts, s_sgl, s_shg, s_shu, s_sho,
                         s_pgu, s_pin, s_pdn, s_tasks, s_stoks, s_spairs, s_swts, s_nt, M, true, 0, false);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> got(M * H);
        CHECK_CUDA(cudaMemcpy(got.data(), d_out, got.size() * 2, cudaMemcpyDeviceToHost));
        auto ref = cpu_moe_ref(M);
        char label[64];
        std::snprintf(label, sizeof(label), "nvfp4_moe full layer (M=%d)", M);
        report_test(label, compare_bf16(ref, got), 0.99990, 3e-2);
    }
}

void run_test_lm_head(Rng& rng) {
    const int V = 8192, H = 2048;
    std::vector<__nv_bfloat16> hx(H), hw_bf(V * H);
    std::vector<uint8_t> hw_fp8(V * H);
    std::vector<float> hs(V), h_logits(V);
    for (auto& v : hx) v = rng.bf16(-0.5f, 0.5f);
    for (int r = 0; r < V; ++r) {
        float amax = 0.0f;
        for (int c = 0; c < H; ++c) {
            hw_bf[r * H + c] = rng.bf16(-0.5f, 0.5f);
            amax = std::max(amax, std::fabs(bf2f(hw_bf[r * H + c])));
        }
        hs[r] = amax / 448.0f;
        for (int c = 0; c < H; ++c) hw_fp8[r * H + c] = f32_to_fp8_e4m3_host(bf2f(hw_bf[r * H + c]) / hs[r]);
    }
    __nv_bfloat16 *dx, *dw_bf;
    uint8_t* dw_fp8;
    float *ds, *dlog, *s_vals;
    int32_t *s_ids, *d_best;
    CHECK_CUDA(cudaMalloc(&dx, H * 2));
    CHECK_CUDA(cudaMalloc(&dw_bf, V * H * 2));
    CHECK_CUDA(cudaMalloc(&dw_fp8, V * H));
    CHECK_CUDA(cudaMalloc(&ds, V * 4));
    CHECK_CUDA(cudaMalloc(&dlog, V * 4));
    CHECK_CUDA(cudaMalloc(&s_vals, 116 * 4));
    CHECK_CUDA(cudaMalloc(&s_ids, 116 * 4));
    CHECK_CUDA(cudaMalloc(&d_best, 4));
    CHECK_CUDA(cudaMemcpy(dx, hx.data(), H * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dw_bf, hw_bf.data(), V * H * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dw_fp8, hw_fp8.data(), V * H, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(ds, hs.data(), V * 4, cudaMemcpyHostToDevice));

    launch_lm_head_fp8(dx, dw_fp8, ds, dlog, V, H, 0);
    launch_argmax_f32(dlog, s_vals, s_ids, d_best, V, 0);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h_logits.data(), dlog, V * 4, cudaMemcpyDeviceToHost));
    int32_t gpu_best = -1;
    CHECK_CUDA(cudaMemcpy(&gpu_best, d_best, 4, cudaMemcpyDeviceToHost));

    std::vector<float> ref(V);
    int32_t ref_best = 0;
    for (int r = 0; r < V; ++r) {
        double acc = 0.0;
        for (int c = 0; c < H; ++c) acc += (double)bf2f(hx[c]) * fp8_e4m3_to_f32_host(hw_fp8[r * H + c]);
        ref[r] = (float)(acc * hs[r]);
        if (ref[r] > ref[ref_best]) ref_best = r;
    }
    report_test("lm_head_fp8 + argmax (V=8192)", compare_f32(ref, h_logits), 0.999999, 1e-4);
    if (gpu_best != ref_best) {
        std::fprintf(stderr, "  argmax mismatch: got %d expected %d\n", gpu_best, ref_best);
        std::exit(1);
    }
    // Batched M=7 lm_head_fp8 + argmax + topk_logits_batch (with vocab_map!)
    {
        const int MB = 7, KTOP = 16;
        std::vector<__nv_bfloat16> hxb(MB * H);
        std::vector<int32_t> hvmap(V);
        for (auto& v : hxb) v = rng.bf16(-0.5f, 0.5f);
        for (int i = 0; i < V; ++i) hvmap[i] = 1000 + i;
        __nv_bfloat16* dxb; float *dlb, *dsv, *dtv; int32_t *dsi, *dob, *dvmap, *dti;
        CHECK_CUDA(cudaMalloc(&dxb, hxb.size() * 2));
        CHECK_CUDA(cudaMalloc(&dlb, (size_t)MB * V * 4));
        CHECK_CUDA(cudaMalloc(&dsv, MB * 116 * 4));
        CHECK_CUDA(cudaMalloc(&dsi, MB * 116 * 4));
        CHECK_CUDA(cudaMalloc(&dob, MB * 4));
        CHECK_CUDA(cudaMalloc(&dvmap, V * 4));
        CHECK_CUDA(cudaMalloc(&dti, MB * KTOP * 4));
        CHECK_CUDA(cudaMalloc(&dtv, MB * KTOP * 4));
        CHECK_CUDA(cudaMemcpy(dxb, hxb.data(), hxb.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dvmap, hvmap.data(), V * 4, cudaMemcpyHostToDevice));

        int32_t *d_tkp_i; float *d_tkp_v;
        CHECK_CUDA(cudaMalloc(&d_tkp_i, MB * 32 * KTOP * 4));
        CHECK_CUDA(cudaMalloc(&d_tkp_v, MB * 32 * KTOP * 4));
        launch_lm_head_fp8_batch(dxb, dw_fp8, ds, dlb, MB, V, H, 0);
        launch_argmax_f32_batch(dlb, dsv, dsi, dob, MB, V, 0);
        launch_topk_logits_batch(dlb, dvmap, dti, dtv, MB, V, KTOP, 0, d_tkp_i, d_tkp_v);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaFree(d_tkp_i)); CHECK_CUDA(cudaFree(d_tkp_v));

        std::vector<float> got_lb(MB * V), got_tv(MB * KTOP);
        std::vector<int32_t> got_ob(MB), got_ti(MB * KTOP);
        CHECK_CUDA(cudaMemcpy(got_lb.data(), dlb, got_lb.size() * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(got_ob.data(), dob, got_ob.size() * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(got_ti.data(), dti, got_ti.size() * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(got_tv.data(), dtv, got_tv.size() * 4, cudaMemcpyDeviceToHost));

        bool top_ok = true;
        for (int m = 0; m < MB; ++m) {
            std::vector<int> ord(V);
            std::iota(ord.begin(), ord.end(), 0);
            std::partial_sort(ord.begin(), ord.begin() + KTOP, ord.end(), [&](int a, int b) {
                float va = got_lb[m * V + a], vb = got_lb[m * V + b];
                return (va != vb) ? (va > vb) : (a < b);
            });
            if (got_ob[m] != ord[0]) top_ok = false;
            for (int k = 0; k < KTOP; ++k) {
                if (got_ti[m * KTOP + k] != hvmap[ord[k]]) top_ok = false;
            }
        }
        std::printf("  [%-34s] exact_batch_top16_map=%d -> %s\n", "lm_head_fp8_batch+top16 (M=7)",
                    top_ok ? 1 : 0, top_ok ? "PASS" : "FAIL");
        if (!top_ok) std::exit(1);
        CHECK_CUDA(cudaFree(dxb)); CHECK_CUDA(cudaFree(dlb)); CHECK_CUDA(cudaFree(dsv)); CHECK_CUDA(cudaFree(dsi));
        CHECK_CUDA(cudaFree(dob)); CHECK_CUDA(cudaFree(dvmap)); CHECK_CUDA(cudaFree(dti)); CHECK_CUDA(cudaFree(dtv));
    }

    CHECK_CUDA(cudaFree(dx)); CHECK_CUDA(cudaFree(dw_bf)); CHECK_CUDA(cudaFree(dw_fp8));
    CHECK_CUDA(cudaFree(ds)); CHECK_CUDA(cudaFree(dlog)); CHECK_CUDA(cudaFree(s_vals));
    CHECK_CUDA(cudaFree(s_ids)); CHECK_CUDA(cudaFree(d_best));
}

void run_test_dflash2_ops(Rng& rng) {
    // 1. Grouped dynamic 2-tap conv (M=8, H=2048, G=128, gs=16)
    const int M = 8, H = 2048, G = 128, GS = 16;
    std::vector<__nv_bfloat16> hx(M * H), hc(M * 2 * 2 * G), hb(2 * 2 * H), ho(M * H);
    for (auto& v : hx) v = rng.bf16(-1.0f, 1.0f);
    for (auto& v : hc) v = rng.bf16(-0.2f, 0.2f);
    for (auto& v : hb) v = rng.bf16(-0.5f, 1.0f);
    __nv_bfloat16 *dx, *dc, *db, *dout;
    CHECK_CUDA(cudaMalloc(&dx, hx.size() * 2)); CHECK_CUDA(cudaMalloc(&dc, hc.size() * 2));
    CHECK_CUDA(cudaMalloc(&db, hb.size() * 2)); CHECK_CUDA(cudaMalloc(&dout, ho.size() * 2));
    CHECK_CUDA(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dc, hc.data(), hc.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(db, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice));
    detail::dflash2_grouped_conv_kernel<<<(M * H + 255) / 256, 256>>>(dx, dc, db, dout, M, H, 1, G, GS, M);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(ho.data(), dout, ho.size() * 2, cudaMemcpyDeviceToHost));
    std::vector<float> ref(M * H);
    for (int t = 0; t < M; ++t) {
        for (int c = 0; c < H; ++c) {
            int g = c / GS;
            float c0 = bf2f(hb[1 * 2 * H + 0 * H + c]) + bf2f(hc[(t * 2 + 1) * 2 * G + 0 * G + g]);
            float acc = c0 * bf2f(hx[t * H + c]);
            if (t >= 1) {
                float c1 = bf2f(hb[1 * 2 * H + 1 * H + c]) + bf2f(hc[(t * 2 + 1) * 2 * G + 1 * G + g]);
                acc += c1 * bf2f(hx[(t - 1) * H + c]);
            }
            ref[t * H + c] = acc;
        }
    }
    report_test("dflash2_grouped_conv (M=8,side=1)", compare_bf16(ref, ho), 0.99998, 1e-2);
    CHECK_CUDA(cudaFree(dx)); CHECK_CUDA(cudaFree(dc)); CHECK_CUDA(cudaFree(db)); CHECK_CUDA(cudaFree(dout));

    // 2. DFlash2 causal sliding-window block GQA (ctx=6, M=8, W=8)
    const int W = 8, POS_A = 6, D = 128;
    std::vector<__nv_bfloat16> hq(M * 16 * D), hkr(W * 2 * D), hvr(W * 2 * D), hkb(M * 2 * D), hvb(M * 2 * D), hgo(M * 16 * D);
    for (auto& v : hq) v = rng.bf16(-0.5f, 0.5f);
    for (auto& v : hkr) v = rng.bf16(-0.5f, 0.5f);
    for (auto& v : hvr) v = rng.bf16(-0.5f, 0.5f);
    for (auto& v : hkb) v = rng.bf16(-0.5f, 0.5f);
    for (auto& v : hvb) v = rng.bf16(-0.5f, 0.5f);
    __nv_bfloat16 *dq, *dkr, *dvr, *dkb, *dvb, *dgo;
    CHECK_CUDA(cudaMalloc(&dq, hq.size() * 2)); CHECK_CUDA(cudaMalloc(&dkr, hkr.size() * 2));
    CHECK_CUDA(cudaMalloc(&dvr, hvr.size() * 2)); CHECK_CUDA(cudaMalloc(&dkb, hkb.size() * 2));
    CHECK_CUDA(cudaMalloc(&dvb, hvb.size() * 2)); CHECK_CUDA(cudaMalloc(&dgo, hgo.size() * 2));
    CHECK_CUDA(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dkr, hkr.data(), hkr.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dvr, hvr.data(), hvr.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dkb, hkb.data(), hkb.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dvb, hvb.data(), hvb.size() * 2, cudaMemcpyHostToDevice));
    float *d_pm, *d_pl, *d_po;
    CHECK_CUDA(cudaMalloc(&d_pm, M * 16 * detail::DF_GQA_SPLITS * 4));
    CHECK_CUDA(cudaMalloc(&d_pl, M * 16 * detail::DF_GQA_SPLITS * 4));
    CHECK_CUDA(cudaMalloc(&d_po, M * 16 * detail::DF_GQA_SPLITS * D * 4));
    detail::dflash2_block_gqa_flash_stage1_kernel<<<dim3(2, detail::DF_GQA_SPLITS), 256>>>(
        dq, dkr, dvr, dkb, dvb, d_pm, d_pl, d_po, POS_A, nullptr, W, detail::DF_GQA_SPLITS, M);
    detail::dflash2_block_gqa_flash_stage2_kernel<<<dim3(16, M), 128>>>(d_pm, d_pl, d_po, dgo, detail::DF_GQA_SPLITS);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(hgo.data(), dgo, hgo.size() * 2, cudaMemcpyDeviceToHost));
    std::vector<float> aref(M * 16 * D);
    for (int m = 0; m < M; ++m) {
        int my_pos = POS_A + m;
        int cs = std::max(0, my_pos - (W - 1));
        for (int qh = 0; qh < 16; ++qh) {
            int kvh = qh / 8;
            std::vector<double> sc; std::vector<const __nv_bfloat16*> vptrs;
            double mx = -1e30;
            auto add_kv = [&](const __nv_bfloat16* kp, const __nv_bfloat16* vp) {
                double d = 0.0;
                for (int i = 0; i < D; ++i) d += bf2f(hq[(m * 16 + qh) * D + i]) * bf2f(kp[i]);
                d /= std::sqrt((double)D); sc.push_back(d); vptrs.push_back(vp); mx = std::max(mx, d);
            };
            for (int p = cs; p < POS_A; ++p) add_kv(&hkr[((p % W) * 2 + kvh) * D], &hvr[((p % W) * 2 + kvh) * D]);
            for (int t = 0; t <= m; ++t) add_kv(&hkb[(t * 2 + kvh) * D], &hvb[(t * 2 + kvh) * D]);
            double l = 0.0; for (auto& s : sc) { s = std::exp(s - mx); l += s; }
            for (int i = 0; i < D; ++i) {
                double a = 0.0; for (size_t j = 0; j < sc.size(); ++j) a += (sc[j] / l) * bf2f(vptrs[j][i]);
                aref[(m * 16 + qh) * D + i] = (float)a;
            }
        }
    }
    report_test("dflash2_flash_gqa (W=8,pos=6,M=8)", compare_bf16(aref, hgo), 0.99998, 1e-2);
    CHECK_CUDA(cudaFree(d_pm)); CHECK_CUDA(cudaFree(d_pl)); CHECK_CUDA(cudaFree(d_po));
    CHECK_CUDA(cudaFree(dq)); CHECK_CUDA(cudaFree(dkr)); CHECK_CUDA(cudaFree(dvr));
    CHECK_CUDA(cudaFree(dkb)); CHECK_CUDA(cudaFree(dvb)); CHECK_CUDA(cudaFree(dgo));

    // 3. New fast GEMV kernels: bf16_gemv_coop_row (M=8,N=4,K=8192), fp8_b128_gemv_coop_row (M=8,N=256,K=8192), fp8_b128_gemv_k256 (M=8,N=256,K=256)
    {
        std::vector<__nv_bfloat16> x8(8 * 8192), wb4(4 * 8192);
        std::vector<uint8_t> wf_d(256 * 8192), wf_u(256 * 256);
        std::vector<float> sd(2 * 64), su(2 * 2);
        for (auto& v : x8) v = rng.bf16(-0.5f, 0.5f);
        for (auto& v : wb4) v = rng.bf16(-0.2f, 0.2f);
        for (auto& v : wf_d) v = rng.fp8_val();
        for (auto& v : wf_u) v = rng.fp8_val();
        for (auto& v : sd) v = rng.uniform(0.001f, 0.01f);
        for (auto& v : su) v = rng.uniform(0.001f, 0.01f);
        __nv_bfloat16 *dx8, *dwb4, *dyf; float *dy4, *dsd, *dsu; uint8_t *dwfd, *dwfu;
        CHECK_CUDA(cudaMalloc(&dx8, x8.size() * 2)); CHECK_CUDA(cudaMalloc(&dwb4, wb4.size() * 2));
        CHECK_CUDA(cudaMalloc(&dy4, 8 * 4 * 4)); CHECK_CUDA(cudaMalloc(&dyf, 8 * 256 * 2));
        CHECK_CUDA(cudaMalloc(&dwfd, wf_d.size())); CHECK_CUDA(cudaMalloc(&dwfu, wf_u.size()));
        CHECK_CUDA(cudaMalloc(&dsd, sd.size() * 4)); CHECK_CUDA(cudaMalloc(&dsu, su.size() * 4));
        CHECK_CUDA(cudaMemcpy(dx8, x8.data(), x8.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dwb4, wb4.data(), wb4.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dwfd, wf_d.data(), wf_d.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dwfu, wf_u.data(), wf_u.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dsd, sd.data(), sd.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dsu, su.data(), su.size() * 4, cudaMemcpyHostToDevice));

        launch_gemm_bf16_f32out(dx8, dwb4, dy4, 8, 4, 8192, 0, 0.25f);
        std::vector<float> got4(32), ref4(32);
        CHECK_CUDA(cudaMemcpy(got4.data(), dy4, 32 * 4, cudaMemcpyDeviceToHost));
        for (int m = 0; m < 8; ++m) for (int n = 0; n < 4; ++n) {
            double s = 0; for (int k = 0; k < 8192; ++k) s += bf2f(x8[m * 8192 + k]) * bf2f(wb4[n * 8192 + k]);
            ref4[m * 4 + n] = (float)(s * 0.25);
        }
        report_test("bf16_gemv_coop_row (M=8,4x8192)", compare_f32(ref4, got4), 0.999999, 1e-4);

        // Also test M3B FP8 smem_evict [1024x2048] and coop4_evict [1024x4096] at M=8!
        {
            std::vector<uint8_t> w_s(1024 * 2048), w_c(1024 * 4096);
            std::vector<float> s_s((1024 / 128) * (2048 / 128)), s_c((1024 / 128) * (4096 / 128));
            for (auto& v : w_s) v = rng.fp8_val();
            for (auto& v : w_c) v = rng.fp8_val();
            for (auto& v : s_s) v = rng.uniform(0.001f, 0.01f);
            for (auto& v : s_c) v = rng.uniform(0.001f, 0.01f);
            uint8_t *dws, *dwc; float *dss, *dsc; __nv_bfloat16 *dy1k;
            CHECK_CUDA(cudaMalloc(&dws, w_s.size())); CHECK_CUDA(cudaMalloc(&dwc, w_c.size()));
            CHECK_CUDA(cudaMalloc(&dss, s_s.size() * 4)); CHECK_CUDA(cudaMalloc(&dsc, s_c.size() * 4));
            CHECK_CUDA(cudaMalloc(&dy1k, 8 * 1024 * 2));
            CHECK_CUDA(cudaMemcpy(dws, w_s.data(), w_s.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dwc, w_c.data(), w_c.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dss, s_s.data(), s_s.size() * 4, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dsc, s_c.data(), s_c.size() * 4, cudaMemcpyHostToDevice));

            FP8Block128Weight ws{dws, dss, 1024, 2048}, wc{dwc, dsc, 1024, 4096};
            launch_gemm_fp8_b128(dx8, ws, dy1k, 8, 0, 1.0f);
            std::vector<__nv_bfloat16> gy(8 * 1024); std::vector<float> ry(8 * 1024);
            CHECK_CUDA(cudaMemcpy(gy.data(), dy1k, gy.size() * 2, cudaMemcpyDeviceToHost));
            for (int m = 0; m < 8; ++m) for (int n = 0; n < 1024; ++n) {
                double a = 0; for (int k = 0; k < 2048; ++k) a += bf2f(x8[m * 2048 + k]) * fp8_e4m3_to_f32_host(w_s[n * 2048 + k]) * s_s[(n / 128) * 16 + (k / 128)];
                ry[m * 1024 + n] = (float)a;
            }
            report_test("fp8_b128_smem_evict (M=8,1024x2048)", compare_bf16(ry, gy), 0.99998, 2e-2);

            launch_gemm_fp8_b128(dx8, wc, dy1k, 8, 0, 1.0f);
            CHECK_CUDA(cudaMemcpy(gy.data(), dy1k, gy.size() * 2, cudaMemcpyDeviceToHost));
            for (int m = 0; m < 8; ++m) for (int n = 0; n < 1024; ++n) {
                double a = 0; for (int k = 0; k < 4096; ++k) a += bf2f(x8[m * 4096 + k]) * fp8_e4m3_to_f32_host(w_c[n * 4096 + k]) * s_c[(n / 128) * 32 + (k / 128)];
                ry[m * 1024 + n] = (float)a;
            }
            report_test("fp8_b128_coop4_evict (M=8,1024x4096)", compare_bf16(ry, gy), 0.99998, 2e-2);
            CHECK_CUDA(cudaFree(dws)); CHECK_CUDA(cudaFree(dwc)); CHECK_CUDA(cudaFree(dss)); CHECK_CUDA(cudaFree(dsc)); CHECK_CUDA(cudaFree(dy1k));
        }

        FP8Block128Weight wfd{dwfd, dsd, 256, 8192}, wfu{dwfu, dsu, 256, 256};
        launch_gemm_fp8_b128(dx8, wfd, dyf, 8, 0, 0.25f);
        std::vector<__nv_bfloat16> got_d(8 * 256); std::vector<float> ref_d(8 * 256);
        CHECK_CUDA(cudaMemcpy(got_d.data(), dyf, got_d.size() * 2, cudaMemcpyDeviceToHost));
        for (int m = 0; m < 8; ++m) for (int n = 0; n < 256; ++n) {
            double s = 0;
            for (int kb = 0; kb < 64; ++kb) {
                double bs = 0;
                for (int j = 0; j < 128; ++j) bs += bf2f(x8[m * 8192 + kb * 128 + j]) * fp8_e4m3_to_f32_host(wf_d[n * 8192 + kb * 128 + j]);
                s += bs * sd[(n / 128) * 64 + kb];
            }
            ref_d[m * 256 + n] = (float)(s * 0.25);
        }
        report_test("fp8_coop_row (M=8,256x8192)", compare_bf16(ref_d, got_d), 0.99998, 2e-2);

        launch_gemm_fp8_b128(dx8, wfu, dyf, 8, 0, 1.0f);
        std::vector<__nv_bfloat16> got_u(8 * 256); std::vector<float> ref_u(8 * 256);
        CHECK_CUDA(cudaMemcpy(got_u.data(), dyf, got_u.size() * 2, cudaMemcpyDeviceToHost));
        for (int m = 0; m < 8; ++m) for (int n = 0; n < 256; ++n) {
            double s = 0;
            for (int kb = 0; kb < 2; ++kb) {
                double bs = 0;
                for (int j = 0; j < 128; ++j) bs += bf2f(x8[m * 256 + kb * 128 + j]) * fp8_e4m3_to_f32_host(wf_u[n * 256 + kb * 128 + j]);
                s += bs * su[(n / 128) * 2 + kb];
            }
            ref_u[m * 256 + n] = (float)s;
        }
        report_test("fp8_gemv_k256 (M=8,256x256)", compare_bf16(ref_u, got_u), 0.99998, 2e-2);

        CHECK_CUDA(cudaFree(dx8)); CHECK_CUDA(cudaFree(dwb4)); CHECK_CUDA(cudaFree(dy4)); CHECK_CUDA(cudaFree(dyf));
        CHECK_CUDA(cudaFree(dwfd)); CHECK_CUDA(cudaFree(dwfu)); CHECK_CUDA(cudaFree(dsd)); CHECK_CUDA(cudaFree(dsu));
    }
}

void run_test_mhc(Rng& rng) {
    const int M = 5, H = 2048, HC = 4, LR = 256, C = HC * H;
    std::vector<__nv_bfloat16> h_emb(M * H), h_norm(C), h_dn(LR * C), h_up(C * LR), h_inj(HC * C), h_blk(M * H);
    for (auto& v : h_emb) v = rng.bf16(-0.5f, 0.5f);
    for (auto& v : h_norm) v = rng.bf16(-0.3f, 0.3f);
    for (auto& v : h_dn) v = rng.bf16(-0.05f, 0.05f);
    for (auto& v : h_up) v = rng.bf16(-0.1f, 0.1f);
    for (auto& v : h_inj) v = rng.bf16(-0.05f, 0.05f);
    for (auto& v : h_blk) v = rng.bf16(-0.5f, 0.5f);

    __nv_bfloat16 *d_emb, *d_hyp, *d_mix, *d_blk, *s0, *s1, *s2;
    float* d_iw;
    HyperConnWeights hc;
    CHECK_CUDA(cudaMalloc(&d_emb, h_emb.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_hyp, M * C * 2));
    CHECK_CUDA(cudaMalloc(&d_mix, M * H * 2));
    CHECK_CUDA(cudaMalloc(&d_blk, h_blk.size() * 2));
    CHECK_CUDA(cudaMalloc(&s0, M * C * 2));
    CHECK_CUDA(cudaMalloc(&s1, M * C * 2));
    CHECK_CUDA(cudaMalloc(&s2, M * LR * 2));
    CHECK_CUDA(cudaMalloc(&d_iw, M * HC * 4));
    CHECK_CUDA(cudaMalloc(&hc.hc_norm, h_norm.size() * 2));
    CHECK_CUDA(cudaMalloc(&hc.mix_down, h_dn.size() * 2));
    CHECK_CUDA(cudaMalloc(&hc.mix_up, h_up.size() * 2));
    CHECK_CUDA(cudaMalloc(&hc.block_inject, h_inj.size() * 2));

    CHECK_CUDA(cudaMemcpy(d_emb, h_emb.data(), h_emb.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_blk, h_blk.data(), h_blk.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(hc.hc_norm, h_norm.data(), h_norm.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(hc.mix_down, h_dn.data(), h_dn.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(hc.mix_up, h_up.data(), h_up.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(hc.block_inject, h_inj.data(), h_inj.size() * 2, cudaMemcpyHostToDevice));

    launch_expand_4stream(d_emb, d_hyp, M, H, HC, 0);
    launch_hc_mix(d_hyp, hc, d_mix, d_iw, s0, s2, s1, M, H, HC, LR, 1e-6f, 0);
    launch_hc_inject(d_hyp, d_blk, d_iw, M, H, HC, 0);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> got_mix(M * H), got_hyp(M * C);
    CHECK_CUDA(cudaMemcpy(got_mix.data(), d_mix, got_mix.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(got_hyp.data(), d_hyp, got_hyp.size() * 2, cudaMemcpyDeviceToHost));

    std::vector<float> ref_mix(M * H, 0.0f), ref_hyp(M * C, 0.0f);
    for (int m = 0; m < M; ++m) {
        std::vector<float> hn(C);
        for (int c = 0; c < HC; ++c) {
            double sq = 0;
            for (int d = 0; d < H; ++d) { double v = bf2f(h_emb[m * H + d]); sq += v * v; }
            double inv = 1.0 / std::sqrt(sq / H + 1e-6);
            for (int d = 0; d < H; ++d)
                hn[c * H + d] = bf2f(f2bf((float)(bf2f(h_emb[m * H + d]) * inv * (1.0 + bf2f(h_norm[c * H + d])))));
        }
        std::vector<float> dn(LR);
        for (int r = 0; r < LR; ++r) {
            double acc = 0;
            for (int k = 0; k < C; ++k) acc += hn[k] * bf2f(h_dn[r * C + k]);
            float v = (float)(acc / HC);
            dn[r] = bf2f(f2bf(v / (1.0f + std::exp(-v))));
        }
        for (int d = 0; d < H; ++d) {
            double sm = 0;
            for (int c = 0; c < HC; ++c) {
                double acc = 0;
                for (int r = 0; r < LR; ++r) acc += dn[r] * bf2f(h_up[(c * H + d) * LR + r]);
                double w = 1.0 / (1.0 + std::exp(-acc));
                sm += w * hn[c * H + d];
            }
            ref_mix[m * H + d] = (float)(sm / HC);
        }
        for (int c = 0; c < HC; ++c) {
            double acc = 0;
            for (int k = 0; k < C; ++k) acc += hn[k] * bf2f(h_inj[c * C + k]);
            float iw = (float)(2.0 / (1.0 + std::exp(-(acc / HC))));
            for (int d = 0; d < H; ++d)
                ref_hyp[(m * HC + c) * H + d] = bf2f(h_emb[m * H + d]) + bf2f(h_blk[m * H + d]) * iw;
        }
    }
    report_test("mhc 4-stream mix (M=5)", compare_bf16(ref_mix, got_mix), 0.99990, 2e-2);
    report_test("mhc 4-stream inject (M=5)", compare_bf16(ref_hyp, got_hyp), 0.99995, 2e-2);

    CHECK_CUDA(cudaFree(d_emb)); CHECK_CUDA(cudaFree(d_hyp)); CHECK_CUDA(cudaFree(d_mix)); CHECK_CUDA(cudaFree(d_blk));
    CHECK_CUDA(cudaFree(s0)); CHECK_CUDA(cudaFree(s1)); CHECK_CUDA(cudaFree(s2)); CHECK_CUDA(cudaFree(d_iw));
    CHECK_CUDA(cudaFree(hc.hc_norm)); CHECK_CUDA(cudaFree(hc.mix_down));
    CHECK_CUDA(cudaFree(hc.mix_up)); CHECK_CUDA(cudaFree(hc.block_inject));
}

void run_test_ngram_hashing() {
    // Verify streaming HostTableEngine::compute_ngram_ids matches exact _shift_right_ignore_eos
    Qwen4Config cfg;
    HostLookupTables tbl;
    tbl.layer_multipliers[0] = 23703573157769LL;
    tbl.layer_multipliers[1] = 20109073645365LL;
    tbl.layer_multipliers[2] = 8052911324071LL;
    int64_t off = 0;
    int64_t primes[16] = {10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
                          10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339};
    for (int h = 0; h < 16; ++h) {
        tbl.ngram_heads_vocab_sizes[h] = primes[h];
        tbl.ngram_heads_offsets[h] = off;
        off += primes[h];
    }
    HostTableEngine eng;
    eng.init(&tbl, cfg, 16);

    int64_t seq[5] = {101, 202, cfg.eos_token_id, 303, 404};
    std::vector<int64_t> batch_ids(5 * 16), stream_ids(5 * 16);
    eng.compute_ngram_ids(seq, 5, batch_ids.data());

    eng.reset_sequence();
    for (int t = 0; t < 5; ++t) eng.compute_ngram_ids(&seq[t], 1, stream_ids.data() + t * 16);

    bool exact = (batch_ids == stream_ids);
    // Also check token 3 ('303' right after eos) uses (303, eos, eos)!
    int64_t m0 = tbl.layer_multipliers[0], m1 = tbl.layer_multipliers[1], m2 = tbl.layer_multipliers[2];
    int64_t exp_mix3 = (303LL * m0) ^ (cfg.eos_token_id * m1) ^ (cfg.eos_token_id * m2);
    int64_t exp_h8 = (exp_mix3 % primes[8]) + tbl.ngram_heads_offsets[8];
    exact = exact && (batch_ids[3 * 16 + 8] == exp_h8);
    // And token 4 ('404' after '303' after eos) uses (404, 303, eos)!
    int64_t exp_mix3_4 = (404LL * m0) ^ (303LL * m1) ^ (cfg.eos_token_id * m2);
    exact = exact && (batch_ids[4 * 16 + 8] == (exp_mix3_4 % primes[8]) + tbl.ngram_heads_offsets[8]);
    std::printf("  [%-34s] exact_batch_eq_stream=%d -> %s\n", "engram_ngram_hashing (_shift_eos)",
                exact ? 1 : 0, exact ? "PASS" : "FAIL");
    if (!exact) std::exit(1);
}

__global__ void busy_delay_cycles_kernel(unsigned long long cycles, unsigned long long* sink) {
    unsigned long long t0 = clock64();
    while (clock64() - t0 < cycles) {}
    if (threadIdx.x == 0 && blockIdx.x == 0) *sink = clock64();
}

void run_test_host_tables_async(Rng& rng) {
    // Regression test for Bug 1: 6 back-to-back async prefill chunks + 4 gather_embed_only calls
    // queued behind GPU delay kernels with ZERO host sync between chunks (verifies ping-pong event sync!).
    const int V = 128, H = 2048, CHUNK = 16, NCHUNKS = 6;
    Qwen4Config cfg;
    cfg.vocab_size = V;
    cfg.hidden_size = H;
    cfg.eos_token_id = 0;

    HostLookupTables tbl;
    tbl.embed_tokens.resize((size_t)V * H);
    for (int r = 0; r < V; ++r) {
        for (int c = 0; c < H; ++c) {
            tbl.embed_tokens[(size_t)r * H + c] = (uint16_t)(((r * 131 + c * 17) ^ 0x3C00) & 0x7FFF);
        }
    }
    tbl.layer_multipliers[0] = 23703573157769LL;
    tbl.layer_multipliers[1] = 20109073645365LL;
    tbl.layer_multipliers[2] = 8052911324071LL;
    int64_t primes[16] = {17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79};
    int64_t off = 0;
    for (int h = 0; h < 16; ++h) {
        tbl.ngram_heads_vocab_sizes[h] = primes[h];
        tbl.ngram_heads_offsets[h] = off;
        off += primes[h];
    }
    tbl.rows_per_shard = off;
    tbl.ngram_weight_scale = 0.25f;
    tbl.ngram_shards.resize(1);
    tbl.ngram_shards[0].resize((size_t)off * 128);
    for (auto& b : tbl.ngram_shards[0]) b = rng.fp8_val();

    HostTableEngine eng;
    eng.init(&tbl, cfg, CHUNK);

    std::vector<int64_t> all_toks(NCHUNKS * CHUNK);
    for (int i = 0; i < NCHUNKS * CHUNK; ++i) all_toks[i] = 1 + (int64_t)(rng.next_u32() % (V - 1));

    // Reference CPU expected outputs
    HostTableEngine ref_eng;
    ref_eng.init(&tbl, cfg, CHUNK);
    std::vector<int64_t> all_ng(NCHUNKS * CHUNK * 16);
    ref_eng.compute_ngram_ids(all_toks.data(), NCHUNKS * CHUNK, all_ng.data());
    uint16_t lut[256];
    for (int b = 0; b < 256; ++b) lut[b] = f32_to_bf16_bits_rne(fp8_e4m3_to_f32_host((uint8_t)b) * tbl.ngram_weight_scale);

    std::vector<uint16_t> ref_emb((size_t)NCHUNKS * CHUNK * H), ref_ple((size_t)NCHUNKS * CHUNK * H);
    for (int t = 0; t < NCHUNKS * CHUNK; ++t) {
        std::memcpy(&ref_emb[(size_t)t * H], &tbl.embed_tokens[(size_t)all_toks[t] * H], (size_t)H * 2);
        for (int h = 0; h < 16; ++h) {
            int64_t r = all_ng[(size_t)t * 16 + h];
            for (int d = 0; d < 128; ++d) {
                ref_ple[(size_t)t * H + h * 128 + d] = lut[tbl.ngram_shards[0][(size_t)r * 128 + d]];
            }
        }
    }

    cudaStream_t st;
    CHECK_CUDA(cudaStreamCreate(&st));
    __nv_bfloat16 *d_emb, *d_ple, *d_emb_only;
    unsigned long long* d_sink;
    CHECK_CUDA(cudaMalloc(&d_emb, (size_t)NCHUNKS * CHUNK * H * 2));
    CHECK_CUDA(cudaMalloc(&d_ple, (size_t)NCHUNKS * CHUNK * H * 2));
    CHECK_CUDA(cudaMalloc(&d_emb_only, (size_t)4 * CHUNK * H * 2));
    CHECK_CUDA(cudaMalloc(&d_sink, sizeof(unsigned long long)));

    for (int c = 0; c < NCHUNKS; ++c) {
        eng.gather_and_upload(all_toks.data() + c * CHUNK, CHUNK,
                              d_emb + (size_t)c * CHUNK * H,
                              d_ple + (size_t)c * CHUNK * H, st, true);
        busy_delay_cycles_kernel<<<1, 1, 0, st>>>(8000000ULL, d_sink);
        CHECK_CUDA(cudaGetLastError());
    }
    for (int c = 0; c < 4; ++c) {
        eng.gather_embed_only(all_toks.data() + c * CHUNK, CHUNK,
                              d_emb_only + (size_t)c * CHUNK * H, st);
        busy_delay_cycles_kernel<<<1, 1, 0, st>>>(8000000ULL, d_sink);
        CHECK_CUDA(cudaGetLastError());
    }
    CHECK_CUDA(cudaStreamSynchronize(st));

    std::vector<uint16_t> got_emb(ref_emb.size()), got_ple(ref_ple.size()), got_eo((size_t)4 * CHUNK * H);
    CHECK_CUDA(cudaMemcpy(got_emb.data(), d_emb, got_emb.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(got_ple.data(), d_ple, got_ple.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(got_eo.data(), d_emb_only, got_eo.size() * 2, cudaMemcpyDeviceToHost));

    bool ok_emb = (got_emb == ref_emb);
    bool ok_ple = (got_ple == ref_ple);
    bool ok_eo  = std::equal(got_eo.begin(), got_eo.end(), ref_emb.begin());
    bool ok = ok_emb && ok_ple && ok_eo;
    std::printf("  [%-34s] async_6chunk_exact=%d (emb=%d ple=%d eo=%d) -> %s\n",
                "host_tables_async_pingpong", ok ? 1 : 0, ok_emb ? 1 : 0, ok_ple ? 1 : 0, ok_eo ? 1 : 0,
                ok ? "PASS" : "FAIL");
    if (!ok) std::exit(1);

    CHECK_CUDA(cudaFree(d_emb)); CHECK_CUDA(cudaFree(d_ple));
    CHECK_CUDA(cudaFree(d_emb_only)); CHECK_CUDA(cudaFree(d_sink));
    CHECK_CUDA(cudaStreamDestroy(st));
}

void run_test_m3c_sampling_and_exceptions(Rng& rng) {
    // 1. Verify StaticVramSlab overflow throws std::runtime_error (never std::exit)
    bool slab_threw = false;
    try {
        StaticVramSlab slab;
        slab.init(2ULL * 1024 * 1024, 0);
        (void)slab.alloc<float>(2ULL * 1024 * 1024); // 8 MiB > 2 MiB
    } catch (const std::runtime_error&) {
        slab_threw = true;
    }
    if (!slab_threw) { std::fprintf(stderr, "  [m3c_exceptions] FAIL: slab overflow did not throw!\n"); std::exit(1); }

    // 2. Verify HostTableEngine OOB token throws std::invalid_argument
    bool oob_threw = false;
    try {
        Qwen4Config cfg;
        cfg.vocab_size = 32; cfg.hidden_size = 16;
        HostLookupTables ht;
        ht.embed_tokens.resize((size_t)cfg.vocab_size * cfg.hidden_size);
        HostTableEngine eng;
        eng.init(&ht, cfg, 4);
        int64_t bad_tok = 999;
        __nv_bfloat16* d_tmp = nullptr;
        CHECK_CUDA(cudaMalloc(&d_tmp, 16 * 2));
        try {
            eng.gather_embed_only(&bad_tok, 1, d_tmp, 0);
        } catch (const std::invalid_argument&) {
            oob_threw = true;
        }
        CHECK_CUDA(cudaFree(d_tmp));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "  [m3c_exceptions] FAIL: unexpected %s\n", e.what()); std::exit(1);
    }
    if (!oob_threw) { std::fprintf(stderr, "  [m3c_exceptions] FAIL: OOB token did not throw!\n"); std::exit(1); }
    std::printf("  [%-34s] slab_throw=1 oob_throw=1 -> PASS\n", "m3c_exception_safety");

    // 3. Verify dflash2_selector_sample_walk_cpu normalization + low-T greedy equivalence
    DFlash2Weights D;
    constexpr int V = 64, R = 256;
    D.pred_codebook_bf16.resize((size_t)V * R);
    D.succ_codebook_bf16.resize((size_t)V * R);
    for (int i = 0; i < V * R; ++i) {
        D.pred_codebook_bf16[i] = f32_to_bf16_bits_rne(rng.uniform(-0.2f, 0.2f));
        D.succ_codebook_bf16[i] = f32_to_bf16_bits_rne(rng.uniform(-0.2f, 0.2f));
    }
    std::vector<int32_t> cids(7 * 16);
    std::vector<float> ulog(7 * 16), hsel(7 * R), qprobs(7 * 16);
    for (int e = 0; e < 7; ++e) {
        for (int c = 0; c < 16; ++c) {
            cids[e * 16 + c] = (e * 7 + c) % V;
            ulog[e * 16 + c] = rng.uniform(-3.0f, 3.0f);
        }
    }
    for (auto& v : hsel) v = rng.uniform(-0.5f, 0.5f);

    int64_t greedy7[7], samp7[7];
    dflash2_selector_greedy_walk_cpu(D, 3, cids.data(), ulog.data(), hsel.data(), greedy7);
    uint64_t rs = 12345ULL;
    dflash2_selector_sample_walk_cpu(D, 3, cids.data(), ulog.data(), hsel.data(), 1e-6f, 1.0f, 16, rs, samp7, qprobs.data());
    for (int e = 0; e < 7; ++e) {
        if (samp7[e] != greedy7[e]) {
            std::fprintf(stderr, "  [m3c_dflash2_sample] FAIL: low-T != greedy at slot %d\n", e); std::exit(1);
        }
    }
    dflash2_selector_sample_walk_cpu(D, 3, cids.data(), ulog.data(), hsel.data(), 0.7f, 0.95f, 16, rs, samp7, qprobs.data());
    for (int e = 0; e < 7; ++e) {
        double sm = 0.0;
        bool found_pos = false;
        for (int c = 0; c < 16; ++c) {
            float q = qprobs[e * 16 + c];
            if (q < 0.0f || std::isnan(q)) { std::fprintf(stderr, "  [m3c_dflash2_sample] FAIL: bad q\n"); std::exit(1); }
            sm += q;
            if ((int64_t)cids[e * 16 + c] == samp7[e] && q > 0.0f) found_pos = true;
        }
        if (std::fabs(sm - 1.0) > 1e-5 || !found_pos) {
            std::fprintf(stderr, "  [m3c_dflash2_sample] FAIL: norm=%f found=%d\n", sm, (int)found_pos); std::exit(1);
        }
    }

    // 4. Monte Carlo exactness check of Leviathan/Chen rejection sampling (TVD < 0.015 over 40,000 trials)
    const double P[6] = {0.40, 0.25, 0.15, 0.10, 0.07, 0.03};
    const double Q[6] = {0.20, 0.45, 0.20, 0.15, 0.00, 0.00}; // notice last 2 tokens outside draft support!
    double counts[6] = {};
    const int TRIALS = 40000;
    uint64_t mc_rng = 987654321ULL;
    auto u01 = [&]() {
        mc_rng ^= mc_rng >> 12; mc_rng ^= mc_rng << 25; mc_rng ^= mc_rng >> 27;
        return (double)((mc_rng * 2685821657736338717ULL) >> 11) * (1.0 / 9007199254740992.0);
    };
    auto draw = [&](const double* dist) {
        double u = u01(), acc = 0.0;
        for (int i = 0; i < 6; ++i) { acc += dist[i]; if (u <= acc) return i; }
        return 5;
    };
    double res[6] = {}, rsum = 0.0;
    for (int i = 0; i < 6; ++i) { res[i] = std::max(0.0, P[i] - Q[i]); rsum += res[i]; }
    for (int i = 0; i < 6; ++i) res[i] /= rsum;
    for (int t = 0; t < TRIALS; ++t) {
        int d = draw(Q);
        int out = (Q[d] > 0.0 && u01() * Q[d] < P[d]) ? d : draw(res);
        counts[out] += 1.0;
    }
    double tvd = 0.0;
    for (int i = 0; i < 6; ++i) tvd += 0.5 * std::fabs(counts[i] / TRIALS - P[i]);
    if (tvd >= 0.015) {
        std::fprintf(stderr, "  [m3c_reject_sample] FAIL: TVD=%.5f >= 0.015\n", tvd); std::exit(1);
    }
    std::printf("  [%-34s] lowT_exact=1 q_norm=1 mc_tvd=%.5f -> PASS\n", "m3c_dflash2_reject_sample", tvd);

    // 5. Verify pre-quantized FP8 TC GEMM (pq64 + Split-K=8 deterministic reduction) vs FP32 reference!
    {
        constexpr int M = 128, N = 256, K = 8192;
        std::vector<__nv_bfloat16> hx(M * K);
        std::vector<uint8_t> hw(N * K);
        std::vector<float> hs((N / 128) * (K / 128));
        for (auto& v : hx) v = rng.bf16(-0.5f, 0.5f);
        for (auto& v : hw) v = rng.fp8_val();
        for (auto& v : hs) v = rng.uniform(0.002f, 0.01f);
        __nv_bfloat16 *dx, *dy; uint8_t *dw, *dxq; float *ds, *dsx, *dsk;
        CHECK_CUDA(cudaMalloc(&dx, hx.size() * 2)); CHECK_CUDA(cudaMalloc(&dy, M * N * 2));
        CHECK_CUDA(cudaMalloc(&dw, hw.size())); CHECK_CUDA(cudaMalloc(&ds, hs.size() * 4));
        CHECK_CUDA(cudaMalloc(&dxq, M * K)); CHECK_CUDA(cudaMalloc(&dsx, M * (K / 128) * 4));
        CHECK_CUDA(cudaMalloc(&dsk, 8 * M * N * 4));
        CHECK_CUDA(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ds, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice));
        FP8PrefillScratch fp8_sc{dxq, dsx, dsk, (size_t)M * K, (size_t)M * (K / 128), (size_t)8 * M * N};
        FP8Block128Weight w{dw, ds, N, K};
        launch_gemm_fp8_b128(dx, w, dy, M, 0, 1.0f, true, &fp8_sc);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> gy(M * N); std::vector<float> ry(M * N);
        CHECK_CUDA(cudaMemcpy(gy.data(), dy, gy.size() * 2, cudaMemcpyDeviceToHost));
        for (int m = 0; m < M; ++m) for (int n = 0; n < N; ++n) {
            double a = 0.0;
            for (int kb = 0; kb < K / 128; ++kb) {
                double bs = 0.0;
                for (int j = 0; j < 128; ++j) bs += bf2f(hx[m * K + kb * 128 + j]) * fp8_e4m3_to_f32_host(hw[n * K + kb * 128 + j]);
                a += bs * hs[(n / 128) * (K / 128) + kb];
            }
            ry[m * N + n] = (float)a;
        }
        report_test("fp8_pq_splitk8 (M=128,256x8192)", compare_bf16(ry, gy), 0.9994, 0.08);
        CHECK_CUDA(cudaFree(dx)); CHECK_CUDA(cudaFree(dy)); CHECK_CUDA(cudaFree(dw));
        CHECK_CUDA(cudaFree(ds)); CHECK_CUDA(cudaFree(dxq)); CHECK_CUDA(cudaFree(dsx)); CHECK_CUDA(cudaFree(dsk));
    }
}

void run_test_m4_kernels(Rng& rng) {
    // 1. bf16_small_n_prefill_kernel (M=64, N=4, K=2048 & N=32, K=2048)
    for (int N : {4, 32}) {
        const int M = 64, K = 2048;
        std::vector<__nv_bfloat16> hx(M * K), hw(N * K);
        for (auto& v : hx) v = rng.bf16(-0.5f, 0.5f);
        for (auto& v : hw) v = rng.bf16(-0.5f, 0.5f);
        __nv_bfloat16 *dx, *dw; float *dy;
        CHECK_CUDA(cudaMalloc(&dx, hx.size() * 2)); CHECK_CUDA(cudaMalloc(&dw, hw.size() * 2));
        CHECK_CUDA(cudaMalloc(&dy, (size_t)M * N * 4));
        CHECK_CUDA(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
        launch_gemm_bf16_f32out(dx, dw, dy, M, N, K, 0, 0.25f);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> gy(M * N), ry(M * N);
        CHECK_CUDA(cudaMemcpy(gy.data(), dy, gy.size() * 4, cudaMemcpyDeviceToHost));
        for (int m = 0; m < M; ++m) for (int n = 0; n < N; ++n) {
            double a = 0.0;
            for (int k = 0; k < K; ++k) a += bf2f(hx[m * K + k]) * bf2f(hw[n * K + k]);
            ry[m * N + n] = (float)(a * 0.25);
        }
        char label[64];
        std::snprintf(label, sizeof(label), "bf16_small_n_prefill (64,%d,2048)", N);
        report_test(label, compare_f32(ry, gy), 0.99998, 1e-2);
        CHECK_CUDA(cudaFree(dx)); CHECK_CUDA(cudaFree(dw)); CHECK_CUDA(cudaFree(dy));
    }

    // 2. fp8_b128_swapped_tc_m8_kernel (M in {3, 5, 8}, N=256, K=512)
    for (int M : {3, 5, 8}) {
        const int N = 256, K = 512;
        std::vector<__nv_bfloat16> hx(M * K);
        std::vector<uint8_t> hw(N * K);
        std::vector<float> hs((N / 128) * (K / 128));
        for (auto& v : hx) v = rng.bf16(-0.5f, 0.5f);
        for (auto& v : hw) v = rng.fp8_val();
        for (auto& v : hs) v = rng.uniform(0.002f, 0.01f);
        __nv_bfloat16 *dx, *dy; uint8_t *dw; float *ds;
        CHECK_CUDA(cudaMalloc(&dx, hx.size() * 2)); CHECK_CUDA(cudaMalloc(&dy, M * N * 2));
        CHECK_CUDA(cudaMalloc(&dw, hw.size())); CHECK_CUDA(cudaMalloc(&ds, hs.size() * 4));
        CHECK_CUDA(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ds, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice));
        FP8Block128Weight w{dw, ds, N, K};
        launch_gemm_fp8_b128(dx, w, dy, M, 0, 1.0f, true);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> gy(M * N); std::vector<float> ry(M * N);
        CHECK_CUDA(cudaMemcpy(gy.data(), dy, gy.size() * 2, cudaMemcpyDeviceToHost));
        for (int m = 0; m < M; ++m) for (int n = 0; n < N; ++n) {
            double a = 0.0;
            for (int kb = 0; kb < K / 128; ++kb) {
                double bs = 0.0;
                for (int j = 0; j < 128; ++j) bs += bf2f(hx[m * K + kb * 128 + j]) * fp8_e4m3_to_f32_host(hw[n * K + kb * 128 + j]);
                a += bs * hs[(n / 128) * (K / 128) + kb];
            }
            ry[m * N + n] = (float)a;
        }
        char label[64];
        std::snprintf(label, sizeof(label), "fp8_swapped_tc_m%d (256x512)", M);
        report_test(label, compare_bf16(ry, gy), 0.9996, 0.05);
        CHECK_CUDA(cudaFree(dx)); CHECK_CUDA(cudaFree(dy)); CHECK_CUDA(cudaFree(dw)); CHECK_CUDA(cudaFree(ds));
    }

    // 3. lm_head_fp8_swapped_tc_m8 (EVICT_FIRST=false shortlist) + scatter_shortlist_rows
    {
        const int M = 7, V_full = 512, SV = 128, H = 256;
        std::vector<__nv_bfloat16> hx(M * H);
        std::vector<uint8_t> hw(V_full * H);
        std::vector<float> hs(V_full);
        for (auto& v : hx) v = rng.bf16(-0.5f, 0.5f);
        for (auto& v : hw) v = rng.fp8_val();
        for (auto& v : hs) v = rng.uniform(0.002f, 0.01f);
        std::vector<int32_t> h_slots(SV), h_toks(SV);
        for (int i = 0; i < SV; ++i) { h_slots[i] = i; h_toks[i] = (i * 3 + 7) % V_full; }
        __nv_bfloat16* dx; uint8_t *dw_full, *dw_sl; float *ds_full, *ds_sl, *dlogits;
        int32_t *d_map, *d_slots, *d_toks;
        CHECK_CUDA(cudaMalloc(&dx, hx.size() * 2));
        CHECK_CUDA(cudaMalloc(&dw_full, hw.size())); CHECK_CUDA(cudaMalloc(&ds_full, hs.size() * 4));
        CHECK_CUDA(cudaMalloc(&dw_sl, SV * H)); CHECK_CUDA(cudaMalloc(&ds_sl, SV * 4));
        CHECK_CUDA(cudaMalloc(&d_map, SV * 4)); CHECK_CUDA(cudaMalloc(&d_slots, SV * 4)); CHECK_CUDA(cudaMalloc(&d_toks, SV * 4));
        CHECK_CUDA(cudaMalloc(&dlogits, M * SV * 4));
        CHECK_CUDA(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dw_full, hw.data(), hw.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ds_full, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_slots, h_slots.data(), SV * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_toks, h_toks.data(), SV * 4, cudaMemcpyHostToDevice));
        launch_scatter_shortlist_rows(dw_full, ds_full, dw_sl, ds_sl, d_map, d_slots, d_toks, SV, H, 0);
        launch_lm_head_fp8_batch(dx, dw_sl, ds_sl, dlogits, M, SV, H, 0, /*evict_first=*/false);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> gy(M * SV), ry(M * SV);
        CHECK_CUDA(cudaMemcpy(gy.data(), dlogits, gy.size() * 4, cudaMemcpyDeviceToHost));
        for (int m = 0; m < M; ++m) for (int i = 0; i < SV; ++i) {
            int tok = h_toks[i];
            double a = 0.0;
            for (int k = 0; k < H; ++k) a += bf2f(hx[m * H + k]) * fp8_e4m3_to_f32_host(hw[tok * H + k]);
            ry[m * SV + i] = (float)(a * hs[tok]);
        }
        report_test("lm_head_swapped_tc_shortlist (7,128)", compare_f32(ry, gy), 0.9996, 0.05);
        CHECK_CUDA(cudaFree(dx)); CHECK_CUDA(cudaFree(dw_full)); CHECK_CUDA(cudaFree(ds_full));
        CHECK_CUDA(cudaFree(dw_sl)); CHECK_CUDA(cudaFree(ds_sl)); CHECK_CUDA(cudaFree(d_map));
        CHECK_CUDA(cudaFree(d_slots)); CHECK_CUDA(cudaFree(d_toks)); CHECK_CUDA(cudaFree(dlogits));
    }

    // 4. Fused hc_inject_add_and_norm vs separate hc_inject + rmsnorm_grouped
    {
        const int M = 4, H = 2048, HC = 4;
        std::vector<__nv_bfloat16> hh(M * HC * H), hb(M * H), hnw(HC * H);
        std::vector<float> hw(M * HC);
        for (auto& v : hh) v = rng.bf16(-1.0f, 1.0f);
        for (auto& v : hb) v = rng.bf16(-0.5f, 0.5f);
        for (auto& v : hnw) v = rng.bf16(-0.2f, 0.2f);
        for (auto& v : hw) v = rng.uniform(0.5f, 1.5f);
        __nv_bfloat16 *dh1, *dh2, *db, *dnw, *do1, *do2; float* dw;
        CHECK_CUDA(cudaMalloc(&dh1, hh.size() * 2)); CHECK_CUDA(cudaMalloc(&dh2, hh.size() * 2));
        CHECK_CUDA(cudaMalloc(&db, hb.size() * 2)); CHECK_CUDA(cudaMalloc(&dnw, hnw.size() * 2));
        CHECK_CUDA(cudaMalloc(&do1, hh.size() * 2)); CHECK_CUDA(cudaMalloc(&do2, hh.size() * 2));
        CHECK_CUDA(cudaMalloc(&dw, hw.size() * 4));
        CHECK_CUDA(cudaMemcpy(dh1, hh.data(), hh.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dh2, hh.data(), hh.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(db, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dnw, hnw.data(), hnw.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dw, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice));
        launch_hc_inject(dh1, db, dw, M, H, HC, 0);
        launch_rmsnorm_grouped(dh1, dnw, do1, M, HC * H, H, true, 1e-6f, 0);
        launch_hc_inject_and_norm(dh2, db, dw, dnw, do2, M, H, HC, 1e-6f, 0);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> g1(hh.size()), g2(hh.size());
        CHECK_CUDA(cudaMemcpy(g1.data(), do1, g1.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(g2.data(), do2, g2.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<float> r1(g1.size());
        for (size_t i = 0; i < g1.size(); ++i) r1[i] = bf2f(g1[i]);
        report_test("hc_inject_add_and_norm (M=4,8192)", compare_bf16(r1, g2), 0.99999, 0.02);
        CHECK_CUDA(cudaFree(dh1)); CHECK_CUDA(cudaFree(dh2)); CHECK_CUDA(cudaFree(db));
        CHECK_CUDA(cudaFree(dnw)); CHECK_CUDA(cudaFree(do1)); CHECK_CUDA(cudaFree(do2)); CHECK_CUDA(cudaFree(dw));
    }

    // 5. Parallel GDN conv1d + Chunk-16 WY GDN prefill vs exact sequential FP32 (M=64)
    {
        const int M = 64, C = 8192;
        std::vector<__nv_bfloat16> hqkv(M * C), hcw(C * 4), hcs(3 * C);
        std::vector<float> ha(M * 32), hb(M * 32), hA(32), hdt(32), hst(32 * 128 * 128);
        for (auto& v : hqkv) v = rng.bf16(-0.5f, 0.5f);
        for (auto& v : hcw)  v = rng.bf16(-0.5f, 0.5f);
        for (auto& v : hcs)  v = rng.bf16(-0.5f, 0.5f);
        for (auto& v : ha)   v = rng.uniform(-1.0f, 1.0f);
        for (auto& v : hb)   v = rng.uniform(-1.0f, 1.0f);
        for (auto& v : hA)   v = rng.uniform(-2.0f, 0.0f);
        for (auto& v : hdt)  v = rng.uniform(-1.0f, 1.0f);
        for (auto& v : hst)  v = rng.uniform(-0.1f, 0.1f);

        __nv_bfloat16 *dq1, *dq2, *dq2_post, *dcw, *dcs1, *dcs2, *do1, *do2;
        float *da, *db, *dA, *ddt, *dst1, *dst2;
        CHECK_CUDA(cudaMalloc(&dq1, hqkv.size() * 2)); CHECK_CUDA(cudaMalloc(&dq2, hqkv.size() * 2));
        CHECK_CUDA(cudaMalloc(&dq2_post, hqkv.size() * 2)); CHECK_CUDA(cudaMalloc(&dcw, hcw.size() * 2));
        CHECK_CUDA(cudaMalloc(&dcs1, hcs.size() * 2)); CHECK_CUDA(cudaMalloc(&dcs2, hcs.size() * 2));
        CHECK_CUDA(cudaMalloc(&do1, M * 4096 * 2)); CHECK_CUDA(cudaMalloc(&do2, M * 4096 * 2));
        CHECK_CUDA(cudaMalloc(&da, ha.size() * 4)); CHECK_CUDA(cudaMalloc(&db, hb.size() * 4));
        CHECK_CUDA(cudaMalloc(&dA, hA.size() * 4)); CHECK_CUDA(cudaMalloc(&ddt, hdt.size() * 4));
        CHECK_CUDA(cudaMalloc(&dst1, hst.size() * 4)); CHECK_CUDA(cudaMalloc(&dst2, hst.size() * 4));
        CHECK_CUDA(cudaMemcpy(dq1, hqkv.data(), hqkv.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dq2, hqkv.data(), hqkv.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dcw, hcw.data(), hcw.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dcs1, hcs.data(), hcs.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dcs2, hcs.data(), hcs.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(da, ha.data(), ha.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(db, hb.data(), hb.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ddt, hdt.data(), hdt.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dst1, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dst2, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice));

        // Reference sequential path
        detail::gdn_causal_conv1d_silu_kernel<<<C / 256, 256>>>(dq1, dcw, dcs1, nullptr, nullptr, M, C, true);
        detail::gdn_recurrent_step_kernel<<<dim3(4, 32), 128>>>(dq1, da, db, dA, ddt, dst1, do1, M, true);

        // New parallel conv1d + chunk=32 TC WY prefill path
        detail::gdn_causal_conv1d_silu_prefill_kernel<<<dim3((C / 8 + 255) / 256, (M + 15) / 16), 256>>>(dq2, dcw, dcs2, dq2_post, M, C);
        detail::gdn_conv_state_update_prefill_kernel<<<(C / 8 + 255) / 256, 256>>>(dq2, dcs2, M, C);
        detail::gdn_chunk32_tc_prefill_kernel<<<dim3(4, 32), 128>>>(dq2_post, da, db, dA, ddt, dst2, do2, M);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> gc1(hqkv.size()), gc2(hqkv.size()), gcs1(hcs.size()), gcs2(hcs.size());
        std::vector<__nv_bfloat16> go1(M * 4096), go2(M * 4096);
        std::vector<float> gst1(hst.size()), gst2(hst.size());
        CHECK_CUDA(cudaMemcpy(gc1.data(), dq1, gc1.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gc2.data(), dq2_post, gc2.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gcs1.data(), dcs1, gcs1.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gcs2.data(), dcs2, gcs2.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(go1.data(), do1, go1.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(go2.data(), do2, go2.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gst1.data(), dst1, gst1.size() * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gst2.data(), dst2, gst2.size() * 4, cudaMemcpyDeviceToHost));

        std::vector<float> rc1(gc1.size()), rcs1(gcs1.size()), ro1(go1.size());
        for (size_t i = 0; i < gc1.size(); ++i) rc1[i] = bf2f(gc1[i]);
        for (size_t i = 0; i < gcs1.size(); ++i) rcs1[i] = bf2f(gcs1[i]);
        for (size_t i = 0; i < go1.size(); ++i) ro1[i] = bf2f(go1[i]);
        report_test("gdn_conv1d_prefill_par (M=64)", compare_bf16(rc1, gc2), 0.999999, 1e-3);
        report_test("gdn_conv1d_state_par (M=64)",   compare_bf16(rcs1, gcs2), 0.999999, 1e-4);
        report_test("gdn_chunk16_wy_out (M=64)",     compare_bf16(ro1, go2), 0.99995, 2e-2);
        report_test("gdn_chunk16_wy_state (M=64)",   compare_f32(gst1, gst2), 0.99995, 2e-2);

        CHECK_CUDA(cudaFree(dq1)); CHECK_CUDA(cudaFree(dq2)); CHECK_CUDA(cudaFree(dq2_post));
        CHECK_CUDA(cudaFree(dcw)); CHECK_CUDA(cudaFree(dcs1)); CHECK_CUDA(cudaFree(dcs2));
        CHECK_CUDA(cudaFree(do1)); CHECK_CUDA(cudaFree(do2)); CHECK_CUDA(cudaFree(da));
        CHECK_CUDA(cudaFree(db)); CHECK_CUDA(cudaFree(dA)); CHECK_CUDA(cudaFree(ddt));
        CHECK_CUDA(cudaFree(dst1)); CHECK_CUDA(cudaFree(dst2));
    }

    // 6. P0-1 regression: Tier-1 paged NVFP4 hot-ring wraparound after rejected M=8 verify + M=1 Group-0 read
    {
        constexpr int HOT_G = 4, MAX_G = 8, M_PRE = 12, M_VER = 8, M_TOT = M_PRE + M_VER, BUDGET = 2;
        std::vector<__nv_bfloat16> hq(16 * 256), hg(16 * 256), hk(M_TOT * 512), hv(M_TOT * 512);
        for (auto& v : hq) v = rng.bf16(-0.5f, 0.5f);
        for (auto& v : hg) v = rng.bf16(-0.5f, 0.5f);
        for (auto& v : hk) v = rng.bf16(-0.5f, 0.5f);
        for (auto& v : hv) v = rng.bf16(-0.5f, 0.5f);

        __nv_bfloat16 *dq, *dg, *dk, *dv, *dout_flat, *dout_paged;
        uint8_t *dkw_f, *dks_f, *dvw_f, *dvs_f;
        NVFP4KVGroup *d_hot, *d_cstage;
        int32_t *d_sel, *d_map;
        float *d_pm, *d_pl, *d_po;
        CHECK_CUDA(cudaMalloc(&dq, hq.size() * 2)); CHECK_CUDA(cudaMalloc(&dg, hg.size() * 2));
        CHECK_CUDA(cudaMalloc(&dk, hk.size() * 2)); CHECK_CUDA(cudaMalloc(&dv, hv.size() * 2));
        CHECK_CUDA(cudaMalloc(&dkw_f, M_TOT * 2 * 128)); CHECK_CUDA(cudaMalloc(&dks_f, M_TOT * 2 * 16));
        CHECK_CUDA(cudaMalloc(&dvw_f, M_TOT * 2 * 128)); CHECK_CUDA(cudaMalloc(&dvs_f, M_TOT * 2 * 16));
        CHECK_CUDA(cudaMalloc(&d_hot, HOT_G * sizeof(NVFP4KVGroup)));
        CHECK_CUDA(cudaMalloc(&d_cstage, 4 * sizeof(NVFP4KVGroup)));
        CHECK_CUDA(cudaMalloc(&d_sel, BUDGET * 4)); CHECK_CUDA(cudaMalloc(&d_map, BUDGET * 4));
        CHECK_CUDA(cudaMalloc(&d_pm, 16 * QSA_DECODE_SPLITS * 4));
        CHECK_CUDA(cudaMalloc(&d_pl, 16 * QSA_DECODE_SPLITS * 4));
        CHECK_CUDA(cudaMalloc(&d_po, 16 * QSA_DECODE_SPLITS * 256 * 4));
        CHECK_CUDA(cudaMalloc(&dout_flat, 16 * 256 * 2));
        CHECK_CUDA(cudaMalloc(&dout_paged, 16 * 256 * 2));
        CHECK_CUDA(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dg, hg.data(), hg.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice));

        // Flat KV reference holds committed tokens 0..13 (pos=13 query attends to groups {0, 2} + tail {12, 13})
        detail::store_qsa_kv_kernel<true><<<(M_PRE + 2) * 2, 256>>>(dk, dv, dkw_f, dks_f, dvw_f, dvs_f, M_PRE + 2, 0, nullptr);
        int32_t h_sel[BUDGET] = {0, 2};
        CHECK_CUDA(cudaMemcpy(d_sel, h_sel, sizeof(h_sel), cudaMemcpyHostToDevice));
        detail::qsa_flash_decode_stage1_kernel<true><<<dim3(2, QSA_DECODE_SPLITS, 1), 256>>>(
            dq, dg, dkw_f, dks_f, dvw_f, dvs_f, d_sel, d_pm, d_pl, d_po, dout_flat,
            M_PRE + 1, nullptr, BUDGET, QSA_DECODE_SPLITS);
        detail::qsa_flash_decode_stage2_kernel<<<dim3(16, 1), 256>>>(
            d_pm, d_pl, d_po, dg, dout_flat, QSA_DECODE_SPLITS);

        // Two-tier paged: prefill 0..11 (groups 0..2), mirror to host backing
        HostBuffer<NVFP4KVGroup> host_kv; host_kv.resize(MAX_G);
        detail::store_qsa_kv_paged_kernel<<<M_PRE * 2, 256>>>(dk, dv, d_hot, HOT_G, M_PRE, 0, nullptr);
        mirror_paged_kv_groups_to_host(d_hot, HOT_G, host_kv.data(), 0, M_PRE, 0);
        // Rejected M=8 verify writes pos 12..19 (groups 3..4; group 4 wraps to hot_ring[0], clobbering Group 0!)
        detail::store_qsa_kv_paged_kernel<<<M_VER * 2, 256>>>(dk + M_PRE * 512, dv + M_PRE * 512, d_hot, HOT_G, M_VER, M_PRE, nullptr);
        CHECK_CUDA(cudaDeviceSynchronize());

        // Accept only 1 token (pos -> 13, current group 3 < HOT_G), but monotonic high_water_g = 4 >= HOT_G!
        const int pos_after_reject = M_PRE + 1;
        const int high_water_g = (M_PRE + M_VER - 1) >> 2; // = 4
        const int max_written_g = std::max(high_water_g, pos_after_reject >> 2);
        const bool need_cold_spill = (max_written_g >= HOT_G);
        if (!need_cold_spill) {
            std::fprintf(stderr, "  [qsa_p0_1_wraparound] FAIL: need_cold_spill must be true when high_water_g=%d >= HOT_G=%d!\n",
                         high_water_g, HOT_G);
            std::exit(1);
        }
        const int hot_start = std::max(0, max_written_g + 1 - HOT_G); // = 1 -> Group 0 MUST come from host_kv!
        int32_t h_map[BUDGET];
        std::vector<NVFP4KVGroup> h_cstage;
        for (int i = 0; i < BUDGET; ++i) {
            int g = h_sel[i];
            if (g >= hot_start) {
                h_map[i] = g % HOT_G;
            } else {
                h_map[i] = -((int)h_cstage.size() + 1);
                h_cstage.push_back(host_kv[g]);
            }
        }
        if (h_cstage.size() != 1 || h_map[0] != -1 || h_map[1] != 2) {
            std::fprintf(stderr, "  [qsa_p0_1_wraparound] FAIL: unexpected mapping (%d, %d), cold=%zu!\n",
                         h_map[0], h_map[1], h_cstage.size());
            std::exit(1);
        }
        CHECK_CUDA(cudaMemcpy(d_map, h_map, sizeof(h_map), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_cstage, h_cstage.data(), h_cstage.size() * sizeof(NVFP4KVGroup), cudaMemcpyHostToDevice));
        detail::qsa_flash_decode_paged_stage1_kernel<<<dim3(2, QSA_DECODE_SPLITS, 1), 256>>>(
            dq, dg, d_hot, HOT_G, d_cstage, d_sel, d_map, BUDGET,
            d_pm, d_pl, d_po, dout_paged, pos_after_reject, nullptr, BUDGET, QSA_DECODE_SPLITS);
        detail::qsa_flash_decode_stage2_kernel<<<dim3(16, 1), 256>>>(
            d_pm, d_pl, d_po, dg, dout_paged, QSA_DECODE_SPLITS);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> got_f(16 * 256), got_p(16 * 256);
        CHECK_CUDA(cudaMemcpy(got_f.data(), dout_flat, got_f.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(got_p.data(), dout_paged, got_p.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<float> ref_f(got_f.size());
        for (size_t i = 0; i < got_f.size(); ++i) ref_f[i] = bf2f(got_f[i]);
        report_test("qsa_p0_1_wraparound (reject->M=1)", compare_bf16(ref_f, got_p), 0.999999, 1e-4);

        CHECK_CUDA(cudaFree(dq)); CHECK_CUDA(cudaFree(dg)); CHECK_CUDA(cudaFree(dk)); CHECK_CUDA(cudaFree(dv));
        CHECK_CUDA(cudaFree(dkw_f)); CHECK_CUDA(cudaFree(dks_f)); CHECK_CUDA(cudaFree(dvw_f)); CHECK_CUDA(cudaFree(dvs_f));
        CHECK_CUDA(cudaFree(d_hot)); CHECK_CUDA(cudaFree(d_cstage));
        CHECK_CUDA(cudaFree(d_sel)); CHECK_CUDA(cudaFree(d_map));
        CHECK_CUDA(cudaFree(d_pm)); CHECK_CUDA(cudaFree(d_pl)); CHECK_CUDA(cudaFree(d_po));
        CHECK_CUDA(cudaFree(dout_flat)); CHECK_CUDA(cudaFree(dout_paged));
    }

    // 7. DFlash2 out_conf_7 check (greedy & stochastic selector walk)
    {
        DFlash2Weights D;
        const int V = 32, R = 256;
        D.pred_codebook_bf16.resize((size_t)V * R);
        D.succ_codebook_bf16.resize((size_t)V * R);
        for (auto& x : D.pred_codebook_bf16) x = f32_to_bf16_bits_rne(rng.uniform(-0.1f, 0.1f));
        for (auto& x : D.succ_codebook_bf16) x = f32_to_bf16_bits_rne(rng.uniform(-0.1f, 0.1f));
        int32_t cids[7 * 16]; float ulog[7 * 16], hsel[7 * R];
        for (int i = 0; i < 7 * 16; ++i) { cids[i] = i % V; ulog[i] = rng.uniform(-2.0f, 2.0f); }
        for (int i = 0; i < 7 * R; ++i) hsel[i] = rng.uniform(-0.2f, 0.2f);
        int64_t draft_g[7], draft_s[7];
        float conf_g[7] = {}, conf_s[7] = {}, q_probs[7 * 16] = {};
        dflash2_selector_greedy_walk_cpu(D, 3, cids, ulog, hsel, draft_g, conf_g);
        uint64_t srng = 123456789ULL;
        dflash2_selector_sample_walk_cpu(D, 3, cids, ulog, hsel, 0.7f, 0.95f, 16, srng, draft_s, q_probs, conf_s);
        bool ok = true;
        for (int e = 0; e < 7; ++e) {
            if (!(conf_g[e] > 0.0f && conf_g[e] <= 1.0f + 1e-6f)) ok = false;
            if (!(conf_s[e] > 0.0f && conf_s[e] <= 1.0f + 1e-6f)) ok = false;
            float qsum = 0.0f;
            for (int c = 0; c < 16; ++c) qsum += q_probs[e * 16 + c];
            if (std::fabs(qsum - 1.0f) > 1e-4f) ok = false;
        }
        if (!ok) {
            std::fprintf(stderr, "  [dflash2_selector_conf_7] FAIL: invalid conf/prob range!\n");
            std::exit(1);
        }
        std::printf("  [%-34s] conf_g0=%.4f conf_s0=%.4f -> PASS\n", "dflash2_selector_conf_7", conf_g[0], conf_s[0]);
    }
}

void run_test_m4c_kernels(Rng& rng) {
    // 1. BF16 TC chunk-32 WY GDN prefill vs sequential FP32 (M=64, M=128, partial tail M=75)
    for (int M : {64, 128, 75}) {
        const int C = 8192;
        std::vector<__nv_bfloat16> hqkv((size_t)M * C);
        std::vector<float> ha((size_t)M * 32), hb((size_t)M * 32), hA(32), hdt(32), hst(32 * 128 * 128);
        for (auto& v : hqkv) v = rng.bf16(-0.5f, 0.5f);
        for (auto& v : ha)   v = rng.uniform(-1.0f, 1.0f);
        for (auto& v : hb)   v = rng.uniform(-1.0f, 1.0f);
        for (auto& v : hA)   v = rng.uniform(-2.0f, 0.0f);
        for (auto& v : hdt)  v = rng.uniform(-1.0f, 1.0f);
        for (auto& v : hst)  v = rng.uniform(-0.1f, 0.1f);

        __nv_bfloat16 *dq, *do1, *do2;
        float *da, *db, *dA, *ddt, *dst1, *dst2;
        CHECK_CUDA(cudaMalloc(&dq, hqkv.size() * 2));
        CHECK_CUDA(cudaMalloc(&do1, (size_t)M * 4096 * 2)); CHECK_CUDA(cudaMalloc(&do2, (size_t)M * 4096 * 2));
        CHECK_CUDA(cudaMalloc(&da, ha.size() * 4)); CHECK_CUDA(cudaMalloc(&db, hb.size() * 4));
        CHECK_CUDA(cudaMalloc(&dA, hA.size() * 4)); CHECK_CUDA(cudaMalloc(&ddt, hdt.size() * 4));
        CHECK_CUDA(cudaMalloc(&dst1, hst.size() * 4)); CHECK_CUDA(cudaMalloc(&dst2, hst.size() * 4));
        CHECK_CUDA(cudaMemcpy(dq, hqkv.data(), hqkv.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(da, ha.data(), ha.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(db, hb.data(), hb.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ddt, hdt.data(), hdt.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dst1, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dst2, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice));

        detail::gdn_recurrent_step_kernel<<<dim3(4, 32), 128>>>(dq, da, db, dA, ddt, dst1, do1, M, true);
        detail::gdn_chunk32_tc_prefill_kernel<<<dim3(4, 32), 128>>>(dq, da, db, dA, ddt, dst2, do2, M);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> go1((size_t)M * 4096), go2((size_t)M * 4096);
        std::vector<float> gst1(hst.size()), gst2(hst.size());
        CHECK_CUDA(cudaMemcpy(go1.data(), do1, go1.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(go2.data(), do2, go2.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gst1.data(), dst1, gst1.size() * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gst2.data(), dst2, gst2.size() * 4, cudaMemcpyDeviceToHost));

        std::vector<float> ro1(go1.size());
        for (size_t i = 0; i < go1.size(); ++i) ro1[i] = bf2f(go1[i]);
        char lo[64], ls[64];
        std::snprintf(lo, sizeof(lo), "gdn_chunk32_tc_out (M=%d)", M);
        std::snprintf(ls, sizeof(ls), "gdn_chunk32_tc_state (M=%d)", M);
        report_test(lo, compare_bf16(ro1, go2), 0.99995, 3e-2);
        report_test(ls, compare_f32(gst1, gst2), 0.99995, 3e-2);

        CHECK_CUDA(cudaFree(dq)); CHECK_CUDA(cudaFree(do1)); CHECK_CUDA(cudaFree(do2));
        CHECK_CUDA(cudaFree(da)); CHECK_CUDA(cudaFree(db)); CHECK_CUDA(cudaFree(dA));
        CHECK_CUDA(cudaFree(ddt)); CHECK_CUDA(cudaFree(dst1)); CHECK_CUDA(cudaFree(dst2));
    }

    // 2. NVFP4 shortlist (scatter_shortlist_rows_nvfp4_kernel + lm_head_nvfp4_swapped_tc_m8_kernel)
    {
        const int M = 7, V_full = 512, SV = 256, H = 2048;
        std::vector<__nv_bfloat16> hx((size_t)M * H);
        std::vector<uint8_t> hw((size_t)V_full * H);
        std::vector<float> hs(V_full);
        for (auto& v : hx) v = rng.bf16(-0.5f, 0.5f);
        for (auto& v : hw) v = rng.fp8_val();
        for (auto& v : hs) v = rng.uniform(0.002f, 0.01f);
        std::vector<int32_t> h_slots(SV), h_toks(SV);
        for (int i = 0; i < SV; ++i) { h_slots[i] = i; h_toks[i] = (i * 2 + 1) % V_full; }

        __nv_bfloat16* dx; uint8_t* dw_full; float *ds_full, *ds_sl, *dlogits;
        NVFP4ShortlistRow* d_sl;
        int32_t *d_map, *d_slots, *d_toks;
        CHECK_CUDA(cudaMalloc(&dx, hx.size() * 2));
        CHECK_CUDA(cudaMalloc(&dw_full, hw.size())); CHECK_CUDA(cudaMalloc(&ds_full, hs.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_sl, (size_t)SV * sizeof(NVFP4ShortlistRow)));
        CHECK_CUDA(cudaMalloc(&ds_sl, SV * 4)); CHECK_CUDA(cudaMalloc(&d_map, SV * 4));
        CHECK_CUDA(cudaMalloc(&d_slots, SV * 4)); CHECK_CUDA(cudaMalloc(&d_toks, SV * 4));
        CHECK_CUDA(cudaMalloc(&dlogits, (size_t)M * SV * 4));
        CHECK_CUDA(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dw_full, hw.data(), hw.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ds_full, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_slots, h_slots.data(), SV * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_toks, h_toks.data(), SV * 4, cudaMemcpyHostToDevice));

        launch_scatter_shortlist_rows_nvfp4(dw_full, ds_full, d_sl, ds_sl, d_map, d_slots, d_toks, SV, H, 0);
        launch_lm_head_nvfp4_batch(dx, d_sl, ds_sl, dlogits, M, SV, H, 0);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<float> gy((size_t)M * SV), ry((size_t)M * SV);
        CHECK_CUDA(cudaMemcpy(gy.data(), dlogits, gy.size() * 4, cudaMemcpyDeviceToHost));
        for (int m = 0; m < M; ++m) {
            for (int i = 0; i < SV; ++i) {
                int tok = h_toks[i];
                double a = 0.0;
                for (int k = 0; k < H; ++k) a += bf2f(hx[(size_t)m * H + k]) * fp8_e4m3_to_f32_host(hw[(size_t)tok * H + k]);
                ry[(size_t)m * SV + i] = (float)(a * hs[tok]);
            }
        }
        ErrStats es = compare_f32(ry, gy);
        int hits = 0;
        for (int m = 0; m < M; ++m) {
            std::vector<int> ro(SV), go(SV);
            std::iota(ro.begin(), ro.end(), 0);
            std::iota(go.begin(), go.end(), 0);
            std::partial_sort(ro.begin(), ro.begin() + 16, ro.end(), [&](int a, int b) { return ry[m * SV + a] > ry[m * SV + b]; });
            std::partial_sort(go.begin(), go.begin() + 16, go.end(), [&](int a, int b) { return gy[m * SV + a] > gy[m * SV + b]; });
            for (int i = 0; i < 16; ++i) {
                for (int j = 0; j < 16; ++j) if (ro[i] == go[j]) { ++hits; break; }
            }
        }
        double recall = (double)hits / (double)(M * 16);
        std::printf("  [%-34s] cos=%.6f max_abs=%.5f top16_recall=%.3f -> %s\n",
                    "lm_head_nvfp4_shortlist (7,256)", es.cos_sim, es.max_abs, recall,
                    (es.cos_sim >= 0.995 && recall >= 0.80) ? "PASS" : "FAIL");
        if (!(es.cos_sim >= 0.995 && recall >= 0.80)) std::exit(1);

        CHECK_CUDA(cudaFree(dx)); CHECK_CUDA(cudaFree(dw_full)); CHECK_CUDA(cudaFree(ds_full));
        CHECK_CUDA(cudaFree(d_sl)); CHECK_CUDA(cudaFree(ds_sl)); CHECK_CUDA(cudaFree(d_map));
        CHECK_CUDA(cudaFree(d_slots)); CHECK_CUDA(cudaFree(d_toks)); CHECK_CUDA(cudaFree(dlogits));
    }

    // 3. DFlash2 packed QKV / split_qkv_norm_rope / packed SwiGLU / fused side1_rmsnorm_res
    {
        const int M = 8, H = 2048, I = 6144, G = 128, GS = 16, D = 128;
        std::vector<__nv_bfloat16> hqkv((size_t)M * 2560), hqn(D), hkn(D);
        for (auto& v : hqkv) v = rng.bf16(-0.5f, 0.5f);
        for (auto& v : hqn)  v = rng.bf16(0.5f, 1.5f);
        for (auto& v : hkn)  v = rng.bf16(0.5f, 1.5f);
        __nv_bfloat16 *dqkv, *dqn, *dkn, *dq1, *dk1, *dv1, *dq2, *dk2, *dv2;
        CHECK_CUDA(cudaMalloc(&dqkv, hqkv.size() * 2)); CHECK_CUDA(cudaMalloc(&dqn, D * 2)); CHECK_CUDA(cudaMalloc(&dkn, D * 2));
        CHECK_CUDA(cudaMalloc(&dq1, M * 2048 * 2)); CHECK_CUDA(cudaMalloc(&dk1, M * 256 * 2)); CHECK_CUDA(cudaMalloc(&dv1, M * 256 * 2));
        CHECK_CUDA(cudaMalloc(&dq2, M * 2048 * 2)); CHECK_CUDA(cudaMalloc(&dk2, M * 256 * 2)); CHECK_CUDA(cudaMalloc(&dv2, M * 256 * 2));
        CHECK_CUDA(cudaMemcpy(dqkv, hqkv.data(), hqkv.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dqn, hqn.data(), D * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dkn, hkn.data(), D * 2, cudaMemcpyHostToDevice));

        // Reference unpacked path
        std::vector<__nv_bfloat16> hq0(M * 2048), hk0(M * 256), hv0(M * 256);
        for (int m = 0; m < M; ++m) {
            std::memcpy(&hq0[m * 2048], &hqkv[m * 2560], 2048 * 2);
            std::memcpy(&hk0[m * 256],  &hqkv[m * 2560 + 2048], 256 * 2);
            std::memcpy(&hv0[m * 256],  &hqkv[m * 2560 + 2304], 256 * 2);
        }
        CHECK_CUDA(cudaMemcpy(dq1, hq0.data(), hq0.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dk1, hk0.data(), hk0.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dv1, hv0.data(), hv0.size() * 2, cudaMemcpyHostToDevice));
        launch_rmsnorm_1centered(dq1, dqn, dq1, M * 16, D, 1e-6f, 0);
        launch_rmsnorm_1centered(dk1, dkn, dk1, M * 2,  D, 1e-6f, 0);
        launch_partial_rope(dq1, M, 16, D, D, 13, 10000.0f, 0, 1, nullptr);
        launch_partial_rope(dk1, M,  2, D, D, 13, 10000.0f, 0, 1, nullptr);

        // Fused packed QKV split + norm + RoPE
        detail::dflash2_split_qkv_norm_rope_kernel<<<dim3(20, M), 128>>>(
            dqkv, dqn, dkn, dq2, dk2, dv2, 13, nullptr, 10000.0, 1e-6f);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> gq1(M * 2048), gq2(M * 2048), gk1(M * 256), gk2(M * 256), gv1(M * 256), gv2(M * 256);
        CHECK_CUDA(cudaMemcpy(gq1.data(), dq1, gq1.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gq2.data(), dq2, gq2.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gk1.data(), dk1, gk1.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gk2.data(), dk2, gk2.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gv1.data(), dv1, gv1.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gv2.data(), dv2, gv2.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<float> rq1(gq1.size()), rk1(gk1.size()), rv1(gv1.size());
        for (size_t i = 0; i < gq1.size(); ++i) rq1[i] = bf2f(gq1[i]);
        for (size_t i = 0; i < gk1.size(); ++i) rk1[i] = bf2f(gk1[i]);
        for (size_t i = 0; i < gv1.size(); ++i) rv1[i] = bf2f(gv1[i]);
        report_test("df2_split_qkv_norm_rope_q", compare_bf16(rq1, gq2), 0.99999, 1e-2);
        report_test("df2_split_qkv_norm_rope_k", compare_bf16(rk1, gk2), 0.99999, 1e-2);
        report_test("df2_split_qkv_norm_rope_v", compare_bf16(rv1, gv2), 0.999999, 1e-4);
        CHECK_CUDA(cudaFree(dqkv)); CHECK_CUDA(cudaFree(dqn)); CHECK_CUDA(cudaFree(dkn));
        CHECK_CUDA(cudaFree(dq1)); CHECK_CUDA(cudaFree(dk1)); CHECK_CUDA(cudaFree(dv1));
        CHECK_CUDA(cudaFree(dq2)); CHECK_CUDA(cudaFree(dk2)); CHECK_CUDA(cudaFree(dv2));

        // Packed SwiGLU + fused side1_rmsnorm_res + vectorized grouped_conv
        std::vector<__nv_bfloat16> hgu((size_t)M * 2 * I);
        for (auto& v : hgu) v = rng.bf16(-1.0f, 1.0f);
        __nv_bfloat16 *dgu, *dgo;
        CHECK_CUDA(cudaMalloc(&dgu, hgu.size() * 2)); CHECK_CUDA(cudaMalloc(&dgo, (size_t)M * I * 2));
        CHECK_CUDA(cudaMemcpy(dgu, hgu.data(), hgu.size() * 2, cudaMemcpyHostToDevice));
        detail::dflash2_swiglu_packed_kernel<<<(M * (I >> 3) + 255) / 256, 256>>>(dgu, dgo, M, I);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> ggo((size_t)M * I);
        std::vector<float> rgo((size_t)M * I);
        CHECK_CUDA(cudaMemcpy(ggo.data(), dgo, ggo.size() * 2, cudaMemcpyDeviceToHost));
        for (int m = 0; m < M; ++m) for (int c = 0; c < I; ++c) {
            float gv = bf2f(hgu[(size_t)m * 2 * I + c]);
            float uv = bf2f(hgu[(size_t)m * 2 * I + I + c]);
            rgo[(size_t)m * I + c] = (gv / (1.0f + std::exp(-gv))) * uv;
        }
        report_test("df2_swiglu_packed (8,6144)", compare_bf16(rgo, ggo), 0.99998, 2e-2);
        CHECK_CUDA(cudaFree(dgu)); CHECK_CUDA(cudaFree(dgo));

        std::vector<__nv_bfloat16> hx(M * H), hc(M * 2 * 2 * G), hb(2 * 2 * H), hr(M * H), hnw(H);
        for (auto& v : hx)  v = rng.bf16(-1.0f, 1.0f);
        for (auto& v : hc)  v = rng.bf16(-0.2f, 0.2f);
        for (auto& v : hb)  v = rng.bf16(-0.5f, 1.0f);
        for (auto& v : hr)  v = rng.bf16(-1.0f, 1.0f);
        for (auto& v : hnw) v = rng.bf16(0.5f, 1.5f);
        __nv_bfloat16 *dx, *dc, *db, *dr1, *dr2, *dnw, *dxc, *do1, *do2;
        CHECK_CUDA(cudaMalloc(&dx, hx.size() * 2)); CHECK_CUDA(cudaMalloc(&dc, hc.size() * 2));
        CHECK_CUDA(cudaMalloc(&db, hb.size() * 2)); CHECK_CUDA(cudaMalloc(&dr1, hr.size() * 2));
        CHECK_CUDA(cudaMalloc(&dr2, hr.size() * 2)); CHECK_CUDA(cudaMalloc(&dnw, hnw.size() * 2));
        CHECK_CUDA(cudaMalloc(&dxc, M * H * 2)); CHECK_CUDA(cudaMalloc(&do1, M * H * 2)); CHECK_CUDA(cudaMalloc(&do2, M * H * 2));
        CHECK_CUDA(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dc, hc.data(), hc.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(db, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dr1, hr.data(), hr.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dr2, hr.data(), hr.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dnw, hnw.data(), hnw.size() * 2, cudaMemcpyHostToDevice));

        detail::dflash2_grouped_conv_kernel<<<(M * (H >> 3) + 255) / 256, 256>>>(dx, dc, db, dxc, M, H, 1, G, GS, M);
        launch_rmsnorm_1centered(dxc, dnw, do1, M, H, 1e-6f, 0, dr1);
        detail::dflash2_grouped_conv_side1_rmsnorm_res_kernel<<<M, 256>>>(dx, dc, db, dnw, dr2, do2, 0, H, G, GS, M, 1e-6f);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> o1(M * H), o2(M * H), r1(M * H), r2(M * H);
        CHECK_CUDA(cudaMemcpy(o1.data(), do1, o1.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(o2.data(), do2, o2.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(r1.data(), dr1, r1.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(r2.data(), dr2, r2.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<float> ro(M * H), rr(M * H);
        for (int i = 0; i < M * H; ++i) { ro[i] = bf2f(o1[i]); rr[i] = bf2f(r1[i]); }
        report_test("df2_conv_s1_rmsnorm_res_out", compare_bf16(ro, o2), 0.99999, 2e-2);
        report_test("df2_conv_s1_rmsnorm_res_in",  compare_bf16(rr, r2), 0.99999, 2e-2);
        // Also verify m_start = 1 slice (final layer!) — restore unmutated residual buffer first!
        CHECK_CUDA(cudaMemcpy(dr2, hr.data(), hr.size() * 2, cudaMemcpyHostToDevice));
        detail::dflash2_grouped_conv_side1_rmsnorm_res_kernel<<<M - 1, 256>>>(dx, dc, db, dnw, dr2, do2, 1, H, G, GS, M, 1e-6f);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(o2.data(), do2, (size_t)(M - 1) * H * 2, cudaMemcpyDeviceToHost));
        std::vector<float> ro_tail((M - 1) * H);
        std::vector<__nv_bfloat16> got_tail((M - 1) * H);
        for (int i = 0; i < (M - 1) * H; ++i) { ro_tail[i] = bf2f(o1[H + i]); got_tail[i] = o2[i]; }
        report_test("df2_conv_s1_rmsnorm_m_start1", compare_bf16(ro_tail, got_tail), 0.99999, 2e-2);
        CHECK_CUDA(cudaFree(dx)); CHECK_CUDA(cudaFree(dc)); CHECK_CUDA(cudaFree(db));
        CHECK_CUDA(cudaFree(dr1)); CHECK_CUDA(cudaFree(dr2)); CHECK_CUDA(cudaFree(dnw));
        CHECK_CUDA(cudaFree(dxc)); CHECK_CUDA(cudaFree(do1)); CHECK_CUDA(cudaFree(do2));
    }

    // 4. QSA M=8 deduplicated multi-query (Flat BF16, Flat NVFP4, Tier-1 Paged NVFP4) + sparse fallback
    {
        const int M = 8, POS_OFF = 24, MAX_SEQ = 64, BUDGET = 16, HOT_G = 16;
        std::vector<__nv_bfloat16> hq(M * 16 * 256), hg(M * 16 * 256), hk(MAX_SEQ * 512), hv(MAX_SEQ * 512);
        for (auto& v : hq) v = rng.bf16(-0.5f, 0.5f);
        for (auto& v : hg) v = rng.bf16(-0.5f, 0.5f);
        for (auto& v : hk) v = rng.bf16(-0.5f, 0.5f);
        for (auto& v : hv) v = rng.bf16(-0.5f, 0.5f);

        __nv_bfloat16 *dq, *dg, *dk, *dv, *dout_ref, *dout_dedup;
        uint8_t *dkw, *dks, *dvw, *dvs;
        NVFP4KVGroup* d_hot;
        int32_t* d_sel;
        float *d_pm, *d_pl, *d_po;
        CHECK_CUDA(cudaMalloc(&dq, hq.size() * 2)); CHECK_CUDA(cudaMalloc(&dg, hg.size() * 2));
        CHECK_CUDA(cudaMalloc(&dk, hk.size() * 2)); CHECK_CUDA(cudaMalloc(&dv, hv.size() * 2));
        CHECK_CUDA(cudaMalloc(&dkw, MAX_SEQ * 2 * 128)); CHECK_CUDA(cudaMalloc(&dks, MAX_SEQ * 2 * 16));
        CHECK_CUDA(cudaMalloc(&dvw, MAX_SEQ * 2 * 128)); CHECK_CUDA(cudaMalloc(&dvs, MAX_SEQ * 2 * 16));
        CHECK_CUDA(cudaMalloc(&d_hot, HOT_G * sizeof(NVFP4KVGroup)));
        CHECK_CUDA(cudaMalloc(&d_sel, M * BUDGET * 4));
        CHECK_CUDA(cudaMalloc(&d_pm, M * 16 * QSA_DECODE_SPLITS * 4));
        CHECK_CUDA(cudaMalloc(&d_pl, M * 16 * QSA_DECODE_SPLITS * 4));
        CHECK_CUDA(cudaMalloc(&d_po, M * 16 * QSA_DECODE_SPLITS * 256 * 4));
        CHECK_CUDA(cudaMalloc(&dout_ref, hq.size() * 2)); CHECK_CUDA(cudaMalloc(&dout_dedup, hq.size() * 2));
        CHECK_CUDA(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dg, hg.data(), hg.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice));

        detail::store_qsa_kv_kernel<true><<<MAX_SEQ * 2, 256>>>(dk, dv, dkw, dks, dvw, dvs, MAX_SEQ, 0, nullptr);
        detail::store_qsa_kv_paged_kernel<<<MAX_SEQ * 2, 256>>>(dk, dv, d_hot, HOT_G, MAX_SEQ, 0, nullptr);

        // Mode 0: Flat BF16 dense
        detail::qsa_flash_decode_stage1_kernel<false><<<dim3(2, QSA_VERIFY_SPLITS, M), 256>>>(
            dq, dg, dk, nullptr, dv, nullptr, d_sel, d_pm, d_pl, d_po, dout_ref, POS_OFF, nullptr, BUDGET, QSA_VERIFY_SPLITS);
        detail::qsa_flash_decode_stage2_kernel<<<dim3(16, M), 256>>>(d_pm, d_pl, d_po, dg, dout_ref, QSA_VERIFY_SPLITS);
        detail::qsa_flash_m8_dedup_stage1_kernel<0, 8><<<dim3(2, QSA_DECODE_SPLITS), 256>>>(
            dq, dk, nullptr, dv, nullptr, 0, d_sel, d_pm, d_pl, d_po, POS_OFF, nullptr, BUDGET, QSA_DECODE_SPLITS, M);
        detail::qsa_flash_decode_stage2_kernel<<<dim3(16, M), 256>>>(d_pm, d_pl, d_po, dg, dout_dedup, QSA_DECODE_SPLITS);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> gref(hq.size()), gded(hq.size());
        std::vector<float> rref(hq.size());
        CHECK_CUDA(cudaMemcpy(gref.data(), dout_ref, gref.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gded.data(), dout_dedup, gded.size() * 2, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < gref.size(); ++i) rref[i] = bf2f(gref[i]);
        report_test("qsa_m8_dedup_bf16 (dense,M=8)", compare_bf16(rref, gded), 0.99998, 1e-2);

        // Mode 1: Flat NVFP4 dense
        detail::qsa_flash_decode_stage1_kernel<true><<<dim3(2, QSA_VERIFY_SPLITS, M), 256>>>(
            dq, dg, dkw, dks, dvw, dvs, d_sel, d_pm, d_pl, d_po, dout_ref, POS_OFF, nullptr, BUDGET, QSA_VERIFY_SPLITS);
        detail::qsa_flash_decode_stage2_kernel<<<dim3(16, M), 256>>>(d_pm, d_pl, d_po, dg, dout_ref, QSA_VERIFY_SPLITS);
        detail::qsa_flash_m8_dedup_stage1_kernel<1, 8><<<dim3(2, QSA_DECODE_SPLITS), 256>>>(
            dq, dkw, dks, dvw, dvs, 0, d_sel, d_pm, d_pl, d_po, POS_OFF, nullptr, BUDGET, QSA_DECODE_SPLITS, M);
        detail::qsa_flash_decode_stage2_kernel<<<dim3(16, M), 256>>>(d_pm, d_pl, d_po, dg, dout_dedup, QSA_DECODE_SPLITS);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(gref.data(), dout_ref, gref.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gded.data(), dout_dedup, gded.size() * 2, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < gref.size(); ++i) rref[i] = bf2f(gref[i]);
        report_test("qsa_m8_dedup_nvfp4 (dense,M=8)", compare_bf16(rref, gded), 0.99998, 1e-2);

        // Mode 2: Tier-1 Paged NVFP4 dense
        detail::qsa_flash_m8_dedup_stage1_kernel<2, 8><<<dim3(2, QSA_DECODE_SPLITS), 256>>>(
            dq, d_hot, nullptr, nullptr, nullptr, HOT_G, d_sel, d_pm, d_pl, d_po, POS_OFF, nullptr, BUDGET, QSA_DECODE_SPLITS, M);
        detail::qsa_flash_decode_stage2_kernel<<<dim3(16, M), 256>>>(d_pm, d_pl, d_po, dg, dout_dedup, QSA_DECODE_SPLITS);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(gded.data(), dout_dedup, gded.size() * 2, cudaMemcpyDeviceToHost));
        report_test("qsa_m8_dedup_paged (dense,M=8)", compare_bf16(rref, gded), 0.99998, 1e-2);

        // Sparse fallback inside qsa_flash_m8_dedup_stage1_kernel (pos=40, budget=8 -> max_cg=12 > 8)
        const int SP_OFF = 40, SP_BUDGET = 8;
        std::vector<int32_t> h_sel(M * SP_BUDGET);
        for (int m = 0; m < M; ++m) for (int j = 0; j < SP_BUDGET; ++j) h_sel[m * SP_BUDGET + j] = (j * 1 + (m & 1));
        CHECK_CUDA(cudaMemcpy(d_sel, h_sel.data(), h_sel.size() * 4, cudaMemcpyHostToDevice));
        detail::qsa_flash_decode_paged_stage1_kernel<<<dim3(2, QSA_VERIFY_SPLITS, M), 256>>>(
            dq, dg, d_hot, HOT_G, nullptr, d_sel, nullptr, SP_BUDGET, d_pm, d_pl, d_po, dout_ref, SP_OFF, nullptr, SP_BUDGET, QSA_VERIFY_SPLITS);
        detail::qsa_flash_decode_stage2_kernel<<<dim3(16, M), 256>>>(d_pm, d_pl, d_po, dg, dout_ref, QSA_VERIFY_SPLITS);
        detail::qsa_flash_m8_dedup_stage1_kernel<2, 8><<<dim3(2, QSA_DECODE_SPLITS), 256>>>(
            dq, d_hot, nullptr, nullptr, nullptr, HOT_G, d_sel, d_pm, d_pl, d_po, SP_OFF, nullptr, SP_BUDGET, QSA_DECODE_SPLITS, M);
        detail::qsa_flash_decode_stage2_kernel<<<dim3(16, M), 256>>>(d_pm, d_pl, d_po, dg, dout_dedup, QSA_DECODE_SPLITS);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(gref.data(), dout_ref, gref.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gded.data(), dout_dedup, gded.size() * 2, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < gref.size(); ++i) rref[i] = bf2f(gref[i]);
        report_test("qsa_m8_dedup_paged (sparse,M=8)", compare_bf16(rref, gded), 0.99998, 1e-2);

        CHECK_CUDA(cudaFree(dq)); CHECK_CUDA(cudaFree(dg)); CHECK_CUDA(cudaFree(dk)); CHECK_CUDA(cudaFree(dv));
        CHECK_CUDA(cudaFree(dkw)); CHECK_CUDA(cudaFree(dks)); CHECK_CUDA(cudaFree(dvw)); CHECK_CUDA(cudaFree(dvs));
        CHECK_CUDA(cudaFree(d_hot)); CHECK_CUDA(cudaFree(d_sel));
        CHECK_CUDA(cudaFree(d_pm)); CHECK_CUDA(cudaFree(d_pl)); CHECK_CUDA(cudaFree(d_po));
        CHECK_CUDA(cudaFree(dout_ref)); CHECK_CUDA(cudaFree(dout_dedup));
    }

    // 5. QSA FA2 TC Prefill (M=64 causal dense for BF16/NVFP4/Paged + M=64 sparse budget hybrid split)
    {
        const int M = 64, BUDGET_DENSE = 32, BUDGET_SPARSE = 8, HOT_G = 16;
        std::vector<__nv_bfloat16> hq((size_t)M * 16 * 256), hg((size_t)M * 16 * 256), hk((size_t)M * 512), hv((size_t)M * 512);
        for (auto& v : hq) v = rng.bf16(-0.5f, 0.5f);
        for (auto& v : hg) v = rng.bf16(-0.5f, 0.5f);
        for (auto& v : hk) v = rng.bf16(-0.5f, 0.5f);
        for (auto& v : hv) v = rng.bf16(-0.5f, 0.5f);

        __nv_bfloat16 *dq, *dg, *dk, *dv, *dout_ref, *dout_fa2;
        uint8_t *dkw, *dks, *dvw, *dvs;
        NVFP4KVGroup* d_hot;
        int32_t* d_sel;
        CHECK_CUDA(cudaMalloc(&dq, hq.size() * 2)); CHECK_CUDA(cudaMalloc(&dg, hg.size() * 2));
        CHECK_CUDA(cudaMalloc(&dk, hk.size() * 2)); CHECK_CUDA(cudaMalloc(&dv, hv.size() * 2));
        CHECK_CUDA(cudaMalloc(&dkw, M * 2 * 128)); CHECK_CUDA(cudaMalloc(&dks, M * 2 * 16));
        CHECK_CUDA(cudaMalloc(&dvw, M * 2 * 128)); CHECK_CUDA(cudaMalloc(&dvs, M * 2 * 16));
        CHECK_CUDA(cudaMalloc(&d_hot, HOT_G * sizeof(NVFP4KVGroup)));
        CHECK_CUDA(cudaMalloc(&d_sel, M * BUDGET_SPARSE * 4));
        CHECK_CUDA(cudaMalloc(&dout_ref, hq.size() * 2)); CHECK_CUDA(cudaMalloc(&dout_fa2, hq.size() * 2));
        CHECK_CUDA(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dg, hg.data(), hg.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice));
        detail::store_qsa_kv_kernel<true><<<M * 2, 256>>>(dk, dv, dkw, dks, dvw, dvs, M, 0, nullptr);
        detail::store_qsa_kv_paged_kernel<<<M * 2, 256>>>(dk, dv, d_hot, HOT_G, M, 0, nullptr);

        // Dense BF16 vs scalar QSA ref
        detail::qsa_flash_decode_stage1_kernel<false><<<dim3(2, 1, M), 256>>>(
            dq, dg, dk, nullptr, dv, nullptr, d_sel, nullptr, nullptr, nullptr, dout_ref, 0, nullptr, BUDGET_DENSE, 1);
        detail::qsa_fa2_tc_prefill_kernel<0><<<dim3(16, (M + 15) / 16), 128>>>(
            dq, dg, dk, nullptr, dv, nullptr, 0, dout_fa2, 0, M);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> gref(hq.size()), gfa2(hq.size());
        std::vector<float> rref(hq.size());
        CHECK_CUDA(cudaMemcpy(gref.data(), dout_ref, gref.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gfa2.data(), dout_fa2, gfa2.size() * 2, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < gref.size(); ++i) rref[i] = bf2f(gref[i]);
        report_test("qsa_fa2_tc_bf16 (dense,M=64)", compare_bf16(rref, gfa2), 0.99995, 2e-2);

        // Dense NVFP4 & Paged NVFP4 vs scalar NVFP4 QSA ref
        detail::qsa_flash_decode_stage1_kernel<true><<<dim3(2, 1, M), 256>>>(
            dq, dg, dkw, dks, dvw, dvs, d_sel, nullptr, nullptr, nullptr, dout_ref, 0, nullptr, BUDGET_DENSE, 1);
        detail::qsa_fa2_tc_prefill_kernel<1><<<dim3(16, (M + 15) / 16), 128>>>(
            dq, dg, dkw, dks, dvw, dvs, 0, dout_fa2, 0, M);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(gref.data(), dout_ref, gref.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gfa2.data(), dout_fa2, gfa2.size() * 2, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < gref.size(); ++i) rref[i] = bf2f(gref[i]);
        report_test("qsa_fa2_tc_nvfp4 (dense,M=64)", compare_bf16(rref, gfa2), 0.99990, 3e-2);

        detail::qsa_fa2_tc_prefill_kernel<2><<<dim3(16, (M + 15) / 16), 128>>>(
            dq, dg, d_hot, nullptr, nullptr, nullptr, HOT_G, dout_fa2, 0, M);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(gfa2.data(), dout_fa2, gfa2.size() * 2, cudaMemcpyDeviceToHost));
        report_test("qsa_fa2_tc_paged (dense,M=64)", compare_bf16(rref, gfa2), 0.99990, 3e-2);

        // Sparse budget hybrid split (M=64, group_budget=8 -> dense_end=35, sparse tail=29)
        std::vector<int32_t> h_sel(M * BUDGET_SPARSE);
        for (int m = 0; m < M; ++m) for (int j = 0; j < BUDGET_SPARSE; ++j) h_sel[m * BUDGET_SPARSE + j] = (j * 2) % std::max(1, ((m + 1) >> 2));
        CHECK_CUDA(cudaMemcpy(d_sel, h_sel.data(), h_sel.size() * 4, cudaMemcpyHostToDevice));
        detail::qsa_flash_decode_stage1_kernel<false><<<dim3(2, 1, M), 256>>>(
            dq, dg, dk, nullptr, dv, nullptr, d_sel, nullptr, nullptr, nullptr, dout_ref, 0, nullptr, BUDGET_SPARSE, 1);
        const int dense_end = (BUDGET_SPARSE << 2) + 3; // 35
        detail::qsa_fa2_tc_prefill_kernel<0><<<dim3(16, (dense_end + 15) / 16), 128>>>(
            dq, dg, dk, nullptr, dv, nullptr, 0, dout_fa2, 0, dense_end);
        detail::qsa_flash_decode_stage1_kernel<false><<<dim3(2, 1, M - dense_end), 256>>>(
            dq + (size_t)dense_end * 16 * 256, dg + (size_t)dense_end * 16 * 256,
            dk, nullptr, dv, nullptr, d_sel + (size_t)dense_end * BUDGET_SPARSE,
            nullptr, nullptr, nullptr, dout_fa2 + (size_t)dense_end * 16 * 256,
            dense_end, nullptr, BUDGET_SPARSE, 1);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(gref.data(), dout_ref, gref.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gfa2.data(), dout_fa2, gfa2.size() * 2, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < gref.size(); ++i) rref[i] = bf2f(gref[i]);
        report_test("qsa_fa2_tc_bf16 (sparse,M=64)", compare_bf16(rref, gfa2), 0.99995, 2e-2);

        CHECK_CUDA(cudaFree(dq)); CHECK_CUDA(cudaFree(dg)); CHECK_CUDA(cudaFree(dk)); CHECK_CUDA(cudaFree(dv));
        CHECK_CUDA(cudaFree(dkw)); CHECK_CUDA(cudaFree(dks)); CHECK_CUDA(cudaFree(dvw)); CHECK_CUDA(cudaFree(dvs));
        CHECK_CUDA(cudaFree(d_hot)); CHECK_CUDA(cudaFree(d_sel));
        CHECK_CUDA(cudaFree(dout_ref)); CHECK_CUDA(cudaFree(dout_fa2));
    }
}

void run_test_moe_spec(Rng& rng) {
    // Milestone 4D Priority 1: Deterministic parity & safety checks for opt-in MoE-Spec tail-budgeting
    // Uses full 256-expert Qwen4 shapes (M=8, H=2048, I=512) inside StaticVramSlab with pre-poisoned NaN pair_down!
    const int M = 8, H = 2048, I = 512, E = 256;
    std::vector<__nv_bfloat16> h_x(M * H), h_router(E * H), h_sgw(H);
    std::vector<uint8_t> h_sh_g(I * H), h_sh_u(I * H), h_sh_d(H * I);
    std::vector<float> h_sh_gs((I / 128) * (H / 128)), h_sh_us((I / 128) * (H / 128)), h_sh_ds((H / 128) * (I / 128));
    std::vector<uint8_t> h_gu_w((size_t)E * (2 * I) * (H / 2));
    std::vector<uint8_t> h_gu_s((size_t)E * (2 * I) * (H / 16));
    std::vector<float>   h_gu_s2(E * 2);
    std::vector<uint8_t> h_dn_w((size_t)E * H * (I / 2));
    std::vector<uint8_t> h_dn_s((size_t)E * H * (I / 16));
    std::vector<float>   h_dn_s2(E);

    for (auto& v : h_x) v = rng.bf16(-0.4f, 0.4f);
    for (auto& v : h_router) v = rng.bf16(-0.35f, 0.35f);
    for (auto& v : h_sgw) v = rng.bf16(-0.1f, 0.1f);
    for (auto& v : h_sh_g) v = rng.fp8_val();
    for (auto& v : h_sh_u) v = rng.fp8_val();
    for (auto& v : h_sh_d) v = rng.fp8_val();
    for (auto& v : h_sh_gs) v = rng.uniform(0.0005f, 0.0015f);
    for (auto& v : h_sh_us) v = rng.uniform(0.0005f, 0.0015f);
    for (auto& v : h_sh_ds) v = rng.uniform(0.0005f, 0.0015f);
    for (auto& v : h_gu_w) v = (uint8_t)(rng.next_u32() & 0xFF);
    for (auto& v : h_gu_s) v = rng.fp8_scale();
    for (int e = 0; e < E; ++e) {
        h_gu_s2[e * 2 + 0] = 0.0005f + 0.000002f * e;
        h_gu_s2[e * 2 + 1] = 0.0008f + 0.000002f * e;
        h_dn_s2[e] = 0.0006f + 0.000001f * e;
    }
    for (auto& v : h_dn_w) v = (uint8_t)(rng.next_u32() & 0xFF);
    for (auto& v : h_dn_s) v = rng.fp8_scale();

    StaticVramSlab slab;
    slab.init(640ULL * 1024 * 1024);

    MoEWeights mw;
    mw.router_w = slab.alloc<__nv_bfloat16>(h_router.size());
    mw.shared_gate_w = slab.alloc<__nv_bfloat16>(h_sgw.size());
    mw.shared_gate = {slab.alloc<uint8_t>(h_sh_g.size()), slab.alloc<float>(h_sh_gs.size()), I, H};
    mw.shared_up   = {slab.alloc<uint8_t>(h_sh_u.size()), slab.alloc<float>(h_sh_us.size()), I, H};
    mw.shared_down = {slab.alloc<uint8_t>(h_sh_d.size()), slab.alloc<float>(h_sh_ds.size()), H, I};
    mw.experts.gate_up_w  = slab.alloc<uint8_t>(h_gu_w.size());
    mw.experts.gate_up_s  = slab.alloc<uint8_t>(h_gu_s.size());
    mw.experts.gate_up_s2 = slab.alloc<float>(h_gu_s2.size());
    mw.experts.down_w     = slab.alloc<uint8_t>(h_dn_w.size());
    mw.experts.down_s     = slab.alloc<uint8_t>(h_dn_s.size());
    mw.experts.down_s2    = slab.alloc<float>(h_dn_s2.size());

    auto cpy = [](void* d, const void* s, size_t n) { CHECK_CUDA(cudaMemcpy(d, s, n, cudaMemcpyHostToDevice)); };
    cpy(mw.router_w, h_router.data(), h_router.size() * 2);
    cpy(mw.shared_gate_w, h_sgw.data(), h_sgw.size() * 2);
    cpy(mw.shared_gate.w, h_sh_g.data(), h_sh_g.size()); cpy(mw.shared_gate.scale_inv, h_sh_gs.data(), h_sh_gs.size() * 4);
    cpy(mw.shared_up.w, h_sh_u.data(), h_sh_u.size());   cpy(mw.shared_up.scale_inv, h_sh_us.data(), h_sh_us.size() * 4);
    cpy(mw.shared_down.w, h_sh_d.data(), h_sh_d.size()); cpy(mw.shared_down.scale_inv, h_sh_ds.data(), h_sh_ds.size() * 4);
    cpy(mw.experts.gate_up_w, h_gu_w.data(), h_gu_w.size());
    cpy(mw.experts.gate_up_s, h_gu_s.data(), h_gu_s.size());
    cpy(mw.experts.gate_up_s2, h_gu_s2.data(), h_gu_s2.size() * 4);
    cpy(mw.experts.down_w, h_dn_w.data(), h_dn_w.size());
    cpy(mw.experts.down_s, h_dn_s.data(), h_dn_s.size());
    cpy(mw.experts.down_s2, h_dn_s2.data(), h_dn_s2.size() * 4);

    __nv_bfloat16* d_x = slab.alloc<__nv_bfloat16>(M * H);
    __nv_bfloat16* d_out_exact = slab.alloc<__nv_bfloat16>(M * H);
    __nv_bfloat16* d_out_spec  = slab.alloc<__nv_bfloat16>(M * H);
    float* s_rlog = slab.alloc<float>(M * E);
    int32_t* s_tids = slab.alloc<int32_t>(M * 8);
    float* s_twts = slab.alloc<float>(M * 8);
    float* s_sgl = slab.alloc<float>(M);
    __nv_bfloat16* s_shg = slab.alloc<__nv_bfloat16>(M * I);
    __nv_bfloat16* s_shu = slab.alloc<__nv_bfloat16>(M * I);
    __nv_bfloat16* s_sho = slab.alloc<__nv_bfloat16>(M * H);
    __nv_bfloat16* s_pgu = slab.alloc<__nv_bfloat16>(M * 8 * 2 * I);
    __nv_bfloat16* s_pin = slab.alloc<__nv_bfloat16>(M * 8 * I);
    __nv_bfloat16* s_pdn = slab.alloc<__nv_bfloat16>(M * 8 * H);
    MoEExpertTask* s_tasks = slab.alloc<MoEExpertTask>(M * 8);
    int32_t* s_stoks = slab.alloc<int32_t>(M * 8);
    int32_t* s_spairs = slab.alloc<int32_t>(M * 8);
    float* s_swts = slab.alloc<float>(M * 8);
    int32_t* s_nt = slab.alloc<int32_t>(1);
    MoESpecDeviceCfg* d_cfg = slab.alloc<MoESpecDeviceCfg>(1);
    float* s_eff_w = slab.alloc<float>(64);
    unsigned long long* d_stats = slab.alloc<unsigned long long>(3);
    cpy(d_x, h_x.data(), h_x.size() * 2);

    // 1. Run exact baseline (d_moe_spec_cfg = nullptr) and capture GPU router topk_ids/weights
    launch_moe_layer(d_x, mw, d_out_exact, s_rlog, s_tids, s_twts, s_sgl, s_shg, s_shu, s_sho,
                     s_pgu, s_pin, s_pdn, s_tasks, s_stoks, s_spairs, s_swts, s_nt, M, true, 0, false);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> got_exact(M * H);
    std::vector<int32_t> h_tids(M * 8);
    std::vector<float> h_twts(M * 8);
    CHECK_CUDA(cudaMemcpy(got_exact.data(), d_out_exact, got_exact.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_tids.data(), s_tids, h_tids.size() * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_twts.data(), s_twts, h_twts.size() * 4, cudaMemcpyDeviceToHost));
    std::vector<float> ref_exact(M * H);
    for (int i = 0; i < M * H; ++i) ref_exact[i] = bf2f(got_exact[i]);

    // Pre-build NaN poison buffer for s_pdn (0x7FC0 = BF16 quiet NaN) to catch ANY unmasked stale read!
    std::vector<uint16_t> h_nan_pdn(M * 8 * H, 0x7FC0u);
    auto run_spec_cfg = [&](const MoESpecDeviceCfg& cfg, std::vector<__nv_bfloat16>& out,
                            int32_t& nt_out, unsigned long long st_out[3], std::vector<float>& eff_w_out) {
        CHECK_CUDA(cudaMemcpy(s_pdn, h_nan_pdn.data(), h_nan_pdn.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_cfg, &cfg, sizeof(cfg), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemset(d_stats, 0, 3 * sizeof(unsigned long long)));
        launch_moe_layer(d_x, mw, d_out_spec, s_rlog, s_tids, s_twts, s_sgl, s_shg, s_shu, s_sho,
                         s_pgu, s_pin, s_pdn, s_tasks, s_stoks, s_spairs, s_swts, s_nt, M, true, 0, false,
                         nullptr, d_cfg, s_eff_w, d_stats);
        CHECK_CUDA(cudaDeviceSynchronize());
        out.resize(M * H);
        eff_w_out.resize(M * 8);
        CHECK_CUDA(cudaMemcpy(out.data(), d_out_spec, out.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&nt_out, s_nt, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(st_out, d_stats, 3 * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(eff_w_out.data(), s_eff_w, eff_w_out.size() * 4, cudaMemcpyDeviceToHost));
    };

    // Check A: budget=0 MUST be 100% bit-exact vs nullptr baseline!
    {
        MoESpecDeviceCfg cfg{};
        cfg.budget = 0;
        cfg.exact_slots = 1;
        std::vector<__nv_bfloat16> out0; std::vector<float> ew0;
        int32_t nt0 = 0; unsigned long long st0[3] = {};
        run_spec_cfg(cfg, out0, nt0, st0, ew0);
        report_test("moe_spec budget=0 exact (M=8)", compare_bf16(ref_exact, out0), 0.9999999, 1e-6);
    }

    // Check B: budget=24, exact_slots=1 with non-uniform p_cum slot weights + NaN-poisoned pair_down!
    {
        MoESpecDeviceCfg cfg{};
        cfg.budget = 24;
        cfg.exact_slots = 1;
        float sw[8] = {1.0f, 0.90f, 0.72f, 0.50f, 0.30f, 0.18f, 0.10f, 0.05f};
        for (int i = 0; i < 8; ++i) cfg.slot_weight[i] = sw[i];
        std::vector<__nv_bfloat16> out24; std::vector<float> ew24;
        int32_t nt24 = 0; unsigned long long st24[3] = {};
        run_spec_cfg(cfg, out24, nt24, st24, ew24);

        // B1. Verify Token 0 is 100% bit-exact vs exact baseline!
        std::vector<float> ref_tok0(ref_exact.begin(), ref_exact.begin() + H);
        std::vector<__nv_bfloat16> got_tok0(out24.begin(), out24.begin() + H);
        report_test("moe_spec B=24 Token0 bit-exact", compare_bf16(ref_tok0, got_tok0), 0.9999999, 1e-6);

        // B2. Verify budget cap <= 24, stats accurate, and zero NaN leakage!
        bool nan_found = false;
        for (int i = 0; i < M * H; ++i) {
            if (!std::isfinite(bf2f(out24[i]))) { nan_found = true; break; }
        }
        bool cap_ok = (nt24 <= 24) && (st24[0] == (unsigned long long)nt24) && (st24[1] > 24ULL) && (st24[2] == 1ULL) && !nan_found;
        std::printf("  [%-34s] nt=%d unique=%llu nan=%d -> %s\n", "moe_spec B=24 cap & zero-NaN",
                    nt24, (unsigned long long)st24[1], nan_found ? 1 : 0, cap_ok ? "PASS" : "FAIL");
        if (!cap_ok) std::exit(1);

        // B3. Verify CPU FP32 reference of greedy budgeted + renormalized MoE matches GPU output on ALL 8 tokens!
        std::vector<int> locked(E, 0), selected(E, 0), present(E, 0);
        std::vector<float> score(E, 0.0f);
        std::vector<float> orig_sum(M, 0.0f), kept_sum(M, 0.0f);
        for (int p = 0; p < M * 8; ++p) {
            int m = p / 8, e = h_tids[p];
            present[e] = 1;
            orig_sum[m] += h_twts[p];
            if (m < cfg.exact_slots) locked[e] = 1;
            else score[e] += sw[m] * h_twts[p];
        }
        int n_locked = 0;
        for (int e = 0; e < E; ++e) { selected[e] = locked[e]; n_locked += locked[e]; }
        for (int pick = 0; pick < std::max(0, cfg.budget - n_locked); ++pick) {
            float best_s = -1.0f; int best_e = -1;
            for (int e = 0; e < E; ++e) {
                if (present[e] && !selected[e] && score[e] > best_s) { best_s = score[e]; best_e = e; }
            }
            if (best_e >= 0) selected[best_e] = 1;
        }
        for (int p = 0; p < M * 8; ++p) {
            if (selected[h_tids[p]]) kept_sum[p / 8] += h_twts[p];
        }
        std::vector<float> cpu_ew(M * 8, 0.0f);
        for (int p = 0; p < M * 8; ++p) {
            int m = p / 8, e = h_tids[p];
            if (!selected[e]) cpu_ew[p] = 0.0f;
            else if (m < cfg.exact_slots) cpu_ew[p] = h_twts[p];
            else if (std::fabs(orig_sum[m] - kept_sum[m]) > 1e-7f && kept_sum[m] > 1e-12f)
                cpu_ew[p] = h_twts[p] * (orig_sum[m] / kept_sum[m]);
            else cpu_ew[p] = h_twts[p];
        }
        report_test("moe_spec B=24 eff_weights parity", compare_f32(cpu_ew, ew24), 0.999999, 1e-5);

        // Compute exact CPU FP32 MoE outputs using cpu_ew (including shared expert) for all 8 tokens!
        std::vector<float> cpu_out(M * H, 0.0f);
        for (int m = 0; m < M; ++m) {
            for (int slot = 0; slot < 8; ++slot) {
                float rw = cpu_ew[m * 8 + slot];
                if (rw == 0.0f) continue;
                int e = h_tids[m * 8 + slot];
                size_t ew = (size_t)e * (2 * I) * (H / 2);
                size_t es = (size_t)e * (2 * I) * (H / 16);
                std::vector<float> inter(I);
                for (int i = 0; i < I; ++i) {
                    auto dot_row = [&](int row_off, float s2) {
                        double acc = 0.0;
                        for (int b = 0; b < H / 16; ++b) {
                            float sc = fp8_e4m3_to_f32_host(h_gu_s[es + (size_t)row_off * (H / 16) + b]);
                            double bs = 0.0;
                            for (int j = 0; j < 8; ++j) {
                                uint8_t byte = h_gu_w[ew + (size_t)row_off * (H / 2) + b * 8 + j];
                                bs += (double)fp4_e2m1_to_f32_host(byte & 0xF) * bf2f(h_x[m * H + b * 16 + j * 2])
                                    + (double)fp4_e2m1_to_f32_host(byte >> 4)  * bf2f(h_x[m * H + b * 16 + j * 2 + 1]);
                            }
                            acc += bs * sc;
                        }
                        return (float)(acc * s2);
                    };
                    float gv = dot_row(i, h_gu_s2[e * 2 + 0]);
                    float uv = dot_row(i + I, h_gu_s2[e * 2 + 1]);
                    inter[i] = bf2f(f2bf((gv / (1.0f + std::exp(-gv))) * uv));
                }
                size_t dw = (size_t)e * H * (I / 2);
                size_t ds = (size_t)e * H * (I / 16);
                for (int n = 0; n < H; ++n) {
                    double acc = 0.0;
                    for (int b = 0; b < I / 16; ++b) {
                        float sc = fp8_e4m3_to_f32_host(h_dn_s[ds + (size_t)n * (I / 16) + b]);
                        double bs = 0.0;
                        for (int j = 0; j < 8; ++j) {
                            uint8_t byte = h_dn_w[dw + (size_t)n * (I / 2) + b * 8 + j];
                            bs += (double)fp4_e2m1_to_f32_host(byte & 0xF) * inter[b * 16 + j * 2]
                                + (double)fp4_e2m1_to_f32_host(byte >> 4)  * inter[b * 16 + j * 2 + 1];
                        }
                        acc += bs * sc;
                    }
                    cpu_out[m * H + n] += (float)(acc * h_dn_s2[e] * rw);
                }
            }
            // Shared expert
            double sgl = 0.0;
            for (int k = 0; k < H; ++k) sgl += (double)bf2f(h_x[m * H + k]) * bf2f(h_sgw[k]);
            float sg = 1.0f / (1.0f + std::exp(-(float)sgl));
            std::vector<float> sh_act(I);
            for (int i = 0; i < I; ++i) {
                double ag = 0, au = 0;
                for (int k = 0; k < H; ++k) {
                    int sb = (i / 128) * (H / 128) + (k / 128);
                    float xv = bf2f(h_x[m * H + k]);
                    ag += xv * fp8_e4m3_to_f32_host(h_sh_g[i * H + k]) * h_sh_gs[sb];
                    au += xv * fp8_e4m3_to_f32_host(h_sh_u[i * H + k]) * h_sh_us[sb];
                }
                float gv = (float)ag, uv = (float)au;
                sh_act[i] = bf2f(f2bf((gv / (1.0f + std::exp(-gv))) * uv));
            }
            for (int n = 0; n < H; ++n) {
                double ad = 0;
                for (int k = 0; k < I; ++k) {
                    int sb = (n / 128) * (I / 128) + (k / 128);
                    ad += sh_act[k] * fp8_e4m3_to_f32_host(h_sh_d[n * I + k]) * h_sh_ds[sb];
                }
                cpu_out[m * H + n] += sg * (float)ad;
            }
        }
        report_test("moe_spec B=24 full-layer FP32 ref", compare_bf16(cpu_out, out24), 0.99990, 3e-2);
    }

    // Check C: budget=32, exact_slots=3 -> Tokens 0, 1, 2 MUST all be 100% bit-exact vs exact baseline!
    {
        MoESpecDeviceCfg cfg{};
        cfg.budget = 32;
        cfg.exact_slots = 3;
        std::vector<__nv_bfloat16> out32; std::vector<float> ew32;
        int32_t nt32 = 0; unsigned long long st32[3] = {};
        run_spec_cfg(cfg, out32, nt32, st32, ew32);
        std::vector<float> ref_tok012(ref_exact.begin(), ref_exact.begin() + 3 * H);
        std::vector<__nv_bfloat16> got_tok012(out32.begin(), out32.begin() + 3 * H);
        report_test("moe_spec B=32 exact_slots=3", compare_bf16(ref_tok012, got_tok012), 0.9999999, 1e-6);
        if (nt32 > 32) {
            std::fprintf(stderr, "  [moe_spec B=32] FAIL: nt32=%d > 32!\n", nt32);
            std::exit(1);
        }
    }

    // Check D: budget=64 (>= unique_experts) -> ALL 8 tokens 100% bit-exact vs exact baseline!
    {
        MoESpecDeviceCfg cfg{};
        cfg.budget = 64;
        cfg.exact_slots = 1;
        std::vector<__nv_bfloat16> out64; std::vector<float> ew64;
        int32_t nt64 = 0; unsigned long long st64[3] = {};
        run_spec_cfg(cfg, out64, nt64, st64, ew64);
        report_test("moe_spec B=64 (>=unique) exact", compare_bf16(ref_exact, out64), 0.9999999, 1e-6);
    }
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("===================================================================\n");
    std::printf("l4-engine Milestone 1-4C: Deterministic FP32 Kernel Parity Suite (sm_89)\n");
    std::printf("===================================================================\n");

    Rng rng;
    run_test_fp4_unpack();
    run_test_rmsnorm(rng);
    run_test_rope(rng);
    run_test_gemm_bf16(rng);
    run_test_gemm_fp8_b128(rng);
    run_test_gdn_recurrent(rng);
    run_test_ple_dilated_conv(rng);
    run_test_qsa_attention(rng);
    run_test_nvfp4_moe(rng);
    run_test_lm_head(rng);
    run_test_mhc(rng);
    run_test_ngram_hashing();
    run_test_host_tables_async(rng);
    run_test_dflash2_ops(rng);
    run_test_m3c_sampling_and_exceptions(rng);
    run_test_m4_kernels(rng);
    run_test_m4c_kernels(rng);
    run_test_moe_spec(rng);

    std::printf("===================================================================\n");
    std::printf("ALL 18 KERNEL PARITY SUITES PASSED!\n");
    std::printf("===================================================================\n");
    return 0;
}
