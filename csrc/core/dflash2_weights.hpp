// csrc/core/dflash2_weights.hpp
// Exact device & host weight layout for RadixArk/Qwen4-35B-A3B-Dflash2 (block-diffusion drafter).
// Keeps dense projections in Block-128 FP8 (255 MiB) or BF16 (510 MiB) in L4 VRAM, and parks
// the two 121.25 MiB candidate-selector codebooks in Host RAM (only 113-225 rows/step read!).
#pragma once

#include "cuda_utils.cuh"
#include "model_config.hpp"
#include "qwen4_weights.hpp"
#include "vram_slab.cuh"

#include <cstdint>
#include <vector>

namespace l4 {

struct DFlash2ConvWeights {
    __nv_bfloat16* base_kernel = nullptr;     // [2, 2, 2048] (side, tap, channel)
    __nv_bfloat16* kernel_proj_bf16 = nullptr;// [512, 2048] when !fp8
    FP8Block128Weight kernel_proj_fp8;        // [512, 2048] when fp8
};

struct DFlash2LayerWeights {
    __nv_bfloat16* input_layernorm = nullptr;          // [2048] (1-centered)
    __nv_bfloat16* post_attention_layernorm = nullptr; // [2048] (1-centered)
    __nv_bfloat16* q_norm = nullptr;                   // [128]  (1-centered)
    __nv_bfloat16* k_norm = nullptr;                   // [128]  (1-centered)

    DFlash2ConvWeights attn_conv;
    DFlash2ConvWeights mlp_conv;

    // Dense projections (either FP8 block-128 or BF16)
    // When is_fp8 == true and dims are multiples of 128, qkv_proj_fp8 packs [q; k; v] and
    // gate_up_proj_fp8 packs [gate; up] contiguously with zero duplicate VRAM; individual
    // q/k/v and gate/up descriptors are sub-slices pointing directly into the packed slabs!
    FP8Block128Weight qkv_proj_fp8, gate_up_proj_fp8;
    FP8Block128Weight q_proj_fp8, k_proj_fp8, v_proj_fp8, o_proj_fp8;
    FP8Block128Weight gate_proj_fp8, up_proj_fp8, down_proj_fp8;

    __nv_bfloat16* q_proj_bf16 = nullptr;
    __nv_bfloat16* k_proj_bf16 = nullptr;
    __nv_bfloat16* v_proj_bf16 = nullptr;
    __nv_bfloat16* o_proj_bf16 = nullptr;
    __nv_bfloat16* gate_proj_bf16 = nullptr;
    __nv_bfloat16* up_proj_bf16 = nullptr;
    __nv_bfloat16* down_proj_bf16 = nullptr;
};

struct DFlash2Weights {
    DFlash2Config cfg;
    bool is_fp8 = true;

    FP8Block128Weight fc_fp8;                   // [2048, 10240]
    __nv_bfloat16* fc_bf16 = nullptr;           // [2048, 10240]
    __nv_bfloat16* hidden_norm = nullptr;       // [2048] (1-centered)
    __nv_bfloat16* norm = nullptr;              // [2048] (1-centered)
    __nv_bfloat16* selector_hidden_proj = nullptr; // [256, 2048] BF16 (only 1 MiB)

    std::vector<DFlash2LayerWeights> layers;

    // Host-RAM codebooks (saves 242.5 MiB VRAM; gathers only ~113 KiB/step!)
    HostBuffer<uint16_t> pred_codebook_bf16;   // [248320, 256] BF16 (121.25 MiB)
    HostBuffer<uint16_t> succ_codebook_bf16;   // [248320, 256] BF16 (121.25 MiB)

    static size_t estimate_vram_bytes(const DFlash2Config& c, bool fp8) {
        size_t tot = 0;
        auto add = [&](size_t b) { tot += align_up(b, L4_ALIGN); };
        auto add_lin = [&](int N, int K) {
            if (fp8) {
                add((size_t)N * K);
                add((size_t)((N + 127) / 128) * ((K + 127) / 128) * sizeof(float));
            } else {
                add((size_t)N * K * 2);
            }
        };
        const int H = c.hidden_size;
        const int I = c.intermediate_size;
        const int QD = c.num_attention_heads * c.head_dim;
        const int KVD = c.num_key_value_heads * c.head_dim;
        const int conv_out = 2 * c.conv_kernel_size * c.conv_num_groups; // 512

        add_lin(H, c.num_target_layers * H); // fc [2048, 10240]
        add(H * 2);                          // hidden_norm
        add(H * 2);                          // norm
        add((size_t)c.selector_rank * H * 2);// selector hidden_projection

        for (int l = 0; l < c.num_hidden_layers; ++l) {
            add(H * 2); // input_layernorm
            add(H * 2); // post_attention_layernorm
            add(c.head_dim * 2);
            add(c.head_dim * 2);
            // attn_conv & mlp_conv
            add((size_t)2 * c.conv_kernel_size * H * 2);
            add_lin(conv_out, H);
            add((size_t)2 * c.conv_kernel_size * H * 2);
            add_lin(conv_out, H);
            // attention
            if (fp8 && (QD % 128 == 0) && (KVD % 128 == 0)) {
                add_lin(QD + 2 * KVD, H);
            } else {
                add_lin(QD, H);
                add_lin(KVD, H);
                add_lin(KVD, H);
            }
            add_lin(H, QD);
            // MLP
            if (fp8 && (I % 128 == 0)) {
                add_lin(2 * I, H);
            } else {
                add_lin(I, H);
                add_lin(I, H);
            }
            add_lin(H, I);
        }
        return tot;
    }

    void allocate_from_slab(StaticVramSlab& slab, const DFlash2Config& c, bool fp8) {
        cfg = c;
        is_fp8 = fp8;
        layers.resize(c.num_hidden_layers);

        auto alloc_lin = [&](FP8Block128Weight& wf, __nv_bfloat16*& wb, int N, int K) {
            if (fp8) {
                wf.N = N; wf.K = K;
                wf.w = slab.alloc<uint8_t>((size_t)N * K);
                wf.scale_inv = slab.alloc<float>((size_t)((N + 127) / 128) * ((K + 127) / 128));
                wb = nullptr;
            } else {
                wf = {};
                wb = slab.alloc<__nv_bfloat16>((size_t)N * K);
            }
        };

        const int H = c.hidden_size;
        const int I = c.intermediate_size;
        const int QD = c.num_attention_heads * c.head_dim;
        const int KVD = c.num_key_value_heads * c.head_dim;
        const int conv_out = 2 * c.conv_kernel_size * c.conv_num_groups;

        alloc_lin(fc_fp8, fc_bf16, H, c.num_target_layers * H);
        hidden_norm = slab.alloc<__nv_bfloat16>(H);
        norm = slab.alloc<__nv_bfloat16>(H);
        selector_hidden_proj = slab.alloc<__nv_bfloat16>((size_t)c.selector_rank * H);

        for (int l = 0; l < c.num_hidden_layers; ++l) {
            auto& lw = layers[l];
            lw.input_layernorm = slab.alloc<__nv_bfloat16>(H);
            lw.post_attention_layernorm = slab.alloc<__nv_bfloat16>(H);
            lw.q_norm = slab.alloc<__nv_bfloat16>(c.head_dim);
            lw.k_norm = slab.alloc<__nv_bfloat16>(c.head_dim);

            lw.attn_conv.base_kernel = slab.alloc<__nv_bfloat16>((size_t)2 * c.conv_kernel_size * H);
            alloc_lin(lw.attn_conv.kernel_proj_fp8, lw.attn_conv.kernel_proj_bf16, conv_out, H);
            lw.mlp_conv.base_kernel = slab.alloc<__nv_bfloat16>((size_t)2 * c.conv_kernel_size * H);
            alloc_lin(lw.mlp_conv.kernel_proj_fp8, lw.mlp_conv.kernel_proj_bf16, conv_out, H);

            if (fp8 && (QD % 128 == 0) && (KVD % 128 == 0) && (H % 128 == 0)) {
                const int k_blks_h = H / 128;
                alloc_lin(lw.qkv_proj_fp8, lw.q_proj_bf16, QD + 2 * KVD, H);
                lw.q_proj_bf16 = lw.k_proj_bf16 = lw.v_proj_bf16 = nullptr;
                lw.q_proj_fp8 = {lw.qkv_proj_fp8.w, lw.qkv_proj_fp8.scale_inv, QD, H};
                lw.k_proj_fp8 = {lw.qkv_proj_fp8.w + (size_t)QD * H,
                                 lw.qkv_proj_fp8.scale_inv + (size_t)(QD / 128) * k_blks_h,
                                 KVD, H};
                lw.v_proj_fp8 = {lw.qkv_proj_fp8.w + (size_t)(QD + KVD) * H,
                                 lw.qkv_proj_fp8.scale_inv + (size_t)((QD + KVD) / 128) * k_blks_h,
                                 KVD, H};
            } else {
                lw.qkv_proj_fp8 = {};
                alloc_lin(lw.q_proj_fp8, lw.q_proj_bf16, QD, H);
                alloc_lin(lw.k_proj_fp8, lw.k_proj_bf16, KVD, H);
                alloc_lin(lw.v_proj_fp8, lw.v_proj_bf16, KVD, H);
            }
            alloc_lin(lw.o_proj_fp8, lw.o_proj_bf16, H, QD);
            if (fp8 && (I % 128 == 0) && (H % 128 == 0)) {
                const int k_blks_h = H / 128;
                alloc_lin(lw.gate_up_proj_fp8, lw.gate_proj_bf16, 2 * I, H);
                lw.gate_proj_bf16 = lw.up_proj_bf16 = nullptr;
                lw.gate_proj_fp8 = {lw.gate_up_proj_fp8.w, lw.gate_up_proj_fp8.scale_inv, I, H};
                lw.up_proj_fp8   = {lw.gate_up_proj_fp8.w + (size_t)I * H,
                                    lw.gate_up_proj_fp8.scale_inv + (size_t)(I / 128) * k_blks_h,
                                    I, H};
            } else {
                lw.gate_up_proj_fp8 = {};
                alloc_lin(lw.gate_proj_fp8, lw.gate_proj_bf16, I, H);
                alloc_lin(lw.up_proj_fp8,   lw.up_proj_bf16,   I, H);
            }
            alloc_lin(lw.down_proj_fp8, lw.down_proj_bf16, H, I);
        }
    }
};

} // namespace l4