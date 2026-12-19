// csrc/core/qwen4_weights.hpp
// Exact device and host weight layouts for willyb23/Qwen4-35B-A3B-NVFP4-FP8-Dense.
// Packs 124,517 fragmented HF safetensors keys into contiguous static VRAM slabs.
#pragma once

#include "cuda_utils.cuh"
#include "model_config.hpp"
#include "vram_slab.cuh"

#include <cstdint>
#include <vector>

namespace l4 {

// Block-128 FP8 E4M3 weight matrix [N, K] with F32 block scales [N/128, K/128].
// Dequant: w_fp32[r, c] = fp8_e4m3(w[r, c]) * scale_inv[(r/128) * (K/128) + (c/128)].
struct FP8Block128Weight {
    uint8_t* w = nullptr;         // [N, K] F8_E4M3
    float* scale_inv = nullptr;   // [ceil(N/128), ceil(K/128)] F32
    int N = 0;
    int K = 0;
};

// Contiguous 256-expert NVFP4 weights for one MoE layer.
// gate_proj [E, 512, 2048] and up_proj [E, 512, 2048] are concatenated per expert into
// gate_up_w [E, 1024, 1024] (rows 0..511 = gate, rows 512..1023 = up) with separate scale2[E][2]!
struct NVFP4ExpertWeights {
    uint8_t* gate_up_w = nullptr;   // [E, 2*I, H/2] U8 (low nib = even col)
    uint8_t* gate_up_s = nullptr;   // [E, 2*I, H/16] F8_E4M3
    float*   gate_up_s2 = nullptr;  // [E, 2] F32 (s2[e*2+0]=gate, s2[e*2+1]=up)

    uint8_t* down_w = nullptr;      // [E, H, I/2] U8
    uint8_t* down_s = nullptr;      // [E, H, I/16] F8_E4M3
    float*   down_s2 = nullptr;     // [E] F32
};

// 4-stream Gated Residual (Hyper-Connection) weights.
// mix_down [256, 8192] and mix_up [8192, 256] are exact multiples of 128x128 -> on-the-fly FP8 saves 324 MiB!
struct HyperConnWeights {
    bool is_fp8 = false;
    __nv_bfloat16* hc_norm = nullptr;      // [8192] (1 + w) RMSNorm grouped by 2048
    __nv_bfloat16* mix_down = nullptr;     // [256, 8192] BF16 (when !is_fp8)
    __nv_bfloat16* mix_up = nullptr;       // [8192, 256] BF16 (when !is_fp8)
    FP8Block128Weight mix_down_fp8;        // [256, 8192] FP8  (when is_fp8)
    FP8Block128Weight mix_up_fp8;          // [8192, 256] FP8  (when is_fp8)
    __nv_bfloat16* block_inject = nullptr; // [4, 8192] (null for final hyper_connection_mixer)
};

// Gated DeltaNet weights (30 linear_attention layers)
struct GDNWeights {
    FP8Block128Weight in_proj_qkv;          // [8192, 2048]
    FP8Block128Weight in_proj_z;            // [4096, 2048]
    FP8Block128Weight out_proj;             // [2048, 4096]
    __nv_bfloat16* in_proj_a = nullptr;     // [32, 2048]
    __nv_bfloat16* in_proj_b = nullptr;     // [32, 2048]
    __nv_bfloat16* conv1d_w = nullptr;      // [8192, 4] (squeezed from [8192, 1, 4])
    __nv_bfloat16* norm_w = nullptr;        // [128] (1-centered w, NOT 1+w!)
    float* A_log = nullptr;                 // [32] pre-converted to FP32 on load
    float* dt_bias = nullptr;               // [32] pre-converted to FP32 on load
};

// Qwen Sparse Attention weights (10 full_attention layers)
struct QSAWeights {
    FP8Block128Weight q_proj;               // [8192, 2048] (16 heads x [q:256, gate:256])
    FP8Block128Weight k_proj;               // [512, 2048]
    FP8Block128Weight v_proj;               // [512, 2048]
    FP8Block128Weight o_proj;               // [2048, 4096]
    __nv_bfloat16* q_norm = nullptr;        // [256] (1 + w)
    __nv_bfloat16* k_norm = nullptr;        // [256] (1 + w)
    // QSA Indexer
    __nv_bfloat16* index_qk_proj = nullptr; // [640, 2048] (4*128 Q + 1*128 K)
    __nv_bfloat16* index_q_norm = nullptr;  // [128] (1 + w)
    __nv_bfloat16* index_k_norm = nullptr;  // [128] (1 + w)
};

// Layer 1 PLE / Engram device-side weights (table lives in host RAM!)
struct PLEDeviceWeights {
    __nv_bfloat16* key_proj = nullptr;   // [8192, 2048]
    __nv_bfloat16* value_proj = nullptr; // [2048, 2048]
    __nv_bfloat16* norm_key = nullptr;   // [8192] (1 + w) group=2048
    __nv_bfloat16* norm_query = nullptr; // [8192] (1 + w) group=2048
    __nv_bfloat16* norm_conv = nullptr;  // [8192] (1 + w) group=2048
    __nv_bfloat16* conv1d_w = nullptr;   // [8192, 4] dilated causal conv (dilation=3)
};

// Per-layer MoE weights (40 layers)
struct MoEWeights {
    __nv_bfloat16* router_w = nullptr;        // [256, 2048]
    __nv_bfloat16* shared_gate_w = nullptr;   // [1, 2048]
    FP8Block128Weight shared_gate;            // [512, 2048]
    FP8Block128Weight shared_up;              // [512, 2048]
    FP8Block128Weight shared_down;            // [2048, 512]
    NVFP4ExpertWeights experts;
};

struct DecoderLayerWeights {
    bool is_full_attn = false;
    bool has_ple = false;
    HyperConnWeights attn_hc;
    HyperConnWeights mlp_hc;
    GDNWeights gdn;
    QSAWeights qsa;
    MoEWeights moe;
    PLEDeviceWeights ple;
};

// Host-resident lookup tables (eliminates 20.08 GiB from L4 VRAM!)
struct HostLookupTables {
    // Untied embed_tokens [248320, 2048] BF16 (970.0 MiB in host RAM, hugepage-backed)
    HostBuffer<uint16_t> embed_tokens;

    // PLE / Engram 128 F8_E4M3 shards, each [1250028, 128] (19.11 GiB in host RAM, hugepage-backed)
    std::vector<HostBuffer<uint8_t>> ngram_shards;
    float ngram_weight_scale = 1.0f;
    int64_t layer_multipliers[3] = {0, 0, 0};
    int64_t ngram_heads_offsets[16] = {};
    int64_t ngram_heads_vocab_sizes[16] = {};
    int64_t rows_per_shard = 1250028;
};

// Complete Qwen4-35B-A3B model weights on L4 VRAM + Host RAM
struct Qwen4Weights {
    Qwen4Config cfg;
    bool lm_head_is_fp8 = true; // default: on-the-fly per-row FP8 (486 MiB vs 970 MiB BF16)
    bool mhc_is_fp8 = true;     // default: on-the-fly block-128 FP8 (324 MiB vs 648 MiB BF16)

    std::vector<DecoderLayerWeights> layers;
    HyperConnWeights final_hc_mixer;

    // lm_head [248320, 2048]: either FP8 per-row scaled OR BF16 (for exact parity mode)
    uint8_t* lm_head_fp8_w = nullptr;        // [V, H] F8_E4M3
    float*   lm_head_fp8_scale = nullptr;    // [V] F32 (per-row max|w|/448)
    __nv_bfloat16* lm_head_bf16_w = nullptr; // [V, H] BF16 (when !lm_head_is_fp8)

    HostLookupTables host;

    // Exact static VRAM byte calculation for all weights in `cfg` (with 256B alignment slack).
    static size_t estimate_weight_vram_bytes(const Qwen4Config& c, bool fp8_lm_head, bool fp8_mhc = true) {
        size_t total = 0;
        auto add = [&](size_t bytes) { total += align_up(bytes, L4_ALIGN); };
        auto add_fp8 = [&](int N, int K) {
            add((size_t)N * K);
            add((size_t)((N + 127) / 128) * ((K + 127) / 128) * sizeof(float));
        };
        auto add_hc = [&](bool combine) {
            add((size_t)c.hc_hidden_size() * 2);
            if (fp8_mhc) {
                add_fp8(c.hc_lowrank, c.hc_hidden_size());
                add_fp8(c.hc_hidden_size(), c.hc_lowrank);
            } else {
                add((size_t)c.hc_lowrank * c.hc_hidden_size() * 2);
                add((size_t)c.hc_hidden_size() * c.hc_lowrank * 2);
            }
            if (combine) add((size_t)c.hc_count * c.hc_hidden_size() * 2);
        };

        for (int l = 0; l < c.num_hidden_layers; ++l) {
            add_hc(true);
            add_hc(true);
            if (c.is_full_attn(l)) {
                add_fp8(c.num_attention_heads * c.head_dim * 2, c.hidden_size);
                add_fp8(c.num_key_value_heads * c.head_dim, c.hidden_size);
                add_fp8(c.num_key_value_heads * c.head_dim, c.hidden_size);
                add_fp8(c.hidden_size, c.num_attention_heads * c.head_dim);
                add((size_t)c.head_dim * 2);
                add((size_t)c.head_dim * 2);
                add((size_t)(c.indexer_n_heads + c.indexer_kv_heads) * c.indexer_head_dim * c.hidden_size * 2);
                add((size_t)c.indexer_head_dim * 2);
                add((size_t)c.indexer_head_dim * 2);
            } else {
                add_fp8(c.linear_conv_dim(), c.hidden_size);
                add_fp8(c.linear_value_dim(), c.hidden_size);
                add_fp8(c.hidden_size, c.linear_value_dim());
                add((size_t)c.linear_num_value_heads * c.hidden_size * 2);
                add((size_t)c.linear_num_value_heads * c.hidden_size * 2);
                add((size_t)c.linear_conv_dim() * c.linear_conv_kernel_dim * 2);
                add((size_t)c.linear_value_head_dim * 2);
                add((size_t)c.linear_num_value_heads * 4);
                add((size_t)c.linear_num_value_heads * 4);
            }
            if (l == c.ple_layer_idx) {
                add((size_t)c.hc_hidden_size() * c.ple_embed_dim * 2);
                add((size_t)c.hidden_size * c.ple_embed_dim * 2);
                add((size_t)c.hc_hidden_size() * 2);
                add((size_t)c.hc_hidden_size() * 2);
                add((size_t)c.hc_hidden_size() * 2);
                add((size_t)c.hc_hidden_size() * c.ple_conv_kernel_size * 2);
            }
            // MoE
            add((size_t)c.num_experts * c.hidden_size * 2);
            add((size_t)c.hidden_size * 2);
            add_fp8(c.shared_expert_intermediate_size, c.hidden_size);
            add_fp8(c.shared_expert_intermediate_size, c.hidden_size);
            add_fp8(c.hidden_size, c.shared_expert_intermediate_size);
            // NVFP4 experts
            add((size_t)c.num_experts * (2 * c.moe_intermediate_size) * (c.hidden_size / 2));
            add((size_t)c.num_experts * (2 * c.moe_intermediate_size) * (c.hidden_size / 16));
            add((size_t)c.num_experts * 2 * sizeof(float));
            add((size_t)c.num_experts * c.hidden_size * (c.moe_intermediate_size / 2));
            add((size_t)c.num_experts * c.hidden_size * (c.moe_intermediate_size / 16));
            add((size_t)c.num_experts * sizeof(float));
        }
        add_hc(false);
        if (fp8_lm_head) {
            add((size_t)c.vocab_size * c.hidden_size);
            add((size_t)c.vocab_size * sizeof(float));
        } else {
            add((size_t)c.vocab_size * c.hidden_size * 2);
        }
        return total;
    }

    // Allocate all device pointers from a StaticVramSlab
    void allocate_from_slab(StaticVramSlab& slab, const Qwen4Config& c, bool fp8_lm_head, bool fp8_mhc = true) {
        cfg = c;
        lm_head_is_fp8 = fp8_lm_head;
        mhc_is_fp8 = fp8_mhc;
        layers.resize(c.num_hidden_layers);

        auto alloc_fp8 = [&](FP8Block128Weight& w, int N, int K) {
            w.N = N;
            w.K = K;
            w.w = slab.alloc<uint8_t>((size_t)N * K);
            w.scale_inv = slab.alloc<float>((size_t)((N + 127) / 128) * ((K + 127) / 128));
        };
        auto alloc_hc = [&](HyperConnWeights& hc, bool combine) {
            hc.is_fp8 = fp8_mhc;
            hc.hc_norm = slab.alloc<__nv_bfloat16>(c.hc_hidden_size());
            if (fp8_mhc) {
                alloc_fp8(hc.mix_down_fp8, c.hc_lowrank, c.hc_hidden_size());
                alloc_fp8(hc.mix_up_fp8,   c.hc_hidden_size(), c.hc_lowrank);
            } else {
                hc.mix_down = slab.alloc<__nv_bfloat16>((size_t)c.hc_lowrank * c.hc_hidden_size());
                hc.mix_up = slab.alloc<__nv_bfloat16>((size_t)c.hc_hidden_size() * c.hc_lowrank);
            }
            hc.block_inject = combine ? slab.alloc<__nv_bfloat16>((size_t)c.hc_count * c.hc_hidden_size()) : nullptr;
        };

        for (int l = 0; l < c.num_hidden_layers; ++l) {
            auto& lw = layers[l];
            lw.is_full_attn = c.is_full_attn(l);
            lw.has_ple = (l == c.ple_layer_idx);

            alloc_hc(lw.attn_hc, true);
            alloc_hc(lw.mlp_hc, true);

            if (lw.is_full_attn) {
                alloc_fp8(lw.qsa.q_proj, c.num_attention_heads * c.head_dim * 2, c.hidden_size);
                alloc_fp8(lw.qsa.k_proj, c.num_key_value_heads * c.head_dim, c.hidden_size);
                alloc_fp8(lw.qsa.v_proj, c.num_key_value_heads * c.head_dim, c.hidden_size);
                alloc_fp8(lw.qsa.o_proj, c.hidden_size, c.num_attention_heads * c.head_dim);
                lw.qsa.q_norm = slab.alloc<__nv_bfloat16>(c.head_dim);
                lw.qsa.k_norm = slab.alloc<__nv_bfloat16>(c.head_dim);
                lw.qsa.index_qk_proj = slab.alloc<__nv_bfloat16>(
                    (size_t)(c.indexer_n_heads + c.indexer_kv_heads) * c.indexer_head_dim * c.hidden_size);
                lw.qsa.index_q_norm = slab.alloc<__nv_bfloat16>(c.indexer_head_dim);
                lw.qsa.index_k_norm = slab.alloc<__nv_bfloat16>(c.indexer_head_dim);
            } else {
                alloc_fp8(lw.gdn.in_proj_qkv, c.linear_conv_dim(), c.hidden_size);
                alloc_fp8(lw.gdn.in_proj_z, c.linear_value_dim(), c.hidden_size);
                alloc_fp8(lw.gdn.out_proj, c.hidden_size, c.linear_value_dim());
                lw.gdn.in_proj_a = slab.alloc<__nv_bfloat16>((size_t)c.linear_num_value_heads * c.hidden_size);
                lw.gdn.in_proj_b = slab.alloc<__nv_bfloat16>((size_t)c.linear_num_value_heads * c.hidden_size);
                lw.gdn.conv1d_w = slab.alloc<__nv_bfloat16>((size_t)c.linear_conv_dim() * c.linear_conv_kernel_dim);
                lw.gdn.norm_w = slab.alloc<__nv_bfloat16>(c.linear_value_head_dim);
                lw.gdn.A_log = slab.alloc<float>(c.linear_num_value_heads);
                lw.gdn.dt_bias = slab.alloc<float>(c.linear_num_value_heads);
            }

            if (lw.has_ple) {
                lw.ple.key_proj = slab.alloc<__nv_bfloat16>((size_t)c.hc_hidden_size() * c.ple_embed_dim);
                lw.ple.value_proj = slab.alloc<__nv_bfloat16>((size_t)c.hidden_size * c.ple_embed_dim);
                lw.ple.norm_key = slab.alloc<__nv_bfloat16>(c.hc_hidden_size());
                lw.ple.norm_query = slab.alloc<__nv_bfloat16>(c.hc_hidden_size());
                lw.ple.norm_conv = slab.alloc<__nv_bfloat16>(c.hc_hidden_size());
                lw.ple.conv1d_w = slab.alloc<__nv_bfloat16>((size_t)c.hc_hidden_size() * c.ple_conv_kernel_size);
            }

            lw.moe.router_w = slab.alloc<__nv_bfloat16>((size_t)c.num_experts * c.hidden_size);
            lw.moe.shared_gate_w = slab.alloc<__nv_bfloat16>(c.hidden_size);
            alloc_fp8(lw.moe.shared_gate, c.shared_expert_intermediate_size, c.hidden_size);
            alloc_fp8(lw.moe.shared_up, c.shared_expert_intermediate_size, c.hidden_size);
            alloc_fp8(lw.moe.shared_down, c.hidden_size, c.shared_expert_intermediate_size);

            lw.moe.experts.gate_up_w = slab.alloc<uint8_t>((size_t)c.num_experts * (2 * c.moe_intermediate_size) * (c.hidden_size / 2));
            lw.moe.experts.gate_up_s = slab.alloc<uint8_t>((size_t)c.num_experts * (2 * c.moe_intermediate_size) * (c.hidden_size / 16));
            lw.moe.experts.gate_up_s2 = slab.alloc<float>((size_t)c.num_experts * 2);
            lw.moe.experts.down_w = slab.alloc<uint8_t>((size_t)c.num_experts * c.hidden_size * (c.moe_intermediate_size / 2));
            lw.moe.experts.down_s = slab.alloc<uint8_t>((size_t)c.num_experts * c.hidden_size * (c.moe_intermediate_size / 16));
            lw.moe.experts.down_s2 = slab.alloc<float>(c.num_experts);
        }

        alloc_hc(final_hc_mixer, false);
        if (fp8_lm_head) {
            lm_head_fp8_w = slab.alloc<uint8_t>((size_t)c.vocab_size * c.hidden_size);
            lm_head_fp8_scale = slab.alloc<float>(c.vocab_size);
        } else {
            lm_head_bf16_w = slab.alloc<__nv_bfloat16>((size_t)c.vocab_size * c.hidden_size);
        }
    }
};

} // namespace l4
