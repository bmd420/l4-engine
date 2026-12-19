// csrc/core/model_config.hpp
// Exact Qwen4-35B-A3B text model configuration (validated against modeling_qwen4_moe.py).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace l4 {

struct Qwen4Config {
    int vocab_size = 248320;
    int hidden_size = 2048;
    int num_hidden_layers = 40;
    int full_attention_interval = 4; // Layers 3, 7, 11, ..., 39 are QSA full_attention

    // Hyper-Connections (4-stream Gated Residual)
    int hc_count = 4;
    int hc_lowrank = 256;

    // Gated DeltaNet (linear_attention: 30 layers)
    int linear_num_key_heads = 16;
    int linear_num_value_heads = 32;
    int linear_key_head_dim = 128;
    int linear_value_head_dim = 128;
    int linear_conv_kernel_dim = 4;
    bool linear_gate_is_sigmoid = true; // config.output_gate_type == "sigmoid"

    // Qwen Sparse Attention (QSA full_attention: 10 layers)
    int num_attention_heads = 16;
    int num_key_value_heads = 2;
    int head_dim = 256;
    float partial_rotary_factor = 0.25f; // rotary_dim = 64
    float rope_theta = 10000000.0f;
    int indexer_n_heads = 4;
    int indexer_kv_heads = 1;
    int indexer_head_dim = 128;
    int indexer_budget = 2048;
    int indexer_compress_ratio = 4;

    // Sparse MoE (256 routed + 1 shared)
    int num_experts = 256;
    int num_experts_per_tok = 8;
    int moe_intermediate_size = 512;
    int shared_expert_intermediate_size = 512;
    bool norm_topk_prob = true;

    // Layer 1 PLE / Engram (ple_layer_ids = [2] -> 0-indexed layer 1)
    int ple_layer_idx = 1;
    int ple_embed_dim = 2048;
    int ple_conv_kernel_size = 4;
    int ngram_size = 3;
    int heads_per_ngram = 8;
    int split_ngram_parts = 128;
    int64_t ngram_rows_per_shard = 1250028;
    int64_t eos_token_id = 248044;

    float rms_norm_eps = 1e-6f;

    bool is_full_attn(int layer_idx) const {
        return ((layer_idx + 1) % full_attention_interval) == 0;
    }

    int linear_key_dim() const { return linear_num_key_heads * linear_key_head_dim; }   // 2048
    int linear_value_dim() const { return linear_num_value_heads * linear_value_head_dim; } // 4096
    int linear_conv_dim() const { return linear_key_dim() * 2 + linear_value_dim(); }   // 8192
    int rotary_dim() const { return (int)(head_dim * partial_rotary_factor); }          // 64
    int hc_hidden_size() const { return hc_count * hidden_size; }                       // 8192
    int ple_short_conv_state_len() const { return (ple_conv_kernel_size - 1) * ngram_size; } // 9
    int ngram_heads() const { return (ngram_size - 1) * heads_per_ngram; }              // 16
    int ngram_head_dim() const { return ple_embed_dim / ngram_heads(); }                // 128
};

// Exact RadixArk/Qwen4-35B-A3B-Dflash2 block-diffusion draft model configuration.
struct DFlash2Config {
    int vocab_size = 248320;
    int hidden_size = 2048;
    int intermediate_size = 6144;
    int num_hidden_layers = 5;
    int num_attention_heads = 16;
    int num_key_value_heads = 2;
    int head_dim = 128;
    int sliding_window = 2048;
    float rope_theta = 10000000.0f;
    float rms_norm_eps = 1e-6f;

    int block_size = 8; // 1 anchor + 7 proposals
    int mask_token_id = 248077;
    int conv_kernel_size = 2;
    int conv_group_size = 16;
    int conv_num_groups = 128; // 2048 / 16
    int selector_rank = 256;
    int selector_top_k = 16;
    int num_target_layers = 5;
    int target_layer_ids[5] = {20, 24, 28, 32, 36}; // SGLang attn_in_next = [19,23,27,31,35] + 1!
};

} // namespace l4
