// csrc/runtime/qwen4_runner.hpp
// Bare-metal zero-PyTorch Qwen4-35B-A3B inference runtime on Google Colab NVIDIA L4 (sm_89).
#pragma once

#include "../core/cuda_utils.cuh"
#include "../core/model_config.hpp"
#include "../core/qwen4_weights.hpp"
#include "../core/vram_slab.cuh"
#include "../host/host_tables.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace l4 {

struct MoEExpertTask;

struct RunnerOptions {
    int max_seq_len = 8192;
    int max_prefill_chunk = 256;
    bool fp8_lm_head = true;
    int max_layers = -1;     // -1 = all 40 layers
    bool skip_engram = false;
    bool verbose = true;
};

struct StepTiming {
    double prefill_ms = 0.0;
    double decode_ms_total = 0.0;
    int prefill_tokens = 0;
    int decode_tokens = 0;
    size_t vram_used_mib = 0;
    size_t vram_free_mib = 0;
};

class Qwen4Runner {
public:
    Qwen4Runner() = default;
    ~Qwen4Runner() { release(); }

    Qwen4Runner(const Qwen4Runner&) = delete;
    Qwen4Runner& operator=(const Qwen4Runner&) = delete;

    // Allocate single static cuMemMap VRAM slab and load weights from safetensors directory.
    void load(const std::string& model_dir, const RunnerOptions& opts = {});
    void release();

    // Reset all sequence state (GDN recurrent/conv, PLE conv, QSA KV/indexer, host n-gram ring).
    void reset();

    // Run forward pass for `tokens[0..num_tokens-1]` (handles arbitrary length by chunking).
    // Computes logits for the final token into internal `d_logits_` and returns argmax token ID.
    // Optional `dump_layer`: if >= 0 (0..39 = after decoder layer L [M, 8192], 40 = after final mixer [M, 2048]),
    // writes FP32 hidden state of the last chunk to `dump_out`.
    int32_t forward_tokens(
        const int64_t* tokens,
        int num_tokens,
        bool compute_logits = true,
        int dump_layer = -1,
        std::vector<float>* dump_out = nullptr);

    // Copy latest FP32 logits [vocab_size] to host
    void copy_logits(std::vector<float>& out_logits) const;

    // Greedy generation loop: prefill prompt_ids, then generate up to max_new_tokens.
    std::vector<int64_t> generate_greedy(
        const std::vector<int64_t>& prompt_ids,
        int max_new_tokens,
        StepTiming* timing = nullptr,
        bool stop_on_eos = true,
        int dump_layer = -1,
        std::vector<float>* dump_out = nullptr);

    int current_pos() const { return pos_; }
    const Qwen4Config& config() const { return cfg_; }
    const StaticVramSlab& slab() const { return slab_; }

private:
    void forward_chunk(
        const int64_t* tokens,
        int M,
        bool compute_logits,
        int dump_layer,
        std::vector<float>* dump_out);

    Qwen4Config cfg_;
    RunnerOptions opts_;
    int active_layers_ = 40;
    int pos_ = 0;

    StaticVramSlab slab_;
    Qwen4Weights weights_;
    HostTableEngine host_tables_;
    cudaStream_t stream_ = nullptr;

    // Persistent sequence state buffers (all inside StaticVramSlab!)
    // Indexed by linear_idx (0..29) and full_idx (0..9)
    std::vector<float*> gdn_recurrent_states_;       // 30 x [32, 128, 128] FP32 (60 MiB)
    std::vector<__nv_bfloat16*> gdn_conv_states_;    // 30 x [3, 8192] BF16 (1.41 MiB)
    __nv_bfloat16* ple_conv_state_ = nullptr;        // [9, 8192] BF16 (0.14 MiB)
    std::vector<__nv_bfloat16*> qsa_k_caches_;       // 10 x [max_seq, 2, 256] BF16
    std::vector<__nv_bfloat16*> qsa_v_caches_;       // 10 x [max_seq, 2, 256] BF16
    std::vector<__nv_bfloat16*> qsa_idx_k_caches_;   // 10 x [max_seq/4, 128] BF16
    std::vector<__nv_bfloat16*> qsa_idx_k_tails_;    // 10 x [4, 128] BF16
    size_t state_region_offset_ = 0;
    size_t state_region_bytes_ = 0;

    // Static activation scratchpad (aliased cleanly across blocks!)
    __nv_bfloat16* s_embed_ = nullptr;        // [MAX_C, 2048]
    __nv_bfloat16* s_ple_emb_ = nullptr;      // [MAX_C, 2048]
    __nv_bfloat16* s_hyper_ = nullptr;        // [MAX_C, 8192]
    __nv_bfloat16* s_mixed_ = nullptr;        // [MAX_C, 2048]
    __nv_bfloat16* s_block_out_ = nullptr;    // [MAX_C, 2048]
    float*         s_inject_w_ = nullptr;     // [MAX_C, 4]

    // Four general [MAX_C, 8192] BF16 scratch banks (reused cleanly by mHC, PLE, GDN, QSA)
    __nv_bfloat16* s_bank0_ = nullptr;
    __nv_bfloat16* s_bank1_ = nullptr;
    __nv_bfloat16* s_bank2_ = nullptr;
    __nv_bfloat16* s_bank3_ = nullptr;

    // Small FP32 scratch banks (GDN a/b, QSA indexer scores, MoE router/tasks)
    float*         s_gdn_a_ = nullptr;        // [MAX_C, 32]
    float*         s_gdn_b_ = nullptr;        // [MAX_C, 32]
    float*         s_idx_scores_ = nullptr;   // [MAX_C, max_seq/4]
    int32_t*       s_sel_groups_ = nullptr;   // [MAX_C, 512]

    // MoE scratchpad
    float*         s_router_logits_ = nullptr; // [MAX_C, 256]
    int32_t*       s_topk_ids_ = nullptr;      // [MAX_C, 8]
    float*         s_topk_weights_ = nullptr;  // [MAX_C, 8]
    float*         s_shared_gate_ = nullptr;   // [MAX_C]
    __nv_bfloat16* s_pair_gu_ = nullptr;       // [MAX_C * 8, 1024]
    __nv_bfloat16* s_pair_inter_ = nullptr;    // [MAX_C * 8, 512]
    __nv_bfloat16* s_pair_down_ = nullptr;     // [MAX_C * 8, 2048]
    MoEExpertTask* s_moe_tasks_ = nullptr;     // [MAX_C * 8]
    int32_t*       s_sorted_toks_ = nullptr;   // [MAX_C * 8]
    int32_t*       s_sorted_pairs_ = nullptr;  // [MAX_C * 8]
    float*         s_sorted_wts_ = nullptr;    // [MAX_C * 8]
    int32_t*       s_num_tasks_ = nullptr;     // [1]

    // Logits & argmax
    float*         s_logits_ = nullptr;        // [vocab_size]
    float*         s_argmax_vals_ = nullptr;   // [116]
    int32_t*       s_argmax_ids_ = nullptr;    // [116]
    int32_t*       s_argmax_out_ = nullptr;    // [1]
    int32_t*       h_argmax_pinned_ = nullptr; // [1] pinned host scalar
};

} // namespace l4
