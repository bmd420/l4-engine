// csrc/host/host_tables.hpp
// Zero-VRAM host-RAM lookup engine for Qwen4-35B-A3B:
//   1. Untied embed_tokens [248320, 2048] BF16 (970 MiB in host RAM)
//   2. Layer 1 PLE / Engram 16-head F8_E4M3 n-gram embedding table (19.11 GiB in host RAM)
// Exact parity with modeling_qwen4_moe.py Qwen4MoeTextNGramEmbedding (_shift_right_ignore_eos).
#pragma once

#include "../core/cuda_utils.cuh"
#include "../core/qwen4_weights.hpp"

#include <cstdint>
#include <vector>

namespace l4 {

class HostTableEngine {
public:
    HostTableEngine() = default;
    ~HostTableEngine() { release(); }

    HostTableEngine(const HostTableEngine&) = delete;
    HostTableEngine& operator=(const HostTableEngine&) = delete;

    // Initialize precomputed FP8->BF16 LUT and pinned staging buffers for max_batch tokens.
    void init(const HostLookupTables* tables, const Qwen4Config& cfg, int max_batch = 512);
    void release();

    // Reset n-gram 2-token rolling context back to [eos, eos] (start of new sequence).
    void reset_sequence();
    void get_prev_context(int64_t& p2, int64_t& p1) const { p2 = prev2_; p1 = prev1_; }
    void set_prev_context(int64_t p2, int64_t p1) { prev2_ = p2; prev1_ = p1; }

    // Gather BF16 token embeddings [num_tokens, 2048] and PLE n-gram embeddings [num_tokens, 2048]
    // into pinned host memory and asynchronously copy both to device buffers on `stream`.
    // Advances internal 2-token n-gram history state (unless advance_state=false for speculative verify).
    void gather_and_upload(
        const int64_t* token_ids,
        int num_tokens,
        __nv_bfloat16* d_embed_out,    // [num_tokens, 2048]
        __nv_bfloat16* d_ple_emb_out,  // [num_tokens, 2048] (can be nullptr if engram disabled)
        cudaStream_t stream,
        bool advance_state = true);

    // Gather embeddings only (used by DFlash2 draft block [anchor, MASK, ..., MASK]).
    void gather_embed_only(const int64_t* token_ids, int num_tokens, __nv_bfloat16* d_embed_out, cudaStream_t stream);

    // Pure CPU gather helper (exposed for deterministic unit parity testing!).
    void compute_ngram_ids(const int64_t* token_ids, int num_tokens, int64_t* out_ids_16);

private:
    const HostLookupTables* tables_ = nullptr;
    Qwen4Config cfg_;
    int max_batch_ = 0;

    // 2-token rolling context initialized to {eos, eos}
    int64_t prev2_ = 248044;
    int64_t prev1_ = 248044;

    // Precomputed 256-entry LUT: F8_E4M3 byte -> BF16(fp8(b) * ngram_weight_scale)
    uint16_t fp8_to_bf16_lut_[256] = {};

    // Double-buffered pinned host staging [2][max_batch, 2048] BF16 + HtoD completion events
    // (prevents CPU overwrite of in-flight async DMA during multi-chunk prefill!)
    uint16_t* h_embed_pinned_[2] = {nullptr, nullptr};
    uint16_t* h_ple_pinned_[2] = {nullptr, nullptr};
    cudaEvent_t htod_done_[2] = {nullptr, nullptr};
    int ping_ = 0;
    std::vector<int64_t> ngram_ids_buf_;
};

} // namespace l4
