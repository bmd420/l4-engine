// csrc/host/host_tables.cpp
// Host-RAM embed_tokens + exact Qwen4 PLE/Engram 16-head hashed F8_E4M3 lookup.
#include "host_tables.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace l4 {

void HostTableEngine::init(const HostLookupTables* tables, const Qwen4Config& cfg, int max_batch) {
    release();
    tables_ = tables;
    cfg_ = cfg;
    max_batch_ = max_batch;
    reset_sequence();

    // Build exact 256-entry FP8 E4M3 * weight_scale -> BF16 LUT
    const float scale = tables_ ? tables_->ngram_weight_scale : 1.0f;
    for (int b = 0; b < 256; ++b) {
        float v = fp8_e4m3_to_f32_host((uint8_t)b) * scale;
        fp8_to_bf16_lut_[b] = f32_to_bf16_bits_rne(v);
    }

    size_t buf_bytes = (size_t)max_batch_ * cfg_.hidden_size * sizeof(uint16_t);
    for (int s = 0; s < 2; ++s) {
        CHECK_CUDA(cudaHostAlloc(&h_embed_pinned_[s], buf_bytes, cudaHostAllocDefault));
        CHECK_CUDA(cudaHostAlloc(&h_ple_pinned_[s],   buf_bytes, cudaHostAllocDefault));
        CHECK_CUDA(cudaEventCreateWithFlags(&htod_done_[s], cudaEventDisableTiming));
    }
    ping_ = 0;
    ngram_ids_buf_.resize((size_t)max_batch_ * 16);
}

void HostTableEngine::release() {
    for (int s = 0; s < 2; ++s) {
        if (htod_done_[s]) {
            CHECK_CUDA_WARN(cudaEventDestroy(htod_done_[s]));
            htod_done_[s] = nullptr;
        }
        if (h_embed_pinned_[s]) {
            CHECK_CUDA_WARN(cudaFreeHost(h_embed_pinned_[s]));
            h_embed_pinned_[s] = nullptr;
        }
        if (h_ple_pinned_[s]) {
            CHECK_CUDA_WARN(cudaFreeHost(h_ple_pinned_[s]));
            h_ple_pinned_[s] = nullptr;
        }
    }
    ping_ = 0;
    ngram_ids_buf_.clear();
}

void HostTableEngine::reset_sequence() {
    prev2_ = cfg_.eos_token_id;
    prev1_ = cfg_.eos_token_id;
}

void HostTableEngine::compute_ngram_ids(const int64_t* token_ids, int num_tokens, int64_t* out_ids_16) {
    const int64_t eos = cfg_.eos_token_id;
    const uint64_t m0 = static_cast<uint64_t>(tables_->layer_multipliers[0]);
    const uint64_t m1 = static_cast<uint64_t>(tables_->layer_multipliers[1]);
    const uint64_t m2 = static_cast<uint64_t>(tables_->layer_multipliers[2]);

    for (int t = 0; t < num_tokens; ++t) {
        const int64_t tok = token_ids[t];
        // Exact streaming equivalent of Qwen4MoeTextNGramEmbedding._shift_right_ignore_eos
        // Unsigned uint64_t arithmetic avoids signed overflow UB & negative modulo on future models.
        const uint64_t s0 = static_cast<uint64_t>(tok);
        const uint64_t s1 = static_cast<uint64_t>(prev1_);
        const uint64_t s2 = static_cast<uint64_t>((prev1_ == eos) ? eos : prev2_);

        const uint64_t mixed2 = (s0 * m0) ^ (s1 * m1);
        const uint64_t mixed3 = mixed2 ^ (s2 * m2);

        int64_t* row_ids = out_ids_16 + (size_t)t * 16;
        for (int h = 0; h < 8; ++h) {
            uint64_t vs = static_cast<uint64_t>(tables_->ngram_heads_vocab_sizes[h]);
            row_ids[h] = static_cast<int64_t>(mixed2 % vs) + tables_->ngram_heads_offsets[h];
        }
        for (int h = 8; h < 16; ++h) {
            uint64_t vs = static_cast<uint64_t>(tables_->ngram_heads_vocab_sizes[h]);
            row_ids[h] = static_cast<int64_t>(mixed3 % vs) + tables_->ngram_heads_offsets[h];
        }

        prev2_ = prev1_;
        prev1_ = tok;
    }
}

void HostTableEngine::gather_and_upload(
    const int64_t* token_ids,
    int num_tokens,
    __nv_bfloat16* d_embed_out,
    __nv_bfloat16* d_ple_emb_out,
    cudaStream_t stream,
    bool advance_state)
{
    if (num_tokens <= 0 || num_tokens > max_batch_) {
        throw std::invalid_argument(
            "[l4-engine] HostTableEngine num_tokens=" + std::to_string(num_tokens) +
            " out of range [1, " + std::to_string(max_batch_) + "]");
    }

    const int slot = ping_;
    ping_ ^= 1;
    CHECK_CUDA(cudaEventSynchronize(htod_done_[slot]));

    const int64_t saved_p2 = prev2_, saved_p1 = prev1_;
    const int H = cfg_.hidden_size;
    // 1. Gather untied BF16 embed_tokens rows (4 KiB / token)
    for (int t = 0; t < num_tokens; ++t) {
        int64_t tid = token_ids[t];
        if (tid < 0 || tid >= cfg_.vocab_size) {
            throw std::invalid_argument(
                "[l4-engine] Token ID " + std::to_string(tid) +
                " out of vocab [0, " + std::to_string(cfg_.vocab_size) + ")");
        }
        std::memcpy(h_embed_pinned_[slot] + (size_t)t * H,
                    tables_->embed_tokens.data() + (size_t)tid * H,
                    (size_t)H * sizeof(uint16_t));
    }

    const size_t xfer_bytes = (size_t)num_tokens * H * sizeof(uint16_t);
    CHECK_CUDA(cudaMemcpyAsync(d_embed_out, h_embed_pinned_[slot], xfer_bytes, cudaMemcpyHostToDevice, stream));

    // 2. Gather 16-head F8_E4M3 PLE / Engram rows (2 KiB / token read, LUT dequant -> 4 KiB BF16)
    if (d_ple_emb_out != nullptr && !tables_->ngram_shards.empty()) {
        compute_ngram_ids(token_ids, num_tokens, ngram_ids_buf_.data());

        const int64_t rps = tables_->rows_per_shard;
        const int head_dim = cfg_.ngram_head_dim(); // 128
        for (int t = 0; t < num_tokens; ++t) {
            uint16_t* dst_tok = h_ple_pinned_[slot] + (size_t)t * H;
            const int64_t* tid16 = ngram_ids_buf_.data() + (size_t)t * 16;
            for (int h = 0; h < 16; ++h) {
                int64_t g_row = tid16[h];
                int64_t sh = g_row / rps;
                int64_t l_row = g_row % rps;
                const uint8_t* src = tables_->ngram_shards[(size_t)sh].data() + (size_t)l_row * head_dim;
                uint16_t* dst = dst_tok + h * head_dim;
                for (int d = 0; d < head_dim; ++d) {
                    dst[d] = fp8_to_bf16_lut_[src[d]];
                }
            }
        }
        CHECK_CUDA(cudaMemcpyAsync(d_ple_emb_out, h_ple_pinned_[slot], xfer_bytes, cudaMemcpyHostToDevice, stream));
    }
    CHECK_CUDA(cudaEventRecord(htod_done_[slot], stream));
    if (!advance_state) {
        prev2_ = saved_p2;
        prev1_ = saved_p1;
    }
}

void HostTableEngine::gather_embed_only(const int64_t* token_ids, int num_tokens, __nv_bfloat16* d_embed_out, cudaStream_t stream) {
    if (num_tokens <= 0 || num_tokens > max_batch_) {
        throw std::invalid_argument(
            "[l4-engine] HostTableEngine::gather_embed_only num_tokens=" + std::to_string(num_tokens) +
            " out of range [1, " + std::to_string(max_batch_) + "]");
    }
    const int slot = ping_;
    ping_ ^= 1;
    CHECK_CUDA(cudaEventSynchronize(htod_done_[slot]));

    const int H = cfg_.hidden_size;
    for (int t = 0; t < num_tokens; ++t) {
        int64_t tid = token_ids[t];
        if (tid < 0 || tid >= cfg_.vocab_size) {
            throw std::invalid_argument(
                "[l4-engine] Token ID " + std::to_string(tid) +
                " out of vocab [0, " + std::to_string(cfg_.vocab_size) + ")");
        }
        std::memcpy(h_embed_pinned_[slot] + (size_t)t * H,
                    tables_->embed_tokens.data() + (size_t)tid * H,
                    (size_t)H * sizeof(uint16_t));
    }
    CHECK_CUDA(cudaMemcpyAsync(d_embed_out, h_embed_pinned_[slot], (size_t)num_tokens * H * sizeof(uint16_t),
                               cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaEventRecord(htod_done_[slot], stream));
}

} // namespace l4
