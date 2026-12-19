// csrc/runtime/qwen4_runner.cu
// Bare-metal 40-layer Qwen4-35B-A3B forward pass and greedy generator on NVIDIA L4 (sm_89).
#include "qwen4_runner.hpp"

#include "../core/safetensors_loader.hpp"
#include "../kernels/gdn_linear_attn.cuh"
#include "../kernels/lm_head.cuh"
#include "../kernels/mhc.cuh"
#include "../kernels/nvfp4_moe.cuh"
#include "../kernels/ple_engram.cuh"
#include "../kernels/qsa_sparse_attn.cuh"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace l4 {

namespace {

size_t estimate_runtime_vram_bytes(const Qwen4Config& c, const RunnerOptions& opts) {
    const int L = (opts.max_layers > 0 && opts.max_layers < c.num_hidden_layers)
                      ? opts.max_layers
                      : c.num_hidden_layers;
    int n_lin = 0, n_full = 0;
    for (int l = 0; l < L; ++l) {
        if (c.is_full_attn(l)) ++n_full;
        else ++n_lin;
    }

    size_t tot = 0;
    auto add = [&](size_t b) { tot += align_up(b, L4_ALIGN); };

    // Weights: if loading a subset of layers, still estimate accurately
    Qwen4Config sub = c;
    sub.num_hidden_layers = L;
    tot += Qwen4Weights::estimate_weight_vram_bytes(sub, opts.fp8_lm_head);

    // Persistent sequence state buffers
    add((size_t)n_lin * 32 * 128 * 128 * sizeof(float));                  // GDN FP32 recurrent
    add((size_t)n_lin * 3 * 8192 * 2);                                    // GDN conv1d state
    add((size_t)9 * 8192 * 2);                                            // PLE conv1d state
    add((size_t)n_full * 2 * opts.max_seq_len * 2 * 256 * 2);             // QSA K + V cache BF16
    add((size_t)n_full * (opts.max_seq_len / 4) * 128 * 2);               // QSA indexer compressed K
    add((size_t)n_full * 4 * 128 * 2);                                    // QSA indexer rolling tail

    // Activation scratchpad (sized for max_prefill_chunk)
    const size_t MC = (size_t)opts.max_prefill_chunk;
    add(MC * 2048 * 2); // embed
    add(MC * 2048 * 2); // ple_emb
    add(MC * 8192 * 2); // hyper
    add(MC * 2048 * 2); // mixed
    add(MC * 2048 * 2); // block_out
    add(MC * 4 * 4);    // inject_w
    add(4 * MC * 8192 * 2); // 4 reusable banks
    add(MC * 32 * 4 * 2);   // gdn a/b
    add(MC * (opts.max_seq_len / 4) * 4); // indexer scores
    add(MC * 512 * 4);                    // selected groups
    add(MC * 256 * 4);                    // router logits
    add(MC * 8 * 4 * 2);                  // topk ids + weights
    add(MC * 4);                          // shared gate logit
    add(MC * 8 * 1024 * 2);               // pair_gu
    add(MC * 8 * 512 * 2);                // pair_inter
    add(MC * 8 * 2048 * 2);               // pair_down
    add(MC * 8 * sizeof(MoEExpertTask));
    add(MC * 8 * 4 * 3);                  // sorted toks/pairs/wts
    add(64);                              // num_tasks
    add((size_t)c.vocab_size * 4);        // logits
    add(116 * 4 * 2 + 64);                // argmax scratch

    // Add 32 MiB alignment safety cushion (2 MiB slab granularity)
    return align_up(tot + 32ULL * 1024 * 1024, 2ULL * 1024 * 1024);
}

} // namespace

void Qwen4Runner::load(const std::string& model_dir, const RunnerOptions& opts) {
    release();
    opts_ = opts;
    cfg_ = Qwen4Config{};
    active_layers_ = (opts.max_layers > 0 && opts.max_layers < cfg_.num_hidden_layers)
                         ? opts.max_layers
                         : cfg_.num_hidden_layers;

    // Create sub-config with active_layers_ so subset parity tests don't reserve 20 GiB
    Qwen4Config alloc_cfg = cfg_;
    alloc_cfg.num_hidden_layers = active_layers_;

    size_t slab_bytes = estimate_runtime_vram_bytes(cfg_, opts_);
    if (opts_.verbose) {
        std::printf("[runner] Initializing single static cuMemMap VRAM slab: %.2f MiB (layers=%d, max_seq=%d, lm_head=%s)\n",
                    slab_bytes / 1048576.0, active_layers_, opts_.max_seq_len,
                    opts_.fp8_lm_head ? "FP8" : "BF16");
        std::fflush(stdout);
    }

    slab_.init(slab_bytes, 0);
    CHECK_CUDA(cudaStreamCreate(&stream_));
    CHECK_CUDA(cudaHostAlloc(&h_argmax_pinned_, sizeof(int32_t), cudaHostAllocDefault));

    // 1. Allocate all device weights from static slab
    weights_.allocate_from_slab(slab_, alloc_cfg, opts_.fp8_lm_head);
    const size_t weights_used = slab_.used_bytes();

    // 2. Allocate persistent sequence states contiguously (so reset() is ONE cudaMemsetAsync!)
    state_region_offset_ = align_up(slab_.used_bytes(), L4_ALIGN);
    gdn_recurrent_states_.clear();
    gdn_conv_states_.clear();
    qsa_k_caches_.clear();
    qsa_v_caches_.clear();
    qsa_idx_k_caches_.clear();
    qsa_idx_k_tails_.clear();

    for (int l = 0; l < active_layers_; ++l) {
        if (cfg_.is_full_attn(l)) {
            qsa_k_caches_.push_back(slab_.alloc<__nv_bfloat16>((size_t)opts_.max_seq_len * 2 * 256));
            qsa_v_caches_.push_back(slab_.alloc<__nv_bfloat16>((size_t)opts_.max_seq_len * 2 * 256));
            qsa_idx_k_caches_.push_back(slab_.alloc<__nv_bfloat16>((size_t)(opts_.max_seq_len / 4) * 128));
            qsa_idx_k_tails_.push_back(slab_.alloc<__nv_bfloat16>(4 * 128));
        } else {
            gdn_recurrent_states_.push_back(slab_.alloc<float>((size_t)32 * 128 * 128));
            gdn_conv_states_.push_back(slab_.alloc<__nv_bfloat16>((size_t)3 * 8192));
        }
    }
    ple_conv_state_ = slab_.alloc<__nv_bfloat16>((size_t)9 * 8192);
    state_region_bytes_ = slab_.used_bytes() - state_region_offset_;

    // 3. Allocate static activation scratchpad
    const size_t MC = (size_t)opts_.max_prefill_chunk;
    s_embed_         = slab_.alloc<__nv_bfloat16>(MC * 2048);
    s_ple_emb_       = slab_.alloc<__nv_bfloat16>(MC * 2048);
    s_hyper_         = slab_.alloc<__nv_bfloat16>(MC * 8192);
    s_mixed_         = slab_.alloc<__nv_bfloat16>(MC * 2048);
    s_block_out_     = slab_.alloc<__nv_bfloat16>(MC * 2048);
    s_inject_w_      = slab_.alloc<float>(MC * 4);
    s_bank0_         = slab_.alloc<__nv_bfloat16>(MC * 8192);
    s_bank1_         = slab_.alloc<__nv_bfloat16>(MC * 8192);
    s_bank2_         = slab_.alloc<__nv_bfloat16>(MC * 8192);
    s_bank3_         = slab_.alloc<__nv_bfloat16>(MC * 8192);
    s_gdn_a_         = slab_.alloc<float>(MC * 32);
    s_gdn_b_         = slab_.alloc<float>(MC * 32);
    s_idx_scores_    = slab_.alloc<float>(MC * (opts_.max_seq_len / 4));
    s_sel_groups_    = slab_.alloc<int32_t>(MC * 512);
    s_router_logits_ = slab_.alloc<float>(MC * 256);
    s_topk_ids_      = slab_.alloc<int32_t>(MC * 8);
    s_topk_weights_  = slab_.alloc<float>(MC * 8);
    s_shared_gate_   = slab_.alloc<float>(MC);
    s_pair_gu_       = slab_.alloc<__nv_bfloat16>(MC * 8 * 1024);
    s_pair_inter_    = slab_.alloc<__nv_bfloat16>(MC * 8 * 512);
    s_pair_down_     = slab_.alloc<__nv_bfloat16>(MC * 8 * 2048);
    s_moe_tasks_     = slab_.alloc<MoEExpertTask>(MC * 8);
    s_sorted_toks_   = slab_.alloc<int32_t>(MC * 8);
    s_sorted_pairs_  = slab_.alloc<int32_t>(MC * 8);
    s_sorted_wts_    = slab_.alloc<float>(MC * 8);
    s_num_tasks_     = slab_.alloc<int32_t>(1);
    s_logits_        = slab_.alloc<float>(cfg_.vocab_size);
    s_argmax_vals_   = slab_.alloc<float>(L4_SM_COUNT * 2);
    s_argmax_ids_    = slab_.alloc<int32_t>(L4_SM_COUNT * 2);
    s_argmax_out_    = slab_.alloc<int32_t>(1);

    if (opts_.verbose) {
        size_t free_b = 0, tot_b = 0;
        CHECK_CU(cuMemGetInfo(&free_b, &tot_b));
        std::printf("[runner] Slab breakdown: weights=%.2f MiB | states=%.2f MiB | scratch=%.2f MiB | total=%.2f MiB | L4 free=%.2f / %.2f MiB\n",
                    weights_used / 1048576.0,
                    state_region_bytes_ / 1048576.0,
                    (slab_.used_bytes() - weights_used - state_region_bytes_) / 1048576.0,
                    slab_.used_bytes() / 1048576.0,
                    free_b / 1048576.0, tot_b / 1048576.0);
        std::fflush(stdout);
    }

    // 4. Stream safetensors shards into VRAM slab + Host RAM lookup tables
    load_qwen4_safetensors(model_dir, weights_, active_layers_, opts_.skip_engram, opts_.verbose);

    // 5. Initialize host table engine (builds 256-entry FP8->BF16 LUT + pinned staging)
    host_tables_.init(&weights_.host, cfg_, opts_.max_prefill_chunk);

    init_nvfp4_moe_kernel_attrs();
    reset();
}

void Qwen4Runner::release() {
    host_tables_.release();
    if (h_argmax_pinned_) {
        CHECK_CUDA(cudaFreeHost(h_argmax_pinned_));
        h_argmax_pinned_ = nullptr;
    }
    if (stream_) {
        CHECK_CUDA(cudaStreamDestroy(stream_));
        stream_ = nullptr;
    }
    slab_.release();
}

void Qwen4Runner::reset() {
    pos_ = 0;
    host_tables_.reset_sequence();
    if (state_region_bytes_ > 0) {
        uint8_t* ptr = static_cast<uint8_t*>(slab_.base_ptr()) + state_region_offset_;
        slab_.zero_range(ptr, state_region_bytes_, stream_);
        CHECK_CUDA(cudaStreamSynchronize(stream_));
    }
}

void Qwen4Runner::forward_chunk(
    const int64_t* tokens,
    int M,
    bool compute_logits,
    int dump_layer,
    std::vector<float>* dump_out)
{
    if (pos_ + M > opts_.max_seq_len) {
        std::fprintf(stderr, "[runner] Sequence length %d exceeds max_seq_len=%d\n", pos_ + M, opts_.max_seq_len);
        std::exit(1);
    }

    // 1. Gather embed_tokens [M, 2048] + Layer 1 PLE ngram embeddings [M, 2048] on host & DMA async
    bool want_ple = (!opts_.skip_engram && active_layers_ > cfg_.ple_layer_idx);
    host_tables_.gather_and_upload(tokens, M, s_embed_, want_ple ? s_ple_emb_ : nullptr, stream_);

    // 2. Expand single stream [M, 2048] -> 4-stream hyper-connection state [M, 8192]
    launch_expand_4stream(s_embed_, s_hyper_, M, cfg_.hidden_size, cfg_.hc_count, stream_);

    int lin_idx = 0;
    int full_idx = 0;

    for (int l = 0; l < active_layers_; ++l) {
        const auto& lw = weights_.layers[l];

        // Optional Layer 1 PLE / Engram injection into 4-stream hyper state
        if (lw.has_ple && !opts_.skip_engram) {
            // Scratch mapping:
            //   s_bank0_ = key [M, 8192], s_bank1_ = query [M, 8192],
            //   s_bank2_ = gv  [M, 8192], s_bank3_ = gv_norm [M, 8192], s_mixed_ = val [M, 2048]
            launch_ple_layer(
                s_hyper_, s_ple_emb_, lw.ple, ple_conv_state_,
                s_bank0_, s_bank1_, s_mixed_, s_bank2_, s_bank3_,
                M, cfg_.hidden_size, cfg_.hc_count, cfg_.rms_norm_eps, stream_);
        }

        // --- Attention Sub-block ---
        // mHC pre-mix: s_bank0_ = normed [M, 8192], s_bank1_ = up [M, 8192], s_bank2_ = down [M, 256]
        launch_hc_mix(
            s_hyper_, lw.attn_hc, s_mixed_, s_inject_w_,
            s_bank0_, s_bank2_, s_bank1_,
            M, cfg_.hidden_size, cfg_.hc_count, cfg_.hc_lowrank, cfg_.rms_norm_eps, stream_);

        if (lw.is_full_attn) {
            // QSA full attention + block-4 indexer
            // Scratch mapping:
            //   s_bank0_ = qproj [M, 8192]
            //   s_bank1_ = q [M, 4096] (first half) + gate [M, 4096] (second half)
            //   s_bank2_ = idx_qk [M, 640] + idx_q [M, 512] + idx_k_raw [M, 128]
            __nv_bfloat16* sc_q    = s_bank1_;
            __nv_bfloat16* sc_gate = s_bank1_ + (size_t)M * 4096;
            __nv_bfloat16* sc_iqk  = s_bank2_;
            __nv_bfloat16* sc_iq   = s_bank2_ + (size_t)M * 640;
            __nv_bfloat16* sc_ik   = sc_iq + (size_t)M * 512;

            launch_qsa_layer(
                s_mixed_, lw.qsa,
                qsa_k_caches_[full_idx], qsa_v_caches_[full_idx],
                qsa_idx_k_tails_[full_idx], qsa_idx_k_caches_[full_idx],
                s_block_out_,
                s_bank0_, sc_q, sc_gate, sc_iqk, sc_iq, sc_ik,
                s_idx_scores_, s_sel_groups_,
                M, pos_, opts_.max_seq_len,
                cfg_.indexer_budget / cfg_.indexer_compress_ratio,
                cfg_.rotary_dim(), cfg_.rope_theta, cfg_.rms_norm_eps, stream_);
            ++full_idx;
        } else {
            // Gated DeltaNet linear attention
            // Scratch mapping:
            //   s_bank0_ = qkv [M, 8192]
            //   s_bank1_ = z [M, 4096] + core [M, 4096]
            __nv_bfloat16* sc_z    = s_bank1_;
            __nv_bfloat16* sc_core = s_bank1_ + (size_t)M * 4096;

            launch_gdn_layer(
                s_mixed_, lw.gdn,
                gdn_conv_states_[lin_idx], gdn_recurrent_states_[lin_idx],
                s_block_out_,
                s_bank0_, sc_z, sc_core, s_gdn_a_, s_gdn_b_,
                M, cfg_.rms_norm_eps, cfg_.linear_gate_is_sigmoid, stream_);
            ++lin_idx;
        }

        // mHC residual injection
        launch_hc_inject(s_hyper_, s_block_out_, s_inject_w_, M, cfg_.hidden_size, cfg_.hc_count, stream_);

        // --- Sparse MoE Sub-block ---
        launch_hc_mix(
            s_hyper_, lw.mlp_hc, s_mixed_, s_inject_w_,
            s_bank0_, s_bank2_, s_bank1_,
            M, cfg_.hidden_size, cfg_.hc_count, cfg_.hc_lowrank, cfg_.rms_norm_eps, stream_);

        // Shared scratch inside s_bank0_: shared_out [M, 2048], shared_g [M, 512], shared_u [M, 512]
        __nv_bfloat16* sc_sho = s_bank0_;
        __nv_bfloat16* sc_shg = sc_sho + (size_t)M * 2048;
        __nv_bfloat16* sc_shu = sc_shg + (size_t)M * 512;

        launch_moe_layer(
            s_mixed_, lw.moe, s_block_out_,
            s_router_logits_, s_topk_ids_, s_topk_weights_,
            s_shared_gate_, sc_shg, sc_shu, sc_sho,
            s_pair_gu_, s_pair_inter_, s_pair_down_,
            s_moe_tasks_, s_sorted_toks_, s_sorted_pairs_, s_sorted_wts_, s_num_tasks_,
            M, cfg_.norm_topk_prob, stream_);

        launch_hc_inject(s_hyper_, s_block_out_, s_inject_w_, M, cfg_.hidden_size, cfg_.hc_count, stream_);

        // Optional per-layer hidden state dump for exact layer-by-layer parity checks
        if (dump_layer == l && dump_out != nullptr) {
            CHECK_CUDA(cudaStreamSynchronize(stream_));
            std::vector<__nv_bfloat16> tmp((size_t)M * cfg_.hc_hidden_size());
            CHECK_CUDA(cudaMemcpy(tmp.data(), s_hyper_, tmp.size() * 2, cudaMemcpyDeviceToHost));
            dump_out->resize(tmp.size());
            for (size_t i = 0; i < tmp.size(); ++i) {
                uint16_t u; std::memcpy(&u, &tmp[i], 2);
                (*dump_out)[i] = bf16_bits_to_f32(u);
            }
        }
    }

    pos_ += M;

    // 3. Final hyper_connection_mixer + lm_head (only when all 40 layers ran and logits requested)
    if (compute_logits && active_layers_ == cfg_.num_hidden_layers) {
        // Only need final mixer on the last token [1, 8192] -> [1, 2048] (or all M if dumping layer 40)
        int mix_M = (dump_layer == cfg_.num_hidden_layers && dump_out != nullptr) ? M : 1;
        const __nv_bfloat16* mix_src = s_hyper_ + (size_t)(M - mix_M) * cfg_.hc_hidden_size();

        launch_hc_mix(
            mix_src, weights_.final_hc_mixer, s_mixed_, nullptr,
            s_bank0_, s_bank2_, s_bank1_,
            mix_M, cfg_.hidden_size, cfg_.hc_count, cfg_.hc_lowrank, cfg_.rms_norm_eps, stream_);

        if (dump_layer == cfg_.num_hidden_layers && dump_out != nullptr) {
            CHECK_CUDA(cudaStreamSynchronize(stream_));
            std::vector<__nv_bfloat16> tmp((size_t)mix_M * cfg_.hidden_size);
            CHECK_CUDA(cudaMemcpy(tmp.data(), s_mixed_, tmp.size() * 2, cudaMemcpyDeviceToHost));
            dump_out->resize(tmp.size());
            for (size_t i = 0; i < tmp.size(); ++i) {
                uint16_t u; std::memcpy(&u, &tmp[i], 2);
                (*dump_out)[i] = bf16_bits_to_f32(u);
            }
        }

        const __nv_bfloat16* last_h = s_mixed_ + (size_t)(mix_M - 1) * cfg_.hidden_size;
        if (weights_.lm_head_is_fp8) {
            launch_lm_head_fp8(last_h, weights_.lm_head_fp8_w, weights_.lm_head_fp8_scale,
                               s_logits_, cfg_.vocab_size, cfg_.hidden_size, stream_);
        } else {
            launch_lm_head_bf16(last_h, weights_.lm_head_bf16_w,
                                s_logits_, cfg_.vocab_size, cfg_.hidden_size, stream_);
        }
        launch_argmax_f32(s_logits_, s_argmax_vals_, s_argmax_ids_, s_argmax_out_, cfg_.vocab_size, stream_);
        CHECK_CUDA(cudaMemcpyAsync(h_argmax_pinned_, s_argmax_out_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    }
}

int32_t Qwen4Runner::forward_tokens(
    const int64_t* tokens,
    int num_tokens,
    bool compute_logits,
    int dump_layer,
    std::vector<float>* dump_out)
{
    int done = 0;
    while (done < num_tokens) {
        int chunk = std::min(opts_.max_prefill_chunk, num_tokens - done);
        bool is_last = (done + chunk == num_tokens);
        forward_chunk(tokens + done, chunk, compute_logits && is_last,
                      is_last ? dump_layer : -1, is_last ? dump_out : nullptr);
        done += chunk;
    }
    CHECK_CUDA(cudaStreamSynchronize(stream_));
    return (compute_logits && active_layers_ == cfg_.num_hidden_layers) ? *h_argmax_pinned_ : -1;
}

void Qwen4Runner::copy_logits(std::vector<float>& out_logits) const {
    out_logits.resize(cfg_.vocab_size);
    CHECK_CUDA(cudaMemcpy(out_logits.data(), s_logits_, (size_t)cfg_.vocab_size * sizeof(float), cudaMemcpyDeviceToHost));
}

std::vector<int64_t> Qwen4Runner::generate_greedy(
    const std::vector<int64_t>& prompt_ids,
    int max_new_tokens,
    StepTiming* timing,
    bool stop_on_eos,
    int dump_layer,
    std::vector<float>* dump_out)
{
    reset();
    std::vector<int64_t> generated;
    if (prompt_ids.empty()) return generated;

    auto tp0 = std::chrono::steady_clock::now();
    int32_t next_tok = forward_tokens(prompt_ids.data(), (int)prompt_ids.size(), true, dump_layer, dump_out);
    auto tp1 = std::chrono::steady_clock::now();

    double prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
    if (max_new_tokens <= 0 || next_tok < 0) {
        if (timing) {
            timing->prefill_ms = prefill_ms;
            timing->prefill_tokens = (int)prompt_ids.size();
        }
        return generated;
    }

    generated.push_back((int64_t)next_tok);

    auto td0 = std::chrono::steady_clock::now();
    for (int step = 1; step < max_new_tokens; ++step) {
        if (stop_on_eos && next_tok == cfg_.eos_token_id) break;
        int64_t t_id = (int64_t)next_tok;
        next_tok = forward_tokens(&t_id, 1, true, -1, nullptr);
        generated.push_back((int64_t)next_tok);
    }
    auto td1 = std::chrono::steady_clock::now();

    if (timing) {
        timing->prefill_ms = prefill_ms;
        timing->prefill_tokens = (int)prompt_ids.size();
        timing->decode_ms_total = std::chrono::duration<double, std::milli>(td1 - td0).count();
        timing->decode_tokens = std::max(0, (int)generated.size() - 1);
        size_t fb = 0, tb = 0;
        CHECK_CU(cuMemGetInfo(&fb, &tb));
        timing->vram_free_mib = fb / (1024 * 1024);
        timing->vram_used_mib = (tb - fb) / (1024 * 1024);
    }
    return generated;
}

} // namespace l4
