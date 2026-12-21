// csrc/runtime/qwen4_runner.cu
// Bare-metal 40-layer Qwen4-35B-A3B forward pass, CUDA Graph M=1 decode, NVFP4 QSA KV,
// and DFlash2 block-diffusion speculative decoding on Google Colab NVIDIA L4 (sm_89).
#include "qwen4_runner.hpp"

#include "../core/safetensors_loader.hpp"
#include "../kernels/dflash2_drafter.cuh"
#include "../kernels/gdn_linear_attn.cuh"
#include "../kernels/lm_head.cuh"
#include "../kernels/mhc.cuh"
#include "../kernels/nvfp4_moe.cuh"
#include "../kernels/ple_engram.cuh"
#include "../kernels/qsa_sparse_attn.cuh"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

namespace l4 {

namespace {

__global__ void inc_pos_kernel(int32_t* d_pos, int delta) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *d_pos += delta;
}

__global__ void copy_aux_slice_kernel(
    const __nv_bfloat16* __restrict__ src, // [M, 2048]
    __nv_bfloat16* __restrict__ dst,       // [M, 10240]
    int M, int slot_idx, int H, int num_slots)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * H) return;
    int m = idx / H;
    int c = idx % H;
    dst[((size_t)m * num_slots + slot_idx) * H + c] = src[idx];
}

__global__ void copy_aux_hc_mean_kernel(
    const __nv_bfloat16* __restrict__ hyper, // [M, 4 * 2048]
    __nv_bfloat16* __restrict__ dst,         // [M, 10240]
    int M, int slot_idx, int H, int hc_count, int num_slots)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * H) return;
    int m = idx / H;
    int d = idx % H;
    float sum = 0.0f;
    for (int c = 0; c < hc_count; ++c) {
        sum += __bfloat162float(hyper[((size_t)m * hc_count + c) * H + d]);
    }
    dst[((size_t)m * num_slots + slot_idx) * H + d] = __float2bfloat16(sum / (float)hc_count);
}

size_t estimate_runtime_vram_bytes(
    const Qwen4Config& c, const DFlash2Config& dc, const RunnerOptions& opts,
    bool qsa_paged, int qsa_hot_groups)
{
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

    Qwen4Config sub = c;
    sub.num_hidden_layers = L;
    tot += Qwen4Weights::estimate_weight_vram_bytes(sub, opts.fp8_lm_head, opts.fp8_mhc);

    const bool use_df = !opts.dflash2_dir.empty();
    if (use_df) {
        tot += DFlash2Weights::estimate_vram_bytes(dc, opts.dflash2_fp8);
    }

    // Sequence states
    add((size_t)n_lin * 32 * 128 * 128 * sizeof(float));
    add((size_t)n_lin * 3 * 8192 * 2);
    add((size_t)9 * 8192 * 2);
    if (qsa_paged) {
        add((size_t)n_full * (size_t)qsa_hot_groups * sizeof(NVFP4KVGroup));
    } else if (opts.nvfp4_kv) {
        add((size_t)n_full * 2 * (size_t)opts.max_seq_len * 2 * 128);
        add((size_t)n_full * 2 * (size_t)opts.max_seq_len * 2 * 16);
    } else {
        add((size_t)n_full * 2 * (size_t)opts.max_seq_len * 2 * 256 * 2);
    }
    const size_t max_groups = (size_t)(opts.max_seq_len / 4);
    if (opts.fp8_idx_k) {
        add((size_t)n_full * max_groups * 128);
        add((size_t)n_full * max_groups * sizeof(float));
    } else {
        add((size_t)n_full * max_groups * 128 * 2);
    }
    add((size_t)n_full * 4 * 128 * 2);
    if (use_df) {
        add((size_t)dc.num_hidden_layers * 2 * dc.sliding_window * 2 * dc.head_dim * 2);
    }

    // Scratchpad
    const size_t MC = (size_t)opts.max_prefill_chunk;
    add(64); // d_pos_
    add(MC * 2048 * 2 * 4 + MC * 8192 * 2 + MC * 4 * 4);
    add(4 * MC * 8192 * 2);
    add(MC * 512 * 4); // qsa_k_tmp + qsa_v_tmp
    add((size_t)QSA_MAX_SPLIT_M * 16 * QSA_DECODE_SPLITS * (2 + 256) * 4);
    add(MC * 32 * 4 * 2);
    add(std::min<size_t>(MC, QSA_IDX_SCORE_TILE) * max_groups * 4); // Tiled <=16 MiB even at 1M!
    add(MC * 512 * 4);
    if (qsa_paged) {
        add((size_t)4096 * sizeof(NVFP4KVGroup)); // Shared 9.0 MiB cold staging window
        add((size_t)8 * 512 * sizeof(int32_t));   // Mapped group table
    }
    add(MC * 256 * 4 + MC * 8 * 4 * 2 + MC * 4);
    add(MC * 8 * (1024 + 512 + 2048) * 2);
    add(MC * 8 * sizeof(MoEExpertTask) + MC * 8 * 4 * 3 + 64);
    add(sizeof(MoESpecDeviceCfg) + 64 * sizeof(float) + 3 * sizeof(unsigned long long) + 64); // MoE-Spec cfg/mask/stats

    const size_t lrows = use_df ? 8 : 1;
    add(lrows * c.vocab_size * 4);
    add(lrows * L4_SM_COUNT * 2 * 8 + lrows * 4 + 64);
    add(lrows * 64 * 8 + lrows * 32 * 64 * 8); // GPU top-K (K<=64) sampling scratch
    add(MC * 10240 + MC * 80 * 4 + 8 * MC * 512 * 4); // pre-quantized FP8 TC (up to K=10240) + Split-K scratch

    if (use_df) {
        add(MC * dc.num_target_layers * 2048 * 2); // aux_hidden
        add((size_t)30 * 8 * 8192 * 2 * 2);        // gdn pre + post
        add((size_t)30 * 8 * 32 * 4 * 2);          // gdn a + b
        add((size_t)8 * 8192 * 2);                 // ple gn
        add((size_t)10 * 8 * 128 * 2);             // idx raw
        add((size_t)8 * 2048 * 2 * 5);             // final_mixed_8 + df_embed/x/xc/q
        add((size_t)8 * 2560 * 2);                 // df_qkv (packed QKV)
        add((size_t)8 * 512 * 2);                  // df_coeff
        add(MC * 256 * 2 * 2);                     // df_k, df_v
        add((size_t)8 * 6144 * 2 * 2);             // df_g, df_u
        add((size_t)8 * 12288 * 2);                // df_gu (packed gate_up)
        add((size_t)7 * 2048 * 2 + 7 * 256 * 4 + 7 * 16 * 8 + 7 * 32 * 16 * 8);
        add(8192); // device pointer tables
        if (opts.dflash2_shortlist) {
            const size_t sv = (size_t)opts.dflash2_shortlist_size;
            if (opts.dflash2_shortlist_nvfp4) {
                add(sv * sizeof(NVFP4ShortlistRow));
            } else {
                add(sv * c.hidden_size);
            }
            add(sv * 4);
            add(sv * 4);
            add(sv * 4 * 2); // dynamic shortlist update staging (slots + toks)
        }
    }

    return align_up(tot + 32ULL * 1024 * 1024, 2ULL * 1024 * 1024);
}

} // namespace

void Qwen4Runner::load(const std::string& model_dir, const RunnerOptions& opts) {
    release();
    opts_ = opts;
    cfg_ = Qwen4Config{};
    df_cfg_ = DFlash2Config{};
    dflash2_loaded_ = !opts_.dflash2_dir.empty();
    dflash2_enabled_ = dflash2_loaded_;
    active_layers_ = (opts_.max_layers > 0 && opts_.max_layers < cfg_.num_hidden_layers)
                         ? opts_.max_layers
                         : cfg_.num_hidden_layers;

    if (dflash2_enabled_ && !opts_.fp8_lm_head) {
        std::fprintf(stderr, "[runner] DFlash2 requires FP8 lm_head for batched M=8 verify; forcing fp8_lm_head=true\n");
        opts_.fp8_lm_head = true;
    }
    const int min_chunk = dflash2_enabled_ ? 8 : 1;
    if (opts_.max_prefill_chunk < min_chunk) {
        std::fprintf(stderr, "[runner] Clamping max_prefill_chunk from %d to %d\n",
                     opts_.max_prefill_chunk, min_chunk);
        opts_.max_prefill_chunk = min_chunk;
    }
    if (opts_.dflash2_shortlist) {
        if (opts_.dflash2_shortlist_nvfp4) {
            if (opts_.dflash2_shortlist_size == 16384) {
                opts_.dflash2_shortlist_size = 28672; // Default NVFP4 persisting L2 budget (31.50 MiB <= 33 MiB)
            }
            opts_.dflash2_shortlist_size = std::max(16, std::min(opts_.dflash2_shortlist_size, std::min(28672, cfg_.vocab_size)) & ~15);
        } else {
            opts_.dflash2_shortlist_size = std::max(1, std::min(opts_.dflash2_shortlist_size, cfg_.vocab_size));
        }
    }
    t_draft_ema_shortlist_ = 2.6f;
    t_draft_ema_full_ = 5.0f;
    t_ver_ema_[0] = 19.9f; t_ver_ema_[1] = 23.4f; t_ver_ema_[2] = 29.5f;

    // Ensure max_seq_len is a multiple of 4 (QSA group size)
    opts_.max_seq_len = std::max(16, (opts_.max_seq_len + 3) & ~3);
    const int total_groups = opts_.max_seq_len / 4;
    const int min_hot_groups = std::max(512, cfg_.indexer_budget / cfg_.indexer_compress_ratio);

    // Initialize CUDA context cleanly to query actual free VRAM for auto Two-Tier sizing
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CUDA(cudaFree(0));
    size_t avail_free = 0, avail_tot = 0;
    CHECK_CU(cuMemGetInfo(&avail_free, &avail_tot));
    const size_t vram_margin = 512ULL * 1024 * 1024;
    const size_t vram_budget = (avail_free > vram_margin) ? (avail_free - vram_margin) : avail_free;

    qsa_paged_active_ = false;
    qsa_hot_groups_ = 0;
    if (opts_.kv_vram_tokens > 0 && opts_.kv_vram_tokens < opts_.max_seq_len) {
        opts_.nvfp4_kv = true;
        qsa_paged_active_ = true;
        qsa_hot_groups_ = std::min(total_groups, std::max(min_hot_groups, opts_.kv_vram_tokens / 4));
    } else {
        size_t flat_bytes = estimate_runtime_vram_bytes(cfg_, df_cfg_, opts_, false, 0);
        if (flat_bytes > vram_budget) {
            if (!opts_.nvfp4_kv) {
                opts_.nvfp4_kv = true;
                opts_.fp8_idx_k = true;
                flat_bytes = estimate_runtime_vram_bytes(cfg_, df_cfg_, opts_, false, 0);
            }
            if (flat_bytes > vram_budget) {
                // Auto-enable Two-Tier Paged NVFP4 KV (Tier-1 VRAM hot ring + Tier-2 HugePage Host RAM)!
                qsa_paged_active_ = true;
                opts_.fp8_idx_k = true;
                size_t base_no_kv = estimate_runtime_vram_bytes(cfg_, df_cfg_, opts_, true, 0);
                int n_full = 0;
                for (int l = 0; l < active_layers_; ++l) if (cfg_.is_full_attn(l)) ++n_full;
                size_t bytes_per_grp = (size_t)std::max(1, n_full) * sizeof(NVFP4KVGroup);
                size_t spare = (vram_budget > base_no_kv + 64ULL * 1024 * 1024)
                                   ? (vram_budget - base_no_kv - 64ULL * 1024 * 1024)
                                   : 0;
                int fit_grps = (int)(spare / bytes_per_grp);
                fit_grps = (fit_grps / 1024) * 1024;
                qsa_hot_groups_ = std::min(total_groups, std::max(min_hot_groups, fit_grps));
            }
        }
    }

    Qwen4Config alloc_cfg = cfg_;
    alloc_cfg.num_hidden_layers = active_layers_;

    size_t slab_bytes = estimate_runtime_vram_bytes(cfg_, df_cfg_, opts_, qsa_paged_active_, qsa_hot_groups_);
    if (opts_.verbose) {
        if (qsa_paged_active_) {
            std::printf("[runner] Static cuMemMap VRAM slab: %.2f MiB (L=%d, seq=%d, lm=%s, mhc=%s, kv=NVFP4-2TIER[hot=%d tok + host=%.2f GiB], idx=%s, df2=%s)\n",
                        slab_bytes / 1048576.0, active_layers_, opts_.max_seq_len,
                        opts_.fp8_lm_head ? "FP8" : "BF16",
                        opts_.fp8_mhc ? "FP8" : "BF16",
                        qsa_hot_groups_ * 4,
                        (double)total_groups * sizeof(NVFP4KVGroup) * 10.0 / (1024.0 * 1024.0 * 1024.0),
                        opts_.fp8_idx_k ? "FP8" : "BF16",
                        dflash2_enabled_ ? (opts_.dflash2_fp8 ? "FP8" : "BF16") : "off");
        } else {
            std::printf("[runner] Static cuMemMap VRAM slab: %.2f MiB (L=%d, seq=%d, lm=%s, mhc=%s, kv=%s, idx=%s, fp8tc=%d, df2=%s)\n",
                        slab_bytes / 1048576.0, active_layers_, opts_.max_seq_len,
                        opts_.fp8_lm_head ? "FP8" : "BF16",
                        opts_.fp8_mhc ? "FP8" : "BF16",
                        opts_.nvfp4_kv ? "NVFP4" : "BF16",
                        opts_.fp8_idx_k ? "FP8" : "BF16",
                        opts_.fp8_tc_prefill ? 1 : 0,
                        dflash2_enabled_ ? (opts_.dflash2_fp8 ? "FP8" : "BF16") : "off");
        }
        std::fflush(stdout);
    }

    slab_.init(slab_bytes, 0);
    CHECK_CUDA(cudaStreamCreate(&stream_));
    CHECK_CUDA(cudaStreamCreateWithFlags(&commit_stream_, cudaStreamNonBlocking));
    CHECK_CUDA(cudaStreamCreateWithFlags(&side_stream_, cudaStreamNonBlocking));
    CHECK_CUDA(cudaEventCreate(&ev_commit0_));
    CHECK_CUDA(cudaEventCreate(&ev_commit1_));
    CHECK_CUDA(cudaEventCreateWithFlags(&ev_commit_done_, cudaEventDisableTiming));
    CHECK_CUDA(cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming));
    CHECK_CUDA(cudaEventCreateWithFlags(&ev_join_, cudaEventDisableTiming));

    logits_rows_ = dflash2_enabled_ ? 8 : 1;
    CHECK_CUDA(cudaHostAlloc(&h_argmax_pinned_, logits_rows_ * sizeof(int32_t), cudaHostAllocDefault));
    CHECK_CUDA(cudaHostAlloc(&h_samp_ids_,  logits_rows_ * 64 * sizeof(int32_t), cudaHostAllocDefault));
    CHECK_CUDA(cudaHostAlloc(&h_samp_vals_, logits_rows_ * 64 * sizeof(float),   cudaHostAllocDefault));

    // 1. Weights
    weights_.allocate_from_slab(slab_, alloc_cfg, opts_.fp8_lm_head, opts_.fp8_mhc);
    if (dflash2_enabled_) {
        dflash2_.allocate_from_slab(slab_, df_cfg_, opts_.dflash2_fp8);
    }
    const size_t weights_used = slab_.used_bytes();

    // 2. Contiguous persistent sequence states
    state_region_offset_ = align_up(slab_.used_bytes(), L4_ALIGN);
    gdn_recurrent_states_.clear();
    gdn_conv_states_.clear();
    qsa_k_caches_.clear();
    qsa_k_scales_.clear();
    qsa_v_caches_.clear();
    qsa_v_scales_.clear();
    qsa_hot_rings_.clear();
    qsa_host_kv_.clear();
    qsa_idx_k_caches_.clear();
    qsa_idx_k_scales_.clear();
    qsa_idx_k_tails_.clear();
    df_k_rings_.clear();
    df_v_rings_.clear();

    for (int l = 0; l < active_layers_; ++l) {
        if (cfg_.is_full_attn(l)) {
            if (qsa_paged_active_) {
                qsa_hot_rings_.push_back(slab_.alloc<NVFP4KVGroup>((size_t)qsa_hot_groups_));
                qsa_host_kv_.emplace_back();
                qsa_host_kv_.back().resize((size_t)total_groups); // MADV_HUGEPAGE zero-prefill!
                qsa_k_caches_.push_back(nullptr);
                qsa_k_scales_.push_back(nullptr);
                qsa_v_caches_.push_back(nullptr);
                qsa_v_scales_.push_back(nullptr);
            } else if (opts_.nvfp4_kv) {
                qsa_k_caches_.push_back(slab_.alloc<uint8_t>((size_t)opts_.max_seq_len * 2 * 128));
                qsa_k_scales_.push_back(slab_.alloc<uint8_t>((size_t)opts_.max_seq_len * 2 * 16));
                qsa_v_caches_.push_back(slab_.alloc<uint8_t>((size_t)opts_.max_seq_len * 2 * 128));
                qsa_v_scales_.push_back(slab_.alloc<uint8_t>((size_t)opts_.max_seq_len * 2 * 16));
            } else {
                qsa_k_caches_.push_back(slab_.alloc<__nv_bfloat16>((size_t)opts_.max_seq_len * 2 * 256));
                qsa_k_scales_.push_back(nullptr);
                qsa_v_caches_.push_back(slab_.alloc<__nv_bfloat16>((size_t)opts_.max_seq_len * 2 * 256));
                qsa_v_scales_.push_back(nullptr);
            }
            if (opts_.fp8_idx_k) {
                qsa_idx_k_caches_.push_back(slab_.alloc<uint8_t>((size_t)total_groups * 128));
                qsa_idx_k_scales_.push_back(slab_.alloc<float>((size_t)total_groups));
            } else {
                qsa_idx_k_caches_.push_back(slab_.alloc<__nv_bfloat16>((size_t)total_groups * 128));
                qsa_idx_k_scales_.push_back(nullptr);
            }
            qsa_idx_k_tails_.push_back(slab_.alloc<__nv_bfloat16>(4 * 128));
        } else {
            gdn_recurrent_states_.push_back(slab_.alloc<float>((size_t)32 * 128 * 128));
            gdn_conv_states_.push_back(slab_.alloc<__nv_bfloat16>((size_t)3 * 8192));
        }
    }
    ple_conv_state_ = slab_.alloc<__nv_bfloat16>((size_t)9 * 8192);
    if (dflash2_enabled_) {
        for (int l = 0; l < df_cfg_.num_hidden_layers; ++l) {
            df_k_rings_.push_back(slab_.alloc<__nv_bfloat16>((size_t)df_cfg_.sliding_window * 2 * df_cfg_.head_dim));
            df_v_rings_.push_back(slab_.alloc<__nv_bfloat16>((size_t)df_cfg_.sliding_window * 2 * df_cfg_.head_dim));
        }
    }
    state_region_bytes_ = slab_.used_bytes() - state_region_offset_;

    // 3. Scratchpad
    const size_t MC = (size_t)opts_.max_prefill_chunk;
    d_pos_           = slab_.alloc<int32_t>(1);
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
    s_qsa_k_tmp_     = slab_.alloc<__nv_bfloat16>(MC * 512);
    s_qsa_v_tmp_     = slab_.alloc<__nv_bfloat16>(MC * 512);
    s_qsa_part_m_    = slab_.alloc<float>((size_t)QSA_MAX_SPLIT_M * 16 * QSA_DECODE_SPLITS);
    s_qsa_part_l_    = slab_.alloc<float>((size_t)QSA_MAX_SPLIT_M * 16 * QSA_DECODE_SPLITS);
    s_qsa_part_o_    = slab_.alloc<float>((size_t)QSA_MAX_SPLIT_M * 16 * QSA_DECODE_SPLITS * 256);
    s_gdn_a_         = slab_.alloc<float>(MC * 32);
    s_gdn_b_         = slab_.alloc<float>(MC * 32);
    s_idx_scores_    = slab_.alloc<float>(std::min<size_t>(MC, QSA_IDX_SCORE_TILE) * (size_t)total_groups);
    s_sel_groups_    = slab_.alloc<int32_t>(MC * 512);
    if (qsa_paged_active_) {
        s_cold_stage_dev_ = slab_.alloc<NVFP4KVGroup>(QSA_MAX_COLD_GROUPS);
        s_qsa_map_dev_    = slab_.alloc<int32_t>((size_t)QSA_MAX_SPLIT_M * 512);
        CHECK_CUDA(cudaHostAlloc(&h_cold_stage_pin_, (size_t)QSA_MAX_COLD_GROUPS * sizeof(NVFP4KVGroup), cudaHostAllocDefault));
        CHECK_CUDA(cudaHostAlloc(&h_qsa_sel_pin_,    (size_t)QSA_MAX_SPLIT_M * 512 * sizeof(int32_t), cudaHostAllocDefault));
        CHECK_CUDA(cudaHostAlloc(&h_qsa_map_pin_,    (size_t)QSA_MAX_SPLIT_M * 512 * sizeof(int32_t), cudaHostAllocDefault));
        h_cold_seen_.assign((size_t)total_groups, -1);
        h_cold_list_.resize(QSA_MAX_COLD_GROUPS);
    }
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
    d_moe_spec_cfg_  = slab_.alloc<MoESpecDeviceCfg>(1);
    s_moe_eff_weights_ = slab_.alloc<float>(64);
    d_moe_spec_stats_  = slab_.alloc<unsigned long long>(3);
    s_logits_        = slab_.alloc<float>((size_t)logits_rows_ * cfg_.vocab_size);
    s_argmax_vals_   = slab_.alloc<float>((size_t)logits_rows_ * L4_SM_COUNT * 2);
    s_argmax_ids_    = slab_.alloc<int32_t>((size_t)logits_rows_ * L4_SM_COUNT * 2);
    s_argmax_out_    = slab_.alloc<int32_t>(logits_rows_);
    s_samp_ids_      = slab_.alloc<int32_t>((size_t)logits_rows_ * 64);
    s_samp_vals_     = slab_.alloc<float>((size_t)logits_rows_ * 64);
    s_samp_part_ids_ = slab_.alloc<int32_t>((size_t)logits_rows_ * 32 * 64);
    s_samp_part_vals_= slab_.alloc<float>((size_t)logits_rows_ * 32 * 64);
    s_fp8_xq_        = slab_.alloc<uint8_t>(MC * 10240);
    s_fp8_sx_        = slab_.alloc<float>(MC * 80);
    s_fp8_sk_        = slab_.alloc<float>(8 * MC * 512);

    if (dflash2_enabled_) {
        s_aux_hidden_    = slab_.alloc<__nv_bfloat16>(MC * df_cfg_.num_target_layers * 2048);
        s_ver_gdn_pre_   = slab_.alloc<__nv_bfloat16>((size_t)30 * 8 * 8192);
        s_ver_gdn_post_  = slab_.alloc<__nv_bfloat16>((size_t)30 * 8 * 8192);
        s_ver_gdn_a_     = slab_.alloc<float>((size_t)30 * 8 * 32);
        s_ver_gdn_b_     = slab_.alloc<float>((size_t)30 * 8 * 32);
        s_ver_ple_gn_    = slab_.alloc<__nv_bfloat16>((size_t)8 * 8192);
        s_ver_idx_raw_   = slab_.alloc<__nv_bfloat16>((size_t)10 * 8 * 128);
        s_final_mixed_8_ = slab_.alloc<__nv_bfloat16>((size_t)8 * 2048);
        s_df_embed_      = slab_.alloc<__nv_bfloat16>((size_t)8 * 2048);
        s_df_x_          = slab_.alloc<__nv_bfloat16>((size_t)8 * 2048);
        s_df_xc_         = slab_.alloc<__nv_bfloat16>((size_t)8 * 2048);
        s_df_coeff_      = slab_.alloc<__nv_bfloat16>((size_t)8 * 512);
        s_df_q_          = slab_.alloc<__nv_bfloat16>((size_t)8 * 2048);
        s_df_qkv_        = slab_.alloc<__nv_bfloat16>((size_t)8 * 2560);
        s_df_k_          = slab_.alloc<__nv_bfloat16>(MC * 256);
        s_df_v_          = slab_.alloc<__nv_bfloat16>(MC * 256);
        s_df_g_          = slab_.alloc<__nv_bfloat16>((size_t)8 * 6144);
        s_df_u_          = slab_.alloc<__nv_bfloat16>((size_t)8 * 6144);
        s_df_gu_         = slab_.alloc<__nv_bfloat16>((size_t)8 * 12288);
        s_df_pred_h_     = slab_.alloc<__nv_bfloat16>((size_t)7 * 2048);
        s_df_sel_h_      = slab_.alloc<float>((size_t)7 * 256);
        s_df_cand_ids_   = slab_.alloc<int32_t>((size_t)7 * 16);
        s_df_cand_vals_  = slab_.alloc<float>((size_t)7 * 16);
        s_df_tk_ids_     = slab_.alloc<int32_t>((size_t)7 * 32 * 16);
        s_df_tk_vals_    = slab_.alloc<float>((size_t)7 * 32 * 16);
        CHECK_CUDA(cudaHostAlloc(&h_df_cand_ids_,  7 * 16 * sizeof(int32_t), cudaHostAllocDefault));
        CHECK_CUDA(cudaHostAlloc(&h_df_cand_vals_, 7 * 16 * sizeof(float),   cudaHostAllocDefault));
        CHECK_CUDA(cudaHostAlloc(&h_df_sel_h_,     7 * 256 * sizeof(float),  cudaHostAllocDefault));

        d_gdn_conv_ptrs_  = slab_.alloc<__nv_bfloat16*>(30);
        d_gdn_state_ptrs_ = slab_.alloc<float*>(30);
        d_gdn_A_ptrs_     = slab_.alloc<const float*>(30);
        d_gdn_dt_ptrs_    = slab_.alloc<const float*>(30);
        d_qsa_knorm_ptrs_ = slab_.alloc<const __nv_bfloat16*>(10);
        d_qsa_tail_ptrs_  = slab_.alloc<__nv_bfloat16*>(10);
        d_qsa_cache_ptrs_ = slab_.alloc<void*>(10);
        d_qsa_scale_ptrs_ = opts_.fp8_idx_k ? slab_.alloc<float*>(10) : nullptr;

        if (opts_.dflash2_shortlist) {
            int sv = opts_.dflash2_shortlist_size;
            if (opts_.dflash2_shortlist_nvfp4) {
                d_shortlist_nvfp4_ = slab_.alloc<NVFP4ShortlistRow>((size_t)sv);
                d_shortlist_w_     = nullptr;
            } else {
                d_shortlist_w_     = slab_.alloc<uint8_t>((size_t)sv * cfg_.hidden_size);
                d_shortlist_nvfp4_ = nullptr;
            }
            d_shortlist_s_   = slab_.alloc<float>(sv);
            d_shortlist_map_ = slab_.alloc<int32_t>(sv);
            d_sl_upd_slots_  = slab_.alloc<int32_t>(sv);
            d_sl_upd_toks_   = slab_.alloc<int32_t>(sv);
        }
    }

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

    // 4. Load weights (local mmap OR zero-disk HTTP Range streaming!)
    load_qwen4_safetensors(model_dir, weights_, active_layers_, opts_.skip_engram, opts_.verbose,
                           opts_.http_streams, opts_.hf_token);
    if (dflash2_enabled_) {
        load_dflash2_safetensors(opts_.dflash2_dir, dflash2_, opts_.verbose,
                                 opts_.http_streams, opts_.hf_token);

        // Populate device pointer tables for single-launch batched speculative commit
        std::vector<const float*> h_A, h_dt;
        std::vector<const __nv_bfloat16*> h_kn;
        for (int l = 0; l < active_layers_; ++l) {
            if (cfg_.is_full_attn(l)) h_kn.push_back(weights_.layers[l].qsa.index_k_norm);
            else { h_A.push_back(weights_.layers[l].gdn.A_log); h_dt.push_back(weights_.layers[l].gdn.dt_bias); }
        }
        CHECK_CUDA(cudaMemcpy(d_gdn_conv_ptrs_,  gdn_conv_states_.data(),      gdn_conv_states_.size() * sizeof(void*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_gdn_state_ptrs_, gdn_recurrent_states_.data(), gdn_recurrent_states_.size() * sizeof(void*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_gdn_A_ptrs_,     h_A.data(),                   h_A.size() * sizeof(void*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_gdn_dt_ptrs_,    h_dt.data(),                  h_dt.size() * sizeof(void*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_qsa_knorm_ptrs_, h_kn.data(),                  h_kn.size() * sizeof(void*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_qsa_tail_ptrs_,  qsa_idx_k_tails_.data(),      qsa_idx_k_tails_.size() * sizeof(void*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_qsa_cache_ptrs_, qsa_idx_k_caches_.data(),     qsa_idx_k_caches_.size() * sizeof(void*), cudaMemcpyHostToDevice));
        if (d_qsa_scale_ptrs_) {
            CHECK_CUDA(cudaMemcpy(d_qsa_scale_ptrs_, qsa_idx_k_scales_.data(), qsa_idx_k_scales_.size() * sizeof(void*), cudaMemcpyHostToDevice));
        }

        // Build and L2-pin the 32 MiB Dynamic+Frequency 16K FP8 Vocab Shortlist
        if (opts_.dflash2_shortlist) {
            init_dynamic_shortlist();
        }
    }

    host_tables_.init(&weights_.host, cfg_, opts_.max_prefill_chunk);
    init_nvfp4_moe_kernel_attrs();
    reset();
}

void Qwen4Runner::release() {
    wait_commit_stream();
    if (decode_graph_exec_) { CHECK_CUDA_WARN(cudaGraphExecDestroy(decode_graph_exec_)); decode_graph_exec_ = nullptr; }
    if (decode_graph_)      { CHECK_CUDA_WARN(cudaGraphDestroy(decode_graph_));          decode_graph_ = nullptr; }
    if (draft_graph_exec_)  { CHECK_CUDA_WARN(cudaGraphExecDestroy(draft_graph_exec_));  draft_graph_exec_ = nullptr; }
    if (draft_graph_)       { CHECK_CUDA_WARN(cudaGraphDestroy(draft_graph_));           draft_graph_ = nullptr; }
    for (int i = 0; i < 3; ++i) {
        if (verify_graph_exec_[i]) { CHECK_CUDA_WARN(cudaGraphExecDestroy(verify_graph_exec_[i])); verify_graph_exec_[i] = nullptr; }
        if (verify_graph_[i])      { CHECK_CUDA_WARN(cudaGraphDestroy(verify_graph_[i]));          verify_graph_[i] = nullptr; }
    }
    if (ev_commit0_)        { CHECK_CUDA_WARN(cudaEventDestroy(ev_commit0_));            ev_commit0_ = nullptr; }
    if (ev_commit1_)        { CHECK_CUDA_WARN(cudaEventDestroy(ev_commit1_));            ev_commit1_ = nullptr; }
    if (ev_commit_done_)    { CHECK_CUDA_WARN(cudaEventDestroy(ev_commit_done_));        ev_commit_done_ = nullptr; }
    if (ev_fork_)           { CHECK_CUDA_WARN(cudaEventDestroy(ev_fork_));               ev_fork_ = nullptr; }
    if (ev_join_)           { CHECK_CUDA_WARN(cudaEventDestroy(ev_join_));               ev_join_ = nullptr; }
    if (shortlist_pinned_ && stream_) {
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.num_bytes = 0;
        CHECK_CUDA_WARN(cudaStreamSetAttribute(stream_, cudaStreamAttributeAccessPolicyWindow, &attr));
        CHECK_CUDA_WARN(cudaCtxResetPersistingL2Cache());
        shortlist_pinned_ = false;
    }
    dflash2_loaded_ = false;
    dflash2_enabled_ = false;
    host_tables_.release();
    if (h_argmax_pinned_)  { CHECK_CUDA_WARN(cudaFreeHost(h_argmax_pinned_));  h_argmax_pinned_ = nullptr; }
    if (h_samp_ids_)       { CHECK_CUDA_WARN(cudaFreeHost(h_samp_ids_));       h_samp_ids_ = nullptr; }
    if (h_samp_vals_)      { CHECK_CUDA_WARN(cudaFreeHost(h_samp_vals_));      h_samp_vals_ = nullptr; }
    if (h_df_cand_ids_)    { CHECK_CUDA_WARN(cudaFreeHost(h_df_cand_ids_));    h_df_cand_ids_ = nullptr; }
    if (h_df_cand_vals_)   { CHECK_CUDA_WARN(cudaFreeHost(h_df_cand_vals_));   h_df_cand_vals_ = nullptr; }
    if (h_df_sel_h_)       { CHECK_CUDA_WARN(cudaFreeHost(h_df_sel_h_));       h_df_sel_h_ = nullptr; }
    if (h_cold_stage_pin_) { CHECK_CUDA_WARN(cudaFreeHost(h_cold_stage_pin_)); h_cold_stage_pin_ = nullptr; }
    if (h_qsa_sel_pin_)    { CHECK_CUDA_WARN(cudaFreeHost(h_qsa_sel_pin_));    h_qsa_sel_pin_ = nullptr; }
    if (h_qsa_map_pin_)    { CHECK_CUDA_WARN(cudaFreeHost(h_qsa_map_pin_));    h_qsa_map_pin_ = nullptr; }
    qsa_host_kv_.clear();
    h_cold_seen_.clear();
    h_cold_list_.clear();
    sl_present_.clear();
    sl_slot_tok_.clear();
    committed_tokens_.clear();
    checkpoint_ = PrefixCheckpoint{};
    qsa_paged_active_ = false;
    qsa_hot_groups_ = 0;
    qsa_high_water_g_ = -1;
    d_shortlist_w_ = nullptr;
    d_shortlist_nvfp4_ = nullptr;
    if (side_stream_)   { CHECK_CUDA_WARN(cudaStreamDestroy(side_stream_));   side_stream_ = nullptr; }
    if (commit_stream_) { CHECK_CUDA_WARN(cudaStreamDestroy(commit_stream_)); commit_stream_ = nullptr; }
    if (stream_)        { CHECK_CUDA_WARN(cudaStreamDestroy(stream_));        stream_ = nullptr; }
    slab_.release();
}

void Qwen4Runner::wait_commit_stream() {
    if (commit_in_flight_ && commit_stream_) {
        CHECK_CUDA(cudaStreamSynchronize(commit_stream_));
        commit_in_flight_ = false;
    }
}

void Qwen4Runner::set_dflash2_enabled(bool on) {
    if (on && !dflash2_loaded_) {
        throw std::invalid_argument("[l4-engine] Cannot enable DFlash2: weights were not loaded.");
    }
    if (dflash2_enabled_ != on) {
        wait_commit_stream();
        dflash2_enabled_ = on;
        reset();
    }
}

void Qwen4Runner::set_dflash2_shortlist(bool on) {
    if (on && !has_shortlist_buffers()) {
        throw std::invalid_argument("[l4-engine] Cannot enable DFlash2 shortlist: load with dflash2_shortlist=true first.");
    }
    if (opts_.dflash2_shortlist == on) return;
    wait_commit_stream();
    if (draft_graph_exec_) { CHECK_CUDA_WARN(cudaGraphExecDestroy(draft_graph_exec_)); draft_graph_exec_ = nullptr; }
    if (draft_graph_)      { CHECK_CUDA_WARN(cudaGraphDestroy(draft_graph_));          draft_graph_ = nullptr; }
    opts_.dflash2_shortlist = on;
    if (on) {
        if (!shortlist_pinned_) init_dynamic_shortlist();
    } else if (shortlist_pinned_ && stream_) {
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.num_bytes = 0;
        CHECK_CUDA_WARN(cudaStreamSetAttribute(stream_, cudaStreamAttributeAccessPolicyWindow, &attr));
        CHECK_CUDA_WARN(cudaCtxResetPersistingL2Cache());
        shortlist_pinned_ = false;
    }
    reset();
}

void Qwen4Runner::set_use_side_stream(bool on) {
    if (opts_.use_side_stream == on) return;
    wait_commit_stream();
    if (decode_graph_exec_) { CHECK_CUDA_WARN(cudaGraphExecDestroy(decode_graph_exec_)); decode_graph_exec_ = nullptr; }
    if (decode_graph_)      { CHECK_CUDA_WARN(cudaGraphDestroy(decode_graph_));          decode_graph_ = nullptr; }
    for (int i = 0; i < 3; ++i) {
        if (verify_graph_exec_[i]) { CHECK_CUDA_WARN(cudaGraphExecDestroy(verify_graph_exec_[i])); verify_graph_exec_[i] = nullptr; }
        if (verify_graph_[i])      { CHECK_CUDA_WARN(cudaGraphDestroy(verify_graph_[i]));          verify_graph_[i] = nullptr; }
    }
    opts_.use_side_stream = on;
}

void Qwen4Runner::init_dynamic_shortlist() {
    const int sv = opts_.dflash2_shortlist_size;
    const int V = cfg_.vocab_size;
    const bool use_nvfp4 = (opts_.dflash2_shortlist_nvfp4 && d_shortlist_nvfp4_ != nullptr);
    sl_present_.assign(V, 0);
    sl_slot_tok_.assign(sv, -1);

    // Static frequency/BPE + Qwen4 special/control tokens (248044..248107) + dynamic prompt/session ring.
    // For NVFP4-28K (28,672): 22,528 static BPE (0..22527) + 64 control + 6,080 dynamic ring = 28,672!
    const int ctrl_start = std::min(248044, V);
    const int ctrl_count = std::min(64, std::max(0, V - ctrl_start));
    const int base_n = (use_nvfp4 && sv >= 22592)
                           ? std::min(22528, std::max(0, sv - ctrl_count))
                           : std::max(0, (sv * 3) / 4 - ctrl_count);
    sl_static_end_ = std::min(sv, base_n + ctrl_count);
    sl_ring_cursor_ = sl_static_end_;

    std::vector<int32_t> h_slots;
    std::vector<int32_t> h_toks;
    h_slots.reserve(sv);
    h_toks.reserve(sv);

    int slot = 0;
    for (int t = 0; t < base_n && slot < sv && t < V; ++t) {
        h_slots.push_back(slot);
        h_toks.push_back(t);
        sl_present_[t] = 1;
        sl_slot_tok_[slot++] = t;
    }
    for (int c = 0; c < ctrl_count && slot < sv; ++c) {
        int t = ctrl_start + c;
        if (!sl_present_[t]) {
            h_slots.push_back(slot);
            h_toks.push_back(t);
            sl_present_[t] = 1;
            sl_slot_tok_[slot++] = t;
        }
    }
    // Pre-fill dynamic ring initially with subsequent BPE IDs (replaced on-demand by prompt/session tokens!)
    for (int t = base_n; slot < sv && t < V; ++t) {
        if (!sl_present_[t]) {
            h_slots.push_back(slot);
            h_toks.push_back(t);
            sl_present_[t] = 1;
            sl_slot_tok_[slot++] = t;
        }
    }

    CHECK_CUDA(cudaMemcpyAsync(d_sl_upd_slots_, h_slots.data(), h_slots.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHECK_CUDA(cudaMemcpyAsync(d_sl_upd_toks_,  h_toks.data(),  h_toks.size() * sizeof(int32_t),  cudaMemcpyHostToDevice, stream_));
    if (use_nvfp4) {
        launch_scatter_shortlist_rows_nvfp4(
            weights_.lm_head_fp8_w, weights_.lm_head_fp8_scale,
            d_shortlist_nvfp4_, d_shortlist_s_, d_shortlist_map_,
            d_sl_upd_slots_, d_sl_upd_toks_, (int)h_slots.size(), cfg_.hidden_size, stream_);
    } else {
        launch_scatter_shortlist_rows(
            weights_.lm_head_fp8_w, weights_.lm_head_fp8_scale,
            d_shortlist_w_, d_shortlist_s_, d_shortlist_map_,
            d_sl_upd_slots_, d_sl_upd_toks_, (int)h_slots.size(), cfg_.hidden_size, stream_);
    }
    CHECK_CUDA(cudaStreamSynchronize(stream_));

    void* pin_base = use_nvfp4 ? (void*)d_shortlist_nvfp4_ : (void*)d_shortlist_w_;
    const size_t sl_bytes = use_nvfp4
                                ? ((size_t)sv * sizeof(NVFP4ShortlistRow))
                                : ((size_t)sv * cfg_.hidden_size);
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    size_t pin_bytes = std::min(sl_bytes, (size_t)prop.persistingL2CacheMaxSize);
    CHECK_CUDA(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, pin_bytes));
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr = pin_base;
    attr.accessPolicyWindow.num_bytes = pin_bytes;
    attr.accessPolicyWindow.hitRatio = 1.0f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    CHECK_CUDA(cudaStreamSetAttribute(stream_, cudaStreamAttributeAccessPolicyWindow, &attr));
    shortlist_pinned_ = true;
    if (opts_.verbose) {
        std::printf("[runner] L2-pinned Dynamic+Freq %s Shortlist: %d rows (%d static + %d dynamic ring, %.2f MiB persisting L2)\n",
                    use_nvfp4 ? "NVFP4" : "FP8",
                    sv, sl_static_end_, sv - sl_static_end_, pin_bytes / 1048576.0);
        std::fflush(stdout);
    }
}

void Qwen4Runner::update_shortlist_tokens(const int64_t* toks, int n) {
    if (!opts_.dflash2_shortlist || !has_shortlist_buffers() || n <= 0) return;
    const bool use_nvfp4 = (opts_.dflash2_shortlist_nvfp4 && d_shortlist_nvfp4_ != nullptr);
    const int sv = opts_.dflash2_shortlist_size;
    const int ring_len = sv - sl_static_end_;
    if (ring_len <= 0) return;

    std::vector<int32_t> upd_slots;
    std::vector<int32_t> upd_toks;
    for (int i = 0; i < n; ++i) {
        int64_t t = toks[i];
        if (t < 0 || t >= cfg_.vocab_size) continue;
        if (sl_present_[(size_t)t]) continue;
        int slot = sl_ring_cursor_;
        sl_ring_cursor_ = sl_static_end_ + ((sl_ring_cursor_ - sl_static_end_ + 1) % ring_len);
        int32_t old_tok = sl_slot_tok_[slot];
        if (old_tok >= 0 && old_tok < cfg_.vocab_size) {
            sl_present_[(size_t)old_tok] = 0;
        }
        sl_slot_tok_[slot] = (int32_t)t;
        sl_present_[(size_t)t] = 1;
        upd_slots.push_back(slot);
        upd_toks.push_back((int32_t)t);
        if ((int)upd_slots.size() >= ring_len) break;
    }
    if (upd_slots.empty()) return;
    CHECK_CUDA(cudaMemcpyAsync(d_sl_upd_slots_, upd_slots.data(), upd_slots.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CHECK_CUDA(cudaMemcpyAsync(d_sl_upd_toks_,  upd_toks.data(),  upd_toks.size() * sizeof(int32_t),  cudaMemcpyHostToDevice, stream_));
    if (use_nvfp4) {
        launch_scatter_shortlist_rows_nvfp4(
            weights_.lm_head_fp8_w, weights_.lm_head_fp8_scale,
            d_shortlist_nvfp4_, d_shortlist_s_, d_shortlist_map_,
            d_sl_upd_slots_, d_sl_upd_toks_, (int)upd_slots.size(), cfg_.hidden_size, stream_);
    } else {
        launch_scatter_shortlist_rows(
            weights_.lm_head_fp8_w, weights_.lm_head_fp8_scale,
            d_shortlist_w_, d_shortlist_s_, d_shortlist_map_,
            d_sl_upd_slots_, d_sl_upd_toks_, (int)upd_slots.size(), cfg_.hidden_size, stream_);
    }
}

void Qwen4Runner::save_prefix_checkpoint() {
    wait_commit_stream();
    CHECK_CUDA(cudaStreamSynchronize(stream_));
    auto& ck = checkpoint_;
    ck = PrefixCheckpoint{};
    ck.pos = pos_;
    ck.qsa_high_water_g = qsa_high_water_g_;
    ck.tokens = committed_tokens_;
    host_tables_.get_prev_context(ck.engram_prev2, ck.engram_prev1);

    const size_t gdn_rec_bytes  = (size_t)32 * 128 * 128 * sizeof(float);
    const size_t gdn_conv_bytes = (size_t)3 * 8192 * sizeof(__nv_bfloat16);
    ck.gdn_rec.resize(gdn_recurrent_states_.size());
    ck.gdn_conv.resize(gdn_conv_states_.size());
    for (size_t i = 0; i < gdn_recurrent_states_.size(); ++i) {
        ck.gdn_rec[i].resize(gdn_rec_bytes);
        ck.gdn_conv[i].resize(gdn_conv_bytes);
        CHECK_CUDA(cudaMemcpyAsync(ck.gdn_rec[i].data(),  gdn_recurrent_states_[i], gdn_rec_bytes,  cudaMemcpyDeviceToHost, stream_));
        CHECK_CUDA(cudaMemcpyAsync(ck.gdn_conv[i].data(), gdn_conv_states_[i],      gdn_conv_bytes, cudaMemcpyDeviceToHost, stream_));
    }
    ck.ple_conv.resize((size_t)9 * 8192 * sizeof(__nv_bfloat16));
    CHECK_CUDA(cudaMemcpyAsync(ck.ple_conv.data(), ple_conv_state_, ck.ple_conv.size(), cudaMemcpyDeviceToHost, stream_));

    const int n_full = (int)qsa_idx_k_caches_.size();
    const int n_grps = (pos_ + 3) >> 2;
    ck.qsa_k.resize(n_full);
    ck.qsa_ks.resize(n_full);
    ck.qsa_v.resize(n_full);
    ck.qsa_vs.resize(n_full);
    ck.qsa_idx_k.resize(n_full);
    ck.qsa_idx_ks.resize(n_full);
    ck.qsa_idx_tail.resize(n_full);
    for (int i = 0; i < n_full; ++i) {
        if (qsa_paged_active_) {
            size_t nb = (size_t)std::min(qsa_hot_groups_, std::max(1, n_grps)) * sizeof(NVFP4KVGroup);
            ck.qsa_k[i].resize(nb);
            CHECK_CUDA(cudaMemcpyAsync(ck.qsa_k[i].data(), qsa_hot_rings_[i], nb, cudaMemcpyDeviceToHost, stream_));
        } else if (opts_.nvfp4_kv) {
            size_t wb = (size_t)pos_ * 2 * 128;
            size_t sb = (size_t)pos_ * 2 * 16;
            ck.qsa_k[i].resize(wb); ck.qsa_v[i].resize(wb);
            ck.qsa_ks[i].resize(sb); ck.qsa_vs[i].resize(sb);
            if (wb > 0) {
                CHECK_CUDA(cudaMemcpyAsync(ck.qsa_k[i].data(),  qsa_k_caches_[i], wb, cudaMemcpyDeviceToHost, stream_));
                CHECK_CUDA(cudaMemcpyAsync(ck.qsa_v[i].data(),  qsa_v_caches_[i], wb, cudaMemcpyDeviceToHost, stream_));
                CHECK_CUDA(cudaMemcpyAsync(ck.qsa_ks[i].data(), qsa_k_scales_[i], sb, cudaMemcpyDeviceToHost, stream_));
                CHECK_CUDA(cudaMemcpyAsync(ck.qsa_vs[i].data(), qsa_v_scales_[i], sb, cudaMemcpyDeviceToHost, stream_));
            }
        } else {
            size_t wb = (size_t)pos_ * 2 * 256 * sizeof(__nv_bfloat16);
            ck.qsa_k[i].resize(wb); ck.qsa_v[i].resize(wb);
            if (wb > 0) {
                CHECK_CUDA(cudaMemcpyAsync(ck.qsa_k[i].data(), qsa_k_caches_[i], wb, cudaMemcpyDeviceToHost, stream_));
                CHECK_CUDA(cudaMemcpyAsync(ck.qsa_v[i].data(), qsa_v_caches_[i], wb, cudaMemcpyDeviceToHost, stream_));
            }
        }
        if (opts_.fp8_idx_k) {
            size_t kb = (size_t)n_grps * 128;
            size_t sb = (size_t)n_grps * sizeof(float);
            ck.qsa_idx_k[i].resize(kb); ck.qsa_idx_ks[i].resize(sb);
            if (kb > 0) {
                CHECK_CUDA(cudaMemcpyAsync(ck.qsa_idx_k[i].data(),  qsa_idx_k_caches_[i], kb, cudaMemcpyDeviceToHost, stream_));
                CHECK_CUDA(cudaMemcpyAsync(ck.qsa_idx_ks[i].data(), qsa_idx_k_scales_[i], sb, cudaMemcpyDeviceToHost, stream_));
            }
        } else {
            size_t kb = (size_t)n_grps * 128 * sizeof(__nv_bfloat16);
            ck.qsa_idx_k[i].resize(kb);
            if (kb > 0) {
                CHECK_CUDA(cudaMemcpyAsync(ck.qsa_idx_k[i].data(), qsa_idx_k_caches_[i], kb, cudaMemcpyDeviceToHost, stream_));
            }
        }
        ck.qsa_idx_tail[i].resize(4 * 128 * sizeof(__nv_bfloat16));
        CHECK_CUDA(cudaMemcpyAsync(ck.qsa_idx_tail[i].data(), qsa_idx_k_tails_[i], ck.qsa_idx_tail[i].size(), cudaMemcpyDeviceToHost, stream_));
    }

    if (dflash2_enabled_) {
        size_t df_bytes = (size_t)df_cfg_.sliding_window * 2 * df_cfg_.head_dim * sizeof(__nv_bfloat16);
        ck.df_k.resize(df_k_rings_.size());
        ck.df_v.resize(df_v_rings_.size());
        for (size_t i = 0; i < df_k_rings_.size(); ++i) {
            ck.df_k[i].resize(df_bytes);
            ck.df_v[i].resize(df_bytes);
            CHECK_CUDA(cudaMemcpyAsync(ck.df_k[i].data(), df_k_rings_[i], df_bytes, cudaMemcpyDeviceToHost, stream_));
            CHECK_CUDA(cudaMemcpyAsync(ck.df_v[i].data(), df_v_rings_[i], df_bytes, cudaMemcpyDeviceToHost, stream_));
        }
    }
    CHECK_CUDA(cudaStreamSynchronize(stream_));
    ck.valid = true;
}

bool Qwen4Runner::restore_prefix_checkpoint() {
    if (!checkpoint_.valid) return false;
    wait_commit_stream();
    const auto& ck = checkpoint_;
    pos_ = ck.pos;
    qsa_high_water_g_ = ck.qsa_high_water_g;
    d_pos_dirty_ = true;
    committed_tokens_ = ck.tokens;
    host_tables_.set_prev_context(ck.engram_prev2, ck.engram_prev1);

    for (size_t i = 0; i < ck.gdn_rec.size(); ++i) {
        CHECK_CUDA(cudaMemcpyAsync(gdn_recurrent_states_[i], ck.gdn_rec[i].data(),  ck.gdn_rec[i].size(),  cudaMemcpyHostToDevice, stream_));
        CHECK_CUDA(cudaMemcpyAsync(gdn_conv_states_[i],      ck.gdn_conv[i].data(), ck.gdn_conv[i].size(), cudaMemcpyHostToDevice, stream_));
    }
    CHECK_CUDA(cudaMemcpyAsync(ple_conv_state_, ck.ple_conv.data(), ck.ple_conv.size(), cudaMemcpyHostToDevice, stream_));

    for (size_t i = 0; i < ck.qsa_idx_tail.size(); ++i) {
        if (qsa_paged_active_) {
            if (!ck.qsa_k[i].empty()) {
                CHECK_CUDA(cudaMemcpyAsync(qsa_hot_rings_[i], ck.qsa_k[i].data(), ck.qsa_k[i].size(), cudaMemcpyHostToDevice, stream_));
            }
        } else if (opts_.nvfp4_kv) {
            if (!ck.qsa_k[i].empty()) {
                CHECK_CUDA(cudaMemcpyAsync(qsa_k_caches_[i], ck.qsa_k[i].data(),  ck.qsa_k[i].size(),  cudaMemcpyHostToDevice, stream_));
                CHECK_CUDA(cudaMemcpyAsync(qsa_v_caches_[i], ck.qsa_v[i].data(),  ck.qsa_v[i].size(),  cudaMemcpyHostToDevice, stream_));
                CHECK_CUDA(cudaMemcpyAsync(qsa_k_scales_[i], ck.qsa_ks[i].data(), ck.qsa_ks[i].size(), cudaMemcpyHostToDevice, stream_));
                CHECK_CUDA(cudaMemcpyAsync(qsa_v_scales_[i], ck.qsa_vs[i].data(), ck.qsa_vs[i].size(), cudaMemcpyHostToDevice, stream_));
            }
        } else {
            if (!ck.qsa_k[i].empty()) {
                CHECK_CUDA(cudaMemcpyAsync(qsa_k_caches_[i], ck.qsa_k[i].data(), ck.qsa_k[i].size(), cudaMemcpyHostToDevice, stream_));
                CHECK_CUDA(cudaMemcpyAsync(qsa_v_caches_[i], ck.qsa_v[i].data(), ck.qsa_v[i].size(), cudaMemcpyHostToDevice, stream_));
            }
        }
        if (!ck.qsa_idx_k[i].empty()) {
            CHECK_CUDA(cudaMemcpyAsync(qsa_idx_k_caches_[i], ck.qsa_idx_k[i].data(), ck.qsa_idx_k[i].size(), cudaMemcpyHostToDevice, stream_));
        }
        if (opts_.fp8_idx_k && !ck.qsa_idx_ks[i].empty()) {
            CHECK_CUDA(cudaMemcpyAsync(qsa_idx_k_scales_[i], ck.qsa_idx_ks[i].data(), ck.qsa_idx_ks[i].size(), cudaMemcpyHostToDevice, stream_));
        }
        CHECK_CUDA(cudaMemcpyAsync(qsa_idx_k_tails_[i], ck.qsa_idx_tail[i].data(), ck.qsa_idx_tail[i].size(), cudaMemcpyHostToDevice, stream_));
    }
    if (dflash2_enabled_) {
        for (size_t i = 0; i < ck.df_k.size(); ++i) {
            CHECK_CUDA(cudaMemcpyAsync(df_k_rings_[i], ck.df_k[i].data(), ck.df_k[i].size(), cudaMemcpyHostToDevice, stream_));
            CHECK_CUDA(cudaMemcpyAsync(df_v_rings_[i], ck.df_v[i].data(), ck.df_v[i].size(), cudaMemcpyHostToDevice, stream_));
        }
    }
    CHECK_CUDA(cudaStreamSynchronize(stream_));
    return true;
}

void Qwen4Runner::reset() {
    wait_commit_stream();
    pos_ = 0;
    qsa_high_water_g_ = -1;
    d_pos_dirty_ = true;
    committed_tokens_.clear();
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
    std::vector<float>* dump_out,
    const int32_t* d_pos_ptr,
    bool verify_readonly,
    bool capture_aux,
    bool logits_all_rows)
{
    if (!d_pos_ptr && pos_ + M > opts_.max_seq_len) {
        throw std::invalid_argument(
            "[runner] Sequence length " + std::to_string(pos_ + M) +
            " exceeds max_seq_len=" + std::to_string(opts_.max_seq_len));
    }

    const size_t MC = (size_t)opts_.max_prefill_chunk;
    const FP8PrefillScratch fp8_sc{s_fp8_xq_, s_fp8_sx_, s_fp8_sk_, MC * 10240, MC * 80, 8 * MC * 512};
    if (qsa_paged_active_ && !d_pos_ptr) {
        qsa_high_water_g_ = std::max(qsa_high_water_g_, (pos_ + M - 1) >> 2);
    }

    if (tokens != nullptr) {
        bool want_ple = (!opts_.skip_engram && active_layers_ > cfg_.ple_layer_idx);
        host_tables_.gather_and_upload(tokens, M, s_embed_, want_ple ? s_ple_emb_ : nullptr, stream_, !verify_readonly);
    }

    launch_expand_4stream(s_embed_, s_hyper_, M, cfg_.hidden_size, cfg_.hc_count, stream_);

    int lin_idx = 0;
    int full_idx = 0;
    bool next_attn_pre_normed = false;

    for (int l = 0; l < active_layers_; ++l) {
        const auto& lw = weights_.layers[l];

        if (lw.has_ple && !opts_.skip_engram) {
            next_attn_pre_normed = false;
            launch_ple_layer(
                s_hyper_, s_ple_emb_, lw.ple, ple_conv_state_,
                s_bank0_, s_bank1_, s_mixed_, s_bank2_, s_bank3_,
                M, cfg_.hidden_size, cfg_.hc_count, cfg_.rms_norm_eps, stream_,
                verify_readonly, verify_readonly ? s_ver_ple_gn_ : nullptr);
        }

        launch_hc_mix(
            s_hyper_, lw.attn_hc, s_mixed_, s_inject_w_,
            s_bank0_, s_bank2_, s_bank1_,
            M, cfg_.hidden_size, cfg_.hc_count, cfg_.hc_lowrank, cfg_.rms_norm_eps, stream_,
            opts_.fp8_tc_prefill, &fp8_sc, next_attn_pre_normed);
        next_attn_pre_normed = false;

        // Capture post-attn_hc_mix hidden states at DFlash2 attn_in_next = [20, 24, 28, 32, 36]!
        if (capture_aux && dflash2_enabled_ && !opts_.dflash2_tap_hc_mean) {
            for (int s = 0; s < df_cfg_.num_target_layers; ++s) {
                if (l == df_cfg_.target_layer_ids[s]) {
                    copy_aux_slice_kernel<<<(M * 2048 + 255) / 256, 256, 0, stream_>>>(
                        s_mixed_, s_aux_hidden_, M, s, 2048, df_cfg_.num_target_layers);
                    CHECK_CUDA(cudaGetLastError());
                    break;
                }
            }
        }

        if (lw.is_full_attn) {
            __nv_bfloat16* sc_q    = s_bank1_;
            __nv_bfloat16* sc_gate = s_bank1_ + (size_t)M * 4096;
            __nv_bfloat16* sc_iqk  = s_bank2_;
            __nv_bfloat16* sc_iq   = s_bank2_ + (size_t)M * 640;
            __nv_bfloat16* sc_ik   = sc_iq + (size_t)M * 512;

            QSAKVBuffers kv{};
            kv.is_nvfp4     = opts_.nvfp4_kv;
            kv.k_w          = qsa_k_caches_[full_idx];
            kv.k_s          = qsa_k_scales_[full_idx];
            kv.v_w          = qsa_v_caches_[full_idx];
            kv.v_s          = qsa_v_scales_[full_idx];
            kv.idx_k_tail   = qsa_idx_k_tails_[full_idx];
            kv.idx_k_cache  = qsa_idx_k_caches_[full_idx];
            kv.idx_k_scales = qsa_idx_k_scales_[full_idx];
            if (qsa_paged_active_) {
                kv.is_paged       = true;
                kv.hot_ring       = qsa_hot_rings_[full_idx];
                kv.hot_groups     = qsa_hot_groups_;
                kv.host_backing   = qsa_host_kv_[full_idx].data();
                kv.cold_stage_dev = s_cold_stage_dev_;
                kv.cold_stage_pin = h_cold_stage_pin_;
                kv.max_cold_groups = QSA_MAX_COLD_GROUPS;
                kv.h_sel_pin      = h_qsa_sel_pin_;
                kv.h_map_pin      = h_qsa_map_pin_;
                kv.d_map_groups   = s_qsa_map_dev_;
                kv.h_cold_seen    = h_cold_seen_.data();
                kv.h_cold_list    = h_cold_list_.data();
                kv.high_water_g   = qsa_high_water_g_;
            }
            __nv_bfloat16* save_idx = verify_readonly ? (s_ver_idx_raw_ + (size_t)full_idx * 8 * 128) : nullptr;
            launch_qsa_layer(
                s_mixed_, lw.qsa, kv, s_block_out_,
                s_bank0_, sc_q, sc_gate, s_qsa_k_tmp_, s_qsa_v_tmp_,
                sc_iqk, sc_iq, sc_ik, s_idx_scores_, s_sel_groups_,
                s_qsa_part_m_, s_qsa_part_l_, s_qsa_part_o_,
                M, pos_, opts_.max_seq_len,
                cfg_.indexer_budget / cfg_.indexer_compress_ratio,
                cfg_.rotary_dim(), cfg_.rope_theta, cfg_.rms_norm_eps, stream_,
                opts_.fp8_tc_prefill, d_pos_ptr, verify_readonly, save_idx, &fp8_sc,
                opts_.use_side_stream ? side_stream_ : nullptr,
                opts_.use_side_stream ? ev_fork_ : nullptr,
                opts_.use_side_stream ? ev_join_ : nullptr,
                opts_.use_qsa_fa2);
            ++full_idx;
        } else {
            __nv_bfloat16* sc_z    = s_bank1_;
            __nv_bfloat16* sc_core = s_bank1_ + (size_t)M * 4096;
            launch_gdn_layer(
                s_mixed_, lw.gdn,
                gdn_conv_states_[lin_idx], gdn_recurrent_states_[lin_idx],
                s_block_out_, s_bank0_, sc_z, sc_core, s_gdn_a_, s_gdn_b_,
                M, cfg_.rms_norm_eps, cfg_.linear_gate_is_sigmoid, stream_,
                opts_.fp8_tc_prefill, verify_readonly,
                verify_readonly ? (s_ver_gdn_pre_  + (size_t)lin_idx * 8 * 8192) : nullptr,
                verify_readonly ? (s_ver_gdn_post_ + (size_t)lin_idx * 8 * 8192) : nullptr,
                verify_readonly ? (s_ver_gdn_a_    + (size_t)lin_idx * 8 * 32)   : nullptr,
                verify_readonly ? (s_ver_gdn_b_    + (size_t)lin_idx * 8 * 32)   : nullptr,
                &fp8_sc, s_bank2_,
                opts_.use_side_stream ? side_stream_ : nullptr,
                opts_.use_side_stream ? ev_fork_ : nullptr,
                opts_.use_side_stream ? ev_join_ : nullptr,
                opts_.use_gdn_tc);
            ++lin_idx;
        }

        launch_hc_inject_and_norm(
            s_hyper_, s_block_out_, s_inject_w_, lw.mlp_hc.hc_norm, s_bank0_,
            M, cfg_.hidden_size, cfg_.hc_count, cfg_.rms_norm_eps, stream_);

        launch_hc_mix(
            s_hyper_, lw.mlp_hc, s_mixed_, s_inject_w_,
            s_bank0_, s_bank2_, s_bank1_,
            M, cfg_.hidden_size, cfg_.hc_count, cfg_.hc_lowrank, cfg_.rms_norm_eps, stream_,
            opts_.fp8_tc_prefill, &fp8_sc, /*pre_normed=*/true);

        __nv_bfloat16* sc_sho = s_bank0_;
        __nv_bfloat16* sc_shg = sc_sho + (size_t)M * 2048;
        __nv_bfloat16* sc_shu = sc_shg + (size_t)M * 512;

        launch_moe_layer(
            s_mixed_, lw.moe, s_block_out_,
            s_router_logits_, s_topk_ids_, s_topk_weights_,
            s_shared_gate_, sc_shg, sc_shu, sc_sho,
            s_pair_gu_, s_pair_inter_, s_pair_down_,
            s_moe_tasks_, s_sorted_toks_, s_sorted_pairs_, s_sorted_wts_, s_num_tasks_,
            M, cfg_.norm_topk_prob, stream_, opts_.fp8_tc_prefill, &fp8_sc,
            verify_readonly ? d_moe_spec_cfg_ : nullptr,
            verify_readonly ? s_moe_eff_weights_ : nullptr,
            verify_readonly ? d_moe_spec_stats_ : nullptr);

        bool can_fuse_next = (l + 1 < active_layers_) &&
                             !(weights_.layers[l + 1].has_ple && !opts_.skip_engram) &&
                             (dump_layer != l);
        if (can_fuse_next) {
            launch_hc_inject_and_norm(
                s_hyper_, s_block_out_, s_inject_w_, weights_.layers[l + 1].attn_hc.hc_norm, s_bank0_,
                M, cfg_.hidden_size, cfg_.hc_count, cfg_.rms_norm_eps, stream_);
            next_attn_pre_normed = true;
        } else {
            launch_hc_inject(s_hyper_, s_block_out_, s_inject_w_, M, cfg_.hidden_size, cfg_.hc_count, stream_);
            next_attn_pre_normed = false;
        }

        // Optional A/B tap: mean across 4 HC streams right after decoder layers [19, 23, 27, 31, 35]
        if (capture_aux && dflash2_enabled_ && opts_.dflash2_tap_hc_mean) {
            for (int s = 0; s < df_cfg_.num_target_layers; ++s) {
                if (l == df_cfg_.target_layer_ids[s] - 1) {
                    copy_aux_hc_mean_kernel<<<(M * 2048 + 255) / 256, 256, 0, stream_>>>(
                        s_hyper_, s_aux_hidden_, M, s, 2048, cfg_.hc_count, df_cfg_.num_target_layers);
                    CHECK_CUDA(cudaGetLastError());
                    break;
                }
            }
        }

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

    if (d_pos_ptr && !verify_readonly) {
        inc_pos_kernel<<<1, 1, 0, stream_>>>(d_pos_, 1);
        CHECK_CUDA(cudaGetLastError());
    } else if (!d_pos_ptr && !verify_readonly) {
        pos_ += M;
        d_pos_dirty_ = true;
    }

    if (compute_logits && active_layers_ == cfg_.num_hidden_layers) {
        int mix_M = logits_all_rows ? M : ((dump_layer == cfg_.num_hidden_layers && dump_out != nullptr) ? M : 1);
        const __nv_bfloat16* mix_src = s_hyper_ + (size_t)(M - mix_M) * cfg_.hc_hidden_size();
        __nv_bfloat16* mix_dst = logits_all_rows ? s_final_mixed_8_ : s_mixed_;

        launch_hc_mix(
            mix_src, weights_.final_hc_mixer, mix_dst, nullptr,
            s_bank0_, s_bank2_, s_bank1_,
            mix_M, cfg_.hidden_size, cfg_.hc_count, cfg_.hc_lowrank, cfg_.rms_norm_eps, stream_,
            opts_.fp8_tc_prefill, &fp8_sc);

        if (dump_layer == cfg_.num_hidden_layers && dump_out != nullptr) {
            CHECK_CUDA(cudaStreamSynchronize(stream_));
            std::vector<__nv_bfloat16> tmp((size_t)mix_M * cfg_.hidden_size);
            CHECK_CUDA(cudaMemcpy(tmp.data(), mix_dst, tmp.size() * 2, cudaMemcpyDeviceToHost));
            dump_out->resize(tmp.size());
            for (size_t i = 0; i < tmp.size(); ++i) {
                uint16_t u; std::memcpy(&u, &tmp[i], 2);
                (*dump_out)[i] = bf16_bits_to_f32(u);
            }
        }

        if (logits_all_rows) {
            launch_lm_head_fp8_batch(mix_dst, weights_.lm_head_fp8_w, weights_.lm_head_fp8_scale,
                                     s_logits_, M, cfg_.vocab_size, cfg_.hidden_size, stream_);
            launch_argmax_f32_batch(s_logits_, s_argmax_vals_, s_argmax_ids_, s_argmax_out_,
                                    M, cfg_.vocab_size, stream_);
            CHECK_CUDA(cudaMemcpyAsync(h_argmax_pinned_, s_argmax_out_, (size_t)M * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream_));
        } else {
            const __nv_bfloat16* last_h = mix_dst + (size_t)(mix_M - 1) * cfg_.hidden_size;
            if (weights_.lm_head_is_fp8) {
                launch_lm_head_fp8(last_h, weights_.lm_head_fp8_w, weights_.lm_head_fp8_scale,
                                   s_logits_, cfg_.vocab_size, cfg_.hidden_size, stream_);
            } else {
                launch_lm_head_bf16(last_h, weights_.lm_head_bf16_w,
                                    s_logits_, cfg_.vocab_size, cfg_.hidden_size, stream_);
            }
            launch_argmax_f32(s_logits_, s_argmax_vals_, s_argmax_ids_, s_argmax_out_, cfg_.vocab_size, stream_);
            CHECK_CUDA(cudaMemcpyAsync(h_argmax_pinned_, s_argmax_out_, sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream_));
        }
    }
}

void Qwen4Runner::mirror_all_paged_kv(int pos_start, int n_tokens, cudaStream_t s) {
    if (!qsa_paged_active_ || n_tokens <= 0) return;
    for (size_t i = 0; i < qsa_hot_rings_.size(); ++i) {
        mirror_paged_kv_groups_to_host(
            qsa_hot_rings_[i], qsa_hot_groups_, qsa_host_kv_[i].data(), pos_start, n_tokens, s);
    }
}

void Qwen4Runner::build_and_launch_decode_graph(int64_t token_id) {
    if (d_pos_dirty_) {
        int32_t p = pos_;
        CHECK_CUDA(cudaMemcpyAsync(d_pos_, &p, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        d_pos_dirty_ = false;
    }
    bool want_ple = (!opts_.skip_engram && active_layers_ > cfg_.ple_layer_idx);
    host_tables_.gather_and_upload(&token_id, 1, s_embed_, want_ple ? s_ple_emb_ : nullptr, stream_);

    if (!decode_graph_exec_) {
        CHECK_CUDA(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
        forward_chunk(nullptr, 1, true, -1, nullptr, d_pos_, false, false, false);
        CHECK_CUDA(cudaStreamEndCapture(stream_, &decode_graph_));
        CHECK_CUDA(cudaGraphInstantiate(&decode_graph_exec_, decode_graph_, nullptr, nullptr, 0));
    }
    CHECK_CUDA(cudaGraphLaunch(decode_graph_exec_, stream_));
    int pos_written = pos_;
    if (qsa_paged_active_) {
        qsa_high_water_g_ = std::max(qsa_high_water_g_, pos_written >> 2);
    }
    pos_ += 1;
    if (qsa_paged_active_ && ((pos_written & 3) == 3)) {
        mirror_all_paged_kv(pos_written, 1, stream_);
    }
}

void Qwen4Runner::build_and_launch_draft_graph(const int64_t* blk_ids) {
    if (d_pos_dirty_) {
        int32_t p = pos_;
        CHECK_CUDA(cudaMemcpyAsync(d_pos_, &p, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        d_pos_dirty_ = false;
    }
    host_tables_.gather_embed_only(blk_ids, 8, s_df_embed_, stream_);

    if (!draft_graph_exec_) {
        const int sv = opts_.dflash2_shortlist_size;
        CHECK_CUDA(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
        launch_dflash2_draft_block(
            s_df_embed_, dflash2_, df_k_rings_.data(), df_v_rings_.data(),
            s_df_x_, s_df_xc_, s_df_coeff_, s_df_q_, s_df_k_, s_df_v_,
            s_df_g_, s_df_u_, s_df_pred_h_, 0, stream_,
            s_qsa_part_m_, s_qsa_part_l_, s_qsa_part_o_, d_pos_,
            s_df_qkv_, s_df_gu_);
        if (opts_.dflash2_shortlist) {
            if (opts_.dflash2_shortlist_nvfp4 && d_shortlist_nvfp4_ != nullptr) {
                launch_lm_head_nvfp4_batch(s_df_pred_h_, d_shortlist_nvfp4_, d_shortlist_s_,
                                           s_logits_, 7, sv, cfg_.hidden_size, stream_);
            } else {
                launch_lm_head_fp8_batch(s_df_pred_h_, d_shortlist_w_, d_shortlist_s_,
                                         s_logits_, 7, sv, cfg_.hidden_size, stream_, /*evict_first=*/false);
            }
            launch_topk_logits_batch(s_logits_, d_shortlist_map_, s_df_cand_ids_, s_df_cand_vals_,
                                     7, sv, 16, stream_, s_df_tk_ids_, s_df_tk_vals_);
        } else {
            launch_lm_head_fp8_batch(s_df_pred_h_, weights_.lm_head_fp8_w, weights_.lm_head_fp8_scale,
                                     s_logits_, 7, cfg_.vocab_size, cfg_.hidden_size, stream_, /*evict_first=*/true);
            launch_topk_logits_batch(s_logits_, nullptr, s_df_cand_ids_, s_df_cand_vals_,
                                     7, cfg_.vocab_size, 16, stream_, s_df_tk_ids_, s_df_tk_vals_);
        }
        launch_gemm_bf16_f32out(s_df_pred_h_, dflash2_.selector_hidden_proj, s_df_sel_h_,
                                7, df_cfg_.selector_rank, cfg_.hidden_size, stream_);
        CHECK_CUDA(cudaMemcpyAsync(h_df_cand_ids_,  s_df_cand_ids_,  7 * 16 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        CHECK_CUDA(cudaMemcpyAsync(h_df_cand_vals_, s_df_cand_vals_, 7 * 16 * sizeof(float),   cudaMemcpyDeviceToHost, stream_));
        CHECK_CUDA(cudaMemcpyAsync(h_df_sel_h_,     s_df_sel_h_,     7 * 256 * sizeof(float),  cudaMemcpyDeviceToHost, stream_));
        CHECK_CUDA(cudaStreamEndCapture(stream_, &draft_graph_));
        CHECK_CUDA(cudaGraphInstantiate(&draft_graph_exec_, draft_graph_, nullptr, nullptr, 0));
    }
    CHECK_CUDA(cudaGraphLaunch(draft_graph_exec_, stream_));
}

void Qwen4Runner::build_and_launch_verify_graph(const int64_t* blk_ids, int verify_m) {
    int gi = (verify_m == 3) ? 0 : ((verify_m == 5) ? 1 : 2);
    if (d_pos_dirty_) {
        int32_t p = pos_;
        CHECK_CUDA(cudaMemcpyAsync(d_pos_, &p, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        d_pos_dirty_ = false;
    }
    bool want_ple = (!opts_.skip_engram && active_layers_ > cfg_.ple_layer_idx);
    host_tables_.gather_and_upload(blk_ids, verify_m, s_embed_, want_ple ? s_ple_emb_ : nullptr, stream_, false);

    if (!verify_graph_exec_[gi]) {
        CHECK_CUDA(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
        forward_chunk(nullptr, verify_m, true, -1, nullptr, d_pos_, true, true, true);
        CHECK_CUDA(cudaStreamEndCapture(stream_, &verify_graph_[gi]));
        CHECK_CUDA(cudaGraphInstantiate(&verify_graph_exec_[gi], verify_graph_[gi], nullptr, nullptr, 0));
    }
    CHECK_CUDA(cudaGraphLaunch(verify_graph_exec_[gi], stream_));
    if (qsa_paged_active_) {
        qsa_high_water_g_ = std::max(qsa_high_water_g_, (pos_ + verify_m - 1) >> 2);
    }
}

int32_t Qwen4Runner::forward_tokens(
    const int64_t* tokens,
    int num_tokens,
    bool compute_logits,
    int dump_layer,
    std::vector<float>* dump_out)
{
    if (num_tokens < 0) {
        throw std::invalid_argument("[runner] num_tokens must be >= 0");
    }
    if (num_tokens == 0) return -1;
    wait_commit_stream();
    if (pos_ + num_tokens > opts_.max_seq_len) {
        throw std::invalid_argument(
            "[runner] Sequence length " + std::to_string(pos_ + num_tokens) +
            " exceeds max_seq_len=" + std::to_string(opts_.max_seq_len));
    }
    bool can_graph_m1 = opts_.use_cuda_graph && num_tokens == 1 && compute_logits && dump_layer < 0 &&
                        dump_out == nullptr && active_layers_ == cfg_.num_hidden_layers && !dflash2_enabled_ &&
                        (!qsa_paged_active_ || std::max(qsa_high_water_g_, pos_ >> 2) < qsa_hot_groups_);
    if (can_graph_m1) {
        build_and_launch_decode_graph(tokens[0]);
        committed_tokens_.push_back(tokens[0]);
        CHECK_CUDA(cudaStreamSynchronize(stream_));
        return *h_argmax_pinned_;
    }

    int done = 0;
    while (done < num_tokens) {
        int chunk = std::min(opts_.max_prefill_chunk, num_tokens - done);
        bool is_last = (done + chunk == num_tokens);
        int pos_before = pos_;
        forward_chunk(tokens + done, chunk, compute_logits && is_last,
                      is_last ? dump_layer : -1, is_last ? dump_out : nullptr,
                      nullptr, false, false, false);
        if (qsa_paged_active_) {
            mirror_all_paged_kv(pos_before, chunk, stream_);
        }
        done += chunk;
    }
    committed_tokens_.insert(committed_tokens_.end(), tokens, tokens + num_tokens);
    CHECK_CUDA(cudaStreamSynchronize(stream_));
    return (compute_logits && active_layers_ == cfg_.num_hidden_layers) ? *h_argmax_pinned_ : -1;
}

void Qwen4Runner::copy_logits(std::vector<float>& out_logits) const {
    out_logits.resize(cfg_.vocab_size);
    CHECK_CUDA(cudaMemcpy(out_logits.data(), s_logits_, (size_t)cfg_.vocab_size * sizeof(float), cudaMemcpyDeviceToHost));
}

namespace {

inline bool is_stop_token(int64_t tok, bool stop_on_eos, int64_t eos_id, const std::vector<int64_t>* extra_stops) {
    if (stop_on_eos && tok == eos_id) return true;
    if (extra_stops) {
        for (int64_t s : *extra_stops) {
            if (tok == s) return true;
        }
    }
    return false;
}

inline uint64_t xorshift64star(uint64_t& s) {
    if (s == 0) s = 0x9E3779B97F4A7C15ULL;
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 2685821657736338717ULL;
}

} // namespace

int32_t Qwen4Runner::sample_from_current_logits(const SamplingParams& params, uint64_t& rng_state) {
    const int K = std::max(1, std::min(64, params.top_k > 0 ? params.top_k : 64));
    launch_topk_logits_batch(s_logits_, nullptr, s_samp_ids_, s_samp_vals_,
                             1, cfg_.vocab_size, K, stream_, s_samp_part_ids_, s_samp_part_vals_);
    CHECK_CUDA(cudaMemcpyAsync(h_samp_ids_,  s_samp_ids_,  (size_t)K * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CHECK_CUDA(cudaMemcpyAsync(h_samp_vals_, s_samp_vals_, (size_t)K * sizeof(float),   cudaMemcpyDeviceToHost, stream_));
    CHECK_CUDA(cudaStreamSynchronize(stream_));

    const float inv_t = 1.0f / std::max(params.temperature, 1e-5f);
    const float max_l = h_samp_vals_[0];
    float probs[64];
    double sum_p = 0.0;
    for (int i = 0; i < K; ++i) {
        if (h_samp_ids_[i] < 0) { probs[i] = 0.0f; continue; }
        float p = std::exp((h_samp_vals_[i] - max_l) * inv_t);
        probs[i] = p;
        sum_p += p;
    }
    if (sum_p <= 0.0) return h_samp_ids_[0];

    // Normalize + apply top_p nucleus cutoff (h_samp_vals_ is already sorted descending!)
    const double top_p = std::max(1e-6, std::min(1.0, (double)params.top_p));
    double cum = 0.0;
    int keep = 0;
    for (int i = 0; i < K; ++i) {
        probs[i] = (float)(probs[i] / sum_p);
        cum += probs[i];
        keep = i + 1;
        if (cum >= top_p) break;
    }
    double norm = 0.0;
    for (int i = 0; i < keep; ++i) norm += probs[i];
    double u = (double)(xorshift64star(rng_state) >> 11) * (1.0 / 9007199254740992.0) * norm;
    double acc = 0.0;
    for (int i = 0; i < keep; ++i) {
        acc += probs[i];
        if (u <= acc) return h_samp_ids_[i];
    }
    return h_samp_ids_[keep - 1];
}

std::vector<int64_t> Qwen4Runner::generate_greedy_dflash2(
    const std::vector<int64_t>& prompt_ids,
    int max_new_tokens,
    StepTiming* timing,
    bool stop_on_eos,
    const std::vector<int64_t>* extra_stop_ids,
    const TokenCallback& on_token,
    const SamplingParams* sample_params)
{
    std::vector<int64_t> generated;
    if (prompt_ids.empty()) {
        reset();
        return generated;
    }
    if ((int)prompt_ids.size() > opts_.max_seq_len) {
        throw std::invalid_argument(
            "[runner] Prompt length " + std::to_string(prompt_ids.size()) +
            " exceeds max_seq_len=" + std::to_string(opts_.max_seq_len));
    }
    if (max_new_tokens < 0) {
        throw std::invalid_argument("[runner] max_new_tokens must be >= 0");
    }

    // Zero-VRAM multi-turn prefix reuse: skip reset & prefill prefix if prompt strictly extends committed_tokens_!
    wait_commit_stream();
    int reuse_prefix = 0;
    if (!committed_tokens_.empty() &&
        committed_tokens_.size() < prompt_ids.size() &&
        pos_ == (int)committed_tokens_.size() &&
        std::equal(committed_tokens_.begin(), committed_tokens_.end(), prompt_ids.begin())) {
        reuse_prefix = (int)committed_tokens_.size();
    } else {
        reset();
    }

    const size_t MC = (size_t)opts_.max_prefill_chunk;
    const FP8PrefillScratch fp8_sc{s_fp8_xq_, s_fp8_sx_, s_fp8_sk_, MC * 10240, MC * 80, 8 * MC * 512};

    uint64_t rng_state = sample_params ? sample_params->seed : 0ULL;
    const bool stochastic = (sample_params != nullptr);
    const int samp_K = stochastic ? std::max(1, std::min(64, sample_params->top_k > 0 ? sample_params->top_k : 64)) : 1;
    const float inv_t = stochastic ? (1.0f / std::max(sample_params->temperature, 1e-5f)) : 1.0f;
    const double top_p = stochastic ? std::max(1e-6, std::min(1.0, (double)sample_params->top_p)) : 1.0;

    auto next_u01 = [&]() -> double {
        return (double)(xorshift64star(rng_state) >> 11) * (1.0 / 9007199254740992.0);
    };
    auto build_target_probs = [&](int row, float* p_out, int& keep_out) {
        const int32_t* ids = h_samp_ids_ + row * samp_K;
        const float* vals = h_samp_vals_ + row * samp_K;
        const float max_l = vals[0];
        double sum_p = 0.0;
        for (int i = 0; i < samp_K; ++i) {
            if (ids[i] < 0) { p_out[i] = 0.0f; continue; }
            double p = std::exp((double)((vals[i] - max_l) * inv_t));
            p_out[i] = (float)p;
            sum_p += p;
        }
        if (sum_p <= 0.0) {
            p_out[0] = 1.0f;
            for (int i = 1; i < samp_K; ++i) p_out[i] = 0.0f;
            keep_out = 1;
            return;
        }
        double cum = 0.0;
        int keep = 0;
        for (int i = 0; i < samp_K; ++i) {
            p_out[i] = (float)(p_out[i] / sum_p);
            cum += p_out[i];
            keep = i + 1;
            if (cum >= top_p) break;
        }
        double norm = 0.0;
        for (int i = 0; i < keep; ++i) norm += p_out[i];
        if (norm <= 0.0) norm = 1.0;
        for (int i = 0; i < keep; ++i) p_out[i] = (float)(p_out[i] / norm);
        for (int i = keep; i < samp_K; ++i) p_out[i] = 0.0f;
        keep_out = keep;
    };
    auto lookup_q = [&](int slot, int32_t tok, const float* q_probs) -> float {
        const int32_t* cids = h_df_cand_ids_ + slot * 16;
        const float* qp = q_probs + slot * 16;
        for (int c = 0; c < 16; ++c) {
            if (cids[c] == tok) return qp[c];
        }
        return 0.0f;
    };
    auto sample_discrete = [&](const int32_t* ids, const float* probs, int n) -> int32_t {
        double norm = 0.0;
        for (int i = 0; i < n; ++i) norm += probs[i];
        if (norm <= 0.0) return ids[0];
        double u = next_u01() * norm;
        double acc = 0.0;
        for (int i = 0; i < n; ++i) {
            acc += probs[i];
            if (u <= acc && ids[i] >= 0) return ids[i];
        }
        return ids[n - 1];
    };

    // 1. Prefill (incremental if reusing multi-turn prefix) + materialize DFlash2 KV ONLY inside sliding window!
    auto tp0 = std::chrono::steady_clock::now();
    int total_p = (int)prompt_ids.size();
    int df_win_start = std::max(0, total_p - df_cfg_.sliding_window);
    if (opts_.dflash2_shortlist) {
        update_shortlist_tokens(prompt_ids.data() + reuse_prefix, total_p - reuse_prefix);
    }
    int done = reuse_prefix;
    while (done < total_p) {
        int chunk = std::min(opts_.max_prefill_chunk, total_p - done);
        bool is_last = (done + chunk == total_p);
        int pos_before = pos_;
        bool need_aux = (done + chunk > df_win_start);
        forward_chunk(prompt_ids.data() + done, chunk, is_last, -1, nullptr,
                      nullptr, false, need_aux, false);
        if (qsa_paged_active_) {
            mirror_all_paged_kv(pos_before, chunk, stream_);
        }
        if (need_aux) {
            int skip_tok = std::max(0, df_win_start - done);
            int mat_tok = chunk - skip_tok;
            const __nv_bfloat16* aux_ptr = s_aux_hidden_ + (size_t)skip_tok * df_cfg_.num_target_layers * 2048;
            launch_dflash2_materialize_ctx_kv(
                aux_ptr, dflash2_, df_k_rings_.data(), df_v_rings_.data(),
                s_bank0_, s_df_k_, s_df_v_, mat_tok, pos_before + skip_tok, stream_, opts_.fp8_tc_prefill, &fp8_sc);
        }
        done += chunk;
    }
    committed_tokens_.assign(prompt_ids.begin(), prompt_ids.end());
    CHECK_CUDA(cudaStreamSynchronize(stream_));
    int32_t next_tok = stochastic ? sample_from_current_logits(*sample_params, rng_state) : *h_argmax_pinned_;
    auto tp1 = std::chrono::steady_clock::now();
    double prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

    if (max_new_tokens <= 0 || next_tok < 0) {
        if (timing) {
            timing->prefill_ms = prefill_ms;
            timing->prefill_tokens = total_p - reuse_prefix;
            size_t fb = 0, tb = 0; CHECK_CU(cuMemGetInfo(&fb, &tb));
            timing->vram_free_mib = fb / 1048576; timing->vram_used_mib = (tb - fb) / 1048576;
        }
        return generated;
    }

    generated.push_back((int64_t)next_tok);
    bool aborted = (on_token && !on_token((int64_t)next_tok));

    int spec_steps = 0, spec_accepted = 0;
    double draft_ms_tot = 0.0, verify_ms_tot = 0.0, commit_ms_tot = 0.0;
    if (d_moe_spec_stats_) {
        CHECK_CUDA(cudaMemsetAsync(d_moe_spec_stats_, 0, 3 * sizeof(unsigned long long), stream_));
    }
    int64_t blk_ids[8];
    int64_t draft_7[7];
    float draft_conf[7];
    float draft_q[7 * 16];
    MoESpecDeviceCfg h_ms{};
    const int sv = opts_.dflash2_shortlist_size;
    float alpha_ema = 0.85f; // online acceptance calibration for adaptive M* in {3, 5, 8}

    auto flush_pending_commit_timing = [&]() {
        if (commit_in_flight_) {
            CHECK_CUDA(cudaEventSynchronize(ev_commit_done_));
            float cms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&cms, ev_commit0_, ev_commit1_));
            commit_ms_tot += (double)cms;
            commit_in_flight_ = false;
        }
    };

    auto choose_adaptive_verify_m = [&](const float* conf, int max_m) -> int {
        if (!opts_.dflash2_adaptive_verify || max_m < 8) {
            if (max_m >= 8) return 8;
            if (max_m >= 5) return 5;
            if (max_m >= 3) return 3;
            return 1;
        }
        const float t_draft = opts_.dflash2_shortlist ? t_draft_ema_shortlist_ : t_draft_ema_full_;
        const float t_ver[3] = {t_ver_ema_[0], t_ver_ema_[1], t_ver_ema_[2]}; // Online EMA calibrated L4 verify ms for M in {3, 5, 8}
        int best_m = 8;
        float best_rate = -1.0f;
        for (int ci = 0; ci < 3; ++ci) {
            int M = ADAPT_VERIFY_M[ci];
            if (M > max_m) continue;
            float exp_acc = 1.0f;
            float p_cum = 1.0f;
            for (int k = 0; k < M - 1; ++k) {
                p_cum *= std::min(1.0f, std::max(0.0f, alpha_ema * conf[k]));
                exp_acc += p_cum;
            }
            float rate = exp_acc / (t_draft + t_ver[ci]);
            if (rate > best_rate) {
                best_rate = rate;
                best_m = M;
            }
        }
        return best_m;
    };

    auto td0 = std::chrono::steady_clock::now();
    while (!aborted && (int)generated.size() < max_new_tokens) {
        if (is_stop_token((int64_t)next_tok, stop_on_eos, cfg_.eos_token_id, extra_stop_ids)) break;
        if (pos_ >= opts_.max_seq_len) break;
        const int rem_seq = opts_.max_seq_len - pos_;
        const int rem_gen = max_new_tokens - (int)generated.size();
        if (rem_seq < 3 || rem_gen <= 1) {
            if (commit_in_flight_) {
                CHECK_CUDA(cudaStreamWaitEvent(stream_, ev_commit_done_, 0));
            }
            int64_t tid = (int64_t)next_tok;
            int pos_before = pos_;
            forward_chunk(&tid, 1, true, -1, nullptr, nullptr, false, false, false);
            if (qsa_paged_active_) {
                mirror_all_paged_kv(pos_before, 1, stream_);
            }
            committed_tokens_.push_back(tid);
            if (stochastic) {
                next_tok = sample_from_current_logits(*sample_params, rng_state);
                flush_pending_commit_timing();
            } else {
                CHECK_CUDA(cudaStreamSynchronize(stream_));
                flush_pending_commit_timing();
                next_tok = *h_argmax_pinned_;
            }
            generated.push_back((int64_t)next_tok);
            if (on_token && !on_token((int64_t)next_tok)) aborted = true;
            continue;
        }

        // --- A. DFlash2 parallel 7-token draft pass ---
        // Overlap commit_stream_ GDDR6 writes ONLY when L2-pinned shortlist is active (eliminates Full 248K contention!).
        auto d0 = std::chrono::steady_clock::now();
        if (commit_in_flight_ && !opts_.dflash2_shortlist && !opts_.overlap_commit_full_head) {
            CHECK_CUDA(cudaStreamWaitEvent(stream_, ev_commit_done_, 0));
        }
        blk_ids[0] = (int64_t)next_tok;
        for (int k = 1; k < 8; ++k) blk_ids[k] = df_cfg_.mask_token_id;
        if (opts_.dflash2_shortlist) {
            update_shortlist_tokens(&blk_ids[0], 1);
        }

        if (opts_.use_cuda_graph && active_layers_ == cfg_.num_hidden_layers) {
            build_and_launch_draft_graph(blk_ids);
        } else {
            host_tables_.gather_embed_only(blk_ids, 8, s_df_embed_, stream_);
            launch_dflash2_draft_block(
                s_df_embed_, dflash2_, df_k_rings_.data(), df_v_rings_.data(),
                s_df_x_, s_df_xc_, s_df_coeff_, s_df_q_, s_df_k_, s_df_v_,
                s_df_g_, s_df_u_, s_df_pred_h_, pos_, stream_,
                s_qsa_part_m_, s_qsa_part_l_, s_qsa_part_o_, nullptr,
                s_df_qkv_, s_df_gu_);
            if (opts_.dflash2_shortlist) {
                if (opts_.dflash2_shortlist_nvfp4 && d_shortlist_nvfp4_ != nullptr) {
                    launch_lm_head_nvfp4_batch(s_df_pred_h_, d_shortlist_nvfp4_, d_shortlist_s_,
                                               s_logits_, 7, sv, cfg_.hidden_size, stream_);
                } else {
                    launch_lm_head_fp8_batch(s_df_pred_h_, d_shortlist_w_, d_shortlist_s_,
                                             s_logits_, 7, sv, cfg_.hidden_size, stream_, /*evict_first=*/false);
                }
                launch_topk_logits_batch(s_logits_, d_shortlist_map_, s_df_cand_ids_, s_df_cand_vals_,
                                         7, sv, 16, stream_, s_df_tk_ids_, s_df_tk_vals_);
            } else {
                launch_lm_head_fp8_batch(s_df_pred_h_, weights_.lm_head_fp8_w, weights_.lm_head_fp8_scale,
                                         s_logits_, 7, cfg_.vocab_size, cfg_.hidden_size, stream_, /*evict_first=*/true);
                launch_topk_logits_batch(s_logits_, nullptr, s_df_cand_ids_, s_df_cand_vals_,
                                         7, cfg_.vocab_size, 16, stream_, s_df_tk_ids_, s_df_tk_vals_);
            }
            launch_gemm_bf16_f32out(s_df_pred_h_, dflash2_.selector_hidden_proj, s_df_sel_h_,
                                    7, df_cfg_.selector_rank, cfg_.hidden_size, stream_);
            CHECK_CUDA(cudaMemcpyAsync(h_df_cand_ids_,  s_df_cand_ids_,  7 * 16 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
            CHECK_CUDA(cudaMemcpyAsync(h_df_cand_vals_, s_df_cand_vals_, 7 * 16 * sizeof(float),   cudaMemcpyDeviceToHost, stream_));
            CHECK_CUDA(cudaMemcpyAsync(h_df_sel_h_,     s_df_sel_h_,     7 * 256 * sizeof(float),  cudaMemcpyDeviceToHost, stream_));
        }
        CHECK_CUDA(cudaStreamSynchronize(stream_));

        if (stochastic) {
            dflash2_selector_sample_walk_cpu(
                dflash2_, (int64_t)next_tok, h_df_cand_ids_, h_df_cand_vals_, h_df_sel_h_,
                sample_params->temperature, sample_params->top_p, sample_params->top_k, rng_state,
                draft_7, draft_q, draft_conf);
        } else {
            dflash2_selector_greedy_walk_cpu(
                dflash2_, (int64_t)next_tok, h_df_cand_ids_, h_df_cand_vals_, h_df_sel_h_,
                draft_7, draft_conf);
        }
        for (int k = 0; k < 7; ++k) blk_ids[k + 1] = draft_7[k];
        const int verify_m = choose_adaptive_verify_m(draft_conf, rem_seq);
        auto d1 = std::chrono::steady_clock::now();
        double draft_step_ms = std::chrono::duration<double, std::milli>(d1 - d0).count();
        draft_ms_tot += draft_step_ms;
        {
            float clamped_d = std::min(20.0f, std::max(0.5f, (float)draft_step_ms));
            float& d_ema = opts_.dflash2_shortlist ? t_draft_ema_shortlist_ : t_draft_ema_full_;
            d_ema = 0.85f * d_ema + 0.15f * clamped_d;
        }

        // --- B. Target M* in {3, 5, 8} read-only verify pass (wait on async commit_stream_ first!) ---
        auto v0 = std::chrono::steady_clock::now();
        if (commit_in_flight_) {
            CHECK_CUDA(cudaStreamWaitEvent(stream_, ev_commit_done_, 0));
        }
        // Upload 40-byte MoE-Spec device config async (CUDA-Graph safe, 0 recapture, budget=0 -> 100% exact!)
        if (d_moe_spec_cfg_) {
            h_ms = MoESpecDeviceCfg{};
            h_ms.budget = opts_.moe_spec_budget;
            h_ms.slot_weight[0] = 1.0f;
            float p_cum = 1.0f;
            int auto_exact = 1;
            for (int k = 1; k < verify_m; ++k) {
                p_cum *= std::min(1.0f, std::max(0.0f, alpha_ema * draft_conf[k - 1]));
                h_ms.slot_weight[k] = std::max(0.05f, p_cum);
                if (opts_.moe_spec_exact_slots == 0 && p_cum >= opts_.moe_spec_conf_thresh) {
                    auto_exact = k + 1;
                }
            }
            for (int k = verify_m; k < 8; ++k) h_ms.slot_weight[k] = 0.0f;
            h_ms.exact_slots = (opts_.moe_spec_exact_slots > 0)
                                   ? std::min(verify_m, opts_.moe_spec_exact_slots)
                                   : auto_exact;
            CHECK_CUDA(cudaMemcpyAsync(d_moe_spec_cfg_, &h_ms, sizeof(MoESpecDeviceCfg), cudaMemcpyHostToDevice, stream_));
        }
        bool can_graph_ver = opts_.use_cuda_graph && active_layers_ == cfg_.num_hidden_layers &&
                             (verify_m == 3 || verify_m == 5 || verify_m == 8) &&
                             (!qsa_paged_active_ || std::max(qsa_high_water_g_, (pos_ + verify_m - 1) >> 2) < qsa_hot_groups_);
        if (can_graph_ver) {
            build_and_launch_verify_graph(blk_ids, verify_m);
        } else {
            forward_chunk(blk_ids, verify_m, true, -1, nullptr, nullptr, true, true, true);
        }
        if (stochastic) {
            launch_topk_logits_batch(s_logits_, nullptr, s_samp_ids_, s_samp_vals_,
                                     verify_m, cfg_.vocab_size, samp_K, stream_, s_samp_part_ids_, s_samp_part_vals_);
            CHECK_CUDA(cudaMemcpyAsync(h_samp_ids_,  s_samp_ids_,  (size_t)verify_m * samp_K * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
            CHECK_CUDA(cudaMemcpyAsync(h_samp_vals_, s_samp_vals_, (size_t)verify_m * samp_K * sizeof(float),   cudaMemcpyDeviceToHost, stream_));
        }
        CHECK_CUDA(cudaStreamSynchronize(stream_));
        flush_pending_commit_timing();
        auto v1 = std::chrono::steady_clock::now();
        double verify_step_ms = std::chrono::duration<double, std::milli>(v1 - v0).count();
        verify_ms_tot += verify_step_ms;
        if (verify_m == 3 || verify_m == 5 || verify_m == 8) {
            int vi = (verify_m == 3) ? 0 : ((verify_m == 5) ? 1 : 2);
            float clamped_v = std::min(80.0f, std::max(5.0f, (float)verify_step_ms));
            t_ver_ema_[vi] = 0.85f * t_ver_ema_[vi] + 0.15f * clamped_v;
        }

        int accepted = 1;
        int32_t bonus_tok = 0;
        if (stochastic) {
            float p_row[64];
            float r_row[64];
            int keep = 0;
            bool rejected = false;
            for (int k = 0; k < verify_m - 1; ++k) {
                build_target_probs(k, p_row, keep);
                const int32_t dtok = (int32_t)draft_7[k];
                const int32_t* pids = h_samp_ids_ + k * samp_K;
                float p_d = 0.0f;
                for (int i = 0; i < keep; ++i) {
                    if (pids[i] == dtok) { p_d = p_row[i]; break; }
                }
                const float q_d = lookup_q(k, dtok, draft_q);
                const double u = next_u01();
                if (q_d > 0.0f && u * (double)q_d < (double)p_d) {
                    ++accepted;
                } else {
                    double r_sum = 0.0;
                    for (int i = 0; i < keep; ++i) {
                        float q_i = lookup_q(k, pids[i], draft_q);
                        float diff = p_row[i] - q_i;
                        r_row[i] = (diff > 0.0f) ? diff : 0.0f;
                        r_sum += r_row[i];
                    }
                    bonus_tok = (r_sum > 1e-12) ? sample_discrete(pids, r_row, keep)
                                                : sample_discrete(pids, p_row, keep);
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                build_target_probs(verify_m - 1, p_row, keep);
                bonus_tok = sample_discrete(h_samp_ids_ + (verify_m - 1) * samp_K, p_row, keep);
            }
        } else {
            while (accepted < verify_m && h_argmax_pinned_[accepted - 1] == (int32_t)draft_7[accepted - 1]) {
                ++accepted;
            }
            bonus_tok = h_argmax_pinned_[accepted - 1];
        }

        // Update online acceptance calibration EMA for adaptive M*
        {
            float pred_raw = 1.0f;
            float p_cum = 1.0f;
            for (int k = 0; k < verify_m - 1; ++k) {
                p_cum *= draft_conf[k];
                pred_raw += p_cum;
            }
            float obs_ratio = std::min(1.0f, std::max(0.45f, (float)accepted / std::max(1.0f, pred_raw)));
            alpha_ema = 0.85f * alpha_ema + 0.15f * obs_ratio;
        }

        // --- C. Exact state commit: DFlash2 ctx_kv on stream_, GDN/PLE/QSA commit overlapped on commit_stream_! ---
        int64_t p2, p1;
        host_tables_.get_prev_context(p2, p1);
        for (int i = 0; i < accepted; ++i) { p2 = p1; p1 = blk_ids[i]; }
        host_tables_.set_prev_context(p2, p1);
        committed_tokens_.insert(committed_tokens_.end(), blk_ids, blk_ids + accepted);

        launch_dflash2_materialize_ctx_kv(
            s_aux_hidden_, dflash2_, df_k_rings_.data(), df_v_rings_.data(),
            s_df_x_, s_df_k_, s_df_v_, accepted, pos_, stream_, opts_.fp8_tc_prefill, &fp8_sc);
        if (!d_pos_dirty_) {
            inc_pos_kernel<<<1, 1, 0, stream_>>>(d_pos_, accepted);
            CHECK_CUDA(cudaGetLastError());
        }

        CHECK_CUDA(cudaEventRecord(ev_commit0_, commit_stream_));
        launch_gdn_commit_batch(
            s_ver_gdn_pre_, s_ver_gdn_post_, s_ver_gdn_a_, s_ver_gdn_b_,
            d_gdn_conv_ptrs_, d_gdn_A_ptrs_, d_gdn_dt_ptrs_, d_gdn_state_ptrs_,
            (int)gdn_recurrent_states_.size(), accepted, 8, commit_stream_);
        if (!opts_.skip_engram && active_layers_ > cfg_.ple_layer_idx) {
            launch_ple_conv_commit(s_ver_ple_gn_, ple_conv_state_, accepted, cfg_.hc_hidden_size(), commit_stream_);
        }
        launch_qsa_idx_tail_commit_batch(
            s_ver_idx_raw_, d_qsa_knorm_ptrs_, d_qsa_tail_ptrs_, d_qsa_cache_ptrs_, d_qsa_scale_ptrs_,
            (int)qsa_idx_k_caches_.size(), accepted, 8, pos_,
            cfg_.rotary_dim(), cfg_.rope_theta, cfg_.rms_norm_eps, commit_stream_);
        if (qsa_paged_active_) {
            mirror_all_paged_kv(pos_, accepted, commit_stream_);
        }
        CHECK_CUDA(cudaEventRecord(ev_commit1_, commit_stream_));
        CHECK_CUDA(cudaEventRecord(ev_commit_done_, commit_stream_));
        commit_in_flight_ = true;
        pos_ += accepted;

        ++spec_steps;
        spec_accepted += accepted;

        // Append accepted draft tokens + bonus token (firing streaming callback on each!)
        bool hit_stop = false;
        for (int i = 1; i < accepted && (int)generated.size() < max_new_tokens; ++i) {
            int64_t tok = draft_7[i - 1];
            generated.push_back(tok);
            if (on_token && !on_token(tok)) { aborted = true; break; }
            if (is_stop_token(tok, stop_on_eos, cfg_.eos_token_id, extra_stop_ids)) {
                next_tok = (int32_t)tok;
                hit_stop = true;
                break;
            }
        }
        if (!aborted && !hit_stop && (int)generated.size() < max_new_tokens) {
            generated.push_back((int64_t)bonus_tok);
            next_tok = bonus_tok;
            if (on_token && !on_token((int64_t)bonus_tok)) aborted = true;
        }
    }
    flush_pending_commit_timing();
    auto td1 = std::chrono::steady_clock::now();

    if (timing) {
        timing->prefill_ms = prefill_ms;
        timing->prefill_tokens = total_p - reuse_prefix;
        timing->decode_ms_total = std::chrono::duration<double, std::milli>(td1 - td0).count();
        timing->decode_tokens = std::max(0, (int)generated.size() - 1);
        timing->spec_steps = spec_steps;
        timing->spec_accepted_total = spec_accepted;
        timing->spec_draft_ms = draft_ms_tot;
        timing->spec_verify_ms = verify_ms_tot;
        timing->spec_commit_ms = commit_ms_tot;
        if (d_moe_spec_stats_ && spec_steps > 0) {
            unsigned long long h_ms_stats[3] = {0, 0, 0};
            CHECK_CUDA(cudaMemcpy(h_ms_stats, d_moe_spec_stats_, sizeof(h_ms_stats), cudaMemcpyDeviceToHost));
            if (h_ms_stats[2] > 0) {
                timing->moe_spec_avg_active_experts = (double)h_ms_stats[0] / (double)h_ms_stats[2];
                timing->moe_spec_avg_total_experts  = (double)h_ms_stats[1] / (double)h_ms_stats[2];
            }
        }
        size_t fb = 0, tb = 0; CHECK_CU(cuMemGetInfo(&fb, &tb));
        timing->vram_free_mib = fb / 1048576; timing->vram_used_mib = (tb - fb) / 1048576;
    }
    return generated;
}

std::vector<int64_t> Qwen4Runner::generate(
    const std::vector<int64_t>& prompt_ids,
    const SamplingParams& params,
    StepTiming* timing,
    const TokenCallback& on_token)
{
    const bool greedy = (params.temperature <= 0.0f);
    if (dflash2_enabled_) {
        return generate_greedy_dflash2(
            prompt_ids, params.max_new_tokens, timing, params.stop_on_eos, &params.stop_token_ids, on_token,
            greedy ? nullptr : &params);
    }

    std::vector<int64_t> generated;
    if (prompt_ids.empty()) {
        reset();
        return generated;
    }
    if ((int)prompt_ids.size() > opts_.max_seq_len) {
        throw std::invalid_argument(
            "[runner] Prompt length " + std::to_string(prompt_ids.size()) +
            " exceeds max_seq_len=" + std::to_string(opts_.max_seq_len));
    }
    if (params.max_new_tokens < 0) {
        throw std::invalid_argument("[runner] max_new_tokens must be >= 0");
    }

    int reuse_prefix = 0;
    if (!committed_tokens_.empty() &&
        committed_tokens_.size() < prompt_ids.size() &&
        pos_ == (int)committed_tokens_.size() &&
        std::equal(committed_tokens_.begin(), committed_tokens_.end(), prompt_ids.begin())) {
        reuse_prefix = (int)committed_tokens_.size();
    } else {
        reset();
    }

    uint64_t rng_state = params.seed;
    auto tp0 = std::chrono::steady_clock::now();
    int32_t argmax_tok = forward_tokens(
        prompt_ids.data() + reuse_prefix, (int)prompt_ids.size() - reuse_prefix, true, -1, nullptr);
    int32_t next_tok = (greedy || argmax_tok < 0) ? argmax_tok : sample_from_current_logits(params, rng_state);
    auto tp1 = std::chrono::steady_clock::now();
    double prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

    if (params.max_new_tokens <= 0 || next_tok < 0) {
        if (timing) {
            timing->prefill_ms = prefill_ms;
            timing->prefill_tokens = (int)prompt_ids.size() - reuse_prefix;
            size_t fb = 0, tb = 0; CHECK_CU(cuMemGetInfo(&fb, &tb));
            timing->vram_free_mib = fb / 1048576; timing->vram_used_mib = (tb - fb) / 1048576;
        }
        return generated;
    }

    generated.push_back((int64_t)next_tok);
    bool aborted = (on_token && !on_token((int64_t)next_tok));

    auto td0 = std::chrono::steady_clock::now();
    for (int step = 1; !aborted && step < params.max_new_tokens; ++step) {
        if (is_stop_token((int64_t)next_tok, params.stop_on_eos, cfg_.eos_token_id, &params.stop_token_ids)) break;
        if (pos_ >= opts_.max_seq_len) break;

        int64_t t_id = (int64_t)next_tok;
        bool can_graph_m1 = opts_.use_cuda_graph && active_layers_ == cfg_.num_hidden_layers &&
                            (!qsa_paged_active_ || std::max(qsa_high_water_g_, pos_ >> 2) < qsa_hot_groups_);
        if (can_graph_m1) {
            build_and_launch_decode_graph(t_id);
        } else {
            int pos_before = pos_;
            forward_chunk(&t_id, 1, true, -1, nullptr, nullptr, false, false, false);
            if (qsa_paged_active_) {
                mirror_all_paged_kv(pos_before, 1, stream_);
            }
        }
        committed_tokens_.push_back(t_id);

        if (greedy) {
            CHECK_CUDA(cudaStreamSynchronize(stream_));
            next_tok = *h_argmax_pinned_;
        } else {
            next_tok = sample_from_current_logits(params, rng_state);
        }
        generated.push_back((int64_t)next_tok);
        if (on_token && !on_token((int64_t)next_tok)) aborted = true;
    }
    auto td1 = std::chrono::steady_clock::now();

    if (timing) {
        timing->prefill_ms = prefill_ms;
        timing->prefill_tokens = (int)prompt_ids.size() - reuse_prefix;
        timing->decode_ms_total = std::chrono::duration<double, std::milli>(td1 - td0).count();
        timing->decode_tokens = std::max(0, (int)generated.size() - 1);
        size_t fb = 0, tb = 0; CHECK_CU(cuMemGetInfo(&fb, &tb));
        timing->vram_free_mib = fb / 1048576; timing->vram_used_mib = (tb - fb) / 1048576;
    }
    return generated;
}

std::vector<int64_t> Qwen4Runner::generate_greedy(
    const std::vector<int64_t>& prompt_ids,
    int max_new_tokens,
    StepTiming* timing,
    bool stop_on_eos,
    int dump_layer,
    std::vector<float>* dump_out)
{
    if (dump_layer < 0 && dump_out == nullptr) {
        SamplingParams sp;
        sp.max_new_tokens = max_new_tokens;
        sp.temperature = 0.0f;
        sp.stop_on_eos = stop_on_eos;
        return generate(prompt_ids, sp, timing, nullptr);
    }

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
            size_t fb = 0, tb = 0;
            CHECK_CU(cuMemGetInfo(&fb, &tb));
            timing->vram_free_mib = fb / (1024 * 1024);
            timing->vram_used_mib = (tb - fb) / (1024 * 1024);
        }
        return generated;
    }

    generated.push_back((int64_t)next_tok);

    auto td0 = std::chrono::steady_clock::now();
    for (int step = 1; step < max_new_tokens; ++step) {
        if (stop_on_eos && next_tok == cfg_.eos_token_id) break;
        if (pos_ >= opts_.max_seq_len) break;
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
