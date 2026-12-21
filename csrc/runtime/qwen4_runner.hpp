// csrc/runtime/qwen4_runner.hpp
// Bare-metal zero-PyTorch Qwen4-35B-A3B inference runtime on Google Colab NVIDIA L4 (sm_89).
#pragma once

#include "../core/cuda_utils.cuh"
#include "../core/dflash2_weights.hpp"
#include "../core/model_config.hpp"
#include "../core/qwen4_weights.hpp"
#include "../core/vram_slab.cuh"
#include "../host/host_tables.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace l4 {

struct MoEExpertTask;
struct MoESpecDeviceCfg;
struct NVFP4KVGroup;
struct NVFP4ShortlistRow;

struct RunnerOptions {
    int max_seq_len = 8192;
    int max_prefill_chunk = 512;
    bool fp8_lm_head = true;
    bool fp8_mhc = true;           // On-the-fly FP8 mHC (81 matrices: 648 -> 324 MiB, -1.24 ms/tok!)
    bool fp8_tc_prefill = true;    // Native sm_89 mma.sync.m16n8k32.f32.e4m3.e4m3.f32 prefill
    bool nvfp4_kv = false;         // Native NVFP4 block-16 QSA KV cache (3.56x smaller KV!)
    bool fp8_idx_k = true;         // Compact FP8 E4M3 per-group scaled QSA Indexer keys (330 MiB @ 1M ctx!)
    int  kv_vram_tokens = 0;       // Two-Tier NVFP4 KV Tier-1 VRAM budget (0=auto: flat if fits, else 2-tier!)
    bool use_cuda_graph = true;    // Capture M=1 decode, M=8 verify & M=8 draft into CUDA Graphs!
    int max_layers = -1;           // -1 = all 40 layers
    bool skip_engram = false;
    bool verbose = true;

    // Optional DFlash2 block-diffusion speculative decoding
    std::string dflash2_dir;
    bool dflash2_fp8 = true;       // Quantize DFlash2 dense backbone to FP8 (255 MiB vs 510 MiB!)
    bool dflash2_shortlist = false;// Dynamic+Freq L2-pinned shortlist (EVICT_FIRST=false)
    bool dflash2_shortlist_nvfp4 = true; // true = NVFP4-28K (31.50 MiB <= 33 MiB L2), false = FP8-16K
    int dflash2_shortlist_size = 16384;  // Auto-promoted to 28672 when dflash2_shortlist_nvfp4=true
    bool dflash2_adaptive_verify = true; // Confidence-guided adaptive verify M* in {3, 5, 8} (100% exact!)
    bool dflash2_tap_hc_mean = false; // false = attn_in_next [20,24,28,32,36]; true = mean(4 HC) post [19,23,27,31,35]
    bool overlap_commit_full_head = false; // false = wait ev_commit_done_ before draft_graph when Full 248K head is active

    // Milestone 4C.2 exact sm_89 toggles (measured defaults on live L4!)
    bool use_side_stream = false;  // Default OFF: fork-join adds +0.60 ms/step event sync overhead at M=8 on saturated GDDR6
    bool use_gdn_tc = false;       // Default OFF: sequential FP32 register GDN beats 48KiB-SMEM chunk32 TC by 1.33-1.50x on L4!
    bool use_qsa_fa2 = true;       // Default ON: BF16 TC FlashAttention-2 QSA prefill (M > 8: 3.70x-4.74x speedup!)

    // Opt-in MoE-Spec tail-budgeting for M=2..8 speculative verify (Milestone 4D Priority 1; default 0 = OFF/exact!)
    int moe_spec_budget = 0;         // 0 = OFF (100% exact); >0 (e.g. 24, 32, 40) = max unique experts/layer
    int moe_spec_exact_slots = 1;    // >= 1 fixed exact prefix slots (Token 0 always exact); 0 = auto confidence-gated
    float moe_spec_conf_thresh = 0.70f; // Cumulative DFlash2 confidence threshold when moe_spec_exact_slots == 0

    // Zero-disk HTTP streaming loader options (used automatically when model_dir/dflash2_dir is an HF repo or URL)
    int http_streams = 12;
    std::string hf_token;          // Optional HF Bearer token (defaults to HF_TOKEN env var; never printed)
};

struct SamplingParams {
    int max_new_tokens = 256;
    float temperature = 0.0f;      // 0.0 = exact greedy (enables DFlash2 fast path!)
    float top_p = 1.0f;            // nucleus threshold in (0, 1]
    int top_k = 20;                // GPU top-K pool (1..64; 0 -> 64)
    uint64_t seed = 42;
    bool stop_on_eos = true;
    std::vector<int64_t> stop_token_ids; // extra stop token IDs (e.g. Qwen4 <|im_end|>=248046, <|endoftext|>=248044)
};

// Streaming callback invoked immediately on each emitted token; return false to abort generation early.
using TokenCallback = std::function<bool(int64_t token_id)>;

struct StepTiming {
    double prefill_ms = 0.0;
    double decode_ms_total = 0.0;
    int prefill_tokens = 0;
    int decode_tokens = 0;
    size_t vram_used_mib = 0;
    size_t vram_free_mib = 0;

    // Speculative decoding telemetry (populated when dflash2_dir is active)
    int spec_steps = 0;
    int spec_accepted_total = 0;
    double spec_draft_ms = 0.0;
    double spec_verify_ms = 0.0;
    double spec_commit_ms = 0.0;
    double moe_spec_avg_active_experts = 0.0;
    double moe_spec_avg_total_experts = 0.0;
};

class Qwen4Runner {
public:
    Qwen4Runner() = default;
    ~Qwen4Runner() { release(); }

    Qwen4Runner(const Qwen4Runner&) = delete;
    Qwen4Runner& operator=(const Qwen4Runner&) = delete;

    void load(const std::string& model_dir, const RunnerOptions& opts = {});
    void release();
    void reset();

    int32_t forward_tokens(
        const int64_t* tokens,
        int num_tokens,
        bool compute_logits = true,
        int dump_layer = -1,
        std::vector<float>* dump_out = nullptr);

    void copy_logits(std::vector<float>& out_logits) const;

    std::vector<int64_t> generate_greedy(
        const std::vector<int64_t>& prompt_ids,
        int max_new_tokens,
        StepTiming* timing = nullptr,
        bool stop_on_eos = true,
        int dump_layer = -1,
        std::vector<float>* dump_out = nullptr);

    // Unified streaming generation API (supports greedy DFlash2, M=1 CUDA Graph, GPU top-k/top-p sampling,
    // custom stop_token_ids, and real-time per-token callback with early abort).
    std::vector<int64_t> generate(
        const std::vector<int64_t>& prompt_ids,
        const SamplingParams& params,
        StepTiming* timing = nullptr,
        const TokenCallback& on_token = nullptr);

    int current_pos() const { return pos_; }
    const Qwen4Config& config() const { return cfg_; }
    const StaticVramSlab& slab() const { return slab_; }
    bool has_dflash2() const { return dflash2_enabled_; }
    bool is_paged_kv() const { return qsa_paged_active_; }
    int paged_hot_tokens() const { return qsa_hot_groups_ * 4; }
    bool has_shortlist_buffers() const { return d_shortlist_w_ != nullptr || d_shortlist_nvfp4_ != nullptr; }

    // In-process runtime A/B toggles (keep 40 GiB weights resident in VRAM across variants!)
    void set_dflash2_enabled(bool on);
    void set_dflash2_adaptive_verify(bool on) { opts_.dflash2_adaptive_verify = on; }
    void set_dflash2_shortlist(bool on);
    void set_use_cuda_graph(bool on) { opts_.use_cuda_graph = on; }
    void set_use_side_stream(bool on);
    void set_use_gdn_tc(bool on) { opts_.use_gdn_tc = on; }
    void set_use_qsa_fa2(bool on) { opts_.use_qsa_fa2 = on; }
    void set_overlap_commit_full_head(bool on) { opts_.overlap_commit_full_head = on; }
    void set_moe_spec_budget(int budget, int exact_slots = 1, float conf_thresh = 0.70f) {
        opts_.moe_spec_budget = (budget > 0) ? budget : 0;
        opts_.moe_spec_exact_slots = (exact_slots >= 0) ? exact_slots : 1;
        opts_.moe_spec_conf_thresh = conf_thresh;
    }

    // 1-slot Host-RAM prefix checkpoint (~72 MiB Host RAM, +0 MiB VRAM, < 5 ms async restore!)
    void save_prefix_checkpoint();
    bool restore_prefix_checkpoint();
    bool has_prefix_checkpoint() const { return checkpoint_.valid; }
    const std::vector<int64_t>& committed_tokens() const { return committed_tokens_; }

private:
    static constexpr int ADAPT_VERIFY_M[3] = {3, 5, 8};

    void forward_chunk(
        const int64_t* tokens,
        int M,
        bool compute_logits,
        int dump_layer,
        std::vector<float>* dump_out,
        const int32_t* d_pos_ptr = nullptr,
        bool verify_readonly = false,
        bool capture_aux = false,
        bool logits_all_rows = false);

    void build_and_launch_decode_graph(int64_t token_id);
    void build_and_launch_draft_graph(const int64_t* blk_ids);
    void build_and_launch_verify_graph(const int64_t* blk_ids, int verify_m);
    void mirror_all_paged_kv(int pos_start, int n_tokens, cudaStream_t s);
    void init_dynamic_shortlist();
    void update_shortlist_tokens(const int64_t* toks, int n);
    void wait_commit_stream();
    std::vector<int64_t> generate_greedy_dflash2(
        const std::vector<int64_t>& prompt_ids,
        int max_new_tokens,
        StepTiming* timing,
        bool stop_on_eos,
        const std::vector<int64_t>* extra_stop_ids = nullptr,
        const TokenCallback& on_token = nullptr,
        const SamplingParams* sample_params = nullptr);

    int32_t sample_from_current_logits(const SamplingParams& params, uint64_t& rng_state);

    Qwen4Config cfg_;
    DFlash2Config df_cfg_;
    RunnerOptions opts_;
    int active_layers_ = 40;
    int pos_ = 0;
    bool d_pos_dirty_ = true;
    bool dflash2_loaded_ = false;
    bool dflash2_enabled_ = false;

    StaticVramSlab slab_;
    Qwen4Weights weights_;
    DFlash2Weights dflash2_;
    HostTableEngine host_tables_;
    cudaStream_t stream_ = nullptr;
    cudaStream_t commit_stream_ = nullptr;
    cudaStream_t side_stream_ = nullptr;
    bool commit_in_flight_ = false;

    // Online EMA cost calibration for adaptive verify M* in {3, 5, 8} (seeded from M4 Colab L4 measurements)
    float t_draft_ema_shortlist_ = 2.6f;
    float t_draft_ema_full_ = 5.0f;
    float t_ver_ema_[3] = {19.9f, 23.4f, 29.5f};

    // CUDA Graphs for M=1 decode, M=8 DFlash2 draft, and M in {3, 5, 8} read-only verify
    cudaGraph_t decode_graph_ = nullptr;
    cudaGraphExec_t decode_graph_exec_ = nullptr;
    cudaGraph_t draft_graph_ = nullptr;
    cudaGraphExec_t draft_graph_exec_ = nullptr;
    cudaGraph_t verify_graph_[3] = {nullptr, nullptr, nullptr};
    cudaGraphExec_t verify_graph_exec_[3] = {nullptr, nullptr, nullptr};
    int32_t* d_pos_ = nullptr;
    cudaEvent_t ev_commit0_ = nullptr;
    cudaEvent_t ev_commit1_ = nullptr;
    cudaEvent_t ev_commit_done_ = nullptr;
    cudaEvent_t ev_fork_ = nullptr;
    cudaEvent_t ev_join_ = nullptr;
    int qsa_high_water_g_ = -1; // Monotonic max paged KV group ever written (P0-1 fix)

    // Persistent sequence state buffers (all inside StaticVramSlab!)
    std::vector<float*> gdn_recurrent_states_;
    std::vector<__nv_bfloat16*> gdn_conv_states_;
    __nv_bfloat16* ple_conv_state_ = nullptr;
    std::vector<void*> qsa_k_caches_;
    std::vector<uint8_t*> qsa_k_scales_;
    std::vector<void*> qsa_v_caches_;
    std::vector<uint8_t*> qsa_v_scales_;
    std::vector<void*> qsa_idx_k_caches_;
    std::vector<float*> qsa_idx_k_scales_;
    std::vector<__nv_bfloat16*> qsa_idx_k_tails_;
    std::vector<__nv_bfloat16*> df_k_rings_;
    std::vector<__nv_bfloat16*> df_v_rings_;
    size_t state_region_offset_ = 0;
    size_t state_region_bytes_ = 0;

    // Two-Tier 1M-Token Paged NVFP4 QSA KV pool (Tier-1 VRAM hot ring + Tier-2 HugePage Host RAM)
    bool qsa_paged_active_ = false;
    int qsa_hot_groups_ = 0;
    static constexpr int QSA_MAX_COLD_GROUPS = 4096; // 8 x 512 worst-case verify (9.0 MiB shared!)
    std::vector<NVFP4KVGroup*> qsa_hot_rings_;
    std::vector<HostBuffer<NVFP4KVGroup>> qsa_host_kv_;
    NVFP4KVGroup* s_cold_stage_dev_ = nullptr;
    NVFP4KVGroup* h_cold_stage_pin_ = nullptr;
    int32_t* h_qsa_sel_pin_ = nullptr;
    int32_t* h_qsa_map_pin_ = nullptr;
    int32_t* s_qsa_map_dev_ = nullptr;
    std::vector<int32_t> h_cold_seen_;
    std::vector<int32_t> h_cold_list_;

    // Static activation scratchpad
    __nv_bfloat16* s_embed_ = nullptr;
    __nv_bfloat16* s_ple_emb_ = nullptr;
    __nv_bfloat16* s_hyper_ = nullptr;
    __nv_bfloat16* s_mixed_ = nullptr;
    __nv_bfloat16* s_block_out_ = nullptr;
    float*         s_inject_w_ = nullptr;
    __nv_bfloat16* s_bank0_ = nullptr;
    __nv_bfloat16* s_bank1_ = nullptr;
    __nv_bfloat16* s_bank2_ = nullptr;
    __nv_bfloat16* s_bank3_ = nullptr;
    __nv_bfloat16* s_qsa_k_tmp_ = nullptr;
    __nv_bfloat16* s_qsa_v_tmp_ = nullptr;
    float*         s_qsa_part_m_ = nullptr;
    float*         s_qsa_part_l_ = nullptr;
    float*         s_qsa_part_o_ = nullptr;

    float*         s_gdn_a_ = nullptr;
    float*         s_gdn_b_ = nullptr;
    float*         s_idx_scores_ = nullptr;
    int32_t*       s_sel_groups_ = nullptr;

    // MoE scratchpad
    float*         s_router_logits_ = nullptr;
    int32_t*       s_topk_ids_ = nullptr;
    float*         s_topk_weights_ = nullptr;
    float*         s_shared_gate_ = nullptr;
    __nv_bfloat16* s_pair_gu_ = nullptr;
    __nv_bfloat16* s_pair_inter_ = nullptr;
    __nv_bfloat16* s_pair_down_ = nullptr;
    MoEExpertTask* s_moe_tasks_ = nullptr;
    int32_t*       s_sorted_toks_ = nullptr;
    int32_t*       s_sorted_pairs_ = nullptr;
    float*         s_sorted_wts_ = nullptr;
    int32_t*       s_num_tasks_ = nullptr;
    MoESpecDeviceCfg* d_moe_spec_cfg_ = nullptr;
    float*         s_moe_eff_weights_ = nullptr;
    unsigned long long* d_moe_spec_stats_ = nullptr;

    // Logits & argmax (sized for 8 rows when DFlash2 active, else 1 row)
    int            logits_rows_ = 1;
    float*         s_logits_ = nullptr;
    float*         s_argmax_vals_ = nullptr;
    int32_t*       s_argmax_ids_ = nullptr;
    int32_t*       s_argmax_out_ = nullptr;
    int32_t*       h_argmax_pinned_ = nullptr;

    // Fast GPU Top-K (K <= 64) sampling scratch (16 KiB VRAM + 512 B pinned host RAM)
    int32_t*       s_samp_ids_ = nullptr;
    float*         s_samp_vals_ = nullptr;
    int32_t*       s_samp_part_ids_ = nullptr;
    float*         s_samp_part_vals_ = nullptr;
    int32_t*       h_samp_ids_ = nullptr;
    float*         h_samp_vals_ = nullptr;

    // Pre-quantized FP8 TC prefill + deterministic Split-K scratchpad
    uint8_t*       s_fp8_xq_ = nullptr;
    float*         s_fp8_sx_ = nullptr;
    float*         s_fp8_sk_ = nullptr;

    // DFlash2 scratch, aux taps, shortlist, and exact rollback buffers
    __nv_bfloat16* s_aux_hidden_ = nullptr;     // [max_prefill_chunk, 10240]
    __nv_bfloat16* s_ver_gdn_pre_ = nullptr;    // [30, 8, 8192]
    __nv_bfloat16* s_ver_gdn_post_ = nullptr;   // [30, 8, 8192]
    float*         s_ver_gdn_a_ = nullptr;      // [30, 8, 32]
    float*         s_ver_gdn_b_ = nullptr;      // [30, 8, 32]
    __nv_bfloat16* s_ver_ple_gn_ = nullptr;     // [8, 8192]
    __nv_bfloat16* s_ver_idx_raw_ = nullptr;    // [10, 8, 128]
    __nv_bfloat16* s_final_mixed_8_ = nullptr;  // [8, 2048]
    __nv_bfloat16* s_df_embed_ = nullptr;       // [8, 2048]
    __nv_bfloat16* s_df_x_ = nullptr;           // [8, 2048]
    __nv_bfloat16* s_df_xc_ = nullptr;          // [8, 2048]
    __nv_bfloat16* s_df_coeff_ = nullptr;       // [8, 512]
    __nv_bfloat16* s_df_q_ = nullptr;           // [8, 2048]
    __nv_bfloat16* s_df_qkv_ = nullptr;         // [8, 2560] packed QKV scratch
    __nv_bfloat16* s_df_k_ = nullptr;           // [max_prefill_chunk, 256]
    __nv_bfloat16* s_df_v_ = nullptr;           // [max_prefill_chunk, 256]
    __nv_bfloat16* s_df_g_ = nullptr;           // [8, 6144]
    __nv_bfloat16* s_df_u_ = nullptr;           // [8, 6144]
    __nv_bfloat16* s_df_gu_ = nullptr;          // [8, 12288] packed gate_up scratch
    __nv_bfloat16* s_df_pred_h_ = nullptr;      // [7, 2048]
    float*         s_df_sel_h_ = nullptr;       // [7, 256]
    int32_t*       s_df_cand_ids_ = nullptr;    // [7, 16]
    float*         s_df_cand_vals_ = nullptr;   // [7, 16]
    int32_t*       s_df_tk_ids_ = nullptr;      // [7, 32 * 16]
    float*         s_df_tk_vals_ = nullptr;     // [7, 32 * 16]
    int32_t*       h_df_cand_ids_ = nullptr;
    float*         h_df_cand_vals_ = nullptr;
    float*         h_df_sel_h_ = nullptr;
    uint8_t*       d_shortlist_w_ = nullptr;    // [shortlist_size, 2048] (FP8-16K L2-pinned)
    NVFP4ShortlistRow* d_shortlist_nvfp4_ = nullptr; // [shortlist_size] (NVFP4-28K: 31.50 MiB L2-pinned!)
    float*         d_shortlist_s_ = nullptr;    // [shortlist_size]
    int32_t*       d_shortlist_map_ = nullptr;  // [shortlist_size]
    int32_t*       d_sl_upd_slots_ = nullptr;   // [shortlist_size] device staging for dynamic shortlist update
    int32_t*       d_sl_upd_toks_ = nullptr;    // [shortlist_size]
    bool           shortlist_pinned_ = false;
    int            sl_static_end_ = 0;
    int            sl_ring_cursor_ = 0;
    std::vector<uint8_t> sl_present_;
    std::vector<int32_t> sl_slot_tok_;

    // Multi-turn zero-VRAM prefix reuse + 1-slot Host-RAM state checkpoint
    std::vector<int64_t> committed_tokens_;
    struct PrefixCheckpoint {
        bool valid = false;
        int pos = 0;
        int qsa_high_water_g = -1;
        int64_t engram_prev2 = 0;
        int64_t engram_prev1 = 0;
        std::vector<int64_t> tokens;
        std::vector<std::vector<uint8_t>> gdn_rec;
        std::vector<std::vector<uint8_t>> gdn_conv;
        std::vector<uint8_t> ple_conv;
        std::vector<std::vector<uint8_t>> qsa_k;
        std::vector<std::vector<uint8_t>> qsa_ks;
        std::vector<std::vector<uint8_t>> qsa_v;
        std::vector<std::vector<uint8_t>> qsa_vs;
        std::vector<std::vector<uint8_t>> qsa_idx_k;
        std::vector<std::vector<uint8_t>> qsa_idx_ks;
        std::vector<std::vector<uint8_t>> qsa_idx_tail;
        std::vector<std::vector<uint8_t>> df_k;
        std::vector<std::vector<uint8_t>> df_v;
    } checkpoint_;

    // Device pointer tables for single-launch batched speculative commit
    __nv_bfloat16** d_gdn_conv_ptrs_ = nullptr;
    float**         d_gdn_state_ptrs_ = nullptr;
    const float**   d_gdn_A_ptrs_ = nullptr;
    const float**   d_gdn_dt_ptrs_ = nullptr;
    const __nv_bfloat16** d_qsa_knorm_ptrs_ = nullptr;
    __nv_bfloat16** d_qsa_tail_ptrs_ = nullptr;
    void**          d_qsa_cache_ptrs_ = nullptr;
    float**         d_qsa_scale_ptrs_ = nullptr;
};

} // namespace l4
