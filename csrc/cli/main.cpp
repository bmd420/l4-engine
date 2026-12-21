// csrc/cli/main.cpp
// Bare-metal zero-PyTorch CLI runner for Qwen4-35B-A3B on Google Colab NVIDIA L4 (sm_89).
#include "../runtime/qwen4_runner.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

static std::vector<int64_t> parse_token_list(const std::string& s) {
    std::vector<int64_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::stoll(item));
    }
    return out;
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    std::string model_dir;
    std::string tokens_str = "9707"; // "Hello"
    int max_new = 32;
    l4::RunnerOptions opts;
    bool stop_on_eos = true;
    int dump_layer = -1;
    std::string dump_layer_path;
    std::string dump_logits_path;
    std::string suite_file;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--tokens" && i + 1 < argc) tokens_str = argv[++i];
        else if (a == "--max-new" && i + 1 < argc) max_new = std::atoi(argv[++i]);
        else if (a == "--max-seq" && i + 1 < argc) opts.max_seq_len = std::atoi(argv[++i]);
        else if (a == "--max-chunk" && i + 1 < argc) opts.max_prefill_chunk = std::atoi(argv[++i]);
        else if (a == "--max-layers" && i + 1 < argc) opts.max_layers = std::atoi(argv[++i]);
        else if (a == "--bf16-lm-head") opts.fp8_lm_head = false;
        else if (a == "--bf16-mhc") opts.fp8_mhc = false;
        else if (a == "--no-fp8-prefill") opts.fp8_tc_prefill = false;
        else if (a == "--nvfp4-kv") opts.nvfp4_kv = true;
        else if (a == "--bf16-idx-k") opts.fp8_idx_k = false;
        else if (a == "--kv-vram-tokens" && i + 1 < argc) opts.kv_vram_tokens = std::atoi(argv[++i]);
        else if (a == "--no-cuda-graph") opts.use_cuda_graph = false;
        else if (a == "--dflash2-dir" && i + 1 < argc) opts.dflash2_dir = argv[++i];
        else if (a == "--bf16-dflash2") opts.dflash2_fp8 = false;
        else if (a == "--dflash2-full-head") opts.dflash2_shortlist = false;
        else if (a == "--dflash2-shortlist") opts.dflash2_shortlist = true;
        else if (a == "--dflash2-shortlist-fp8") opts.dflash2_shortlist_nvfp4 = false;
        else if (a == "--dflash2-shortlist-nvfp4") opts.dflash2_shortlist_nvfp4 = true;
        else if (a == "--dflash2-shortlist-size" && i + 1 < argc) opts.dflash2_shortlist_size = std::atoi(argv[++i]);
        else if (a == "--no-dflash2-adaptive") opts.dflash2_adaptive_verify = false;
        else if (a == "--dflash2-adaptive") opts.dflash2_adaptive_verify = true;
        else if (a == "--dflash2-tap-mean") opts.dflash2_tap_hc_mean = true;
        else if (a == "--overlap-commit-full") opts.overlap_commit_full_head = true;
        else if (a == "--no-side-stream") opts.use_side_stream = false;
        else if (a == "--side-stream") opts.use_side_stream = true;
        else if (a == "--no-gdn-tc") opts.use_gdn_tc = false;
        else if (a == "--gdn-tc") opts.use_gdn_tc = true;
        else if (a == "--no-qsa-fa2") opts.use_qsa_fa2 = false;
        else if (a == "--moe-spec-budget" && i + 1 < argc) opts.moe_spec_budget = std::atoi(argv[++i]);
        else if (a == "--moe-spec-exact-slots" && i + 1 < argc) opts.moe_spec_exact_slots = std::atoi(argv[++i]);
        else if (a == "--moe-spec-conf-thresh" && i + 1 < argc) opts.moe_spec_conf_thresh = std::strtof(argv[++i], nullptr);
        else if (a == "--http-streams" && i + 1 < argc) opts.http_streams = std::atoi(argv[++i]);
        else if (a == "--skip-engram") opts.skip_engram = true;
        else if (a == "--ignore-eos") stop_on_eos = false;
        else if (a == "--dump-layer" && i + 1 < argc) {
            std::string spec = argv[++i];
            auto pos = spec.find(':');
            if (pos != std::string::npos) {
                dump_layer = std::atoi(spec.substr(0, pos).c_str());
                dump_layer_path = spec.substr(pos + 1);
            }
        } else if (a == "--dump-logits" && i + 1 < argc) {
            dump_logits_path = argv[++i];
        } else if (a == "--suite-file" && i + 1 < argc) {
            suite_file = argv[++i];
        } else if (a == "--quiet") {
            opts.verbose = false;
        }
    }

    if (model_dir.empty()) {
        std::fprintf(stderr, "Usage: l4_qwen4_cli --model-dir <path> [--tokens 1,2,3] [--max-new 32] [--bf16-lm-head] [--max-layers K] [--dump-layer L:file.bin] [--dump-logits file.bin]\n");
        return 1;
    }

    auto prompt_ids = parse_token_list(tokens_str);
    std::printf("[cli] Prompt (%zu tokens):", prompt_ids.size());
    for (size_t i = 0; i < std::min<size_t>(16, prompt_ids.size()); ++i) std::printf(" %lld", (long long)prompt_ids[i]);
    if (prompt_ids.size() > 16) std::printf(" ...");
    std::printf("\n");

    l4::Qwen4Runner runner;
    try {
        runner.load(model_dir, opts);

    if (!suite_file.empty()) {
        // Format per line: <label>|<max_new>|<comma_token_ids>
        std::ifstream sf(suite_file);
        std::string line;
        while (std::getline(sf, line)) {
            if (line.empty() || line[0] == '#') continue;
            auto p1 = line.find('|');
            auto p2 = line.find('|', p1 + 1);
            if (p1 == std::string::npos || p2 == std::string::npos) continue;
            std::string label = line.substr(0, p1);
            int mn = std::atoi(line.substr(p1 + 1, p2 - p1 - 1).c_str());
            auto ids = parse_token_list(line.substr(p2 + 1));
            l4::StepTiming tm;
            auto gen = runner.generate_greedy(ids, mn, &tm, false);
            double pp_tps = (tm.prefill_ms > 0.0) ? (tm.prefill_tokens / (tm.prefill_ms / 1000.0)) : 0.0;
            double tg_tps = (tm.decode_ms_total > 0.0 && tm.decode_tokens > 0) ? (tm.decode_tokens / (tm.decode_ms_total / 1000.0)) : 0.0;
            double mpt = (tm.decode_tokens > 0) ? (tm.decode_ms_total / tm.decode_tokens) : 0.0;
            std::printf("[suite] %-24s | pp %4d in %7.2f ms (%7.2f tok/s) | tg %3d in %7.2f ms (%6.2f tok/s, %5.2f ms/tok) | VRAM %zu/%zu MiB\n",
                        label.c_str(), tm.prefill_tokens, tm.prefill_ms, pp_tps,
                        tm.decode_tokens, tm.decode_ms_total, tg_tps, mpt,
                        tm.vram_used_mib, tm.vram_free_mib);
            if (tm.spec_steps > 0) {
                std::printf("[spec ] %-24s | steps=%d accepted=%d AL=%.3f | draft=%.2f verify=%.2f commit=%.2f ms/step",
                            label.c_str(), tm.spec_steps, tm.spec_accepted_total,
                            (double)tm.spec_accepted_total / tm.spec_steps,
                            tm.spec_draft_ms / tm.spec_steps,
                            tm.spec_verify_ms / tm.spec_steps,
                            tm.spec_commit_ms / tm.spec_steps);
                if (tm.moe_spec_avg_total_experts > 0.0) {
                    std::printf(" | exp=%.1f/%.1f", tm.moe_spec_avg_active_experts, tm.moe_spec_avg_total_experts);
                }
                std::printf("\n");
            }
            if (!dump_logits_path.empty() && label == "paris") {
                runner.reset();
                runner.forward_tokens(ids.data(), (int)ids.size(), true);
                std::vector<float> logits;
                runner.copy_logits(logits);
                std::ofstream f(dump_logits_path, std::ios::binary);
                f.write(reinterpret_cast<const char*>(logits.data()), (std::streamsize)(logits.size() * sizeof(float)));
            }
            if (label == "dijkstra" || label == "paris" || label == "math" || label == "general") {
                std::printf("[toks ] %s:", label.c_str());
                for (auto t : gen) std::printf(" %lld", (long long)t);
                std::printf("\n");
            }
        }
        return 0;
    }

    std::vector<float> layer_dump;
    l4::StepTiming timing;
    auto generated = runner.generate_greedy(
        prompt_ids, max_new, &timing, stop_on_eos,
        dump_layer, dump_layer >= 0 ? &layer_dump : nullptr);

    if (dump_layer >= 0 && !dump_layer_path.empty() && !layer_dump.empty()) {
        std::ofstream f(dump_layer_path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(layer_dump.data()), (std::streamsize)(layer_dump.size() * sizeof(float)));
        std::printf("[cli] Dumped layer %d (%zu floats) -> %s\n", dump_layer, layer_dump.size(), dump_layer_path.c_str());
    }

    if (!dump_logits_path.empty() && opts.max_layers <= 0) {
        // Re-run prompt prefill once cleanly to dump the prompt's exact first-step logits
        runner.reset();
        runner.forward_tokens(prompt_ids.data(), (int)prompt_ids.size(), true);
        std::vector<float> logits;
        runner.copy_logits(logits);
        std::ofstream f(dump_logits_path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(logits.data()), (std::streamsize)(logits.size() * sizeof(float)));

        // Print top-10 logits
        std::vector<int> idx(logits.size());
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + 10, idx.end(), [&](int a, int b) {
            return logits[a] > logits[b];
        });
        std::printf("[cli] Prompt Top-10 Logits:\n");
        for (int k = 0; k < 10; ++k) {
            std::printf("  #%d: id=%d logit=%.5f\n", k + 1, idx[k], logits[idx[k]]);
        }
    }

    std::printf("[cli] Generated (%zu tokens):", generated.size());
    for (auto id : generated) std::printf(" %lld", (long long)id);
    std::printf("\n");

    double pp_tps = (timing.prefill_ms > 0.0) ? (timing.prefill_tokens / (timing.prefill_ms / 1000.0)) : 0.0;
    double tg_tps = (timing.decode_ms_total > 0.0 && timing.decode_tokens > 0)
                        ? (timing.decode_tokens / (timing.decode_ms_total / 1000.0))
                        : 0.0;
    double ms_per_tok = (timing.decode_tokens > 0) ? (timing.decode_ms_total / timing.decode_tokens) : 0.0;

    std::printf("[cli] BENCHMARK | prefill: %d tok in %.2f ms (%.2f tok/s) | decode: %d tok in %.2f ms (%.2f tok/s, %.2f ms/tok) | VRAM: %zu MiB used / %zu MiB free\n",
                timing.prefill_tokens, timing.prefill_ms, pp_tps,
                timing.decode_tokens, timing.decode_ms_total, tg_tps, ms_per_tok,
                timing.vram_used_mib, timing.vram_free_mib);
    if (timing.spec_steps > 0) {
        double al = (double)timing.spec_accepted_total / (double)timing.spec_steps;
        std::printf("[cli] DFLASH2   | steps=%d accepted=%d AL=%.3f | draft=%.2f ms/step | verify=%.2f ms/step | commit=%.2f ms/step",
                    timing.spec_steps, timing.spec_accepted_total, al,
                    timing.spec_draft_ms / timing.spec_steps,
                    timing.spec_verify_ms / timing.spec_steps,
                    timing.spec_commit_ms / timing.spec_steps);
        if (timing.moe_spec_avg_total_experts > 0.0) {
            std::printf(" | exp=%.1f/%.1f", timing.moe_spec_avg_active_experts, timing.moe_spec_avg_total_experts);
        }
        std::printf("\n");
    }
    return 0;
    } catch (const std::exception& exc) {
        std::fprintf(stderr, "[cli] ERROR: %s\n", exc.what());
        return 1;
    }
}
