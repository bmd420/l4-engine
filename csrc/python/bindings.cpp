// csrc/python/bindings.cpp
// Thin zero-PyTorch nanobind C++20 Python boundary for l4-engine (strictly sm_89).
#include "../core/safetensors_loader.hpp"
#include "../runtime/qwen4_runner.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <exception>

namespace nb = nanobind;

namespace {

nb::dict get_build_info() {
    nb::dict d;
    d["version"] = "0.3.1";
    d["cuda_arch"] = "sm_89";
    int rt_ver = 0;
    if (cudaRuntimeGetVersion(&rt_ver) == cudaSuccess) {
        d["cuda_runtime"] = rt_ver;
    }
    int dev_cnt = 0;
    if (cudaGetDeviceCount(&dev_cnt) == cudaSuccess && dev_cnt > 0) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
            d["gpu_name"] = std::string(prop.name);
            d["sm_count"] = prop.multiProcessorCount;
            d["l2_cache_mib"] = (double)prop.l2CacheSize / 1048576.0;
        }
        size_t fb = 0, tb = 0;
        if (cudaMemGetInfo(&fb, &tb) == cudaSuccess) {
            d["vram_free_mib"] = (double)fb / 1048576.0;
            d["vram_total_mib"] = (double)tb / 1048576.0;
        }
    }
    return d;
}

} // namespace

NB_MODULE(_l4_engine, m) {
    m.doc() = "Bare-metal zero-PyTorch CUDA sm_89 inference engine for Google Colab NVIDIA L4";

    m.def("build_info", &get_build_info, "Return L4 hardware and runtime build metadata");
    m.def("is_remote_model_source", &l4::is_remote_model_source, nb::arg("source"));
    m.def("resolve_remote_base_url", &l4::resolve_remote_base_url, nb::arg("source"));

    nb::class_<l4::RunnerOptions>(m, "RunnerOptions")
        .def(nb::init<>())
        .def_rw("max_seq_len", &l4::RunnerOptions::max_seq_len)
        .def_rw("max_prefill_chunk", &l4::RunnerOptions::max_prefill_chunk)
        .def_rw("fp8_lm_head", &l4::RunnerOptions::fp8_lm_head)
        .def_rw("fp8_mhc", &l4::RunnerOptions::fp8_mhc)
        .def_rw("fp8_tc_prefill", &l4::RunnerOptions::fp8_tc_prefill)
        .def_rw("nvfp4_kv", &l4::RunnerOptions::nvfp4_kv)
        .def_rw("fp8_idx_k", &l4::RunnerOptions::fp8_idx_k)
        .def_rw("kv_vram_tokens", &l4::RunnerOptions::kv_vram_tokens)
        .def_rw("use_cuda_graph", &l4::RunnerOptions::use_cuda_graph)
        .def_rw("max_layers", &l4::RunnerOptions::max_layers)
        .def_rw("skip_engram", &l4::RunnerOptions::skip_engram)
        .def_rw("verbose", &l4::RunnerOptions::verbose)
        .def_rw("dflash2_dir", &l4::RunnerOptions::dflash2_dir)
        .def_rw("dflash2_fp8", &l4::RunnerOptions::dflash2_fp8)
        .def_rw("dflash2_shortlist", &l4::RunnerOptions::dflash2_shortlist)
        .def_rw("dflash2_shortlist_nvfp4", &l4::RunnerOptions::dflash2_shortlist_nvfp4)
        .def_rw("dflash2_shortlist_size", &l4::RunnerOptions::dflash2_shortlist_size)
        .def_rw("dflash2_adaptive_verify", &l4::RunnerOptions::dflash2_adaptive_verify)
        .def_rw("dflash2_tap_hc_mean", &l4::RunnerOptions::dflash2_tap_hc_mean)
        .def_rw("overlap_commit_full_head", &l4::RunnerOptions::overlap_commit_full_head)
        .def_rw("use_side_stream", &l4::RunnerOptions::use_side_stream)
        .def_rw("use_gdn_tc", &l4::RunnerOptions::use_gdn_tc)
        .def_rw("use_qsa_fa2", &l4::RunnerOptions::use_qsa_fa2)
        .def_rw("moe_spec_budget", &l4::RunnerOptions::moe_spec_budget)
        .def_rw("moe_spec_exact_slots", &l4::RunnerOptions::moe_spec_exact_slots)
        .def_rw("moe_spec_conf_thresh", &l4::RunnerOptions::moe_spec_conf_thresh)
        .def_rw("http_streams", &l4::RunnerOptions::http_streams)
        .def_rw("hf_token", &l4::RunnerOptions::hf_token);

    nb::class_<l4::SamplingParams>(m, "SamplingParams")
        .def(nb::init<>())
        .def_rw("max_new_tokens", &l4::SamplingParams::max_new_tokens)
        .def_rw("temperature", &l4::SamplingParams::temperature)
        .def_rw("top_p", &l4::SamplingParams::top_p)
        .def_rw("top_k", &l4::SamplingParams::top_k)
        .def_rw("seed", &l4::SamplingParams::seed)
        .def_rw("stop_on_eos", &l4::SamplingParams::stop_on_eos)
        .def_rw("stop_token_ids", &l4::SamplingParams::stop_token_ids);

    nb::class_<l4::StepTiming>(m, "StepTiming")
        .def(nb::init<>())
        .def_ro("prefill_ms", &l4::StepTiming::prefill_ms)
        .def_ro("decode_ms_total", &l4::StepTiming::decode_ms_total)
        .def_ro("prefill_tokens", &l4::StepTiming::prefill_tokens)
        .def_ro("decode_tokens", &l4::StepTiming::decode_tokens)
        .def_ro("vram_used_mib", &l4::StepTiming::vram_used_mib)
        .def_ro("vram_free_mib", &l4::StepTiming::vram_free_mib)
        .def_ro("spec_steps", &l4::StepTiming::spec_steps)
        .def_ro("spec_accepted_total", &l4::StepTiming::spec_accepted_total)
        .def_ro("spec_draft_ms", &l4::StepTiming::spec_draft_ms)
        .def_ro("spec_verify_ms", &l4::StepTiming::spec_verify_ms)
        .def_ro("spec_commit_ms", &l4::StepTiming::spec_commit_ms)
        .def_ro("moe_spec_avg_active_experts", &l4::StepTiming::moe_spec_avg_active_experts)
        .def_ro("moe_spec_avg_total_experts", &l4::StepTiming::moe_spec_avg_total_experts)
        .def_prop_ro("prefill_tok_s", [](const l4::StepTiming& t) {
            return (t.prefill_ms > 0.0) ? (t.prefill_tokens / (t.prefill_ms / 1000.0)) : 0.0;
        })
        .def_prop_ro("decode_tok_s", [](const l4::StepTiming& t) {
            return (t.decode_ms_total > 0.0 && t.decode_tokens > 0) ? (t.decode_tokens / (t.decode_ms_total / 1000.0)) : 0.0;
        })
        .def_prop_ro("avg_accept_len", [](const l4::StepTiming& t) {
            return (t.spec_steps > 0) ? ((double)t.spec_accepted_total / (double)t.spec_steps) : 0.0;
        });

    nb::class_<l4::Qwen4Runner>(m, "Qwen4Runner")
        .def(nb::init<>())
        .def(
            "load",
            [](l4::Qwen4Runner& self, const std::string& model_source, const l4::RunnerOptions& opts) {
                self.load(model_source, opts);
            },
            nb::arg("model_source"),
            nb::arg("opts") = l4::RunnerOptions{},
            nb::call_guard<nb::gil_scoped_release>())
        .def("release", &l4::Qwen4Runner::release, nb::call_guard<nb::gil_scoped_release>())
        .def("reset", &l4::Qwen4Runner::reset, nb::call_guard<nb::gil_scoped_release>())
        .def("current_pos", &l4::Qwen4Runner::current_pos)
        .def("has_dflash2", &l4::Qwen4Runner::has_dflash2)
        .def("is_paged_kv", &l4::Qwen4Runner::is_paged_kv)
        .def("paged_hot_tokens", &l4::Qwen4Runner::paged_hot_tokens)
        .def("has_shortlist_buffers", &l4::Qwen4Runner::has_shortlist_buffers)
        .def("set_dflash2_enabled", &l4::Qwen4Runner::set_dflash2_enabled, nb::arg("on"), nb::call_guard<nb::gil_scoped_release>())
        .def("set_dflash2_adaptive_verify", &l4::Qwen4Runner::set_dflash2_adaptive_verify, nb::arg("on"))
        .def("set_dflash2_shortlist", &l4::Qwen4Runner::set_dflash2_shortlist, nb::arg("on"), nb::call_guard<nb::gil_scoped_release>())
        .def("set_use_cuda_graph", &l4::Qwen4Runner::set_use_cuda_graph, nb::arg("on"))
        .def("set_use_side_stream", &l4::Qwen4Runner::set_use_side_stream, nb::arg("on"), nb::call_guard<nb::gil_scoped_release>())
        .def("set_use_gdn_tc", &l4::Qwen4Runner::set_use_gdn_tc, nb::arg("on"))
        .def("set_use_qsa_fa2", &l4::Qwen4Runner::set_use_qsa_fa2, nb::arg("on"))
        .def("set_overlap_commit_full_head", &l4::Qwen4Runner::set_overlap_commit_full_head, nb::arg("on"))
        .def("set_moe_spec_budget", &l4::Qwen4Runner::set_moe_spec_budget,
             nb::arg("budget"), nb::arg("exact_slots") = 1, nb::arg("conf_thresh") = 0.70f)
        .def("save_prefix_checkpoint", &l4::Qwen4Runner::save_prefix_checkpoint, nb::call_guard<nb::gil_scoped_release>())
        .def("restore_prefix_checkpoint", &l4::Qwen4Runner::restore_prefix_checkpoint, nb::call_guard<nb::gil_scoped_release>())
        .def("has_prefix_checkpoint", &l4::Qwen4Runner::has_prefix_checkpoint)
        .def("vocab_size", [](const l4::Qwen4Runner& self) { return self.config().vocab_size; })
        .def("eos_token_id", [](const l4::Qwen4Runner& self) { return self.config().eos_token_id; })
        .def(
            "forward_tokens",
            [](l4::Qwen4Runner& self, const std::vector<int64_t>& tokens, bool compute_logits) {
                if (tokens.empty()) return (int32_t)-1;
                return self.forward_tokens(tokens.data(), (int)tokens.size(), compute_logits);
            },
            nb::arg("tokens"),
            nb::arg("compute_logits") = true,
            nb::call_guard<nb::gil_scoped_release>())
        .def(
            "copy_logits",
            [](const l4::Qwen4Runner& self) {
                std::vector<float> out;
                self.copy_logits(out);
                return out;
            },
            nb::call_guard<nb::gil_scoped_release>())
        .def(
            "generate",
            [](l4::Qwen4Runner& self,
               const std::vector<int64_t>& prompt_ids,
               const l4::SamplingParams& params,
               nb::object on_token) {
                l4::StepTiming timing{};
                std::exception_ptr cb_exc = nullptr;
                l4::TokenCallback cb = nullptr;
                const bool has_cb = !on_token.is_none();
                if (has_cb) {
                    cb = [&](int64_t tok) -> bool {
                        nb::gil_scoped_acquire gil;
                        try {
                            nb::object res = on_token(tok);
                            if (res.is_none()) return true;
                            return nb::cast<bool>(res);
                        } catch (...) {
                            cb_exc = std::current_exception();
                            return false;
                        }
                    };
                }
                std::vector<int64_t> out;
                {
                    nb::gil_scoped_release nogil;
                    out = self.generate(prompt_ids, params, &timing, cb);
                }
                if (cb_exc) std::rethrow_exception(cb_exc);
                return std::make_pair(std::move(out), timing);
            },
            nb::arg("prompt_ids"),
            nb::arg("params") = l4::SamplingParams{},
            nb::arg("on_token") = nb::none());
}
