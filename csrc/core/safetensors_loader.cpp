// csrc/core/safetensors_loader.cpp
// Bare-metal C++20 dual-mode safetensors loader (local mmap + zero-disk HTTP Range streaming)
// for Qwen4-35B-A3B (willyb23 NVFP4 + FP8-Dense).
#include "http_stream_loader.hpp"
#include "safetensors_loader.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace l4 {

namespace {

// Minimal strict JSON parser for safetensors header:
// {"key": {"dtype": "BF16", "shape": [2048, 512], "data_offsets": [0, 2097152]}, "__metadata__": {...}}
struct JsonCursor {
    const char* p;
    const char* end;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }

    void expect(char c) {
        skip_ws();
        if (p >= end || *p != c) {
            char msg[256];
            std::snprintf(msg, sizeof(msg), "[l4-engine] Safetensors JSON parse error: expected '%c' got '%c'",
                          c, p < end ? *p : '?');
            throw std::runtime_error(msg);
        }
        ++p;
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        while (p < end && *p != '"') {
            if (*p == '\\') {
                ++p;
                if (p < end) out.push_back(*p++);
            } else {
                out.push_back(*p++);
            }
        }
        expect('"');
        return out;
    }

    int64_t parse_int64() {
        skip_ws();
        bool neg = false;
        if (p < end && *p == '-') { neg = true; ++p; }
        int64_t val = 0;
        while (p < end && *p >= '0' && *p <= '9') {
            val = val * 10 + (*p - '0');
            ++p;
        }
        return neg ? -val : val;
    }

    void skip_value() {
        skip_ws();
        if (p >= end) return;
        if (*p == '"') {
            parse_string();
        } else if (*p == '{') {
            ++p;
            skip_ws();
            if (p < end && *p == '}') { ++p; return; }
            while (p < end) {
                parse_string();
                expect(':');
                skip_value();
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                expect('}');
                break;
            }
        } else if (*p == '[') {
            ++p;
            skip_ws();
            if (p < end && *p == ']') { ++p; return; }
            while (p < end) {
                skip_value();
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                expect(']');
                break;
            }
        } else {
            while (p < end && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\n' && *p != '\r') ++p;
        }
    }
};

struct MappedFile {
    const uint8_t* data = nullptr;
    size_t size = 0;
#if defined(__linux__)
    int fd = -1;
#else
    std::vector<uint8_t> fallback;
#endif

    bool open(const std::string& path) {
#if defined(__linux__)
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (::fstat(fd, &st) != 0) { ::close(fd); fd = -1; return false; }
        size = (size_t)st.st_size;
        void* ptr = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (ptr == MAP_FAILED) { ::close(fd); fd = -1; return false; }
        ::madvise(ptr, size, MADV_SEQUENTIAL);
        data = static_cast<const uint8_t*>(ptr);
        return true;
#else
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) return false;
        size = (size_t)f.tellg();
        f.seekg(0);
        fallback.resize(size);
        f.read(reinterpret_cast<char*>(fallback.data()), size);
        data = fallback.data();
        return true;
#endif
    }

    void close() {
#if defined(__linux__)
        if (data) {
            ::munmap(const_cast<uint8_t*>(data), size);
            data = nullptr;
        }
        if (fd >= 0) {
            // Release page cache so 52 GiB Colab host RAM doesn't double-buffer 19.11 GiB Engram!
            ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            ::close(fd);
            fd = -1;
        }
#else
        fallback.clear();
        data = nullptr;
#endif
        size = 0;
    }

    ~MappedFile() { close(); }
};

bool starts_with(const std::string& s, const char* pref) {
    size_t n = std::strlen(pref);
    return s.size() >= n && s.compare(0, n, pref) == 0;
}

// Parse "<prefix><int>.<rest>"
bool parse_indexed(const std::string& s, const char* pref, int& idx, std::string& rest) {
    size_t n = std::strlen(pref);
    if (!starts_with(s, pref)) return false;
    size_t p = n;
    if (p >= s.size() || s[p] < '0' || s[p] > '9') return false;
    int val = 0;
    while (p < s.size() && s[p] >= '0' && s[p] <= '9') {
        val = val * 10 + (s[p] - '0');
        ++p;
    }
    if (p >= s.size() || s[p] != '.') return false;
    idx = val;
    rest = s.substr(p + 1);
    return true;
}

} // namespace

SafetensorsShard parse_safetensors_header_bytes(
    const char* json_data,
    size_t json_len,
    size_t data_base_offset,
    const std::string& label)
{
    SafetensorsShard shard;
    shard.filepath = label;
    shard.data_base_offset = data_base_offset;

    JsonCursor cur{json_data, json_data + json_len};
    cur.expect('{');
    cur.skip_ws();
    if (cur.p < cur.end && *cur.p == '}') return shard;

    while (cur.p < cur.end) {
        std::string name = cur.parse_string();
        cur.expect(':');
        if (name == "__metadata__") {
            cur.skip_value();
        } else {
            SafetensorEntry e;
            cur.expect('{');
            cur.skip_ws();
            while (cur.p < cur.end && *cur.p != '}') {
                std::string field = cur.parse_string();
                cur.expect(':');
                if (field == "dtype") {
                    e.dtype = cur.parse_string();
                } else if (field == "shape") {
                    cur.expect('[');
                    cur.skip_ws();
                    if (cur.p < cur.end && *cur.p != ']') {
                        while (cur.p < cur.end) {
                            e.shape.push_back(cur.parse_int64());
                            cur.skip_ws();
                            if (cur.p < cur.end && *cur.p == ',') { ++cur.p; continue; }
                            break;
                        }
                    }
                    cur.expect(']');
                } else if (field == "data_offsets") {
                    cur.expect('[');
                    e.offset_start = (size_t)cur.parse_int64();
                    cur.expect(',');
                    e.offset_end = (size_t)cur.parse_int64();
                    cur.expect(']');
                } else {
                    cur.skip_value();
                }
                cur.skip_ws();
                if (cur.p < cur.end && *cur.p == ',') ++cur.p;
                cur.skip_ws();
            }
            cur.expect('}');
            shard.tensors.emplace(std::move(name), std::move(e));
        }
        cur.skip_ws();
        if (cur.p < cur.end && *cur.p == ',') { ++cur.p; continue; }
        cur.expect('}');
        break;
    }
    return shard;
}

SafetensorsShard parse_safetensors_header(const std::string& filepath) {
    std::ifstream f(filepath, std::ios::binary);
    if (!f) {
        throw std::runtime_error("[l4-engine] Failed to open safetensors shard: " + filepath);
    }
    uint64_t header_len = 0;
    f.read(reinterpret_cast<char*>(&header_len), 8);
    if (!f || header_len == 0 || header_len > 256ULL * 1024 * 1024) {
        throw std::runtime_error("[l4-engine] Invalid safetensors header length (" +
                                 std::to_string(header_len) + ") in " + filepath);
    }
    std::string hdr(header_len, '\0');
    f.read(hdr.data(), (std::streamsize)header_len);
    return parse_safetensors_header_bytes(hdr.data(), hdr.size(), 8 + (size_t)header_len, filepath);
}

bool is_remote_model_source(const std::string& source) {
    if (starts_with(source, "http://") || starts_with(source, "https://") || starts_with(source, "hf://")) {
        return true;
    }
    std::error_code ec;
    if (fs::exists(source, ec) && fs::is_directory(source, ec)) {
        return false;
    }
    // Treat "owner/repo" or "owner/repo@rev" as Hugging Face repo ID when not a local directory
    return source.find('/') != std::string::npos;
}

std::string resolve_remote_base_url(const std::string& source) {
    if (starts_with(source, "http://") || starts_with(source, "https://")) {
        std::string u = source;
        while (!u.empty() && u.back() == '/') u.pop_back();
        return u;
    }
    std::string repo = starts_with(source, "hf://") ? source.substr(5) : source;
    std::string rev = "main";
    auto at = repo.find('@');
    if (at != std::string::npos) {
        rev = repo.substr(at + 1);
        repo = repo.substr(0, at);
    }
    while (!repo.empty() && repo.back() == '/') repo.pop_back();
    const char* ep_env = std::getenv("HF_ENDPOINT");
    std::string ep = (ep_env && ep_env[0] != '\0') ? std::string(ep_env) : "https://huggingface.co";
    while (!ep.empty() && ep.back() == '/') ep.pop_back();
    return ep + "/" + repo + "/resolve/" + rev;
}

namespace {

void validate_tensor_spec(
    const std::string& name,
    const SafetensorEntry& e,
    const char* expected_dtype,
    size_t expected_bytes,
    const char* alt_dtype = nullptr)
{
    bool dtype_ok = (e.dtype == expected_dtype) || (alt_dtype && e.dtype == alt_dtype);
    if (!dtype_ok || e.nbytes() != expected_bytes) {
        char msg[512];
        std::snprintf(msg, sizeof(msg),
                      "[l4-engine] Tensor spec mismatch for '%s': got dtype=%s nbytes=%zu, expected dtype=%s%s%s nbytes=%zu",
                      name.c_str(), e.dtype.c_str(), e.nbytes(),
                      expected_dtype, alt_dtype ? "/" : "", alt_dtype ? alt_dtype : "",
                      expected_bytes);
        throw std::runtime_error(msg);
    }
}

bool resolve_qwen4_stream_target(
    const std::string& name,
    const SafetensorEntry& e,
    Qwen4Weights& W,
    int num_layers,
    bool skip_engram,
    std::vector<std::vector<float>>& h_gu_s2,
    std::vector<std::vector<float>>& h_dn_s2,
    StreamTensorTarget& out,
    size_t& bf16_auto_fp8_count)
{
    const auto& cfg = W.cfg;
    const size_t nbytes = e.nbytes();
    if (starts_with(name, "model.visual.") || starts_with(name, "mtp.")) return false;

    auto set_gpu_raw = [&](void* dst, const char* dtype, size_t exp_bytes, const char* alt_dtype = nullptr) {
        validate_tensor_spec(name, e, dtype, exp_bytes, alt_dtype);
        out = {StreamTargetKind::GPU_RAW, dst, nullptr, 0, 0, nbytes, true};
        return true;
    };
    auto set_fp8_b128_from_bf16 = [&](const FP8Block128Weight& w) {
        validate_tensor_spec(name, e, "BF16", (size_t)w.N * w.K * 2);
        out = {StreamTargetKind::GPU_FP8_B128, w.w, w.scale_inv, w.N, w.K, nbytes, true};
        return true;
    };
    auto match_hc = [&](const std::string& rem, HyperConnWeights& hc) -> bool {
        if (rem == "hc_norm.weight") return set_gpu_raw(hc.hc_norm, "BF16", (size_t)cfg.hc_hidden_size() * 2);
        if (rem == "input_mix_weight_down.weight") {
            return hc.is_fp8 ? set_fp8_b128_from_bf16(hc.mix_down_fp8)
                             : set_gpu_raw(hc.mix_down, "BF16", (size_t)cfg.hc_lowrank * cfg.hc_hidden_size() * 2);
        }
        if (rem == "input_mix_weight_up.weight") {
            return hc.is_fp8 ? set_fp8_b128_from_bf16(hc.mix_up_fp8)
                             : set_gpu_raw(hc.mix_up, "BF16", (size_t)cfg.hc_hidden_size() * cfg.hc_lowrank * 2);
        }
        if (rem == "block_inject_weight.weight" && hc.block_inject) {
            return set_gpu_raw(hc.block_inject, "BF16", (size_t)cfg.hc_count * cfg.hc_hidden_size() * 2);
        }
        return false;
    };
    auto match_fp8 = [&](const std::string& rem, const char* base, const FP8Block128Weight& w) -> bool {
        if (rem == std::string(base) + ".weight") {
            if (e.dtype == "BF16") {
                // Native nvidia/Qwen4-35B-A3B-NVFP4 support: auto-quantize BF16 dense projections to FP8 block-128!
                ++bf16_auto_fp8_count;
                return set_fp8_b128_from_bf16(w);
            }
            return set_gpu_raw(w.w, "F8_E4M3", (size_t)w.N * w.K);
        }
        if (rem == std::string(base) + ".weight_scale_inv") {
            size_t sc_bytes = (size_t)((w.N + 127) / 128) * ((w.K + 127) / 128) * sizeof(float);
            return set_gpu_raw(w.scale_inv, "F32", sc_bytes);
        }
        return false;
    };

    if (name == "model.language_model.embed_tokens.weight") {
        validate_tensor_spec(name, e, "BF16", (size_t)cfg.vocab_size * cfg.hidden_size * 2);
        out = {StreamTargetKind::HOST_RAW, W.host.embed_tokens.data(), nullptr, 0, 0, nbytes, false};
        return true;
    }
    if (name == "lm_head.weight") {
        validate_tensor_spec(name, e, "BF16", (size_t)cfg.vocab_size * cfg.hidden_size * 2);
        if (W.lm_head_is_fp8) {
            out = {StreamTargetKind::GPU_FP8_PER_ROW, W.lm_head_fp8_w, W.lm_head_fp8_scale,
                   cfg.vocab_size, cfg.hidden_size, nbytes, true};
        } else {
            out = {StreamTargetKind::GPU_RAW, W.lm_head_bf16_w, nullptr, 0, 0, nbytes, true};
        }
        return true;
    }
    if (starts_with(name, "model.language_model.hyper_connection_mixer.")) {
        return match_hc(name.substr(std::strlen("model.language_model.hyper_connection_mixer.")), W.final_hc_mixer);
    }

    int layer_idx = -1;
    std::string lrem;
    if (!parse_indexed(name, "model.language_model.layers.", layer_idx, lrem)) return false;
    if (layer_idx < 0 || layer_idx >= num_layers) return false;

    auto& lw = W.layers[layer_idx];
    if (starts_with(lrem, "attn_hyper_connection.")) return match_hc(lrem.substr(22), lw.attn_hc);
    if (starts_with(lrem, "mlp_hyper_connection."))  return match_hc(lrem.substr(21), lw.mlp_hc);

    if (starts_with(lrem, "linear_attn.")) {
        std::string r = lrem.substr(12);
        if (match_fp8(r, "in_proj_qkv", lw.gdn.in_proj_qkv) ||
            match_fp8(r, "in_proj_z",   lw.gdn.in_proj_z) ||
            match_fp8(r, "out_proj",    lw.gdn.out_proj)) return true;
        if (r == "in_proj_a.weight") return set_gpu_raw(lw.gdn.in_proj_a, "BF16", (size_t)cfg.linear_num_value_heads * cfg.hidden_size * 2);
        if (r == "in_proj_b.weight") return set_gpu_raw(lw.gdn.in_proj_b, "BF16", (size_t)cfg.linear_num_value_heads * cfg.hidden_size * 2);
        if (r == "conv1d.weight")    return set_gpu_raw(lw.gdn.conv1d_w, "BF16", (size_t)cfg.linear_conv_dim() * cfg.linear_conv_kernel_dim * 2);
        if (r == "norm.weight")      return set_gpu_raw(lw.gdn.norm_w, "BF16", (size_t)cfg.linear_value_head_dim * 2);
        if (r == "A_log") {
            if (e.dtype == "BF16") validate_tensor_spec(name, e, "BF16", (size_t)cfg.linear_num_value_heads * 2);
            else validate_tensor_spec(name, e, "F32", (size_t)cfg.linear_num_value_heads * 4);
            out = {e.dtype == "BF16" ? StreamTargetKind::GPU_BF16_TO_F32 : StreamTargetKind::GPU_RAW,
                   lw.gdn.A_log, nullptr, 0, 0, nbytes, true};
            return true;
        }
        if (r == "dt_bias") {
            if (e.dtype == "BF16") validate_tensor_spec(name, e, "BF16", (size_t)cfg.linear_num_value_heads * 2);
            else validate_tensor_spec(name, e, "F32", (size_t)cfg.linear_num_value_heads * 4);
            out = {e.dtype == "BF16" ? StreamTargetKind::GPU_BF16_TO_F32 : StreamTargetKind::GPU_RAW,
                   lw.gdn.dt_bias, nullptr, 0, 0, nbytes, true};
            return true;
        }
        return false;
    }

    if (starts_with(lrem, "self_attn.")) {
        std::string r = lrem.substr(10);
        if (match_fp8(r, "q_proj", lw.qsa.q_proj) ||
            match_fp8(r, "k_proj", lw.qsa.k_proj) ||
            match_fp8(r, "v_proj", lw.qsa.v_proj) ||
            match_fp8(r, "o_proj", lw.qsa.o_proj)) return true;
        if (r == "q_norm.weight")                return set_gpu_raw(lw.qsa.q_norm, "BF16", (size_t)cfg.head_dim * 2);
        if (r == "k_norm.weight")                return set_gpu_raw(lw.qsa.k_norm, "BF16", (size_t)cfg.head_dim * 2);
        if (r == "indexer.index_qk_proj.weight") return set_gpu_raw(lw.qsa.index_qk_proj, "BF16", (size_t)(cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim * cfg.hidden_size * 2);
        if (r == "indexer.q_layernorm.weight")   return set_gpu_raw(lw.qsa.index_q_norm, "BF16", (size_t)cfg.indexer_head_dim * 2);
        if (r == "indexer.k_layernorm.weight")   return set_gpu_raw(lw.qsa.index_k_norm, "BF16", (size_t)cfg.indexer_head_dim * 2);
        return false;
    }

    if (starts_with(lrem, "ple.")) {
        std::string r = lrem.substr(4);
        if (r == "key_proj.weight")   return set_gpu_raw(lw.ple.key_proj, "BF16", (size_t)cfg.hc_hidden_size() * cfg.hidden_size * 2);
        if (r == "value_proj.weight") return set_gpu_raw(lw.ple.value_proj, "BF16", (size_t)cfg.hidden_size * cfg.hidden_size * 2);
        if (r == "norm_key.weight")   return set_gpu_raw(lw.ple.norm_key, "BF16", (size_t)cfg.hc_hidden_size() * 2);
        if (r == "norm_query.weight") return set_gpu_raw(lw.ple.norm_query, "BF16", (size_t)cfg.hc_hidden_size() * 2);
        if (r == "norm_conv.weight")  return set_gpu_raw(lw.ple.norm_conv, "BF16", (size_t)cfg.hc_hidden_size() * 2);
        if (r == "conv1d.weight")     return set_gpu_raw(lw.ple.conv1d_w, "BF16", (size_t)cfg.hc_hidden_size() * 4 * 2);
        if (r == "ple_embedding.layer_multipliers") {
            validate_tensor_spec(name, e, "I64", sizeof(W.host.layer_multipliers));
            out = {StreamTargetKind::HOST_RAW, W.host.layer_multipliers, nullptr, 0, 0, nbytes, false};
            return true;
        }
        if (r == "ple_embedding.ngram_heads_offsets") {
            validate_tensor_spec(name, e, "I64", sizeof(W.host.ngram_heads_offsets));
            out = {StreamTargetKind::HOST_RAW, W.host.ngram_heads_offsets, nullptr, 0, 0, nbytes, false};
            return true;
        }
        if (r == "ple_embedding.ngram_heads_vocab_sizes") {
            validate_tensor_spec(name, e, "I64", sizeof(W.host.ngram_heads_vocab_sizes));
            out = {StreamTargetKind::HOST_RAW, W.host.ngram_heads_vocab_sizes, nullptr, 0, 0, nbytes, false};
            return true;
        }
        if (r == "ple_embedding.ngram_embedding.weight_scale") {
            validate_tensor_spec(name, e, "F32", sizeof(float));
            out = {StreamTargetKind::HOST_RAW, &W.host.ngram_weight_scale, nullptr, 0, 0, nbytes, false};
            return true;
        }
        if (starts_with(r, "ple_embedding.ngram_embedding.shard_")) {
            if (skip_engram) return false;
            int sh_idx = -1;
            std::string sh_rem;
            if (parse_indexed(r, "ple_embedding.ngram_embedding.shard_", sh_idx, sh_rem) && sh_rem == "weight") {
                if (sh_idx < 0 || sh_idx >= cfg.split_ngram_parts) {
                    throw std::runtime_error("[l4-engine] Engram shard index out of bounds: " + std::to_string(sh_idx) + " in " + name);
                }
                if (e.dtype != "F8_E4M3" && e.dtype != "U8") {
                    throw std::runtime_error("[l4-engine] Engram shard unexpected dtype " + e.dtype + " for " + name);
                }
                if (!e.shape.empty()) W.host.rows_per_shard = e.shape[0];
                W.host.ngram_shards[sh_idx].resize(nbytes);
                out = {StreamTargetKind::HOST_RAW, W.host.ngram_shards[sh_idx].data(), nullptr, 0, 0, nbytes, false};
                return true;
            }
        }
        return false;
    }

    if (starts_with(lrem, "mlp.")) {
        std::string r = lrem.substr(4);
        if (r == "gate.weight")               return set_gpu_raw(lw.moe.router_w, "BF16", (size_t)cfg.num_experts * cfg.hidden_size * 2);
        if (r == "shared_expert_gate.weight") return set_gpu_raw(lw.moe.shared_gate_w, "BF16", (size_t)cfg.hidden_size * 2);
        if (match_fp8(r, "shared_expert.gate_proj", lw.moe.shared_gate) ||
            match_fp8(r, "shared_expert.up_proj",   lw.moe.shared_up) ||
            match_fp8(r, "shared_expert.down_proj", lw.moe.shared_down)) return true;
        if (starts_with(r, "experts.")) {
            int exp_id = -1;
            std::string erem;
            if (parse_indexed(r, "experts.", exp_id, erem)) {
                if (exp_id < 0 || exp_id >= cfg.num_experts) {
                    throw std::runtime_error("[l4-engine] MoE expert index out of bounds: " + std::to_string(exp_id) + " in " + name);
                }
                const size_t I = (size_t)cfg.moe_intermediate_size;
                const size_t H = (size_t)cfg.hidden_size;
                if (erem == "gate_proj.weight")       return set_gpu_raw(lw.moe.experts.gate_up_w + ((size_t)exp_id * (2 * I)) * (H / 2), "U8", I * (H / 2));
                if (erem == "up_proj.weight")         return set_gpu_raw(lw.moe.experts.gate_up_w + ((size_t)exp_id * (2 * I) + I) * (H / 2), "U8", I * (H / 2));
                if (erem == "gate_proj.weight_scale") return set_gpu_raw(lw.moe.experts.gate_up_s + ((size_t)exp_id * (2 * I)) * (H / 16), "F8_E4M3", I * (H / 16), "U8");
                if (erem == "up_proj.weight_scale")   return set_gpu_raw(lw.moe.experts.gate_up_s + ((size_t)exp_id * (2 * I) + I) * (H / 16), "F8_E4M3", I * (H / 16), "U8");
                if (erem == "gate_proj.weight_scale_2") {
                    validate_tensor_spec(name, e, "F32", sizeof(float));
                    out = {StreamTargetKind::HOST_RAW, &h_gu_s2[layer_idx][exp_id * 2 + 0], nullptr, 0, 0, nbytes, true};
                    return true;
                }
                if (erem == "up_proj.weight_scale_2") {
                    validate_tensor_spec(name, e, "F32", sizeof(float));
                    out = {StreamTargetKind::HOST_RAW, &h_gu_s2[layer_idx][exp_id * 2 + 1], nullptr, 0, 0, nbytes, true};
                    return true;
                }
                if (erem == "down_proj.weight")       return set_gpu_raw(lw.moe.experts.down_w + (size_t)exp_id * H * (I / 2), "U8", H * (I / 2));
                if (erem == "down_proj.weight_scale") return set_gpu_raw(lw.moe.experts.down_s + (size_t)exp_id * H * (I / 16), "F8_E4M3", H * (I / 16), "U8");
                if (erem == "down_proj.weight_scale_2") {
                    validate_tensor_spec(name, e, "F32", sizeof(float));
                    out = {StreamTargetKind::HOST_RAW, &h_dn_s2[layer_idx][exp_id], nullptr, 0, 0, nbytes, true};
                    return true;
                }
            }
        }
    }
    return false;
}

void load_qwen4_safetensors_http(
    const std::string& model_source,
    Qwen4Weights& W,
    int num_layers,
    bool skip_engram,
    bool verbose,
    int http_streams,
    const std::string& hf_token)
{
    auto t0 = std::chrono::steady_clock::now();
    const auto& cfg = W.cfg;
    const std::string base_url = resolve_remote_base_url(model_source);

    if (verbose) {
        std::printf("[qwen4-stream] Zero-disk HTTP mode: %s (streams=%d)\n", base_url.c_str(), http_streams);
        std::fflush(stdout);
    }

    // 1. Discover shards from model.safetensors.index.json (fallback to single model.safetensors)
    std::vector<uint8_t> idx_bytes;
    long idx_code = http_fetch_bytes(base_url + "/model.safetensors.index.json", hf_token, -1, -1, idx_bytes, true);
    std::vector<std::string> shard_names;
    if (idx_code == 404) {
        shard_names.push_back("model.safetensors");
    } else {
        shard_names = parse_safetensors_index_shards(idx_bytes);
    }

    // 2. Fetch all shard headers in parallel (< 1s!) with safe exception capture
    std::vector<SafetensorsShard> shards(shard_names.size());
    {
        int nh = std::max(1, std::min(http_streams, (int)shard_names.size()));
        std::atomic<size_t> next_sh{0};
        std::atomic<bool> failed{false};
        std::exception_ptr first_err;
        std::mutex err_mu;
        std::vector<std::thread> pool;
        for (int t = 0; t < nh; ++t) {
            pool.emplace_back([&]() {
                try {
                    while (!failed.load(std::memory_order_relaxed)) {
                        size_t i = next_sh.fetch_add(1, std::memory_order_relaxed);
                        if (i >= shard_names.size()) break;
                        std::string url = base_url + "/" + shard_names[i];
                        shards[i] = fetch_remote_safetensors_header(url, shard_names[i], hf_token);
                    }
                } catch (...) {
                    failed.store(true, std::memory_order_relaxed);
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (!first_err) first_err = std::current_exception();
                }
            });
        }
        for (auto& th : pool) th.join();
        if (first_err) std::rethrow_exception(first_err);
    }

    // 3. Allocate Host RAM tables & plan all wanted tensors (skipping visual/mtp/input_scale over the wire!)
    W.host.embed_tokens.resize((size_t)cfg.vocab_size * cfg.hidden_size);
    if (!skip_engram) {
        W.host.ngram_shards.resize(cfg.split_ngram_parts);
    }
    std::vector<std::vector<float>> h_gu_s2(num_layers, std::vector<float>(cfg.num_experts * 2, 0.0f));
    std::vector<std::vector<float>> h_dn_s2(num_layers, std::vector<float>(cfg.num_experts, 0.0f));

    std::vector<HttpStreamSegment> all_segments;
    size_t skipped_tensors = 0;
    size_t skipped_bytes = 0;
    size_t bf16_auto_fp8_count = 0;
    for (size_t si = 0; si < shards.size(); ++si) {
        std::vector<PlannedTensor> planned;
        planned.reserve(shards[si].tensors.size());
        for (const auto& [name, e] : shards[si].tensors) {
            StreamTensorTarget tgt;
            if (resolve_qwen4_stream_target(name, e, W, num_layers, skip_engram, h_gu_s2, h_dn_s2, tgt, bf16_auto_fp8_count)) {
                planned.push_back({shards[si].data_base_offset + e.offset_start,
                                   shards[si].data_base_offset + e.offset_end, tgt});
            } else {
                ++skipped_tensors;
                skipped_bytes += e.nbytes();
            }
        }
        auto segs = build_http_stream_segments(
            base_url + "/" + shard_names[si], shard_names[si], std::move(planned),
            2ULL * 1024 * 1024, 512ULL * 1024 * 1024);
        for (auto& s : segs) all_segments.push_back(std::move(s));
    }

    if (verbose && skipped_bytes > 0) {
        std::printf("[qwen4-stream] Skipped %zu unused tensors (%.2f GiB visual/mtp/scales never downloaded!)\n",
                    skipped_tensors, skipped_bytes / 1073741824.0);
        std::fflush(stdout);
    }

    // 4. Stream all segments straight into Host RAM + L4 VRAM in parallel!
    HttpStreamStats st = execute_http_stream_segments(
        std::move(all_segments), http_streams, hf_token, verbose, "qwen4-stream");

    // 5. Upload batched weight_scale_2 arrays
    for (int l = 0; l < num_layers; ++l) {
        CHECK_CUDA(cudaMemcpy(W.layers[l].moe.experts.gate_up_s2, h_gu_s2[l].data(),
                              h_gu_s2[l].size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(W.layers[l].moe.experts.down_s2, h_dn_s2[l].data(),
                              h_dn_s2[l].size() * sizeof(float), cudaMemcpyHostToDevice));
        st.gpu_bytes_uploaded += (h_gu_s2[l].size() + h_dn_s2[l].size()) * sizeof(float);
    }

    // 6. Verify expected tensor counts
    size_t expected_gpu = 0;
    for (int l = 0; l < num_layers; ++l) {
        expected_gpu += 8;
        expected_gpu += cfg.is_full_attn(l) ? 13 : 12;
        if (l == cfg.ple_layer_idx) expected_gpu += 6;
        expected_gpu += 8;
        expected_gpu += (size_t)cfg.num_experts * 9;
    }
    if (num_layers == cfg.num_hidden_layers) expected_gpu += 4;
    if (bf16_auto_fp8_count <= expected_gpu) expected_gpu -= bf16_auto_fp8_count;

    if (verbose) {
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        double mbps = (dt > 0.0) ? (st.bytes_downloaded / 1048576.0 / dt) : 0.0;
        std::printf("[qwen4-stream] Complete in %.2fs (%.0f MB/s) | DL: %.2f GiB | GPU: %.2f GiB (%zu/%zu, auto_fp8=%zu) | Host: %zu | Disk: 0 B\n",
                    dt, mbps, st.bytes_downloaded / 1073741824.0, st.gpu_bytes_uploaded / 1073741824.0,
                    st.gpu_tensors, expected_gpu, bf16_auto_fp8_count, st.host_tensors);
        std::fflush(stdout);
    }
    if (st.gpu_tensors < expected_gpu) {
        throw std::runtime_error("[l4-engine] ERROR: Streamed only " + std::to_string(st.gpu_tensors) +
                                 " GPU tensors, expected at least " + std::to_string(expected_gpu) + "!");
    }
}

} // namespace

void load_qwen4_safetensors(
    const std::string& model_dir,
    Qwen4Weights& W,
    int max_layers,
    bool skip_engram,
    bool verbose,
    int http_streams,
    const std::string& hf_token)
{
    const auto& cfg = W.cfg;
    const int num_layers = (max_layers > 0 && max_layers < cfg.num_hidden_layers)
                               ? max_layers
                               : cfg.num_hidden_layers;

    if (is_remote_model_source(model_dir)) {
        load_qwen4_safetensors_http(model_dir, W, num_layers, skip_engram, verbose, http_streams, hf_token);
        return;
    }

    auto t0 = std::chrono::steady_clock::now();

    // Collect all .safetensors files in sorted order
    std::vector<std::string> shard_paths;
    for (const auto& ent : fs::directory_iterator(model_dir)) {
        if (ent.is_regular_file() && ent.path().extension() == ".safetensors") {
            shard_paths.push_back(ent.path().string());
        }
    }
    std::sort(shard_paths.begin(), shard_paths.end());
    if (shard_paths.empty()) {
        throw std::runtime_error("[l4-engine] No .safetensors files found in " + model_dir);
    }

    // Prepare host buffers
    W.host.embed_tokens.resize((size_t)cfg.vocab_size * cfg.hidden_size);
    if (!skip_engram) {
        W.host.ngram_shards.resize(cfg.split_ngram_parts);
    }

    // Host accumulators for tiny scalar weight_scale_2 arrays (avoids 30,720 tiny 4-byte HtoD calls!)
    std::vector<std::vector<float>> h_gu_s2(num_layers, std::vector<float>(cfg.num_experts * 2, 0.0f));
    std::vector<std::vector<float>> h_dn_s2(num_layers, std::vector<float>(cfg.num_experts, 0.0f));

    // Pinned 16 MiB staging buffer for fast PCIe HtoD DMA (RAII-guarded against throw)
    constexpr size_t STAGE_BYTES = 16ULL * 1024 * 1024;
    PinnedHostGuard pinned_guard(STAGE_BYTES, cudaHostAllocDefault);
    uint8_t* pinned_stage = pinned_guard.ptr;

    auto upload_bytes = [&](void* dst, const void* src, size_t nbytes) {
        const uint8_t* s = static_cast<const uint8_t*>(src);
        uint8_t* d = static_cast<uint8_t*>(dst);
        size_t done = 0;
        while (done < nbytes) {
            size_t chunk = std::min(STAGE_BYTES, nbytes - done);
            std::memcpy(pinned_stage, s + done, chunk);
            CHECK_CUDA(cudaMemcpy(d + done, pinned_stage, chunk, cudaMemcpyHostToDevice));
            done += chunk;
        }
    };

    auto upload_bf16_as_f32 = [&](float* dst, const uint8_t* src, size_t count) {
        std::vector<float> tmp(count);
        for (size_t i = 0; i < count; ++i) {
            uint16_t b;
            std::memcpy(&b, src + i * 2, 2);
            tmp[i] = bf16_bits_to_f32(b);
        }
        upload_bytes(dst, tmp.data(), count * sizeof(float));
    };

    auto upload_bf16_as_fp8_b128 = [&](FP8Block128Weight& dst, const uint8_t* raw, size_t nbytes) {
        const int N = dst.N, K = dst.K;
        if (nbytes != (size_t)N * K * 2) {
            char msg[256];
            std::snprintf(msg, sizeof(msg), "[l4-engine] FP8 mHC quant size mismatch: got %zu expected %zu",
                          nbytes, (size_t)N * K * 2);
            throw std::runtime_error(msg);
        }
        const int n_blks = (N + 127) / 128;
        const int k_blks = (K + 127) / 128;
        std::vector<uint8_t> h_fp8((size_t)N * K);
        std::vector<float> h_sc((size_t)n_blks * k_blks);
        const uint16_t* src_bf16 = reinterpret_cast<const uint16_t*>(raw);
        if (n_blks >= 6) {
            int nt = 6;
            std::vector<std::thread> pool;
            for (int t = 0; t < nt; ++t) {
                int b0 = n_blks * t / nt;
                int b1 = n_blks * (t + 1) / nt;
                pool.emplace_back([&, b0, b1]() {
                    quantize_bf16_to_fp8_b128_rows(src_bf16, h_fp8.data(), h_sc.data(), N, K, b0, b1);
                });
            }
            for (auto& th : pool) th.join();
        } else {
            quantize_bf16_to_fp8_b128_rows(src_bf16, h_fp8.data(), h_sc.data(), N, K, 0, n_blks);
        }
        upload_bytes(dst.w, h_fp8.data(), h_fp8.size());
        upload_bytes(dst.scale_inv, h_sc.data(), h_sc.size() * sizeof(float));
        return h_fp8.size() + h_sc.size() * sizeof(float);
    };

    size_t bf16_auto_fp8_count = 0;

    auto match_hc = [&](const std::string& full_name, const SafetensorEntry& e, const std::string& rem,
                        HyperConnWeights& hc, const uint8_t* raw, size_t nbytes, size_t& out_uploaded) -> bool {
        if (rem == "hc_norm.weight") {
            validate_tensor_spec(full_name, e, "BF16", (size_t)cfg.hc_hidden_size() * 2);
            upload_bytes(hc.hc_norm, raw, nbytes); out_uploaded = nbytes; return true;
        }
        if (rem == "input_mix_weight_down.weight") {
            validate_tensor_spec(full_name, e, "BF16", (size_t)cfg.hc_lowrank * cfg.hc_hidden_size() * 2);
            out_uploaded = hc.is_fp8 ? upload_bf16_as_fp8_b128(hc.mix_down_fp8, raw, nbytes)
                                     : (upload_bytes(hc.mix_down, raw, nbytes), nbytes);
            return true;
        }
        if (rem == "input_mix_weight_up.weight") {
            validate_tensor_spec(full_name, e, "BF16", (size_t)cfg.hc_hidden_size() * cfg.hc_lowrank * 2);
            out_uploaded = hc.is_fp8 ? upload_bf16_as_fp8_b128(hc.mix_up_fp8, raw, nbytes)
                                     : (upload_bytes(hc.mix_up, raw, nbytes), nbytes);
            return true;
        }
        if (rem == "block_inject_weight.weight" && hc.block_inject) {
            validate_tensor_spec(full_name, e, "BF16", (size_t)cfg.hc_count * cfg.hc_hidden_size() * 2);
            upload_bytes(hc.block_inject, raw, nbytes);
            out_uploaded = nbytes;
            return true;
        }
        return false;
    };

    auto match_fp8 = [&](const std::string& full_name, const SafetensorEntry& e, const std::string& rem,
                         const char* base, FP8Block128Weight& w,
                         const uint8_t* raw, size_t nbytes, size_t& out_uploaded) -> bool {
        std::string kw = std::string(base) + ".weight";
        std::string ks = std::string(base) + ".weight_scale_inv";
        if (rem == kw) {
            if (e.dtype == "BF16") {
                validate_tensor_spec(full_name, e, "BF16", (size_t)w.N * w.K * 2);
                out_uploaded = upload_bf16_as_fp8_b128(w, raw, nbytes);
                ++bf16_auto_fp8_count;
                return true;
            }
            validate_tensor_spec(full_name, e, "F8_E4M3", (size_t)w.N * w.K);
            upload_bytes(w.w, raw, nbytes);
            out_uploaded = nbytes;
            return true;
        }
        if (rem == ks) {
            size_t sc_bytes = (size_t)((w.N + 127) / 128) * ((w.K + 127) / 128) * sizeof(float);
            validate_tensor_spec(full_name, e, "F32", sc_bytes);
            upload_bytes(w.scale_inv, raw, nbytes);
            out_uploaded = nbytes;
            return true;
        }
        return false;
    };

    size_t loaded_gpu_tensors = 0;
    size_t loaded_host_tensors = 0;
    size_t skipped_tensors = 0;
    size_t gpu_bytes_uploaded = 0;

    for (size_t si = 0; si < shard_paths.size(); ++si) {
        SafetensorsShard shard = parse_safetensors_header(shard_paths[si]);

        // Quick check: does this shard contain any tensor we need?
        bool shard_needed = false;
        for (const auto& [name, entry] : shard.tensors) {
            if (starts_with(name, "model.visual.") || starts_with(name, "mtp.")) continue;
            if (skip_engram && name.find("ngram_embedding.shard_") != std::string::npos) continue;
            int li = -1;
            std::string lr;
            if (parse_indexed(name, "model.language_model.layers.", li, lr) && li >= num_layers) continue;
            shard_needed = true;
            break;
        }
        if (!shard_needed) continue;

        MappedFile mf;
        if (!mf.open(shard.filepath)) {
            throw std::runtime_error("[l4-engine] Failed to mmap " + shard.filepath);
        }

        // Collect all keys in file-offset order so disk/page reads are strictly sequential!
        struct KeyRef {
            const std::string* name;
            const SafetensorEntry* entry;
        };
        std::vector<KeyRef> ordered;
        ordered.reserve(shard.tensors.size());
        for (const auto& kv : shard.tensors) {
            ordered.push_back({&kv.first, &kv.second});
        }
        std::sort(ordered.begin(), ordered.end(), [](const KeyRef& a, const KeyRef& b) {
            return a.entry->offset_start < b.entry->offset_start;
        });

        for (const auto& kr : ordered) {
            const std::string& name = *kr.name;
            const SafetensorEntry& e = *kr.entry;
            const uint8_t* raw = mf.data + shard.data_base_offset + e.offset_start;
            const size_t nbytes = e.nbytes();

            if (starts_with(name, "model.visual.") || starts_with(name, "mtp.")) {
                ++skipped_tensors;
                continue;
            }

            // Root tensors
            if (name == "model.language_model.embed_tokens.weight") {
                validate_tensor_spec(name, e, "BF16", (size_t)cfg.vocab_size * cfg.hidden_size * 2);
                std::memcpy(W.host.embed_tokens.data(), raw, nbytes);
                ++loaded_host_tensors;
                continue;
            }
            if (name == "lm_head.weight") {
                validate_tensor_spec(name, e, "BF16", (size_t)cfg.vocab_size * cfg.hidden_size * 2);
                if (W.lm_head_is_fp8) {
                    // On-the-fly multi-threaded per-row BF16 -> FP8 E4M3 quantization (970 MiB -> 486 MiB)
                    const int V = cfg.vocab_size;
                    const int H = cfg.hidden_size;
                    std::vector<uint8_t> h_fp8((size_t)V * H);
                    std::vector<float> h_scale(V);
                    const uint16_t* src_bf16 = reinterpret_cast<const uint16_t*>(raw);
                    int nthreads = 6;
                    std::vector<std::thread> pool;
                    for (int tid = 0; tid < nthreads; ++tid) {
                        pool.emplace_back([&, tid]() {
                            int r0 = (int)((int64_t)V * tid / nthreads);
                            int r1 = (int)((int64_t)V * (tid + 1) / nthreads);
                            for (int r = r0; r < r1; ++r) {
                                const uint16_t* row = src_bf16 + (size_t)r * H;
                                float amax = 0.0f;
                                for (int c = 0; c < H; ++c) {
                                    float v = std::fabs(bf16_bits_to_f32(row[c]));
                                    if (v > amax) amax = v;
                                }
                                float sc = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
                                float inv_sc = 1.0f / sc;
                                h_scale[r] = sc;
                                uint8_t* dst_row = h_fp8.data() + (size_t)r * H;
                                for (int c = 0; c < H; ++c) {
                                    dst_row[c] = f32_to_fp8_e4m3_host(bf16_bits_to_f32(row[c]) * inv_sc);
                                }
                            }
                        });
                    }
                    for (auto& th : pool) th.join();
                    upload_bytes(W.lm_head_fp8_w, h_fp8.data(), h_fp8.size());
                    upload_bytes(W.lm_head_fp8_scale, h_scale.data(), h_scale.size() * sizeof(float));
                    gpu_bytes_uploaded += h_fp8.size() + h_scale.size() * sizeof(float);
                } else {
                    upload_bytes(W.lm_head_bf16_w, raw, nbytes);
                    gpu_bytes_uploaded += nbytes;
                }
                ++loaded_gpu_tensors;
                continue;
            }
            if (starts_with(name, "model.language_model.hyper_connection_mixer.")) {
                std::string rem = name.substr(std::strlen("model.language_model.hyper_connection_mixer."));
                size_t up = 0;
                if (match_hc(name, e, rem, W.final_hc_mixer, raw, nbytes, up)) {
                    ++loaded_gpu_tensors;
                    gpu_bytes_uploaded += up;
                }
                continue;
            }

            // Per-layer tensors
            int layer_idx = -1;
            std::string lrem;
            if (!parse_indexed(name, "model.language_model.layers.", layer_idx, lrem)) {
                ++skipped_tensors;
                continue;
            }
            if (layer_idx < 0 || layer_idx >= num_layers) {
                ++skipped_tensors;
                continue;
            }

            auto& lw = W.layers[layer_idx];

            // Hyper-connections
            if (starts_with(lrem, "attn_hyper_connection.")) {
                size_t up = 0;
                if (match_hc(name, e, lrem.substr(22), lw.attn_hc, raw, nbytes, up)) {
                    ++loaded_gpu_tensors; gpu_bytes_uploaded += up;
                }
                continue;
            }
            if (starts_with(lrem, "mlp_hyper_connection.")) {
                size_t up = 0;
                if (match_hc(name, e, lrem.substr(21), lw.mlp_hc, raw, nbytes, up)) {
                    ++loaded_gpu_tensors; gpu_bytes_uploaded += up;
                }
                continue;
            }

            // Linear attention (GDN)
            if (starts_with(lrem, "linear_attn.")) {
                std::string r = lrem.substr(12);
                size_t up = 0;
                if (match_fp8(name, e, r, "in_proj_qkv", lw.gdn.in_proj_qkv, raw, nbytes, up) ||
                    match_fp8(name, e, r, "in_proj_z",   lw.gdn.in_proj_z,   raw, nbytes, up) ||
                    match_fp8(name, e, r, "out_proj",    lw.gdn.out_proj,    raw, nbytes, up)) {
                    ++loaded_gpu_tensors; gpu_bytes_uploaded += up;
                } else if (r == "in_proj_a.weight") {
                    validate_tensor_spec(name, e, "BF16", (size_t)cfg.linear_num_value_heads * cfg.hidden_size * 2);
                    upload_bytes(lw.gdn.in_proj_a, raw, nbytes);
                    ++loaded_gpu_tensors; gpu_bytes_uploaded += nbytes;
                } else if (r == "in_proj_b.weight") {
                    validate_tensor_spec(name, e, "BF16", (size_t)cfg.linear_num_value_heads * cfg.hidden_size * 2);
                    upload_bytes(lw.gdn.in_proj_b, raw, nbytes);
                    ++loaded_gpu_tensors; gpu_bytes_uploaded += nbytes;
                } else if (r == "conv1d.weight") {
                    validate_tensor_spec(name, e, "BF16", (size_t)cfg.linear_conv_dim() * cfg.linear_conv_kernel_dim * 2);
                    upload_bytes(lw.gdn.conv1d_w, raw, nbytes);
                    ++loaded_gpu_tensors; gpu_bytes_uploaded += nbytes;
                } else if (r == "norm.weight") {
                    validate_tensor_spec(name, e, "BF16", (size_t)cfg.linear_value_head_dim * 2);
                    upload_bytes(lw.gdn.norm_w, raw, nbytes);
                    ++loaded_gpu_tensors; gpu_bytes_uploaded += nbytes;
                } else if (r == "A_log") {
                    if (e.dtype == "BF16") {
                        validate_tensor_spec(name, e, "BF16", (size_t)cfg.linear_num_value_heads * 2);
                        upload_bf16_as_f32(lw.gdn.A_log, raw, cfg.linear_num_value_heads);
                    } else {
                        validate_tensor_spec(name, e, "F32", (size_t)cfg.linear_num_value_heads * 4);
                        upload_bytes(lw.gdn.A_log, raw, nbytes);
                    }
                    ++loaded_gpu_tensors; gpu_bytes_uploaded += cfg.linear_num_value_heads * 4;
                } else if (r == "dt_bias") {
                    if (e.dtype == "BF16") {
                        validate_tensor_spec(name, e, "BF16", (size_t)cfg.linear_num_value_heads * 2);
                        upload_bf16_as_f32(lw.gdn.dt_bias, raw, cfg.linear_num_value_heads);
                    } else {
                        validate_tensor_spec(name, e, "F32", (size_t)cfg.linear_num_value_heads * 4);
                        upload_bytes(lw.gdn.dt_bias, raw, nbytes);
                    }
                    ++loaded_gpu_tensors; gpu_bytes_uploaded += cfg.linear_num_value_heads * 4;
                }
                continue;
            }

            // Full attention (QSA + Indexer)
            if (starts_with(lrem, "self_attn.")) {
                std::string r = lrem.substr(10);
                size_t up = 0;
                if (match_fp8(name, e, r, "q_proj", lw.qsa.q_proj, raw, nbytes, up) ||
                    match_fp8(name, e, r, "k_proj", lw.qsa.k_proj, raw, nbytes, up) ||
                    match_fp8(name, e, r, "v_proj", lw.qsa.v_proj, raw, nbytes, up) ||
                    match_fp8(name, e, r, "o_proj", lw.qsa.o_proj, raw, nbytes, up)) {
                    ++loaded_gpu_tensors; gpu_bytes_uploaded += up;
                } else if (r == "q_norm.weight") {
                    validate_tensor_spec(name, e, "BF16", (size_t)cfg.head_dim * 2);
                    upload_bytes(lw.qsa.q_norm, raw, nbytes);
                    ++loaded_gpu_tensors; gpu_bytes_uploaded += nbytes;
                } else if (r == "k_norm.weight") {
                    validate_tensor_spec(name, e, "BF16", (size_t)cfg.head_dim * 2);
                    upload_bytes(lw.qsa.k_norm, raw, nbytes);
                    ++loaded_gpu_tensors; gpu_bytes_uploaded += nbytes;
                } else if (r == "indexer.index_qk_proj.weight") {
                    validate_tensor_spec(name, e, "BF16", (size_t)(cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim * cfg.hidden_size * 2);
                    upload_bytes(lw.qsa.index_qk_proj, raw, nbytes);
                    ++loaded_gpu_tensors; gpu_bytes_uploaded += nbytes;
                } else if (r == "indexer.q_layernorm.weight") {
                    validate_tensor_spec(name, e, "BF16", (size_t)cfg.indexer_head_dim * 2);
                    upload_bytes(lw.qsa.index_q_norm, raw, nbytes);
                    ++loaded_gpu_tensors; gpu_bytes_uploaded += nbytes;
                } else if (r == "indexer.k_layernorm.weight") {
                    validate_tensor_spec(name, e, "BF16", (size_t)cfg.indexer_head_dim * 2);
                    upload_bytes(lw.qsa.index_k_norm, raw, nbytes);
                    ++loaded_gpu_tensors; gpu_bytes_uploaded += nbytes;
                }
                continue;
            }

            // Layer 1 PLE / Engram
            if (starts_with(lrem, "ple.")) {
                std::string r = lrem.substr(4);
                if (r == "key_proj.weight") { validate_tensor_spec(name, e, "BF16", (size_t)cfg.hc_hidden_size() * cfg.hidden_size * 2); upload_bytes(lw.ple.key_proj, raw, nbytes); ++loaded_gpu_tensors; gpu_bytes_uploaded += nbytes; }
                else if (r == "value_proj.weight") { validate_tensor_spec(name, e, "BF16", (size_t)cfg.hidden_size * cfg.hidden_size * 2); upload_bytes(lw.ple.value_proj, raw, nbytes); ++loaded_gpu_tensors; gpu_bytes_uploaded += nbytes; }
                else if (r == "norm_key.weight") { validate_tensor_spec(name, e, "BF16", (size_t)cfg.hc_hidden_size() * 2); upload_bytes(lw.ple.norm_key, raw, nbytes); ++loaded_gpu_tensors; gpu_bytes_uploaded += nbytes; }
                else if (r == "norm_query.weight") { validate_tensor_spec(name, e, "BF16", (size_t)cfg.hc_hidden_size() * 2); upload_bytes(lw.ple.norm_query, raw, nbytes); ++loaded_gpu_tensors; gpu_bytes_uploaded += nbytes; }
                else if (r == "norm_conv.weight") { validate_tensor_spec(name, e, "BF16", (size_t)cfg.hc_hidden_size() * 2); upload_bytes(lw.ple.norm_conv, raw, nbytes); ++loaded_gpu_tensors; gpu_bytes_uploaded += nbytes; }
                else if (r == "conv1d.weight") { validate_tensor_spec(name, e, "BF16", (size_t)cfg.hc_hidden_size() * 4 * 2); upload_bytes(lw.ple.conv1d_w, raw, nbytes); ++loaded_gpu_tensors; gpu_bytes_uploaded += nbytes; }
                else if (r == "ple_embedding.layer_multipliers") {
                    validate_tensor_spec(name, e, "I64", sizeof(W.host.layer_multipliers));
                    std::memcpy(W.host.layer_multipliers, raw, sizeof(W.host.layer_multipliers));
                    ++loaded_host_tensors;
                } else if (r == "ple_embedding.ngram_heads_offsets") {
                    validate_tensor_spec(name, e, "I64", sizeof(W.host.ngram_heads_offsets));
                    std::memcpy(W.host.ngram_heads_offsets, raw, sizeof(W.host.ngram_heads_offsets));
                    ++loaded_host_tensors;
                } else if (r == "ple_embedding.ngram_heads_vocab_sizes") {
                    validate_tensor_spec(name, e, "I64", sizeof(W.host.ngram_heads_vocab_sizes));
                    std::memcpy(W.host.ngram_heads_vocab_sizes, raw, sizeof(W.host.ngram_heads_vocab_sizes));
                    ++loaded_host_tensors;
                } else if (r == "ple_embedding.ngram_embedding.weight_scale") {
                    validate_tensor_spec(name, e, "F32", sizeof(float));
                    std::memcpy(&W.host.ngram_weight_scale, raw, sizeof(float));
                    ++loaded_host_tensors;
                } else if (starts_with(r, "ple_embedding.ngram_embedding.shard_")) {
                    if (skip_engram) { ++skipped_tensors; continue; }
                    int sh_idx = -1;
                    std::string sh_rem;
                    if (parse_indexed(r, "ple_embedding.ngram_embedding.shard_", sh_idx, sh_rem) && sh_rem == "weight") {
                        if (sh_idx < 0 || sh_idx >= cfg.split_ngram_parts) {
                            throw std::runtime_error("[l4-engine] Engram shard index out of bounds: " + std::to_string(sh_idx) + " in " + name);
                        }
                        if (e.dtype != "F8_E4M3" && e.dtype != "U8") {
                            throw std::runtime_error("[l4-engine] Engram shard unexpected dtype " + e.dtype + " for " + name);
                        }
                        if (!e.shape.empty()) W.host.rows_per_shard = e.shape[0];
                        W.host.ngram_shards[sh_idx].resize(nbytes);
                        std::memcpy(W.host.ngram_shards[sh_idx].data(), raw, nbytes);
                        ++loaded_host_tensors;
                    }
                }
                continue;
            }

            // Sparse MoE (Router + Shared Expert + 256 NVFP4 Routed Experts)
            if (starts_with(lrem, "mlp.")) {
                std::string r = lrem.substr(4);
                size_t up = 0;
                if (r == "gate.weight") {
                    validate_tensor_spec(name, e, "BF16", (size_t)cfg.num_experts * cfg.hidden_size * 2);
                    upload_bytes(lw.moe.router_w, raw, nbytes);
                    ++loaded_gpu_tensors; gpu_bytes_uploaded += nbytes;
                } else if (r == "shared_expert_gate.weight") {
                    validate_tensor_spec(name, e, "BF16", (size_t)cfg.hidden_size * 2);
                    upload_bytes(lw.moe.shared_gate_w, raw, nbytes);
                    ++loaded_gpu_tensors; gpu_bytes_uploaded += nbytes;
                } else if (match_fp8(name, e, r, "shared_expert.gate_proj", lw.moe.shared_gate, raw, nbytes, up) ||
                           match_fp8(name, e, r, "shared_expert.up_proj",   lw.moe.shared_up,   raw, nbytes, up) ||
                           match_fp8(name, e, r, "shared_expert.down_proj", lw.moe.shared_down, raw, nbytes, up)) {
                    ++loaded_gpu_tensors; gpu_bytes_uploaded += up;
                } else if (starts_with(r, "experts.")) {
                    int exp_id = -1;
                    std::string erem;
                    if (parse_indexed(r, "experts.", exp_id, erem)) {
                        if (exp_id < 0 || exp_id >= cfg.num_experts) {
                            throw std::runtime_error("[l4-engine] MoE expert index out of bounds: " + std::to_string(exp_id) + " in " + name);
                        }
                        const size_t I = (size_t)cfg.moe_intermediate_size; // 512
                        const size_t H = (size_t)cfg.hidden_size;           // 2048
                        // Contiguous gate_up layout: [E, 2*I, H/2], where rows [0..I-1]=gate, [I..2I-1]=up
                        if (erem == "gate_proj.weight") {
                            validate_tensor_spec(name, e, "U8", I * (H / 2));
                            uint8_t* dst = lw.moe.experts.gate_up_w + ((size_t)exp_id * (2 * I)) * (H / 2);
                            upload_bytes(dst, raw, nbytes);
                            ++loaded_gpu_tensors; gpu_bytes_uploaded += nbytes;
                        } else if (erem == "up_proj.weight") {
                            validate_tensor_spec(name, e, "U8", I * (H / 2));
                            uint8_t* dst = lw.moe.experts.gate_up_w + ((size_t)exp_id * (2 * I) + I) * (H / 2);
                            upload_bytes(dst, raw, nbytes);
                            ++loaded_gpu_tensors; gpu_bytes_uploaded += nbytes;
                        } else if (erem == "gate_proj.weight_scale") {
                            validate_tensor_spec(name, e, "F8_E4M3", I * (H / 16), "U8");
                            uint8_t* dst = lw.moe.experts.gate_up_s + ((size_t)exp_id * (2 * I)) * (H / 16);
                            upload_bytes(dst, raw, nbytes);
                            ++loaded_gpu_tensors; gpu_bytes_uploaded += nbytes;
                        } else if (erem == "up_proj.weight_scale") {
                            validate_tensor_spec(name, e, "F8_E4M3", I * (H / 16), "U8");
                            uint8_t* dst = lw.moe.experts.gate_up_s + ((size_t)exp_id * (2 * I) + I) * (H / 16);
                            upload_bytes(dst, raw, nbytes);
                            ++loaded_gpu_tensors; gpu_bytes_uploaded += nbytes;
                        } else if (erem == "gate_proj.weight_scale_2") {
                            validate_tensor_spec(name, e, "F32", sizeof(float));
                            std::memcpy(&h_gu_s2[layer_idx][exp_id * 2 + 0], raw, sizeof(float));
                            ++loaded_gpu_tensors;
                        } else if (erem == "up_proj.weight_scale_2") {
                            validate_tensor_spec(name, e, "F32", sizeof(float));
                            std::memcpy(&h_gu_s2[layer_idx][exp_id * 2 + 1], raw, sizeof(float));
                            ++loaded_gpu_tensors;
                        } else if (erem == "down_proj.weight") {
                            validate_tensor_spec(name, e, "U8", H * (I / 2));
                            uint8_t* dst = lw.moe.experts.down_w + (size_t)exp_id * H * (I / 2);
                            upload_bytes(dst, raw, nbytes);
                            ++loaded_gpu_tensors; gpu_bytes_uploaded += nbytes;
                        } else if (erem == "down_proj.weight_scale") {
                            validate_tensor_spec(name, e, "F8_E4M3", H * (I / 16), "U8");
                            uint8_t* dst = lw.moe.experts.down_s + (size_t)exp_id * H * (I / 16);
                            upload_bytes(dst, raw, nbytes);
                            ++loaded_gpu_tensors; gpu_bytes_uploaded += nbytes;
                        } else if (erem == "down_proj.weight_scale_2") {
                            validate_tensor_spec(name, e, "F32", sizeof(float));
                            std::memcpy(&h_dn_s2[layer_idx][exp_id], raw, sizeof(float));
                            ++loaded_gpu_tensors;
                        } else if (erem.find("input_scale") != std::string::npos) {
                            // Activation input_scale unused in weight-only dequant path (BF16/FP16 acts)
                            ++skipped_tensors;
                        }
                    }
                }
                continue;
            }
        }

        mf.close();
        if (verbose) {
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("[loader] Shard %zu/%zu done (%.1fs) | GPU uploaded: %.2f GiB | host tensors: %zu\n",
                        si + 1, shard_paths.size(), dt, gpu_bytes_uploaded / (1024.0 * 1024.0 * 1024.0),
                        loaded_host_tensors);
            std::fflush(stdout);
        }
    }

    // Upload batched weight_scale_2 arrays for all loaded layers
    for (int l = 0; l < num_layers; ++l) {
        upload_bytes(W.layers[l].moe.experts.gate_up_s2, h_gu_s2[l].data(), h_gu_s2[l].size() * sizeof(float));
        upload_bytes(W.layers[l].moe.experts.down_s2,    h_dn_s2[l].data(), h_dn_s2[l].size() * sizeof(float));
        gpu_bytes_uploaded += (h_gu_s2[l].size() + h_dn_s2[l].size()) * sizeof(float);
    }

    pinned_guard.release();

    // Verify expected tensor counts so missing/misnamed weights fail loudly!
    size_t expected_gpu = 0;
    for (int l = 0; l < num_layers; ++l) {
        expected_gpu += 8; // attn_hc (4) + mlp_hc (4)
        expected_gpu += cfg.is_full_attn(l) ? 13 : 12; // QSA (13) vs GDN (12)
        if (l == cfg.ple_layer_idx) expected_gpu += 6; // PLE device tensors
        expected_gpu += 8; // router + shared_gate_w + 3 FP8 shared (6)
        expected_gpu += (size_t)cfg.num_experts * 9; // 256 * (gate/up/down x {w, s, s2})
    }
    if (num_layers == cfg.num_hidden_layers) {
        expected_gpu += 4; // final_hc_mixer (3) + lm_head (1)
    }
    if (bf16_auto_fp8_count <= expected_gpu) expected_gpu -= bf16_auto_fp8_count;

    if (verbose) {
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[loader] Complete in %.2fs | GPU tensors: %zu (expected >= %zu), %.2f GiB | Host tensors: %zu | Skipped: %zu\n",
                    dt, loaded_gpu_tensors, expected_gpu, gpu_bytes_uploaded / (1024.0 * 1024.0 * 1024.0),
                    loaded_host_tensors, skipped_tensors);
        std::fflush(stdout);
    }
    if (loaded_gpu_tensors < expected_gpu) {
        throw std::runtime_error("[l4-engine] ERROR: Loaded only " + std::to_string(loaded_gpu_tensors) +
                                 " GPU tensors, expected at least " + std::to_string(expected_gpu) + "!");
    }
}

} // namespace l4
