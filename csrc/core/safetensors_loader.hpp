// csrc/core/safetensors_loader.hpp
// Zero-PyTorch C++20 safetensors parser & dual-mode loader (local mmap + zero-disk HTTP Range streaming)
// for Qwen4-35B-A3B (willyb23 NVFP4 + FP8-Dense) and RadixArk DFlash2.
#pragma once

#include "dflash2_weights.hpp"
#include "qwen4_weights.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace l4 {

struct SafetensorEntry {
    std::string dtype;
    std::vector<int64_t> shape;
    size_t offset_start = 0; // relative to data section start
    size_t offset_end = 0;

    size_t nbytes() const { return offset_end - offset_start; }
};

struct SafetensorsShard {
    std::string filepath;
    size_t data_base_offset = 0; // 8 + header_len
    std::unordered_map<std::string, SafetensorEntry> tensors;
};

// Parse safetensors JSON header directly from an in-memory buffer (zero external JSON deps).
SafetensorsShard parse_safetensors_header_bytes(
    const char* json_data,
    size_t json_len,
    size_t data_base_offset,
    const std::string& label);

// Parse the JSON header of a single local .safetensors file.
SafetensorsShard parse_safetensors_header(const std::string& filepath);

// Returns true if `source` is a remote HTTP(S) URL or HF repo ID rather than an existing local directory.
bool is_remote_model_source(const std::string& source);

// Convert an HF repo ID ("owner/repo", "hf://owner/repo@rev") or "http(s)://..." into a base URL.
std::string resolve_remote_base_url(const std::string& source);

// Load all Qwen4-35B-A3B weights from EITHER a local directory OR a remote HF repo / HTTP base URL
// (zero-disk streaming straight into Host RAM + L4 StaticVramSlab!).
void load_qwen4_safetensors(
    const std::string& model_source,
    Qwen4Weights& weights,
    int max_layers = -1,
    bool skip_engram = false,
    bool verbose = true,
    int http_streams = 12,
    const std::string& hf_token = "");

// Load RadixArk/Qwen4-35B-A3B-Dflash2 from EITHER a local directory OR a remote HF repo / HTTP base URL.
void load_dflash2_safetensors(
    const std::string& dflash_source,
    DFlash2Weights& dflash,
    bool verbose = true,
    int http_streams = 12,
    const std::string& hf_token = "");

} // namespace l4
