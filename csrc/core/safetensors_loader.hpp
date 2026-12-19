// csrc/core/safetensors_loader.hpp
// Zero-PyTorch C++20 safetensors parser and loader for willyb23/Qwen4-35B-A3B-NVFP4-FP8-Dense.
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

// Parse the JSON header of a single .safetensors file (zero external JSON deps).
SafetensorsShard parse_safetensors_header(const std::string& filepath);

// Load all Qwen4-35B-A3B weights from a directory containing model-*.safetensors
// into pre-allocated `weights` (device pointers in StaticVramSlab + host RAM tables).
// `max_layers`: if > 0, only load layers [0..max_layers-1] (useful for single-layer parity tests).
// `skip_engram`: if true, skip the 19.11 GiB ngram_embedding shards (for fast Layer 0 tests).
void load_qwen4_safetensors(
    const std::string& model_dir,
    Qwen4Weights& weights,
    int max_layers = -1,
    bool skip_engram = false,
    bool verbose = true);

// Load RadixArk/Qwen4-35B-A3B-Dflash2 model.safetensors into pre-allocated `dflash` slab + host codebooks.
void load_dflash2_safetensors(
    const std::string& dflash_dir,
    DFlash2Weights& dflash,
    bool verbose = true);

} // namespace l4
