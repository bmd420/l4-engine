// csrc/core/http_stream_loader.hpp
// Zero-disk multi-stream HTTP Range safetensors ingestion engine for Google Colab L4.
// Uses runtime dlopen("libcurl.so.4") so l4_core links only libcuda/libcudart with zero extra deps.
#pragma once

#include "safetensors_loader.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace l4 {

enum class StreamTargetKind : uint8_t {
    GPU_RAW,          // Copy raw bytes directly to GPU device pointer `dst`
    HOST_RAW,         // Copy raw bytes directly to Host RAM pointer `dst` (zero intermediate copy!)
    GPU_BF16_TO_F32,  // Convert BF16 -> FP32 and upload to GPU `dst` (A_log, dt_bias)
    GPU_FP8_B128,     // On-the-fly 128-row-strip BF16 -> FP8 E4M3 + F32 block scales -> GPU (dst, dst_scale)
    GPU_FP8_PER_ROW,  // On-the-fly 256-row-strip BF16 -> FP8 E4M3 + F32 row scales -> GPU (dst, dst_scale)
};

struct StreamTensorTarget {
    StreamTargetKind kind = StreamTargetKind::GPU_RAW;
    void* dst = nullptr;         // GPU device pointer or Host RAM pointer
    float* dst_scale = nullptr;  // GPU device scale pointer (for FP8 quant targets)
    int N = 0;
    int K = 0;
    size_t expected_bytes = 0;
    bool is_gpu = true;
};

struct PlannedTensor {
    size_t abs_start = 0; // byte offset in remote shard file
    size_t abs_end = 0;   // exclusive byte offset in remote shard file
    StreamTensorTarget target;
};

struct HttpStreamSegment {
    std::string url;
    std::string shard_name;
    size_t abs_start = 0;
    size_t abs_end = 0; // exclusive
    std::vector<PlannedTensor> tensors; // sorted by abs_start, strictly disjoint
};

struct HttpStreamStats {
    size_t bytes_downloaded = 0;
    size_t gpu_bytes_uploaded = 0;
    size_t gpu_tensors = 0;
    size_t host_tensors = 0;
    double elapsed_sec = 0.0;
};

// Fetch an entire small remote file (or optional inclusive byte range [r0, r1]) into memory.
// Returns HTTP status code (200/206 on success; throws/exits only when `allow_404 == false`).
long http_fetch_bytes(
    const std::string& url,
    const std::string& hf_token,
    int64_t range_start,
    int64_t range_end_inclusive,
    std::vector<uint8_t>& out_bytes,
    bool allow_404 = false);

// Parse unique sorted shard filenames from Hugging Face model.safetensors.index.json bytes.
std::vector<std::string> parse_safetensors_index_shards(const std::vector<uint8_t>& index_json);

// Fetch and parse a remote .safetensors header using a minimal HTTP Range request (<= 256 KiB first).
SafetensorsShard fetch_remote_safetensors_header(
    const std::string& shard_url,
    const std::string& shard_label,
    const std::string& hf_token);

// Coalesce sorted PlannedTensors into parallel HTTP Range segments:
//  - merges consecutive tensors when gap <= max_gap_bytes (skips large unwanted regions over the wire!)
//  - splits contiguous segments around target_seg_bytes (aligned on tensor boundaries) for multi-stream speed.
std::vector<HttpStreamSegment> build_http_stream_segments(
    const std::string& shard_url,
    const std::string& shard_name,
    std::vector<PlannedTensor> tensors,
    size_t max_gap_bytes = 2ULL * 1024 * 1024,
    size_t target_seg_bytes = 512ULL * 1024 * 1024);

// Execute all planned HTTP segments concurrently across `num_workers` threads with:
//  - per-worker CUDA stream + double-buffered pinned HtoD DMA
//  - streaming strip quantization (zero whole-matrix temp RAM)
//  - automatic mid-stream Range resume on transient disconnects (up to 5 retries/segment)
HttpStreamStats execute_http_stream_segments(
    std::vector<HttpStreamSegment> segments,
    int num_workers,
    const std::string& hf_token,
    bool verbose,
    const char* log_tag = "http-stream");

} // namespace l4
