// tests/test_http_stream.cpp
// Deterministic bit-exact verification of zero-disk HTTP Range safetensors streaming
// across all 5 StreamTargetKinds, skipped gaps, HTTP 302 redirects, and mid-stream drop resume.
#include "../csrc/core/cuda_utils.cuh"
#include "../csrc/core/http_stream_loader.hpp"
#include "../csrc/core/safetensors_loader.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace l4;

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: test_http_stream <http_base_url> <local_shard_path>\n");
        return 2;
    }
    const std::string base_url = argv[1];
    const std::string local_path = argv[2];

    // 1. Parse local ground-truth shard bytes
    SafetensorsShard local_sh = parse_safetensors_header(local_path);
    std::ifstream lf(local_path, std::ios::binary | std::ios::ate);
    if (!lf) {
        std::fprintf(stderr, "[test_http_stream] Cannot open local shard %s\n", local_path.c_str());
        return 1;
    }
    size_t fsize = (size_t)lf.tellg();
    lf.seekg(0);
    std::vector<uint8_t> local_file(fsize);
    lf.read(reinterpret_cast<char*>(local_file.data()), (std::streamsize)fsize);

    // 2. Test index.json parsing + remote header fetch over HTTP (with 302 redirect!)
    std::vector<uint8_t> idx_bytes;
    http_fetch_bytes(base_url + "/model.safetensors.index.json", "dummy-test-token", -1, -1, idx_bytes, false);
    auto shards = parse_safetensors_index_shards(idx_bytes);
    if (shards.size() != 1 || shards[0] != "shard_test.safetensors") {
        std::fprintf(stderr, "[test_http_stream] FAIL: unexpected index shards (%zu)\n", shards.size());
        return 1;
    }

    const std::string shard_url = base_url + "/" + shards[0];
    SafetensorsShard remote_sh = fetch_remote_safetensors_header(shard_url, shards[0], "dummy-test-token");
    if (remote_sh.data_base_offset != local_sh.data_base_offset ||
        remote_sh.tensors.size() != local_sh.tensors.size()) {
        std::fprintf(stderr, "[test_http_stream] FAIL: header mismatch (%zu vs %zu)\n",
                     remote_sh.tensors.size(), local_sh.tensors.size());
        return 1;
    }

    // 3. Allocate GPU + Host targets for all 5 StreamTargetKinds (skipping "skip_blob"!)
    const auto& e_host = remote_sh.tensors.at("host_blob");
    const auto& e_gpu  = remote_sh.tensors.at("gpu_raw_blob");
    const auto& e_f32  = remote_sh.tensors.at("bf16_to_f32");
    const auto& e_b128 = remote_sh.tensors.at("fp8_b128_mat"); // [384, 512] BF16
    const auto& e_row  = remote_sh.tensors.at("fp8_row_mat");  // [700, 2048] BF16
    const auto& e_skip = remote_sh.tensors.at("skip_blob");

    std::vector<uint8_t> h_got(e_host.nbytes(), 0);
    uint8_t* d_gpu_raw = nullptr;
    float* d_f32 = nullptr;
    uint8_t *d_b128_w = nullptr, *d_row_w = nullptr;
    float *d_b128_s = nullptr, *d_row_s = nullptr;

    const int B_N = (int)e_b128.shape[0], B_K = (int)e_b128.shape[1];
    const int R_N = (int)e_row.shape[0],  R_K = (int)e_row.shape[1];
    CHECK_CUDA(cudaMalloc(&d_gpu_raw, e_gpu.nbytes()));
    CHECK_CUDA(cudaMalloc(&d_f32, (e_f32.nbytes() / 2) * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_b128_w, (size_t)B_N * B_K));
    CHECK_CUDA(cudaMalloc(&d_b128_s, (size_t)((B_N + 127) / 128) * ((B_K + 127) / 128) * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_row_w, (size_t)R_N * R_K));
    CHECK_CUDA(cudaMalloc(&d_row_s, (size_t)R_N * sizeof(float)));

    std::vector<PlannedTensor> planned;
    auto add = [&](const SafetensorEntry& e, StreamTensorTarget t) {
        planned.push_back({remote_sh.data_base_offset + e.offset_start,
                           remote_sh.data_base_offset + e.offset_end, t});
    };
    add(e_host, {StreamTargetKind::HOST_RAW, h_got.data(), nullptr, 0, 0, e_host.nbytes(), false});
    add(e_gpu,  {StreamTargetKind::GPU_RAW, d_gpu_raw, nullptr, 0, 0, e_gpu.nbytes(), true});
    add(e_f32,  {StreamTargetKind::GPU_BF16_TO_F32, d_f32, nullptr, 0, 0, e_f32.nbytes(), true});
    add(e_b128, {StreamTargetKind::GPU_FP8_B128, d_b128_w, d_b128_s, B_N, B_K, e_b128.nbytes(), true});
    add(e_row,  {StreamTargetKind::GPU_FP8_PER_ROW, d_row_w, d_row_s, R_N, R_K, e_row.nbytes(), true});

    // Use max_gap=1 MiB so the 4 MiB skip_blob splits into 2 separate HTTP Range segments!
    auto segs = build_http_stream_segments(shard_url, shards[0], std::move(planned),
                                           1ULL * 1024 * 1024, 64ULL * 1024 * 1024);
    if (segs.size() < 2) {
        std::fprintf(stderr, "[test_http_stream] FAIL: expected >= 2 segments skipping %zu B gap, got %zu\n",
                     e_skip.nbytes(), segs.size());
        return 1;
    }

    HttpStreamStats st = execute_http_stream_segments(std::move(segs), 4, "dummy-test-token", true, "test-http");

    // Verify skip_blob was NEVER downloaded over the wire!
    size_t expected_dl = e_host.nbytes() + e_gpu.nbytes() + e_f32.nbytes() + e_b128.nbytes() + e_row.nbytes();
    if (st.bytes_downloaded > expected_dl + 4096) {
        std::fprintf(stderr, "[test_http_stream] FAIL: downloaded %zu B, expected <= %zu B (skip_blob leaked!)\n",
                     st.bytes_downloaded, expected_dl);
        return 1;
    }

    auto raw_ptr = [&](const SafetensorEntry& e) {
        return local_file.data() + local_sh.data_base_offset + e.offset_start;
    };

    // 4a. Check HOST_RAW bit-exact
    if (std::memcmp(h_got.data(), raw_ptr(e_host), e_host.nbytes()) != 0) {
        std::fprintf(stderr, "[test_http_stream] FAIL: HOST_RAW mismatch!\n");
        return 1;
    }

    // 4b. Check GPU_RAW bit-exact
    std::vector<uint8_t> got_gpu(e_gpu.nbytes());
    CHECK_CUDA(cudaMemcpy(got_gpu.data(), d_gpu_raw, got_gpu.size(), cudaMemcpyDeviceToHost));
    if (std::memcmp(got_gpu.data(), raw_ptr(e_gpu), e_gpu.nbytes()) != 0) {
        std::fprintf(stderr, "[test_http_stream] FAIL: GPU_RAW mismatch!\n");
        return 1;
    }

    // 4c. Check GPU_BF16_TO_F32 bit-exact
    size_t f32_cnt = e_f32.nbytes() / 2;
    std::vector<float> got_f32(f32_cnt), ref_f32(f32_cnt);
    CHECK_CUDA(cudaMemcpy(got_f32.data(), d_f32, f32_cnt * sizeof(float), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < f32_cnt; ++i) {
        uint16_t b; std::memcpy(&b, raw_ptr(e_f32) + i * 2, 2);
        ref_f32[i] = bf16_bits_to_f32(b);
    }
    if (std::memcmp(got_f32.data(), ref_f32.data(), f32_cnt * sizeof(float)) != 0) {
        std::fprintf(stderr, "[test_http_stream] FAIL: GPU_BF16_TO_F32 mismatch!\n");
        return 1;
    }

    // 4d. Check GPU_FP8_B128 bit-exact vs whole-matrix quantize_bf16_to_fp8_b128_rows!
    int n_blks = (B_N + 127) / 128, k_blks = (B_K + 127) / 128;
    std::vector<uint8_t> got_bw((size_t)B_N * B_K), ref_bw((size_t)B_N * B_K);
    std::vector<float> got_bs((size_t)n_blks * k_blks), ref_bs((size_t)n_blks * k_blks);
    CHECK_CUDA(cudaMemcpy(got_bw.data(), d_b128_w, got_bw.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(got_bs.data(), d_b128_s, got_bs.size() * 4, cudaMemcpyDeviceToHost));
    quantize_bf16_to_fp8_b128_rows(reinterpret_cast<const uint16_t*>(raw_ptr(e_b128)),
                                   ref_bw.data(), ref_bs.data(), B_N, B_K, 0, n_blks);
    if (got_bw != ref_bw || std::memcmp(got_bs.data(), ref_bs.data(), ref_bs.size() * 4) != 0) {
        std::fprintf(stderr, "[test_http_stream] FAIL: GPU_FP8_B128 streaming != whole-matrix!\n");
        return 1;
    }

    // 4e. Check GPU_FP8_PER_ROW bit-exact vs reference!
    std::vector<uint8_t> got_rw((size_t)R_N * R_K), ref_rw((size_t)R_N * R_K);
    std::vector<float> got_rs(R_N), ref_rs(R_N);
    CHECK_CUDA(cudaMemcpy(got_rw.data(), d_row_w, got_rw.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(got_rs.data(), d_row_s, got_rs.size() * 4, cudaMemcpyDeviceToHost));
    const uint16_t* src_r = reinterpret_cast<const uint16_t*>(raw_ptr(e_row));
    for (int r = 0; r < R_N; ++r) {
        float amax = 0.0f;
        for (int c = 0; c < R_K; ++c) amax = std::max(amax, std::fabs(bf16_bits_to_f32(src_r[(size_t)r * R_K + c])));
        float sc = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
        float inv_sc = 1.0f / sc;
        ref_rs[r] = sc;
        for (int c = 0; c < R_K; ++c) {
            ref_rw[(size_t)r * R_K + c] = f32_to_fp8_e4m3_host(bf16_bits_to_f32(src_r[(size_t)r * R_K + c]) * inv_sc);
        }
    }
    if (got_rw != ref_rw || std::memcmp(got_rs.data(), ref_rs.data(), ref_rs.size() * 4) != 0) {
        std::fprintf(stderr, "[test_http_stream] FAIL: GPU_FP8_PER_ROW streaming != reference!\n");
        return 1;
    }

    CHECK_CUDA(cudaFree(d_gpu_raw)); CHECK_CUDA(cudaFree(d_f32));
    CHECK_CUDA(cudaFree(d_b128_w));  CHECK_CUDA(cudaFree(d_b128_s));
    CHECK_CUDA(cudaFree(d_row_w));   CHECK_CUDA(cudaFree(d_row_s));

    if (argc >= 4) {
        bool rejected = false;
        try {
            std::vector<uint8_t> bad;
            http_fetch_bytes(argv[3], "dummy-test-token", 16, 127, bad, false);
        } catch (const std::exception& exc) {
            std::string msg = exc.what();
            if (msg.find("Content-Range") != std::string::npos) {
                rejected = true;
            } else {
                std::fprintf(stderr, "[test_http_stream] FAIL: unexpected error for bad Content-Range: %s\n", msg.c_str());
                return 1;
            }
        }
        if (!rejected) {
            std::fprintf(stderr, "[test_http_stream] FAIL: spoofed Content-Range was accepted!\n");
            return 1;
        }
        std::printf("[test_http_stream] Spoofed Content-Range rejection PASS!\n");
    }

    std::printf("[test_http_stream] ALL 5 STREAM TARGETS + GAP SKIP + REDIRECT + RESUME BIT-EXACT PASS!\n");
    return 0;
}
