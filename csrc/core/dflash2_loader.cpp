// csrc/core/dflash2_loader.cpp
// Bare-metal dual-mode loader (local mmap + zero-disk HTTP Range streaming) for RadixArk/Qwen4-35B-A3B-Dflash2.
// Quantizes dense projections to Block-128 FP8 on-the-fly (510 MiB -> 255 MiB VRAM) and parks
// candidate_selector codebooks (242.5 MiB) in Host RAM!
#include "http_stream_loader.hpp"
#include "safetensors_loader.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace l4 {

namespace {

bool df_starts_with(const std::string& s, const char* pref) {
    size_t n = std::strlen(pref);
    return s.size() >= n && s.compare(0, n, pref) == 0;
}

bool df_parse_layer(const std::string& s, int& idx, std::string& rest) {
    if (!df_starts_with(s, "layers.")) return false;
    size_t p = 7;
    if (p >= s.size() || s[p] < '0' || s[p] > '9') return false;
    int v = 0;
    while (p < s.size() && s[p] >= '0' && s[p] <= '9') { v = v * 10 + (s[p] - '0'); ++p; }
    if (p >= s.size() || s[p] != '.') return false;
    idx = v;
    rest = s.substr(p + 1);
    return true;
}

struct DFMappedFile {
    const uint8_t* data = nullptr;
    size_t size = 0;
#if defined(__linux__)
    int fd = -1;
#else
    std::vector<uint8_t> buf;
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
        buf.resize(size);
        f.read(reinterpret_cast<char*>(buf.data()), size);
        data = buf.data();
        return true;
#endif
    }
    void close() {
#if defined(__linux__)
        if (data) { ::munmap(const_cast<uint8_t*>(data), size); data = nullptr; }
        if (fd >= 0) { ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED); ::close(fd); fd = -1; }
#else
        buf.clear(); data = nullptr;
#endif
    }
    ~DFMappedFile() { close(); }
};

} // namespace

void load_dflash2_safetensors_http(
    const std::string& dflash_source,
    DFlash2Weights& D,
    bool verbose,
    int http_streams,
    const std::string& hf_token)
{
    auto t0 = std::chrono::steady_clock::now();
    const std::string base_url = resolve_remote_base_url(dflash_source);
    const std::string shard_url = base_url + "/model.safetensors";
    SafetensorsShard shard = fetch_remote_safetensors_header(shard_url, "dflash2/model.safetensors", hf_token);

    const auto& c = D.cfg;
    const int H = c.hidden_size, I = c.intermediate_size;
    const int QD = c.num_attention_heads * c.head_dim;
    const int KVD = c.num_key_value_heads * c.head_dim;
    const int conv_out = 2 * c.conv_kernel_size * c.conv_num_groups;

    std::vector<PlannedTensor> planned;
    planned.reserve(shard.tensors.size());

    auto add_raw = [&](const SafetensorEntry& e, void* dst, bool is_gpu) {
        planned.push_back({shard.data_base_offset + e.offset_start,
                           shard.data_base_offset + e.offset_end,
                           {is_gpu ? StreamTargetKind::GPU_RAW : StreamTargetKind::HOST_RAW,
                            dst, nullptr, 0, 0, e.nbytes(), is_gpu}});
    };
    auto add_lin = [&](const SafetensorEntry& e, const FP8Block128Weight& wf, __nv_bfloat16* wb, int N, int K) {
        if (e.nbytes() != (size_t)N * K * 2) {
            char msg[256];
            std::snprintf(msg, sizeof(msg), "[dflash2-stream] Linear size mismatch: got %zu expected %zu (%dx%d)",
                          e.nbytes(), (size_t)N * K * 2, N, K);
            throw std::runtime_error(msg);
        }
        if (D.is_fp8) {
            planned.push_back({shard.data_base_offset + e.offset_start,
                               shard.data_base_offset + e.offset_end,
                               {StreamTargetKind::GPU_FP8_B128, wf.w, wf.scale_inv, N, K, e.nbytes(), true}});
        } else {
            add_raw(e, wb, true);
        }
    };

    for (const auto& [name, e] : shard.tensors) {
        if (name == "fc.weight") add_lin(e, D.fc_fp8, D.fc_bf16, H, c.num_target_layers * H);
        else if (name == "hidden_norm.weight") add_raw(e, D.hidden_norm, true);
        else if (name == "norm.weight") add_raw(e, D.norm, true);
        else if (name == "candidate_selector.hidden_projection.weight") add_raw(e, D.selector_hidden_proj, true);
        else if (name == "candidate_selector.predecessor_codebook") {
            D.pred_codebook_bf16.resize(e.nbytes() / 2);
            add_raw(e, D.pred_codebook_bf16.data(), false);
        } else if (name == "candidate_selector.successor_codebook") {
            D.succ_codebook_bf16.resize(e.nbytes() / 2);
            add_raw(e, D.succ_codebook_bf16.data(), false);
        } else {
            int l = -1; std::string rem;
            if (!df_parse_layer(name, l, rem) || l < 0 || l >= c.num_hidden_layers) continue;
            auto& lw = D.layers[l];
            if (rem == "input_layernorm.weight") add_raw(e, lw.input_layernorm, true);
            else if (rem == "post_attention_layernorm.weight") add_raw(e, lw.post_attention_layernorm, true);
            else if (rem == "self_attn.q_norm.weight") add_raw(e, lw.q_norm, true);
            else if (rem == "self_attn.k_norm.weight") add_raw(e, lw.k_norm, true);
            else if (rem == "attention_conv.base_kernel") add_raw(e, lw.attn_conv.base_kernel, true);
            else if (rem == "attention_conv.kernel_projection.weight") add_lin(e, lw.attn_conv.kernel_proj_fp8, lw.attn_conv.kernel_proj_bf16, conv_out, H);
            else if (rem == "mlp_conv.base_kernel") add_raw(e, lw.mlp_conv.base_kernel, true);
            else if (rem == "mlp_conv.kernel_projection.weight") add_lin(e, lw.mlp_conv.kernel_proj_fp8, lw.mlp_conv.kernel_proj_bf16, conv_out, H);
            else if (rem == "self_attn.q_proj.weight") add_lin(e, lw.q_proj_fp8, lw.q_proj_bf16, QD, H);
            else if (rem == "self_attn.k_proj.weight") add_lin(e, lw.k_proj_fp8, lw.k_proj_bf16, KVD, H);
            else if (rem == "self_attn.v_proj.weight") add_lin(e, lw.v_proj_fp8, lw.v_proj_bf16, KVD, H);
            else if (rem == "self_attn.o_proj.weight") add_lin(e, lw.o_proj_fp8, lw.o_proj_bf16, H, QD);
            else if (rem == "mlp.gate_proj.weight") add_lin(e, lw.gate_proj_fp8, lw.gate_proj_bf16, I, H);
            else if (rem == "mlp.up_proj.weight")   add_lin(e, lw.up_proj_fp8,   lw.up_proj_bf16,   I, H);
            else if (rem == "mlp.down_proj.weight") add_lin(e, lw.down_proj_fp8, lw.down_proj_bf16, H, I);
        }
    }

    auto segs = build_http_stream_segments(
        shard_url, "dflash2/model.safetensors", std::move(planned),
        2ULL * 1024 * 1024, 128ULL * 1024 * 1024);
    HttpStreamStats st = execute_http_stream_segments(
        std::move(segs), http_streams, hf_token, verbose, "dflash2-stream");

    size_t loaded = st.gpu_tensors + st.host_tensors;
    if (loaded < 81) {
        throw std::runtime_error("[dflash2-stream] ERROR: Streamed only " + std::to_string(loaded) + " / 81 expected tensors!");
    }
    if (verbose) {
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[dflash2-stream] Streamed %zu tensors in %.2fs | VRAM: %.2f MiB (%s) | Host codebooks: %.2f MiB | Disk: 0 B\n",
                    loaded, dt, st.gpu_bytes_uploaded / 1048576.0, D.is_fp8 ? "FP8" : "BF16",
                    (D.pred_codebook_bf16.size() + D.succ_codebook_bf16.size()) * 2.0 / 1048576.0);
        std::fflush(stdout);
    }
}

void load_dflash2_safetensors(
    const std::string& dflash_dir,
    DFlash2Weights& D,
    bool verbose,
    int http_streams,
    const std::string& hf_token)
{
    if (is_remote_model_source(dflash_dir)) {
        load_dflash2_safetensors_http(dflash_dir, D, verbose, http_streams, hf_token);
        return;
    }
    auto t0 = std::chrono::steady_clock::now();
    std::string filepath = dflash_dir + "/model.safetensors";
    SafetensorsShard shard = parse_safetensors_header(filepath);

    DFMappedFile mf;
    if (!mf.open(filepath)) {
        throw std::runtime_error("[dflash2] Failed to open " + filepath);
    }

    constexpr size_t STAGE = 16ULL * 1024 * 1024;
    uint8_t* pinned = nullptr;
    CHECK_CUDA(cudaHostAlloc(&pinned, STAGE, cudaHostAllocDefault));

    auto upload_bytes = [&](void* dst, const void* src, size_t nb) {
        const uint8_t* s = static_cast<const uint8_t*>(src);
        uint8_t* d = static_cast<uint8_t*>(dst);
        size_t done = 0;
        while (done < nb) {
            size_t ch = (STAGE < nb - done) ? STAGE : (nb - done);
            std::memcpy(pinned, s + done, ch);
            CHECK_CUDA(cudaMemcpy(d + done, pinned, ch, cudaMemcpyHostToDevice));
            done += ch;
        }
    };

    size_t uploaded_vram = 0;
    auto upload_lin = [&](FP8Block128Weight& wf, __nv_bfloat16* wb, const uint8_t* raw, size_t nb, int N, int K) {
        if (nb != (size_t)N * K * 2) {
            char msg[256];
            std::snprintf(msg, sizeof(msg), "[dflash2] Linear size mismatch: got %zu expected %zu (%dx%d)",
                          nb, (size_t)N * K * 2, N, K);
            throw std::runtime_error(msg);
        }
        if (!D.is_fp8) {
            upload_bytes(wb, raw, nb);
            uploaded_vram += nb;
            return;
        }
        int n_blks = (N + 127) / 128;
        int k_blks = (K + 127) / 128;
        std::vector<uint8_t> h_fp8((size_t)N * K);
        std::vector<float> h_sc((size_t)n_blks * k_blks);
        const uint16_t* src = reinterpret_cast<const uint16_t*>(raw);
        if (n_blks >= 6) {
            int nt = 6;
            std::vector<std::thread> pool;
            for (int t = 0; t < nt; ++t) {
                int b0 = n_blks * t / nt;
                int b1 = n_blks * (t + 1) / nt;
                pool.emplace_back([&, b0, b1]() {
                    quantize_bf16_to_fp8_b128_rows(src, h_fp8.data(), h_sc.data(), N, K, b0, b1);
                });
            }
            for (auto& th : pool) th.join();
        } else {
            quantize_bf16_to_fp8_b128_rows(src, h_fp8.data(), h_sc.data(), N, K, 0, n_blks);
        }
        upload_bytes(wf.w, h_fp8.data(), h_fp8.size());
        upload_bytes(wf.scale_inv, h_sc.data(), h_sc.size() * sizeof(float));
        uploaded_vram += h_fp8.size() + h_sc.size() * sizeof(float);
    };

    const auto& c = D.cfg;
    const int H = c.hidden_size, I = c.intermediate_size;
    const int QD = c.num_attention_heads * c.head_dim;
    const int KVD = c.num_key_value_heads * c.head_dim;
    const int conv_out = 2 * c.conv_kernel_size * c.conv_num_groups;

    int loaded = 0;
    for (const auto& [name, e] : shard.tensors) {
        const uint8_t* raw = mf.data + shard.data_base_offset + e.offset_start;
        size_t nb = e.nbytes();

        if (name == "fc.weight") {
            upload_lin(D.fc_fp8, D.fc_bf16, raw, nb, H, c.num_target_layers * H);
            ++loaded;
        } else if (name == "hidden_norm.weight") {
            upload_bytes(D.hidden_norm, raw, nb); uploaded_vram += nb; ++loaded;
        } else if (name == "norm.weight") {
            upload_bytes(D.norm, raw, nb); uploaded_vram += nb; ++loaded;
        } else if (name == "candidate_selector.hidden_projection.weight") {
            upload_bytes(D.selector_hidden_proj, raw, nb); uploaded_vram += nb; ++loaded;
        } else if (name == "candidate_selector.predecessor_codebook") {
            D.pred_codebook_bf16.resize(nb / 2);
            std::memcpy(D.pred_codebook_bf16.data(), raw, nb);
            ++loaded;
        } else if (name == "candidate_selector.successor_codebook") {
            D.succ_codebook_bf16.resize(nb / 2);
            std::memcpy(D.succ_codebook_bf16.data(), raw, nb);
            ++loaded;
        } else {
            int l = -1; std::string rem;
            if (!df_parse_layer(name, l, rem) || l < 0 || l >= c.num_hidden_layers) continue;
            auto& lw = D.layers[l];
            if (rem == "input_layernorm.weight") { upload_bytes(lw.input_layernorm, raw, nb); uploaded_vram += nb; ++loaded; }
            else if (rem == "post_attention_layernorm.weight") { upload_bytes(lw.post_attention_layernorm, raw, nb); uploaded_vram += nb; ++loaded; }
            else if (rem == "self_attn.q_norm.weight") { upload_bytes(lw.q_norm, raw, nb); uploaded_vram += nb; ++loaded; }
            else if (rem == "self_attn.k_norm.weight") { upload_bytes(lw.k_norm, raw, nb); uploaded_vram += nb; ++loaded; }
            else if (rem == "attention_conv.base_kernel") { upload_bytes(lw.attn_conv.base_kernel, raw, nb); uploaded_vram += nb; ++loaded; }
            else if (rem == "attention_conv.kernel_projection.weight") { upload_lin(lw.attn_conv.kernel_proj_fp8, lw.attn_conv.kernel_proj_bf16, raw, nb, conv_out, H); ++loaded; }
            else if (rem == "mlp_conv.base_kernel") { upload_bytes(lw.mlp_conv.base_kernel, raw, nb); uploaded_vram += nb; ++loaded; }
            else if (rem == "mlp_conv.kernel_projection.weight") { upload_lin(lw.mlp_conv.kernel_proj_fp8, lw.mlp_conv.kernel_proj_bf16, raw, nb, conv_out, H); ++loaded; }
            else if (rem == "self_attn.q_proj.weight") { upload_lin(lw.q_proj_fp8, lw.q_proj_bf16, raw, nb, QD, H); ++loaded; }
            else if (rem == "self_attn.k_proj.weight") { upload_lin(lw.k_proj_fp8, lw.k_proj_bf16, raw, nb, KVD, H); ++loaded; }
            else if (rem == "self_attn.v_proj.weight") { upload_lin(lw.v_proj_fp8, lw.v_proj_bf16, raw, nb, KVD, H); ++loaded; }
            else if (rem == "self_attn.o_proj.weight") { upload_lin(lw.o_proj_fp8, lw.o_proj_bf16, raw, nb, H, QD); ++loaded; }
            else if (rem == "mlp.gate_proj.weight") { upload_lin(lw.gate_proj_fp8, lw.gate_proj_bf16, raw, nb, I, H); ++loaded; }
            else if (rem == "mlp.up_proj.weight")   { upload_lin(lw.up_proj_fp8,   lw.up_proj_bf16,   raw, nb, I, H); ++loaded; }
            else if (rem == "mlp.down_proj.weight") { upload_lin(lw.down_proj_fp8, lw.down_proj_bf16, raw, nb, H, I); ++loaded; }
        }
    }

    CHECK_CUDA(cudaFreeHost(pinned));
    mf.close();

    if (loaded < 81) {
        throw std::runtime_error("[dflash2] ERROR: Loaded only " + std::to_string(loaded) + " / 81 expected tensors!");
    }
    if (verbose) {
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[dflash2] Loaded %d tensors in %.2fs | VRAM: %.2f MiB (%s) | Host codebooks: %.2f MiB\n",
                    loaded, dt, uploaded_vram / 1048576.0, D.is_fp8 ? "FP8" : "BF16",
                    (D.pred_codebook_bf16.size() + D.succ_codebook_bf16.size()) * 2.0 / 1048576.0);
        std::fflush(stdout);
    }
}

} // namespace l4
