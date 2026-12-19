// csrc/core/http_stream_loader.cpp
// Bare-metal zero-disk multi-stream HTTP Range safetensors ingestion engine for Google Colab L4.
#include "http_stream_loader.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <dlfcn.h>
#if __has_include(<curl/curl.h>)
#include <curl/curl.h>
#define L4_HAS_CURL_HEADERS 1
#endif
#endif

namespace l4 {

namespace {

// ABI-frozen libcurl C constants (verified by static_assert when curl/curl.h is present).
constexpr long L4_CURL_GLOBAL_DEFAULT     = 3L;
constexpr int  L4_CURLOPT_WRITEDATA       = 10001;
constexpr int  L4_CURLOPT_URL             = 10002;
constexpr int  L4_CURLOPT_RANGE           = 10007;
constexpr int  L4_CURLOPT_USERAGENT       = 10018;
constexpr int  L4_CURLOPT_LOW_SPEED_LIMIT = 19;
constexpr int  L4_CURLOPT_LOW_SPEED_TIME  = 20;
constexpr int  L4_CURLOPT_HTTPHEADER      = 10023;
constexpr int  L4_CURLOPT_HEADERDATA      = 10029;
constexpr int  L4_CURLOPT_FOLLOWLOCATION  = 52;
constexpr int  L4_CURLOPT_CONNECTTIMEOUT  = 78;
constexpr int  L4_CURLOPT_BUFFERSIZE      = 98;
constexpr int  L4_CURLOPT_NOSIGNAL        = 99;
constexpr int  L4_CURLOPT_TCP_KEEPALIVE   = 213;
constexpr int  L4_CURLOPT_WRITEFUNCTION   = 20011;
constexpr int  L4_CURLOPT_HEADERFUNCTION  = 20079;
constexpr int  L4_CURLINFO_RESPONSE_CODE  = 0x200002;
constexpr int  L4_CURLINFO_REDIRECT_URL   = 0x10001F;

#if defined(L4_HAS_CURL_HEADERS)
static_assert(L4_CURLOPT_WRITEDATA == CURLOPT_WRITEDATA);
static_assert(L4_CURLOPT_URL == CURLOPT_URL);
static_assert(L4_CURLOPT_RANGE == CURLOPT_RANGE);
static_assert(L4_CURLOPT_USERAGENT == CURLOPT_USERAGENT);
static_assert(L4_CURLOPT_LOW_SPEED_LIMIT == CURLOPT_LOW_SPEED_LIMIT);
static_assert(L4_CURLOPT_LOW_SPEED_TIME == CURLOPT_LOW_SPEED_TIME);
static_assert(L4_CURLOPT_HTTPHEADER == CURLOPT_HTTPHEADER);
static_assert(L4_CURLOPT_HEADERDATA == CURLOPT_HEADERDATA);
static_assert(L4_CURLOPT_FOLLOWLOCATION == CURLOPT_FOLLOWLOCATION);
static_assert(L4_CURLOPT_CONNECTTIMEOUT == CURLOPT_CONNECTTIMEOUT);
static_assert(L4_CURLOPT_BUFFERSIZE == CURLOPT_BUFFERSIZE);
static_assert(L4_CURLOPT_NOSIGNAL == CURLOPT_NOSIGNAL);
static_assert(L4_CURLOPT_TCP_KEEPALIVE == CURLOPT_TCP_KEEPALIVE);
static_assert(L4_CURLOPT_WRITEFUNCTION == CURLOPT_WRITEFUNCTION);
static_assert(L4_CURLOPT_HEADERFUNCTION == CURLOPT_HEADERFUNCTION);
static_assert(L4_CURLINFO_RESPONSE_CODE == CURLINFO_RESPONSE_CODE);
static_assert(L4_CURLINFO_REDIRECT_URL == CURLINFO_REDIRECT_URL);
#endif

struct L4CurlSlist;

struct LibCurlApi {
    using GlobalInitFn   = int(*)(long);
    using EasyInitFn     = void*(*)();
    using EasyCleanupFn  = void(*)(void*);
    using EasyResetFn    = void(*)(void*);
    using EasySetoptFn   = int(*)(void*, int, ...);
    using EasyPerformFn  = int(*)(void*);
    using EasyGetinfoFn  = int(*)(void*, int, ...);
    using EasyStrerrorFn = const char*(*)(int);
    using SlistAppendFn  = L4CurlSlist*(*)(L4CurlSlist*, const char*);
    using SlistFreeAllFn = void(*)(L4CurlSlist*);

    void* dl = nullptr;
    GlobalInitFn   global_init = nullptr;
    EasyInitFn     easy_init = nullptr;
    EasyCleanupFn  easy_cleanup = nullptr;
    EasyResetFn    easy_reset = nullptr;
    EasySetoptFn   easy_setopt = nullptr;
    EasyPerformFn  easy_perform = nullptr;
    EasyGetinfoFn  easy_getinfo = nullptr;
    EasyStrerrorFn easy_strerror = nullptr;
    SlistAppendFn  slist_append = nullptr;
    SlistFreeAllFn slist_free_all = nullptr;

    static const LibCurlApi& get() {
        static LibCurlApi api = []() {
            LibCurlApi a;
#if defined(__linux__)
            const char* libs[] = {"libcurl.so.4", "libcurl-gnutls.so.4", "libcurl.so"};
            for (const char* name : libs) {
                a.dl = ::dlopen(name, RTLD_NOW | RTLD_LOCAL);
                if (a.dl) break;
            }
            if (!a.dl) {
                throw std::runtime_error(std::string("[l4-engine] FATAL: could not dlopen libcurl.so.4 (") +
                                         (::dlerror() ? ::dlerror() : "unknown") + ")");
            }
            auto sym = [&](const char* s) -> void* {
                void* p = ::dlsym(a.dl, s);
                if (!p) {
                    throw std::runtime_error(std::string("[l4-engine] FATAL: missing symbol ") + s + " in libcurl");
                }
                return p;
            };
            a.global_init    = reinterpret_cast<GlobalInitFn>(sym("curl_global_init"));
            a.easy_init      = reinterpret_cast<EasyInitFn>(sym("curl_easy_init"));
            a.easy_cleanup   = reinterpret_cast<EasyCleanupFn>(sym("curl_easy_cleanup"));
            a.easy_reset     = reinterpret_cast<EasyResetFn>(sym("curl_easy_reset"));
            a.easy_setopt    = reinterpret_cast<EasySetoptFn>(sym("curl_easy_setopt"));
            a.easy_perform   = reinterpret_cast<EasyPerformFn>(sym("curl_easy_perform"));
            a.easy_getinfo   = reinterpret_cast<EasyGetinfoFn>(sym("curl_easy_getinfo"));
            a.easy_strerror  = reinterpret_cast<EasyStrerrorFn>(sym("curl_easy_strerror"));
            a.slist_append   = reinterpret_cast<SlistAppendFn>(sym("curl_slist_append"));
            a.slist_free_all = reinterpret_cast<SlistFreeAllFn>(sym("curl_slist_free_all"));
            a.global_init(L4_CURL_GLOBAL_DEFAULT);
#else
            throw std::runtime_error("[l4-engine] FATAL: HTTP streaming loader requires Linux libcurl.so.4");
#endif
            return a;
        }();
        return api;
    }
};

std::string effective_token(const std::string& explicit_token) {
    if (!explicit_token.empty()) return explicit_token;
    const char* env_tok = std::getenv("HF_TOKEN");
    if (env_tok && env_tok[0] != '\0') return std::string(env_tok);
    env_tok = std::getenv("HUGGING_FACE_HUB_TOKEN");
    if (env_tok && env_tok[0] != '\0') return std::string(env_tok);
    return {};
}

std::string extract_origin(const std::string& url) {
    auto pos = url.find("://");
    if (pos == std::string::npos) return {};
    auto slash = url.find('/', pos + 3);
    if (slash == std::string::npos) return url;
    return url.substr(0, slash);
}

// Perform an HTTP GET with manual redirect following so `Authorization: Bearer` is NEVER leaked
// to cross-origin CDN/S3/Xet presigned redirect targets (which reject duplicate auth headers with 400).
using ChunkCallback = size_t(*)(const uint8_t* data, size_t nbytes, void* userdata);

struct CurlWriteBridge {
    ChunkCallback cb = nullptr;
    void* ud = nullptr;
    bool discard = false;
};

size_t curl_write_trampoline(char* ptr, size_t size, size_t nmemb, void* userdata) {
    size_t total = size * nmemb;
    auto* br = static_cast<CurlWriteBridge*>(userdata);
    if (br->discard || total == 0) return total;
    return br->cb(reinterpret_cast<const uint8_t*>(ptr), total, br->ud);
}

struct CurlRespInfo {
    int curl_code = 0;
    long http_status = 0;
    bool content_range_error = false;
};

static bool starts_with_ci(const char* buf, size_t n, const char* prefix) {
    size_t plen = std::strlen(prefix);
    if (n < plen) return false;
    for (size_t i = 0; i < plen; ++i) {
        if (std::tolower((unsigned char)buf[i]) != std::tolower((unsigned char)prefix[i])) return false;
    }
    return true;
}

static bool parse_content_range_bytes(const char* buf, size_t n, int64_t& out_start, int64_t& out_end) {
    std::string line(buf, n);
    size_t colon = line.find(':');
    if (colon == std::string::npos) return false;
    size_t pos = colon + 1;
    while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) ++pos;
    if (line.size() - pos < 6) return false;
    if (!starts_with_ci(line.data() + pos, line.size() - pos, "bytes ")) return false;
    pos += 6;
    while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) ++pos;
    const char* p = line.c_str() + pos;
    char* ep = nullptr;
    long long s0 = std::strtoll(p, &ep, 10);
    if (ep == p || *ep != '-' || s0 < 0) return false;
    p = ep + 1;
    long long e0 = std::strtoll(p, &ep, 10);
    if (ep == p || *ep != '/' || e0 < s0) return false;
    p = ep + 1;
    if (*p != '*') {
        long long tot = std::strtoll(p, &ep, 10);
        if (ep == p || tot <= e0) return false;
    }
    out_start = (int64_t)s0;
    out_end = (int64_t)e0;
    return true;
}

CurlRespInfo curl_get_with_redirects(
    void* handle,
    const std::string& initial_url,
    const std::string& token,
    int64_t range_start,
    int64_t range_end_inclusive,
    ChunkCallback cb,
    void* userdata,
    bool strict_exact_end = true,
    long low_speed_limit_bps = 1024L,
    long low_speed_time_s = 30L)
{
    const auto& api = LibCurlApi::get();
    const std::string initial_origin = extract_origin(initial_url);
    std::string cur_url = initial_url;
    std::string range_hdr;
    if (range_start >= 0 && range_end_inclusive >= range_start) {
        range_hdr = std::to_string(range_start) + "-" + std::to_string(range_end_inclusive);
    }

    for (int hop = 0; hop < 10; ++hop) {
        api.easy_reset(handle);
        api.easy_setopt(handle, L4_CURLOPT_URL, cur_url.c_str());
        api.easy_setopt(handle, L4_CURLOPT_FOLLOWLOCATION, 0L);
        api.easy_setopt(handle, L4_CURLOPT_NOSIGNAL, 1L);
        api.easy_setopt(handle, L4_CURLOPT_CONNECTTIMEOUT, 30L);
        api.easy_setopt(handle, L4_CURLOPT_LOW_SPEED_LIMIT, low_speed_limit_bps);
        api.easy_setopt(handle, L4_CURLOPT_LOW_SPEED_TIME, low_speed_time_s);
        api.easy_setopt(handle, L4_CURLOPT_TCP_KEEPALIVE, 1L);
        api.easy_setopt(handle, L4_CURLOPT_BUFFERSIZE, 512L * 1024L);
        api.easy_setopt(handle, L4_CURLOPT_USERAGENT, "l4-engine/0.3");

        L4CurlSlist* hdrs = nullptr;
        if (!token.empty() && extract_origin(cur_url) == initial_origin) {
            std::string auth = "Authorization: Bearer " + token;
            hdrs = api.slist_append(hdrs, auth.c_str());
        }
        if (hdrs) api.easy_setopt(handle, L4_CURLOPT_HTTPHEADER, hdrs);
        if (!range_hdr.empty()) api.easy_setopt(handle, L4_CURLOPT_RANGE, range_hdr.c_str());

        // Keep discard=true until the end-of-headers blank line so HTTP 206 Content-Range offsets
        // are strictly validated BEFORE a single payload byte reaches the consumer callback!
        struct StatusBridge {
            CurlWriteBridge write_br;
            long status = 0;
            bool require_206 = false;
            bool has_range = false;
            bool strict_end = true;
            int64_t req_start = -1;
            int64_t req_end = -1;
            bool saw_content_range = false;
            bool cr_ok = false;
            bool cr_err = false;
        } sb;
        sb.write_br.cb = cb;
        sb.write_br.ud = userdata;
        sb.write_br.discard = true;
        sb.require_206 = (range_start > 0);
        sb.has_range = (range_start >= 0 && range_end_inclusive >= range_start);
        sb.strict_end = strict_exact_end;
        sb.req_start = range_start;
        sb.req_end = range_end_inclusive;

        auto hdr_fn = +[](char* buf, size_t sz, size_t nm, void* ud) -> size_t {
            size_t n = sz * nm;
            auto* s = static_cast<StatusBridge*>(ud);
            if (n >= 12 && std::memcmp(buf, "HTTP/", 5) == 0) {
                const char* sp = static_cast<const char*>(std::memchr(buf, ' ', n));
                if (sp && (sp + 4) <= buf + n) {
                    s->status = std::strtol(sp + 1, nullptr, 10);
                    s->write_br.discard = true;
                    s->saw_content_range = false;
                    s->cr_ok = false;
                    s->cr_err = false;
                }
            } else if (starts_with_ci(buf, n, "content-range:")) {
                int64_t cr_s = -1, cr_e = -1;
                s->saw_content_range = true;
                if (parse_content_range_bytes(buf, n, cr_s, cr_e)) {
                    bool start_ok = !s->has_range || (cr_s == s->req_start);
                    bool end_ok = !s->has_range || (s->strict_end ? (cr_e == s->req_end) : (cr_e >= cr_s && cr_e <= s->req_end));
                    s->cr_ok = start_ok && end_ok;
                } else {
                    s->cr_ok = false;
                }
            } else if (n <= 2 && (n == 0 || buf[0] == '\r' || buf[0] == '\n')) {
                bool status_ok = s->require_206 ? (s->status == 206) : (s->status == 200 || s->status == 206);
                if (status_ok && s->status == 206 && s->has_range) {
                    if (!s->saw_content_range || !s->cr_ok) {
                        s->cr_err = true;
                        s->write_br.discard = true;
                    } else {
                        s->write_br.discard = false;
                    }
                } else if (status_ok) {
                    s->write_br.discard = false;
                } else {
                    s->write_br.discard = true;
                }
            }
            return n;
        };

        api.easy_setopt(handle, L4_CURLOPT_HEADERFUNCTION, hdr_fn);
        api.easy_setopt(handle, L4_CURLOPT_HEADERDATA, &sb);
        api.easy_setopt(handle, L4_CURLOPT_WRITEFUNCTION, &curl_write_trampoline);
        api.easy_setopt(handle, L4_CURLOPT_WRITEDATA, &sb.write_br);

        int rc = api.easy_perform(handle);
        long http_code = 0;
        api.easy_getinfo(handle, L4_CURLINFO_RESPONSE_CODE, &http_code);
        char* redir_url = nullptr;
        api.easy_getinfo(handle, L4_CURLINFO_REDIRECT_URL, &redir_url);

        std::string next_url;
        if (redir_url && redir_url[0] != '\0') next_url = redir_url;

        if (hdrs) api.slist_free_all(hdrs);

        if (rc != 0) {
            return {rc, http_code, sb.cr_err};
        }
        if ((http_code == 301 || http_code == 302 || http_code == 303 || http_code == 307 || http_code == 308) &&
            !next_url.empty()) {
            cur_url = next_url;
            continue;
        }
        return {0, http_code, sb.cr_err};
    }
    return {47 /* CURLE_TOO_MANY_REDIRECTS */, 302, false};
}

// Per-worker async GPU DMA & streaming FP8 quantization context
struct WorkerContext {
    static constexpr size_t PIN_BYTES = 4ULL * 1024 * 1024; // 2 x 4 MiB ping-pong per worker

    cudaStream_t stream = nullptr;
    uint8_t* pinned[2] = {nullptr, nullptr};
    cudaEvent_t done[2] = {nullptr, nullptr};
    int slot = 0;
    size_t fill = 0;
    uint8_t* active_gpu_dst = nullptr;
    size_t active_gpu_off = 0;

    // Reusable streaming buffers for quantized/converted tensors (<= 2.5 MiB total per worker!)
    std::vector<uint8_t> strip_in;
    std::vector<uint8_t> strip_fp8;
    std::vector<float>   strip_sc;

    void* curl = nullptr;

    void init() {
        CHECK_CUDA(cudaSetDevice(0));
        CHECK_CUDA(cudaStreamCreate(&stream));
        for (int i = 0; i < 2; ++i) {
            CHECK_CUDA(cudaHostAlloc(&pinned[i], PIN_BYTES, cudaHostAllocDefault));
            CHECK_CUDA(cudaEventCreateWithFlags(&done[i], cudaEventDisableTiming));
        }
        curl = LibCurlApi::get().easy_init();
        if (!curl) {
            throw std::runtime_error("[l4-engine] FATAL: curl_easy_init() failed");
        }
    }

    void release() {
        if (stream) CHECK_CUDA_WARN(cudaStreamSynchronize(stream));
        if (curl) { LibCurlApi::get().easy_cleanup(curl); curl = nullptr; }
        for (int i = 0; i < 2; ++i) {
            if (done[i]) { CHECK_CUDA_WARN(cudaEventDestroy(done[i])); done[i] = nullptr; }
            if (pinned[i]) { CHECK_CUDA_WARN(cudaFreeHost(pinned[i])); pinned[i] = nullptr; }
        }
        if (stream) { CHECK_CUDA_WARN(cudaStreamDestroy(stream)); stream = nullptr; }
    }

    void flush_gpu_raw() {
        if (fill == 0) return;
        CHECK_CUDA(cudaMemcpyAsync(active_gpu_dst + active_gpu_off, pinned[slot], fill,
                                   cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaEventRecord(done[slot], stream));
        active_gpu_off += fill;
        fill = 0;
        slot ^= 1;
        CHECK_CUDA(cudaEventSynchronize(done[slot]));
    }

    void append_gpu_raw(void* dst_base, size_t dst_off, const uint8_t* src, size_t nbytes) {
        uint8_t* dst_ptr = static_cast<uint8_t*>(dst_base);
        if (fill > 0 && (active_gpu_dst != dst_ptr || active_gpu_off + fill != dst_off)) {
            flush_gpu_raw();
        }
        if (fill == 0) {
            active_gpu_dst = dst_ptr;
            active_gpu_off = dst_off;
        }
        size_t pos = 0;
        while (pos < nbytes) {
            size_t room = PIN_BYTES - fill;
            size_t take = std::min(room, nbytes - pos);
            std::memcpy(pinned[slot] + fill, src + pos, take);
            fill += take;
            pos += take;
            if (fill == PIN_BYTES) {
                flush_gpu_raw();
            }
        }
    }

    void upload_small_sync_buf(void* dst_base, size_t dst_off, const void* src, size_t nbytes) {
        append_gpu_raw(dst_base, dst_off, static_cast<const uint8_t*>(src), nbytes);
        flush_gpu_raw();
    }
};

struct SegmentConsumer {
    WorkerContext* wk = nullptr;
    const HttpStreamSegment* seg = nullptr;
    size_t cur_abs = 0;
    size_t t_idx = 0;

    // Intra-tensor streaming state (preserved across mid-stream HTTP Range retries!)
    size_t t_pos = 0;        // bytes consumed in current tensor
    int    rows_done = 0;    // rows already quantized & uploaded (for FP8_B128 / FP8_PER_ROW)
    size_t strip_fill = 0;   // bytes currently accumulated in wk->strip_in

    std::atomic<size_t>* global_dl_bytes = nullptr;
    size_t gpu_bytes_uploaded = 0;
    size_t gpu_tensors_done = 0;
    size_t host_tensors_done = 0;

    void finish_current_tensor(const StreamTensorTarget& t) {
        if (t.kind == StreamTargetKind::GPU_RAW) {
            wk->flush_gpu_raw();
            gpu_bytes_uploaded += t.expected_bytes;
        } else if (t.kind == StreamTargetKind::GPU_BF16_TO_F32) {
            size_t count = strip_fill / 2;
            std::vector<float> tmp(count);
            for (size_t i = 0; i < count; ++i) {
                uint16_t b;
                std::memcpy(&b, wk->strip_in.data() + i * 2, 2);
                tmp[i] = bf16_bits_to_f32(b);
            }
            wk->upload_small_sync_buf(t.dst, 0, tmp.data(), count * sizeof(float));
            gpu_bytes_uploaded += count * sizeof(float);
        } else if (t.kind == StreamTargetKind::GPU_FP8_B128) {
            if (strip_fill > 0) flush_fp8_b128_strip(t);
        } else if (t.kind == StreamTargetKind::GPU_FP8_PER_ROW) {
            if (strip_fill > 0) flush_fp8_per_row_strip(t);
        }
        if (t.is_gpu) ++gpu_tensors_done;
        else ++host_tensors_done;

        t_pos = 0;
        rows_done = 0;
        strip_fill = 0;
        ++t_idx;
    }

    void flush_fp8_b128_strip(const StreamTensorTarget& t) {
        const size_t row_bytes = (size_t)t.K * 2;
        const int rows = (int)(strip_fill / row_bytes);
        if (rows <= 0) return;
        const int k_blks = (t.K + 127) / 128;
        const int block_idx = rows_done / 128;
        wk->strip_fp8.resize((size_t)rows * t.K);
        wk->strip_sc.resize((size_t)k_blks);
        quantize_bf16_to_fp8_b128_rows(
            reinterpret_cast<const uint16_t*>(wk->strip_in.data()),
            wk->strip_fp8.data(), wk->strip_sc.data(),
            rows, t.K, 0, 1);
        wk->upload_small_sync_buf(t.dst, (size_t)rows_done * t.K, wk->strip_fp8.data(), wk->strip_fp8.size());
        wk->upload_small_sync_buf(t.dst_scale, (size_t)block_idx * k_blks * sizeof(float),
                                  wk->strip_sc.data(), wk->strip_sc.size() * sizeof(float));
        gpu_bytes_uploaded += wk->strip_fp8.size() + wk->strip_sc.size() * sizeof(float);
        rows_done += rows;
        strip_fill = 0;
    }

    void flush_fp8_per_row_strip(const StreamTensorTarget& t) {
        const int H = t.K;
        const size_t row_bytes = (size_t)H * 2;
        const int rows = (int)(strip_fill / row_bytes);
        if (rows <= 0) return;
        wk->strip_fp8.resize((size_t)rows * H);
        wk->strip_sc.resize((size_t)rows);
        const uint16_t* src_bf16 = reinterpret_cast<const uint16_t*>(wk->strip_in.data());
        for (int r = 0; r < rows; ++r) {
            const uint16_t* row = src_bf16 + (size_t)r * H;
            float amax = 0.0f;
            for (int c = 0; c < H; ++c) {
                float v = std::fabs(bf16_bits_to_f32(row[c]));
                if (v > amax) amax = v;
            }
            float sc = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
            float inv_sc = 1.0f / sc;
            wk->strip_sc[r] = sc;
            uint8_t* drow = wk->strip_fp8.data() + (size_t)r * H;
            for (int c = 0; c < H; ++c) {
                drow[c] = f32_to_fp8_e4m3_host(bf16_bits_to_f32(row[c]) * inv_sc);
            }
        }
        wk->upload_small_sync_buf(t.dst, (size_t)rows_done * H, wk->strip_fp8.data(), wk->strip_fp8.size());
        wk->upload_small_sync_buf(t.dst_scale, (size_t)rows_done * sizeof(float),
                                  wk->strip_sc.data(), wk->strip_sc.size() * sizeof(float));
        gpu_bytes_uploaded += wk->strip_fp8.size() + wk->strip_sc.size() * sizeof(float);
        rows_done += rows;
        strip_fill = 0;
    }

    size_t consume(const uint8_t* data, size_t nbytes) {
        if (global_dl_bytes) global_dl_bytes->fetch_add(nbytes, std::memory_order_relaxed);
        size_t pos = 0;
        while (pos < nbytes && cur_abs < seg->abs_end) {
            if (t_idx >= seg->tensors.size()) {
                size_t skip = std::min(nbytes - pos, seg->abs_end - cur_abs);
                pos += skip;
                cur_abs += skip;
                break;
            }
            const auto& pt = seg->tensors[t_idx];
            if (cur_abs < pt.abs_start) {
                size_t gap = std::min(nbytes - pos, pt.abs_start - cur_abs);
                pos += gap;
                cur_abs += gap;
                continue;
            }
            const size_t t_rem = pt.abs_end - cur_abs;
            const size_t take = std::min(nbytes - pos, t_rem);
            const auto& t = pt.target;
            const uint8_t* src = data + pos;

            switch (t.kind) {
                case StreamTargetKind::HOST_RAW: {
                    std::memcpy(static_cast<uint8_t*>(t.dst) + t_pos, src, take);
                    t_pos += take;
                    break;
                }
                case StreamTargetKind::GPU_RAW: {
                    wk->append_gpu_raw(t.dst, t_pos, src, take);
                    t_pos += take;
                    break;
                }
                case StreamTargetKind::GPU_BF16_TO_F32: {
                    if (wk->strip_in.size() < t.expected_bytes) wk->strip_in.resize(t.expected_bytes);
                    std::memcpy(wk->strip_in.data() + strip_fill, src, take);
                    strip_fill += take;
                    t_pos += take;
                    break;
                }
                case StreamTargetKind::GPU_FP8_B128: {
                    const size_t row_bytes = (size_t)t.K * 2;
                    size_t off = 0;
                    while (off < take) {
                        int rows_left = t.N - rows_done;
                        int want_rows = std::min(128, rows_left);
                        size_t want_bytes = (size_t)want_rows * row_bytes;
                        if (wk->strip_in.size() < want_bytes) wk->strip_in.resize(want_bytes);
                        size_t cpy = std::min(want_bytes - strip_fill, take - off);
                        std::memcpy(wk->strip_in.data() + strip_fill, src + off, cpy);
                        strip_fill += cpy;
                        off += cpy;
                        if (strip_fill == want_bytes) {
                            flush_fp8_b128_strip(t);
                        }
                    }
                    t_pos += take;
                    break;
                }
                case StreamTargetKind::GPU_FP8_PER_ROW: {
                    const size_t row_bytes = (size_t)t.K * 2;
                    size_t off = 0;
                    while (off < take) {
                        int rows_left = t.N - rows_done;
                        int want_rows = std::min(1024, rows_left);
                        size_t want_bytes = (size_t)want_rows * row_bytes;
                        if (wk->strip_in.size() < want_bytes) wk->strip_in.resize(want_bytes);
                        size_t cpy = std::min(want_bytes - strip_fill, take - off);
                        std::memcpy(wk->strip_in.data() + strip_fill, src + off, cpy);
                        strip_fill += cpy;
                        off += cpy;
                        if (strip_fill == want_bytes) {
                            flush_fp8_per_row_strip(t);
                        }
                    }
                    t_pos += take;
                    break;
                }
            }

            pos += take;
            cur_abs += take;
            if (cur_abs == pt.abs_end) {
                finish_current_tensor(t);
            }
        }
        return nbytes;
    }
};

} // namespace

long http_fetch_bytes(
    const std::string& url,
    const std::string& hf_token,
    int64_t range_start,
    int64_t range_end_inclusive,
    std::vector<uint8_t>& out_bytes,
    bool allow_404)
{
    const auto& api = LibCurlApi::get();
    const std::string tok = effective_token(hf_token);
    void* handle = api.easy_init();
    if (!handle) {
        throw std::runtime_error("[l4-engine] FATAL: curl_easy_init() failed");
    }

    auto cb = +[](const uint8_t* data, size_t n, void* ud) -> size_t {
        auto* vec = static_cast<std::vector<uint8_t>*>(ud);
        vec->insert(vec->end(), data, data + n);
        return n;
    };

    CurlRespInfo res{};
    for (int attempt = 1; attempt <= 5; ++attempt) {
        out_bytes.clear();
        res = curl_get_with_redirects(handle, url, tok, range_start, range_end_inclusive, cb, &out_bytes, /*strict_exact_end=*/false);
        if (res.curl_code == 0 && !res.content_range_error && (res.http_status == 200 || res.http_status == 206)) {
            api.easy_cleanup(handle);
            return res.http_status;
        }
        if (res.curl_code == 0 && res.http_status == 404 && allow_404) {
            api.easy_cleanup(handle);
            return 404;
        }
        if (res.curl_code == 0 && (res.http_status == 401 || res.http_status == 403 || res.http_status == 404 || res.content_range_error)) {
            break; // non-retryable auth/not-found/invalid Content-Range
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(500 * attempt));
    }

    api.easy_cleanup(handle);
    throw std::runtime_error(
        "[l4-engine] HTTP GET failed for " + url +
        " (curl=" + std::to_string(res.curl_code) + " [" + api.easy_strerror(res.curl_code) +
        "], http=" + std::to_string(res.http_status) +
        (res.content_range_error ? ", bad Content-Range" : "") + ")");
}

std::vector<std::string> parse_safetensors_index_shards(const std::vector<uint8_t>& index_json) {
    // Minimal strict extractor for the "weight_map": { "tensor": "shard.safetensors", ... } object.
    const char* p = reinterpret_cast<const char*>(index_json.data());
    const char* end = p + index_json.size();

    auto skip_ws = [&]() { while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p; };
    auto parse_str = [&]() -> std::string {
        skip_ws();
        if (p >= end || *p != '"') return {};
        ++p;
        std::string out;
        while (p < end && *p != '"') {
            if (*p == '\\' && p + 1 < end) { ++p; out.push_back(*p++); }
            else out.push_back(*p++);
        }
        if (p < end && *p == '"') ++p;
        return out;
    };

    // Locate `"weight_map"`
    const char* key = "\"weight_map\"";
    const size_t key_len = std::strlen(key);
    const char* found = nullptr;
    for (const char* q = p; q + key_len <= end; ++q) {
        if (std::memcmp(q, key, key_len) == 0) { found = q + key_len; break; }
    }
    if (!found) {
        throw std::runtime_error("[l4-engine] model.safetensors.index.json missing weight_map");
    }
    p = found;
    skip_ws();
    if (p < end && *p == ':') ++p;
    skip_ws();
    if (p >= end || *p != '{') {
        throw std::runtime_error("[l4-engine] malformed weight_map in index.json");
    }
    ++p;

    std::set<std::string> shards;
    while (p < end) {
        skip_ws();
        if (p < end && *p == '}') break;
        (void)parse_str(); // tensor name
        skip_ws();
        if (p < end && *p == ':') ++p;
        std::string shard = parse_str();
        if (!shard.empty()) shards.insert(std::move(shard));
        skip_ws();
        if (p < end && *p == ',') { ++p; continue; }
        if (p < end && *p == '}') break;
        break;
    }
    return std::vector<std::string>(shards.begin(), shards.end());
}

SafetensorsShard fetch_remote_safetensors_header(
    const std::string& shard_url,
    const std::string& shard_label,
    const std::string& hf_token)
{
    constexpr int64_t INITIAL_PROBE = 262144; // 256 KiB covers most headers in 1 RTT
    std::vector<uint8_t> buf;
    http_fetch_bytes(shard_url, hf_token, 0, INITIAL_PROBE - 1, buf, false);
    if (buf.size() < 8) {
        throw std::runtime_error("[l4-engine] Remote shard too short (<8B): " + shard_label);
    }
    uint64_t header_len = 0;
    std::memcpy(&header_len, buf.data(), 8);
    if (header_len == 0 || header_len > 256ULL * 1024 * 1024) {
        throw std::runtime_error("[l4-engine] Invalid remote header_len (" + std::to_string(header_len) + ") in " + shard_label);
    }
    const size_t total_hdr = 8 + (size_t)header_len;
    if (buf.size() < total_hdr) {
        std::vector<uint8_t> tail;
        http_fetch_bytes(shard_url, hf_token, (int64_t)buf.size(), (int64_t)(total_hdr - 1), tail, false);
        buf.insert(buf.end(), tail.begin(), tail.end());
    }
    if (buf.size() < total_hdr) {
        throw std::runtime_error("[l4-engine] Truncated remote header in " + shard_label +
                                 " (" + std::to_string(buf.size()) + " < " + std::to_string(total_hdr) + ")");
    }
    return parse_safetensors_header_bytes(
        reinterpret_cast<const char*>(buf.data() + 8), (size_t)header_len, total_hdr, shard_label);
}

std::vector<HttpStreamSegment> build_http_stream_segments(
    const std::string& shard_url,
    const std::string& shard_name,
    std::vector<PlannedTensor> tensors,
    size_t max_gap_bytes,
    size_t target_seg_bytes)
{
    std::vector<HttpStreamSegment> segs;
    if (tensors.empty()) return segs;

    std::sort(tensors.begin(), tensors.end(), [](const PlannedTensor& a, const PlannedTensor& b) {
        return a.abs_start < b.abs_start;
    });

    HttpStreamSegment cur;
    cur.url = shard_url;
    cur.shard_name = shard_name;
    cur.abs_start = tensors[0].abs_start;
    cur.abs_end = tensors[0].abs_end;
    cur.tensors.push_back(tensors[0]);

    for (size_t i = 1; i < tensors.size(); ++i) {
        const auto& pt = tensors[i];
        const size_t gap = (pt.abs_start > cur.abs_end) ? (pt.abs_start - cur.abs_end) : 0;
        const size_t cur_len = cur.abs_end - cur.abs_start;
        if (gap > max_gap_bytes || (cur_len >= target_seg_bytes)) {
            segs.push_back(std::move(cur));
            cur = HttpStreamSegment{};
            cur.url = shard_url;
            cur.shard_name = shard_name;
            cur.abs_start = pt.abs_start;
            cur.abs_end = pt.abs_end;
            cur.tensors.push_back(pt);
        } else {
            cur.abs_end = std::max(cur.abs_end, pt.abs_end);
            cur.tensors.push_back(pt);
        }
    }
    segs.push_back(std::move(cur));
    return segs;
}

HttpStreamStats execute_http_stream_segments(
    std::vector<HttpStreamSegment> segments,
    int num_workers,
    const std::string& hf_token,
    bool verbose,
    const char* log_tag)
{
    auto t0 = std::chrono::steady_clock::now();
    HttpStreamStats stats{};
    if (segments.empty()) return stats;

    // Longest-segment-first scheduling eliminates straggler tails (e.g., 970 MiB embed/lm_head start at t=0!)
    std::sort(segments.begin(), segments.end(), [](const HttpStreamSegment& a, const HttpStreamSegment& b) {
        return (a.abs_end - a.abs_start) > (b.abs_end - b.abs_start);
    });

    size_t total_planned_bytes = 0;
    for (const auto& s : segments) total_planned_bytes += (s.abs_end - s.abs_start);

    const int n_threads = std::max(1, std::min(num_workers, (int)segments.size()));
    const std::string tok = effective_token(hf_token);

    if (verbose) {
        std::printf("[%s] Streaming %.2f GiB across %zu coalesced HTTP segments (%d parallel streams, 0 B disk)...\n",
                    log_tag, total_planned_bytes / 1073741824.0, segments.size(), n_threads);
        std::fflush(stdout);
    }

    std::atomic<size_t> next_seg{0};
    std::atomic<size_t> dl_bytes{0};
    std::atomic<size_t> segs_done{0};
    std::atomic<bool> failed{false};
    std::mutex err_mu;
    std::string err_msg;

    std::vector<size_t> per_gpu_bytes(n_threads, 0);
    std::vector<size_t> per_gpu_tensors(n_threads, 0);
    std::vector<size_t> per_host_tensors(n_threads, 0);

    // Optional progress monitor thread
    std::atomic<bool> stop_prog{false};
    std::thread prog_thread;
    if (verbose && total_planned_bytes > 128ULL * 1024 * 1024) {
        prog_thread = std::thread([&]() {
            while (!stop_prog.load(std::memory_order_relaxed)) {
                for (int i = 0; i < 50 && !stop_prog.load(std::memory_order_relaxed); ++i) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                }
                if (stop_prog.load(std::memory_order_relaxed)) break;
                double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                size_t got = dl_bytes.load(std::memory_order_relaxed);
                double mbps = (dt > 0.0) ? (got / 1048576.0 / dt) : 0.0;
                std::printf("[%s] Progress: %.2f / %.2f GiB (%.0f MB/s) | segs %zu/%zu | %.1fs\n",
                            log_tag, got / 1073741824.0, total_planned_bytes / 1073741824.0,
                            mbps, segs_done.load(std::memory_order_relaxed), segments.size(), dt);
                std::fflush(stdout);
            }
        });
    }

    auto worker_fn = [&](int wid) {
        WorkerContext wk;
        struct ScopeGuard {
            WorkerContext& w;
            ~ScopeGuard() { w.release(); }
        } guard{wk};

        try {
            wk.init();

            while (!failed.load(std::memory_order_relaxed)) {
                size_t idx = next_seg.fetch_add(1, std::memory_order_relaxed);
                if (idx >= segments.size()) break;

                const auto& seg = segments[idx];
                SegmentConsumer cons;
                cons.wk = &wk;
                cons.seg = &seg;
                cons.cur_abs = seg.abs_start;
                cons.t_idx = 0;
                cons.global_dl_bytes = &dl_bytes;

                auto chunk_cb = +[](const uint8_t* data, size_t n, void* ud) -> size_t {
                    return static_cast<SegmentConsumer*>(ud)->consume(data, n);
                };

                bool ok = false;
                std::string last_err;
                for (int attempt = 1; attempt <= 6; ++attempt) {
                    if (cons.cur_abs >= seg.abs_end) { ok = true; break; }
                    // Detect throttled/stalled CDN tail sockets quickly on early attempts (resuming at
                    // cons.cur_abs on a brand-new TCP/TLS handle), then relax for genuinely slow links.
                    const long ls_limit = (attempt <= 2) ? (1024L * 1024L)
                                        : (attempt <= 4) ? (256L * 1024L)
                                                         : 1024L;
                    const long ls_time  = (attempt <= 2) ? 8L
                                        : (attempt <= 4) ? 15L
                                                         : 30L;
                    CurlRespInfo res = curl_get_with_redirects(
                        wk.curl, seg.url, tok,
                        (int64_t)cons.cur_abs, (int64_t)(seg.abs_end - 1),
                        chunk_cb, &cons, /*strict_exact_end=*/true,
                        ls_limit, ls_time);
                    if (res.curl_code == 0 && !res.content_range_error &&
                        ((cons.cur_abs > 0 && res.http_status == 206) || (cons.cur_abs == 0 && (res.http_status == 206 || res.http_status == 200))) &&
                        cons.cur_abs == seg.abs_end) {
                        ok = true;
                        break;
                    }
                    last_err = seg.shard_name + " range [" + std::to_string(cons.cur_abs) + ".." +
                               std::to_string(seg.abs_end) + "] curl=" + std::to_string(res.curl_code) +
                               " (" + LibCurlApi::get().easy_strerror(res.curl_code) +
                               ") http=" + std::to_string(res.http_status) +
                               (res.content_range_error ? " [Content-Range mismatch]" : "");
                    if (res.curl_code == 0 && (res.http_status == 401 || res.http_status == 403 || res.http_status == 404 || res.content_range_error)) {
                        break;
                    }
                    if (verbose) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        std::printf("[%s] Retry %d/6 %s (fresh socket)\n", log_tag, attempt, last_err.c_str());
                        std::fflush(stdout);
                    }
                    // Recreate the curl easy handle so retry opens a fresh TCP/TLS connection
                    // (escaping throttled CDN edge sockets) without needing unverified CURLOPT flags.
                    if (wk.curl) LibCurlApi::get().easy_cleanup(wk.curl);
                    wk.curl = LibCurlApi::get().easy_init();
                    if (!wk.curl) {
                        last_err = "curl_easy_init() failed during retry";
                        break;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(500 * attempt));
                }

                if (!ok) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (err_msg.empty()) err_msg = last_err;
                    failed.store(true, std::memory_order_relaxed);
                    break;
                }
                per_gpu_bytes[wid] += cons.gpu_bytes_uploaded;
                per_gpu_tensors[wid] += cons.gpu_tensors_done;
                per_host_tensors[wid] += cons.host_tensors_done;
                segs_done.fetch_add(1, std::memory_order_relaxed);
            }
        } catch (const std::exception& exc) {
            std::lock_guard<std::mutex> lk(err_mu);
            if (err_msg.empty()) err_msg = exc.what();
            failed.store(true, std::memory_order_relaxed);
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(n_threads);
    for (int i = 0; i < n_threads; ++i) pool.emplace_back(worker_fn, i);
    for (auto& th : pool) th.join();

    stop_prog.store(true, std::memory_order_relaxed);
    if (prog_thread.joinable()) prog_thread.join();

    if (failed.load()) {
        throw std::runtime_error(std::string("[") + log_tag + "] stream error: " + err_msg);
    }

    stats.bytes_downloaded = dl_bytes.load();
    for (int i = 0; i < n_threads; ++i) {
        stats.gpu_bytes_uploaded += per_gpu_bytes[i];
        stats.gpu_tensors += per_gpu_tensors[i];
        stats.host_tensors += per_host_tensors[i];
    }
    stats.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return stats;
}

} // namespace l4
