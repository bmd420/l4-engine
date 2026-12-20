// csrc/core/cuda_utils.cuh
// Strict sm_89 CUDA error checking, precision conversion, and register unpack primitives.
#pragma once

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <stdexcept>
#include <string>

#if defined(__linux__)
#include <sys/mman.h>
#endif

#define CHECK_CUDA(expr)                                                                         \
    do {                                                                                         \
        cudaError_t _err = (expr);                                                               \
        if (_err != cudaSuccess) {                                                               \
            char _msg[512];                                                                      \
            std::snprintf(_msg, sizeof(_msg),                                                    \
                          "[l4-engine] CUDA Runtime Error at %s:%d (%s): %s",                    \
                          __FILE__, __LINE__, #expr, cudaGetErrorString(_err));                  \
            throw std::runtime_error(_msg);                                                      \
        }                                                                                        \
    } while (0)

#define CHECK_CUDA_WARN(expr)                                                                    \
    do {                                                                                         \
        cudaError_t _err = (expr);                                                               \
        if (_err != cudaSuccess) {                                                               \
            std::fprintf(stderr, "[l4-engine] CUDA Runtime Warning at %s:%d (%s): %s\n",         \
                         __FILE__, __LINE__, #expr, cudaGetErrorString(_err));                   \
        }                                                                                        \
    } while (0)

#define CHECK_CU(expr)                                                                           \
    do {                                                                                         \
        CUresult _res = (expr);                                                                  \
        if (_res != CUDA_SUCCESS) {                                                              \
            const char* _str = nullptr;                                                          \
            cuGetErrorString(_res, &_str);                                                       \
            char _msg[512];                                                                      \
            std::snprintf(_msg, sizeof(_msg),                                                    \
                          "[l4-engine] CUDA Driver Error at %s:%d (%s): %s (code %d)",           \
                          __FILE__, __LINE__, #expr, _str ? _str : "unknown", (int)_res);        \
            throw std::runtime_error(_msg);                                                      \
        }                                                                                        \
    } while (0)

#define CHECK_CU_WARN(expr)                                                                      \
    do {                                                                                         \
        CUresult _res = (expr);                                                                  \
        if (_res != CUDA_SUCCESS) {                                                              \
            const char* _str = nullptr;                                                          \
            cuGetErrorString(_res, &_str);                                                       \
            std::fprintf(stderr, "[l4-engine] CUDA Driver Warning at %s:%d (%s): %s (code %d)\n",\
                         __FILE__, __LINE__, #expr, _str ? _str : "unknown", (int)_res);         \
        }                                                                                        \
    } while (0)

namespace l4 {

constexpr int L4_SM_COUNT = 58;
constexpr size_t L4_ALIGN = 256; // 256-byte tensor alignment inside static VRAM slab

constexpr size_t align_up(size_t n, size_t alignment) {
    return (n + alignment - 1) & ~(alignment - 1);
}

// RAII wrapper for cudaHostAlloc / cudaFreeHost so exception paths never leak pinned RAM.
struct PinnedHostGuard {
    uint8_t* ptr = nullptr;
    size_t bytes = 0;

    PinnedHostGuard() = default;
    explicit PinnedHostGuard(size_t nbytes, unsigned int flags = cudaHostAllocDefault) {
        allocate(nbytes, flags);
    }
    ~PinnedHostGuard() { release(); }

    PinnedHostGuard(const PinnedHostGuard&) = delete;
    PinnedHostGuard& operator=(const PinnedHostGuard&) = delete;

    void allocate(size_t nbytes, unsigned int flags = cudaHostAllocDefault) {
        release();
        if (nbytes > 0) {
            CHECK_CUDA(cudaHostAlloc(&ptr, nbytes, flags));
            bytes = nbytes;
        }
    }
    void release() noexcept {
        if (ptr) {
            CHECK_CUDA_WARN(cudaFreeHost(ptr));
            ptr = nullptr;
            bytes = 0;
        }
    }
};

// ============================================================================
// Device-side exact FP4 E2M1 -> FP16 / BF16 register unpack (sm_89 prmt.b32)
// ============================================================================
#ifdef __CUDACC__

// Unpacks 4 FP4 E2M1 nibbles in low 16 bits of q16 (low nibble = even col) into two half2 regs.
__device__ __forceinline__ void unpack_fp4x4_to_half2x2(uint32_t q16, half2& r01, half2& r23) {
    uint32_t mag = q16 & 0x7777u;
    uint32_t hi_bytes;
    asm volatile("prmt.b32 %0, %1, %2, %3;\n"
                 : "=r"(hi_bytes)
                 : "r"(0x3E3C3800u), "r"(0x46444240u), "r"(mag));

    uint32_t u01, u23;
    asm volatile("prmt.b32 %0, 0, %1, 0x5040;\n" : "=r"(u01) : "r"(hi_bytes));
    asm volatile("prmt.b32 %0, 0, %1, 0x7060;\n" : "=r"(u23) : "r"(hi_bytes));

    u01 |= ((q16 & 0x0008u) << 12) | ((q16 & 0x0080u) << 24);
    u23 |= ((q16 & 0x0800u) << 4)  | ((q16 & 0x8000u) << 16);

    r01 = *reinterpret_cast<half2*>(&u01);
    r23 = *reinterpret_cast<half2*>(&u23);
}

// Unpacks 4 FP4 E2M1 nibbles in low 16 bits of q16 into two __nv_bfloat162 regs.
// Exact for all 16 E2M1 encodings: 0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 (and negatives).
__device__ __forceinline__ void unpack_fp4x4_to_bf16x2(uint32_t q16, __nv_bfloat162& r01, __nv_bfloat162& r23) {
    uint32_t mag = q16 & 0x7777u;
    uint32_t hi_bytes, lo_bytes;
    asm volatile("prmt.b32 %0, %1, %2, %3;\n"
                 : "=r"(hi_bytes)
                 : "r"(0x3F3F3F00u), "r"(0x40404040u), "r"(mag));
    asm volatile("prmt.b32 %0, %1, %2, %3;\n"
                 : "=r"(lo_bytes)
                 : "r"(0xC0800000u), "r"(0xC0804000u), "r"(mag));

    uint32_t u01, u23;
    asm volatile("prmt.b32 %0, %1, %2, 0x5140;\n" : "=r"(u01) : "r"(lo_bytes), "r"(hi_bytes));
    asm volatile("prmt.b32 %0, %1, %2, 0x7362;\n" : "=r"(u23) : "r"(lo_bytes), "r"(hi_bytes));

    u01 |= ((q16 & 0x0008u) << 12) | ((q16 & 0x0080u) << 24);
    u23 |= ((q16 & 0x0800u) << 4)  | ((q16 & 0x8000u) << 16);

    r01 = *reinterpret_cast<__nv_bfloat162*>(&u01);
    r23 = *reinterpret_cast<__nv_bfloat162*>(&u23);
}

__device__ __forceinline__ half fp8_e4m3_to_half(uint8_t s) {
    __half_raw hr = __nv_cvt_fp8_to_halfraw(s, __NV_E4M3);
    return *reinterpret_cast<half*>(&hr);
}

__device__ __forceinline__ float fp8_e4m3_to_float(uint8_t s) {
    return __half2float(fp8_e4m3_to_half(s));
}

__device__ __forceinline__ half2 fp8x2_e4m3_to_half2(uint16_t raw2) {
    __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(raw2, __NV_E4M3);
    return *reinterpret_cast<half2*>(&hr);
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

#endif // __CUDACC__

// ============================================================================
// Host-side precision helpers (zero PyTorch, pure C++20)
// ============================================================================

inline float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline uint16_t f32_to_bf16_bits_rne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(uint32_t));
    // Round-to-nearest-even (handles NaN preservation)
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return (uint16_t)((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounding_bias = 0x7FFFu + lsb;
    return (uint16_t)((u + rounding_bias) >> 16);
}

inline float fp8_e4m3_to_f32_host(uint8_t s) {
    int sign = (s >> 7) & 1;
    int exp = (s >> 3) & 0xF;
    int mant = s & 0x7;
    if (exp == 15 && mant == 7) return NAN;
    float val = (exp == 0) ? std::ldexp((float)mant, -9) : std::ldexp(1.0f + mant / 8.0f, exp - 7);
    return sign ? -val : val;
}

inline uint8_t f32_to_fp8_e4m3_host(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(uint32_t));
    const uint8_t sign = (uint8_t)((u >> 24) & 0x80u);
    const uint32_t au = u & 0x7FFFFFFFu;
    if (au > 0x7F800000u) return 0x7Fu;         // NaN
    if (au >= 0x43E00000u) return sign | 0x7Eu; // >= 448.0 saturates to max finite E4M3
    if (au < 0x3A800000u) return sign;          // < 2^-10 rounds to signed zero
    if (au < 0x3C800000u) {
        // Subnormal range [2^-10, 2^-6): exponent e in [117, 120]
        const int rshift = 20 + (121 - (int)(au >> 23)); // 21..24
        const uint32_t sig = (au & 0x7FFFFFu) | 0x800000u;
        const uint32_t lsb = (sig >> rshift) & 1u;
        const uint32_t bias = (1u << (rshift - 1)) - 1u + lsb;
        const uint32_t q = (sig + bias) >> rshift; // 0..8 (8 == 0x08 == smallest normal!)
        return sign | (uint8_t)q;
    }
    // Normal range [2^-6, 448.0): exact IEEE-754 RNE bit rounding (zero libm calls!)
    const uint32_t lsb = (au >> 20) & 1u;
    const uint32_t rounded = (au - (120u << 23)) + 0x7FFFFu + lsb;
    uint32_t fp8 = rounded >> 20;
    if (fp8 >= 0x7Eu) fp8 = 0x7Eu;
    return sign | (uint8_t)fp8;
}

inline float fp4_e2m1_to_f32_host(uint8_t nib) {
    static constexpr float LUT[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    return LUT[nib & 0xFu];
}

// Device-side fast FP32 -> FP4 E2M1 nibble quantization (nearest-even tie to smaller mag / even)
#ifdef __CUDACC__
__device__ __forceinline__ uint8_t f32_to_fp4_e2m1(float x) {
    uint8_t sign = (x < 0.0f) ? 8u : 0u;
    float a = fabsf(x);
    uint8_t m;
    // Midpoints between [0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]:
    // 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0
    if      (a <= 0.25f) m = 0u;
    else if (a <  0.75f) m = 1u;
    else if (a <= 1.25f) m = 2u;
    else if (a <  1.75f) m = 3u;
    else if (a <= 2.50f) m = 4u;
    else if (a <  3.50f) m = 5u;
    else if (a <= 5.00f) m = 6u;
    else                 m = 7u;
    return sign | m;
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3_dev(float x) {
    __nv_fp8_storage_t s = __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
    return (uint8_t)s;
}
#endif

// Host-side single-block-128 quantizer helper (thread-safe, caller slices rows in multiples of 128).
inline void quantize_bf16_to_fp8_b128_rows(
    const uint16_t* src_bf16,
    uint8_t* dst_fp8,
    float* dst_scale_inv,
    int N, int K, int nb_start, int nb_end)
{
    const int k_blks = K / 128;
    for (int nb = nb_start; nb < nb_end; ++nb) {
        int r0 = nb * 128;
        int r1 = (r0 + 128 < N) ? (r0 + 128) : N;
        for (int kb = 0; kb < k_blks; ++kb) {
            int c0 = kb * 128;
            float amax = 0.0f;
            for (int r = r0; r < r1; ++r) {
                const uint16_t* row = src_bf16 + (size_t)r * K + c0;
                for (int c = 0; c < 128; ++c) {
                    float v = std::fabs(bf16_bits_to_f32(row[c]));
                    if (v > amax) amax = v;
                }
            }
            float sc = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
            float inv_sc = 1.0f / sc;
            dst_scale_inv[(size_t)nb * k_blks + kb] = sc;
            for (int r = r0; r < r1; ++r) {
                const uint16_t* row = src_bf16 + (size_t)r * K + c0;
                uint8_t* drow = dst_fp8 + (size_t)r * K + c0;
                for (int c = 0; c < 128; ++c) {
                    drow[c] = f32_to_fp8_e4m3_host(bf16_bits_to_f32(row[c]) * inv_sc);
                }
            }
        }
    }
}

// Zero-init-free hugepage-backed host buffer (eliminates ~14.5s single-thread zero-fill page-fault stall
// on 20 GiB Engram/embed allocations and cuts TLB misses via 2 MiB Transparent Huge Pages on Linux!).
template <typename T>
class HostBuffer {
public:
    HostBuffer() = default;
    ~HostBuffer() { clear(); }

    HostBuffer(const HostBuffer&) = delete;
    HostBuffer& operator=(const HostBuffer&) = delete;

    HostBuffer(HostBuffer&& o) noexcept : ptr_(o.ptr_), count_(o.count_), cap_bytes_(o.cap_bytes_) {
        o.ptr_ = nullptr; o.count_ = 0; o.cap_bytes_ = 0;
    }
    HostBuffer& operator=(HostBuffer&& o) noexcept {
        if (this != &o) {
            clear();
            ptr_ = o.ptr_; count_ = o.count_; cap_bytes_ = o.cap_bytes_;
            o.ptr_ = nullptr; o.count_ = 0; o.cap_bytes_ = 0;
        }
        return *this;
    }

    void resize(size_t new_count) {
        size_t need = new_count * sizeof(T);
        if (need <= cap_bytes_) {
            count_ = new_count;
            return;
        }
        clear();
        if (need == 0) return;
#if defined(__linux__)
        void* p = ::mmap(nullptr, need, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) {
            throw std::runtime_error("[l4-engine] HostBuffer mmap failed for " + std::to_string(need) + " bytes");
        }
        ::madvise(p, need, MADV_HUGEPAGE);
        ptr_ = static_cast<T*>(p);
#else
        ptr_ = static_cast<T*>(std::malloc(need));
        if (!ptr_) {
            throw std::runtime_error("[l4-engine] HostBuffer malloc failed for " + std::to_string(need) + " bytes");
        }
#endif
        count_ = new_count;
        cap_bytes_ = need;
    }

    void clear() {
        if (ptr_) {
#if defined(__linux__)
            ::munmap(ptr_, cap_bytes_);
#else
            std::free(ptr_);
#endif
            ptr_ = nullptr;
        }
        count_ = 0;
        cap_bytes_ = 0;
    }

    T* data() { return ptr_; }
    const T* data() const { return ptr_; }
    size_t size() const { return count_; }
    bool empty() const { return count_ == 0; }
    T& operator[](size_t i) { return ptr_[i]; }
    const T& operator[](size_t i) const { return ptr_[i]; }
    T* begin() { return ptr_; }
    T* end() { return ptr_ + count_; }
    const T* begin() const { return ptr_; }
    const T* end() const { return ptr_ + count_; }

private:
    T* ptr_ = nullptr;
    size_t count_ = 0;
    size_t cap_bytes_ = 0;
};

} // namespace l4
