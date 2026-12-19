// probes/l4_fingerprint.cu
// Ground-truth hardware profiler for Google Colab NVIDIA L4 (AD104, sm_89) + GCP g2-standard-12.
// Compile: nvcc -O3 -std=c++20 -arch=sm_89 -Xcompiler "-O3 -march=native -fopenmp" probes/l4_fingerprint.cu -lcuda -lcublasLt -o l4_fingerprint

#include <cuda.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <omp.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <thread>
#include <vector>

#define CHECK_CUDA(expr)                                                                     \
    do {                                                                                     \
        cudaError_t err = (expr);                                                            \
        if (err != cudaSuccess) {                                                            \
            fprintf(stderr, "CUDA Error at %s:%d: %s\n", __FILE__, __LINE__,                 \
                    cudaGetErrorString(err));                                                \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

#define CHECK_CU(expr)                                                                       \
    do {                                                                                     \
        CUresult res = (expr);                                                               \
        if (res != CUDA_SUCCESS) {                                                           \
            const char* s = nullptr;                                                         \
            cuGetErrorString(res, &s);                                                       \
            fprintf(stderr, "CU Error at %s:%d: %s (%d)\n", __FILE__, __LINE__,              \
                    s ? s : "unknown", (int)res);                                            \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

// ============================================================================
// Kernels: GDDR6 STREAM, 17 GiB MoE Gather, L2 Persistence, Evict-First
// ============================================================================

__global__ void stream_read_f4(const float4* __restrict__ src, float* __restrict__ sink, size_t n_f4) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float acc = 0.0f;
    for (size_t i = idx; i < n_f4; i += stride) {
        float4 v = src[i];
        acc += v.x + v.y + v.z + v.w;
    }
    if (acc == -12345.678f) sink[idx & 255] = acc;
}

__global__ void stream_read_evict_first_f4(const float4* __restrict__ src, float* __restrict__ sink, size_t n_f4) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint64_t policy = 0;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(policy));
    float acc = 0.0f;
    for (size_t i = idx; i < n_f4; i += stride) {
        float4 v;
        asm volatile(
            "ld.global.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;\n"
            : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
            : "l"(src + i), "l"(policy));
        acc += v.x + v.y + v.z + v.w;
    }
    if (acc == -12345.678f) sink[idx & 255] = acc;
}

__global__ void moe_gather_read_f4(
    const float4* __restrict__ arena,
    const uint64_t* __restrict__ offsets_f4,
    int num_experts,
    size_t expert_f4,
    float* __restrict__ sink,
    bool evict_first)
{
    int total_tiles = num_experts;
    uint64_t policy = 0;
    if (evict_first) {
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(policy));
    }
    float acc = 0.0f;
    for (int t = blockIdx.x; t < total_tiles; t += gridDim.x) {
        const float4* base = arena + offsets_f4[t];
        for (size_t i = threadIdx.x; i < expert_f4; i += blockDim.x) {
            float4 v;
            if (evict_first) {
                asm volatile(
                    "ld.global.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;\n"
                    : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                    : "l"(base + i), "l"(policy));
            } else {
                v = base[i];
            }
            acc += v.x + v.y + v.z + v.w;
        }
    }
    if (acc == -12345.678f) sink[blockIdx.x] = acc;
}

// Persistent 58-SM vs 64-CTA wave quantization probe on 8 experts (64 tiles of 221 KB)
__global__ void wave_quant_probe(
    const float4* __restrict__ arena,
    const uint64_t* __restrict__ tile_offsets_f4,
    int num_tiles,
    size_t tile_f4,
    float* __restrict__ sink)
{
    float acc = 0.0f;
    for (int t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const float4* base = arena + tile_offsets_f4[t];
        for (size_t i = threadIdx.x; i < tile_f4; i += blockDim.x) {
            float4 v = base[i];
            acc += v.x + v.y + v.z + v.w;
        }
    }
    if (acc == -12345.678f) sink[blockIdx.x] = acc;
}

// ============================================================================
// Kernels: Zero-Copy PCIe Spin-Poll Round-Trip (Host Engram Co-Execution)
// ============================================================================

struct alignas(64) HostGpuMailbox {
    volatile uint32_t req_seq;
    volatile uint32_t ack_seq;
    uint32_t pad[2];
    uint32_t token_ids[16];
    alignas(16) float out_vec[1024]; // 4 KiB, 16-byte aligned for float4
};

__global__ void zero_copy_read_4k(const float4* __restrict__ host_mapped, float* __restrict__ sink) {
    int tid = threadIdx.x;
    float acc = 0.0f;
    if (tid < 256) {
        float4 v = host_mapped[tid];
        acc = v.x + v.y + v.z + v.w;
    }
    if (acc == -12345.678f) sink[tid] = acc;
}

__global__ void mailbox_roundtrip_kernel(HostGpuMailbox* mb, int iters, float* sink, int* timed_out) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        float acc = 0.0f;
        *timed_out = 0;
        for (int i = 1; i <= iters; ++i) {
            mb->token_ids[0] = (uint32_t)i;
            asm volatile("st.release.sys.global.u32 [%0], %1;\n" :: "l"(&mb->req_seq), "r"((uint32_t)i) : "memory");
            long long t0 = clock64();
            uint32_t ack = 0;
            while (ack < (uint32_t)i) {
                asm volatile("ld.acquire.sys.global.u32 %0, [%1];\n" : "=r"(ack) : "l"(&mb->ack_seq) : "memory");
                if (clock64() - t0 > 3000000000LL) { // ~1.5s safety bailout
                    *timed_out = i;
                    return;
                }
            }
            acc += mb->out_vec[0] + mb->out_vec[1023];
        }
        if (acc == -12345.678f) *sink = acc;
    }
}

// ============================================================================
// Kernels: Raw sm_89 Tensor Core MMA Throughput (4 modes under 72W TDP)
// ============================================================================

template <int MODE>
__global__ void mma_bench_kernel(int iters, float* __restrict__ sink) {
    // 4 independent accumulator chains per warp to hide MMA pipeline latency
    uint32_t a0 = 0x3c003c00u + threadIdx.x;
    uint32_t a1 = 0x3c003c00u;
    uint32_t a2 = 0x3c003c00u;
    uint32_t a3 = 0x3c003c00u;
    uint32_t b0 = 0x3c003c00u;
    uint32_t b1 = 0x3c003c00u;

    if constexpr (MODE == 0) {
        // FP16 x FP16 -> FP32 acc (m16n8k16, 4096 FLOPs/inst)
        float c[4][4] = {};
        for (int i = 0; i < iters; ++i) {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(c[u][0]), "+f"(c[u][1]), "+f"(c[u][2]), "+f"(c[u][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        float s = c[0][0] + c[1][0] + c[2][0] + c[3][0];
        if (s == -12345.678f) sink[threadIdx.x] = s;
    } else if constexpr (MODE == 1) {
        // FP16 x FP16 -> FP16 acc (m16n8k16, 4096 FLOPs/inst)
        uint32_t c[4][2] = {};
        for (int i = 0; i < iters; ++i) {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                    "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                    : "+r"(c[u][0]), "+r"(c[u][1])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        uint32_t s = c[0][0] ^ c[1][0] ^ c[2][0] ^ c[3][0];
        if (s == 0xdeadbeefu) sink[threadIdx.x] = (float)s;
    } else if constexpr (MODE == 2) {
        // FP8 E4M3 x FP8 E4M3 -> FP32 acc (m16n8k32, 8192 FLOPs/inst)
        float c[4][4] = {};
        uint32_t fa0 = 0x38383838u; // 1.0 in e4m3
        uint32_t fa1 = 0x38383838u;
        uint32_t fa2 = 0x38383838u;
        uint32_t fa3 = 0x38383838u;
        uint32_t fb0 = 0x38383838u;
        uint32_t fb1 = 0x38383838u;
        for (int i = 0; i < iters; ++i) {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(c[u][0]), "+f"(c[u][1]), "+f"(c[u][2]), "+f"(c[u][3])
                    : "r"(fa0), "r"(fa1), "r"(fa2), "r"(fa3), "r"(fb0), "r"(fb1));
            }
        }
        float s = c[0][0] + c[1][0] + c[2][0] + c[3][0];
        if (s == -12345.678f) sink[threadIdx.x] = s;
    } else if constexpr (MODE == 3) {
        // FP8 E4M3 x FP8 E4M3 -> FP16 acc (m16n8k32, 8192 FLOPs/inst)
        uint32_t c[4][2] = {};
        uint32_t fa0 = 0x38383838u;
        uint32_t fa1 = 0x38383838u;
        uint32_t fa2 = 0x38383838u;
        uint32_t fa3 = 0x38383838u;
        uint32_t fb0 = 0x38383838u;
        uint32_t fb1 = 0x38383838u;
        for (int i = 0; i < iters; ++i) {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
                    "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                    : "+r"(c[u][0]), "+r"(c[u][1])
                    : "r"(fa0), "r"(fa1), "r"(fa2), "r"(fa3), "r"(fb0), "r"(fb1));
            }
        }
        uint32_t s = c[0][0] ^ c[1][0] ^ c[2][0] ^ c[3][0];
        if (s == 0xdeadbeefu) sink[threadIdx.x] = (float)s;
    }
}

static float time_ms(std::function<void()> fn, int warmup, int runs, cudaStream_t s = 0) {
    for (int i = 0; i < warmup; ++i) fn();
    CHECK_CUDA(cudaStreamSynchronize(s));
    cudaEvent_t st, en;
    CHECK_CUDA(cudaEventCreate(&st));
    CHECK_CUDA(cudaEventCreate(&en));
    CHECK_CUDA(cudaEventRecord(st, s));
    for (int i = 0; i < runs; ++i) fn();
    CHECK_CUDA(cudaEventRecord(en, s));
    CHECK_CUDA(cudaEventSynchronize(en));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, st, en));
    CHECK_CUDA(cudaEventDestroy(st));
    CHECK_CUDA(cudaEventDestroy(en));
    return ms / runs;
}

static void query_nvidia_smi_brief(const char* label) {
    char cmd[256];
    snprintf(cmd, sizeof(cmd),
             "nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu,pstate "
             "--format=csv,noheader");
    FILE* p = popen(cmd, "r");
    if (p) {
        char buf[256] = {};
        if (fgets(buf, sizeof(buf), p)) {
            buf[strcspn(buf, "\r\n")] = 0;
            printf("  [telemetry %-18s] %s\n", label, buf);
        }
        pclose(p);
    }
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    printf("===================================================================\n");
    printf("l4-engine Step 0B: Colab NVIDIA L4 Ground-Truth Hardware Fingerprint\n");
    printf("===================================================================\n\n");

    CHECK_CU(cuInit(0));
    CUdevice cu_dev;
    CHECK_CU(cuDeviceGet(&cu_dev, 0));

    // 1. Bare-metal Driver API VRAM before Runtime init overhead
    CHECK_CUDA(cudaSetDevice(0));
    size_t free_b = 0, total_b = 0;
    CHECK_CU(cuMemGetInfo(&free_b, &total_b));

    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));

    printf("[1] GPU SILICON & MEMORY CONSTANTS\n");
    printf("  Device Name               : %s\n", prop.name);
    printf("  Compute Capability        : sm_%d%d\n", prop.major, prop.minor);
    printf("  SM Count                  : %d\n", prop.multiProcessorCount);
    printf("  Total VRAM (cuMemGetInfo) : %.2f MiB (%.3f GiB)\n",
           total_b / (1024.0 * 1024.0), total_b / (1024.0 * 1024.0 * 1024.0));
    printf("  Free VRAM (clean C++ ctx) : %.2f MiB (%.3f GiB) [ctx overhead: %.2f MiB]\n",
           free_b / (1024.0 * 1024.0), free_b / (1024.0 * 1024.0 * 1024.0),
           (total_b - free_b) / (1024.0 * 1024.0));
    printf("  L2 Cache Size             : %d bytes (%.2f MiB)\n",
           prop.l2CacheSize, prop.l2CacheSize / (1024.0 * 1024.0));
    printf("  persistingL2CacheMaxSize  : %d bytes (%.2f MiB)\n",
           prop.persistingL2CacheMaxSize, prop.persistingL2CacheMaxSize / (1024.0 * 1024.0));
    printf("  accessPolicyMaxWindowSize : %d bytes (%.2f MiB)\n",
           prop.accessPolicyMaxWindowSize, prop.accessPolicyMaxWindowSize / (1024.0 * 1024.0));
    printf("  SharedMem / SM (opt-in)   : %zu KiB (%zu KiB / block)\n",
           prop.sharedMemPerMultiprocessor / 1024, prop.sharedMemPerBlockOptin / 1024);
    printf("  Regs / SM                 : %d\n", prop.regsPerMultiprocessor);
    int sm_clk_khz = 0, mem_clk_khz = 0, ecc_en = 0;
    CHECK_CUDA(cudaDeviceGetAttribute(&sm_clk_khz, cudaDevAttrClockRate, 0));
    CHECK_CUDA(cudaDeviceGetAttribute(&mem_clk_khz, cudaDevAttrMemoryClockRate, 0));
    CHECK_CUDA(cudaDeviceGetAttribute(&ecc_en, cudaDevAttrEccEnabled, 0));
    printf("  Max SM Clock / Mem Clock  : %d MHz / %d MHz (Bus: %d-bit)\n",
           sm_clk_khz / 1000, mem_clk_khz / 1000, prop.memoryBusWidth);
    printf("  Theoretical GDDR6 BW      : %.2f GB/s\n",
           2.0 * mem_clk_khz * (prop.memoryBusWidth / 8.0) / 1.0e6);
    printf("  ECC Enabled               : %d\n\n", ecc_en);

    float* d_sink = nullptr;
    CHECK_CUDA(cudaMalloc(&d_sink, 1024 * sizeof(float)));

    // 2. Test cuMemCreate / cuMemMap 17 GiB static slab & GDDR6 Bandwidth
    printf("[2] STATIC cuMemCreate 17 GiB ARENA & GDDR6 BANDWIDTH\n");
    CUmemAllocationProp alloc_prop = {};
    alloc_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    alloc_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    alloc_prop.location.id = 0;

    size_t gran = 0;
    CHECK_CU(cuMemGetAllocationGranularity(&gran, &alloc_prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    const size_t arena_bytes = ((size_t)17ULL * 1024ULL * 1024ULL * 1024ULL / gran) * gran;
    CUdeviceptr arena_ptr = 0;
    CUmemGenericAllocationHandle arena_handle = 0;
    CHECK_CU(cuMemAddressReserve(&arena_ptr, arena_bytes, gran, 0, 0));
    CHECK_CU(cuMemCreate(&arena_handle, arena_bytes, &alloc_prop, 0));
    CHECK_CU(cuMemMap(arena_ptr, arena_bytes, 0, arena_handle, 0));
    CUmemAccessDesc access_desc = {};
    access_desc.location = alloc_prop.location;
    access_desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    CHECK_CU(cuMemSetAccess(arena_ptr, arena_bytes, &access_desc, 1));

    size_t free_after = 0, total_after = 0;
    CHECK_CU(cuMemGetInfo(&free_after, &total_after));
    printf("  cuMemCreate granularity   : %.2f MiB\n", gran / (1024.0 * 1024.0));
    printf("  17 GiB Arena Mapped OK!   : Free remaining = %.2f MiB (%.3f GiB)\n",
           free_after / (1024.0 * 1024.0), free_after / (1024.0 * 1024.0 * 1024.0));

    // Touch first 512 MiB for STREAM read
    const size_t stream_bytes = 512ULL * 1024ULL * 1024ULL;
    const size_t stream_f4 = stream_bytes / sizeof(float4);
    float4* d_arena = reinterpret_cast<float4*>(arena_ptr);
    CHECK_CUDA(cudaMemset(d_arena, 1, stream_bytes));

    float ms_stream = time_ms([&]() {
        stream_read_f4<<<prop.multiProcessorCount * 4, 256>>>(d_arena, d_sink, stream_f4);
    }, 5, 30);
    printf("  GDDR6 STREAM Read (512MB) : %.3f ms -> %.2f GB/s (%.1f%% of 300 GB/s)\n",
           ms_stream, (stream_bytes / 1e9) / (ms_stream / 1e3),
           ((stream_bytes / 1e9) / (ms_stream / 1e3)) / 3.0);

    // Random MoE gather across full 17 GiB arena (320 experts * 1.77 MiB = 566.4 MiB)
    const int num_moe_reads = 320; // 40 layers * 8 experts
    const size_t expert_bytes = 1855488; // ~1.77 MiB (3*2048*512*0.5625 rounded to 16B)
    const size_t expert_f4 = expert_bytes / sizeof(float4);
    const size_t max_experts_in_arena = arena_bytes / expert_bytes;
    std::vector<uint64_t> h_offs(num_moe_reads);
    uint64_t rng = 0x123456789abcdef0ULL;
    for (int i = 0; i < num_moe_reads; ++i) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        h_offs[i] = (rng % max_experts_in_arena) * expert_f4;
    }
    uint64_t* d_offs = nullptr;
    CHECK_CUDA(cudaMalloc(&d_offs, num_moe_reads * sizeof(uint64_t)));
    CHECK_CUDA(cudaMemcpy(d_offs, h_offs.data(), num_moe_reads * sizeof(uint64_t), cudaMemcpyHostToDevice));

    float ms_moe_rand = time_ms([&]() {
        moe_gather_read_f4<<<prop.multiProcessorCount * 2, 256>>>(d_arena, d_offs, num_moe_reads, expert_f4, d_sink, false);
    }, 5, 20);
    float ms_moe_evict = time_ms([&]() {
        moe_gather_read_f4<<<prop.multiProcessorCount * 2, 256>>>(d_arena, d_offs, num_moe_reads, expert_f4, d_sink, true);
    }, 5, 20);
    double moe_gb = (double)num_moe_reads * expert_bytes / 1e9;
    printf("  17 GiB Random MoE Gather  : %.3f ms -> %.2f GB/s (normal) | %.3f ms -> %.2f GB/s (evict_first)\n",
           ms_moe_rand, moe_gb / (ms_moe_rand / 1e3),
           ms_moe_evict, moe_gb / (ms_moe_evict / 1e3));

    // Wave quantization probe: 64 tiles of 231,936 bytes (14.8 MB = 1 layer of 8 experts)
    // Launched as 64 CTAs (2 waves on 58 SMs!) vs 58 persistent CTAs
    const int n_tiles = 64;
    const size_t tile_bytes = expert_bytes / 8; // 8 tiles per expert * 8 experts = 64 tiles
    const size_t tile_f4 = tile_bytes / sizeof(float4);
    std::vector<uint64_t> h_tiles(n_tiles);
    for (int i = 0; i < n_tiles; ++i) h_tiles[i] = h_offs[i / 8] + (i % 8) * tile_f4;
    uint64_t* d_tiles = nullptr;
    CHECK_CUDA(cudaMalloc(&d_tiles, n_tiles * sizeof(uint64_t)));
    CHECK_CUDA(cudaMemcpy(d_tiles, h_tiles.data(), n_tiles * sizeof(uint64_t), cudaMemcpyHostToDevice));

    float ms_64cta = time_ms([&]() {
        wave_quant_probe<<<64, 256>>>(d_arena, d_tiles, n_tiles, tile_f4, d_sink);
    }, 10, 100);
    float ms_58cta = time_ms([&]() {
        wave_quant_probe<<<58, 256>>>(d_arena, d_tiles, n_tiles, tile_f4, d_sink);
    }, 10, 100);
    printf("  Wave Quant (64 tiles/lyr) : 64 CTAs = %.4f ms (%.1f GB/s) | 58 CTAs = %.4f ms (%.1f GB/s)\n\n",
           ms_64cta, (n_tiles * tile_bytes / 1e9) / (ms_64cta / 1e3),
           ms_58cta, (n_tiles * tile_bytes / 1e9) / (ms_58cta / 1e3));

    // 3. L2 Cache Persistence & 32 MiB Vocab Shortlist Probe
    printf("[3] L2 CACHE PERSISTENCE (32 MiB SHORTLIST SIMULATION)\n");
    const size_t sl_cap = 32ULL * 1024ULL * 1024ULL;
    const size_t sl_bytes = std::min(sl_cap, (size_t)prop.persistingL2CacheMaxSize);
    const size_t sl_f4 = sl_bytes / sizeof(float4);
    const size_t flush_bytes = 64ULL * 1024ULL * 1024ULL;
    const size_t flush_f4 = flush_bytes / sizeof(float4);
    float4* d_shortlist = d_arena; // start of arena
    float4* d_flush = d_arena + (128ULL * 1024ULL * 1024ULL / sizeof(float4));

    // (a) Warm back-to-back 4x read (no interference)
    stream_read_f4<<<prop.multiProcessorCount * 4, 256>>>(d_shortlist, d_sink, sl_f4);
    CHECK_CUDA(cudaDeviceSynchronize());
    float ms_l2_warm = time_ms([&]() {
        for (int k = 0; k < 4; ++k)
            stream_read_f4<<<prop.multiProcessorCount * 4, 256>>>(d_shortlist, d_sink, sl_f4);
    }, 3, 20) / 4.0f;

    // (b) Interleaved with 64 MiB normal streaming read (no persistence)
    float ms_l2_thrashed = time_ms([&]() {
        stream_read_f4<<<prop.multiProcessorCount * 4, 256>>>(d_flush, d_sink, flush_f4);
        stream_read_f4<<<prop.multiProcessorCount * 4, 256>>>(d_shortlist, d_sink, sl_f4);
    }, 3, 15);
    float ms_flush_only = time_ms([&]() {
        stream_read_f4<<<prop.multiProcessorCount * 4, 256>>>(d_flush, d_sink, flush_f4);
    }, 3, 15);
    float ms_sl_after_thrash = ms_l2_thrashed - ms_flush_only;

    // (c) With cudaAccessPolicyWindow Persisting + evict_first streaming interference
    CHECK_CUDA(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, sl_bytes));
    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreate(&stream));
    cudaStreamAttrValue attr = {};
    attr.accessPolicyWindow.base_ptr = (void*)d_shortlist;
    attr.accessPolicyWindow.num_bytes = sl_bytes;
    attr.accessPolicyWindow.hitRatio = 1.0f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    CHECK_CUDA(cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr));

    // Warm shortlist under persisting window
    stream_read_f4<<<prop.multiProcessorCount * 4, 256, 0, stream>>>(d_shortlist, d_sink, sl_f4);
    CHECK_CUDA(cudaStreamSynchronize(stream));

    float ms_flush_evict = time_ms([&]() {
        stream_read_evict_first_f4<<<prop.multiProcessorCount * 4, 256, 0, stream>>>(d_flush, d_sink, flush_f4);
    }, 3, 15, stream);
    float ms_l2_protected = time_ms([&]() {
        stream_read_evict_first_f4<<<prop.multiProcessorCount * 4, 256, 0, stream>>>(d_flush, d_sink, flush_f4);
        stream_read_f4<<<prop.multiProcessorCount * 4, 256, 0, stream>>>(d_shortlist, d_sink, sl_f4);
    }, 3, 15, stream);
    float ms_sl_protected = ms_l2_protected - ms_flush_evict;

    // Reset L2 window
    attr.accessPolicyWindow.num_bytes = 0;
    CHECK_CUDA(cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr));
    CHECK_CUDA(cudaCtxResetPersistingL2Cache());
    CHECK_CUDA(cudaStreamDestroy(stream));

    double sl_gb = sl_bytes / 1e9;
    printf("  Shortlist Window Size     : %.2f MiB\n", sl_bytes / (1024.0 * 1024.0));
    printf("  Back-to-back L2 Hit       : %.4f ms -> %.1f GB/s\n", ms_l2_warm, sl_gb / (ms_l2_warm / 1e3));
    printf("  After 64MB Normal Thrash  : %.4f ms -> %.1f GB/s\n", ms_sl_after_thrash, sl_gb / (ms_sl_after_thrash / 1e3));
    printf("  After 64MB evict_first+Win: %.4f ms -> %.1f GB/s\n\n", ms_sl_protected, sl_gb / (ms_sl_protected / 1e3));

    // Release 17 GiB arena before PCIe/CPU tests
    CHECK_CU(cuMemUnmap(arena_ptr, arena_bytes));
    CHECK_CU(cuMemRelease(arena_handle));
    CHECK_CU(cuMemAddressFree(arena_ptr, arena_bytes));
    CHECK_CUDA(cudaFree(d_offs));
    CHECK_CUDA(cudaFree(d_tiles));

    // 4. PCIe Bandwidth & Zero-Copy Latency
    printf("[4] PCIe INTERCONNECT & ZERO-COPY ENGRAM ROUND-TRIP\n");
    const size_t pcie_bytes = 64ULL * 1024ULL * 1024ULL;
    void* h_pin = nullptr;
    void* d_pcie = nullptr;
    CHECK_CUDA(cudaHostAlloc(&h_pin, pcie_bytes, cudaHostAllocDefault));
    CHECK_CUDA(cudaMalloc(&d_pcie, pcie_bytes));
    memset(h_pin, 0x3c, pcie_bytes);

    float ms_h2d = time_ms([&]() {
        CHECK_CUDA(cudaMemcpyAsync(d_pcie, h_pin, pcie_bytes, cudaMemcpyHostToDevice));
    }, 3, 20);
    float ms_d2h = time_ms([&]() {
        CHECK_CUDA(cudaMemcpyAsync(h_pin, d_pcie, pcie_bytes, cudaMemcpyDeviceToHost));
    }, 3, 20);
    const size_t qsa_cold_bytes = 12373196; // 11.8 MiB (512 blocks * 10 layers * NVFP4)
    float ms_qsa_cold = time_ms([&]() {
        CHECK_CUDA(cudaMemcpyAsync(d_pcie, h_pin, qsa_cold_bytes, cudaMemcpyHostToDevice));
    }, 5, 30);
    float ms_4k_copy = time_ms([&]() {
        CHECK_CUDA(cudaMemcpyAsync(d_pcie, h_pin, 4096, cudaMemcpyHostToDevice));
    }, 20, 200);

    printf("  Pinned HtoD (64 MiB)      : %.3f ms -> %.2f GB/s\n", ms_h2d, (pcie_bytes / 1e9) / (ms_h2d / 1e3));
    printf("  Pinned DtoH (64 MiB)      : %.3f ms -> %.2f GB/s\n", ms_d2h, (pcie_bytes / 1e9) / (ms_d2h / 1e3));
    printf("  11.8 MiB Cold QSA KV HtoD : %.3f ms\n", ms_qsa_cold);
    printf("  4 KiB cudaMemcpyAsync     : %.2f us\n", ms_4k_copy * 1000.0f);

    // Zero-copy mapped read & full spin-poll round-trip with 1 GiB host Engram gather
    HostGpuMailbox* h_mb = nullptr;
    HostGpuMailbox* d_mb = nullptr;
    CHECK_CUDA(cudaHostAlloc(&h_mb, sizeof(HostGpuMailbox), cudaHostAllocMapped));
    CHECK_CUDA(cudaHostGetDevicePointer(&d_mb, h_mb, 0));
    memset((void*)h_mb, 0, sizeof(HostGpuMailbox));

    float ms_zc_4k = time_ms([&]() {
        zero_copy_read_4k<<<1, 256>>>(reinterpret_cast<const float4*>(d_mb->out_vec), d_sink);
    }, 20, 200);
    printf("  4 KiB Zero-Copy GPU Read  : %.2f us\n", ms_zc_4k * 1000.0f);

    // Allocate 512 MiB simulated FP8 Engram table in host RAM and time full GPU->CPU(16-row gather)->GPU round-trip
    const size_t engram_rows = 4ULL * 1024ULL * 1024ULL; // 4M * 128B = 512 MiB
    std::vector<uint8_t> engram_tbl(engram_rows * 128, 0x38);
    std::atomic<bool> stop_cpu{false};
    const int rt_iters = 500;
    std::thread cpu_worker([&]() {
        uint32_t last = 0;
        while (!stop_cpu.load(std::memory_order_relaxed)) {
            uint32_t cur = h_mb->req_seq;
            if (cur > last) {
                uint32_t tok = h_mb->token_ids[0];
                // Gather 16 random 128-byte rows (2 KiB) and unpack into 2048 floats (half = 1024 floats = 4 KiB)
                uint64_t h = tok * 0x9e3779b97f4a7c15ULL;
                for (int r = 0; r < 16; ++r) {
                    h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ULL;
                    size_t row = (size_t)(h & (engram_rows - 1));
                    const uint8_t* src = &engram_tbl[row * 128];
                    for (int j = 0; j < 64; ++j) {
                        h_mb->out_vec[r * 64 + j] = (float)src[j];
                    }
                }
                std::atomic_thread_fence(std::memory_order_release);
                h_mb->ack_seq = cur;
                last = cur;
            }
        }
    });

    int* d_timed_out = nullptr;
    CHECK_CUDA(cudaMalloc(&d_timed_out, sizeof(int)));
    auto t0 = std::chrono::high_resolution_clock::now();
    mailbox_roundtrip_kernel<<<1, 32>>>(d_mb, rt_iters, d_sink, d_timed_out);
    CHECK_CUDA(cudaDeviceSynchronize());
    auto t1 = std::chrono::high_resolution_clock::now();
    stop_cpu.store(true);
    cpu_worker.join();
    int h_timed_out = 0;
    CHECK_CUDA(cudaMemcpy(&h_timed_out, d_timed_out, sizeof(int), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaFree(d_timed_out));
    double rt_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / rt_iters;
    if (h_timed_out) {
        printf("  GPU->CPU Spin-Poll TIMED OUT at iter %d (sys-scope PCIe polling blocked!)\n\n", h_timed_out);
    } else {
        printf("  GPU->CPU(16-row Engram)->GPU Spin-Poll Round-Trip: %.2f us/token\n\n", rt_us);
    }

    CHECK_CUDA(cudaFreeHost(h_mb));
    CHECK_CUDA(cudaFreeHost(h_pin));
    CHECK_CUDA(cudaFree(d_pcie));

    // 5. Host CPU DDR4 Bandwidth & Cold-Expert GEMV Probe (6 vs 12 threads)
    printf("[5] HOST CPU REALITY (CASCADE LAKE DDR4 BW & 1.77 MiB EXPERT GEMV)\n");
    const size_t cpu_buf_bytes = 256ULL * 1024ULL * 1024ULL;
    std::vector<float> cpu_buf(cpu_buf_bytes / sizeof(float), 1.0f);
    for (int nthr : {6, 12}) {
        omp_set_num_threads(nthr);
        double best_gbps = 0.0;
        for (int r = 0; r < 5; ++r) {
            auto s0 = std::chrono::high_resolution_clock::now();
            double sum = 0.0;
            #pragma omp parallel for reduction(+:sum) schedule(static)
            for (size_t i = 0; i < cpu_buf.size(); ++i) sum += cpu_buf[i];
            auto s1 = std::chrono::high_resolution_clock::now();
            double sec = std::chrono::duration<double>(s1 - s0).count();
            if (sum < 0) printf("%f", sum);
            best_gbps = std::max(best_gbps, (cpu_buf_bytes / 1e9) / sec);
        }

        // Simulate 1 Qwen4 NVFP4 expert GEMV: 3 * (2048 * 512) packed nibbles (1.5 MiB + scales)
        const int M = 512, K = 2048;
        std::vector<uint8_t> w_packed(3 * M * (K / 2), 0x21);
        std::vector<float> x(K, 0.5f), y(3 * M, 0.0f);
        static const float e2m1_lut[16] = {
            0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
        };
        auto g0 = std::chrono::high_resolution_clock::now();
        const int greps = 50;
        for (int rep = 0; rep < greps; ++rep) {
            #pragma omp parallel for schedule(static)
            for (int row = 0; row < 3 * M; ++row) {
                const uint8_t* wp = &w_packed[(size_t)row * (K / 2)];
                float acc = 0.0f;
                for (int k = 0; k < K / 2; ++k) {
                    uint8_t b = wp[k];
                    acc += e2m1_lut[b & 0xF] * x[2 * k] + e2m1_lut[b >> 4] * x[2 * k + 1];
                }
                y[row] = acc;
            }
        }
        auto g1 = std::chrono::high_resolution_clock::now();
        double gemv_us = std::chrono::duration<double, std::micro>(g1 - g0).count() / greps;
        printf("  %2d threads | DDR4 Read = %5.1f GB/s | 1 Qwen4 Expert NVFP4 GEMV = %6.1f us (y0=%.1f)\n",
               nthr, best_gbps, gemv_us, y[0]);
    }
    printf("\n");

    // 6. 72W TDP Sustained Tensor Core MMA Benchmark (4 sm_89 MMA modes)
    printf("[6] 72W TDP SUSTAINED sm_89 TENSOR CORE PEAK & THERMAL DROOP\n");
    const int blocks = prop.multiProcessorCount * 4;
    const int threads = 256; // 8 warps/block -> 32 warps/SM
    const int total_warps = blocks * (threads / 32);

    auto run_mma_mode = [&](const char* name, int mode, double flops_per_inst, int burst_iters) {
        printf("  Mode: %s\n", name);
        auto launch = [&](int it) {
            if (mode == 0) mma_bench_kernel<0><<<blocks, threads>>>(it, d_sink);
            else if (mode == 1) mma_bench_kernel<1><<<blocks, threads>>>(it, d_sink);
            else if (mode == 2) mma_bench_kernel<2><<<blocks, threads>>>(it, d_sink);
            else mma_bench_kernel<3><<<blocks, threads>>>(it, d_sink);
        };
        // Cold burst
        float ms_cold = time_ms([&]() { launch(burst_iters); }, 1, 3);
        double total_flops = (double)total_warps * (double)burst_iters * 4.0 * flops_per_inst;
        printf("    Cold burst   : %.2f TFLOPS (%.2f ms)\n", (total_flops / 1e12) / (ms_cold / 1e3), ms_cold);
        query_nvidia_smi_brief("burst");

        // Sustained 6s thermal soak
        auto s0 = std::chrono::steady_clock::now();
        int chunks = 0;
        double last_tflops = 0.0;
        while (std::chrono::duration<double>(std::chrono::steady_clock::now() - s0).count() < 6.0) {
            float ms = time_ms([&]() { launch(burst_iters); }, 0, 2);
            last_tflops = (total_flops / 1e12) / (ms / 1e3);
            chunks++;
        }
        printf("    After 6s     : %.2f TFLOPS (%d chunks)\n", last_tflops, chunks);
        query_nvidia_smi_brief("6s soak");
    };

    run_mma_mode("FP16 x FP16 -> FP32 acc (m16n8k16)", 0, 4096.0, 20000);
    run_mma_mode("FP16 x FP16 -> FP16 acc (m16n8k16)", 1, 4096.0, 40000);
    run_mma_mode("FP8  x FP8  -> FP32 acc (m16n8k32)", 2, 8192.0, 20000);
    run_mma_mode("FP8  x FP8  -> FP16 acc (m16n8k32)", 3, 8192.0, 40000);

    CHECK_CUDA(cudaFree(d_sink));
    printf("\nALL PROBES COMPLETED CLEANLY.\n");
    return 0;
}
