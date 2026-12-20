// csrc/core/vram_slab.cuh
// Bare-metal CUDA Driver API static VRAM slab (cuMemCreate / cuMemMap) engineered for NVIDIA L4.
// Eliminates PyTorch/cudaMalloc allocator fragmentation across the 22,369 MiB clean L4 budget.
#pragma once

#include "cuda_utils.cuh"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace l4 {

class StaticVramSlab {
public:
    StaticVramSlab() = default;
    ~StaticVramSlab() { release(); }

    StaticVramSlab(const StaticVramSlab&) = delete;
    StaticVramSlab& operator=(const StaticVramSlab&) = delete;

    // Reserve virtual address space and map physical 2 MiB chunks up to `total_bytes`.
    void init(size_t total_bytes, int device_ordinal = 0) {
        release();
        CHECK_CU(cuInit(0));
        // Ensure primary runtime context is active on device_ordinal
        CHECK_CUDA(cudaSetDevice(device_ordinal));
        CHECK_CUDA(cudaFree(0));

        CUdevice dev = 0;
        CHECK_CU(cuDeviceGet(&dev, device_ordinal));

        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device_ordinal;

        CHECK_CU(cuMemGetAllocationGranularity(&granularity_, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
        size_t padded_bytes = align_up(total_bytes, granularity_);

        size_t free_b = 0, total_b = 0;
        CHECK_CU(cuMemGetInfo(&free_b, &total_b));
        if (padded_bytes > free_b) {
            char msg[256];
            std::snprintf(msg, sizeof(msg),
                          "[l4-engine] StaticVramSlab OOM: requested %.2f MiB (gran=%.2f MiB) > free %.2f MiB (total %.2f MiB)",
                          padded_bytes / 1048576.0, granularity_ / 1048576.0,
                          free_b / 1048576.0, total_b / 1048576.0);
            throw std::runtime_error(msg);
        }

        CHECK_CU(cuMemAddressReserve(&base_va_, padded_bytes, granularity_, 0, 0));
        capacity_ = padded_bytes;

        // Allocate physical memory in 256 MiB chunks so large arenas map cleanly
        constexpr size_t MAX_CHUNK = 256ULL * 1024 * 1024;
        size_t mapped = 0;
        CUmemAccessDesc access{};
        access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access.location.id = device_ordinal;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

        mapped_bytes_ = 0;
        while (mapped < padded_bytes) {
            size_t chunk = padded_bytes - mapped;
            if (chunk > MAX_CHUNK) chunk = align_up(MAX_CHUNK, granularity_);
            chunk = align_up(chunk, granularity_);
            if (mapped + chunk > padded_bytes) chunk = padded_bytes - mapped;

            CUmemGenericAllocationHandle handle = 0;
            CUresult cr = cuMemCreate(&handle, chunk, &prop, 0);
            if (cr != CUDA_SUCCESS) {
                release();
                CHECK_CU(cr);
            }
            CUresult mr = cuMemMap(base_va_ + mapped, chunk, 0, handle, 0);
            if (mr != CUDA_SUCCESS) {
                CHECK_CU_WARN(cuMemRelease(handle));
                release();
                CHECK_CU(mr);
            }
            handles_.push_back({handle, mapped, chunk});
            mapped += chunk;
            mapped_bytes_ = mapped;
        }
        CUresult ar = cuMemSetAccess(base_va_, padded_bytes, &access, 1);
        if (ar != CUDA_SUCCESS) {
            release();
            CHECK_CU(ar);
        }
        offset_ = 0;
    }

    template <typename T>
    T* alloc(size_t count, size_t alignment = L4_ALIGN) {
        size_t bytes = count * sizeof(T);
        size_t aligned_off = align_up(offset_, alignment);
        if (aligned_off + bytes > capacity_) {
            char msg[256];
            std::snprintf(msg, sizeof(msg),
                          "[l4-engine] StaticVramSlab overflow: need %.2f MiB at offset %.2f MiB / %.2f MiB cap",
                          bytes / 1048576.0, aligned_off / 1048576.0, capacity_ / 1048576.0);
            throw std::runtime_error(msg);
        }
        offset_ = aligned_off + bytes;
        return reinterpret_cast<T*>(base_va_ + aligned_off);
    }

    // Zero a region synchronously or on stream
    void zero_range(void* ptr, size_t bytes, cudaStream_t stream = 0) const {
        CHECK_CUDA(cudaMemsetAsync(ptr, 0, bytes, stream));
    }

    size_t used_bytes() const { return offset_; }
    size_t capacity_bytes() const { return capacity_; }
    size_t remaining_bytes() const { return capacity_ - offset_; }
    size_t granularity_bytes() const { return granularity_; }
    void* base_ptr() const { return reinterpret_cast<void*>(base_va_); }

    void release() {
        if (base_va_ != 0) {
            if (mapped_bytes_ > 0) {
                CHECK_CU_WARN(cuMemUnmap(base_va_, mapped_bytes_));
            }
            for (const auto& h : handles_) {
                CHECK_CU_WARN(cuMemRelease(h.handle));
            }
            CHECK_CU_WARN(cuMemAddressFree(base_va_, capacity_));
            handles_.clear();
            base_va_ = 0;
            capacity_ = 0;
            mapped_bytes_ = 0;
            offset_ = 0;
        }
    }

private:
    struct Chunk {
        CUmemGenericAllocationHandle handle;
        size_t offset;
        size_t size;
    };
    CUdeviceptr base_va_ = 0;
    size_t capacity_ = 0;
    size_t mapped_bytes_ = 0;
    size_t offset_ = 0;
    size_t granularity_ = 2ULL * 1024 * 1024;
    std::vector<Chunk> handles_;
};

} // namespace l4
