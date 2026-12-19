cmake_minimum_required(VERSION 3.24)
project(l4_engine LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Strictly target Google Colab NVIDIA L4 (AD104, sm_89) — zero multi-arch bloat, zero runtime JIT
set(CMAKE_CUDA_ARCHITECTURES 89)

find_package(CUDAToolkit REQUIRED)

add_compile_options(
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=native -Wall -Wextra>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -lineinfo --expt-relaxed-constexpr>
)

# Phase 0 standalone probes
add_executable(l4_fingerprint probes/l4_fingerprint.cu)
target_link_libraries(l4_fingerprint PRIVATE CUDA::cuda_driver CUDA::cublasLt)
target_compile_options(l4_fingerprint PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopenmp>)
target_link_options(l4_fingerprint PRIVATE -fopenmp)

add_executable(nvfp4_persistent_moe probes/nvfp4_persistent_moe.cu)
add_executable(nvfp4_mma_moe probes/nvfp4_mma_moe.cu)
add_executable(shortlist_lm_head probes/shortlist_lm_head.cu)
