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
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
    $<$<COMPILE_LANGUAGE:CXX>:-march=native>
    $<$<COMPILE_LANGUAGE:CXX>:-Wall>
    $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)

# Phase 0 standalone probes
add_executable(l4_fingerprint probes/l4_fingerprint.cu)
target_link_libraries(l4_fingerprint PRIVATE CUDA::cuda_driver CUDA::cublasLt)
target_compile_options(l4_fingerprint PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopenmp>)
target_link_options(l4_fingerprint PRIVATE -fopenmp)

add_executable(nvfp4_persistent_moe probes/nvfp4_persistent_moe.cu)
add_executable(nvfp4_mma_moe probes/nvfp4_mma_moe.cu)
add_executable(shortlist_lm_head probes/shortlist_lm_head.cu)

# Core zero-PyTorch runtime library
add_library(l4_core STATIC
    csrc/core/safetensors_loader.cpp
    csrc/core/dflash2_loader.cpp
    csrc/host/host_tables.cpp
    csrc/runtime/qwen4_runner.cu
)
target_include_directories(l4_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/csrc ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(l4_core PUBLIC CUDA::cuda_driver CUDA::cudart)

# Milestone 1 deterministic FP32 kernel parity suite
add_executable(test_kernels tests/test_kernels.cu)
target_link_libraries(test_kernels PRIVATE l4_core)

# Milestone 1 bare-metal zero-PyTorch Qwen4-35B-A3B CLI runner
add_executable(l4_qwen4_cli csrc/cli/main.cpp)
target_link_libraries(l4_qwen4_cli PRIVATE l4_core)
