cmake_minimum_required(VERSION 3.24)
project(l4_engine LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Strictly target Google Colab NVIDIA L4 (AD104, sm_89) — zero multi-arch bloat, zero runtime JIT
set(CMAKE_CUDA_ARCHITECTURES 89)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(L4_BUILD_PROBES "Build Phase 0 standalone CUDA probes" ON)
option(L4_BUILD_TESTS  "Build C++/CUDA parity and streaming tests" ON)
option(L4_BUILD_CLI    "Build standalone C++ CLI binary" ON)
option(L4_BUILD_PYTHON "Build zero-PyTorch nanobind Python extension" OFF)
option(L4_PORTABLE_CPU "Use x86-64-v3 instead of Cascade Lake AVX-512" OFF)

find_package(CUDAToolkit REQUIRED)

if(L4_PORTABLE_CPU)
    set(L4_CPU_ARCH_FLAG "-march=x86-64-v3")
else()
    set(L4_CPU_ARCH_FLAG "-march=cascadelake")
endif()

add_compile_options(
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
    $<$<COMPILE_LANGUAGE:CXX>:${L4_CPU_ARCH_FLAG}>
    $<$<COMPILE_LANGUAGE:CXX>:-Wall>
    $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)

# Phase 0 standalone probes
if(L4_BUILD_PROBES)
    add_executable(l4_fingerprint probes/l4_fingerprint.cu)
    target_link_libraries(l4_fingerprint PRIVATE CUDA::cuda_driver CUDA::cublasLt)
    target_compile_options(l4_fingerprint PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopenmp>)
    target_link_options(l4_fingerprint PRIVATE -fopenmp)

    add_executable(nvfp4_persistent_moe probes/nvfp4_persistent_moe.cu)
    add_executable(nvfp4_mma_moe probes/nvfp4_mma_moe.cu)
    add_executable(shortlist_lm_head probes/shortlist_lm_head.cu)
endif()

# Core zero-PyTorch runtime library (links strictly CUDA Driver/Runtime + glibc dl)
add_library(l4_core STATIC
    csrc/core/http_stream_loader.cpp
    csrc/core/safetensors_loader.cpp
    csrc/core/dflash2_loader.cpp
    csrc/host/host_tables.cpp
    csrc/runtime/qwen4_runner.cu
)
target_include_directories(l4_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/csrc ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(l4_core PUBLIC CUDA::cuda_driver CUDA::cudart ${CMAKE_DL_LIBS})

# Deterministic FP32 kernel parity + HTTP streaming regression tests
if(L4_BUILD_TESTS)
    add_executable(test_kernels tests/test_kernels.cu)
    target_link_libraries(test_kernels PRIVATE l4_core)

    add_executable(test_http_stream tests/test_http_stream.cpp)
    target_link_libraries(test_http_stream PRIVATE l4_core)
endif()

# Standalone bare-metal zero-PyTorch Qwen4-35B-A3B CLI runner
if(L4_BUILD_CLI)
    add_executable(l4_qwen4_cli csrc/cli/main.cpp)
    target_link_libraries(l4_qwen4_cli PRIVATE l4_core)
endif()

# Thin zero-PyTorch nanobind Python module (precompiled -arch=sm_89 Colab wheel)
if(L4_BUILD_PYTHON)
    find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE
        OUTPUT_VARIABLE nanobind_ROOT
        RESULT_VARIABLE nb_rc
    )
    if(NOT nb_rc EQUAL 0)
        message(FATAL_ERROR "nanobind not found in ${Python_EXECUTABLE}; install nanobind>=2.0")
    endif()
    find_package(nanobind CONFIG REQUIRED)
    nanobind_add_module(_l4_engine STABLE_ABI NB_STATIC csrc/python/bindings.cpp)
    target_link_libraries(_l4_engine PRIVATE l4_core)
    set_target_properties(_l4_engine PROPERTIES
        BUILD_WITH_INSTALL_RPATH TRUE
        INSTALL_RPATH "/usr/local/cuda/lib64;$ORIGIN"
    )
    install(TARGETS _l4_engine LIBRARY DESTINATION l4_engine)
endif()
