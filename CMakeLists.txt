cmake_minimum_required(VERSION 3.24)
project(TigerInfer VERSION 0.1.0 LANGUAGES CXX)

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_SYSTEM_PROCESSOR STREQUAL "x86_64"
   OR NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    message(FATAL_ERROR "TigerInfer targets x86-64 Linux and GCC")
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
option(TIGER_PYTHON "Build the nanobind module" ON)
option(TIGER_SANITIZE "Instrument native code with ASan and UBSan" OFF)
option(TIGER_PORTABLE "Experimental baseline x86-64 with dispatched SIMD" OFF)
if(TIGER_PORTABLE)
    # Keep baseline code and all cross-TU boundaries independent from host ISA.
    add_compile_options(-march=x86-64 -mtune=generic -fno-lto -fno-tree-vectorize)
    add_link_options(-fno-lto)
else()
    set(TIGER_NATIVE_ARCH -march=tigerlake -mtune=tigerlake)
endif()
find_package(OpenMP REQUIRED COMPONENTS CXX)

add_library(tiger_core STATIC csrc/runtime.cpp csrc/validation.cpp csrc/kernels_scalar.cpp
    csrc/kernels_avx2.cpp csrc/kernels_avx512.cpp
    csrc/mapped_file.cpp csrc/gguf.cpp csrc/model_config.cpp csrc/tensor.cpp
    csrc/head_avx2.cpp csrc/head_avx512.cpp
    csrc/attention.cpp csrc/model.cpp csrc/work_guard.cpp csrc/kv_arena.cpp csrc/prefix_cache.cpp
    csrc/batch_avx2.cpp csrc/batch_avx512.cpp csrc/model_batch.cpp
    csrc/speculative.cpp csrc/sampler.cpp csrc/decoding_policy.cpp
    csrc/activation_quant.cpp csrc/kernels_vnni.cpp)
set_target_properties(tiger_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(tiger_core PUBLIC csrc)
target_link_libraries(tiger_core PUBLIC OpenMP::OpenMP_CXX)
target_compile_options(tiger_core PRIVATE -Wall -Wextra -Wpedantic -fno-math-errno
    ${TIGER_NATIVE_ARCH}
    $<$<CONFIG:Release>:-O3>)
set_source_files_properties(csrc/runtime.cpp csrc/validation.cpp csrc/kernels_scalar.cpp
    csrc/mapped_file.cpp csrc/gguf.cpp csrc/model_config.cpp csrc/tensor.cpp
    csrc/model.cpp csrc/model_batch.cpp csrc/work_guard.cpp csrc/kv_arena.cpp csrc/prefix_cache.cpp
    csrc/speculative.cpp csrc/sampler.cpp csrc/decoding_policy.cpp csrc/activation_quant.cpp
    PROPERTIES COMPILE_OPTIONS "-march=x86-64;-fno-tree-vectorize;-ffp-contract=off")
set_source_files_properties(csrc/attention.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
set_source_files_properties(csrc/kernels_vnni.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
set_source_files_properties(csrc/kernels_avx2.cpp csrc/head_avx2.cpp csrc/batch_avx2.cpp PROPERTIES
    COMPILE_OPTIONS "-march=x86-64;-mavx2;-mfma;-mf16c")

if(TIGER_PORTABLE)
    target_compile_definitions(tiger_core PUBLIC TIGER_PORTABLE=1)
    set(TIGER_ZMM "-march=x86-64;-mavx2;-mfma;-mf16c;-mavx512f;-mavx512bw;-mavx512dq;-mavx512vl;-mavx512cd")
    set_source_files_properties(csrc/kernels_avx512.cpp csrc/head_avx512.cpp csrc/batch_avx512.cpp
        PROPERTIES COMPILE_OPTIONS "${TIGER_ZMM}")
    set_source_files_properties(csrc/kernels_vnni.cpp
        PROPERTIES COMPILE_OPTIONS "${TIGER_ZMM};-mavx512vnni;-ffp-contract=off")
endif()

if(TIGER_SANITIZE)
    target_compile_options(tiger_core PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(tiger_core PUBLIC -fsanitize=address,undefined)
endif()

if(TIGER_PYTHON)
    find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
    execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
        RESULT_VARIABLE nanobind_result OUTPUT_VARIABLE nanobind_dir OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(NOT nanobind_result EQUAL 0)
        message(FATAL_ERROR "Install nanobind in the selected Python environment")
    endif()
    find_package(nanobind CONFIG REQUIRED PATHS "${nanobind_dir}" NO_DEFAULT_PATH)
    nanobind_add_module(_tiger_core NOMINSIZE csrc/bindings.cpp)
    target_link_libraries(_tiger_core PRIVATE tiger_core)
endif()

include(CTest)
if(BUILD_TESTING)
    add_executable(tiger_isa_check tests/native/isa_check.cpp)
    target_link_libraries(tiger_isa_check PRIVATE tiger_core)
    if(TIGER_PORTABLE)
        add_executable(tiger_portable_smoke tests/native/portable_smoke.cpp)
        target_link_libraries(tiger_portable_smoke PRIVATE tiger_core)
        if(TIGER_SANITIZE)
            target_link_options(tiger_portable_smoke PRIVATE -no-pie)
        endif()
        add_test(NAME portable.scalar_and_dispatch COMMAND tiger_portable_smoke)
    endif()
    add_executable(tiger_native_tests tests/native/test_core.cpp)
    target_link_libraries(tiger_native_tests PRIVATE tiger_core)
    add_executable(tiger_activation_tests tests/native/test_activation.cpp)
    target_link_libraries(tiger_activation_tests PRIVATE tiger_core)
    add_executable(tiger_gguf_tests tests/native/test_gguf.cpp)
    target_link_libraries(tiger_gguf_tests PRIVATE tiger_core)
    add_executable(tiger_kv_allocator_bench tests/native/benchmark_kv_allocator.cpp)
    target_link_libraries(tiger_kv_allocator_bench PRIVATE tiger_core)
    add_executable(tiger_sampling_tests tests/native/test_sampling.cpp)
    target_link_libraries(tiger_sampling_tests PRIVATE tiger_core)
    add_test(NAME speculative.sampling COMMAND tiger_sampling_tests sampling)
    add_test(NAME speculative.scheduling COMMAND tiger_sampling_tests scheduling)
    foreach(case valid malformed mutations inference attention extended_attention heads transactions matrix_batches speculative_faults arena paged_random paged_faults prefix_environment)
        add_test(NAME gguf.${case} COMMAND tiger_gguf_tests ${case})
        set_tests_properties(gguf.${case} PROPERTIES TIMEOUT 20)
    endforeach()
    if(TIGER_SANITIZE)
        # Avoid randomized PIE layouts colliding with the ASan shadow on Linux.
        target_link_options(tiger_native_tests PRIVATE -no-pie)
        target_link_options(tiger_isa_check PRIVATE -no-pie)
        target_link_options(tiger_gguf_tests PRIVATE -no-pie)
        target_link_options(tiger_sampling_tests PRIVATE -no-pie)
        target_link_options(tiger_activation_tests PRIVATE -no-pie)
    endif()
    foreach(case format gemv validation bounds rmsnorm swiglu placement)
        add_test(NAME native.${case} COMMAND tiger_native_tests ${case})
    endforeach()
    foreach(case rounding vnni invalid)
        add_test(NAME activation.${case} COMMAND tiger_activation_tests ${case})
    endforeach()
endif()
