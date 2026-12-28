cmake_minimum_required(VERSION 3.24)
project(draw LANGUAGES CXX)

# kernels.cu holds the fused sampler kernels; no TORCH_CUDA_ARCH_LIST (see below), the
# explicit list covers both local GPUs.
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
  enable_language(CUDA)
endif()

# libtorch 2.14 headers require C++20 (torch/all.h #errors under C++17); the plan said C++17, measured here.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# libtorch ships prebuilt cubins for sm_50..sm_90; TORCH_CUDA_ARCH_LIST must stay unset
# (setting it makes ATen's device build fail). kernels.cu is built separately with the
# explicit CUDA_ARCHITECTURES list above.
find_package(Torch REQUIRED PATHS ${CMAKE_SOURCE_DIR}/third_party/libtorch NO_DEFAULT_PATH)

# quant.cpp talks to cuBLASLt directly for the int8 GEMM (see int8_gemm_lt).
find_package(CUDAToolkit REQUIRED)

# pipeline.cpp's PNG encoder must byte-match PIL's, i.e. the same libz deflate.
find_package(ZLIB REQUIRED)

file(GLOB DRAW_CORE_SRC CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/src/*.cpp)
file(GLOB DRAW_CORE_CUDA CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/src/*.cu)
list(REMOVE_ITEM DRAW_CORE_SRC ${CMAKE_SOURCE_DIR}/src/main.cpp)

# The comfy_kitchen SAGE INT8 attention (third_party/comfy-kitchen, Apache-2.0): FLUX.3
# Klein's checkpoint dispatches most blocks through it, and its int8 quantization is
# numerically unlike any fp32 SDPA, so the bit-level gate needs this exact kernel family.
# Upstream requires CUDA >= 12.8 (float_utils.cuh gates its vectorized loads on it), so
# these objects compile with the dedicated toolkit under ~/apps/cuda-12.8, out of band of
# the 12.6 nvcc that builds kernels.cu - the two toolkits must never mix. Upstream flags
# (cuda/CMakeLists.txt:81-109) including --use_fast_math, which must not leak into our
# own kernels either.
set(KITCHEN_DIR ${CMAKE_SOURCE_DIR}/third_party/comfy-kitchen/comfy_kitchen/backends/cuda)
file(GLOB KITCHEN_SAGE_SRC CONFIGURE_DEPENDS ${KITCHEN_DIR}/sage_attention/*.cu)
# turing_dense.cu reaches into the shared cublas int8 gemm helper.
list(APPEND KITCHEN_SAGE_SRC ${KITCHEN_DIR}/ops/cublas_gemm_int8.cu)
set(KITCHEN_NVCC "$ENV{HOME}/apps/cuda-12.8/bin/nvcc")
if(NOT EXISTS "${KITCHEN_NVCC}")
  message(FATAL_ERROR
    "kitchen_sage needs the CUDA 12.8+ toolkit's nvcc at ~/apps/cuda-12.8/bin/nvcc "
    "(upstream float_utils.cuh gates its vectorized loads on CUDA_VERSION >= 12080, and "
    "this nvcc must not mix with the system 12.6 one that builds kernels.cu). On a new "
    "machine install the CUDA 12.8 toolkit into ~/apps/cuda-12.8 first; the compiled SASS "
    "still runs on the existing driver, no driver upgrade needed.")
endif()
set(KITCHEN_FLAGS
  -O3 --use_fast_math -std=c++17 -arch=sm_89 -include assert.h
  -U__CUDA_NO_HALF_OPERATORS__ -U__CUDA_NO_HALF_CONVERSIONS__
  -U__CUDA_NO_BFLOAT16_OPERATORS__ -U__CUDA_NO_BFLOAT16_CONVERSIONS__
  -U__CUDA_NO_BFLOAT162_OPERATORS__ -U__CUDA_NO_BFLOAT162_CONVERSIONS__
  --expt-relaxed-constexpr --expt-extended-lambda --compress-mode=size --diag-suppress=177
  -I${KITCHEN_DIR})
set(KITCHEN_OBJS)
foreach(src ${KITCHEN_SAGE_SRC})
  get_filename_component(obj ${src} NAME_WE)
  set(obj ${CMAKE_BINARY_DIR}/kitchen_sage/${obj}.o)
  add_custom_command(OUTPUT ${obj}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/kitchen_sage
    COMMAND ${KITCHEN_NVCC} ${KITCHEN_FLAGS} -c ${src} -o ${obj}
    DEPENDS ${src}
    VERBATIM)
  list(APPEND KITCHEN_OBJS ${obj})
endforeach()
set(KITCHEN_ARCHIVE ${CMAKE_BINARY_DIR}/libkitchen_sage.a)
add_custom_command(OUTPUT ${KITCHEN_ARCHIVE}
  COMMAND ar rcs ${KITCHEN_ARCHIVE} ${KITCHEN_OBJS}
  DEPENDS ${KITCHEN_OBJS}
  VERBATIM)
add_custom_target(kitchen_sage ALL DEPENDS ${KITCHEN_ARCHIVE})

add_library(draw_core STATIC ${DRAW_CORE_SRC} ${DRAW_CORE_CUDA})
add_dependencies(draw_core kitchen_sage)
if(DRAW_CORE_CUDA AND CMAKE_CUDA_COMPILER)
  set_target_properties(draw_core PROPERTIES CUDA_ARCHITECTURES "61;89")
endif()
# cutlass_gemm.cu instantiates only the sm80-path int8 kernels sm89 runs; building
# them for sm_61 fails (OpClassTensorOp needs sm_75+) and buys nothing.
if(DRAW_CORE_CUDA AND CMAKE_CUDA_COMPILER)
  foreach(src ${DRAW_CORE_CUDA})
    if(src MATCHES "cutlass_gemm[.]cu$")
      set_source_files_properties(${src} PROPERTIES CUDA_ARCHITECTURES "89")
    endif()
  endforeach()
endif()
target_include_directories(draw_core PUBLIC
  ${CMAKE_SOURCE_DIR}/src
  ${CMAKE_SOURCE_DIR}/third_party/cpp-httplib
  ${CMAKE_SOURCE_DIR}/third_party
  ${CMAKE_SOURCE_DIR}/third_party/stb
  ${CMAKE_SOURCE_DIR}/third_party/cutlass/include
  ${CMAKE_SOURCE_DIR}/third_party/cutlass_extensions)
target_link_libraries(draw_core PUBLIC ${TORCH_LIBRARIES} ZLIB::ZLIB ${KITCHEN_ARCHIVE})
target_include_directories(draw_core PUBLIC ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(draw_core PUBLIC CUDA::cublasLt)
target_compile_options(draw_core PUBLIC -Wall -Wextra -Wno-unused-parameter)


add_executable(draw src/main.cpp)
target_link_libraries(draw PRIVATE draw_core)
# Op-level microbench for the fused kernels (round 12); not installed, dev tool.
add_executable(bench_ops tools/bench/bench_ops.cpp)
target_link_libraries(bench_ops PRIVATE draw_core)

# Single-directory distribution: the binaries find libtorch's .so next to them or
# in the vendored tree, without LD_LIBRARY_PATH in the user's shell.
if(NOT WIN32)
  set_target_properties(draw PROPERTIES
    BUILD_RPATH "${TORCH_LIBRARY_DIR};$ORIGIN;$ORIGIN/lib"
    INSTALL_RPATH "$ORIGIN;$ORIGIN/lib;$ORIGIN/../third_party/libtorch/lib")
endif()

enable_testing()
file(GLOB DRAW_TEST_SRC CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/tests/test_*.cpp)
# Suites that never leave the CPU run in parallel with the GPU queue; everything that
# touches CUDA declares the gpu resource so ctest serializes them (one GPU, and the
# bit-level anchors are pinned to it - the second card is sm_61 and cannot run them).
set(DRAW_CPU_TESTS test_cli test_tokenizer test_safetensors test_dit_mask)
foreach(test_src ${DRAW_TEST_SRC})
  get_filename_component(test_name ${test_src} NAME_WE)
  add_executable(${test_name} ${test_src})
  target_link_libraries(${test_name} PRIVATE draw_core)
  add_test(NAME ${test_name} COMMAND ${test_name})
  set_tests_properties(${test_name} PROPERTIES WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
  # DRAW_FIXTURE_DIR deliberately unset here: the Makefile gates pin it to
  # tests/fixtures, and an exported env still wins for manual runs.
  if(NOT test_name IN_LIST DRAW_CPU_TESTS)
    set_tests_properties(${test_name} PROPERTIES RESOURCE_GROUPS "gpu:1")
  endif()
endforeach()

# e2e tests gate themselves on DRAW_E2E at runtime (cheap skip in the plain suite);
# the label exists so `ctest -L e2e` (make check-e2e) can run them standalone.
foreach(t test_pipeline test_serve test_ref_pipeline test_flux3_pipeline test_flux3_i2i test_o1_pipeline)
  if(TARGET ${t})
    set_tests_properties(${t} PROPERTIES LABELS e2e TIMEOUT 3600)
  endif()
endforeach()

install(TARGETS draw RUNTIME DESTINATION bin)
