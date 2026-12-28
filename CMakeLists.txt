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

# Layered static libraries, L0..L4 with strictly downward dependencies (each layer links
# only lower layers; no cycles). The layer split replaces the single draw_core so each
# test binary links its own closure: a static archive contributes only the objects the
# test actually references, so a test's content IS the source closure the linker
# computed - exactly what tools/verdict.py hashes for the per-suite verdict cache. With
# the monolith every src change relinked and reran all 24 suites; here an ops-only
# change leaves the DiT/VAE/TE binaries byte-identical and their verdicts hit.
# Sources are listed explicitly (no glob): a new file must be consciously assigned to
# the layer whose dependency contract it satisfies.

# L0: CPU-facing base - PNG pixels, the tokenizer stack (unicode/utf8), the safetensors
# mmap, the version string.
add_library(draw_base STATIC
  src/image.cpp
  src/tokenizer.cpp
  src/unicode.cpp
  src/utf8.cpp
  src/safetensors.cpp
  src/version.cpp)
target_include_directories(draw_base PUBLIC
  ${CMAKE_SOURCE_DIR}/src
  ${CMAKE_SOURCE_DIR}/third_party/cpp-httplib
  ${CMAKE_SOURCE_DIR}/third_party
  ${CMAKE_SOURCE_DIR}/third_party/stb)
target_link_libraries(draw_base PUBLIC ${TORCH_LIBRARIES})
target_compile_options(draw_base PUBLIC -Wall -Wextra -Wno-unused-parameter)

# The cudnn SDPA direct connection (de-libtorch round 3): cudnn-frontend v1.26.0 is
# vendored (Apache-2.0, pytorch 2.14's own pin, sha 35fd7b0), but cudnn.h itself is
# NVIDIA-licensed and only consumed from the local install, never vendored. The
# reference venv's nvidia-cudnn-cu12 9.10.2 headers are the exact set the torch
# 2.14.0+cu126 wheel was built against (CUDNN_HOME overrides; system paths as the
# no-venv fallback). libcudnn links against the same bundled stub ATen loads
# (third_party/libtorch/lib/libcudnn.so.9 - its sub-libraries resolve from the system,
# so the reference walk and this direct call share one engine library).
find_path(CUDNN_INCLUDE_DIR cudnn.h
  HINTS ENV{CUDNN_HOME}
  PATHS
    $ENV{HOME}/apps/ComfyUI/venv214/lib/python3.10/site-packages/nvidia/cudnn/include
    /usr/include
    /usr/local/cuda/include)
if(NOT CUDNN_INCLUDE_DIR)
  message(FATAL_ERROR
    "cudnn.h not found: the cudnn SDPA direct connection needs the cuDNN SDK headers "
    "(the reference venv ships them under nvidia/cudnn/include, or set CUDNN_HOME).")
endif()
if(NOT EXISTS "${CMAKE_SOURCE_DIR}/third_party/libtorch/lib/libcudnn.so.9")
  message(FATAL_ERROR "third_party/libtorch/lib/libcudnn.so.9 missing: run tools/fetch-libtorch.sh")
endif()

# L1: the compute layer - fused kernels, the quantized linear stack, the kitchen
# attention/group-norm host sides. Owns the kitchen_sage archive and the CUDA sources.
add_library(draw_ops STATIC
  src/ops.cpp
  src/quant.cpp
  src/kitchen_attn.cpp
  src/kitchen_gn.cpp
  src/lt.cpp
  src/cudnn_sdpa.cpp
  src/kernels.cu
  src/cutlass_gemm.cu)
add_dependencies(draw_ops kitchen_sage)
set_target_properties(draw_ops PROPERTIES CUDA_ARCHITECTURES "61;89")
# cutlass_gemm.cu instantiates only the sm80-path int8 kernels sm89 runs; building
# them for sm_61 fails (OpClassTensorOp needs sm_75+) and buys nothing.
set_source_files_properties(src/cutlass_gemm.cu PROPERTIES CUDA_ARCHITECTURES "89")
# cudnn_sdpa.cpp only: the frontend needs cudnn.h, the other sources must not see it.
set_source_files_properties(src/cudnn_sdpa.cpp PROPERTIES
  INCLUDE_DIRECTORIES "${CMAKE_SOURCE_DIR}/third_party/cudnn-frontend/include;${CUDNN_INCLUDE_DIR}")
target_include_directories(draw_ops PUBLIC
  ${CMAKE_SOURCE_DIR}/third_party/cutlass/include
  ${CMAKE_SOURCE_DIR}/third_party/cutlass_extensions
  ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(draw_ops PUBLIC draw_base ${KITCHEN_ARCHIVE} CUDA::cublas CUDA::cublasLt
  ${CMAKE_SOURCE_DIR}/third_party/libtorch/lib/libcudnn.so.9)

# L2: shared model towers - the Qwen3-VL TE (qwen + flux3 families) and the vision
# tower (qwen i2i + the O1 ref path), plus the prompt-template/tokenization glue both
# the pipelines and the family tests build on.
add_library(draw_models STATIC
  src/te.cpp
  src/vision.cpp
  src/text_encode.cpp)
target_link_libraries(draw_models PUBLIC draw_ops)

# L3: one library per model family. draw_qwen: the Qwen-Image-2.1 DiT + VAE + latent
# format; draw_flux3: the Klein DiT + the FLUX.2 VAE; draw_o1: the LM-as-DiT (needs
# the shared TE/vision towers, hence draw_models).
add_library(draw_qwen STATIC
  src/qwen_dit.cpp
  src/qwen_vae.cpp
  src/qwen_latent.cpp)
target_link_libraries(draw_qwen PUBLIC draw_ops)

add_library(draw_flux3 STATIC
  src/flux3_dit.cpp
  src/flux2_vae.cpp)
target_link_libraries(draw_flux3 PUBLIC draw_ops)

add_library(draw_o1 STATIC
  src/o1_dit.cpp)
target_link_libraries(draw_o1 PUBLIC draw_models draw_ops)

# L4: the pipeline layer - sampler, the pipeline family implementations (pipeline.cpp
# holds the shared skeleton: Pipeline class, generate dispatch, encode_png and the
# other family-neutral helpers), the CLI grammar and the HTTP serve side.
add_library(draw_pipe STATIC
  src/sampler.cpp
  src/pipeline.cpp
  src/pipeline_qwen.cpp
  src/pipeline_flux3.cpp
  src/pipeline_o1.cpp
  src/cli.cpp
  src/serve.cpp)
target_link_libraries(draw_pipe PUBLIC
  draw_qwen draw_flux3 draw_o1 draw_models draw_ops draw_base ZLIB::ZLIB)

add_executable(draw src/main.cpp)
target_link_libraries(draw PRIVATE draw_pipe)
# Op-level microbench for the fused kernels (round 12); not installed, dev tool.
add_executable(bench_ops tools/bench/bench_ops.cpp)
target_link_libraries(bench_ops PRIVATE draw_ops)

# Single-directory distribution: the binaries find libtorch's .so next to them or
# in the vendored tree, without LD_LIBRARY_PATH in the user's shell.
if(NOT WIN32)
  set_target_properties(draw PROPERTIES
    BUILD_RPATH "${TORCH_LIBRARY_DIR};$ORIGIN;$ORIGIN/lib"
    INSTALL_RPATH "$ORIGIN;$ORIGIN/lib;$ORIGIN/../third_party/libtorch/lib")
endif()

enable_testing()
file(GLOB DRAW_TEST_SRC CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/tests/test_*.cpp)
# Per-suite link closure: the layers each test's own object files reference. Static
# archives are lazy, so the extra transitives cost link time only, never content.
# Unlisted tests take draw_pipe (the full chain through Pipeline).
set(TEST_LINKS_test_cli draw_pipe)
set(TEST_LINKS_test_dit draw_qwen)
set(TEST_LINKS_test_dit_mask draw_qwen)
set(TEST_LINKS_test_env draw_base)
set(TEST_LINKS_test_flux2_vae draw_flux3 draw_pipe)
set(TEST_LINKS_test_flux3_dit draw_flux3 draw_pipe)
set(TEST_LINKS_test_flux3_i2i draw_flux3 draw_pipe)
set(TEST_LINKS_test_flux3_pipeline draw_flux3 draw_pipe)
set(TEST_LINKS_test_flux3_te draw_models)
set(TEST_LINKS_test_o1_dit draw_o1 draw_pipe)
set(TEST_LINKS_test_o1_pipeline draw_o1 draw_pipe)
set(TEST_LINKS_test_ops draw_ops)
set(TEST_LINKS_test_pipeline draw_qwen draw_pipe)
set(TEST_LINKS_test_quant draw_ops)
set(TEST_LINKS_test_ref_pipeline draw_qwen draw_pipe)
set(TEST_LINKS_test_safetensors draw_base)
set(TEST_LINKS_test_sampler draw_qwen draw_pipe)
set(TEST_LINKS_test_serve draw_pipe)
set(TEST_LINKS_test_te draw_models)
set(TEST_LINKS_test_te_img2img draw_models)
set(TEST_LINKS_test_tokenizer draw_models)
set(TEST_LINKS_test_vae draw_qwen draw_pipe)
set(TEST_LINKS_test_vae_encode draw_qwen)
set(TEST_LINKS_test_vision draw_models)
# Suites that never leave the CPU run in parallel with the GPU queue; everything that
# touches CUDA declares the gpu resource so ctest serializes them (one GPU, and the
# bit-level anchors are pinned to it - the second card is sm_61 and cannot run them).
set(DRAW_CPU_TESTS test_cli test_tokenizer test_safetensors test_dit_mask)
foreach(test_src ${DRAW_TEST_SRC})
  get_filename_component(test_name ${test_src} NAME_WE)
  add_executable(${test_name} ${test_src})
  if(DEFINED TEST_LINKS_${test_name})
    target_link_libraries(${test_name} PRIVATE ${TEST_LINKS_${test_name}})
  else()
    target_link_libraries(${test_name} PRIVATE draw_pipe)
  endif()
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
