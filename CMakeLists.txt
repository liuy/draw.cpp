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

# libtorch stays on disk for the tests' ATen reference facility (the A/B legs);
# the production link is gone - only find_package's include dirs for the test
# targets still come from it. TORCH_CUDA_ARCH_LIST stays unset (setting it
# makes the vendored builds fail).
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

# The ATen flash-attention vendor (de-libtorch round 4, BSD-3, see
# third_party/flash-attn/NOTICE): only the three kernel instantiation files the
# segment-by-backend census needs (docs/de-libtorch.md section 9) plus their
# headers, from Dao-AILab/flash-attention at pytorch v2.14.0's own pin
# (14c3779). The compile must reproduce the wheel's SASS exactly, so the flags
# are transcribed from the torch 2.14.0+cu126 build (torch.__config__.show()'s
# CUDA_FLAGS plus CMake's Release defaults -O3 -DNDEBUG, and
# caffe2/CMakeLists.txt:1130-1137's FLASH_NAMESPACE / UNFUSE_FMA / disable
# defines); the verification method (cuobjdump -sass against the wheel's sm_86
# flash cubins, byte-identical instruction streams) is documented in
# AGENTS.md. sm_89 runs the sm_86 cubin (binary compatibility), which is
# exactly what the reference does. The cutlass headers are the pytorch pin
# (v4.6.1, e05f953a) fetched by tools/fetch-cutlass-flash.sh - NOT the v3.7.0
# tree cutlass_gemm.cu uses; the two must never mix.
set(FLASH_ATTN_SRC ${CMAKE_SOURCE_DIR}/third_party/flash-attn/src)
set(FLASH_ATTN_CUTLASS ${CMAKE_SOURCE_DIR}/third_party/cutlass-flash/include)
if(NOT EXISTS "${FLASH_ATTN_CUTLASS}/cutlass/cutlass.h")
  message(FATAL_ERROR
    "third_party/cutlass-flash missing: run tools/fetch-cutlass-flash.sh (the "
    "pytorch v2.14.0 cutlass pin v4.6.1 the flash_attn vendor compiles against).")
endif()
# The exact nvcc build that compiled the reference wheel (CUDA_FLAGS is recorded
# with CUDA_VERSION=12.6; sm_86 SASS is only bit-identical from the same
# compiler build, 12.6.85/compiler.35059454_0).
set(FLASH_NVCC "${CUDAToolkit_NVCC_EXECUTABLE}")
execute_process(COMMAND ${FLASH_NVCC} --version OUTPUT_VARIABLE FLASH_NVCC_VERSION_OUT)
string(REGEX MATCH "release [0-9]+\\.[0-9]+, V[0-9.]+" FLASH_NVCC_VERSION
       "${FLASH_NVCC_VERSION_OUT}")
if(NOT FLASH_NVCC_VERSION MATCHES "release 12\\.6, V12\\.6\\.85")
  message(FATAL_ERROR
    "flash_attn needs nvcc 12.6.85 (the exact build that compiled the reference "
    "torch 2.14.0+cu126 wheel; found: ${FLASH_NVCC_VERSION}). SASS identity - and "
    "with it bit-level identity - holds only for this compiler build.")
endif()
# The kernel headers' only external dependencies are the vendored c10 header
# tree (third_party/c10-alloc/include - the verbatim libtorch 2.14.0 copies)
# and the two ATen philox headers the flash philox_unpack pulls; the libtorch
# include tree is gone from the production build.
set(C10_VENDOR_INCLUDES -I${CMAKE_SOURCE_DIR}/third_party/c10-alloc/include)
set(FLASH_FLAGS
  -O3 -DNDEBUG
  -DLIBCUDACXX_ENABLE_SIMPLIFIED_COMPLEX_OPERATIONS
  -DONNX_NAMESPACE=onnx_torch
  -gencode arch=compute_86,code=sm_86
  -Xcudafe --diag_suppress=cc_clobber_ignored,--diag_suppress=field_without_dll_interface,--diag_suppress=base_class_has_different_dll_interface,--diag_suppress=dll_interface_conflict_none_assumed,--diag_suppress=dll_interface_conflict_dllexport_assumed,--diag_suppress=bad_friend_decl
  --expt-relaxed-constexpr --expt-extended-lambda
  -Wno-deprecated-gpu-targets
  -DCUB_WRAPPED_NAMESPACE=at_cuda_detail
  -DDISABLE_CUSPARSE_DEPRECATED
  -DCUDA_HAS_FP16=1
  -D__CUDA_NO_HALF_OPERATORS__
  -D__CUDA_NO_HALF_CONVERSIONS__
  -D__CUDA_NO_HALF2_OPERATORS__
  -D__CUDA_NO_BFLOAT16_CONVERSIONS__
  -DC10_NODEPRECATED
  -DFLASH_NAMESPACE=pytorch_flash
  -DFLASHATTENTION_DISABLE_ALIBI
  -DFLASHATTENTION_DISABLE_SOFTCAP
  -DUNFUSE_FMA
  -DTORCH_ASSERT_NO_OPERATORS
  -I${FLASH_ATTN_SRC}
  -I${FLASH_ATTN_CUTLASS}
  ${C10_VENDOR_INCLUDES})
set(FLASH_HEADERS
  ${FLASH_ATTN_SRC}/block_info.h
  ${FLASH_ATTN_SRC}/dropout.h
  ${FLASH_ATTN_SRC}/flash.h
  ${FLASH_ATTN_SRC}/flash_fwd_kernel.h
  ${FLASH_ATTN_SRC}/flash_fwd_launch_template.h
  ${FLASH_ATTN_SRC}/hardware_info.h
  ${FLASH_ATTN_SRC}/kernel_traits.h
  ${FLASH_ATTN_SRC}/mask.h
  ${FLASH_ATTN_SRC}/namespace_config.h
  ${FLASH_ATTN_SRC}/philox.cuh
  ${FLASH_ATTN_SRC}/philox_unpack.cuh
  ${FLASH_ATTN_SRC}/rotary.h
  ${FLASH_ATTN_SRC}/softmax.h
  ${FLASH_ATTN_SRC}/static_switch.h
  ${FLASH_ATTN_SRC}/utils.h)
set(FLASH_ATTN_CU
  flash_fwd_hdim128_bf16_causal_sm80.cu
  flash_fwd_hdim128_bf16_sm80.cu
  flash_fwd_hdim96_bf16_sm80.cu)
set(FLASH_OBJS)
foreach(src ${FLASH_ATTN_CU})
  get_filename_component(obj ${src} NAME_WE)
  set(obj ${CMAKE_BINARY_DIR}/flash_attn/${obj}.o)
  add_custom_command(OUTPUT ${obj}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/flash_attn
    COMMAND ${FLASH_NVCC} ${FLASH_FLAGS} -c ${FLASH_ATTN_SRC}/${src} -o ${obj}
    DEPENDS ${FLASH_ATTN_SRC}/${src} ${FLASH_HEADERS}
    VERBATIM)
  list(APPEND FLASH_OBJS ${obj})
endforeach()
set(FLASH_ARCHIVE ${CMAKE_BINARY_DIR}/libflash_attn.a)
add_custom_command(OUTPUT ${FLASH_ARCHIVE}
  COMMAND ar rcs ${FLASH_ARCHIVE} ${FLASH_OBJS}
  DEPENDS ${FLASH_OBJS}
  VERBATIM)
add_custom_target(flash_attn ALL DEPENDS ${FLASH_ARCHIVE})

# The ATen mem-efficient-attention vendor (de-libtorch round 5, pytorch's own
# aten mem_eff_attention subtree, see third_party/mem-eff-attn/NOTICE): the
# three kernel instantiation files the segment-by-backend census
# (docs/de-libtorch.md section 9) reaches on this GPU plus their header
# closure. The kernel .cu files must reproduce the wheel's SASS exactly, so
# they get the torch 2.14.0+cu126 flag set (same archaeology as FLASH_FLAGS,
# minus the four flash-only defines) - mem_eff's per-file define from
# caffe2/CMakeLists.txt:911-912 is TORCH_ASSERT_NO_OPERATORS only
# (USE_MEM_EFF_ATTENTION at 1139-1141 is torch_cuda target-wide and unused by
# this subtree), verified by cuobjdump -sass against the wheel's sm_86
# mem_eff cubins (function lists and full instruction streams byte-identical;
# sm_89 runs the sm_86 cubin like the reference does). The cutlass headers
# are the same pytorch pin v4.6.1 tree flash uses (third_party/cutlass-flash)
# - never the v3.7.0 tree cutlass_gemm.cu uses. Our host transcription
# src/sdpa_memeff_kernels.cu compiles with the same flag set but -std=c++20
# and without TORCH_ASSERT_NO_OPERATORS (it includes torch/torch.h, which
# that define #errors on; the SASS parity requirement only binds the vendored
# kernel objects, and this file emits no device code of its own beyond the
# launch stubs).
set(MEMEFF_ATTN_ROOT ${CMAKE_SOURCE_DIR}/third_party/mem-eff-attn)
set(MEMEFF_CUTLASS ${CMAKE_SOURCE_DIR}/third_party/cutlass-flash/include)
set(MEMEFF_NVCC "${CUDAToolkit_NVCC_EXECUTABLE}")
set(MEMEFF_FLAGS
  -O3 -DNDEBUG
  -DLIBCUDACXX_ENABLE_SIMPLIFIED_COMPLEX_OPERATIONS
  -DONNX_NAMESPACE=onnx_torch
  -gencode arch=compute_86,code=sm_86
  -Xcudafe --diag_suppress=cc_clobber_ignored,--diag_suppress=field_without_dll_interface,--diag_suppress=base_class_has_different_dll_interface,--diag_suppress=dll_interface_conflict_none_assumed,--diag_suppress=dll_interface_conflict_dllexport_assumed,--diag_suppress=bad_friend_decl
  --expt-relaxed-constexpr --expt-extended-lambda
  -Wno-deprecated-gpu-targets
  -DCUB_WRAPPED_NAMESPACE=at_cuda_detail
  -DDISABLE_CUSPARSE_DEPRECATED
  -DCUDA_HAS_FP16=1
  -D__CUDA_NO_HALF_OPERATORS__
  -D__CUDA_NO_HALF_CONVERSIONS__
  -D__CUDA_NO_HALF2_OPERATORS__
  -D__CUDA_NO_BFLOAT16_CONVERSIONS__
  -DC10_NODEPRECATED
  -I${MEMEFF_ATTN_ROOT}
  -I${MEMEFF_CUTLASS}
  ${C10_VENDOR_INCLUDES})
file(GLOB MEMEFF_HEADERS CONFIGURE_DEPENDS
  ${MEMEFF_ATTN_ROOT}/ATen/native/transformers/cuda/mem_eff_attention/*.h
  ${MEMEFF_ATTN_ROOT}/ATen/native/transformers/cuda/mem_eff_attention/*/*.h)
set(MEMEFF_CU
  cutlassF_bf16_aligned.cu
  cutlassF_f16_aligned.cu
  cutlassF_f32_aligned.cu)
set(MEMEFF_KERNEL_DIR ${MEMEFF_ATTN_ROOT}/ATen/native/transformers/cuda/mem_eff_attention/kernels)
set(MEMEFF_OBJS)
foreach(src ${MEMEFF_CU})
  get_filename_component(obj ${src} NAME_WE)
  set(obj ${CMAKE_BINARY_DIR}/mem_eff/${obj}.o)
  add_custom_command(OUTPUT ${obj}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/mem_eff
    COMMAND ${MEMEFF_NVCC} ${MEMEFF_FLAGS} -DTORCH_ASSERT_NO_OPERATORS -c ${MEMEFF_KERNEL_DIR}/${src} -o ${obj}
    DEPENDS ${MEMEFF_KERNEL_DIR}/${src} ${MEMEFF_HEADERS}
    VERBATIM)
  list(APPEND MEMEFF_OBJS ${obj})
endforeach()
set(MEMEFF_HOST_OBJ ${CMAKE_BINARY_DIR}/mem_eff/sdpa_memeff_kernels.o)
add_custom_command(OUTPUT ${MEMEFF_HOST_OBJ}
  COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/mem_eff
  COMMAND ${MEMEFF_NVCC} ${MEMEFF_FLAGS} -std=c++20
          -I${CMAKE_SOURCE_DIR}/src
          -I${CMAKE_SOURCE_DIR}/third_party/c10-alloc/include
          -I${CMAKE_SOURCE_DIR}/third_party/draw-gen
          -c ${CMAKE_SOURCE_DIR}/src/sdpa_memeff_kernels.cu -o ${MEMEFF_HOST_OBJ}
  DEPENDS ${CMAKE_SOURCE_DIR}/src/sdpa_memeff_kernels.cu ${CMAKE_SOURCE_DIR}/src/sdpa_memeff.h ${CMAKE_SOURCE_DIR}/src/sdpa_claims.h ${MEMEFF_HEADERS}
  VERBATIM)
list(APPEND MEMEFF_OBJS ${MEMEFF_HOST_OBJ})
set(MEMEFF_ARCHIVE ${CMAKE_BINARY_DIR}/libmem_eff.a)
add_custom_command(OUTPUT ${MEMEFF_ARCHIVE}
  COMMAND ar rcs ${MEMEFF_ARCHIVE} ${MEMEFF_OBJS}
  DEPENDS ${MEMEFF_OBJS}
  VERBATIM)
add_custom_target(mem_eff ALL DEPENDS ${MEMEFF_ARCHIVE})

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
  src/tensor.cpp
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
# The fat Tensor (src/tensor.h) is the platform-agnostic API surface: draw_base
# carries no ATen/libtorch dependency - the CUDA backend implementation lives in
# draw_ops (src/backend_cuda.cpp) and registers itself through tb().
target_compile_options(draw_base PUBLIC -Wall -Wextra -Wno-unused-parameter)

# The cudnn SDPA direct connection (de-libtorch round 3): cudnn-frontend v1.26.0 is
# vendored (Apache-2.0, pytorch 2.14's own pin, sha 35fd7b0), but cudnn.h itself is
# NVIDIA-licensed and only consumed from the local install, never vendored. The
# reference venv's nvidia-cudnn-cu12 9.10.2 headers are the exact set the torch
# 2.14.0+cu126 wheel was built against (CUDNN_HOME overrides; system paths as the
# no-venv fallback). libcudnn links against the same bundled stub ATen loads
# (the system libcudnn.so.9 the bundled stub re-exports - the reference walk
# and this direct call share one engine library).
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


# L1: the compute layer - fused kernels, the quantized linear stack, the kitchen
# attention/group-norm host sides. Owns the kitchen_sage archive and the CUDA sources.
add_library(draw_ops STATIC
  src/backend_cuda.cpp
  src/quant.cpp
  src/elt.cpp
  src/norm.cpp
  src/conv.cpp
  src/copy_kernels.cu
  src/copy.cpp
  src/upsample.cpp
  src/pool.cpp
  src/reduce.cpp
  src/rng.cpp
  src/create.cpp
  src/kitchen_attn.cpp
  src/kitchen_gn.cpp
  src/lt.cpp
  src/cudnn_sdpa.cpp
  src/sdpa_flash.cpp
  src/sdpa_memeff.cpp
  src/kernels.cu
  src/reduce_kernels.cu
  src/cutlass_gemm.cu
  third_party/c10-alloc/CUDACachingAllocator.cpp
  third_party/c10-alloc/CUDAAllocatorConfig.cpp
  third_party/c10-alloc/CUDAMallocAsyncAllocator.cpp
  third_party/c10-alloc/c10_link_shim.cpp
  third_party/draw-gen/generator.cpp)
add_dependencies(draw_ops kitchen_sage flash_attn mem_eff)
set_target_properties(draw_ops PROPERTIES CUDA_ARCHITECTURES "61;89")
# cutlass_gemm.cu instantiates only the sm80-path int8 kernels sm89 runs; building
# them for sm_61 fails (OpClassTensorOp needs sm_75+) and buys nothing.
set_source_files_properties(src/cutlass_gemm.cu PROPERTIES CUDA_ARCHITECTURES "89")
# cudnn_sdpa.cpp and conv.cpp only: the frontend needs cudnn.h, the other
# sources must not see it.
set_source_files_properties(src/cudnn_sdpa.cpp src/conv.cpp PROPERTIES
  INCLUDE_DIRECTORIES "${CMAKE_SOURCE_DIR}/third_party/cudnn-frontend/include;${CUDNN_INCLUDE_DIR}")
# sdpa_flash.cpp only: the flash host layer sees the vendored flash_attn
# headers (Flash_fwd_params, run_mha_fwd_ declarations) and the pytorch-pinned
# cutlass 4.6.1 tree behind them - neither may leak into the other draw_ops
# sources (cutlass_gemm.cu stays on the v3.7.0 tree). FLASH_NAMESPACE matches
# the .cu objects' (namespace_config.h defaults to `flash` without it, and the
# mangled run_mha_fwd_ instantiation names would not link).
set_source_files_properties(src/sdpa_flash.cpp PROPERTIES
  INCLUDE_DIRECTORIES "${FLASH_ATTN_SRC};${FLASH_ATTN_CUTLASS}"
  COMPILE_DEFINITIONS "FLASH_NAMESPACE=pytorch_flash")
# rng.cpp only: the CPU normal_fill's AVX2 NormalFill16 path (ATen's own
# CPU_CAPABILITY_AVX2 build uses the avx_mathfun polynomial approximations, so
# the bit-exact fill needs the same intrinsics + the vendored header). The
# runtime still guards on __builtin_cpu_supports like ATen's capability dispatch.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  set_source_files_properties(src/rng.cpp PROPERTIES
    INCLUDE_DIRECTORIES "${CMAKE_SOURCE_DIR}/third_party/avx-mathfun"
    COMPILE_DEFINITIONS "CPU_CAPABILITY_AVX2"
    COMPILE_OPTIONS "-mavx2;-mfma")
else()
  set_source_files_properties(src/rng.cpp PROPERTIES
    INCLUDE_DIRECTORIES "${CMAKE_SOURCE_DIR}/third_party/avx-mathfun")
endif()
# The vendored c10 allocator (de-libtorch round 11): the upstream .cpp files
# see the vendored header tree (their includes were rewritten to the flat
# self-closure headers; the flat headers in turn include <c10/...>, resolving
# into third_party/c10-alloc/include on draw_ops' PUBLIC path).
# Compile coupling = the project toolchain (gcc 11.4, C++20); allocator code is
# not a bit-level kernel, so SASS parity does not apply. backend_cuda.cpp keeps
# the flat-dir include (the draw::cudapool header the vendored .cpp files share).
set_source_files_properties(src/backend_cuda.cpp
  PROPERTIES INCLUDE_DIRECTORIES "${CMAKE_SOURCE_DIR}/third_party/c10-alloc")
target_include_directories(draw_ops PUBLIC
  ${CMAKE_SOURCE_DIR}/third_party/cutlass/include
  ${CMAKE_SOURCE_DIR}/third_party/cutlass_extensions
  ${CUDAToolkit_INCLUDE_DIRS}
  ${CMAKE_SOURCE_DIR}/third_party/c10-alloc/include
  ${CMAKE_SOURCE_DIR}/third_party/draw-gen)
# The libtorch link is gone (the closing round): every c10 name resolves to the
# vendored verbatim header tree plus c10_link_shim.cpp's in-tree definitions of
# the out-of-line symbols the pool and the flash/mem_eff kernel objects used to
# pull from libc10.so/libc10_cuda.so. libcudnn comes from the system install
# (the same 9.26 engine libraries the bundled stub re-exports - one engine
# library for the cudnn SDPA direct connection, see AGENTS.md).
find_library(CUDNN_LIBRARY NAMES libcudnn.so.9 cudnn
  HINTS "${CUDNN_INCLUDE_DIR}/../lib" ENV{CUDNN_HOME}
  PATHS /usr/lib/x86_64-linux-gnu /usr/local/cuda/lib64)
if(NOT CUDNN_LIBRARY)
  message(FATAL_ERROR "libcudnn not found for the cudnn SDPA direct connection")
endif()
target_link_libraries(draw_ops PUBLIC draw_base ${KITCHEN_ARCHIVE} ${FLASH_ARCHIVE} ${MEMEFF_ARCHIVE} CUDA::cublas CUDA::cublasLt CUDA::nvrtc
  ${CUDNN_LIBRARY})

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

# L3.5: draw_core - the platform-agnostic pipeline layer (the sampler/scheduler, the
# PNG encoder, the flux3 vertical slice). Its compile units include ONLY tensor.h and
# the family headers whose surfaces moved to the fat Tensor - the audit target below
# rejects any torch/ATen/CUDA/backend/compat include.
add_library(draw_core STATIC
  src/draw_core/sampler.cpp
  src/draw_core/png.cpp
  src/draw_core/pipeline_flux3.cpp)
target_link_libraries(draw_core PUBLIC draw_flux3 draw_models draw_ops draw_base ZLIB::ZLIB)
# Include-surface audit: draw_core is the platform-agnostic API's only consumer face.
# Whitelist: c10/util/Exception.h in pipeline_flux3.cpp is the allocator's OOM error
# contract (the Auto decode leg's catch), not an execution backend - it dies with the
# closing round's own OOM type.
add_custom_target(gate_draw_core ALL
  COMMAND ${CMAKE_SOURCE_DIR}/tools/check_draw_core_includes.sh ${CMAKE_SOURCE_DIR}
  COMMENT "draw_core include-surface audit (no torch/ATen/CUDA/backend includes)")
add_dependencies(draw_core gate_draw_core)
# L4: the pipeline layer - the pipeline family implementations (pipeline.cpp holds the
# shared skeleton: Pipeline class, generate dispatch, encode_png and the other
# family-neutral helpers), the CLI grammar and the HTTP serve side.
add_library(draw_pipe STATIC
  src/pipeline.cpp
  src/pipeline_qwen.cpp
  src/pipeline_flux3.cpp
  src/pipeline_o1.cpp
  src/cli.cpp
  src/serve.cpp)
target_link_libraries(draw_pipe PUBLIC
  draw_core draw_qwen draw_flux3 draw_o1 draw_models draw_ops draw_base ZLIB::ZLIB)

add_executable(draw src/main.cpp)
target_link_libraries(draw PRIVATE draw_pipe)
# Op-level microbench for the fused kernels (round 12); not installed, dev tool.
add_executable(bench_ops tools/bench/bench_ops.cpp)
target_include_directories(bench_ops PRIVATE ${TORCH_INCLUDE_DIRS})
target_link_libraries(bench_ops PRIVATE draw_ops ${TORCH_LIBRARIES})

# Single-directory distribution: $ORIGIN covers the vendored cudnn-adjacent
# libs; there is no libtorch .so to find anymore.
if(NOT WIN32)
  set_target_properties(draw PROPERTIES
    BUILD_RPATH "$ORIGIN;$ORIGIN/lib"
    INSTALL_RPATH "$ORIGIN;$ORIGIN/lib")
endif()

enable_testing()
file(GLOB DRAW_TEST_SRC CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/tests/test_*.cpp)
# Per-suite link closure: the layers each test's own object files reference. Static
# archives are lazy, so the extra transitives cost link time only, never content.
# Unlisted tests take draw_pipe (the full chain through Pipeline).
set(TEST_LINKS_test_cli draw_pipe)
set(TEST_LINKS_test_dit draw_qwen)
set(TEST_LINKS_test_dit_mask draw_qwen)
set(TEST_LINKS_test_env draw_ops)
set(TEST_LINKS_test_tensor draw_ops)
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
set(TEST_LINKS_test_safetensors draw_ops)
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
  # Tests keep the libtorch link (the A/B reference facility): the ATen-typed
  # fixtures and the at:: comparisons live only on this side of the boundary.
  # The torch libs come LAST - the ld order that resolves the vendored shim's
  # c10 symbols against the .so's own exports.
  target_include_directories(${test_name} PRIVATE ${TORCH_INCLUDE_DIRS})
  if(DEFINED TEST_LINKS_${test_name})
    target_link_libraries(${test_name} PRIVATE ${TEST_LINKS_${test_name}})
  else()
    target_link_libraries(${test_name} PRIVATE draw_pipe)
  endif()
  target_link_libraries(${test_name} PRIVATE ${TORCH_LIBRARIES})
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
