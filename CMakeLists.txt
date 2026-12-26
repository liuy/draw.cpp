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

file(GLOB DRAW_CORE_SRC CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/src/*.cpp)
file(GLOB DRAW_CORE_CUDA CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/src/*.cu)
list(REMOVE_ITEM DRAW_CORE_SRC
  ${CMAKE_SOURCE_DIR}/src/main.cpp
  ${CMAKE_SOURCE_DIR}/src/server_main.cpp)

add_library(draw_core STATIC ${DRAW_CORE_SRC} ${DRAW_CORE_CUDA})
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
target_link_libraries(draw_core PUBLIC ${TORCH_LIBRARIES})
target_include_directories(draw_core PUBLIC ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(draw_core PUBLIC CUDA::cublasLt)
target_compile_options(draw_core PUBLIC -Wall -Wextra -Wno-unused-parameter)

add_executable(draw src/main.cpp)
target_link_libraries(draw PRIVATE draw_core)

if(EXISTS ${CMAKE_SOURCE_DIR}/src/server_main.cpp)
  add_executable(draw-server src/server_main.cpp src/serve.cpp)
  target_link_libraries(draw-server PRIVATE draw_core)
  set(_draw_server_target draw-server)
else()
  set(_draw_server_target "")
endif()

# Single-directory distribution: the binaries find libtorch's .so next to them or
# in the vendored tree, without LD_LIBRARY_PATH in the user's shell.
if(NOT WIN32)
  set_target_properties(draw ${_draw_server_target} PROPERTIES
    BUILD_RPATH "${TORCH_LIBRARY_DIR};$ORIGIN;$ORIGIN/lib"
    INSTALL_RPATH "$ORIGIN;$ORIGIN/lib;$ORIGIN/../third_party/libtorch/lib")
endif()

enable_testing()
file(GLOB DRAW_TEST_SRC CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/tests/test_*.cpp)
foreach(test_src ${DRAW_TEST_SRC})
  get_filename_component(test_name ${test_src} NAME_WE)
  add_executable(${test_name} ${test_src})
  target_link_libraries(${test_name} PRIVATE draw_core)
  add_test(NAME ${test_name} COMMAND ${test_name})
  set_tests_properties(${test_name} PROPERTIES
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    ENVIRONMENT "DRAW_FIXTURE_DIR=${CMAKE_SOURCE_DIR}/tests/fixtures")
endforeach()

# e2e tests gate themselves on DRAW_E2E at runtime (cheap skip in the plain suite);
# the label exists so `ctest -L e2e` (make check-e2e) can run them standalone.
foreach(t test_pipeline test_serve)
  if(TARGET ${t})
    set_tests_properties(${t} PROPERTIES LABELS e2e TIMEOUT 3600)
  endif()
endforeach()

install(TARGETS draw ${_draw_server_target} RUNTIME DESTINATION bin)
