cmake_minimum_required(VERSION 3.18)
project(layerlab_reference LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_executable(layerlab-reference reference.cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(layerlab-reference PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
endif()
enable_testing()
foreach(test quant graph negative)
  add_test(NAME ${test} COMMAND layerlab-reference ${test})
endforeach()

# Standalone packed reference with CPU-only CTest; GPU is never auto-run.
add_executable(layerlab-packed-test kepler/test_packed.cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(layerlab-packed-test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
elseif(MSVC)
  target_compile_options(layerlab-packed-test PRIVATE /fp:strict)
endif()
add_test(NAME kepler_packed_host COMMAND layerlab-packed-test)

option(LAYERLAB_BUILD_SM37 "Build native Kepler packed reference (compile only)" OFF)
if(LAYERLAB_BUILD_SM37)
  set(CMAKE_CUDA_ARCHITECTURES 37-real)
  enable_language(CUDA)
  if(NOT CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA"
     OR CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 11.0
     OR NOT CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.0)
    message(FATAL_ERROR "This isolated native reference targets NVIDIA CUDA 11.x SM3.7")
  endif()
  add_library(layerlab-kepler STATIC kepler/packed_cuda.cu kepler/packed_strided_cuda.cu)
  set_target_properties(layerlab-kepler PROPERTIES CUDA_ARCHITECTURES "37-real"
    CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
  target_compile_options(layerlab-kepler PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>
    $<$<COMPILE_LANGUAGE:CUDA>:--ftz=false>)
  add_executable(layerlab-kepler-owner-witness kepler/owner_witness.cu)
  target_link_libraries(layerlab-kepler-owner-witness PRIVATE layerlab-kepler)
  set_target_properties(layerlab-kepler-owner-witness PROPERTIES CUDA_ARCHITECTURES "37-real"
    CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
  target_compile_options(layerlab-kepler-owner-witness PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>
    $<$<COMPILE_LANGUAGE:CUDA>:--ftz=false>)
  # Deliberately no add_test() for physical witness.
endif()

# KAT qwen35moe single-sequence recurrent reference; bounded CPU only.
add_executable(layerlab-kat-gdn-test kepler/test_kat_gdn.cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(layerlab-kat-gdn-test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
elseif(MSVC)
  target_compile_options(layerlab-kat-gdn-test PRIVATE /fp:strict)
endif()
add_test(NAME kat_gdn_host COMMAND layerlab-kat-gdn-test)

# Alternative 4-row/CTA shuffle path: CPU contract only, never CUDA auto-run.
add_executable(layerlab-strided-test kepler/test_strided.cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(layerlab-strided-test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
elseif(MSVC)
  target_compile_options(layerlab-strided-test PRIVATE /fp:strict)
endif()
add_test(NAME kepler_strided_host COMMAND layerlab-strided-test)
