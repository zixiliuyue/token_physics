cmake_minimum_required(VERSION 3.18)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(p05_constrained_decoder LANGUAGES CXX CUDA)
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CUDA_STANDARD 17)
endif()

add_library(tp_p05_bitmask SHARED cuda/bitmask_logits.cu)
set_target_properties(tp_p05_bitmask PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_executable(p05_bitmask_bench cuda/bitmask_logits.cu)
target_compile_definitions(p05_bitmask_bench PRIVATE TP_BUILD_MAIN=1)
