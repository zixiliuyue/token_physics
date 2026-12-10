cmake_minimum_required(VERSION 3.18)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(p04_fp4_quant_pipeline LANGUAGES CXX CUDA)
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CUDA_STANDARD 17)
endif()

add_library(tp_p04_fp4 SHARED cuda/fp4_e2m1_gemv.cu)
set_target_properties(tp_p04_fp4 PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_executable(p04_fp4_gemv_bench cuda/fp4_e2m1_gemv.cu)
target_compile_definitions(p04_fp4_gemv_bench PRIVATE TP_BUILD_MAIN=1)
