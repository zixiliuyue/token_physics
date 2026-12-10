cmake_minimum_required(VERSION 3.18)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(p07_triton_kernel_opt LANGUAGES CXX CUDA)
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CUDA_STANDARD 17)
endif()

add_library(tp_p07_rmsnorm SHARED cuda/fused_rmsnorm.cu)
set_target_properties(tp_p07_rmsnorm PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_executable(p07_fused_rmsnorm_bench cuda/fused_rmsnorm.cu)
target_compile_definitions(p07_fused_rmsnorm_bench PRIVATE TP_BUILD_MAIN=1)
