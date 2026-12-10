cmake_minimum_required(VERSION 3.18)

# 允许单独编译 p01 目录，也可由根目录 CMakeLists.txt 统一调度
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(p01_silicon_roofline LANGUAGES CXX CUDA)
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CUDA_STANDARD 17)
endif()

add_executable(p01_roofline_bench
    src/bw_copy_kernel.cu
    src/compute_fma_kernel.cu
    src/mixed_roofline_kernel.cu
    src/wmma_tensor_kernel.cu
    src/main.cu
)

target_include_directories(p01_roofline_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
