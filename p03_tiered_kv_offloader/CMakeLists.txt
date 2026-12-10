cmake_minimum_required(VERSION 3.18)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(p03_tiered_kv_offloader LANGUAGES CXX CUDA)
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CUDA_STANDARD 17)
endif()

# 编译为 C ABI 共享库供 Python ctypes 调用，同时产出独立可运行的双流 DMA 基准
add_library(tp_p03_dma SHARED cuda/async_dma_kv.cu)
set_target_properties(tp_p03_dma PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_executable(p03_async_dma_bench cuda/async_dma_kv.cu)
target_compile_definitions(p03_async_dma_bench PRIVATE TP_BUILD_MAIN=1)
