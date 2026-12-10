cmake_minimum_required(VERSION 3.18)

project(TokenPhysics
    VERSION 0.1.0
    DESCRIPTION "TokenPhysics: 从硅片物理到每 Token 单位经济学的 12 阶段推理工程系统"
    LANGUAGES CXX C
)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 检测 CUDA 编译器并自适应 RTX 5060 Ti (Blackwell sm_120) 与旧版 CUDA 工具链
include(CheckLanguage)
check_language(CUDA)

if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)

    # CUDA 12.8+ / 13.x 原生支持 RTX 5060 Ti (sm_120)；CUDA 12.0~12.7 生成到 sm_90 并依赖 PTX JIT 兼容
    if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.8")
        set(CMAKE_CUDA_ARCHITECTURES 80 86 89 90 120)
        message(STATUS "[TokenPhysics] CUDA ${CMAKE_CUDA_COMPILER_VERSION}: 启用 Blackwell RTX 5060 Ti (sm_120) 原生目标")
    elseif(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.0")
        set(CMAKE_CUDA_ARCHITECTURES 75 80 86 89 90)
        message(STATUS "[TokenPhysics] CUDA ${CMAKE_CUDA_COMPILER_VERSION}: 目标 sm_75~sm_90（5060 Ti 将通过 PTX JIT 运行）")
    else()
        set(CMAKE_CUDA_ARCHITECTURES 75 80 86)
        message(STATUS "[TokenPhysics] CUDA ${CMAKE_CUDA_COMPILER_VERSION}: 目标 sm_75~sm_86")
    endif()

    if(WIN32)
        set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler=/utf-8")
    else()
        set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 --use_fast_math")
    endif()

    add_subdirectory(p01_silicon_roofline)
    add_subdirectory(p03_tiered_kv_offloader)
    add_subdirectory(p04_fp4_quant_pipeline)
    add_subdirectory(p05_constrained_decoder)
    add_subdirectory(p07_triton_kernel_opt)
else()
    message(WARNING "[TokenPhysics] 未检测到 nvcc，跳过原生 CUDA C++ 目标构建。")
endif()
