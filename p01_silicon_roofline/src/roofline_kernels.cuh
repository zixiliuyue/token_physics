#pragma once

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

// 统一 CUDA 运行时错误检查宏，防止内核静默失败导致测出错误的 0ms 假高性能
#define TP_CUDA_CHECK(call)                                                     \
    do {                                                                        \
        cudaError_t err__ = (call);                                             \
        if (err__ != cudaSuccess) {                                             \
            std::fprintf(stderr, "[CUDA ERROR] %s:%d -> %s\n", __FILE__,        \
                         __LINE__, cudaGetErrorString(err__));                  \
            std::exit(EXIT_FAILURE);                                            \
        }                                                                       \
    } while (0)

void launch_bw_copy(const float4* src, float4* dst, size_t num_vec4, cudaStream_t stream);
void launch_compute_fma(float* out, size_t n, int inner_iters, cudaStream_t stream);
void launch_mixed_roofline(const float4* src, float4* dst, size_t num_vec4, int fma_steps, cudaStream_t stream);
void launch_wmma_fp16_bench(const void* d_a_half, const void* d_b_half, float* d_c_float, int num_warps, int inner_iters, cudaStream_t stream);
