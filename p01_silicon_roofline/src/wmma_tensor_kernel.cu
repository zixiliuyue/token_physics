#include "roofline_kernels.cuh"

#include <cuda_fp16.h>
#include <mma.h>

using namespace nvcuda;

// 使用 Tensor Core WMMA (16x16x16 FP16 -> FP32) 测量硬件矩阵乘屋顶线峰值。
// 与 CUDA Core FP32 FMA 不同，现代推理 Prefill 阶段的算力上限由 Tensor Core 决定
// （例如 RTX 5060 Ti FP16 Tensor 峰值远高于其 FP32 CUDA Core 算力）。
__global__ void wmma_fp16_bench_kernel(const half* __restrict__ a,
                                       const half* __restrict__ b,
                                       float* __restrict__ c,
                                       int inner_iters) {
    // 每个 Warp 负责计算一个独立的 16x16 输出块并驻留寄存器累加
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int offset = (warp_id & 63) * 256;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> frag_a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> frag_b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_c;

    wmma::load_matrix_sync(frag_a, a + offset, 16);
    wmma::load_matrix_sync(frag_b, b + offset, 16);
    wmma::fill_fragment(frag_c, 0.0f);

    #pragma unroll 4
    for (int i = 0; i < inner_iters; ++i) {
        wmma::mma_sync(frag_c, frag_a, frag_b, frag_c);
    }

    // 仅在最后写回一次全局内存，避免 HBM 写带宽干扰峰值算力测量
    wmma::store_matrix_sync(c + offset, frag_c, 16, wmma::mem_row_major);
}

void launch_wmma_fp16_bench(const void* d_a_half,
                            const void* d_b_half,
                            float* d_c_float,
                            int num_warps,
                            int inner_iters,
                            cudaStream_t stream) {
    constexpr int kWarpsPerBlock = 8;
    constexpr int kThreads = kWarpsPerBlock * 32;
    int blocks = (num_warps + kWarpsPerBlock - 1) / kWarpsPerBlock;
    wmma_fp16_bench_kernel<<<blocks, kThreads, 0, stream>>>(
        reinterpret_cast<const half*>(d_a_half),
        reinterpret_cast<const half*>(d_b_half),
        d_c_float,
        inner_iters);
}
