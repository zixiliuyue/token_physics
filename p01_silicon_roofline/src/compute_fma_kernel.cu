#include "roofline_kernels.cuh"

// 纯高算术强度 FMA 压测内核：
// 全部累加在寄存器中完成，只在循环结束写回一次全局内存，用于探测 CUDA Core FP32 峰值算力上限。
__global__ void compute_fma_kernel(float* __restrict__ out, size_t n, int inner_iters) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // 展开 4 条独立累加链以隐藏 FMA 指令流水线延迟（ILP 指令级并行）
    float a0 = 1.0001f + static_cast<float>(idx & 7);
    float a1 = 1.0002f;
    float a2 = 1.0003f;
    float a3 = 1.0004f;
    const float mul = 0.99999f;
    const float add = 0.00001f;

    for (int i = 0; i < inner_iters; ++i) {
        a0 = fmaf(a0, mul, add);
        a1 = fmaf(a1, mul, add);
        a2 = fmaf(a2, mul, add);
        a3 = fmaf(a3, mul, add);
    }

    // 防止编译器死代码消除，保留计算结果写回
    out[idx] = a0 + a1 + a2 + a3;
}

void launch_compute_fma(float* out, size_t n, int inner_iters, cudaStream_t stream) {
    constexpr int kThreads = 256;
    int blocks = static_cast<int>((n + kThreads - 1) / kThreads);
    compute_fma_kernel<<<blocks, kThreads, 0, stream>>>(out, n, inner_iters);
}
