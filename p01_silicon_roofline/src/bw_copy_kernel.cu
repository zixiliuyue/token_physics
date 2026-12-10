#include "roofline_kernels.cuh"

// 使用 float4 (128-bit) 向量化指令而非单 float (32-bit)：
// 单次内存事务合并读取 16 字节，减少指令发射次数并打满 GDDR7/HBM 内存控制器带宽。
__global__ void bw_copy_vec4_kernel(const float4* __restrict__ src,
                                    float4* __restrict__ dst,
                                    size_t num_vec4) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < num_vec4; i += stride) {
        dst[i] = src[i];
    }
}

void launch_bw_copy(const float4* src, float4* dst, size_t num_vec4, cudaStream_t stream) {
    constexpr int kThreads = 256;
    int blocks = static_cast<int>((num_vec4 + kThreads - 1) / kThreads);
    if (blocks > 4096) blocks = 4096;
    bw_copy_vec4_kernel<<<blocks, kThreads, 0, stream>>>(src, dst, num_vec4);
}
