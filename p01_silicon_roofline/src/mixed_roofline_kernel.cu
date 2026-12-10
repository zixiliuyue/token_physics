#include "roofline_kernels.cuh"

// 可调算术强度（Roofline 扫频）内核：
// 每次读取 16B (float4) 并写回 16B（共 32B 全局内存流量），在寄存器内执行 fma_steps 轮 4x FMA（每轮 8 FLOP）。
// 理论算术强度 I = (8 * fma_steps) / 32 = 0.25 * fma_steps (FLOP/Byte)。
__global__ void mixed_roofline_kernel(const float4* __restrict__ src,
                                      float4* __restrict__ dst,
                                      size_t num_vec4,
                                      int fma_steps) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= num_vec4) return;

    float4 v = src[idx];
    const float mul = 1.00001f;
    const float add = 0.00001f;

    #pragma unroll 4
    for (int s = 0; s < fma_steps; ++s) {
        v.x = fmaf(v.x, mul, add);
        v.y = fmaf(v.y, mul, add);
        v.z = fmaf(v.z, mul, add);
        v.w = fmaf(v.w, mul, add);
    }

    dst[idx] = v;
}

void launch_mixed_roofline(const float4* src, float4* dst, size_t num_vec4, int fma_steps, cudaStream_t stream) {
    constexpr int kThreads = 256;
    int blocks = static_cast<int>((num_vec4 + kThreads - 1) / kThreads);
    mixed_roofline_kernel<<<blocks, kThreads, 0, stream>>>(src, dst, num_vec4, fma_steps);
}
