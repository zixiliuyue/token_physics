#include "roofline_kernels.cuh"

#include <cuda_fp16.h>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

// 测量给定内核lambda在预热后的平均执行毫秒数
template <typename Fn>
float benchmark_ms(Fn&& fn, cudaStream_t stream, int warmup = 3, int iters = 10) {
    for (int i = 0; i < warmup; ++i) fn();
    TP_CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaEvent_t start, stop;
    TP_CUDA_CHECK(cudaEventCreate(&start));
    TP_CUDA_CHECK(cudaEventCreate(&stop));
    TP_CUDA_CHECK(cudaEventRecord(start, stream));
    for (int i = 0; i < iters; ++i) fn();
    TP_CUDA_CHECK(cudaEventRecord(stop, stream));
    TP_CUDA_CHECK(cudaEventSynchronize(stop));

    float total_ms = 0.0f;
    TP_CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
    TP_CUDA_CHECK(cudaEventDestroy(start));
    TP_CUDA_CHECK(cudaEventDestroy(stop));
    return total_ms / static_cast<float>(iters);
}

}  // namespace

int main(int argc, char** argv) {
    const char* csv_path = nullptr;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--csv") == 0) {
            csv_path = argv[i + 1];
        }
    }
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        std::fprintf(stderr, "未检测到可用 CUDA GPU 设备，跳过运行。\n");
        return 1;
    }

    cudaDeviceProp prop{};
    TP_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== TokenPhysics Stage 1: Roofline 硅片基准 ===\n");
    std::printf("GPU: %s (SM %d.%d, SM数=%d, 显存=%.2f GB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));

    // 分配 64M 个 float (256 MB) 足以打满 L2 Cache 后测出真实显存带宽，且 16GB 5060Ti 毫无压力
    constexpr size_t kNumFloat = 64ULL * 1024ULL * 1024ULL;
    constexpr size_t kNumVec4 = kNumFloat / 4;
    constexpr size_t kBytes = kNumFloat * sizeof(float);

    float4* d_src = nullptr;
    float4* d_dst = nullptr;
    TP_CUDA_CHECK(cudaMalloc(&d_src, kBytes));
    TP_CUDA_CHECK(cudaMalloc(&d_dst, kBytes));
    TP_CUDA_CHECK(cudaMemset(d_src, 1, kBytes));

    cudaStream_t stream = nullptr;
    TP_CUDA_CHECK(cudaStreamCreate(&stream));

    // 1. 显存拷贝带宽测试（读 256MB + 写 256MB = 512MB）
    float bw_ms = benchmark_ms([&]() { launch_bw_copy(d_src, d_dst, kNumVec4, stream); }, stream);
    double gbps = (2.0 * static_cast<double>(kBytes)) / (bw_ms * 1e-3) / 1e9;
    std::printf("[BW Copy] 耗时=%.3f ms, 实测显存带宽=%.2f GB/s\n", bw_ms, gbps);

    // 2. 纯 FMA 峰值算力测试
    constexpr size_t kComputeElems = 1024ULL * 1024ULL;
    constexpr int kInnerIters = 4096;
    float fma_ms = benchmark_ms([&]() {
        launch_compute_fma(reinterpret_cast<float*>(d_dst), kComputeElems, kInnerIters, stream);
    }, stream);
    // 每线程每次迭代 4 条链 * 2 FLOP (fmaf) = 8 FLOP
    double total_flops = static_cast<double>(kComputeElems) * kInnerIters * 8.0;
    double fp32_tflops = total_flops / (fma_ms * 1e-3) / 1e12;
    std::printf("[Compute FMA] 耗时=%.3f ms, 实测 FP32 算力=%.2f TFLOP/s\n", fma_ms, fp32_tflops);

    // 2.5 Tensor Core WMMA FP16 峰值压测（16x16x16 单次 MMA 执行 2*16*16*16 = 8192 FLOP）
    constexpr int kWmmaWarps = 8192;
    constexpr int kWmmaIters = 1024;
    constexpr size_t kWmmaElems = 64ULL * 256ULL;
    half* d_wmma_a = nullptr;
    half* d_wmma_b = nullptr;
    TP_CUDA_CHECK(cudaMalloc(&d_wmma_a, kWmmaElems * sizeof(half)));
    TP_CUDA_CHECK(cudaMalloc(&d_wmma_b, kWmmaElems * sizeof(half)));
    TP_CUDA_CHECK(cudaMemset(d_wmma_a, 0x3c, kWmmaElems * sizeof(half)));  // ~1.0 in FP16
    TP_CUDA_CHECK(cudaMemset(d_wmma_b, 0x3c, kWmmaElems * sizeof(half)));
    float wmma_ms = benchmark_ms([&]() {
        launch_wmma_fp16_bench(d_wmma_a, d_wmma_b, reinterpret_cast<float*>(d_dst), kWmmaWarps, kWmmaIters, stream);
    }, stream);
    double wmma_flops = static_cast<double>(kWmmaWarps) * kWmmaIters * 8192.0;
    double fp16_tensor_tflops = wmma_flops / (wmma_ms * 1e-3) / 1e12;
    std::printf("[Tensor WMMA FP16] 耗时=%.3f ms, 实测 FP16 Tensor 算力=%.2f TFLOP/s\n", wmma_ms, fp16_tensor_tflops);
    TP_CUDA_CHECK(cudaFree(d_wmma_a));
    TP_CUDA_CHECK(cudaFree(d_wmma_b));

    // 3. 屋顶线算术强度扫频（输出 CSV 行并可选落盘，便于 plot_roofline.py 一键绘图）
    FILE* csv_fp = csv_path ? std::fopen(csv_path, "w") : nullptr;
    if (csv_fp) {
        std::fprintf(csv_fp, "kernel_label,arithmetic_intensity_flop_per_byte,achieved_tflops,elapsed_ms\n");
    }
    std::printf("\nkernel_label,arithmetic_intensity_flop_per_byte,achieved_tflops,elapsed_ms\n");
    const std::vector<int> sweep_steps = {1, 4, 16, 64, 256, 1024};
    for (int steps : sweep_steps) {
        float ms = benchmark_ms([&]() {
            launch_mixed_roofline(d_src, d_dst, kNumVec4, steps, stream);
        }, stream);
        double bytes_moved = 2.0 * static_cast<double>(kBytes);
        double flops = static_cast<double>(kNumVec4) * steps * 8.0;
        double ai = flops / bytes_moved;
        double tflops = flops / (ms * 1e-3) / 1e12;
        std::printf("sweep_steps_%d,%.2f,%.4f,%.3f\n", steps, ai, tflops, ms);
        if (csv_fp) {
            std::fprintf(csv_fp, "sweep_steps_%d,%.4f,%.6f,%.4f\n", steps, ai, tflops, ms);
        }
    }
    if (csv_fp) {
        std::fclose(csv_fp);
        std::printf("[OK] 已写入扫频 CSV: %s\n", csv_path);
    }

    TP_CUDA_CHECK(cudaStreamDestroy(stream));
    TP_CUDA_CHECK(cudaFree(d_src));
    TP_CUDA_CHECK(cudaFree(d_dst));
    return 0;
}
