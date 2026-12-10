#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

// 模拟推理 Decode 阶段的在卡计算负载，用于验证异步卸载流能否与计算流真正硬件重叠
__global__ void dummy_decode_compute_kernel(float* __restrict__ data, size_t n, int iters) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float v = data[idx];
    for (int i = 0; i < iters; ++i) {
        v = fmaf(v, 0.9999f, 0.0001f);
    }
    data[idx] = v;
}

extern "C" {

// 对比 Pageable 内存 vs Pinned 锁页内存 (cudaHostAlloc) 的 D2H/H2D 异步拷贝带宽，
// 并返回双流重叠（Compute Stream + Offload Stream）相对于串行执行的耗时节省。
// 返回 0 表示成功，非 0 表示无 GPU 或 CUDA 运行时错误。
int tp_run_async_dma_benchmark(size_t kv_bytes,
                               double* out_pageable_gbps,
                               double* out_pinned_gbps,
                               double* out_serial_ms,
                               double* out_overlap_ms) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        return -1;
    }

    // 1. 分配设备侧 KV 缓冲与虚拟计算缓冲
    void* d_kv = nullptr;
    float* d_compute = nullptr;
    constexpr size_t kComputeElems = 4ULL * 1024ULL * 1024ULL;
    if (cudaMalloc(&d_kv, kv_bytes) != cudaSuccess) return -2;
    if (cudaMalloc(&d_compute, kComputeElems * sizeof(float)) != cudaSuccess) {
        cudaFree(d_kv);
        return -2;
    }
    cudaMemset(d_kv, 0x11, kv_bytes);
    cudaMemset(d_compute, 0, kComputeElems * sizeof(float));

    // 2. 分别准备 Pageable (std::vector) 与 Pinned (cudaHostAlloc) 宿主机接收区
    std::vector<unsigned char> h_pageable(kv_bytes, 0);
    void* h_pinned = nullptr;
    if (cudaHostAlloc(&h_pinned, kv_bytes, cudaHostAllocDefault) != cudaSuccess) {
        cudaFree(d_kv);
        cudaFree(d_compute);
        return -3;
    }

    cudaStream_t compute_stream = nullptr;
    cudaStream_t offload_stream = nullptr;
    cudaStreamCreate(&compute_stream);
    cudaStreamCreate(&offload_stream);

    cudaEvent_t ev_start, ev_stop;
    cudaEventCreate(&ev_start);
    cudaEventCreate(&ev_stop);

    // 测量 Pageable D2H（驱动被迫内部多拷贝一次中转缓冲）
    float ms_pageable = 0.0f;
    cudaEventRecord(ev_start, offload_stream);
    cudaMemcpyAsync(h_pageable.data(), d_kv, kv_bytes, cudaMemcpyDeviceToHost, offload_stream);
    cudaEventRecord(ev_stop, offload_stream);
    cudaEventSynchronize(ev_stop);
    cudaEventElapsedTime(&ms_pageable, ev_start, ev_stop);

    // 测量 Pinned D2H（DMA 引擎直接走 PCIe 零中转）
    float ms_pinned = 0.0f;
    cudaEventRecord(ev_start, offload_stream);
    cudaMemcpyAsync(h_pinned, d_kv, kv_bytes, cudaMemcpyDeviceToHost, offload_stream);
    cudaEventRecord(ev_stop, offload_stream);
    cudaEventSynchronize(ev_stop);
    cudaEventElapsedTime(&ms_pinned, ev_start, ev_stop);

    // 测量串行执行：计算完成后再做异步 KV 卸载
    constexpr int kThreads = 256;
    int blocks = static_cast<int>((kComputeElems + kThreads - 1) / kThreads);
    float ms_serial = 0.0f;
    cudaEventRecord(ev_start, compute_stream);
    dummy_decode_compute_kernel<<<blocks, kThreads, 0, compute_stream>>>(d_compute, kComputeElems, 600);
    cudaMemcpyAsync(h_pinned, d_kv, kv_bytes, cudaMemcpyDeviceToHost, compute_stream);
    cudaEventRecord(ev_stop, compute_stream);
    cudaEventSynchronize(ev_stop);
    cudaEventElapsedTime(&ms_serial, ev_start, ev_stop);

    // 测量双流重叠：compute_stream 跑 Decode，offload_stream 并行把冷 KV 块溢出到 Pinned RAM
    cudaEvent_t ev_offload_done;
    cudaEventCreate(&ev_offload_done);
    float ms_overlap = 0.0f;
    cudaEventRecord(ev_start, compute_stream);
    dummy_decode_compute_kernel<<<blocks, kThreads, 0, compute_stream>>>(d_compute, kComputeElems, 600);
    cudaMemcpyAsync(h_pinned, d_kv, kv_bytes, cudaMemcpyDeviceToHost, offload_stream);
    cudaEventRecord(ev_offload_done, offload_stream);
    cudaStreamWaitEvent(compute_stream, ev_offload_done, 0);
    cudaEventRecord(ev_stop, compute_stream);
    cudaEventSynchronize(ev_stop);
    cudaEventElapsedTime(&ms_overlap, ev_start, ev_stop);

    if (out_pageable_gbps) *out_pageable_gbps = (static_cast<double>(kv_bytes) / (ms_pageable * 1e-3)) / 1e9;
    if (out_pinned_gbps) *out_pinned_gbps = (static_cast<double>(kv_bytes) / (ms_pinned * 1e-3)) / 1e9;
    if (out_serial_ms) *out_serial_ms = ms_serial;
    if (out_overlap_ms) *out_overlap_ms = ms_overlap;

    cudaEventDestroy(ev_offload_done);
    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_stop);
    cudaStreamDestroy(compute_stream);
    cudaStreamDestroy(offload_stream);
    cudaFreeHost(h_pinned);
    cudaFree(d_kv);
    cudaFree(d_compute);
    return 0;
}

}  // extern "C"

#ifdef TP_BUILD_MAIN
int main() {
    double pag_gbps = 0, pin_gbps = 0, serial_ms = 0, overlap_ms = 0;
    constexpr size_t kKVBytes = 64ULL * 1024ULL * 1024ULL;  // 64 MB KV 块溢出实测
    int rc = tp_run_async_dma_benchmark(kKVBytes, &pag_gbps, &pin_gbps, &serial_ms, &overlap_ms);
    if (rc != 0) {
        std::fprintf(stderr, "[p03_async_dma_bench] 未检测到可用 GPU 设备 (rc=%d)\n", rc);
        return 1;
    }
    std::printf("=== Stage 3: Pinned DMA 与双流异步卸载基准 (64 MB KV) ===\n");
    std::printf("Pageable D2H: %.2f GB/s | Pinned D2H: %.2f GB/s\n", pag_gbps, pin_gbps);
    std::printf("串行总耗时: %.3f ms | 双流重叠总耗时: %.3f ms (隐藏比例: %.1f%%)\n",
                serial_ms, overlap_ms, (serial_ms - overlap_ms) / serial_ms * 100.0);
    return 0;
}
#endif
