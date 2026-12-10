#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>

// GPU 位掩码 Logits 屏蔽内核（每条记录对应批内 1 个请求 × 1 个词表槽位）：
// 为什么不用把 logits 传回 CPU 过滤：
// 现代模型词表高达 128K~152K，Batch=32 时单步 logits 就有 ~20MB；
// 将其转为紧凑 uint32 位掩码仅需 600KB H2D 传输，再由 GPU 并行把非法位原地置 -inf。
__global__ void apply_bitmask_logits_kernel(float* __restrict__ logits,
                                            const uint32_t* __restrict__ bitmask,
                                            int batch_size,
                                            int vocab_size,
                                            int bitmask_stride) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = batch_size * vocab_size;
    if (tid >= total) return;

    const int b = tid / vocab_size;
    const int v = tid % vocab_size;
    const int word_idx = v >> 5;   // v / 32
    const int bit_idx = v & 31;    // v % 32
    const uint32_t word = bitmask[b * bitmask_stride + word_idx];
    if (((word >> bit_idx) & 1u) == 0u) {
        logits[tid] = -INFINITY;
    }
}

extern "C" {

void tp_apply_bitmask_host_ref(float* logits,
                               const uint32_t* bitmask,
                               int batch_size,
                               int vocab_size,
                               int bitmask_stride) {
    for (int b = 0; b < batch_size; ++b) {
        for (int v = 0; v < vocab_size; ++v) {
            uint32_t word = bitmask[b * bitmask_stride + (v >> 5)];
            if (((word >> (v & 31)) & 1u) == 0u) {
                logits[b * vocab_size + v] = -INFINITY;
            }
        }
    }
}

int tp_run_bitmask_logits_bench(int batch_size, int vocab_size, double* out_ms) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return -1;

    int stride = (vocab_size + 31) / 32;
    size_t logits_bytes = static_cast<size_t>(batch_size) * vocab_size * sizeof(float);
    size_t mask_bytes = static_cast<size_t>(batch_size) * stride * sizeof(uint32_t);

    float* d_logits = nullptr;
    uint32_t* d_mask = nullptr;
    cudaMalloc(&d_logits, logits_bytes);
    cudaMalloc(&d_mask, mask_bytes);
    cudaMemset(d_logits, 0, logits_bytes);
    cudaMemset(d_mask, 0xAA, mask_bytes);  // 隔位屏蔽

    int total = batch_size * vocab_size;
    constexpr int kThreads = 256;
    int blocks = (total + kThreads - 1) / kThreads;

    apply_bitmask_logits_kernel<<<blocks, kThreads>>>(d_logits, d_mask, batch_size, vocab_size, stride);
    cudaDeviceSynchronize();

    cudaEvent_t s, e;
    cudaEventCreate(&s);
    cudaEventCreate(&e);
    constexpr int kIters = 50;
    cudaEventRecord(s);
    for (int i = 0; i < kIters; ++i) {
        apply_bitmask_logits_kernel<<<blocks, kThreads>>>(d_logits, d_mask, batch_size, vocab_size, stride);
    }
    cudaEventRecord(e);
    cudaEventSynchronize(e);

    float total_ms = 0.0f;
    cudaEventElapsedTime(&total_ms, s, e);
    if (out_ms) *out_ms = total_ms / kIters;

    cudaEventDestroy(s);
    cudaEventDestroy(e);
    cudaFree(d_logits);
    cudaFree(d_mask);
    return 0;
}

}  // extern "C"

#ifdef TP_BUILD_MAIN
int main() {
    // 典型 Qwen2.5-7B 词表 152064 × Batch=16 约束掩码施加耗时
    double avg_ms = 0.0;
    int rc = tp_run_bitmask_logits_bench(16, 152064, &avg_ms);
    if (rc != 0) {
        std::fprintf(stderr, "[p05_bitmask_bench] 未检测到可用 GPU 设备 (rc=%d)\n", rc);
        return 1;
    }
    std::printf("=== Stage 5: GPU 位掩码 Logits 屏蔽基准 (Batch=16, Vocab=152064) ===\n");
    std::printf("单步 GPU 掩码施加平均耗时: %.4f ms\n", avg_ms);
    return 0;
}
#endif
