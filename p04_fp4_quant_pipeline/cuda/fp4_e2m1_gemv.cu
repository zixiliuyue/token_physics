#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>

namespace {

// E2M1 4-bit 码本查找表（bit 3 为符号位，bits 2..0 对应 8 个非负电平）
__device__ __host__ inline float decode_e2m1_nibble(uint8_t nibble) {
    static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float mag = kLut[nibble & 0x7u];
    return (nibble & 0x8u) ? -mag : mag;
}

// 展开单个 uint32_t（包含 8 个连续 4-bit FP4 权重）并与对应 8 个激活值做点积
__device__ inline float dot_u32_fp4_8x(uint32_t packed_u32,
                                       const float* __restrict__ x_ptr,
                                       float scale) {
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint8_t nib = static_cast<uint8_t>((packed_u32 >> (i * 4)) & 0x0Fu);
        sum += decode_e2m1_nibble(nib) * x_ptr[i];
    }
    return sum * scale;
}

}  // namespace

// 向量化 FP4 位打包反量化 GEMV 内核 (y[N] = W_fp4[N, K] * x[K])：
// 相比单字节读取，当 K % 32 == 0 且地址满足 16B 对齐时使用 uint4 (128-bit) 一次读取 16 字节（32 个 FP4 权重），
// 刚好对齐一个 group_size=32 的缩放组，大幅减少内存指令数并打满 5060 Ti GDDR7 带宽。
__global__ void fp4_e2m1_gemv_vec_kernel(const uint8_t* __restrict__ w_packed,
                                         const float* __restrict__ group_scales,
                                         const float* __restrict__ x,
                                         float* __restrict__ y,
                                         int N,
                                         int K,
                                         int group_size) {
    const int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    const int lane = threadIdx.x & 31;
    if (row >= N) return;

    const int packed_k = K / 2;
    const int num_groups_per_row = K / group_size;
    const uint8_t* row_w = w_packed + static_cast<size_t>(row) * packed_k;
    const float* row_s = group_scales + static_cast<size_t>(row) * num_groups_per_row;

    float acc = 0.0f;
    const bool vec16_ok = (packed_k % 16 == 0) && ((reinterpret_cast<uintptr_t>(row_w) & 15u) == 0u) && (group_size >= 32);

    if (vec16_ok) {
        // 128-bit 向量化路径：每次迭代消化 16 字节 = 32 个 FP4 权重
        const uint4* row_w16 = reinterpret_cast<const uint4*>(row_w);
        const int num_vec16 = packed_k / 16;
        for (int v = lane; v < num_vec16; v += 32) {
            uint4 pkt = row_w16[v];
            int k_base = v * 32;
            float s = row_s[k_base / group_size];
            acc += dot_u32_fp4_8x(pkt.x, x + k_base, s);
            acc += dot_u32_fp4_8x(pkt.y, x + k_base + 8, s);
            acc += dot_u32_fp4_8x(pkt.z, x + k_base + 16, s);
            acc += dot_u32_fp4_8x(pkt.w, x + k_base + 24, s);
        }
    } else {
        for (int p = lane; p < packed_k; p += 32) {
            uint8_t byte_val = row_w[p];
            int k_idx = p * 2;
            float scale = row_s[k_idx / group_size];
            acc += decode_e2m1_nibble(byte_val & 0x0Fu) * scale * x[k_idx];
            acc += decode_e2m1_nibble((byte_val >> 4) & 0x0Fu) * scale * x[k_idx + 1];
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    }
    if (lane == 0) {
        y[row] = acc;
    }
}

// 基线对照：float4/half2 向量化基线较直观，这里保持标准 FP16 GEMV 对照未压缩权重读取耗时
__global__ void fp16_baseline_gemv_kernel(const half* __restrict__ w_fp16,
                                          const float* __restrict__ x,
                                          float* __restrict__ y,
                                          int N,
                                          int K) {
    const int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    const int lane = threadIdx.x & 31;
    if (row >= N) return;

    const half* row_w = w_fp16 + static_cast<size_t>(row) * K;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
        acc += __half2float(row_w[k]) * x[k];
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    }
    if (lane == 0) y[row] = acc;
}

extern "C" {

// 主机端 C ABI：可在无 GPU 环境直接被 Python ctypes 调用核对打包解包数学一致性
void tp_fp4_gemv_host_ref(const uint8_t* w_packed,
                          const float* group_scales,
                          const float* x,
                          float* y,
                          int N,
                          int K,
                          int group_size) {
    int packed_k = K / 2;
    int ng = K / group_size;
    for (int r = 0; r < N; ++r) {
        float acc = 0.0f;
        for (int p = 0; p < packed_k; ++p) {
            uint8_t b = w_packed[r * packed_k + p];
            int k0 = p * 2;
            float s = group_scales[r * ng + (k0 / group_size)];
            acc += decode_e2m1_nibble(b & 0x0Fu) * s * x[k0];
            acc += decode_e2m1_nibble((b >> 4) & 0x0Fu) * s * x[k0 + 1];
        }
        y[r] = acc;
    }
}

// 零拷贝设备指针入口：直接接受 PyTorch CUDA Tensor 的 data_ptr() 在 GPU 显存上执行
int tp_fp4_gemv_cuda_ptr(uintptr_t d_w_packed_ptr,
                         uintptr_t d_scales_ptr,
                         uintptr_t d_x_ptr,
                         uintptr_t d_y_ptr,
                         int N,
                         int K,
                         int group_size,
                         uintptr_t stream_ptr) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return -1;
    constexpr int kWarpsPerBlock = 4;
    constexpr int kThreads = kWarpsPerBlock * 32;
    int blocks = (N + kWarpsPerBlock - 1) / kWarpsPerBlock;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    fp4_e2m1_gemv_vec_kernel<<<blocks, kThreads, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(d_w_packed_ptr),
        reinterpret_cast<const float*>(d_scales_ptr),
        reinterpret_cast<const float*>(d_x_ptr),
        reinterpret_cast<float*>(d_y_ptr),
        N,
        K,
        group_size);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int tp_run_fp4_vs_fp16_gemv_bench(int N,
                                  int K,
                                  int group_size,
                                  double* out_fp16_ms,
                                  double* out_fp4_ms) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return -1;

    uint8_t* d_w4 = nullptr;
    half* d_w16 = nullptr;
    float* d_scales = nullptr;
    float* d_x = nullptr;
    float* d_y = nullptr;

    cudaMalloc(&d_w4, static_cast<size_t>(N) * (K / 2));
    cudaMalloc(&d_w16, static_cast<size_t>(N) * K * sizeof(half));
    cudaMalloc(&d_scales, static_cast<size_t>(N) * (K / group_size) * sizeof(float));
    cudaMalloc(&d_x, K * sizeof(float));
    cudaMalloc(&d_y, N * sizeof(float));

    cudaMemset(d_w4, 0x22, static_cast<size_t>(N) * (K / 2));
    cudaMemset(d_w16, 0x3c, static_cast<size_t>(N) * K * sizeof(half));

    constexpr int kWarpsPerBlock = 4;
    constexpr int kThreads = kWarpsPerBlock * 32;
    int blocks = (N + kWarpsPerBlock - 1) / kWarpsPerBlock;

    fp16_baseline_gemv_kernel<<<blocks, kThreads>>>(d_w16, d_x, d_y, N, K);
    fp4_e2m1_gemv_vec_kernel<<<blocks, kThreads>>>(d_w4, d_scales, d_x, d_y, N, K, group_size);
    cudaDeviceSynchronize();

    cudaEvent_t s, e;
    cudaEventCreate(&s);
    cudaEventCreate(&e);

    constexpr int kIters = 20;
    float ms16 = 0.0f, ms4 = 0.0f;
    cudaEventRecord(s);
    for (int i = 0; i < kIters; ++i) fp16_baseline_gemv_kernel<<<blocks, kThreads>>>(d_w16, d_x, d_y, N, K);
    cudaEventRecord(e);
    cudaEventSynchronize(e);
    cudaEventElapsedTime(&ms16, s, e);

    cudaEventRecord(s);
    for (int i = 0; i < kIters; ++i) fp4_e2m1_gemv_vec_kernel<<<blocks, kThreads>>>(d_w4, d_scales, d_x, d_y, N, K, group_size);
    cudaEventRecord(e);
    cudaEventSynchronize(e);
    cudaEventElapsedTime(&ms4, s, e);

    if (out_fp16_ms) *out_fp16_ms = ms16 / kIters;
    if (out_fp4_ms) *out_fp4_ms = ms4 / kIters;

    cudaEventDestroy(s);
    cudaEventDestroy(e);
    cudaFree(d_w4);
    cudaFree(d_w16);
    cudaFree(d_scales);
    cudaFree(d_x);
    cudaFree(d_y);
    return 0;
}

}  // extern "C"

#ifdef TP_BUILD_MAIN
int main() {
    double ms16 = 0.0, ms4 = 0.0;
    int rc = tp_run_fp4_vs_fp16_gemv_bench(4096, 14336, 32, &ms16, &ms4);
    if (rc != 0) {
        std::fprintf(stderr, "[p04_fp4_gemv_bench] 未检测到可用 GPU 设备 (rc=%d)\n", rc);
        return 1;
    }
    std::printf("=== Stage 4: FP16 vs uint4 向量化 FP4 GEMV (N=4096, K=14336) ===\n");
    std::printf("FP16 GEMV: %.4f ms | FP4 Vec128 GEMV: %.4f ms | 加速比: %.2fx\n",
                ms16, ms4, ms16 / ms4);
    return 0;
}
#endif
