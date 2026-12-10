#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace {

__device__ inline float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

}  // namespace

// 手写 CUDA 融合 Residual Add + RMSNorm 内核（支持 float4 128-bit 向量化 + Warp Shuffle 两级归约）：
// 当 hidden_dim % 4 == 0 且显存地址 16B 对齐时使用 float4，进一步降低指令发射密度并打满显存带宽。
__global__ void fused_add_rmsnorm_kernel(const float* __restrict__ x,
                                         const float* __restrict__ residual,
                                         const float* __restrict__ weight,
                                         float* __restrict__ out,
                                         float* __restrict__ new_res,
                                         int hidden_dim,
                                         float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = (blockDim.x + 31) >> 5;

    const float* row_x = x + static_cast<size_t>(row) * hidden_dim;
    const float* row_r = residual + static_cast<size_t>(row) * hidden_dim;
    float* row_out = out + static_cast<size_t>(row) * hidden_dim;
    float* row_nr = new_res + static_cast<size_t>(row) * hidden_dim;

    const bool vec4_ok = (hidden_dim % 4 == 0)
        && ((reinterpret_cast<uintptr_t>(row_x) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(row_r) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(row_out) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(row_nr) & 15u) == 0u);

    float local_sq = 0.0f;
    if (vec4_ok) {
        const float4* vx = reinterpret_cast<const float4*>(row_x);
        const float4* vr = reinterpret_cast<const float4*>(row_r);
        float4* vnr = reinterpret_cast<float4*>(row_nr);
        const int vec_cols = hidden_dim / 4;
        for (int c = tid; c < vec_cols; c += blockDim.x) {
            float4 a = vx[c];
            float4 b = vr[c];
            float4 s = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
            vnr[c] = s;
            local_sq += s.x * s.x + s.y * s.y + s.z * s.z + s.w * s.w;
        }
    } else {
        for (int c = tid; c < hidden_dim; c += blockDim.x) {
            float s = row_x[c] + row_r[c];
            row_nr[c] = s;
            local_sq += s * s;
        }
    }

    local_sq = warp_reduce_sum(local_sq);

    __shared__ float warp_sums[32];
    __shared__ float shared_rstd;
    if (lane == 0) warp_sums[warp_id] = local_sq;
    __syncthreads();

    if (warp_id == 0) {
        float block_sum = (lane < num_warps) ? warp_sums[lane] : 0.0f;
        block_sum = warp_reduce_sum(block_sum);
        if (lane == 0) {
            shared_rstd = rsqrtf((block_sum / static_cast<float>(hidden_dim)) + eps);
        }
    }
    __syncthreads();

    const float rstd = shared_rstd;
    if (vec4_ok && ((reinterpret_cast<uintptr_t>(weight) & 15u) == 0u)) {
        const float4* vnr = reinterpret_cast<const float4*>(row_nr);
        const float4* vw = reinterpret_cast<const float4*>(weight);
        float4* vout = reinterpret_cast<float4*>(row_out);
        const int vec_cols = hidden_dim / 4;
        for (int c = tid; c < vec_cols; c += blockDim.x) {
            float4 s = vnr[c];
            float4 w = vw[c];
            vout[c] = make_float4(s.x * rstd * w.x, s.y * rstd * w.y, s.z * rstd * w.z, s.w * rstd * w.w);
        }
    } else {
        for (int c = tid; c < hidden_dim; c += blockDim.x) {
            row_out[c] = row_nr[c] * rstd * weight[c];
        }
    }
}

extern "C" {

void tp_fused_add_rmsnorm_host_ref(const float* x,
                                   const float* residual,
                                   const float* weight,
                                   float* out,
                                   float* new_res,
                                   int rows,
                                   int hidden_dim,
                                   float eps) {
    for (int r = 0; r < rows; ++r) {
        size_t off = static_cast<size_t>(r) * hidden_dim;
        double sum_sq = 0.0;
        for (int c = 0; c < hidden_dim; ++c) {
            float s = x[off + c] + residual[off + c];
            new_res[off + c] = s;
            sum_sq += static_cast<double>(s) * s;
        }
        float rstd = 1.0f / std::sqrt(static_cast<float>(sum_sq / hidden_dim) + eps);
        for (int c = 0; c < hidden_dim; ++c) {
            out[off + c] = new_res[off + c] * rstd * weight[c];
        }
    }
}

// 零拷贝设备指针入口：直接接收 PyTorch FP32 CUDA Tensor 地址执行融合核
int tp_fused_rmsnorm_cuda_ptr(uintptr_t d_x_ptr,
                              uintptr_t d_res_ptr,
                              uintptr_t d_w_ptr,
                              uintptr_t d_out_ptr,
                              uintptr_t d_new_res_ptr,
                              int rows,
                              int hidden_dim,
                              float eps,
                              uintptr_t stream_ptr) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return -1;
    constexpr int kThreads = 256;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    fused_add_rmsnorm_kernel<<<rows, kThreads, 0, stream>>>(
        reinterpret_cast<const float*>(d_x_ptr),
        reinterpret_cast<const float*>(d_res_ptr),
        reinterpret_cast<const float*>(d_w_ptr),
        reinterpret_cast<float*>(d_out_ptr),
        reinterpret_cast<float*>(d_new_res_ptr),
        hidden_dim,
        eps);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int tp_run_fused_rmsnorm_bench(int rows, int hidden_dim, double* out_ms, double* out_bw_gbps) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return -1;

    size_t bytes = static_cast<size_t>(rows) * hidden_dim * sizeof(float);
    float *d_x = nullptr, *d_r = nullptr, *d_w = nullptr, *d_o = nullptr, *d_nr = nullptr;
    cudaMalloc(&d_x, bytes);
    cudaMalloc(&d_r, bytes);
    cudaMalloc(&d_w, hidden_dim * sizeof(float));
    cudaMalloc(&d_o, bytes);
    cudaMalloc(&d_nr, bytes);
    cudaMemset(d_x, 0x3f, bytes);
    cudaMemset(d_r, 0x3f, bytes);
    cudaMemset(d_w, 0x3f, hidden_dim * sizeof(float));

    constexpr int kThreads = 256;
    fused_add_rmsnorm_kernel<<<rows, kThreads>>>(d_x, d_r, d_w, d_o, d_nr, hidden_dim, 1e-6f);
    cudaDeviceSynchronize();

    cudaEvent_t s, e;
    cudaEventCreate(&s);
    cudaEventCreate(&e);
    constexpr int kIters = 50;
    cudaEventRecord(s);
    for (int i = 0; i < kIters; ++i) {
        fused_add_rmsnorm_kernel<<<rows, kThreads>>>(d_x, d_r, d_w, d_o, d_nr, hidden_dim, 1e-6f);
    }
    cudaEventRecord(e);
    cudaEventSynchronize(e);

    float total_ms = 0.0f;
    cudaEventElapsedTime(&total_ms, s, e);
    double avg_ms = total_ms / kIters;
    double moved_bytes = 4.0 * static_cast<double>(bytes);
    double bw_gbps = (moved_bytes / (avg_ms * 1e-3)) / 1e9;

    if (out_ms) *out_ms = avg_ms;
    if (out_bw_gbps) *out_bw_gbps = bw_gbps;

    cudaEventDestroy(s);
    cudaEventDestroy(e);
    cudaFree(d_x);
    cudaFree(d_r);
    cudaFree(d_w);
    cudaFree(d_o);
    cudaFree(d_nr);
    return 0;
}

}  // extern "C"

#ifdef TP_BUILD_MAIN
int main() {
    double avg_ms = 0.0, bw_gbps = 0.0;
    int rc = tp_run_fused_rmsnorm_bench(4096, 4096, &avg_ms, &bw_gbps);
    if (rc != 0) {
        std::fprintf(stderr, "[p07_fused_rmsnorm_bench] 未检测到可用 GPU 设备 (rc=%d)\n", rc);
        return 1;
    }
    std::printf("=== Stage 7: float4 向量化 CUDA 融合 Add+RMSNorm 基准 (4096x4096 FP32) ===\n");
    std::printf("平均耗时: %.4f ms | 有效显存带宽: %.2f GB/s\n", avg_ms, bw_gbps);
    return 0;
}
#endif
