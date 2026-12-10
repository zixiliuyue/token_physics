# 手写 `.cu` 与 Python/PyTorch 交互原理专篇

> 本文彻底拆解 Python 与原生 `.cu` 内核之间如何跨语言通信，并逐行对照本仓库真实代码：[`fp4_e2m1_gemv.cu`](../../p04_fp4_quant_pipeline/cuda/fp4_e2m1_gemv.cu) 与 [`cuda_fp4_bridge.py`](../../p04_fp4_quant_pipeline/quant/cuda_fp4_bridge.py)。

---

## 一、破除黑盒的三条核心真相

1. **Python 永远不能直接调用 `__global__` 核函数**：`<<<blocks, threads>>>` 是 `nvcc` 扩展语法，必须由跑在 CPU 上的 C/C++ 函数来发射。
2. **跨语言传递的不是“数组对象”，而是显存首地址**：PyTorch 的 GPU Tensor 和 `.cu` 内核运行在同一进程同一张卡上，只需把 `tensor.data_ptr()`（一个 64 位整数）传给 C 函数，即可**零拷贝**共享同一块显存。
3. **`extern "C"` 是连接关键**：C++ 编译器会对函数名做 Name Mangling（如 `_Z20tp_fp4_gemv_cuda_ptrm...`），加上 `extern "C"` 才能保证 `.so` 导出符号与 Python `ctypes` 查找的名字严格一致。

---

## 二、全链路数据流（以 Stage 4 FP4 GEMV 为例）

```text
[1. Python 层 · cuda_fp4_bridge.py]
    w_packed_cuda.data_ptr() ──┐
    scales_cuda.data_ptr()   ──┼─► ctypes.CDLL("libtp_p04_fp4.so").tp_fp4_gemv_cuda_ptr(...)
    x_cuda.data_ptr()        ──┤   (零 CPU↔GPU 拷贝，只传 64-bit 显存整数地址 + stream_ptr)
    y_cuda.data_ptr()        ──┘
                                │
                                ▼
[2. C ABI 包装层 · fp4_e2m1_gemv.cu (CPU 端)]
    extern "C" int tp_fp4_gemv_cuda_ptr(uintptr_t d_w_packed_ptr, ..., uintptr_t stream_ptr) {
        cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
        fp4_e2m1_gemv_vec_kernel<<<blocks, kThreads, 0, stream>>>(...);
    }
                                │
                                ▼
[3. CUDA Kernel · 5060 Ti 硬件执行 (GPU 端)]
    __global__ void fp4_e2m1_gemv_vec_kernel(...)
    使用 uint4 (128-bit) 一次读取 32 个 FP4 权重，结果直接写入 y_cuda 原显存地址
```

---

## 三、为什么必须传 `stream_ptr`？

GPU 核函数发射是**异步**的。如果不把 PyTorch 当前的 CUDA Stream（`torch.cuda.current_stream().cuda_stream`）传进 `.cu`：
- 你的内核会在默认流 `0` 上执行，而 PyTorch 可能运行在非默认流上；
- 两边各自并发跑时，PyTorch 可能在你的 `.cu` 还没写完 `y_cuda` 时就已经开始读结果，造成偶发脏数据竞态。

---

## 四、工程选型对比：什么时候用 `ctypes` / `pybind11` / `Triton`？

| 方案 | 适用场景 | 优点 | 代价 |
| :--- | :--- | :--- | :--- |
| **`ctypes` + 纯 C ABI `.so`**（本仓默认） | 教学、跨 PyTorch 版本插件、独立微基准 | 零第三方依赖、编译最快、不锁死 PyTorch C++ ABI | 需手写 `argtypes` 与手动传维度 |
| **`pybind11` / `torch.utils.cpp_extension`** | vLLM / FlashAttention 生产算子包 | 自动做 `torch::Tensor` 类型/设备校验、支持 `torch.compile` 自定义算子注册 | 与特定 PyTorch/CUDA 版本强绑定，重编慢 |
| **Triton (`@triton.jit`)** | 融合算子快速迭代（Stage 7） | 纯 Python 写块级逻辑，编译器自动管共享内存与寄存器 | 极少数极限硬件指令（如特定 TMA/Warp 特化）自由度不如 `.cu` |
