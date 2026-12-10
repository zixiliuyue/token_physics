# 可复现推理基准测试方法论

1. **硬件与系统环境锁定**：每次测试必须输出 GPU 型号、显存/驱动/CUDA 版本、是否处于 WDDM/WSL2 虚拟化，以及散热功耗上限。
2. **模型与精度对齐**：同一条帕累托曲线内，vLLM / SGLang / TensorRT-LLM 必须使用完全相同的权重、量化位宽和 `max_model_len`。
3. **Warmup 与 Goodput 口径**：先跑 10 个预热请求消除 CUDA Graph 捕获与内存池首次分配抖动；汇总时同时给出原始吞吐与满足 SLO（TTFT/ITL P95）的 Goodput 与 `$/1M output tokens`。
