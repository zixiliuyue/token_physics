# TokenPhysics (`token_physics`)

[![CI](https://github.com/zixiliuyue/token_physics/actions/workflows/ci.yml/badge.svg)](https://github.com/zixiliuyue/token_physics/actions/workflows/ci.yml)
[![Pages](https://github.com/zixiliuyue/token_physics/actions/workflows/pages.yml/badge.svg)](https://zixiliuyue.github.io/token_physics/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **从硅片电子移动到每 Token 单位经济学：面向生产级 AI 推理工程的 12 阶段系统实战与公开基准作品集。**

> **在线 / 离线门户**：访问 **[GitHub Pages](https://zixiliuyue.github.io/token_physics/)** 或本地直接双击打开 **[docs/index.html](docs/index.html)**（内置全文文档阅读、12 阶段进度打卡、全文检索与 Roofline/帕累托图表）  
> **RTX 5060 Ti 一键体检**：`python3 scripts/check_env.py`

---

## 项目定位与技术架构

如果说 [cuda_learning](../cuda_learning) 解决的是 **“如何写好底层 CUDA / Triton 算子与理解 GPU 基础架构（Day 1–94）”**，那么 **`token_physics`** 解决的是 **“如何用第一性原理把 GPU 算力转化为高吞吐、低延迟、低成本、高可靠的商业级推理系统”**。

仓库采用业界真实引擎的 **“控制面 Python + 热路径原生 `.cu` / Triton”** 双层架构：

```mermaid
flowchart TB
    Edge["Stage 11: WebGPU / MLX / llama.cpp 边缘回退 (503 降级)"] --> GW["Stage 10: AI 网关 (语义缓存 >98% · 熔断 · HTTP Server)"]
    GW --> FinOps["Stage 9: KEDA pending_tokens 扩缩容 & Spot 优雅排空"]
    FinOps --> PD["Stage 8: P/D 分离集群 (Prefill ↔ RDMA ↔ Decode)"]
    PD --> Engine["Stage 5-6: 连续批处理 · GPU 位掩码 (.cu) · 投机解码"]
    Engine --> Mem["Stage 3-4: 三级 NVMe KV 双流 DMA (.cu) · FP4 GEMV (.cu)"]
    Mem --> Kernel["Stage 1-2 & 7: Roofline/WMMA (.cu) · Triton & CUDA 融合 RMSNorm (.cu)"]
    Bench["Stage 12: vLLM vs SGLang vs TRT-LLM 帕累托拆解"] -.-> Engine
```

---

## 全局专题指南库 (`docs/guides/`)

| 手册 | 核心内容 | 入口 |
| :--- | :--- | :--- |
| **公式与硬件参数速查表** | Roofline 拐点、70B/128K KV 计算、投机解码加速比、MFU、$/1M tokens 及 5060 Ti~H200 参数 | [INFERENCE_CHEATSHEET.md](docs/guides/INFERENCE_CHEATSHEET.md) |
| **CUDA `.cu` ↔ Python 交互原理** | `extern "C"` → `.so` → `ctypes data_ptr()` → `stream_ptr` 零拷贝全拆解（无黑盒） | [CUDA_PYTHON_BRIDGE_GUIDE.md](docs/guides/CUDA_PYTHON_BRIDGE_GUIDE.md) |
| **RTX 5060 Ti 16GB 部署与避坑** | `sm_120` CUDA 12.8+ vs PTX JIT、WSL2 内存、NCU 权限与 16GB 显存甜点模型 | [RTX5060TI_SETUP_AND_PITFALLS.md](docs/guides/RTX5060TI_SETUP_AND_PITFALLS.md) |
| **12 阶段通关自检与面试拆解** | 每阶段核心 DoD 自检项 + 24 道高频推理工程面试追问与答题骨架 | [STAGE_CHECKLISTS.md](docs/guides/STAGE_CHECKLISTS.md) |
| **推理工程核心术语词典** | TTFT、ITL、Goodput、MFU、GQA、PagedAttention、Chunked Prefill 等 16 项核心定义 | [GLOSSARY.md](docs/guides/GLOSSARY.md) |

---

## 12 阶段 × 12 核心项目总览

> 完整设计规范见 **[IMPLEMENTATION.md](IMPLEMENTATION.md)**；点击阶段目录即可查看各自独立的实战说明书、原理图与实跑命令。

| 阶段 | 项目目录 | 核心交付项目 | 是否含 `.cu`/Triton | 解决的核心物理/工程问题 |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1** | [`p01_silicon_roofline/`](p01_silicon_roofline/README.md) | CUDA Roofline & WMMA 基准 | 5 个 `.cu` + Rust | 测量 GDDR7/HBM 带宽、Tensor Core 与拐点 $I^*$ |
| **Stage 2** | [`p02_kv_anatomy_calc/`](p02_kv_anatomy_calc/README.md) | 70B/128K KV 计算器与斜率校验 | Python + NVML | 部署前精准预测显存压力与 Prefill/Decode 差异 |
| **Stage 3** | [`p03_tiered_kv_offloader/`](p03_tiered_kv_offloader/README.md) | GPU→CPU→NVMe 分级 KV 卸载器 | `.cu` 双流 DMA | 异步 Pinned DMA 与零阻塞 NVMe 预取恢复 |
| **Stage 4** | [`p04_fp4_quant_pipeline/`](p04_fp4_quant_pipeline/README.md) | FP4 校准与 `uint4` GEMV 流水线 | `.cu` 位打包 GEMV | 减半/减至 1/4 权重访存并量化证明 $\Delta\text{PPL}$ |
| **Stage 5** | [`p05_constrained_decoder/`](p05_constrained_decoder/README.md) | 连续批处理与 Token 级约束解码 | `.cu` 位掩码 | 100% 合法结构化 JSON，零 CPU 拷贝开销 |
| **Stage 6** | [`p06_speculative_bench/`](p06_speculative_bench/README.md) | 投机解码与高级并行剖析 | Python 统计校验 | 零质量损失无偏拒绝采样与逐请求接受率剖析 |
| **Stage 7** | [`p07_triton_kernel_opt/`](p07_triton_kernel_opt/README.md) | Triton 与手写 CUDA 融合核对比 | Triton + `.cu` | 片上融合 Add+RMSNorm 与 Online-Softmax |
| **Stage 8** | [`p08_pd_disaggregation/`](p08_pd_disaggregation/README.md) | Prefill/Decode 分离与 RDMA 路由 | Python + K8s YAML | 消除 Prefill 抢占导致的 Decode ITL P99 尖刺 |
| **Stage 9** | [`p09_keda_finops_scaler/`](p09_keda_finops_scaler/README.md) | KEDA 队列扩缩容与 Spot FinOps | Python + KEDA YAML | 队列深度驱动伸缩、优雅排空与 `$/1M tokens` |
| **Stage 10** | [`p10_semantic_gateway/`](p10_semantic_gateway/README.md) | 语义缓存（>98%）与混沌 AI 网关 | OpenAI HTTP 网关 | 零 GPU 语义命中、会话亲和与 503 故障注入 |
| **Stage 11** | [`p11_edge_fallback/`](p11_edge_fallback/README.md) | WebGPU / MLX / llama.cpp 边缘回退 | JS WebGPU + Python | 云端 503 自动降级至 3B 量化端侧接管 |
| **Stage 12** | [`p12_pareto_teardown/`](p12_pareto_teardown/README.md) | 帕累托基准与自托管集群拆解 | Shell + SSE 压测 | 3 条 Cost vs TTFT vs Throughput 前沿与 TCO |

---

## 快速开始（4 步跑通全仓）

```bash
# 1. 环境体检（查看 CUDA / 5060 Ti sm_120 / PyTorch / .so 构建状态）
python3 scripts/check_env.py

# 2. 编译全部 9 个 CUDA 目标（5 个可执行基准 + 4 个 ctypes .so 共享库）
cmake -S . -B build && cmake --build build -j

# 3. 运行全仓 12 阶段单元与集成测试（含编译后 .so C ABI 与 HTTP 503 联调）
TP_CUDA_BUILD_DIR=./build python3 run_all_tests.py

# 4. 刷新并打开离线可视化门户（包含全文文档阅读、进度打卡与图表）
python3 scripts/generate_portal.py --out docs/index.html
```
