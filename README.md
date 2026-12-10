# TokenPhysics (`token_physics`)

> **从硅片电子移动到每 Token 单位经济学：面向生产级 AI 推理工程的 12 阶段系统实战与公开基准作品集。**

---

## 项目定位

如果说 [cuda_learning](../cuda_learning) 解决的是 **“如何写好底层 CUDA / Triton 算子与理解 GPU 基础架构（Day 1–94）”**，那么 **`token_physics`** 解决的是 **“如何用第一性原理把 GPU 算力转化为高吞吐、低延迟、低成本、高可靠的商业级推理系统”**。

推理不是调包问题，而是一个**物理与经济学交织的系统工程问题**：
- **硅片物理层**：Prefill 受限于算力（Compute-bound），Decode 受限于显存带宽（Memory-bound），优化的上限由 **Roofline 模型** 和 **HBM/PCIe/NVMe/RDMA 带宽阶梯** 决定。
- **系统架构层**：KV 分级卸载、FP4 校准量化、语法约束采样、投机解码、算子融合、Prefill/Decode 分离。
- **生产控制层**：KEDA 队列扩缩容与 Spot FinOps、语义缓存与智能路由网关、WebGPU/MLX 边缘端 503 降级回退。
- **工程证明层**：以可复现的 **成本 vs TTFT vs 吞吐量** 帕累托曲线，验证每一个优化决策。

---

> **可视化门户**：生成或直接打开 [docs/index.html](docs/index.html)（离线零依赖看板）
> **5060 Ti 一键体检**：`python3 scripts/check_env.py`

## 12 阶段 × 12 核心项目总览

> 完整架构设计、目录结构、核心实现细节与验收标准见 **[IMPLEMENTATION.md](IMPLEMENTATION.md)**。

| 阶段 | 项目目录 | 核心交付项目 | 第一性原理 / 解决的核心瓶颈 | 体现的工程能力 |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1** | `p01_silicon_roofline/` | 自定义 CUDA 内核基准与 Roofline 分析器 | 算术强度、HBM 带宽、SM 占用率、Nsight Compute 瓶颈定位 | 理解硅片物理，而非黑盒调 API |
| **Stage 2** | `p02_kv_anatomy_calc/` | 70B/128K KV Cache 数学计算器与实时核验器 | Prefill vs Decode 算术强度差异、KV 线性/非线性增长 | 部署前精准预测显存压力 |
| **Stage 3** | `p03_tiered_kv_offloader/` | 分层 KV Cache 卸载器（VRAM → RAM → NVMe） | PagedAttention、异步 DMA 预取、淘汰策略、零解码阻塞 | 超长上下文低成本服务能力 |
| **Stage 4** | `p04_fp4_quant_pipeline/` | FP4/INT4 校准、困惑度评估与 vLLM 基准流水线 | 混合精度、AWQ/GPTQ/FP4 分布对齐、精度-延迟数学权衡 | 压缩前沿模型至边缘 GPU 并证明质量 |
| **Stage 5** | `p05_constrained_decoder/` | Token 级 CFG/JSON 语法约束解码引擎 | 连续批处理调度、有限状态机/CFG logits mask | 100% 确定性结构化输出，告别重试循环 |
| **Stage 6** | `p06_speculative_bench/` | 草稿-目标投机解码框架（3B→70B 模拟/实跑） | 内存受限下“单次验证多 Token”、接受率统计与 TP/SP | 零质量损失下逼近 2x 解码加速 |
| **Stage 7** | `p07_triton_kernel_opt/` | Triton 融合注意力/RMSNorm 与 PyTorch 对比剖析 | 减少 HBM 往返、CUDA Graph、算子融合、NCU 实测 | 突破框架抽象瓶颈的内核级调优 |
| **Stage 8** | `p08_pd_disaggregation/` | Prefill / Decode 分离集群与 RDMA 路由 | 异构硬件解耦（计算卡 vs 带宽卡）、KV 传输、MFU 最大化 | 多节点分布式解耦推理架构设计 |
| **Stage 9** | `p09_keda_finops_scaler/` | 基于待处理 Token 队列的 KEDA Spot 自动扩缩容 | 冷启动缓解、优雅排空、$/1M tokens 与 MFU 单位经济 | 把推理当作单位经济学问题来治 |
| **Stage 10** | `p10_semantic_gateway/` | 语义缓存（>98% 相似度）与 SLO 感知 AI 网关 | TTFT/ITL SLO、回退链、零 GPU 命中的缓存路由 | 生产高并发流量的成本防线与可靠性 |
| **Stage 11** | `p11_edge_fallback/` | WebGPU / MLX 端侧 3B 量化模型与 503 离线回退 | 端云协同、云端熔断降级、Apple Silicon / 浏览器本地推理 | 极端故障下仍可存活的韧性系统 |
| **Stage 12** | `p12_pareto_teardown/` | vLLM vs SGLang vs TensorRT-LLM 帕累托基准拆解 | 科学对照实验、成本 vs TTFT vs 吞吐量帕累托前沿 | 用可复现数据和公开拆解证明性能主张 |

---

## 仓库目标结构蓝图

```text
token_physics/
├── README.md                       # 项目总览与导航（本文件）
├── IMPLEMENTATION.md               # 12 阶段完整实现框架、接口设计与验收规范
├── common/                         # 跨项目共享基建（待实现）
│   ├── telemetry/                  # nvidia-smi / NVML / DCGM / NCU 指标采集与解析
│   ├── roofline/                   # 硬件 Roofline 模型计算与可视化工具
│   ├── bench_harness/              # 统一 TTFT / ITL / TPOT / MFU / $/token 压测框架
│   └── sim_cluster/                # 单机模拟多卡/RDMA/KEDA/Spot 的本地测试底座
├── p01_silicon_roofline/           # Stage 1: CUDA Roofline 基准
├── p02_kv_anatomy_calc/            # Stage 2: Transformer 与 KV Cache 剖析
├── p03_tiered_kv_offloader/        # Stage 3: GPU→CPU→NVMe 分层 KV 管理器
├── p04_fp4_quant_pipeline/         # Stage 4: FP4/INT4 校准与困惑度流水线
├── p05_constrained_decoder/        # Stage 5: 连续批处理 + CFG 约束解码
├── p06_speculative_bench/          # Stage 6: 投机解码与并行度测试框架
├── p07_triton_kernel_opt/          # Stage 7: Triton 融合内核与 NCU 对比
├── p08_pd_disaggregation/          # Stage 8: P/D 分离调度与 RDMA 通信
├── p09_keda_finops_scaler/         # Stage 9: KEDA 队列扩缩容与 Spot FinOps
├── p10_semantic_gateway/           # Stage 10: 语义缓存与 SLO 路由网关
├── p11_edge_fallback/              # Stage 11: WebGPU / MLX 边缘模型与 503 回退
├── p12_pareto_teardown/            # Stage 12: 帕累托基准测试与公开技术拆解
└── docs/                           # 理论公式卡、实验记录模板与公开拆解文章
```

---

## 开发与实施原则

1. **双模运行（实机 + 单机可测）**：涉及单卡即可跑的阶段（1–7、10–12）直接基于真实 GPU / CPU / 浏览器运行；涉及多节点异构集群或 K8s Spot（阶段 8、9）的模块，同时提供**真实 K8s/RDMA 配置**与**单机 Docker/Loopback 仿真模式**，确保任何机器都能跑通完整闭环与测试。
2. **先算后测，数据说话**：每个项目必须先给出第一性原理的理论上限推导（带宽、显存、算术强度、成本），再用可复现脚本采集真实指标对比理论值。
3. **增量迭代，独立可交付**：`p01` ~ `p12` 每个子项目自带 `README.md`、核心实现代码、自动化测试与基准报告，可单独作为作品集模块展示。
