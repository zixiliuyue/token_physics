# TokenPhysics 12 阶段工程实现框架与技术规范

> 本文档定义 `token_physics` 从底层硬件物理、内核优化、分布式服务到 FinOps 与边缘回退的完整技术实现方案。每个阶段均包含：**第一性原理与数学模型**、**目录结构**、**核心实现设计**、**单机/集群双模运行策略** 与 **量化验收标准（DoD）**。

---

## 一、全局架构与技术栈

```mermaid
flowchart TB
    Edge["Stage 11: 边缘端侧 (WebGPU / MLX) · 503 降级回退"]
    GW["Stage 10: AI 网关 (语义缓存 >98% · SLO 路由 · 限流)"]
    FinOps["Stage 9: KEDA 队列扩缩容 & Spot FinOps 单位经济学"]
    Cluster["Stage 8: P/D 分离集群 (Prefill H100 ↔ RDMA ↔ Decode L40)"]
    Engine["Stage 5-6: 服务引擎层 (连续批处理 · CFG 约束 · 投机解码 · TP/EP)"]
    Memory["Stage 3-4: 内存与压缩层 (Paged KV 分级卸载 · FP4/FP8 校准)"]
    Kernel["Stage 1-2 & 7: 硅片与内核层 (CUDA/Triton 融合 · Roofline · KV 建模)"]
    Bench["Stage 12: 帕累托基准测试与公开拆解 (vLLM vs SGLang vs TRT-LLM)"]

    Edge -->|"正常流量"| GW
    GW -->|"Cache Miss"| FinOps
    FinOps -->|"调度实例"| Cluster
    Cluster --> Engine
    Engine --> Memory
    Memory --> Kernel
    Bench -.->|"全链路采集 TTFT / ITL / MFU / $/1M tokens"| Engine
```

### 1.1 跨项目共享基建（`common/`）

所有 12 个项目禁止重复编写监控、压测和画图代码，统一复用 `common/` 下的四大核心模块：

| 模块 | 目录 | 核心职责 | 关键技术 |
| :--- | :--- | :--- | :--- |
| **遥测采集器** | `common/telemetry/` | 统一抓取 GPU 利用率、显存、带宽、SM 活跃度、功耗、温度 | `pynvml`、`nvidia-smi`、DCGM Exporter、Nsight Compute CSV 解析器 |
| **屋顶线引擎** | `common/roofline/` | 根据硬件规格（Peak TFLOPS + HBM GB/s）绘制 Roofline 并定位算子瓶颈 | Python + Matplotlib/SVG，输出静态图与 JSON 数据 |
| **压测 Harness** | `common/bench_harness/` | 标准化请求回放、Poisson/突发到达率、TTFT / ITL / TPOT / 吞吐 / 成本核算 | `asyncio` + `aiohttp`，自动计算 P50/P95/P99 与 `$/1M tokens` |
| **仿真底座** | `common/sim_cluster/` | 在单机环境下模拟多节点 RDMA、KEDA 队列深度、Spot 中断信号 | Unix Domain Socket / TCP Loopback / Mock K8s Metrics API |

### 1.2 双模运行策略（解决硬件条件差异）

| 硬件条件 | 可直接实机运行的阶段 | 需要“实配 + 单机仿真”双模的阶段 |
| :--- | :--- | :--- |
| **单卡消费级 / 数据中心卡**（如 RTX 4090 / 5060 Ti / A100） | Stage 1–5、Stage 7、Stage 10–12（中小模型或等效缩放配置） | Stage 6（小草稿模型 + 量化/裁剪目标模型）、Stage 8（单机多进程 P/D 隔离模拟 RDMA 传输延迟）、Stage 9（Kind / K3s + Mock Spot 节点池） |
| **多卡 / 多节点 / Apple Silicon** | Stage 1–12 全量实测（Stage 11 MLX 需 macOS Apple Silicon，WebGPU 需支持 WebGPU 的浏览器） | — |

---

## 二、12 阶段详细实现方案

---

### Stage 1：系统基础与 GPU 架构 → `p01_silicon_roofline/`

#### 1. 第一性原理与数学模型
- **核心约束**：GPU 计算能力受限于两个物理天花板——**峰值算力** $\Pi_{\text{peak}}$（FLOP/s）与 **显存带宽** $\beta_{\text{peak}}$（Byte/s，如 H100/H200 的 HBM3/HBM3e $3.35\sim 4.8\text{ TB/s}$ vs 消费卡 GDDR6/GDDR7）。
- **系统与 Linux 内核约束**：主机端内存层次（L1/L2/L3 Cache → NUMA RAM → Page Cache → PCIe 4.0/5.0）决定 H2D/D2H 喂数上限；需掌握 `mlock`/Pinned Memory、HugePages、NUMA 亲和性及零拷贝 IO（`io_uring`）对推理尾延迟的影响。
- **算术强度（Arithmetic Intensity）**：
  $$I = \frac{\text{FLOPs}}{\text{Bytes Transferred from/to HBM}}$$
- **拐点（Ridge Point）**：$I^* = \frac{\Pi_{\text{peak}}}{\beta_{\text{peak}}}$。当 $I < I^*$ 时内核处于 **Memory-bound**，性能上限为 $I \cdot \beta_{\text{peak}}$；当 $I \ge I^*$ 时处于 **Compute-bound**。

#### 2. 目录结构
```text
p01_silicon_roofline/
├── README.md
├── CMakeLists.txt
├── src/
│   ├── bw_copy_kernel.cu          # 向量化 float4/int4 合并访存带宽测试内核
│   ├── compute_fma_kernel.cu      # 高算术强度 FMA / Tensor Core 压测内核
│   ├── mixed_roofline_kernel.cu   # 可调 FLOPs/Byte 比例的扫频内核
│   └── main.cu                    # C++ 驱动 + CUDA Event 精确计时
├── rust_sys/
│   ├── Cargo.toml                 # 基于 cudarc + libc 的 Rust 推理系统底座实验
│   └── src/main.rs                # Rust FFI 调度内核、Pinned Memory 与零拷贝基准对比
├── scripts/
│   ├── linux_mem_probe.py         # Linux 内存层次、NUMA 拓扑、Page Cache 与 PCIe 带宽探测
│   ├── profile_ncu.sh             # Nsight Compute 自动采集指标脚本
│   ├── monitor_dcgm.py            # nvidia-smi / NVML / DCGM 实时采样对比
│   └── plot_roofline.py           # 解析 NCU CSV 并生成 Roofline 诊断图（含 HBM3e 对标线）
└── tests/
    └── test_roofline_parser.py
```

#### 3. 核心实现细节
1. **带宽上限测量**：使用 `float4` 向量化读写 + `#pragma unroll` 消除指令发射瓶颈，测量实际达到的 HBM/GDDR 带宽占理论峰值百分比（目标 $\ge 80\%$），并在报告中横向对比本机与 HBM3e 数据中心卡的拐点差异。
2. **C++ 与 Rust 系统层对照**：在 `rust_sys/` 下实现无 GC 开销的 Rust 内存锁页（`mlock`/CUDA Host Alloc）与内核启动路径，与 C++ `main.cu` 对比调度延迟与内存安全边界。
3. **Linux 内核原理验证**：通过 `linux_mem_probe.py` 实测 Pageable vs Pinned Memory 的 `H2D` 带宽差异、NUMA 跨节点访存惩罚以及 `nvidia-smi` / DCGM 指标一致性。
4. **屋顶线扫频与 NCU 剖析**：通过模板参数 `STEPS` 控制每次全局内存加载后执行的 FMA 次数（$I$ 从 $0.25$ 阶梯变化至 $256$ FLOP/Byte），抓取 `dram__bytes.sum`、`sm__sass_thread_inst_executed_op_ffma_pred_on.sum`、`sm__warps_active.avg.pct_of_peak_sustained_active`（SM 占用率），自动输出“瓶颈归因报告”。

#### 4. 验收标准（DoD）
- [ ] 编译并运行 C++ CUDA（及 Rust `cudarc` 对照）基准内核，测得真实显存带宽与 FP16/FP32 算力。
- [ ] 完成 Linux 内存层次探测（Pageable vs Pinned 带宽、NUMA/PCIe 拓扑），输出 DCGM vs `nvidia-smi` 采样对比。
- [ ] 一键生成本机 GPU 的实测 Roofline 图（包含理论天花板、HBM3e 参考线与至少 6 个扫频实测点），NCU 拐点定位误差 $\pm 10\%$ 内。

---

### Stage 2：Transformer 推理剖析 → `p02_kv_anatomy_calc/`

#### 1. 第一性原理与数学模型
- **KV Cache 显存公式**（支持 MHA / GQA / MQA）：
  $$M_{\text{KV}} = 2 \cdot L \cdot n_{\text{kv\_heads}} \cdot d_{\text{head}} \cdot S_{\text{total}} \cdot B \cdot \text{bytes\_per\_elem}$$
  其中 $L$ 为层数，$n_{\text{kv\_heads}}$ 为 KV 头数（70B Llama-3 中 $L=80, n_q=64, n_{kv}=8, d_{\text{head}}=128$），$S_{\text{total}} = S_{\text{prompt}} + S_{\text{gen}}$。
- **Prefill vs Decode 物理差异**：
  - Prefill 一次处理 $S_{\text{prompt}}$ 个 token，矩阵乘 $M = B \cdot S_{\text{prompt}}$ 足够大，算术强度高 → **Compute-bound**。
  - Decode 每次仅推进 $1$ 个 token，权重需完整从 HBM 读入但只算 $M=B$ 行 → 算术强度约等于 $2B$（FP16 下远低于 H100/4090 的拐点 $I^*$）→ **重度 Memory-bound**。
- **MoE 路由分析**：总参数激活比例 $\frac{k}{E}$ 决定算力需求，但全部专家权重仍占显存并带来 All-to-All 通信。
- **长上下文扩展规律**：KV Cache 随序列长度 $S$ 呈 $O(S)$ 线性增长，而朴素注意力分数矩阵呈 $O(S^2)$ 二次爆炸（必须靠 FlashAttention 压回 $O(S)$）；当 $S$ 扩至 $128\text{K}\sim 1\text{M}$ 时，需结合 RoPE Scaling / YaRN 外推与 Ring Attention 跨卡切分 KV。

#### 2. 目录结构
```text
p02_kv_anatomy_calc/
├── README.md
├── kv_calc/
│   ├── __init__.py
│   ├── model_specs.py             # Llama-3-70B / Qwen2.5-72B / Mixtral-8x22B 等架构定义
│   ├── memory_estimator.py        # 权重 + KV Cache + 激活值 + CUDA Context 显存分解
│   ├── long_context_scaling.py    # 长上下文扩展建模（O(S²) vs O(S) 注意力、RoPE/YaRN、Ring Attention 切分）
│   ├── arithmetic_intensity.py    # Prefill/Decode 算术强度与 Roofline 预测
│   └── verify_runtime.py          # 推理期间挂载 NVML 采样对比理论预测与 nvidia-smi 实测
├── cli.py                         # 命令行计算器：输入模型/上下文/Batch/精度输出显存分解表
└── tests/
    └── test_kv_math.py
```

#### 3. 核心实现细节
1. 支持从 HuggingFace `config.json` 自动解析 `num_hidden_layers`、`num_key_value_heads`、`head_dim`、MoE `num_experts_per_tok` 及 RoPE `rope_scaling` 参数。
2. `memory_estimator.py` 与 `long_context_scaling.py` 精确核算 GQA 折算后的 KV 占用，对比 4K/32K/128K/1M 上下文下注意力矩阵与 KV Cache 的增长曲线，并显式区分 **理论 KV** 与 **vLLM/PyTorch 实际分配（含 Block 对齐碎片 + CUDA Graph 缓存 + Activation）**。
3. `verify_runtime.py` 在推理（真实本地小模型或按层缩比 70B 配置）过程中以 50ms 间隔记录 `nvmlDeviceGetMemoryInfo`，输出预测值 vs `nvidia-smi` 实测曲线及误差归因。

#### 4. 验收标准（DoD）
- [ ] CLI 准确输出 70B 模型（$L=80$，GQA=8 vs MHA=64 两种口径）、$128\text{K}$ 上下文、FP16/FP8 下的 KV 显存数学推导步骤，以及长上下文扩展（32K→1M）临界点表。
- [ ] 单机实际运行推理时，理论预测显存增长斜率与 `nvidia-smi` 实测斜率误差 $< 5\%$。

---

### Stage 3：KV 缓存与内存层次结构 → `p03_tiered_kv_offloader/`

#### 1. 第一性原理与数学模型
- **碎片消除**：通过固定大小 Block（如 16 tokens/block）建立逻辑块到物理块映射（Page Table），将内部碎片控制在 $< 1$ block。
- **零阻塞卸载关键**：如果解码循环同步等待 SSD 读取，会直接拉爆 ITL（Inter-Token Latency）。必须采用 **双流异步流水线（Async DMA + Background IO Thread/io_uring）**，在上一轮注意力计算或队列等待期提前预取（Prefetch）即将复用的前缀块。
- **收益门槛**：只有当 $\text{Recompute Time} > \text{Offload Restore Time} + \text{Migration Overhead}$ 时，SSD 卸载才比直接重算更划算。

#### 2. 目录结构
```text
p03_tiered_kv_offloader/
├── README.md
├── kv_manager/
│   ├── block_table.py             # PagedAttention 逻辑/物理页表与 Prefix Hash 索引
│   ├── chunked_prefill.py         # 分块预填充（Chunked Prefill）调度器：按 Token 预算混批 P/D
│   ├── tier_storage.py            # 三级存储抽象：GPU Tensor Pool / Pinned CPU RAM / NVMe Direct File
│   ├── eviction_policy.py         # LRU / LFU / Session-Aware 优先级淘汰策略
│   ├── async_offloader.py         # CUDA Stream + ThreadPool 异步迁移与预取调度器
│   └── kv_quantizer.py            # 可选 KV INT8/FP8 压缩落盘，减少 PCIe/NVMe 带宽占用
├── bench/
│   ├── sim_decode_loop.py         # 模拟多轮会话解码循环，对比阻塞 vs 非阻塞恢复的 ITL P99
│   └── bench_nvme_throughput.py   # 测量 Pinned RAM ↔ NVMe SSD 真实读写带宽
└── tests/
    └── test_tiered_kv.py
```

#### 3. 核心实现细节
1. **三级块表状态机与分块预填充**：每个 KV Block 维护状态 `HOT_GPU` / `WARM_CPU` / `COLD_NVME` / `MIGRATING` 与引用计数（支持多轮会话共享系统提示词前缀，Copy-on-Write）；`chunked_prefill.py` 将长 Prompt 切分为固定 Token Budget（如 512 tokens/step）与正在 Decode 的请求混排，避免长预填充长期饿死解码循环。
2. **异步非阻塞恢复**：
   - 使用独立 `cuda.Stream` 执行 `D2H` / `H2D` 异步拷贝（配合 `pin_memory()` 锁定页内存）。
   - 解码主循环每步开始前检查“下一批活跃会话的缺页块”，触发预取而不卡住当前就绪请求的 Forward；仅当某请求所有依赖块未就绪时将其挂起让出当前步（Stall-free Scheduling）。
3. **淘汰与写入放大防护**：设置水位线（High/Low Watermark），并在显存空闲时批量合并写 NVMe，减少小 IO 随机写惩罚。

#### 4. 验收标准（DoD）
- [ ] 完成 GPU → Pinned CPU → NVMe SSD 的完整块溢出与按前缀哈希恢复闭环，且集成 Chunked Prefill 预算调度。
- [ ] 压测证明：在触发 30% 会话 KV 溢出并恢复时，就绪请求的 **解码循环 P99 步长抖动 $< 10\%$**（无同步 IO 阻塞毛刺）。
- [ ] 多轮会话共享系统前缀命中率与显存节省有明确实验曲线。

---

### Stage 4：大规模量化与压缩 → `p04_fp4_quant_pipeline/`

#### 1. 第一性原理与数学模型
- **量化误差来源**：激活值异常通道（Outliers）导致整体 Scale 被拉大，有效比特数浪费。**SmoothQuant (INT8 W8A8)** 通过数学等价迁移将激活量化难度转移到权重；**AWQ** 缩放显著权重通道保护信息；**GPTQ** 利用 Hessian 逆矩阵补偿量化残差；**FP4（E2M1）** 依靠分组缩放（Group-wise Scaling，如每 16/32 个元素共享 FP8/FP16 Scale）保留动态范围；**2:4 结构化稀疏** 则利用 Tensor Core 硬件稀疏指令将矩阵乘 MAC 减半。
- **混合精度与收益公式**：对于 Memory-bound 的 Decode 阶段，权重从 FP16（2B）压到 FP4（~0.55B 含 Scale），理想权重读取时间降为原来的 $\sim 27.5\%$；对敏感层（首尾层/Router/Attention Gate）保留 FP8/FP16 混合精度，可在极小显存代价下保住困惑度。

#### 2. 目录结构
```text
p04_fp4_quant_pipeline/
├── README.md
├── quant/
│   ├── calibrator.py              # WikiText-2 / C4 校准数据集采样与激活统计
│   ├── fp4_simulator.py           # 分组 E2M1 (NVFP4/MXFP4 风格) 伪量化与误差分析
│   ├── int8_smoothquant.py        # W8A8 SmoothQuant 迁移因子计算与对称量化实现
│   ├── sparsity_pruner.py         # 2:4 半结构化稀疏（Wanda/Magnitude）剪枝与稀疏率验证
│   ├── mixed_precision_policy.py  # 敏感度分析与逐层混合精度（FP16/FP8/FP4）配置生成
│   ├── awq_gptq_runner.py         # 封装 AutoAWQ / AutoGPTQ / bitsandbytes / FP8 校准流程
│   └── ppl_evaluator.py           # 滑窗精确困惑度 (Perplexity) 评测脚本
├── bench/
│   └── vllm_quant_bench.py        # 跨模型系列（Dense/MoE/不同参数量）在 FP16/FP8/INT8/AWQ/GPTQ/FP4 下的延迟与显存对比
└── tests/
    └── test_fp4_math.py
```

#### 3. 核心实现细节
1. **全精度谱系数学层**：手写可验证的 Group-wise FP4（E2M1 码本查找 + 动态块缩放）、INT8 SmoothQuant 激活平滑因子 $\alpha$ 网格搜索、以及 2:4 稀疏掩码校验，对比不同 `group_size`（32/64/128）下的逐层余弦相似度与 MSE。
2. **混合精度校准流水线**：支持按层敏感度自动保护关键层（FP8/FP16），覆盖多个模型系列（如 Llama-3、Qwen2.5、MoE 系列），计算相对 FP16 基线的 $\Delta\text{PPL}$。
3. **vLLM 真实基准**：对比不同量化格式与混合精度方案在相同硬件下的显存占用、TTFT、ITL 与最大并发 Batch Size。

#### 4. 验收标准（DoD）
- [ ] 产出跨模型系列的量化精度-性能权衡矩阵表（FP16 基线 vs FP8 vs INT8 SmoothQuant vs AWQ/GPTQ vs 分组 FP4 vs 2:4 稀疏 + 混合精度）。
- [ ] 在测试模型上给出准确的困惑度变化 $\Delta\text{PPL}$、显存压缩比与 vLLM 解码延迟加速比。

---

### Stage 5：服务引擎与约束解码 → `p05_constrained_decoder/`

#### 1. 第一性原理与数学模型
- **连续批处理（Continuous Batching）**：Iteration-level 调度——任意请求一旦输出 `<EOS>` 立即释放 Slot 并塞入队列新请求，消除 Static Batching 的长尾 Padding 浪费。
- **Token 级语法约束原理**：在每步采样前（Logits Processor 阶段），根据当前已生成前缀所处的语法自动机状态，预计算允许的合法 Token 掩码 $M \in \{0, -\infty\}^{|V|}$，执行 $\text{logits}' = \text{logits} + M$，从数学上保证合法输出概率为 $100\%$。

#### 2. 目录结构
```text
p05_constrained_decoder/
├── README.md
├── engine/
│   ├── scheduler.py               # 连续批处理调度器（Waiting / Running / Preempted 队列）
│   ├── grammar_fsm.py             # Pydantic/JSON Schema → 正则/CFG 状态机编译与 Token 掩码缓存
│   ├── constrained_sampler.py     # GPU Logits Mask 采样集成（支持批内不同请求绑定不同 Schema）
│   └── engine_adapters.py         # 多引擎约束解码适配与对比（vLLM xgrammar / SGLang 压缩 FSM / TGI outlines / TRT-LLM）
├── bench/
│   ├── schema_compliance_eval.py  # 1000 次复杂嵌套 JSON/Pydantic 并发请求合规率压测
│   └── overhead_bench.py          # 对比无约束 vs 各引擎语法约束的每步掩码生成耗时（目标 < 0.5ms/step）
└── tests/
    └── test_grammar_fsm.py
```

#### 3. 核心实现细节
1. **自研轻量级约束层 + 主流服务引擎横向对比**：
   - 自研部分实现 JSON Schema → DFA/下推自动机状态转移，预构建 Vocab Trie/Bitmask 缓存（避免每步遍历全词表导致 CPU 成为 Decode 瓶颈）。
   - 服务引擎部分以 vLLM（Continuous Batching + `xgrammar`）为默认主路径，同时在 `engine_adapters.py` 中接入并对比 **SGLang（Jump-Forward Decoding 跳跃式填充固定 JSON 字段）**、**TGI（Outlines 引导生成）** 与 **TensorRT-LLM（Guided Decoding）** 的吞吐与语法约束开销。
2. **批内异构 Schema 支持**：同一 Batch 内 Request A 约束为工具调用 JSON，Request B 无约束自由生成，互不干扰。

#### 4. 验收标准（DoD）
- [ ] 1000 条复杂嵌套 Pydantic Schema 请求生成合法率达到 **100%**（无任何语法解析失败）。
- [ ] 实测并报告 Token 掩码计算引入的额外 ITL 开销（验证 CPU 预编译掩码缓存效果），并附上 vLLM / SGLang / TGI / TensorRT-LLM 四大引擎约束解码架构对比说明。

---

### Stage 6：推测解码与高级并行 → `p06_speculative_bench/`

#### 1. 第一性原理与数学模型
- **理论依据**：由于 Decode 受限于显存带宽而非算力，目标模型一次前向验证 $K+1$ 个 Token（$M=K+1$）的耗时，近似等于单独生成 $1$ 个 Token 的耗时。
- **期望加速比**：设草稿步开销系数为 $c$（草稿模型单步相对目标模型的耗时比），平均每轮接受长度为 $\mathbb{E}[\tau] = \frac{1 - \alpha^{K+1}}{1 - \alpha}$（$\alpha$ 为平均接受率），则：
  $$\text{Speedup} \approx \frac{1 + \mathbb{E}[\tau]}{1 + K \cdot c}$$
- **无偏拒绝采样（Rejection Sampling）**：若 $q(x) \le p(x)$ 直接接受；否则以概率 $p(x)/q(x)$ 接受，拒绝时从 $\text{norm}(\max(0, p - q))$ 重采样，严格保证输出分布与目标模型完全一致。

#### 2. 目录结构
```text
p06_speculative_bench/
├── README.md
├── spec_decode/
│   ├── target_draft_runner.py     # Draft-Target 协同推理循环与 KV 回滚（Rollback）机制
│   ├── rejection_sampler.py       # 无偏拒绝采样（Greedy & Stochastic 两种模式）
│   ├── medusa_eagle_sim.py        # 树状草稿验证（Tree Attention Mask）原型验证
│   └── parallelism_analyzer.py    # TP / PP / EP / Sequence Parallelism 通信量与显存建模
├── bench/
│   ├── acceptance_profiler.py     # 按任务类型（代码/摘要/对话）逐请求记录接受率 α 与加速比
│   └── bench_tp_vs_spec.py        # 单机双卡 TP / 量化目标模型实测对比
└── tests/
    └── test_rejection_sampling.py
```

#### 3. 核心实现细节
1. **KV Cache 精确回滚**：草稿模型提议 $K$ 个 token 后，目标模型一次验证并接受前 $m \le K$ 个，严格截断双方 KV Cache 中第 $m+1 \dots K$ 个废除槽位，防止状态污染。
2. **Medusa / EAGLE 与高级并行协同**：`medusa_eagle_sim.py` 实现多头草稿与基于特征外推的树状注意力验证（Tree Attention Mask），对比传统独立 3B 草稿模型的显存与接受率；`parallelism_analyzer.py` 建模张量并行（TP）、流水线并行（PP）、专家并行（EP）与长上下文序列并行（Ulysses/Ring 序列并行）的通信量及临界点。
3. **分场景接受率可观测性与自适应 $K$**：按请求记录 `proposed_tokens`、`accepted_tokens`、`acceptance_rate`、`wall_clock_speedup`，分析为何代码补全（$\alpha > 0.8$）显著快于高随机性创意写作，并根据滑动窗口接受率动态调节草稿步数 $K$。

#### 4. 验收标准（DoD）
- [ ] 通过统计检验验证：相同分布下的投机解码输出分布与目标模型原始采样零退化（Greedy 模式输出 100% 逐 token 对齐）。
- [ ] 完成至少 3 类任务（代码/结构化抽取/开放对话）的逐请求接受率日志与实测加速比报告。

---

### Stage 7：内核级优化 → `p07_triton_kernel_opt/`

#### 1. 第一性原理与数学模型
- **算子融合收益**：标准 PyTorch 执行 `RMSNorm + Residual` 或 `Attention` 时，每个独立算子都必须把中间张量写回 HBM 再由下一个内核读回。融合算子将整条计算链留在 **SRAM / 寄存器** 内完成，HBM 访问次数从 $2N$ 降到 $2$（只读输入、只写最终输出）。
- **FlashAttention-3 演进机制**：相比 FA-2，FA-3 针对 Hopper 及以上架构引入 **Producer-Consumer 异步 Warp 专业化（TMA 异步搬运与 WGMMA 异步矩阵乘流水重叠）**、**双阶段 Softmax 隐藏非矩阵乘单元延迟**，以及 **Block-wise FP8 块量化不相干处理（Incoherent Processing）**，大幅抬高实际 Tensor Core 利用率。
- **CUDA Graph**：消除 CPU 侧大量小 Kernel Launch Overhead（尤其在 Decode 小 Batch 下，Python 调度耗时可能超过 GPU 执行本身）。

#### 2. 目录结构
```text
p07_triton_kernel_opt/
├── README.md
├── kernels/
│   ├── triton_fused_rmsnorm.py    # Triton 融合 Residual + RMSNorm（支持 autotune）
│   ├── triton_flash_attn.py       # Triton Tiled Online-Softmax 融合注意力内核
│   ├── fa3_hopper_bench.py        # FlashAttention-3 (TMA/WGMMA/FP8) 特性验证与对比基准
│   └── cuda_graph_wrapper.py      # 静态形状池化 + CUDA Graph 捕获/回放封装
├── bench/
│   ├── compare_pytorch.py         # PyTorch Eager vs torch.compile vs Triton vs FA-2/FA-3 对比
│   └── ncu_bandwidth_audit.sh     # Nsight Compute 对比融合前后 dram__bytes.sum 下降幅度
├── docs/
│   └── kernel_teardown_draft.md   # 公开技术文章草稿（含 Roofline 与 NCU 实测图）
└── tests/
    └── test_triton_correctness.py
```

#### 3. 核心实现细节
1. **融合内核精度对齐**：所有 Triton 内核以 FP32 累加归约（如 RMSNorm 方差求和、Online Softmax `m_i, l_i` 维护），与 PyTorch FP32 参考实现对比 `atol/rtol` 通过严格单测。
2. **FlashAttention-3 对标分析**：在支持 Hopper (`sm_90`) 的机器上直接基准对比 `flash_attn_interface`（FA-3）与 Triton FA；若本机非 Hopper 架构，则运行 Triton 异步双缓冲原型并在 `fa3_hopper_bench.py` 中保留硬件指令（TMA/WGMMA）理论剖析与自动降级提示。
3. **NCU 带宽节省铁证与 CUDA Graph**：通过 `ncu` 真实抓取融合前后 DRAM 读写字节总量；针对 Decode 常见 Batch 桶（1, 2, 4, 8, 16, 32）预捕获 CUDA Graph，测算端到端延迟降幅。

#### 4. 验收标准（DoD）
- [ ] Triton 融合注意力与 RMSNorm 通过全尺寸随机张量数值精度测试，并完成 CUDA Graph 捕获加速验证。
- [ ] 产出一份包含 **NCU 真实 DRAM 字节对比 + FA-2/FA-3/Triton 架构对比 + Roofline 迁移图** 的公开技术拆解文章草稿。

---

### Stage 8：分布式与解耦推理 → `p08_pd_disaggregation/`

#### 1. 第一性原理与数学模型
- **物理矛盾**：同一张卡同时做 Prefill 和 Decode 会导致 **Chunked Prefill 抢占 Decode 引起 ITL 尖刺**，且让昂贵的计算卡（H100）在 Decode 阶段白白浪费算力、或者让带宽/性价比卡（L40S/RTX）在 Prefill 阶段卡死 TTFT。
- **P/D 分离条件**：只要 $\text{KV Transfer Time} = \frac{M_{\text{KV}}}{\text{BW}_{\text{RDMA/NVLink}}} \ll \text{Decode Time Saved}$，且能逐层流水线隐藏（Layer-wise KV Transfer），解耦架构即可同时优化 TTFT 与 ITL 并最大化集群整体 MFU。
- **MoE 专家并行（EP）解耦**：大型 MoE 模型在多节点下对 Prefill 池（大 Batch 吃满专家计算）与 Decode 池（All-to-All 通信极度敏感）需采用差异化的 TP/EP 切分策略（如 Prefill 高 TP + 低 EP，Decode 节点内 NVLink 高 EP 降低 All-to-All 尾延迟）。

#### 2. 目录结构
```text
p08_pd_disaggregation/
├── README.md
├── router/
│   ├── pd_coordinator.py          # 请求拆分：Prefill 池 → KV 句柄传递 → Decode 池
│   └── pd_ratio_solver.py         # 根据输入/输出长度分布求解最优 P:D 节点配比模型
├── transport/
│   ├── rdma_kv_channel.py         # NIXL / UCX / NCCL P2P KV 传输封装
│   ├── moe_ep_dispatch.py         # MoE 专家并行 All-to-All 路由与 NVLink/IB 通信开销建模
│   └── mock_rdma_sim.py           # 单机延迟/带宽注入仿真器（无多节点 InfiniBand 时使用）
├── deploy/
│   ├── prefill_worker.yaml        # 计算密集型节点（H100 配置模板）
│   └── decode_worker.yaml         # 内存/性价比节点（L40 配置模板）
└── bench/
    └── bench_colocated_vs_pd.py   # 同卡混部 vs P/D 分离的 TTFT/ITL SLO 达成率对比
```

#### 3. 核心实现细节
1. **双 Worker 异步交接协议**：
   - Client → Coordinator → Prefill Worker（计算首个 Token 并异步流式写出每层 KV）。
   - Prefill 完成后仅传递 `kv_metadata`（极小控制包）给 Decode Worker，Decode Worker 拉取或接收推入的 KV 块并接管后续自回归生成。
2. **MoE EP 与 P:D 动态配比求解器**：输入平均 Prompt 长度、生成长度、MoE 专家数/Top-k、硬件算力/NVLink/IB 带宽参数，自动给出推荐 P:D 实例比与最优 TP×EP 并行切分（如长输入重场景 2:1，长生成场景 1:3）。
3. **单机可复现仿真模式**：在单机双进程/双卡下注入真实 IB/RoCE 带宽模型（如 400Gbps = 50GB/s 扣除协议开销），准确模拟 KV 传输与 MoE All-to-All 通信耗时对 TTFT/ITL 的影响。

#### 4. 验收标准（DoD）
- [ ] 完成混部模式 vs P/D 分离模式的 TTFT/ITL P99 对比压测报告（证明消除 Prefill 干扰导致的 Decode 尾延迟尖刺）。
- [ ] 给出至少 3 种典型流量画像下的最优 P:D 比例与 MoE 专家并行（EP）通信拆解曲线。

---

### Stage 9：自动扩缩容、FinOps 与经济学 → `p09_keda_finops_scaler/`

#### 1. 第一性原理与数学模型
- **单位经济学公式**：
  $$\text{Cost per 1M Tokens} = \frac{\text{Instance Hourly Price (\$)} \times 10^6}{3600 \times \text{Effective Throughput (tokens/s)} \times \text{Utilization}}$$
- **队列扩缩容控制律**：相比传统 CPU/GPU 利用率滞后指标，**待处理 Token 队列深度（Pending Tokens / KV Cache Utilization）** 能直接反映未来几秒的 TTFT 违约风险。
- **冷启动与 Spot 风险**：权重加载耗时决定扩缩容反应极限；Spot 实例抢占通知（2 分钟预警）需要配合 **停止接收新请求 + 存量请求迁移/排空** 才不丢 SLO。

#### 2. 目录结构
```text
p09_keda_finops_scaler/
├── README.md
├── metrics_exporter/
│   └── token_queue_exporter.py    # 暴露 Prometheus 指标：pending_tokens / kv_cache_pct / ttft_p95
├── keda/
│   ├── scaledobject.yaml          # KEDA ScaledObject 声明（基于 PromQL 队列深度触发）
│   └── spot_drain_controller.py   # 监听中断信号 / 队列归零后的优雅排空（Graceful Drain）
├── finops/
│   ├── unit_economics.py          # 按租户核算 $/1M tokens、MFU、空闲浪费成本、Spot 省钱比
│   └── cold_start_mitigator.py    # 权重预热缓存（NVMe/RAM 镜像预加载策略）
└── bench/
    └── sim_diurnal_traffic.py     # 潮汐流量仿真：对比静态池 vs KEDA Spot 扩缩容账单与 SLO
```

#### 3. 核心实现细节
1. **基于 Token 深度而非请求数的指标**：一个 32K Prompt 请求等同于 32 个 1K 请求的预填充负载，Exporter 按**待处理 Token 总数**暴漏给 KEDA。
2. **优雅排空状态机**：缩容或收到 Spot 抢占事件时，节点切为 `DRAINING`（从路由摘除新流量，保留存量连接直到最后一个解码请求结束或迁移其 KV 状态）。
3. **FinOps 账本**：按租户追踪 Input/Output Token、实际占用 GPU 秒数与预算阈值，自动计算空转损耗。

#### 4. 验收标准（DoD）
- [ ] 完整 KEDA `ScaledObject` 与 Prometheus Exporter 可运行并触发 $0 \leftrightarrow N$（或 $1 \leftrightarrow N$）扩缩与优雅排空测试。
- [ ] 潮汐流量仿真输出清晰账单对比：静态常驻集群 vs KEDA + Spot 集群的 **总成本降幅** 与 **冷启动期 TTFT 违约率**。

---

### Stage 10：AI 网关、路由与可靠性 → `p10_semantic_gateway/`

#### 1. 第一性原理与数学模型
- **缓存经济学**：设语义缓存命中率为 $h$，缓存检索耗时 $T_{\text{cache}} \approx 5\text{ms}$，GPU 推理耗时 $T_{\text{gpu}} \approx 500\text{ms}$，则平均 TTFT 降为 $(1-h)T_{\text{gpu}} + h T_{\text{cache}}$，GPU 成本直降 $h$。
- **高风险边界**：语义相似度 $> 0.98$ 并非万能——含实时时间、私有上下文、严格随机数或不同 System Prompt 的请求必须隔离或绕过缓存（Cache Bypass Policy）。

#### 2. 目录结构
```text
p10_semantic_gateway/
├── README.md
├── gateway/
│   ├── main.py                    # FastAPI / Async 代理网关入口（OpenAI 兼容接口）
│   ├── semantic_cache.py          # 轻量嵌入模型 + FAISS/Qdrant/Redis 向量检索（阈值可配 >0.98）
│   ├── smart_router.py            # 复杂度分类器（简单路由 8B / 复杂路由 70B）+ 会话亲和路由
│   ├── reliability.py             # 令牌桶限流、熔断器、多上游 Fallback Chain
│   └── telemetry_middleware.py    # TTFT / ITL SLO 追踪与 Chaos 故障注入开关
├── bench/
│   ├── cache_precision_eval.py    # 误命中率（False Positive）与召回率评估（0.95 vs 0.98 vs 0.99）
│   └── chaos_test.py              # 注入上游超时/503/延迟抖动，验证回退链与熔断行为
└── tests/
    └── test_gateway_routing.py
```

#### 3. 核心实现细节
1. **智能体感知会话路由（Session-Aware Routing）**：基于 `session_id` 或前缀 Hash 的一致性哈希路由，最大化后端推理引擎的 Prefix Cache 命中率。
2. **双层缓存键**：`cache_namespace = hash(model + system_prompt + temperature==0)` + 向量相似度 $\ge 0.98$，避免不同系统指令串台。
3. **混沌工程接口**：内建受控故障注入标志（模拟上游 503、限流 429、高延迟），自动验证主节点 → 备节点 → 边缘降级链。

#### 4. 验收标准（DoD）
- [ ] 重复/语义等价请求在 $< 15\text{ms}$ 内直接返回且后端 GPU 零请求计数。
- [ ] 混沌测试（主上游宕机 503 + 高延迟）下，网关零报错崩溃，按 SLO 阈值自动切换备用模型或触发端侧回退信号。

---

### Stage 11：边缘推理与端侧服务 → `p11_edge_fallback/`

#### 1. 第一性原理与数学模型
- **端侧物理约束**：浏览器（WebGPU）、桌面端（Apple Silicon Unified Memory）与移动端（iOS Metal/CoreML、Android NPU/GPU）同样受 **内存带宽** 限制，且与 OS/GUI 共享物理内存。3B 参数 INT4/Q4_K_M 模型约占 $1.8 \sim 2.2\text{ GB}$，是端侧流畅运行（$> 20\text{ tok/s}$）与内存安全的黄金甜点。
- **韧性设计**：边缘不是要替代云端前沿模型，而是在 **云端 503/断网/超预算** 时保证核心功能降级可用（Graceful Degradation）。

#### 2. 目录结构
```text
p11_edge_fallback/
├── README.md
├── web_client/
│   ├── index.html                 # 极简聊天 & 状态面板（展示云端/边缘引擎实时切换）
│   ├── fallback_client.js         # 云端请求器 + 503/超时熔断触发 WebGPU 本地引擎
│   └── webgpu_worker.js           # 基于 WebLLM / Transformers.js (WebGPU) 加载 3B 量化模型
├── apple_mlx/
│   ├── mlx_server.py              # Apple Silicon MLX 3B-4bit 本地 OpenAI 兼容回退服务
│   ├── metal_memory_bench.py      # Apple Silicon 统一内存带宽利用率与 Metal 缓存调优剖析
│   └── llama_cpp_fallback.py      # 通用 Linux/Windows CPU/GPU llama.cpp 跨平台回退实现
├── mobile/
│   ├── MOBILE_EDGE_GUIDE.md       # 移动端推理选型与端云路由（iOS CoreML/Metal · Android ExecuTorch/MNN/llama.cpp）
│   └── mobile_quant_profile.py    # 面向手机 4GB/6GB 内存约束的 1.5B~3B 量化体积与首字延迟预算计算器
└── tests/
    └── test_503_fallback.py       # 自动化测试：Mock 网关返回 503，验证无缝切至本地推理
```

#### 3. 核心实现细节
1. **统一离线回退路由**：默认调用 Stage 10 AI 网关；当捕获 HTTP `503`、`429`、断网或 TTFT 超时（如 $> 3\text{s}$），自动切换至本地 WebGPU Worker（浏览器内）或本地 `MLX` / `llama.cpp` 守护进程。
2. **Apple Silicon 与移动端约束调优**：`metal_memory_bench.py` 针对统一内存架构分析 CPU↔GPU 零拷贝优势与系统内存峰值；`mobile/` 明确手机端热节流（Thermal Throttling）与后台保活内存预算。
3. **状态透明化**：界面和响应头明确标注 `x-inference-backend: cloud | webgpu-edge | mlx-edge | llama-cpp-edge`，让降级行为可观测、可审计。

#### 4. 验收标准（DoD）
- [ ] 浏览器内可通过 WebGPU（或本地 `llama.cpp`/MLX 服务）独立完成 3B 量化模型推理并测量端侧 tokens/s。
- [ ] 关停云端网关模拟 `503` 故障后，客户端自动在本地接管生成且无报错中断；输出覆盖 Apple Silicon 与移动端的端侧内存/带宽预算表。

---

### Stage 12：作品集、基准测试与公开拆解 → `p12_pareto_teardown/`

#### 1. 第一性原理与数学模型
- **没有单点最优，只有帕累托前沿（Pareto Frontier）**：
  - 低并发看 **TTFT & ITL**（单请求速度）；
  - 高并发看 **Throughput (tok/s/GPU)** 与 **Cost ($/1M tokens)**；
  - 任何宣称“全面最快”但隐藏并发度、上下文长度、量化精度或 SLO 约束的基准都是无效营销。
- **科学基准四要素**：固定硬件与驱动版本、真实生产分布（ShareGPT/长上下文合成）、Warmup 排除冷启动、同时报告延迟分位数（P50/P95/P99）与好吞吐（Goodput，即满足 TTFT/ITL SLO 的有效吞吐）。

#### 2. 目录结构
```text
p12_pareto_teardown/
├── README.md
├── engines/
│   ├── run_vllm.sh                # 标准化 vLLM 启动与参数固定脚本
│   ├── run_sglang.sh              # 标准化 SGLang (RadixAttention) 启动脚本
│   └── run_trtllm.sh              # 标准化 TensorRT-LLM 启动/Docker 运行脚本
├── benchmark_suite/
│   ├── workload_profiles.py       # 3 套标准负载（短对话 / 长上下文 RAG / 高并发 Agent JSON）
│   ├── sweep_concurrency.py       # 并发度扫描（1 → 128），自动采集 TTFT/ITL/吞吐/显存/功耗
│   └── pareto_plotter.py          # 自动绘制 3 条核心帕累托曲线（Cost vs TTFT vs Throughput）
├── reports/
│   ├── BENCHMARK_METHODOLOGY.md        # 可复现实验方法论（硬件/版本/种子/SLO 定义）
│   ├── TEARDOWN_VLLM_SGLANG_TRT.md     # 公开基准拆解文章（含数据表、帕累托图与根因分析）
│   └── SELF_HOSTED_CLUSTER_TEARDOWN.md # 自托管推理集群拆解（硬件选型、网络拓扑、月度 TCO vs 商业 API 盈亏平衡点）
└── tests/
    └── test_pareto_frontier.py    # 验证帕累托支配点筛选算法正确性
```

#### 3. 核心实现细节
1. **公平对照控制**：三套引擎（vLLM、SGLang、TensorRT-LLM）强制对齐同一权重、同一量化格式、同一最大上下文和同一随机种子数据集；若本机缺少其中某一引擎环境，脚本明确标记环境状态并提供 Docker 复现配方。
2. **Goodput 核算**：不仅画原始吞吐曲线，还按给定 SLO（如 `TTFT < 500ms, ITL < 50ms`）过滤出有效帕累托前沿，并换算为每百万 Token 美元成本。
3. **自托管集群拆解与一键复现**：结合 Stage 8/9 数据编写 `SELF_HOSTED_CLUSTER_TEARDOWN.md`（从单机 8 卡到 P/D 异构集群的 TCO 建模与商业 API 盈亏平衡线）；所有实验结果落盘为结构化 JSON + CSV + SVG/PNG 图表，任何读者按 `BENCHMARK_METHODOLOGY.md` 可直接复跑验证。

#### 4. 验收标准（DoD）
- [ ] 发布 **3 条完整的帕累托对比曲线**（负载一：通用对话；负载二：长上下文前缀复用；负载三：结构化输出高并发）。
- [ ] 完成两篇可公开传播的工程拆解报告：`TEARDOWN_VLLM_SGLANG_TRT.md`（引擎对比与根因）与 `SELF_HOSTED_CLUSTER_TEARDOWN.md`（自托管集群拓扑与 TCO 账本）。

---

## 三、分阶段实施路线与质量门禁

### 3.1 推荐推进顺序（避免过早陷入多机复杂度）

1. **Phase A · 物理与单卡内核底座（Stage 1 → Stage 2 → Stage 7）**
   - 先建立 Roofline 测量工具（Stage 1）、KV 数学验证器（Stage 2）和 Triton 融合内核能力（Stage 7），打通单卡硬件测量闭环，同时沉淀出 `common/telemetry/` 与 `common/roofline/`。
2. **Phase B · 显存、压缩与单机服务引擎（Stage 3 → Stage 4 → Stage 5 → Stage 6）**
   - 围绕单节点 GPU 构建三级 KV 卸载、FP4 量化校准、CFG 约束解码与投机解码测试框架。
3. **Phase C · 分布式、经济学与韧性系统（Stage 8 → Stage 9 → Stage 10 → Stage 11）**
   - 把单机引擎接入 P/D 分离、KEDA 队列扩缩容、语义缓存网关与 WebGPU/MLX 端侧回退，完成生产级闭环。
4. **Phase D · 科学对比与作品集收口（Stage 12）**
   - 用前三阶段沉淀的 `common/bench_harness/` 对 vLLM、SGLang、TensorRT-LLM 做统一帕累托基准拆解，形成最终求职/开源名片。

### 3.2 全局工程门禁（每个子项目合入前必检）

- **理论对齐**：每个 `README.md` 必须先写出数学公式或物理瓶颈假设，再贴实测命令与数据。
- **测试覆盖**：核心数学计算、状态机、采样逻辑与解析器必须有 `pytest` / C++ 单元测试。
- **不捏造基准**：实测数据必须附带执行环境（GPU 型号、CUDA/驱动版本、引擎版本、并发配置与运行时间戳），仿真模式结果必须在报告中显式标注 `[SIMULATED]`。
- **可复现性**：每个项目需包含一键运行脚本，且不把超大模型权重提交进 Git 仓库。
