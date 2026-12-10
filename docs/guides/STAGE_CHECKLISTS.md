# 12 阶段通关自检清单与面试追问拆解

> 每个阶段完成代码实测后，对照以下自检项与高频面试追问，检验自己是否真正从“调包者”进化为“推理系统工程师”。

---

## Stage 1 · 硅片物理与 Roofline (`p01`)
- [ ] 已在 5060 Ti 实测 `p01_roofline_bench --csv`，测出真实 GDDR7 带宽（目标 $\ge 350\text{ GB/s}$）与 WMMA FP16 Tensor 算力。
- [ ] **面试追问**：*为什么同样在 H100 上，Prefill 利用率很高而 Decode 往往连 10% MFU 都不到？*
  - **要点**：Prefill 一次处理 $M = B \cdot S$ 个 token，权重从 HBM 读入一次可被复用上千次，算术强度 $> I^*$（Compute-bound）；Decode 每次 $M = B$ 很小，仍需读取整张权重矩阵，算术强度 $\approx 2B$（Memory-bound）。

## Stage 2 · Transformer KV 剖析 (`p02`)
- [ ] 能脱口而出 $2 \cdot L \cdot n_{kv} \cdot d_{head} \cdot S \cdot B \cdot \text{bytes}$ 并心算 70B 128K FP16 KV 占用（**40 GiB**）。
- [ ] **面试追问**：*GQA 相比 MHA 省了多少 KV 显存？长上下文下为什么还必须配 FlashAttention？*
  - **要点**：Llama-3-70B $64Q / 8KV$ 将 KV 压缩为 $1/8$（320 GiB → 40 GiB）；但朴素注意力的 $S \times S$ 分数矩阵随 $S^2$ 爆炸，必须用 FlashAttention Online Softmax 压回 $O(S)$。

## Stage 3 · 分级 KV 卸载 (`p03`)
- [ ] 实测 `p03_async_dma_bench` 对比 Pageable vs Pinned 带宽，并跑通 GPU → CPU → NVMe 零阻塞恢复测试。
- [ ] **面试追问**：*把冷 KV 块卸载到 NVMe SSD 时，如何保证不卡死正在生成的 Decode 步？*
  - **要点**：独立 DMA CUDA Stream + `cudaHostAlloc` 锁页内存 + 后台线程池异步预取；未就绪请求先让出调度步，配合 Chunked Prefill 保护活跃请求 ITL P99。

## Stage 4 · 大规模量化 (`p04`)
- [ ] 实测 `p04_fp4_gemv_bench` 对比 `uint4` 向量化 FP4 GEMV 与 FP16 基线加速比。
- [ ] **面试追问**：*为什么 FP4/INT4 必须做 Group-wise Scaling，且为什么对 Decode 加速明显而对大 Batch Prefill 收益变小？*
  - **要点**：离群值拉大整体 Scale 会吞噬 4-bit 有限精度；Decode 受显存带宽限制，读取字节减至 $1/4$ 直接换算加速，而大 Batch Prefill 受算力限制，除非硬件具备原生 FP4 Tensor Core。

## Stage 5 · 连续批处理与约束解码 (`p05`)
- [ ] 验证 `schema_compliance_eval.py` 随机干扰 logits 下 100% 合法 JSON 输出，并实测 `p05_bitmask_bench`。
- [ ] **面试追问**：*为什么约束解码不能靠“生成完正则失败再重试”，以及怎么避免 15 万词表掩码成为 CPU 瓶颈？*
  - **要点**：重试浪费 GPU 算力且无法保证一定收敛；工程上预编译状态机转移表缓存成紧凑 `uint32` 位图（体积降 32 倍），由 GPU 内核原地置 `-inf`。

## Stage 6 · 投机解码与并行 (`p06`)
- [ ] 验证随机拒绝采样统计分布零退化测试，对比代码任务与创意写作接受率差异。
- [ ] **面试追问**：*投机解码怎么保证输出分布和原模型一模一样？被拒绝后 KV Cache 怎么处理？*
  - **要点**：$q(x)\le p(x)$ 必接受，否则按 $p(x)/q(x)$ 接受并从 $\text{norm}(\max(0, p-q))$ 重采样；拒绝后必须精确回滚草稿与目标双方被废除的末尾 KV 槽位。

## Stage 7 · 内核级优化 (`p07`)
- [ ] 对比 PyTorch Eager、Triton 与 `float4` 手写 CUDA 融合 RMSNorm 延迟与 DRAM 字节节省。
- [ ] **面试追问**：*FlashAttention-3 相比 FA-2 在 Hopper 架构上到底快在哪里？*
  - **要点**：引入 TMA 异步硬件搬运与 WGMMA 异步矩阵乘的 Producer-Consumer Warp 专业化流水重叠，并结合双阶段 Softmax 与分块 FP8 不相干处理。

## Stage 8 · P/D 分离集群 (`p08`)
- [ ] 用 `pd_ratio_solver.py` 与 `bench_colocated_vs_pd.py` 证明分离后消除 ITL P99 尖刺。
- [ ] **面试追问**：*什么时候 P/D 分离反而不如混部划算？*
  - **要点**：当 Prompt 极短、RDMA 网络带宽太低且无法逐层流水隐藏 KV 传输开销时，KV 跨机传输延迟会抵消分离收益。

## Stage 9 · KEDA 与 FinOps (`p09`)
- [ ] 跑通潮汐流量仿真与 Spot 抢占优雅排空状态机，算出省钱比与冷启动权衡。
- [ ] **面试追问**：*为什么 GPU 利用率（GPU-Util）不适合直接用来做大模型扩缩容指标？*
  - **要点**：自回归推理常因小 Batch 显存受限或同步阻塞呈现虚高/剧烈抖动；按待处理 Token 队列深度（`pending_tokens`）与 KV 池使用率才能准确提前预警 TTFT 违约。

## Stage 10 · 语义网关与可靠性 (`p10`)
- [ ] 跑通 `test_live_http_gateway_503_toggle_and_pareto_sweep` 与不同相似度阈值误命中对比。
- [ ] **面试追问**：*语义缓存为什么默认设 >98% 还不够，还需要做哪些防串台护栏？*
  - **要点**：必须按 `model + system_prompt` 做命名空间隔离，并对高采样温度、含实时时间/随机数/私有上下文的请求强制旁路缓存。

## Stage 11 · 边缘推理与 503 回退 (`p11`)
- [ ] 用浏览器打开 `web_client/index.html` 联调 Stage 10 网关，勾选模拟 503 验证自动切换本地接管。
- [ ] **面试追问**：*手机和浏览器为什么普遍选 1.5B~3B 4-bit 模型作为边缘甜点？*
  - **要点**：受统一内存带宽与 OS 内存强杀限制（如 iOS Jetsam 仅容忍约 40% RAM），3B Q4 (~1.9GB) 既能维持流畅吞吐，又能防止系统杀进程。

## Stage 12 · 帕累托基准与拆解 (`p12`)
- [ ] 在 5060 Ti 跑出 vLLM vs SGLang 真实对比并填充 `TEARDOWN_VLLM_SGLANG_TRT.md`。
- [ ] **面试追问**：*为什么不能只贴一张“吞吐量最高”的柱状图？*
  - **要点**：没有 SLO（TTFT/ITL 约束）的吞吐毫无意义；必须画出 Goodput 与 Cost vs TTFT vs Throughput 帕累托前沿，才能看清引擎在不同并发与前缀场景下的真实边界。
