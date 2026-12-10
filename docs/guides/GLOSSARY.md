# 推理工程核心术语与指标词典

| 术语 / 缩写 | 全称 | 工程定义与物理/业务意义 |
| :--- | :--- | :--- |
| **TTFT** | Time To First Token | 从发出请求到收到第 1 个输出 Token 的耗时，主要由队列等待 + Prefill +（若 P/D 分离）KV 传输决定 |
| **ITL / TPOT** | Inter-Token Latency / Time Per Output Token | 解码阶段相邻两个生成 Token 之间的平均或 P95/P99 间隔，直接决定流式打字机手感 |
| **Goodput** | SLO-Compliant Throughput | 在满足指定 TTFT 与 ITL SLO 门槛前提下的有效吞吐量（RPS 或 tok/s），比裸吞吐更有商业价值 |
| **MFU** | Model FLOPs Utilization | 实际有效算力吞吐占硬件理论峰值算力的比例（推理近似 $2 N_{\text{active}} \cdot \text{TPS} / \Pi_{\text{peak}}$） |
| **Ridge Point** | 屋顶线拐点 $I^*$ | 硬件峰值算力与显存带宽的比值；算术强度低于此值为 Memory-bound，高于则为 Compute-bound |
| **GQA / MQA** | Grouped / Multi-Query Attention | 多个 Query 头共享一组 KV 头，成倍压缩 KV Cache 显存与 Decode 带宽压力 |
| **PagedAttention** | 分页注意力 | 将变长请求的 KV Cache 切分为固定大小的物理块，通过逻辑页表映射消除外部显存碎片 |
| **Prefix Caching** | 前缀缓存（如 APC / RadixAttention） | 对相同 System Prompt / RAG 文档前缀的 KV 块哈希复用，跳过重复 Prefill |
| **Chunked Prefill** | 分块预填充 | 把超长 Prompt 切成固定 Token 预算片段与 Decode 请求混批调度，避免长预填充阻塞在线解码 |
| **Continuous Batching** | 迭代级连续批处理 | 每步 Decode 结束立即释放 `<EOS>` 请求槽位并塞入新请求，消除 Static Batching 尾随 Padding |
| **SmoothQuant / AWQ / GPTQ** | 激活平滑 / 激活感知 / 二阶误差量化 | 通过通道缩放或 Hessian 补偿缓解权重/激活离群点造成的低比特掉点 |
| **NVFP4 / E2M1** | 4-bit 浮点微缩放格式 | 1 位符号 + 2 位指数 + 1 位尾数配合分组缩放因子，Blackwell 架构原生硬件支持 |
| **CFG / Bitmask Decoding** | 语法约束与位掩码解码 | 编译状态机生成词表合法位图并在 GPU 上原地把非法 Logits 置 `-inf`，保证 100% 合法结构化输出 |
| **Speculative Decoding** | 投机解码（Draft-Target / Medusa / EAGLE） | 利用 Decode Memory-bound 特性，小草稿提议多个 Token 由大模型单步并行验证 |
| **P/D Disaggregation** | 预填充/解码分离架构 | 把计算密集型 Prefill（如 H100）与内存受限型 Decode（如 L40）物理拆池，通过 RDMA 传递 KV |
| **KEDA ScaledObject** | Kubernetes 事件驱动扩缩器 | 按 `pending_tokens` 等队列指标实现 Spot GPU 弹性扩缩与优雅排空（Graceful Drain） |
