# 公开基准拆解模板：vLLM vs SGLang vs TensorRT-LLM

> 注：本文件为工程拆解框架模板，待在目标 GPU（如 RTX 5060 Ti 16GB 或 H100）跑完 `sweep_concurrency.py` 真实 HTTP 采集后填入实测 JSON 数据表与 SVG 链接。

## 1. 负载一：短对话（Short Chat）
- **核心瓶颈**：小 Batch 受限于 Decode 显存带宽与 Kernel Launch 开销；大 Batch 受限于权重/算力平衡。
- **架构差异**：TensorRT-LLM 的 C++ In-flight Batching 与定制 GEMM 插件在极限高并发下往往略占优势。

## 2. 负载二：长上下文前缀复用（Long RAG Prefix）
- **核心瓶颈**：重复 Prefill 大段 System Prompt + RAG 文档导致 TTFT 飙升。
- **架构差异**：SGLang RadixAttention 树状前缀复用与 vLLM APC（Automatic Prefix Caching）决定了命中后能跳过多少 Prefill 计算量。

## 3. 负载三：高并发结构化输出（Agent JSON）
- **核心瓶颈**：逐 Token 词表掩码计算与固定 JSON Schema 字段的解码步数。
- **架构差异**：SGLang Jump-Forward Decoding 可跳过确定性 JSON 模板字符；vLLM + `xgrammar` 通过预编译自适应位掩码将单步 CPU 开销压到 sub-ms 级。
