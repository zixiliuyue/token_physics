# Stage 8：分布式与解耦推理 (`p08_pd_disaggregation`)

> **第一性原理**：Prefill（计算密集）和 Decode（带宽密集）的物理属性截然相反。混在一张卡上运行会导致长 Prefill 抢占 Decode 引发 ITL 尾延迟尖刺；将它们分离到计算型资源池与带宽型资源池并通过 RDMA 异步传 KV，能同时拉满 MFU 与 SLO 达成率。

---

## 学习目标 & 前置依赖

1. **P/D 物理隔离调度**：实现 Prefill Pool → KV 元数据交接 → Decode Pool 的解耦流，实证消除 ITL P99 尖刺。
2. **P:D 最优比例求解器**：根据输入/输出长度分布、目标 RPS 与 RDMA 带宽自动求解最优 Prefill:Decode 节点比。
3. **MoE 专家并行（EP）与单机 RDMA 仿真**：建模多节点 MoE All-to-All 通信开销，并通过本地 TCP 环回仿真跨机传输抖动。
4. **前置**：Stage 2（Prefill/Decode 物理差异）。

---

## 解耦架构与单机/集群双模设计

```text
  Client ──► PDDisaggregatedCoordinator
                 │
                 ├──► [Prefill Pool: H100]  算完首字后异步推 KV
                 │          │
                 │          ▼ (RDMA 400G IB / Layer-wise Overlap，仅暴露 15% 尾传输)
                 └──► [Decode Pool: L40S]   专心稳态解码（零 Prefill 插队毛刺！）
```

---

## 目录与文件职责

```text
p08_pd_disaggregation/
├── router/
│   ├── pd_coordinator.py            # 同卡混部（ITL 尖刺）vs P/D 分离对比调度器
│   └── pd_ratio_solver.py           # 结合算力/带宽/价格求解最优 P:D 节点数量
├── transport/
│   ├── rdma_kv_channel.py           # NIXL/IB 通道与逐层流水线重叠耗时计算
│   ├── moe_ep_dispatch.py           # 多节点 MoE 专家并行 All-to-All 字节与延迟建模
│   └── mock_rdma_sim.py             # 本地 Socket/TCP 环回链路抖动实测仿真器
├── deploy/
│   ├── prefill_worker.yaml          # K8s H100 Prefill Worker (NixlConnector producer)
│   └── decode_worker.yaml           # K8s L40S Decode Worker (NixlConnector consumer)
├── bench/bench_colocated_vs_pd.py   # 混部 vs P/D 分离的 ITL P99 与 Goodput 对比脚本
└── tests/test_pd_disaggregation.py  # SLO 改善、配比求解、MoE EP 与 RDMA 传输单测
```

---

## 运行方式

```bash
# 对比同卡混部与 P/D 分离集群的 ITL P99 与 Goodput（单机可直接运行）
PYTHONPATH=. python3 p08_pd_disaggregation/bench/bench_colocated_vs_pd.py
```

---

## 量化验收标准（DoD）与动手挑战

- [ ] `bench_colocated_vs_pd.py` 证明 P/D 分离模式下 `pd_itl_p99_ms` 显著低于混部模式 `colocated_itl_p99_ms`。
- [ ] 使用 `solve_pd_ratio` 验证长输入短输出（RAG）与短输入长输出（代码生成）下的不同 P:D 配比变化。
- **挑战**：把 `mock_rdma_sim.py` 改为两个独立 Python 子进程通过本地 `127.0.0.1` 真正跨进程发送 64MB KV 字节块并测算反序列化吞吐。
