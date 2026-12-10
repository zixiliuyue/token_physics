# 自托管推理集群拆解：硬件选型、网络拓扑与 TCO 盈亏平衡

## 1. 三档典型自托管拓扑
| 规模档位 | 节点配置 | 互联网络 | 适用场景 |
| :--- | :--- | :--- | :--- |
| **个人/边缘工作站** | 1× RTX 5060 Ti 16GB (`sm_120`) | PCIe 5.0 | 3B~8B FP4/INT4 本地开发、约束解码与离线回退 |
| **中小团队高性价比节点** | 4×~8× L40S 48GB 或 4090/5090 | PCIe + 高速以太 | 中等并发 70B INT4/FP8 服务 |
| **大规模 P/D 分离集群** | Prefill 池 (H100 SXM) + Decode 池 (L40S) | NVLink 域内 + 400G IB/RoCE RDMA | 超高并发 Agent、长上下文 RAG 与严苛 ITL SLO |

## 2. 月度 TCO vs 商业 API 盈亏平衡核算
使用 `common/bench_harness/metrics.py` 中的 `compute_cost_per_1m_tokens` 公式，结合 Stage 9 的 KEDA + Spot 潮汐利用率，只有当集群有效平均利用率超过盈亏阈值（通常 $\ge 35\%\sim 45\%$）时，自托管推理成本才稳定低于商业 API。
