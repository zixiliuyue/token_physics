# Stage 9：自动扩缩容、FinOps 与经济学 (`p09_keda_finops_scaler`)

> **第一性原理**：空闲 GPU 每一秒都在烧钱。把推理当作单位经济学问题——用 **待处理 Token 队列深度** 取代滞后的 GPU 利用率触发 KEDA 扩缩容、用 Spot 实例配合 **优雅排空（Graceful Drain）** 防断连、按租户追踪 `$/1M tokens`，才能在生产中守住毛利。

---

## 学习目标 & 前置依赖

1. **队列驱动扩缩容**：向 Prometheus 暴露 `inference_pending_tokens_total` 与 `kv_cache_utilization_pct` 驱动 KEDA `ScaledObject`。
2. **Spot 优雅排空状态机**：收到缩容或 Spot 2 分钟回收通知时切入 `DRAINING`（停止接新请求、保护存量生成完成再销毁）。
3. **单位经济学与冷启动缓解**：对比远端 S3 冷拉 vs 本地 NVMe/RAM 快照冷启动耗时，核算 24h 潮汐流量成本降幅。
4. **前置**：Stage 8 集群部署理念。

---

## Spot 扩缩容与优雅排空状态机

```text
  待处理 Token 上升 ──► KEDA 扩容 ──► [READY Spot 节点] ──► 队列归零 / 收到 Spot 抢占预警
                                              │
                                              ▼
                                      [DRAINING 状态] (从负载均衡摘除，等存量 active_requests==0)
                                              │
                                              ▼
                                      [TERMINATED 销毁] (零丢包 + 零空闲烧钱)
```

---

## 目录与文件职责

```text
p09_keda_finops_scaler/
├── metrics_exporter/token_queue_exporter.py  # 渲染 Prometheus 文本指标（pending_tokens/kv/ttft_p95）
├── keda/
│   ├── scaledobject.yaml                     # KEDA ScaledObject 声明（0~16 副本弹性伸缩）
│   └── spot_drain_controller.py              # SpotAutoscaleController 缩容与抢占排空状态机
├── finops/
│   ├── unit_economics.py                     # FinOpsBillingEngine 按租户核算 GPU 秒数与预算告警
│   └── cold_start_mitigator.py               # S3 冷拉 vs NVMe 缓存 vs RAM 快照冷启动耗时估算
├── bench/sim_diurnal_traffic.py              # 24 小时潮汐流量对比静态常驻 vs KEDA+Spot 账单
└── tests/test_finops_scaler.py               # Exporter 格式、不强杀存量节点、潮汐省钱比单测
```

---

## 运行方式

```bash
# 运行 24 小时潮汐流量 FinOps 成本对比仿真
PYTHONPATH=. python3 p09_keda_finops_scaler/bench/sim_diurnal_traffic.py
```

---

## 量化验收标准（DoD）与动手挑战

- [ ] `test_prometheus_exporter_and_graceful_drain` 验证活跃节点缩容时进入 `DRAINING` 不强杀，请求清空后自动回收。
- [ ] `sim_diurnal_traffic.py` 证明在典型白天高峰/夜间低谷潮汐下，KEDA + Spot 相对静态峰值集群节省 `> 50%` 成本且夜间自动缩至 `0` 实例。
- **挑战**：给 `token_queue_exporter.py` 加上 `http.server` `/metrics` 端点并接入本地 Prometheus + Grafana 看板。
