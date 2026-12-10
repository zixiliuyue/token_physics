# Stage 9: 自动扩缩容、FinOps 与经济学 (`p09_keda_finops_scaler`)

实现基于待处理 Token 队列深度的 Prometheus Exporter、KEDA `ScaledObject` 声明、Spot 竞价实例优雅排空控制器（Graceful Drain）、冷启动缓解策略，以及按租户的每 Token 单位经济学账本。

```bash
python3 p09_keda_finops_scaler/bench/sim_diurnal_traffic.py
```
