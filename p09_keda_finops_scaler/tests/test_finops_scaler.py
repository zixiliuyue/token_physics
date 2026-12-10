"""Stage 9 KEDA 队列扩缩容、Spot 优雅排空与 FinOps 账本单元测试。"""

import unittest

from p09_keda_finops_scaler.bench.sim_diurnal_traffic import simulate_diurnal_finops
from p09_keda_finops_scaler.finops.cold_start_mitigator import estimate_cold_start_seconds
from p09_keda_finops_scaler.finops.unit_economics import FinOpsBillingEngine
from p09_keda_finops_scaler.keda.spot_drain_controller import SpotAutoscaleController
from p09_keda_finops_scaler.metrics_exporter.token_queue_exporter import (
    QueueTelemetryState,
    render_prometheus_metrics,
)


class TestStage9FinOpsScaler(unittest.TestCase):
    def test_prometheus_exporter_and_graceful_drain(self) -> None:
        prom = render_prometheus_metrics(QueueTelemetryState("qwen2.5-7b", 8192, 5, 72.5, 180.0))
        self.assertIn("inference_pending_tokens_total{model=\"qwen2.5-7b\"} 8192", prom)

        ctrl = SpotAutoscaleController(tokens_per_replica=4096, min_replicas=0, max_replicas=8)
        ctrl.reconcile(8192)
        self.assertEqual(len(ctrl.nodes), 2)
        # 两个节点都有存量请求，缩容时挑活跃最少的一个切为 DRAINING（不可强杀）
        ctrl.nodes[0].active_requests = 3
        ctrl.nodes[1].active_requests = 1
        ctrl.reconcile(4096)
        self.assertTrue(any(n.state == "DRAINING" for n in ctrl.nodes))
        # 存量排空后立即回收
        for n in ctrl.nodes:
            if n.state == "DRAINING":
                n.active_requests = 0
        res = ctrl.reconcile(4096)
        self.assertEqual(len(res["terminated"]), 1)

    def test_finops_budget_and_diurnal_savings(self) -> None:
        eng = FinOpsBillingEngine()
        eng.register_tenant("team_a", monthly_budget_usd=10.0)
        eng.record_usage("team_a", tokens=100000, gpu_seconds=3600.0, gpu_hourly_price=1.0)
        self.assertAlmostEqual(eng.tenants["team_a"].remaining_budget_usd, 9.0)

        self.assertLess(
            estimate_cold_start_seconds(14.0, "pinned_ram_snapshot"),
            estimate_cold_start_seconds(14.0, "remote_s3_cold"),
        )
        sim = simulate_diurnal_finops()
        self.assertGreater(sim["cost_savings_pct"], 50.0)
        self.assertEqual(sim["end_of_day_replicas"], 0)


if __name__ == "__main__":
    unittest.main()
