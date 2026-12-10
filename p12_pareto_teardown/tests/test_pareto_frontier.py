"""Stage 12 帕累托前沿筛选、SVG 绘制与 3 套负载基准单元测试。"""

import tempfile
import unittest
from pathlib import Path

from p12_pareto_teardown.benchmark_suite.pareto_plotter import (
    EngineBenchmarkPoint,
    compute_pareto_frontier,
)
from p12_pareto_teardown.benchmark_suite.sweep_concurrency import run_all_pareto_sweeps


class TestStage12ParetoFrontier(unittest.TestCase):
    def test_pareto_dominance_filtering(self) -> None:
        pts = [
            EngineBenchmarkPoint("A", 1, ttft_p95_ms=50.0, throughput_tps=100.0, cost_per_1m_usd=1.0),
            # 被 A 严格支配（更慢、更贵、吞吐更低）
            EngineBenchmarkPoint("B_dominated", 1, ttft_p95_ms=80.0, throughput_tps=80.0, cost_per_1m_usd=1.5),
            # 非支配解：TTFT 稍高但吞吐更高且更便宜
            EngineBenchmarkPoint("C_optimal", 16, ttft_p95_ms=120.0, throughput_tps=500.0, cost_per_1m_usd=0.3),
        ]
        frontier = compute_pareto_frontier(pts)
        names = [p.engine for p in frontier]
        self.assertEqual(names, ["A", "C_optimal"])
        self.assertNotIn("B_dominated", names)

    def test_three_workload_sweeps_generate_svgs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            summary = run_all_pareto_sweeps(out_dir=Path(tmp))
            self.assertEqual(len(summary), 3)
            for w in ("short_chat", "long_rag_prefix", "agent_structured_json"):
                self.assertIn(w, summary)
                self.assertTrue((Path(tmp) / f"pareto_{w}.svg").exists())


if __name__ == "__main__":
    unittest.main()
