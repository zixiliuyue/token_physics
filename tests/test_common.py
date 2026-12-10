"""common 公共基建单元测试。"""

import tempfile
import unittest
from pathlib import Path

from common.bench_harness import (
    RequestTrace,
    compute_cost_per_1m_tokens,
    compute_mfu,
    percentile,
    summarize_traces,
)
from common.hardware_profiles import get_profile, match_profile_by_name
from common.roofline import RooflinePoint, ceiling_tflops, diagnose_point, render_roofline_svg
from common.sim_cluster import VirtualRDMALink, VirtualWorkerNode
from common.telemetry import parse_ncu_csv, sample_gpu_snapshot


class TestCommonInfrastructure(unittest.TestCase):
    def test_rtx_5060_ti_profile_and_ridge(self) -> None:
        p = get_profile("rtx_5060_ti_16g")
        self.assertEqual(p.vram_gb, 16.0)
        self.assertEqual(p.compute_capability, "12.0")
        # 94.8 TFLOPS * 1000 / 448 GB/s ≈ 211.6 FLOP/Byte
        self.assertAlmostEqual(p.ridge_point_fp16, 94800.0 / 448.0, places=2)
        matched = match_profile_by_name("NVIDIA GeForce RTX 5060 Ti")
        self.assertEqual(matched, p)

    def test_roofline_diagnosis_and_svg(self) -> None:
        p = get_profile("rtx_5060_ti_16g")
        mem_pt = RooflinePoint("vector_copy", arithmetic_intensity=0.25, achieved_tflops=0.09)
        comp_pt = RooflinePoint("tiled_gemm", arithmetic_intensity=512.0, achieved_tflops=70.0)
        d1 = diagnose_point(p, mem_pt, precision="fp16")
        d2 = diagnose_point(p, comp_pt, precision="fp16")
        self.assertEqual(d1.bottleneck, "memory_bound")
        self.assertEqual(d2.bottleneck, "compute_bound")
        self.assertAlmostEqual(ceiling_tflops(p, 512.0, "fp16"), p.fp16_tensor_tflops)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "roofline.svg"
            svg = render_roofline_svg(p, [mem_pt, comp_pt], output_path=out)
            self.assertTrue(out.exists())
            self.assertIn("<svg", svg)
            self.assertIn("vector_copy", svg)

    def test_ncu_csv_parser_and_snapshot_fallback(self) -> None:
        sample_csv = (
            "==PROF== Connected\n"
            "Kernel Name,Duration (us),dram__bytes.sum,sm__sass_thread_inst_executed_op_ffma_pred_on.sum,sm__warps_active.avg.pct_of_peak_sustained_active\n"
            "bw_copy,100.0,\"40,000,000\",5000000,68.5\n"
        )
        metrics = parse_ncu_csv(sample_csv)
        self.assertEqual(len(metrics), 1)
        m = metrics[0]
        self.assertAlmostEqual(m.achieved_gbps, 400.0, places=1)
        self.assertAlmostEqual(m.sm_occupancy_pct, 68.5, places=1)
        snap = sample_gpu_snapshot(fallback_profile="rtx_5060_ti_16g")
        self.assertGreater(snap.total_mb, 15000.0)

    def test_bench_harness_metrics(self) -> None:
        self.assertEqual(percentile([10, 20, 30, 40], 50), 25.0)
        mfu = compute_mfu(active_params_billions=8.0, tokens_per_sec=100.0, gpu_peak_tflops=94.8)
        self.assertGreater(mfu, 0.01)
        cost = compute_cost_per_1m_tokens(hourly_cluster_cost_usd=0.35, effective_tokens_per_sec=100.0)
        self.assertAlmostEqual(cost, 0.35 / 360000.0 * 1e6, places=4)

        traces = [
            RequestTrace("r1", 128, 64, ttft_ms=120.0, itl_ms_list=[15.0, 18.0], total_latency_ms=1100.0),
            RequestTrace("r2", 128, 64, ttft_ms=800.0, itl_ms_list=[15.0, 18.0], total_latency_ms=1800.0),
        ]
        summary = summarize_traces(traces, wall_time_sec=2.0, hourly_cluster_cost_usd=0.35, ttft_slo_ms=500.0)
        self.assertEqual(summary.total_requests, 2)
        self.assertEqual(summary.slo_compliant_requests, 1)
        self.assertAlmostEqual(summary.goodput_rps, 0.5)

    def test_virtual_cluster_primitives(self) -> None:
        link = VirtualRDMALink("IB_400G", effective_bandwidth_gbps=45.0, base_latency_us=2.0)
        # 45 MB 在 45 GB/s 下传输耗时约 1 ms + 0.002 ms
        self.assertAlmostEqual(link.transfer_time_ms(45_000_000), 1.002, places=3)
        node = VirtualWorkerNode("d-0", role="decode", is_spot=True)
        node.mark_draining("spot_2min_warning")
        self.assertEqual(node.state, "DRAINING")


if __name__ == "__main__":
    unittest.main()
