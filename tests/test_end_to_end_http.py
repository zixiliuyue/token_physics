"""Pillar 2 新增评测、HTTP 网关联调、SSE 压测与环回 RDMA 集成测试。"""

import json
import threading
import unittest
import urllib.error
import urllib.request

from p04_fp4_quant_pipeline.quant.ppl_evaluator import evaluate_sliding_window_nll
from p05_constrained_decoder.bench.overhead_bench import run_overhead_benchmark
from p08_pd_disaggregation.transport.mock_rdma_sim import run_loopback_kv_transfer
from p10_semantic_gateway.bench.cache_precision_eval import evaluate_cache_thresholds
from p10_semantic_gateway.gateway.main import AIGateway, create_http_server
from p12_pareto_teardown.benchmark_suite.sweep_concurrency import sweep_live_openai_endpoint


class TestEndToEndPipelines(unittest.TestCase):
    def test_ppl_overhead_rdma_and_cache_precision(self) -> None:
        ppl = evaluate_sliding_window_nll([0.5, 0.5, 0.5], baseline_ppl=1.8)
        self.assertAlmostEqual(ppl.perplexity, 2.0, places=3)

        ov = run_overhead_benchmark(steps=20)
        self.assertIn("avg_mask_and_pack_ms_per_step", ov)

        rdma = run_loopback_kv_transfer(payload_bytes=256 * 1024)
        self.assertEqual(rdma.bytes_transferred, 256 * 1024)
        self.assertGreater(rdma.effective_gbps, 0.0)

        thresh_rows = evaluate_cache_thresholds()
        row_98 = [r for r in thresh_rows if r["threshold"] == 0.98][0]
        self.assertEqual(row_98["false_positives"], 0)

    def test_live_http_gateway_503_toggle_and_pareto_sweep(self) -> None:
        gw = AIGateway()
        srv = create_http_server("127.0.0.1", 0, gateway=gw)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            url = f"http://127.0.0.1:{port}/v1/chat/completions"
            # 1. 正常请求命中主云并由 Stage 12 压测客户端真实打通
            pt = sweep_live_openai_endpoint(url, "qwen2.5-7b", "gateway-sim", concurrency=2, num_requests=4)
            self.assertGreater(pt.throughput_tps, 0.0)

            # 2. 开启 Chaos 503，验证返回 HTTP 503 触发客户端边缘回退
            toggle_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/chaos/toggle-503",
                data=json.dumps({"enabled": True}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(toggle_req, timeout=3.0) as r:
                self.assertTrue(json.loads(r.read().decode("utf-8"))["chaos_force_503"])

            chat_req = urllib.request.Request(
                url,
                data=json.dumps({"model": "qwen2.5-7b", "messages": [{"role": "user", "content": "hi"}]}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(chat_req, timeout=3.0)
            self.assertEqual(ctx.exception.code, 503)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
