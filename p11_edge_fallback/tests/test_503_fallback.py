"""Stage 11 503 边缘回退、Apple Silicon MLX 估算与移动端预算单元测试。"""

import unittest

from p10_semantic_gateway.gateway.main import AIGateway
from p11_edge_fallback.apple_mlx.metal_memory_bench import estimate_mlx_decode_tps
from p11_edge_fallback.apple_mlx.mlx_server import call_with_edge_fallback
from p11_edge_fallback.mobile.mobile_quant_profile import evaluate_mobile_budget


class TestStage11EdgeFallback(unittest.TestCase):
    def test_cloud_503_triggers_local_edge_fallback(self) -> None:
        gw = AIGateway()

        def broken_cloud(p: str):
            def fail(_x: str) -> str:
                raise RuntimeError("503")
            return gw.handle_chat(p, upstreams=[("primary-cloud", fail), ("fallback-backup", fail)])

        res = call_with_edge_fallback(
            "summarize offline",
            cloud_fn=broken_cloud,
            local_edge_fn=lambda p: f"[local-3b-q4] {p}",
        )
        self.assertTrue(res.fallback_triggered)
        self.assertIn("edge", res.backend_header)
        self.assertIn("local-3b-q4", res.text)

    def test_apple_mlx_and_mobile_budgets(self) -> None:
        tps = estimate_mlx_decode_tps("m3_max_64g", model_size_gb=1.9)
        self.assertGreater(tps, 100.0)
        b4 = evaluate_mobile_budget(4.0, model_weights_gb=1.85)
        b8 = evaluate_mobile_budget(8.0, model_weights_gb=1.85)
        self.assertFalse(b4.fits_safely)
        self.assertTrue(b8.fits_safely)


if __name__ == "__main__":
    unittest.main()
