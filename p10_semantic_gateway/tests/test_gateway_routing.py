"""Stage 10 语义缓存（>98%）、智能路由、限流熔断与混沌测试单元测试。"""

import unittest

from p10_semantic_gateway.bench.chaos_test import run_chaos_suite
from p10_semantic_gateway.gateway.main import AIGateway
from p10_semantic_gateway.gateway.reliability import TokenBucketRateLimiter
from p10_semantic_gateway.gateway.semantic_cache import SemanticCache


class TestStage10SemanticGateway(unittest.TestCase):
    def test_semantic_cache_98pct_hit_and_namespace_isolation(self) -> None:
        cache = SemanticCache(similarity_threshold=0.98)
        cache.put("How does FlashAttention save HBM bandwidth?", "It tiles QKV in SRAM.", model="qwen7b", system_prompt="sysA")

        # 完全一致或高度等价请求命中缓存
        hit = cache.lookup("How does FlashAttention save HBM bandwidth?", model="qwen7b", system_prompt="sysA")
        self.assertIsNotNone(hit)
        self.assertGreaterEqual(hit[1], 0.98)

        # 不同 System Prompt 命名空间必须隔离，禁止串台
        isolated = cache.lookup("How does FlashAttention save HBM bandwidth?", model="qwen7b", system_prompt="sysB")
        self.assertIsNone(isolated)

        # 实时查询必须旁路缓存
        bypassed = cache.lookup("What is the current time right now?", model="qwen7b", system_prompt="sysA")
        self.assertIsNone(bypassed)

    def test_rate_limiter_and_chaos_fallback(self) -> None:
        limiter = TokenBucketRateLimiter(rate_per_sec=1.0, capacity=2.0)
        self.assertTrue(limiter.allow(now=0.0))
        self.assertTrue(limiter.allow(now=0.0))
        self.assertFalse(limiter.allow(now=0.0))

        chaos = run_chaos_suite()
        self.assertTrue(chaos["first_gpu_touched"])
        self.assertEqual(chaos["second_cache_backend"], "semantic-cache")
        self.assertFalse(chaos["second_gpu_touched"])
        self.assertEqual(chaos["degraded_backend"], "fallback-backup")
        self.assertEqual(chaos["total_outage_status"], 503)

    def test_session_affinity_consistent_hashing(self) -> None:
        gw = AIGateway()
        d1 = gw.router.route("optimize cuda kernel", session_id="agent-sess-99")
        d2 = gw.router.route("optimize cuda kernel again", session_id="agent-sess-99")
        self.assertEqual(d1.backend_worker, d2.backend_worker)
        self.assertEqual(d1.target_tier, "frontier_70b")


if __name__ == "__main__":
    unittest.main()
