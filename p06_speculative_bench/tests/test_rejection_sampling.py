"""Stage 6 投机解码无偏性、KV 回滚、树状掩码与并行度单元测试。"""

import random
import unittest
from collections import Counter

from p06_speculative_bench.bench.acceptance_profiler import run_acceptance_profile
from p06_speculative_bench.spec_decode.medusa_eagle_sim import (
    DraftTreeNode,
    build_tree_attention_mask,
)
from p06_speculative_bench.spec_decode.parallelism_analyzer import estimate_parallelism_overhead
from p06_speculative_bench.spec_decode.rejection_sampler import verify_draft_tokens


class TestStage6SpeculativeDecoding(unittest.TestCase):
    def test_stochastic_rejection_sampling_preserves_target_distribution(self) -> None:
        """统计学核心验证：无论草稿分布 q 多差，拒绝采样还原后的分布必须严格收敛到目标分布 p。"""
        p = [0.2, 0.5, 0.3]
        q = [0.7, 0.2, 0.1]
        rng = random.Random(123)
        counts: Counter[int] = Counter()
        trials = 12000

        for _ in range(trials):
            draft_tok = rng.choices([0, 1, 2], weights=q, k=1)[0]
            res = verify_draft_tokens([draft_tok], [q], [p, p], greedy=False, rng=rng)
            # 第 0 个输出 token 严格服从 p
            counts[res.accepted_tokens[0]] += 1

        for idx, target_p in enumerate(p):
            empirical = counts[idx] / trials
            self.assertLess(abs(empirical - target_p), 0.02)

    def test_greedy_mode_always_matches_target_argmax(self) -> None:
        res = verify_draft_tokens(
            draft_tokens=[0, 2],
            draft_probs_list=[[0.9, 0.1, 0.0], [0.1, 0.1, 0.8]],
            target_probs_list=[[0.8, 0.2, 0.0], [0.1, 0.7, 0.2], [0.0, 0.0, 1.0]],
            greedy=True,
        )
        self.assertEqual(res.num_draft_accepted, 1)
        self.assertEqual(res.accepted_tokens, [0, 1])

    def test_medusa_tree_mask_and_parallelism(self) -> None:
        nodes = [
            DraftTreeNode(0, 10, -1),
            DraftTreeNode(1, 11, 0),
            DraftTreeNode(2, 12, 0),
        ]
        mask = build_tree_attention_mask(nodes)
        # 兄弟节点 1 与 2 相互不可见，但都可见根节点 0
        self.assertEqual(mask[1], [1, 1, 0])
        self.assertEqual(mask[2], [1, 0, 1])

        est = estimate_parallelism_overhead(140.0, 40.0, hidden_size=8192, tp_size=4, sp_size=2)
        self.assertEqual(est.world_size, 8)
        self.assertEqual(est.kv_per_gpu_gb, 5.0)

    def test_acceptance_profiler(self) -> None:
        prof = run_acceptance_profile()
        self.assertGreater(
            prof["code_completion"]["acceptance_rate"],
            prof["creative_writing"]["acceptance_rate"],
        )


if __name__ == "__main__":
    unittest.main()
