"""Stage 7 Triton 融合算子、Online Softmax 与 CUDA Graph 单元测试。"""

import math
import unittest

from p07_triton_kernel_opt.kernels.cuda_graph_wrapper import CUDAGraphRunner
from p07_triton_kernel_opt.kernels.fa3_hopper_bench import check_fa3_eligibility
from p07_triton_kernel_opt.kernels.triton_flash_attn import (
    estimate_attention_hbm_savings,
    tiled_online_softmax_attention_ref,
)
from p07_triton_kernel_opt.kernels.triton_fused_rmsnorm import (
    estimate_hbm_bytes_saved,
    reference_add_rmsnorm_row,
)


def _naive_attention_ref(q, k, v):
    """标准两遍法 Softmax 注意力，用于与分块 Online Softmax 做逐元素精度对齐。"""
    s = len(q)
    d = len(q[0])
    scale = 1.0 / math.sqrt(d)
    out = []
    for i in range(s):
        scores = [sum(q[i][x] * k[j][x] for x in range(d)) * scale for j in range(s)]
        m = max(scores)
        exps = [math.exp(sc - m) for sc in scores]
        denom = sum(exps)
        probs = [e / denom for e in exps]
        out.append([sum(probs[j] * v[j][x] for j in range(s)) for x in range(d)])
    return out


class TestStage7TritonKernels(unittest.TestCase):
    def test_fused_add_rmsnorm_reference_and_savings(self) -> None:
        out, new_res = reference_add_rmsnorm_row([1.0, 2.0, 3.0, 4.0], [1.0, 0.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0])
        self.assertEqual(new_res, [2.0, 2.0, 4.0, 4.0])
        # RMS = sqrt((4+4+16+16)/4) = sqrt(10)
        expected0 = 2.0 / math.sqrt(10.0 + 1e-6)
        self.assertAlmostEqual(out[0], expected0, places=5)
        sav = estimate_hbm_bytes_saved(rows=4096, hidden_dim=4096)
        self.assertEqual(sav["saved_pct"], 20.0)

    def test_online_softmax_matches_naive_attention_exactly(self) -> None:
        q = [[0.5, -0.2, 0.1, 0.4], [0.1, 0.8, -0.3, 0.2], [-0.4, 0.2, 0.6, 0.1], [0.3, -0.5, 0.2, 0.7]]
        k = [[0.2, 0.4, -0.1, 0.3], [-0.3, 0.5, 0.2, -0.1], [0.6, -0.2, 0.4, 0.2], [0.1, 0.1, 0.3, -0.4]]
        v = [[1.0, 0.0, 0.5, -0.5], [0.2, 0.8, -0.1, 0.4], [-0.5, 0.3, 0.9, 0.1], [0.4, -0.2, 0.3, 0.7]]
        tiled = tiled_online_softmax_attention_ref(q, k, v, tile_n=2)
        naive = _naive_attention_ref(q, k, v)
        for row_t, row_n in zip(tiled, naive):
            for a, b in zip(row_t, row_n):
                self.assertAlmostEqual(a, b, places=6)

        attn_sav = estimate_attention_hbm_savings(seq_len=8192, num_heads=32, head_dim=128)
        self.assertGreater(attn_sav["reduction_ratio"], 15.0)

    def test_cuda_graph_bucketing_and_fa3_check(self) -> None:
        runner = CUDAGraphRunner([1, 2, 4, 8])
        seen = []
        runner.execute_or_replay(3, lambda b: seen.append(b) or b)
        runner.execute_or_replay(4, lambda b: seen.append(b) or b)
        self.assertEqual(seen, [4, 4])
        self.assertEqual(runner.capture_count, 1)
        self.assertEqual(runner.replay_count, 2)
        info = check_fa3_eligibility()
        self.assertIn("recommended_kernel", info)


if __name__ == "__main__":
    unittest.main()
