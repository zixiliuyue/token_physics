"""Stage 4 FP4/INT8/稀疏/混合精度与困惑度单元测试。"""

import math
import unittest

from p04_fp4_quant_pipeline.quant.calibrator import (
    calibrate_activation_ranges,
    compute_perplexity_from_nll,
)
from p04_fp4_quant_pipeline.quant.cuda_fp4_bridge import pack_row_major_fp4
from p04_fp4_quant_pipeline.quant.fp4_simulator import quantize_dequantize_fp4_grouped
from p04_fp4_quant_pipeline.quant.int8_smoothquant import (
    compute_smoothquant_scales,
    quantize_symmetric_int8,
)
from p04_fp4_quant_pipeline.quant.mixed_precision_policy import (
    LayerSensitivity,
    build_mixed_precision_map,
)
from p04_fp4_quant_pipeline.quant.sparsity_pruner import prune_2_4_structured, verify_2_4_mask


class TestStage4Quantization(unittest.TestCase):
    def test_fp4_smaller_group_reduces_mse(self) -> None:
        weights = [((i % 23) - 11) * 0.12 for i in range(128)]
        # 插入一个局部离群值以检验分组隔离效果
        weights[5] = 8.5
        _, r16 = quantize_dequantize_fp4_grouped(weights, group_size=16)
        _, r128 = quantize_dequantize_fp4_grouped(weights, group_size=128)
        self.assertLess(r16.mse, r128.mse)
        self.assertGreater(r16.cosine_similarity, 0.98)

    def test_smoothquant_2_4_sparsity_and_mixed_precision(self) -> None:
        scales = compute_smoothquant_scales([20.0, 2.0], [0.5, 2.0], alpha=0.5)
        self.assertGreater(scales[0], scales[1])
        q, _ = quantize_symmetric_int8([-1.0, 0.0, 1.0])
        self.assertEqual(q, [-127, 0, 127])

        pruned, mask = prune_2_4_structured([0.1, -0.9, 0.2, 0.8, -0.5, 0.01, -0.02, 0.4])
        self.assertTrue(verify_2_4_mask(mask))
        self.assertEqual(pruned[0], 0.0)

        plan = build_mixed_precision_map([
            LayerSensitivity("lm_head", 0.001, True),
            LayerSensitivity("layer_0.mlp", 0.01, False),
            LayerSensitivity("layer_5.mlp", 0.001, False),
        ])
        self.assertEqual(plan, {"lm_head": "fp16", "layer_0.mlp": "fp8", "layer_5.mlp": "fp4"})

    def test_perplexity_and_calibration(self) -> None:
        ppl = compute_perplexity_from_nll([math.log(2.0), math.log(2.0)])
        self.assertAlmostEqual(ppl, 2.0, places=6)
        ranges = calibrate_activation_ranges([[1.0, -5.0], [-3.0, 2.0]])
        self.assertEqual(ranges, [3.0, 5.0])

    def test_fp4_nibble_packing_size_is_quarter_of_fp16(self) -> None:
        n_rows, k_cols = 4, 64
        weights = [0.5 * ((i % 7) - 3) for i in range(n_rows * k_cols)]
        packed, scales = pack_row_major_fp4(weights, n_rows, k_cols, group_size=32)
        self.assertEqual(len(packed), (n_rows * k_cols) // 2)
        self.assertEqual(len(scales), n_rows * (k_cols // 32))


if __name__ == "__main__":
    unittest.main()
