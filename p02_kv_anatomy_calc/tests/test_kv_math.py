"""Stage 2 Transformer 推理剖析单元测试。"""

import unittest

from common.hardware_profiles import get_profile
from p02_kv_anatomy_calc.kv_calc.arithmetic_intensity import analyze_phase_physics
from p02_kv_anatomy_calc.kv_calc.long_context_scaling import analyze_long_context_scaling
from p02_kv_anatomy_calc.kv_calc.memory_estimator import (
    compute_kv_bytes_per_token,
    estimate_inference_memory,
)
from p02_kv_anatomy_calc.kv_calc.model_specs import get_model_spec, spec_from_hf_config
from p02_kv_anatomy_calc.kv_calc.verify_runtime import verify_kv_growth_slope


class TestStage2KVAnatomy(unittest.TestCase):
    def test_llama3_70b_128k_kv_cache_exact_math(self) -> None:
        """核验 70B 80层 GQA=8 在 128K FP16 下的精确 KV 显存占用（应为 40 GiB 理论基线 + 碎片）。"""
        spec = get_model_spec("llama3_70b")
        # 2 * 80 * 8 * 128 * 2 = 327,680 bytes/token = 320 KiB/token
        per_tok = compute_kv_bytes_per_token(spec, kv_dtype="fp16")
        self.assertEqual(per_tok, 327680.0)
        # 131072 * 320 KiB = 40 GiB
        h100 = get_profile("h100_sxm_80g")
        mem = estimate_inference_memory(spec, h100, seq_len=131072, batch_size=1, block_fragmentation_ratio=0.0)
        self.assertAlmostEqual(mem.kv_cache_gb, 40.0, places=2)
        self.assertFalse(mem.fits_in_gpu)  # 141GB 权重 + 40GB KV > 80GB H100

    def test_qwen25_7b_fits_rtx_5060_ti_16g(self) -> None:
        """核验 Qwen2.5-7B 在 FP4 权重 + FP8 KV 下能否稳稳跑在 RTX 5060 Ti 16GB 上。"""
        spec = get_model_spec("qwen25_7b")
        gpu = get_profile("rtx_5060_ti_16g")
        mem = estimate_inference_memory(spec, gpu, seq_len=16384, batch_size=2, weight_dtype="fp4", kv_dtype="fp8")
        self.assertTrue(mem.fits_in_gpu)
        self.assertGreater(mem.vram_headroom_gb, 5.0)

    def test_prefill_vs_decode_bottleneck_split(self) -> None:
        spec = get_model_spec("qwen25_7b")
        gpu = get_profile("rtx_5060_ti_16g")
        prefill, decode = analyze_phase_physics(spec, gpu, prompt_len=2048, batch_size=1)
        self.assertEqual(prefill.bottleneck, "compute_bound")
        self.assertEqual(decode.bottleneck, "memory_bound")

    def test_long_context_and_hf_parser(self) -> None:
        spec = get_model_spec("llama3_70b")
        pts = analyze_long_context_scaling(spec, seq_lengths=[4096, 131072])
        self.assertEqual(len(pts), 2)
        self.assertGreater(pts[1].naive_attn_matrix_gb, 100.0)
        self.assertGreater(pts[1].ring_attn_min_gpus_16g, 1)

        custom = spec_from_hf_config({
            "num_hidden_layers": 32,
            "hidden_size": 4096,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
        })
        self.assertEqual(custom.gqa_group_size, 4)

    def test_verify_runtime_slope(self) -> None:
        spec = get_model_spec("qwen25_3b")
        checks = verify_kv_growth_slope(spec, [128, 256, 512])
        self.assertEqual(len(checks), 3)
        self.assertLess(checks[-1].error_pct, 5.0)


if __name__ == "__main__":
    unittest.main()
