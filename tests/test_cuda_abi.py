"""验证已编译的 CUDA `.so` 共享库与 Python 参考实现之间 C ABI 数值一致性。"""

import math
import os
import unittest
from pathlib import Path

from p04_fp4_quant_pipeline.quant.cuda_fp4_bridge import pack_row_major_fp4, run_fp4_gemv_c_ref
from p04_fp4_quant_pipeline.quant.fp4_simulator import quantize_dequantize_fp4_grouped
from p05_constrained_decoder.engine.cuda_bitmask_bridge import (
    apply_bitmask_c_ref,
    pack_bool_mask_to_uint32,
)
from p07_triton_kernel_opt.kernels.cuda_rmsnorm_bridge import run_fused_rmsnorm_c_ref
from p07_triton_kernel_opt.kernels.triton_fused_rmsnorm import reference_add_rmsnorm_row


def _resolve_build_dir() -> Path | None:
    env = os.environ.get("TP_CUDA_BUILD_DIR")
    if env and Path(env).exists():
        return Path(env)
    default = Path(__file__).resolve().parents[1] / "build"
    return default if default.exists() else None


class TestCompiledCudaABI(unittest.TestCase):
    def test_compiled_so_numerical_parity(self) -> None:
        build_dir = _resolve_build_dir()
        if build_dir is None:
            self.skipTest("未指定 TP_CUDA_BUILD_DIR 且未构建 build/，跳过 .so ABI 数值校验")

        # 1. Stage 4 FP4 E2M1 位打包 + C ABI GEMV 一致性校验
        lib_fp4 = build_dir / "p04_fp4_quant_pipeline" / "libtp_p04_fp4.so"
        self.assertTrue(lib_fp4.exists())
        weights = [0.25 * ((i % 9) - 4) for i in range(2 * 32)]
        x = [1.0 + 0.05 * i for i in range(32)]
        packed, scales = pack_row_major_fp4(weights, n_rows=2, k_cols=32, group_size=32)
        c_y = run_fp4_gemv_c_ref(lib_fp4, packed, scales, x, n_rows=2, k_cols=32, group_size=32)
        for r in range(2):
            deq, _ = quantize_dequantize_fp4_grouped(weights[r * 32 : (r + 1) * 32], group_size=32)
            py_dot = sum(a * b for a, b in zip(deq, x))
            self.assertAlmostEqual(c_y[r], py_dot, places=4)

        # 2. Stage 5 位掩码 C ABI 原地屏蔽校验
        lib_mask = build_dir / "p05_constrained_decoder" / "libtp_p05_bitmask.so"
        self.assertTrue(lib_mask.exists())
        words = pack_bool_mask_to_uint32([True, False, True, False])
        masked = apply_bitmask_c_ref(lib_mask, [1.5, 2.5, 3.5, 4.5], words, batch_size=1, vocab_size=4)
        self.assertEqual(masked[0], 1.5)
        self.assertTrue(math.isinf(masked[1]) and masked[1] < 0)
        self.assertEqual(masked[2], 3.5)
        self.assertTrue(math.isinf(masked[3]) and masked[3] < 0)

        # 3. Stage 7 融合 Add+RMSNorm C ABI 数值对齐校验
        lib_rms = build_dir / "p07_triton_kernel_opt" / "libtp_p07_rmsnorm.so"
        self.assertTrue(lib_rms.exists())
        row_x = [1.0, 2.0, 3.0, 4.0]
        row_r = [0.5, -0.5, 1.0, 0.0]
        row_w = [1.0, 1.2, 0.8, 1.5]
        c_out, c_nr = run_fused_rmsnorm_c_ref(lib_rms, row_x, row_r, row_w, rows=1, hidden_dim=4)
        py_out, py_nr = reference_add_rmsnorm_row(row_x, row_r, row_w)
        for a, b in zip(c_out, py_out):
            self.assertAlmostEqual(a, b, places=5)
        for a, b in zip(c_nr, py_nr):
            self.assertAlmostEqual(a, b, places=5)


if __name__ == "__main__":
    unittest.main()
