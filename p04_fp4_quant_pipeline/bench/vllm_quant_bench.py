"""跨模型系列量化精度与理论显存/带宽收益基准表生成脚本。"""

from __future__ import annotations

import json

from common.hardware_profiles import get_profile
from p02_kv_anatomy_calc.kv_calc.memory_estimator import estimate_inference_memory
from p02_kv_anatomy_calc.kv_calc.model_specs import get_model_spec
from p04_fp4_quant_pipeline.quant.fp4_simulator import quantize_dequantize_fp4_grouped


def main() -> None:
    gpu = get_profile("rtx_5060_ti_16g")
    sample_w = [0.05 * ((i % 19) - 9) for i in range(256)]
    _, fp4_g32 = quantize_dequantize_fp4_grouped(sample_w, group_size=32)
    _, fp4_g128 = quantize_dequantize_fp4_grouped(sample_w, group_size=128)

    matrix = []
    for model_key in ["qwen25_3b", "qwen25_7b", "mixtral_8x7b", "llama3_70b"]:
        spec = get_model_spec(model_key)
        for w_dtype in ["fp16", "fp8", "fp4"]:
            mem = estimate_inference_memory(spec, gpu, seq_len=8192, batch_size=1, weight_dtype=w_dtype, kv_dtype="fp8")
            matrix.append({
                "model": spec.name,
                "weight_dtype": w_dtype,
                "weights_gb": mem.weights_gb,
                "total_gb": mem.total_required_gb,
                "fits_5060ti_16g": mem.fits_in_gpu,
            })

    print(json.dumps({"fp4_g32": fp4_g32.__dict__, "fp4_g128": fp4_g128.__dict__, "matrix": matrix}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
