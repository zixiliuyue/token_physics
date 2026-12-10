"""Stage 2 KV Cache 与 Transformer 推理剖析 CLI 入口。"""

from __future__ import annotations

import argparse
import json

from common.hardware_profiles import get_profile
from p02_kv_anatomy_calc.kv_calc.arithmetic_intensity import analyze_phase_physics
from p02_kv_anatomy_calc.kv_calc.long_context_scaling import analyze_long_context_scaling
from p02_kv_anatomy_calc.kv_calc.memory_estimator import estimate_inference_memory
from p02_kv_anatomy_calc.kv_calc.model_specs import get_model_spec


def main() -> None:
    parser = argparse.ArgumentParser(description="Transformer KV Cache 与算术强度计算器")
    parser.add_argument("--model", default="llama3_70b")
    parser.add_argument("--gpu", default="rtx_5060_ti_16g")
    parser.add_argument("--seq-len", type=int, default=131072)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--weight-dtype", default="fp16")
    parser.add_argument("--kv-dtype", default="fp16")
    args = parser.parse_args()

    spec = get_model_spec(args.model)
    gpu = get_profile(args.gpu)
    mem = estimate_inference_memory(spec, gpu, args.seq_len, args.batch, args.weight_dtype, args.kv_dtype)
    prefill, decode = analyze_phase_physics(spec, gpu, prompt_len=min(args.seq_len, 4096), batch_size=args.batch)
    scaling = analyze_long_context_scaling(spec, kv_dtype=args.kv_dtype)

    payload = {
        "memory_breakdown": mem.__dict__,
        "prefill_physics": prefill.__dict__,
        "decode_physics": decode.__dict__,
        "long_context_scaling": [p.__dict__ for p in scaling],
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
