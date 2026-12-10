"""测量无约束 vs 语法约束（CPU 状态机掩码生成 + uint32 位打包）的每步 ITL 开销。"""

from __future__ import annotations

import json
import time

from p05_constrained_decoder.engine.cuda_bitmask_bridge import pack_bool_mask_to_uint32
from p05_constrained_decoder.engine.grammar_fsm import FieldSpec, IncrementalJSONPrefixChecker


def run_overhead_benchmark(steps: int = 100) -> dict:
    vocab = [
        "<EOS>", "{", "}", ":", ",", '"', "true", "false",
        "1", "2", "a", "b", "n", "m", "e", "g", "o", "k",
        '"name"', '"age"', '"ok"',
    ]
    checker = IncrementalJSONPrefixChecker([
        FieldSpec("name", "string"),
        FieldSpec("age", "integer"),
        FieldSpec("ok", "boolean"),
    ])
    prefixes = ["", "{", '{"name":', '{"name":"ab",', '{"name":"ab","age":12,']

    t0 = time.perf_counter()
    for i in range(steps):
        p = prefixes[i % len(prefixes)]
        mask = checker.build_token_mask(p, vocab, eos_token_id=0)
        _packed = pack_bool_mask_to_uint32([m == 0.0 for m in mask])
    dt_ms = (time.perf_counter() - t0) * 1000.0
    per_step_ms = dt_ms / steps
    return {
        "steps": steps,
        "vocab_size_tested": len(vocab),
        "avg_mask_and_pack_ms_per_step": round(per_step_ms, 4),
        "within_0_5ms_budget": per_step_ms < 0.5,
    }


if __name__ == "__main__":
    print(json.dumps(run_overhead_benchmark(), indent=2, ensure_ascii=False))
