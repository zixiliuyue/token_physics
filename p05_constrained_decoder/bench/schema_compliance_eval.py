"""对抗随机 Logits 压测：验证连续批处理 + 语法约束引擎在 200 次并发生成下的 100% JSON 合规率。"""

from __future__ import annotations

import json
import random

from p05_constrained_decoder.engine.constrained_sampler import ConstrainedBatchSampler
from p05_constrained_decoder.engine.grammar_fsm import (
    FieldSpec,
    IncrementalJSONPrefixChecker,
)
from p05_constrained_decoder.engine.scheduler import (
    ContinuousBatchScheduler,
    InferenceRequest,
)


def run_compliance_eval(num_requests: int = 200, seed: int = 42) -> dict:
    rng = random.Random(seed)
    # 模拟真实 BPE 词表：同时包含完整键名 Token、单字符与布尔字面量
    vocab = [
        "<EOS>", "{", "}", ":", ",", '"', "true", "false",
        "1", "2", "a", "b", "n", "m", "e", "g", "o", "k",
        '"name"', '"age"', '"ok"',
    ]
    eos_id = 0
    schema = IncrementalJSONPrefixChecker([
        FieldSpec("name", "string"),
        FieldSpec("age", "integer"),
        FieldSpec("ok", "boolean"),
    ])

    sampler = ConstrainedBatchSampler(vocab, eos_token_id=eos_id)
    sampler.register_schema("user_profile", schema)
    sched = ContinuousBatchScheduler(max_batch_size=8)

    for i in range(num_requests):
        sched.submit(InferenceRequest(f"req_{i}", prompt_len=16, max_new_tokens=64, schema_name="user_profile"))

    prefixes = {f"req_{i}": "" for i in range(num_requests)}

    def _step_fn(active_reqs):
        decisions = {}
        for r in active_reqs:
            # 故意输入纯随机干扰 Logits，测试语法引擎能否强行拉回 100% 合法 JSON
            noisy_logits = [rng.uniform(-5.0, 5.0) for _ in vocab]
            tid = sampler.sample_next_token(noisy_logits, prefixes[r.req_id], r.schema_name)
            decisions[r.req_id] = tid
            if tid != eos_id:
                prefixes[r.req_id] += vocab[tid]
        return decisions

    while sched.waiting or sched.running:
        sched.step(eos_id, _step_fn)

    valid_count = sum(1 for r in sched.completed if IncrementalJSONPrefixChecker.validate_output(prefixes[r.req_id]))
    return {
        "total_requests": len(sched.completed),
        "valid_json_count": valid_count,
        "compliance_rate_pct": round(valid_count / max(len(sched.completed), 1) * 100.0, 2),
        "sample_output": prefixes["req_0"],
    }


if __name__ == "__main__":
    print(json.dumps(run_compliance_eval(), indent=2, ensure_ascii=False))
