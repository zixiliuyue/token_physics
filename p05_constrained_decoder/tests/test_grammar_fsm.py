"""Stage 5 连续批处理、多引擎适配与 100% 语法约束单元测试。"""

import json
import unittest

from p05_constrained_decoder.bench.schema_compliance_eval import run_compliance_eval
from p05_constrained_decoder.engine.constrained_sampler import ConstrainedBatchSampler
from p05_constrained_decoder.engine.cuda_bitmask_bridge import pack_bool_mask_to_uint32
from p05_constrained_decoder.engine.engine_adapters import (
    ENGINE_CONSTRAINED_PROFILES,
    build_openai_constrained_request,
)
from p05_constrained_decoder.engine.grammar_fsm import (
    FieldSpec,
    IncrementalJSONPrefixChecker,
)
from p05_constrained_decoder.engine.scheduler import (
    ContinuousBatchScheduler,
    InferenceRequest,
)


class TestStage5ConstrainedDecoding(unittest.TestCase):
    def test_nested_json_100pct_compliance_under_random_logits(self) -> None:
        res = run_compliance_eval(num_requests=120, seed=7)
        self.assertEqual(res["total_requests"], 120)
        self.assertEqual(res["valid_json_count"], 120)
        self.assertEqual(res["compliance_rate_pct"], 100.0)
        parsed = json.loads(res["sample_output"])
        self.assertIn("name", parsed)
        self.assertIsInstance(parsed["age"], int)
        self.assertIsInstance(parsed["ok"], bool)

    def test_heterogeneous_batch_and_continuous_slot_reuse(self) -> None:
        vocab = ["<EOS>", "{", "}", ":", '"', "a", "k", '"k"']
        checker = IncrementalJSONPrefixChecker([FieldSpec("k", "string")])
        sampler = ConstrainedBatchSampler(vocab, eos_token_id=0)
        sampler.register_schema("simple", checker)

        sched = ContinuousBatchScheduler(max_batch_size=2)
        sched.submit(InferenceRequest("short", 10, max_new_tokens=1, schema_name=None))
        sched.submit(InferenceRequest("constrained", 10, max_new_tokens=12, schema_name="simple"))
        sched.submit(InferenceRequest("queued", 10, max_new_tokens=3, schema_name=None))

        prefixes = {"short": "", "constrained": "", "queued": ""}

        def _step(active):
            out = {}
            for req in active:
                if req.req_id == "short":
                    logits = [1.0] + [0.1] * (len(vocab) - 1)  # short 立即输出 <EOS>
                else:
                    # 非 EOS token 得分更高，queued 会保持运行直到达 max_new_tokens
                    logits = [-1.0, 0.5, 0.5, 0.5, 0.5, 0.9, 0.4, 0.4]
                tid = sampler.sample_next_token(logits, prefixes[req.req_id], req.schema_name)
                out[req.req_id] = tid
                if tid != 0:
                    prefixes[req.req_id] += vocab[tid]
            return out

        finished_1 = sched.step(0, _step)
        # short 在第 1 步立即释放槽位，queued 应在下一步立刻补入并进入 running
        self.assertIn("short", finished_1)
        sched.step(0, _step)
        self.assertIn("queued", sched.running)

    def test_engine_adapters_coverage(self) -> None:
        for eng in ("vllm", "sglang", "tgi", "trtllm"):
            self.assertIn(eng, ENGINE_CONSTRAINED_PROFILES)
            payload = build_openai_constrained_request(eng, "qwen2.5-7b", "hi", {"type": "object"})
            self.assertIn("extra_body", payload)

    def test_uint32_bitmask_packing(self) -> None:
        words = pack_bool_mask_to_uint32([True, False, True] + [False] * 32)
        self.assertEqual(len(words), 2)
        self.assertEqual(words[0], 0b101)
        self.assertEqual(words[1], 0)


if __name__ == "__main__":
    unittest.main()
