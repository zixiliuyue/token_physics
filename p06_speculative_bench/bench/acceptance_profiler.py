"""逐请求投机解码接受率剖析脚本：对比代码补全（高一致性）vs 开放创意写作（低一致性）。"""

from __future__ import annotations

import json

from p06_speculative_bench.spec_decode.target_draft_runner import SpeculativeRunner


def run_acceptance_profile() -> dict:
    runner = SpeculativeRunner(initial_k=4)

    # 代码任务：草稿与目标模型高度对齐（预期接受率 > 0.85）
    def code_draft(_seq):
        return [0.85, 0.10, 0.05]

    def code_target(seq):
        return [[0.90, 0.05, 0.05] for _ in range(len(seq))]

    # 创意写作：草稿与目标分布差异较大（预期接受率较低并触发自适应降 K）
    def creative_draft(_seq):
        return [0.80, 0.15, 0.05]

    def creative_target(seq):
        return [[0.20, 0.70, 0.10] for _ in range(len(seq))]

    _, log_code = runner.generate("req_code", "code_completion", [1, 2], 32, code_draft, code_target, seed=1)
    _, log_chat = runner.generate("req_chat", "creative_writing", [1, 2], 32, creative_draft, creative_target, seed=2)

    return {
        "code_completion": {
            "acceptance_rate": round(log_code.acceptance_rate, 3),
            "tokens_per_target_call": round(log_code.mean_tokens_per_target_call, 2),
            "k_history": log_code.k_history,
        },
        "creative_writing": {
            "acceptance_rate": round(log_chat.acceptance_rate, 3),
            "tokens_per_target_call": round(log_chat.mean_tokens_per_target_call, 2),
            "k_history": log_chat.k_history,
        },
    }


if __name__ == "__main__":
    print(json.dumps(run_acceptance_profile(), indent=2, ensure_ascii=False))
