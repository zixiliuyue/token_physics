"""批内异构语法约束采样器：同一 Batch 内不同请求可绑定不同 Schema 或自由生成。"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

from p05_constrained_decoder.engine.grammar_fsm import IncrementalJSONPrefixChecker


class ConstrainedBatchSampler:
    """在采样前对每个请求的 Logits 施加独立的语法掩码并执行 Argmax / Softmax 采样。"""

    def __init__(self, vocab: Sequence[str], eos_token_id: int) -> None:
        self.vocab = list(vocab)
        self.eos_token_id = eos_token_id
        self.schemas: Dict[str, IncrementalJSONPrefixChecker] = {}

    def register_schema(self, name: str, checker: IncrementalJSONPrefixChecker) -> None:
        self.schemas[name] = checker

    def sample_next_token(
        self,
        raw_logits: Sequence[float],
        prefix_text: str,
        schema_name: Optional[str] = None,
    ) -> int:
        """施加语法掩码后选择得分最高的合法 Token。"""
        if schema_name is None:
            return max(range(len(raw_logits)), key=lambda i: raw_logits[i])

        checker = self.schemas[schema_name]
        mask = checker.build_token_mask(prefix_text, self.vocab, self.eos_token_id)
        masked = [lg + m for lg, m in zip(raw_logits, mask)]
        best_id = max(range(len(masked)), key=lambda i: masked[i])
        if math.isinf(masked[best_id]) and masked[best_id] < 0:
            raise RuntimeError(f"语法状态机无合法后继 Token，当前前缀: {prefix_text!r}")
        return best_id
