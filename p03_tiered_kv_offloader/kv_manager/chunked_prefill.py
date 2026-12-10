"""分块预填充（Chunked Prefill）调度器：按单步 Token 预算混排长 Prompt 与 Decode 请求。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass
class ActiveSequenceState:
    seq_id: str
    total_prompt_tokens: int
    prefilled_tokens: int = 0
    generated_tokens: int = 0
    max_new_tokens: int = 16

    @property
    def needs_prefill(self) -> bool:
        return self.prefilled_tokens < self.total_prompt_tokens

    @property
    def is_finished(self) -> bool:
        return (not self.needs_prefill) and self.generated_tokens >= self.max_new_tokens


@dataclass(frozen=True)
class StepBatchPlan:
    """单次 Forward 迭代中各请求分配到的 Token 预算。"""

    decode_seq_ids: List[str]
    prefill_chunks: List[tuple[str, int]]  # (seq_id, chunk_len)
    total_tokens_scheduled: int


class ChunkedPrefillScheduler:
    """优先保障正在 Decode 的低延迟请求，剩余 Token 预算再切分给长 Prompt Prefill。"""

    def __init__(self, max_tokens_per_step: int = 512) -> None:
        self.max_tokens_per_step = max_tokens_per_step

    def schedule_step(self, sequences: List[ActiveSequenceState]) -> StepBatchPlan:
        budget = self.max_tokens_per_step
        decode_ids: List[str] = []
        prefill_chunks: List[tuple[str, int]] = []

        # 1. 先安排全部已进入 Decode 阶段的请求（每请求仅占 1 token 预算，避免长预填充饿死 ITL）
        for seq in sequences:
            if not seq.needs_prefill and not seq.is_finished and budget > 0:
                decode_ids.append(seq.seq_id)
                seq.generated_tokens += 1
                budget -= 1

        # 2. 用剩余预算分块推进未完成 Prefill 的长提示词
        for seq in sequences:
            if seq.needs_prefill and budget > 0:
                rem = seq.total_prompt_tokens - seq.prefilled_tokens
                chunk = min(rem, budget)
                seq.prefilled_tokens += chunk
                prefill_chunks.append((seq.seq_id, chunk))
                budget -= chunk

        return StepBatchPlan(
            decode_seq_ids=decode_ids,
            prefill_chunks=prefill_chunks,
            total_tokens_scheduled=self.max_tokens_per_step - budget,
        )
