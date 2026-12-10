"""迭代级连续批处理（Continuous Batching）调度器。"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional


@dataclass
class InferenceRequest:
    req_id: str
    prompt_len: int
    max_new_tokens: int
    schema_name: Optional[str] = None
    generated_tokens: List[int] = field(default_factory=list)
    finished: bool = False


class ContinuousBatchScheduler:
    """每个 Decode 步结束立即回收已完成请求槽位并塞入新请求，消除 Static Batching Padding 浪费。"""

    def __init__(self, max_batch_size: int = 4) -> None:
        self.max_batch_size = max_batch_size
        self.waiting: Deque[InferenceRequest] = deque()
        self.running: Dict[str, InferenceRequest] = {}
        self.completed: List[InferenceRequest] = []

    def submit(self, req: InferenceRequest) -> None:
        self.waiting.append(req)

    def step(self, eos_token_id: int, step_fn) -> List[str]:
        """推进一次迭代：补满 Running 槽位 → 执行批内解码 → 立即释放触发 EOS 或达上限的请求。"""
        while len(self.running) < self.max_batch_size and self.waiting:
            nxt = self.waiting.popleft()
            self.running[nxt.req_id] = nxt

        if not self.running:
            return []

        active = list(self.running.values())
        next_tokens = step_fn(active)  # 返回 req_id -> token_id 映射
        finished_ids: List[str] = []

        for req in active:
            tok = next_tokens[req.req_id]
            req.generated_tokens.append(tok)
            if tok == eos_token_id or len(req.generated_tokens) >= req.max_new_tokens:
                req.finished = True
                finished_ids.append(req.req_id)

        for rid in finished_ids:
            self.completed.append(self.running.pop(rid))
        return finished_ids
