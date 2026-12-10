"""Draft-Target 投机解码执行框架、KV 回滚管理与逐请求接受率记录器。"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable, List, Sequence

from p06_speculative_bench.spec_decode.rejection_sampler import verify_draft_tokens


@dataclass
class SpeculativeRequestLog:
    request_id: str
    task_type: str
    total_proposed: int = 0
    total_accepted_drafts: int = 0
    total_emitted_tokens: int = 0
    target_forward_calls: int = 0
    kv_rollbacks: int = 0
    k_history: List[int] = field(default_factory=list)

    @property
    def acceptance_rate(self) -> float:
        return self.total_accepted_drafts / max(self.total_proposed, 1)

    @property
    def mean_tokens_per_target_call(self) -> float:
        return self.total_emitted_tokens / max(self.target_forward_calls, 1)


class SpeculativeRunner:
    """管理 3B 草稿与 70B 目标协同循环、KV 回滚和自适应草稿长度 K。"""

    def __init__(self, initial_k: int = 4, min_k: int = 2, max_k: int = 8) -> None:
        self.initial_k = initial_k
        self.min_k = min_k
        self.max_k = max_k

    def generate(
        self,
        request_id: str,
        task_type: str,
        prompt_tokens: List[int],
        max_new_tokens: int,
        draft_step_fn: Callable[[Sequence[int]], Sequence[float]],
        target_verify_fn: Callable[[Sequence[int]], List[Sequence[float]]],
        greedy: bool = False,
        seed: int = 0,
    ) -> tuple[List[int], SpeculativeRequestLog]:
        rng = random.Random(seed)
        seq = list(prompt_tokens)
        draft_kv_len = len(seq)
        target_kv_len = len(seq)
        log = SpeculativeRequestLog(request_id=request_id, task_type=task_type)
        cur_k = self.initial_k

        while len(seq) - len(prompt_tokens) < max_new_tokens:
            k_step = min(cur_k, max_new_tokens - (len(seq) - len(prompt_tokens)))
            if k_step <= 0:
                break
            log.k_history.append(k_step)

            draft_tokens: List[int] = []
            draft_probs: List[Sequence[float]] = []
            temp_seq = list(seq)
            for _ in range(k_step):
                qp = draft_step_fn(temp_seq)
                draft_kv_len += 1
                tok = max(range(len(qp)), key=lambda i: qp[i]) if greedy else rng.choices(range(len(qp)), weights=qp, k=1)[0]
                draft_tokens.append(tok)
                draft_probs.append(qp)
                temp_seq.append(tok)

            # 目标模型一次前向同时验证 K 个位置并产出第 K+1 个分布
            target_probs = target_verify_fn(temp_seq)[-(k_step + 1) :]
            log.target_forward_calls += 1
            log.total_proposed += k_step

            ver = verify_draft_tokens(draft_tokens, draft_probs, target_probs, greedy=greedy, rng=rng)
            remaining_needed = max_new_tokens - (len(seq) - len(prompt_tokens))
            emitted = ver.accepted_tokens[:remaining_needed]
            seq.extend(emitted)

            # 精确回滚被拒绝的草稿 KV 槽位，保证下轮上下文严格对齐
            valid_kv_end = target_kv_len + len(emitted)
            if draft_kv_len > valid_kv_end:
                log.kv_rollbacks += 1
            draft_kv_len = valid_kv_end
            target_kv_len = valid_kv_end

            log.total_accepted_drafts += ver.num_draft_accepted
            log.total_emitted_tokens += len(emitted)

            # 自适应步数：高接受率放大 K，低接受率收缩 K 节省无效草稿算力
            step_acc = ver.num_draft_accepted / k_step
            if step_acc >= 0.75:
                cur_k = min(self.max_k, cur_k + 1)
            elif step_acc < 0.35:
                cur_k = max(self.min_k, cur_k - 1)

        return seq[len(prompt_tokens) :], log
