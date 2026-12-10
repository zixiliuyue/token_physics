"""投机解码无偏拒绝采样（Lossless Speculative Rejection Sampling）。

数学保证：
给定草稿分布 q(x) 与目标分布 p(x)：
1. 若 q(x) <= p(x)，直接以概率 1 接受草稿 token x；
2. 否则以概率 p(x) / q(x) 接受；若被拒绝，则从残差分布 norm(max(0, p - q)) 重新采样。
该机制严格保证最终输出分布与单独运行目标模型 p(x) 完全一致（零质量损失）。
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Sequence


@dataclass(frozen=True)
class VerificationStepResult:
    """一次验证 K 个草稿 Token 的输出。"""

    accepted_tokens: List[int]
    num_draft_accepted: int
    bonus_or_corrected_token: int


def _sample_from_probs(probs: Sequence[float], rng: random.Random) -> int:
    r = rng.random() * sum(probs)
    acc = 0.0
    for idx, p in enumerate(probs):
        acc += p
        if r <= acc:
            return idx
    return len(probs) - 1


def verify_draft_tokens(
    draft_tokens: Sequence[int],
    draft_probs_list: Sequence[Sequence[float]],
    target_probs_list: Sequence[Sequence[float]],
    greedy: bool = False,
    rng: random.Random | None = None,
) -> VerificationStepResult:
    """验证长度为 K 的草稿序列，target_probs_list 长度为 K+1（多出第 K+1 个 bonus 位置）。"""
    k = len(draft_tokens)
    if len(draft_probs_list) != k or len(target_probs_list) != k + 1:
        raise ValueError("概率序列长度必须满足 len(draft_probs)=K 且 len(target_probs)=K+1")

    rand = rng or random.Random()
    accepted: List[int] = []
    num_accepted = 0

    for i in range(k):
        tok = draft_tokens[i]
        p = target_probs_list[i]
        q = draft_probs_list[i]

        if greedy:
            target_best = max(range(len(p)), key=lambda idx: p[idx])
            if tok == target_best:
                accepted.append(tok)
                num_accepted += 1
                continue
            accepted.append(target_best)
            return VerificationStepResult(accepted, num_accepted, target_best)

        px = p[tok]
        qx = max(q[tok], 1e-12)
        if rand.random() <= min(1.0, px / qx):
            accepted.append(tok)
            num_accepted += 1
        else:
            # 拒绝：从残差分布 norm(max(0, p - q)) 重采样修正 token
            residual = [max(0.0, pi - qi) for pi, qi in zip(p, q)]
            s = sum(residual)
            if s <= 1e-12:
                corrected = max(range(len(p)), key=lambda idx: p[idx])
            else:
                norm_res = [r / s for r in residual]
                corrected = _sample_from_probs(norm_res, rand)
            accepted.append(corrected)
            return VerificationStepResult(accepted, num_accepted, corrected)

    # 全部 K 个草稿均被接受，免费获得目标模型第 K+1 个 Bonus Token
    p_bonus = target_probs_list[k]
    bonus = (
        max(range(len(p_bonus)), key=lambda idx: p_bonus[idx])
        if greedy
        else _sample_from_probs(p_bonus, rand)
    )
    accepted.append(bonus)
    return VerificationStepResult(accepted, num_accepted, bonus)
