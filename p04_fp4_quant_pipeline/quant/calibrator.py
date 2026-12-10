"""校准采样与滑动窗口困惑度（Perplexity）数学计算器。"""

from __future__ import annotations

import math
from typing import Sequence


def compute_perplexity_from_nll(token_neg_log_probs: Sequence[float]) -> float:
    """根据逐 token 负对数似然（-ln p）计算精确困惑度 exp(mean(NLL))。"""
    if not token_neg_log_probs:
        raise ValueError("NLL 序列不能为空")
    mean_nll = sum(token_neg_log_probs) / len(token_neg_log_probs)
    return math.exp(mean_nll)


def calibrate_activation_ranges(samples: Sequence[Sequence[float]]) -> List[float]:
    """统计校准样本各通道最大绝对值（供 AWQ/SmoothQuant 使用）。"""
    if not samples:
        return []
    dim = len(samples[0])
    maxes = [0.0] * dim
    for row in samples:
        for j, val in enumerate(row):
            if abs(val) > maxes[j]:
                maxes[j] = abs(val)
    return maxes
