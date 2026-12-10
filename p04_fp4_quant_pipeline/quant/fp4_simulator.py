"""分组 E2M1 (NVFP4/MXFP4 风格) 伪量化与逐层误差分析。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Sequence, Tuple

# IEEE/NVFP4 E2M1 可表示的非负离散电平（共 8 个正值/零 + 8 个负值）
FP4_E2M1_POSITIVE_LEVELS: Tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
FP4_E2M1_MAX: float = 6.0


@dataclass(frozen=True)
class QuantErrorReport:
    """量化重建误差定量指标。"""

    mse: float
    cosine_similarity: float
    effective_bits_per_param: float


def _nearest_e2m1(val: float) -> float:
    """将归一化至 [-6, 6] 的标量映射到最近 E2M1 码本电平。"""
    sign = -1.0 if val < 0 else 1.0
    mag = abs(val)
    best = min(FP4_E2M1_POSITIVE_LEVELS, key=lambda lvl: abs(lvl - mag))
    return sign * best if best != 0.0 else 0.0


def quantize_dequantize_fp4_grouped(
    weights: Sequence[float],
    group_size: int = 32,
) -> Tuple[List[float], QuantErrorReport]:
    """按 group_size 分组计算最大绝对值 Scale 并执行 E2M1 伪量化重建。

    为什么必须用分组缩放（如 group_size=16/32）：
    4-bit 只有 16 个离散值，若整张矩阵共用一个 Scale，少数离群权重就会把正常权重全部挤成 0。
    """
    if group_size <= 0:
        raise ValueError("group_size 必须为正整数")
    reconstructed: List[float] = []
    num_groups = (len(weights) + group_size - 1) // group_size

    for g in range(num_groups):
        chunk = weights[g * group_size : (g + 1) * group_size]
        max_abs = max((abs(x) for x in chunk), default=0.0)
        scale = max(max_abs / FP4_E2M1_MAX, 1e-8)
        for x in chunk:
            q = _nearest_e2m1(x / scale)
            reconstructed.append(q * scale)

    mse = sum((a - b) ** 2 for a, b in zip(weights, reconstructed)) / max(len(weights), 1)
    dot = sum(a * b for a, b in zip(weights, reconstructed))
    norm_a = math.sqrt(sum(a * a for a in weights))
    norm_b = math.sqrt(sum(b * b for b in reconstructed))
    cos = dot / max(norm_a * norm_b, 1e-12)

    # 每元素 4 bit + 每组 16 bit FP16 scale
    eff_bits = 4.0 + (16.0 / group_size)
    return reconstructed, QuantErrorReport(
        mse=round(mse, 8),
        cosine_similarity=round(cos, 6),
        effective_bits_per_param=round(eff_bits, 3),
    )
