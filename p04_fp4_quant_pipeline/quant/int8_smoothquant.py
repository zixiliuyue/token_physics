"""INT8 SmoothQuant (W8A8) 激活离群点迁移与对称量化实现。"""

from __future__ import annotations

from typing import List, Sequence, Tuple


def compute_smoothquant_scales(
    activation_max_per_channel: Sequence[float],
    weight_max_per_channel: Sequence[float],
    alpha: float = 0.5,
) -> List[float]:
    """计算 SmoothQuant 通道缩放因子 s_j = max(|X_j|)^alpha / max(|W_j|)^(1-alpha)。

    等价变换 Y = (X * diag(s)^-1) @ (diag(s) * W) 在数学上完全不变，
    却能把激活张量的极端离群通道平滑到权重上，使 W8A8 量化掉点显著减小。
    """
    scales: List[float] = []
    for x_m, w_m in zip(activation_max_per_channel, weight_max_per_channel):
        xm = max(abs(x_m), 1e-5)
        wm = max(abs(w_m), 1e-5)
        scales.append((xm ** alpha) / (wm ** (1.0 - alpha)))
    return scales


def quantize_symmetric_int8(values: Sequence[float]) -> Tuple[List[int], float]:
    """对称 INT8 量化（映射至 [-127, 127]）。"""
    max_abs = max((abs(v) for v in values), default=0.0)
    scale = max(max_abs / 127.0, 1e-8)
    q = [max(-127, min(127, int(round(v / scale)))) for v in values]
    return q, scale
