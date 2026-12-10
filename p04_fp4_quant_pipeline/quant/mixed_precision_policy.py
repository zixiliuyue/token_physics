"""逐层敏感度分析与混合精度服务策略（敏感层保留 FP8/FP16，其余压至 FP4）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class LayerSensitivity:
    layer_name: str
    quant_mse_fp4: float
    is_router_or_head: bool


def build_mixed_precision_map(
    layers: List[LayerSensitivity],
    mse_threshold: float = 0.005,
) -> Dict[str, str]:
    """为每层分配最优推理精度：首尾层/MoE Router 及高误差层保留 FP8/FP16，其余用 FP4。"""
    plan: Dict[str, str] = {}
    for layer in layers:
        if layer.is_router_or_head:
            plan[layer.layer_name] = "fp16"
        elif layer.quant_mse_fp4 > mse_threshold:
            plan[layer.layer_name] = "fp8"
        else:
            plan[layer.layer_name] = "fp4"
    return plan
