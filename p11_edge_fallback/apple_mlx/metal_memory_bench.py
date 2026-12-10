"""Apple Silicon 统一内存（Unified Memory）带宽利用率与 Metal 预算估算器。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AppleSiliconProfile:
    chip: str
    memory_bw_gbps: float
    unified_memory_gb: int


APPLE_CHIPS = {
    "m3_pro_18g": AppleSiliconProfile("M3 Pro", 150.0, 18),
    "m3_max_64g": AppleSiliconProfile("M3 Max", 400.0, 64),
    "m4_max_128g": AppleSiliconProfile("M4 Max", 546.0, 128),
}


def estimate_mlx_decode_tps(chip_key: str, model_size_gb: float = 1.9, bw_efficiency: float = 0.72) -> float:
    """估算 Apple Silicon MLX 在 3B-4bit (~1.9GB) 下的理论稳定解码速度（tok/s）。"""
    chip = APPLE_CHIPS[chip_key]
    return round((chip.memory_bw_gbps * bw_efficiency) / model_size_gb, 1)
