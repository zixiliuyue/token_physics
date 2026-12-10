"""移动端（iOS CoreML/Metal · Android ExecuTorch/MNN/llama.cpp）内存与延迟预算计算器。"""

from __future__ import annotations

import json
from dataclasses import dataclass


@dataclass(frozen=True)
class MobileBudgetReport:
    device_ram_gb: float
    safe_model_budget_gb: float
    recommended_model: str
    fits_safely: bool


def evaluate_mobile_budget(device_ram_gb: float, model_weights_gb: float = 1.85, kv_mb: float = 256.0) -> MobileBudgetReport:
    """移动端 OS 极易因 Jetsam/LMK 杀掉高内存进程，通常安全上限仅为物理内存的 40%~45%。"""
    safe_budget = round(device_ram_gb * 0.42, 2)
    needed = model_weights_gb + (kv_mb / 1024.0)
    rec = "Qwen2.5-3B-Q4_K_M" if safe_budget >= 2.2 else "Qwen2.5-1.5B-Q4_K_M"
    return MobileBudgetReport(
        device_ram_gb=device_ram_gb,
        safe_model_budget_gb=safe_budget,
        recommended_model=rec,
        fits_safely=needed <= safe_budget,
    )


if __name__ == "__main__":
    print(json.dumps([evaluate_mobile_budget(r).__dict__ for r in (4.0, 6.0, 8.0, 12.0)], indent=2, ensure_ascii=False))
