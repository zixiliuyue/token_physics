"""潮汐流量 FinOps 仿真：对比静态常驻 GPU 池 vs KEDA + Spot 自动扩缩容账单。"""

from __future__ import annotations

import json

from common.hardware_profiles import get_profile
from p09_keda_finops_scaler.keda.spot_drain_controller import SpotAutoscaleController


def simulate_diurnal_finops() -> dict:
    gpu = get_profile("rtx_5060_ti_16g")
    # 24 小时模拟每小时待处理队列深度（夜间空闲，白天高峰）
    hourly_pending_tokens = [
        0, 0, 0, 0, 500, 1200,
        4000, 12000, 24000, 30000, 28000, 22000,
        18000, 25000, 29000, 26000, 15000, 8000,
        4000, 2000, 1000, 0, 0, 0,
    ]
    max_needed = 8  # 按峰值 30K tokens / 4096 估算静态常驻卡数
    static_cost_24h = max_needed * gpu.hourly_price_usd * 24.0

    scaler = SpotAutoscaleController(tokens_per_replica=4096, min_replicas=0, max_replicas=max_needed)
    spot_gpu_hours = 0
    for q in hourly_pending_tokens:
        status = scaler.reconcile(q)
        spot_gpu_hours += status["active_ready"]
    spot_cost_24h = spot_gpu_hours * gpu.spot_price_usd

    savings_pct = (static_cost_24h - spot_cost_24h) / static_cost_24h * 100.0
    return {
        "static_24h_usd": round(static_cost_24h, 2),
        "keda_spot_24h_usd": round(spot_cost_24h, 2),
        "cost_savings_pct": round(savings_pct, 1),
        "end_of_day_replicas": len(scaler.nodes),
    }


if __name__ == "__main__":
    print(json.dumps(simulate_diurnal_finops(), indent=2, ensure_ascii=False))
