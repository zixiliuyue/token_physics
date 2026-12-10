"""混部 vs P/D 分离 SLO 达成率基准对比脚本。"""

from __future__ import annotations

import json

from common.bench_harness import summarize_traces
from common.hardware_profiles import get_profile
from p08_pd_disaggregation.router.pd_coordinator import (
    PDDisaggregatedCoordinator,
    PDIncomingRequest,
)
from p08_pd_disaggregation.router.pd_ratio_solver import solve_pd_ratio


def run_pd_benchmark() -> dict:
    h100 = get_profile("h100_sxm_80g")
    l40s = get_profile("l40s_48g")
    ratio = solve_pd_ratio(h100, l40s, avg_prompt_tokens=4096, avg_output_tokens=512, target_rps=4.0)

    reqs = [PDIncomingRequest(f"r_{i}", prompt_tokens=2048, gen_tokens=16) for i in range(12)]
    coord = PDDisaggregatedCoordinator()
    res = coord.simulate_colocated_vs_disaggregated(reqs)
    coloc_sum = summarize_traces(res["colocated"], wall_time_sec=4.0, hourly_cluster_cost_usd=h100.hourly_price_usd * 2, itl_slo_ms=35.0)
    pd_sum = summarize_traces(res["pd_disaggregated"], wall_time_sec=4.0, hourly_cluster_cost_usd=ratio.hourly_cost_usd, itl_slo_ms=35.0)

    return {
        "recommended_ratio": ratio.__dict__,
        "colocated_itl_p99_ms": coloc_sum.itl_p99_ms,
        "pd_itl_p99_ms": pd_sum.itl_p99_ms,
        "colocated_goodput_rps": coloc_sum.goodput_rps,
        "pd_goodput_rps": pd_sum.goodput_rps,
    }


if __name__ == "__main__":
    print(json.dumps(run_pd_benchmark(), indent=2, ensure_ascii=False))
