"""并发扫描与 3 条帕累托曲线生成入口（支持离线标定基线 + 真实 OpenAI HTTP 并发压测）。"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import time
import urllib.request
from pathlib import Path
from typing import List

from common.bench_harness import RequestTrace, compute_cost_per_1m_tokens, summarize_traces
from common.hardware_profiles import get_profile
from p12_pareto_teardown.benchmark_suite.pareto_plotter import (
    EngineBenchmarkPoint,
    compute_pareto_frontier,
    render_pareto_svg,
)
from p12_pareto_teardown.benchmark_suite.workload_profiles import WORKLOAD_PROFILES


def build_reference_sweep(workload_name: str, hourly_usd: float) -> List[EngineBenchmarkPoint]:
    """生成用于验证帕累托算法与绘图流水线的标定参考扫描点（实机跑通后替换为此格式真实采集 JSON）。"""
    prof = WORKLOAD_PROFILES[workload_name]
    concurrencies = [1, 4, 16, 32]
    pts: List[EngineBenchmarkPoint] = []
    engine_coeffs = {
        "vLLM": (1.0, 1.0),
        "SGLang": (0.72 if prof.prefix_cache_hit_ratio > 0.5 else 0.95, 1.08),
        "TensorRT-LLM": (0.88, 1.18),
    }
    for eng, (ttft_mul, tps_mul) in engine_coeffs.items():
        for c in concurrencies:
            ttft = (45.0 + c * 8.5) * ttft_mul
            tps = (55.0 * (c ** 0.72)) * tps_mul
            cost = compute_cost_per_1m_tokens(hourly_usd, tps)
            pts.append(EngineBenchmarkPoint(eng, c, round(ttft, 1), round(tps, 1), round(cost, 3)))
    return pts


def sweep_live_openai_endpoint(
    url: str,
    model: str,
    engine_label: str,
    concurrency: int = 4,
    num_requests: int = 12,
    hourly_usd: float = 0.35,
) -> EngineBenchmarkPoint:
    """对真实运行的 vLLM / SGLang / TRT-LLM / 网关 HTTP 接口执行并发压测并核算 TTFT 与成本。"""

    def _one_req(idx: int) -> RequestTrace:
        body = json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": f"Req #{idx}: Explain Roofline arithmetic intensity briefly."}],
            "max_tokens": 64,
            "temperature": 0.0,
        }).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=30.0) as resp:
            _ = json.loads(resp.read().decode("utf-8"))
        total_ms = (time.perf_counter() - t0) * 1000.0
        # 非流式回退下以总耗时估算单次响应延迟；流式 SSE 场景可在首个 data chunk 记录真实 TTFT
        return RequestTrace(f"live_{idx}", 24, 64, ttft_ms=total_ms, itl_ms_list=[total_ms / 64.0], total_latency_ms=total_ms)

    t_wall0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        traces = list(pool.map(_one_req, range(num_requests)))
    wall_s = max(time.perf_counter() - t_wall0, 1e-6)
    summary = summarize_traces(traces, wall_time_sec=wall_s, hourly_cluster_cost_usd=hourly_usd)
    return EngineBenchmarkPoint(
        engine=engine_label,
        concurrency=concurrency,
        ttft_p95_ms=round(summary.ttft_p95_ms, 2),
        throughput_tps=round(summary.output_throughput_tps, 2),
        cost_per_1m_usd=round(summary.cost_per_1m_output_tokens_usd, 3),
    )


def run_all_pareto_sweeps(out_dir: Path | None = None) -> dict:
    gpu = get_profile("rtx_5060_ti_16g")
    summary = {}
    for w_name in WORKLOAD_PROFILES:
        pts = build_reference_sweep(w_name, gpu.hourly_price_usd)
        frontier = compute_pareto_frontier(pts)
        if out_dir is not None:
            render_pareto_svg(
                f"[SIMULATED BASELINE] {w_name} ({gpu.name})",
                pts,
                output_path=out_dir / f"pareto_{w_name}.svg",
            )
        summary[w_name] = {
            "total_points": len(pts),
            "pareto_optimal_count": len(frontier),
            "pareto_engines": sorted({p.engine for p in frontier}),
        }
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pareto 基准并发扫描")
    parser.add_argument("--url", default=None, help="若指定真实 OpenAI 接口地址，则执行在线 HTTP 压测")
    parser.add_argument("--model", default="qwen2.5-7b")
    parser.add_argument("--engine", default="vLLM")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    if args.url:
        pt = sweep_live_openai_endpoint(args.url, args.model, args.engine, concurrency=args.concurrency)
        print(json.dumps(pt.__dict__, indent=2, ensure_ascii=False))
    else:
        print(json.dumps(run_all_pareto_sweeps(out_dir=args.out_dir), indent=2, ensure_ascii=False))
