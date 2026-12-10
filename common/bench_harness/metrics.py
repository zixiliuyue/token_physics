"""统一压测指标与单位经济学核算模块（TTFT / ITL / Goodput / MFU / $/1M tokens）。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Sequence


@dataclass(frozen=True)
class RequestTrace:
    """单个推理请求的端到端时序记录。"""

    request_id: str
    prompt_tokens: int
    generated_tokens: int
    ttft_ms: float            # Time To First Token（毫秒）
    itl_ms_list: List[float]  # 每个解码 token 的 Inter-Token Latency（毫秒）
    total_latency_ms: float
    succeeded: bool = True

    @property
    def mean_itl_ms(self) -> float:
        """计算该请求平均字间延迟。"""
        if not self.itl_ms_list:
            return 0.0
        return sum(self.itl_ms_list) / len(self.itl_ms_list)


@dataclass(frozen=True)
class BenchmarkSummary:
    """一次压测窗口的汇总结果与单位成本。"""

    total_requests: int
    slo_compliant_requests: int
    goodput_rps: float
    output_throughput_tps: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    ttft_p99_ms: float
    itl_p50_ms: float
    itl_p95_ms: float
    itl_p99_ms: float
    cost_per_1m_output_tokens_usd: float


def percentile(values: Sequence[float], q: float) -> float:
    """线性插值计算分位数（0 <= q <= 100），避免空序列报错。"""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (q / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(ordered[lo])
    frac = pos - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def compute_mfu(
    active_params_billions: float,
    tokens_per_sec: float,
    gpu_peak_tflops: float,
    num_gpus: int = 1,
) -> float:
    """估算推理阶段模型算力利用率（Model FLOPs Utilization, MFU）。

    前向传播每个 token 近似消耗 2 * N_active FLOPs（不含 KV 注意力二次项）。
    """
    if gpu_peak_tflops <= 0 or num_gpus <= 0:
        return 0.0
    achieved_flops = 2.0 * (active_params_billions * 1e9) * tokens_per_sec
    peak_flops = gpu_peak_tflops * 1e12 * num_gpus
    return achieved_flops / peak_flops


def compute_cost_per_1m_tokens(
    hourly_cluster_cost_usd: float,
    effective_tokens_per_sec: float,
) -> float:
    """根据集群小时单价与有效吞吐计算每百万 Token 美元成本。"""
    if effective_tokens_per_sec <= 0:
        return float("inf")
    tokens_per_hour = effective_tokens_per_sec * 3600.0
    return (hourly_cluster_cost_usd / tokens_per_hour) * 1_000_000.0


def summarize_traces(
    traces: Iterable[RequestTrace],
    wall_time_sec: float,
    hourly_cluster_cost_usd: float,
    ttft_slo_ms: float = 500.0,
    itl_slo_ms: float = 50.0,
) -> BenchmarkSummary:
    """汇总请求日志并过滤出满足 TTFT/ITL SLO 的 Goodput。"""
    items = list(traces)
    if not items or wall_time_sec <= 0:
        return BenchmarkSummary(0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, float("inf"))

    ttfts = [t.ttft_ms for t in items if t.succeeded]
    all_itls = [x for t in items if t.succeeded for x in t.itl_ms_list]
    total_out_tokens = sum(t.generated_tokens for t in items if t.succeeded)
    compliant = [
        t
        for t in items
        if t.succeeded
        and t.ttft_ms <= ttft_slo_ms
        and (not t.itl_ms_list or percentile(t.itl_ms_list, 95) <= itl_slo_ms)
    ]

    tps = total_out_tokens / wall_time_sec
    return BenchmarkSummary(
        total_requests=len(items),
        slo_compliant_requests=len(compliant),
        goodput_rps=len(compliant) / wall_time_sec,
        output_throughput_tps=tps,
        ttft_p50_ms=percentile(ttfts, 50),
        ttft_p95_ms=percentile(ttfts, 95),
        ttft_p99_ms=percentile(ttfts, 99),
        itl_p50_ms=percentile(all_itls, 50),
        itl_p95_ms=percentile(all_itls, 95),
        itl_p99_ms=percentile(all_itls, 99),
        cost_per_1m_output_tokens_usd=compute_cost_per_1m_tokens(hourly_cluster_cost_usd, tps),
    )
