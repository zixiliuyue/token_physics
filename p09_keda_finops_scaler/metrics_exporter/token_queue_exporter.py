"""Prometheus 队列深度指标导出器：向 KEDA 暴露 pending_tokens、kv_cache_pct 与 ttft_p95。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class QueueTelemetryState:
    model_name: str
    pending_tokens: int
    waiting_requests: int
    kv_cache_utilization_pct: float
    ttft_p95_ms: float


def render_prometheus_metrics(state: QueueTelemetryState) -> str:
    """输出标准 Prometheus 文本格式指标，供 KEDA Prometheus Scaler 抓取。"""
    labels = f'model="{state.model_name}"'
    return "\n".join([
        "# HELP inference_pending_tokens_total Total tokens waiting in prefill/decode queue",
        "# TYPE inference_pending_tokens_total gauge",
        f"inference_pending_tokens_total{{{labels}}} {state.pending_tokens}",
        "# HELP inference_waiting_requests Current queued requests",
        "# TYPE inference_waiting_requests gauge",
        f"inference_waiting_requests{{{labels}}} {state.waiting_requests}",
        "# HELP inference_kv_cache_utilization_pct Active KV block pool occupancy percentage",
        "# TYPE inference_kv_cache_utilization_pct gauge",
        f"inference_kv_cache_utilization_pct{{{labels}}} {state.kv_cache_utilization_pct:.2f}",
        "# HELP inference_ttft_p95_ms P95 Time-To-First-Token latency in milliseconds",
        "# TYPE inference_ttft_p95_ms gauge",
        f"inference_ttft_p95_ms{{{labels}}} {state.ttft_p95_ms:.2f}",
        "",
    ])
