"""AI 网关 TTFT / ITL SLO 可观测性追踪与 Chaos 故障注入控制状态。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from common.bench_harness import percentile


@dataclass
class GatewayTelemetry:
    total_requests: int = 0
    cache_hits: int = 0
    fallback_count: int = 0
    outage_503_count: int = 0
    ttft_samples_ms: List[float] = field(default_factory=list)
    chaos_force_503: bool = False

    def record(self, backend: str, status_code: int, ttft_ms: float) -> None:
        self.total_requests += 1
        self.ttft_samples_ms.append(ttft_ms)
        if backend == "semantic-cache":
            self.cache_hits += 1
        elif backend == "fallback-backup":
            self.fallback_count += 1
        if status_code == 503:
            self.outage_503_count += 1

    def snapshot(self) -> dict:
        return {
            "total_requests": self.total_requests,
            "cache_hit_rate_pct": round(self.cache_hits / max(self.total_requests, 1) * 100.0, 2),
            "fallback_count": self.fallback_count,
            "outage_503_count": self.outage_503_count,
            "ttft_p50_ms": round(percentile(self.ttft_samples_ms, 50), 2),
            "ttft_p95_ms": round(percentile(self.ttft_samples_ms, 95), 2),
            "chaos_force_503": self.chaos_force_503,
        }
