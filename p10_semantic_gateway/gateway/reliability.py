"""可靠性保护机制：令牌桶限流、熔断器与多级回退链。"""

from __future__ import annotations

import time
from dataclasses import dataclass


class TokenBucketRateLimiter:
    """按租户限制每秒请求速率（RPS），防止突发流量打穿后端队列。"""

    def __init__(self, rate_per_sec: float, capacity: float) -> None:
        self.rate_per_sec = rate_per_sec
        self.capacity = capacity
        self.tokens = capacity
        self.last_refill = time.monotonic()

    def allow(self, cost: float = 1.0, now: float | None = None) -> bool:
        cur = time.monotonic() if now is None else now
        elapsed = max(0.0, cur - self.last_refill)
        self.tokens = min(self.capacity, self.tokens + elapsed * self.rate_per_sec)
        self.last_refill = cur
        if self.tokens >= cost:
            self.tokens -= cost
            return True
        return False


@dataclass
class CircuitBreaker:
    """当上游连续失败达到阈值时快速熔断，直接走 Fallback 避免线程堆积雪崩。"""

    failure_threshold: int = 3
    recovery_timeout_s: float = 10.0
    failures: int = 0
    opened_at: float | None = None

    def is_open(self, now: float | None = None) -> bool:
        if self.opened_at is None:
            return False
        cur = time.monotonic() if now is None else now
        if cur - self.opened_at >= self.recovery_timeout_s:
            # 半开探测恢复
            self.opened_at = None
            self.failures = 0
            return False
        return True

    def record_success(self) -> None:
        self.failures = 0
        self.opened_at = None

    def record_failure(self, now: float | None = None) -> None:
        self.failures += 1
        if self.failures >= self.failure_threshold:
            self.opened_at = time.monotonic() if now is None else now
