"""智能模型路由与智能体感知（Session-Aware）一致性哈希路由。"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class RoutingDecision:
    target_tier: str      # "small_edge_8b" | "frontier_70b"
    backend_worker: str   # 亲和命中的后端节点 ID（最大化 Prefix Cache 命中率）
    complexity_score: float


class SmartRouter:
    """结合提示词复杂度分级与会话前缀亲和性的双层路由器。"""

    def __init__(self, workers: List[str] | None = None) -> None:
        self.workers = workers or ["worker-0", "worker-1", "worker-2"]

    @staticmethod
    def score_complexity(prompt: str) -> float:
        """基于长度、代码/推理关键词快速评估任务复杂度 [0.0, 1.0]。"""
        score = min(0.5, len(prompt) / 1000.0)
        hard_markers = ("prove", "architecture", "cuda", "kernel", "optimize", "sql", "bug", "算法", "架构", "推导")
        low = prompt.lower()
        hits = sum(1 for m in hard_markers if m in low)
        return min(1.0, score + 0.25 * hits)

    def select_worker_for_session(self, session_id: str) -> str:
        """通过一致哈希将同一 Agent 会话固定到同一后端节点，保护前缀 KV 缓存。"""
        idx = int.from_bytes(hashlib.sha256(session_id.encode("utf-8")).digest()[:4], "little") % len(self.workers)
        return self.workers[idx]

    def route(self, prompt: str, session_id: str = "default") -> RoutingDecision:
        comp = self.score_complexity(prompt)
        tier = "frontier_70b" if comp >= 0.45 else "small_edge_8b"
        worker = self.select_worker_for_session(session_id)
        return RoutingDecision(target_tier=tier, backend_worker=worker, complexity_score=round(comp, 2))
