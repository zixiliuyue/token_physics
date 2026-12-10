"""KEDA 队列驱动的 Spot GPU 供应与优雅排空（Graceful Drain）控制器。"""

from __future__ import annotations

import math
from typing import List

from common.sim_cluster import VirtualWorkerNode


class SpotAutoscaleController:
    """根据待处理 Token 深度扩缩 Spot GPU 池，并在队列归零或收到抢占信号时优雅排空。"""

    def __init__(
        self,
        tokens_per_replica: int = 4096,
        min_replicas: int = 0,
        max_replicas: int = 16,
    ) -> None:
        self.tokens_per_replica = tokens_per_replica
        self.min_replicas = min_replicas
        self.max_replicas = max_replicas
        self.nodes: List[VirtualWorkerNode] = []
        self._next_id = 0

    def desired_replicas(self, pending_tokens: int) -> int:
        if pending_tokens <= 0:
            return self.min_replicas
        raw = math.ceil(pending_tokens / self.tokens_per_replica)
        return max(self.min_replicas, min(self.max_replicas, raw))

    def reconcile(self, pending_tokens: int) -> dict:
        """执行一次扩缩容对齐：扩容拉起 READY Spot 节点；缩容先标 DRAINING 待存量清零再销毁。"""
        target = self.desired_replicas(pending_tokens)
        ready_nodes = [n for n in self.nodes if n.state == "READY"]

        if len(ready_nodes) < target:
            to_add = target - len(ready_nodes)
            for _ in range(to_add):
                self.nodes.append(VirtualWorkerNode(f"spot-{self._next_id}", role="colocated", is_spot=True))
                self._next_id += 1
        elif len(ready_nodes) > target:
            to_drain = len(ready_nodes) - target
            # 优先摘除当前活跃请求最少的节点
            for n in sorted(ready_nodes, key=lambda x: x.active_requests)[:to_drain]:
                n.mark_draining("queue_drained_scale_in")

        # 回收所有已排空（active_requests == 0）的 DRAINING 节点
        terminated = [n.node_id for n in self.nodes if n.state == "DRAINING" and n.active_requests == 0]
        self.nodes = [n for n in self.nodes if n.node_id not in terminated]
        return {
            "desired": target,
            "active_ready": sum(1 for n in self.nodes if n.state == "READY"),
            "draining": sum(1 for n in self.nodes if n.state == "DRAINING"),
            "terminated": terminated,
        }

    def handle_spot_preemption(self, node_id: str) -> bool:
        """模拟收到云厂商 2 分钟 Spot 回收预警：立即切入 DRAINING 止损。"""
        for n in self.nodes:
            if n.node_id == node_id and n.state == "READY":
                n.mark_draining("spot_preemption_notice")
                return True
        return False
