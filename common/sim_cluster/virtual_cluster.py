"""单机仿真底座：为 Stage 8/9 提供可精确复现的 RDMA 链路、Token 队列与 Spot 抢占事件总线。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass(frozen=True)
class VirtualRDMALink:
    """模拟多节点间的 NVLink / InfiniBand / RoCE 传输物理模型。"""

    name: str
    effective_bandwidth_gbps: float  # 实测有效带宽（GB/s，如 400Gbps IB 有效约 45 GB/s）
    base_latency_us: float           # 协议握手与首字节基础延迟（微秒）

    def transfer_time_ms(self, payload_bytes: int) -> float:
        """计算传输 payload_bytes 所需的毫秒耗时。"""
        if payload_bytes <= 0:
            return self.base_latency_us / 1000.0
        bw_bytes_per_ms = self.effective_bandwidth_gbps * 1e6  # 1 GB/s = 1e6 Byte/ms
        return (self.base_latency_us / 1000.0) + (payload_bytes / bw_bytes_per_ms)


@dataclass
class VirtualWorkerNode:
    """模拟集群中的单个推理节点（用于 P/D 分离与 KEDA 扩缩容测试）。"""

    node_id: str
    role: str  # "prefill" | "decode" | "colocated"
    is_spot: bool = False
    state: str = "READY"  # READY | DRAINING | TERMINATED
    pending_tokens: int = 0
    active_requests: int = 0
    kv_utilization_pct: float = 0.0
    history_events: List[str] = field(default_factory=list)

    def mark_draining(self, reason: str) -> None:
        """进入优雅排空状态：拒绝新流量但允许存量解码完成。"""
        self.state = "DRAINING"
        self.history_events.append(f"DRAINING: {reason}")
