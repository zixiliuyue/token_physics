"""RDMA / NVLink KV Cache 传输通道封装与单机仿真。"""

from __future__ import annotations

from dataclasses import dataclass

from common.sim_cluster import VirtualRDMALink


@dataclass(frozen=True)
class KVTransferReceipt:
    request_id: str
    kv_bytes: int
    transfer_ms: float
    transport_backend: str


class RDMAKVChannel:
    """封装 Prefill → Decode 节点间逐层或整包 KV 句柄传输。"""

    def __init__(self, link: VirtualRDMALink | None = None) -> None:
        self.link = link or VirtualRDMALink("IB_400G_NIXL", effective_bandwidth_gbps=45.0, base_latency_us=5.0)

    def push_kv(self, request_id: str, kv_bytes: int, layer_pipelined: bool = True) -> KVTransferReceipt:
        """若启用逐层流水线（Layer-wise Overlap），只有最后一层 KV 传输暴露在关键路径上。"""
        raw_ms = self.link.transfer_time_ms(kv_bytes)
        exposed_ms = raw_ms * 0.15 if layer_pipelined else raw_ms
        return KVTransferReceipt(
            request_id=request_id,
            kv_bytes=kv_bytes,
            transfer_ms=round(exposed_ms, 4),
            transport_backend=self.link.name,
        )
