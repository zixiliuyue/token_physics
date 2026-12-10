"""多节点 MoE 专家并行（EP）All-to-All 路由通信建模。"""

from __future__ import annotations

from dataclasses import dataclass

from common.sim_cluster import VirtualRDMALink


@dataclass(frozen=True)
class MoEEPOverhead:
    ep_size: int
    tokens_routed_remote: float
    all_to_all_bytes_per_layer: int
    comm_ms_per_layer: float


def model_moe_ep_all_to_all(
    batch_tokens: int,
    hidden_size: int,
    top_k: int,
    ep_size: int,
    link: VirtualRDMALink,
    elem_bytes: int = 2,
) -> MoEEPOverhead:
    """计算单层 MoE Dispatch + Combine 两次 All-to-All 跨越节点的有效字节与延迟。"""
    if ep_size <= 1:
        return MoEEPOverhead(1, 0.0, 0, 0.0)
    # 均匀路由下，约 (ep_size - 1)/ep_size 比例的 token 激活会跨节点路由
    remote_frac = (ep_size - 1) / float(ep_size)
    routed = batch_tokens * top_k * remote_frac
    # Dispatch + Combine 双向传输
    bytes_moved = int(2 * routed * hidden_size * elem_bytes)
    comm_ms = link.transfer_time_ms(bytes_moved)
    return MoEEPOverhead(
        ep_size=ep_size,
        tokens_routed_remote=round(routed, 2),
        all_to_all_bytes_per_layer=bytes_moved,
        comm_ms_per_layer=round(comm_ms, 4),
    )
