"""三级 KV 缓存淘汰策略：支持 LRU、LFU 与会话优先级感知（Session-Aware）。"""

from __future__ import annotations

from typing import Iterable, List

from p03_tiered_kv_offloader.kv_manager.block_table import BlockTier, PhysicalBlockMeta


def select_eviction_candidates(
    blocks: Iterable[PhysicalBlockMeta],
    target_tier: BlockTier,
    count: int,
    policy: str = "session_aware",
) -> List[PhysicalBlockMeta]:
    """挑选处于指定层级且当前无活跃引用（ref_count == 0）的可淘汰块。"""
    eligible = [b for b in blocks if b.tier == target_tier and b.ref_count == 0]
    if policy == "lru":
        eligible.sort(key=lambda b: b.last_access_step)
    elif policy == "lfu":
        eligible.sort(key=lambda b: (b.access_freq, b.last_access_step))
    elif policy == "session_aware":
        # 优先淘汰低会话优先级、最久未访问且频率低的块
        eligible.sort(key=lambda b: (b.session_priority, b.last_access_step, b.access_freq))
    else:
        raise ValueError(f"不支持的淘汰策略: {policy}")
    return eligible[:count]
