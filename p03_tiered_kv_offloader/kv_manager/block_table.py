"""PagedAttention 物理页表、前缀哈希共享与三级状态机。"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple


class BlockTier(str, Enum):
    HOT_GPU = "HOT_GPU"
    WARM_CPU = "WARM_CPU"
    COLD_NVME = "COLD_NVME"
    MIGRATING = "MIGRATING"


@dataclass
class PhysicalBlockMeta:
    """单个物理 KV 块的元数据与生命周期状态。"""

    block_id: int
    prefix_hash: Optional[str] = None
    tier: BlockTier = BlockTier.HOT_GPU
    ref_count: int = 0
    last_access_step: int = 0
    access_freq: int = 0
    session_priority: int = 0  # 值越大代表活跃会话权重越高，越不容易被淘汰


class PagedBlockTable:
    """管理逻辑请求序列到物理 KV 块的映射，并支持多轮会话 Prefix 复用（Copy-on-Write）。"""

    def __init__(self, block_size: int = 16) -> None:
        self.block_size = block_size
        self._next_block_id = 0
        self.blocks: Dict[int, PhysicalBlockMeta] = {}
        self.seq_tables: Dict[str, List[int]] = {}
        self.prefix_index: Dict[str, int] = {}

    @staticmethod
    def hash_token_chunk(parent_hash: str, token_ids: Tuple[int, ...]) -> str:
        """链式哈希：保证只有完整一致的历史前缀才命中复用。"""
        h = hashlib.sha256()
        h.update(parent_hash.encode("utf-8"))
        h.update(",".join(str(t) for t in token_ids).encode("utf-8"))
        return h.hexdigest()[:16]

    def allocate_sequence(self, seq_id: str, token_ids: List[int], step: int = 0) -> Tuple[List[int], int]:
        """为序列分配逻辑块；命中完整前缀块则直接增加引用计数实现零重算复用。"""
        allocated: List[int] = []
        cache_hits = 0
        parent_hash = "ROOT"

        for i in range(0, len(token_ids), self.block_size):
            chunk = tuple(token_ids[i : i + self.block_size])
            is_full = len(chunk) == self.block_size
            prefix_hash = self.hash_token_chunk(parent_hash, chunk) if is_full else None

            if prefix_hash and prefix_hash in self.prefix_index:
                bid = self.prefix_index[prefix_hash]
                meta = self.blocks[bid]
                meta.ref_count += 1
                meta.last_access_step = step
                meta.access_freq += 1
                allocated.append(bid)
                cache_hits += 1
                parent_hash = prefix_hash
                continue

            bid = self._next_block_id
            self._next_block_id += 1
            meta = PhysicalBlockMeta(
                block_id=bid,
                prefix_hash=prefix_hash,
                tier=BlockTier.HOT_GPU,
                ref_count=1,
                last_access_step=step,
                access_freq=1,
            )
            self.blocks[bid] = meta
            if prefix_hash:
                self.prefix_index[prefix_hash] = bid
                parent_hash = prefix_hash
            allocated.append(bid)

        self.seq_tables[seq_id] = allocated
        return allocated, cache_hits

    def release_sequence(self, seq_id: str) -> None:
        """释放序列对块的引用计数；ref_count 降为 0 后仍保留内容供后续卸载或前缀复用。"""
        for bid in self.seq_tables.pop(seq_id, []):
            if bid in self.blocks:
                self.blocks[bid].ref_count = max(0, self.blocks[bid].ref_count - 1)
