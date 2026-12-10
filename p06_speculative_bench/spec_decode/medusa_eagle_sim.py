"""Medusa / EAGLE 树状草稿（Tree Attention Mask）分支验证原型。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class DraftTreeNode:
    node_id: int
    token_id: int
    parent_id: int  # -1 表示根节点


def build_tree_attention_mask(nodes: List[DraftTreeNode]) -> List[List[int]]:
    """根据树拓扑生成下三角树状注意力可见性掩码（1=可见，0=遮蔽）。"""
    ancestors: Dict[int, set[int]] = {}
    for nd in nodes:
        anc = {nd.node_id}
        if nd.parent_id >= 0 and nd.parent_id in ancestors:
            anc |= ancestors[nd.parent_id]
        ancestors[nd.node_id] = anc

    n = len(nodes)
    mask = [[0] * n for _ in range(n)]
    for i, ni in enumerate(nodes):
        for j, nj in enumerate(nodes):
            if nj.node_id in ancestors[ni.node_id]:
                mask[i][j] = 1
    return mask
