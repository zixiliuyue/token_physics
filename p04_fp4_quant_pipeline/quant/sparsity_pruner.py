"""2:4 半结构化稀疏剪枝与硬件合法性检查。"""

from __future__ import annotations

from typing import List, Sequence, Tuple


def prune_2_4_structured(weights: Sequence[float]) -> Tuple[List[float], List[int]]:
    """每 4 个连续权重中保留绝对值最大的 2 个（其余置零），满足 NVIDIA Sparse Tensor Core 硬件格式。"""
    if len(weights) % 4 != 0:
        raise ValueError("2:4 稀疏剪枝要求元素长度是 4 的倍数")
    pruned: List[float] = []
    mask: List[int] = []
    for i in range(0, len(weights), 4):
        blk = list(weights[i : i + 4])
        top2 = sorted(range(4), key=lambda idx: abs(blk[idx]), reverse=True)[:2]
        top_set = set(top2)
        for j in range(4):
            if j in top_set:
                pruned.append(blk[j])
                mask.append(1)
            else:
                pruned.append(0.0)
                mask.append(0)
    return pruned, mask


def verify_2_4_mask(mask: Sequence[int]) -> bool:
    """验证每 4 元组中非零掩码数严格 <= 2。"""
    if len(mask) % 4 != 0:
        return False
    return all(sum(mask[i : i + 4]) <= 2 for i in range(0, len(mask), 4))
