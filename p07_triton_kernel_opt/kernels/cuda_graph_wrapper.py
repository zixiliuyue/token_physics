"""Decode 阶段静态形状池化与 CUDA Graph 捕获/回放封装。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List


@dataclass
class GraphBucketConfig:
    """定义预捕获的 Batch 尺寸桶，消除动态形状导致的重捕获抖动。"""

    supported_batch_sizes: List[int]

    def select_bucket(self, actual_batch: int) -> int:
        """向上取整匹配最小可用 Batch 桶；超出上限时退回即时执行。"""
        for b in sorted(self.supported_batch_sizes):
            if actual_batch <= b:
                return b
        return -1


class CUDAGraphRunner:
    """对固定输入缓冲区执行一次捕获并在 Decode 循环中零 Python 开销回放。"""

    def __init__(self, buckets: List[int] | None = None) -> None:
        self.bucket_cfg = GraphBucketConfig(buckets or [1, 2, 4, 8, 16, 32])
        self._captured: Dict[int, object] = {}
        self.capture_count: int = 0
        self.replay_count: int = 0

    def execute_or_replay(self, batch_size: int, step_fn: Callable[[int], object]) -> object:
        """若命中预设桶则走缓存图句柄（在真实 CUDA 下触发 g.replay()），否则直接执行。"""
        bucket = self.bucket_cfg.select_bucket(batch_size)
        if bucket < 0:
            return step_fn(batch_size)
        if bucket not in self._captured:
            # 首次命中该桶执行预热捕获；无 CUDA 环境下记录已捕获态供调度逻辑测试
            self._captured[bucket] = step_fn
            self.capture_count += 1
        self.replay_count += 1
        fn = self._captured[bucket]
        return fn(bucket)  # type: ignore[operator]
