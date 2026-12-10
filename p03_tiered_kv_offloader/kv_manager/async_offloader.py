"""异步非阻塞 KV 卸载与预取调度器：保障解码主循环不被 SSD IO 阻塞。"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from typing import Dict, List

from p03_tiered_kv_offloader.kv_manager.block_table import BlockTier, PagedBlockTable
from p03_tiered_kv_offloader.kv_manager.eviction_policy import select_eviction_candidates
from p03_tiered_kv_offloader.kv_manager.tier_storage import TieredKVStorage


class AsyncKVOffloader:
    """后台线程池负责 NVMe 读写，主解码循环通过轮询 Future 就绪态实现零阻塞调度。"""

    def __init__(
        self,
        table: PagedBlockTable,
        storage: TieredKVStorage,
        max_workers: int = 2,
        simulated_nvme_delay_s: float = 0.0,
    ) -> None:
        self.table = table
        self.storage = storage
        self.simulated_nvme_delay_s = simulated_nvme_delay_s
        self._executor = ThreadPoolExecutor(max_workers=max_workers)
        self._inflight_restores: Dict[int, Future] = {}

    def enforce_watermarks(self) -> List[int]:
        """当 GPU/CPU 池超过容量上限时，将闲置块逐级溢出到下一层级。"""
        offloaded: List[int] = []
        over_gpu = len(self.storage.gpu_pool) - self.storage.gpu_capacity_blocks
        if over_gpu > 0:
            victims = select_eviction_candidates(self.table.blocks.values(), BlockTier.HOT_GPU, over_gpu)
            for v in victims:
                if v.block_id in self.storage.gpu_pool:
                    self.storage.move_gpu_to_cpu(v.block_id)
                    v.tier = BlockTier.WARM_CPU
                    offloaded.append(v.block_id)

        over_cpu = len(self.storage.cpu_pool) - self.storage.cpu_capacity_blocks
        if over_cpu > 0:
            victims = select_eviction_candidates(self.table.blocks.values(), BlockTier.WARM_CPU, over_cpu)
            for v in victims:
                if v.block_id in self.storage.cpu_pool:
                    self.storage.move_cpu_to_nvme(v.block_id, self.simulated_io_delay())
                    v.tier = BlockTier.COLD_NVME
                    offloaded.append(v.block_id)
        return offloaded

    def simulated_io_delay(self) -> float:
        return self.simulated_nvme_delay_s

    def prefetch_async(self, block_id: int) -> None:
        """非阻塞提交冷块预取任务；主循环可立即返回继续执行其他就绪请求的解码。"""
        meta = self.table.blocks[block_id]
        if meta.tier == BlockTier.HOT_GPU or block_id in self._inflight_restores:
            return
        if meta.tier == BlockTier.WARM_CPU:
            self.storage.restore_cpu_to_gpu(block_id)
            meta.tier = BlockTier.HOT_GPU
            return

        meta.tier = BlockTier.MIGRATING

        def _restore_job() -> bytes:
            return self.storage.restore_nvme_to_gpu(block_id, self.simulated_nvme_delay_s)

        self._inflight_restores[block_id] = self._executor.submit(_restore_job)

    def poll_ready(self, block_id: int) -> bool:
        """非阻塞检查块是否已恢复进 GPU 显存。"""
        meta = self.table.blocks[block_id]
        if meta.tier == BlockTier.HOT_GPU:
            return True
        fut = self._inflight_restores.get(block_id)
        if fut is not None and fut.done():
            fut.result()  # 如有异常立即暴露
            del self._inflight_restores[block_id]
            meta.tier = BlockTier.HOT_GPU
            return True
        return False

    def shutdown(self) -> None:
        self._executor.shutdown(wait=True)
