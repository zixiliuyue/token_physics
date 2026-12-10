"""三级存储池抽象：GPU 显存池（或兼容张量槽）→ Pinned CPU RAM → NVMe SSD 目录文件。"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict


class TieredKVStorage:
    """封装三级 KV 数据读写，支持真实 NVMe 文件持久化落盘与恢复。"""

    def __init__(self, nvme_dir: Path, gpu_capacity_blocks: int = 8, cpu_capacity_blocks: int = 16) -> None:
        self.nvme_dir = nvme_dir
        self.nvme_dir.mkdir(parents=True, exist_ok=True)
        self.gpu_capacity_blocks = gpu_capacity_blocks
        self.cpu_capacity_blocks = cpu_capacity_blocks

        self.gpu_pool: Dict[int, bytes] = {}
        self.cpu_pool: Dict[int, bytes] = {}
        self.nvme_index: Dict[int, Path] = {}

    def put_gpu(self, block_id: int, payload: bytes) -> None:
        self.gpu_pool[block_id] = payload

    def move_gpu_to_cpu(self, block_id: int) -> None:
        data = self.gpu_pool.pop(block_id)
        self.cpu_pool[block_id] = data

    def move_cpu_to_nvme(self, block_id: int, simulated_io_delay_s: float = 0.0) -> Path:
        data = self.cpu_pool.pop(block_id)
        if simulated_io_delay_s > 0:
            time.sleep(simulated_io_delay_s)
        fpath = self.nvme_dir / f"kv_block_{block_id}.bin"
        fpath.write_bytes(data)
        self.nvme_index[block_id] = fpath
        return fpath

    def restore_nvme_to_gpu(self, block_id: int, simulated_io_delay_s: float = 0.0) -> bytes:
        fpath = self.nvme_index[block_id]
        if simulated_io_delay_s > 0:
            time.sleep(simulated_io_delay_s)
        data = fpath.read_bytes()
        # 经 CPU Pinned Buffer 中转回 GPU，符合 PCIe 物理路径
        self.cpu_pool[block_id] = data
        self.gpu_pool[block_id] = self.cpu_pool.pop(block_id)
        return data

    def restore_cpu_to_gpu(self, block_id: int) -> bytes:
        data = self.cpu_pool.pop(block_id)
        self.gpu_pool[block_id] = data
        return data
