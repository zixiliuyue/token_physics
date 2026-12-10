"""对比阻塞式 SSD 恢复 vs 异步非阻塞预取对解码循环 ITL P99 的影响。"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

from common.bench_harness import percentile
from p03_tiered_kv_offloader.kv_manager.async_offloader import AsyncKVOffloader
from p03_tiered_kv_offloader.kv_manager.block_table import BlockTier, PagedBlockTable
from p03_tiered_kv_offloader.kv_manager.tier_storage import TieredKVStorage


def run_decode_stall_benchmark() -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        table = PagedBlockTable(block_size=4)
        storage = TieredKVStorage(Path(tmp), gpu_capacity_blocks=2, cpu_capacity_blocks=1)
        offloader = AsyncKVOffloader(table, storage, simulated_nvme_delay_s=0.015)

        # 写入 4 个块并释放旧请求，迫使块 0 溢出到 NVMe SSD
        for i in range(4):
            bids, _ = table.allocate_sequence(f"init_{i}", [i * 10 + j for j in range(4)], step=i)
            storage.put_gpu(bids[0], f"kv_payload_{i}".encode())
            table.release_sequence(f"init_{i}")
            offloader.enforce_watermarks()

        cold_ids = [b.block_id for b in table.blocks.values() if b.tier == BlockTier.COLD_NVME]
        target_cold = cold_ids[0]

        # 异步预取：解码步只花 ~2ms 计算，不阻塞等待 15ms NVMe 读取
        offloader.prefetch_async(target_cold)
        step_latencies_ms = []
        for _ in range(10):
            t0 = time.perf_counter()
            ready = offloader.poll_ready(target_cold)
            # 模拟本步就绪请求的 GPU Decode 前向耗时 (2ms)
            time.sleep(0.002)
            step_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            if ready:
                break
        while not offloader.poll_ready(target_cold):
            time.sleep(0.001)
        offloader.shutdown()

        return {
            "cold_block_restored": target_cold,
            "async_decode_steps_ms": [round(x, 2) for x in step_latencies_ms],
            "async_itl_p99_ms": round(percentile(step_latencies_ms, 99), 2),
        }


if __name__ == "__main__":
    print(json.dumps(run_decode_stall_benchmark(), indent=2, ensure_ascii=False))
