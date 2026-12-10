"""Stage 3 分级 KV 缓存、前缀共享、INT8 压缩与异步预取单元测试。"""

import tempfile
import time
import unittest
from pathlib import Path

from p03_tiered_kv_offloader.kv_manager.async_offloader import AsyncKVOffloader
from p03_tiered_kv_offloader.kv_manager.block_table import BlockTier, PagedBlockTable
from p03_tiered_kv_offloader.kv_manager.chunked_prefill import (
    ActiveSequenceState,
    ChunkedPrefillScheduler,
)
from p03_tiered_kv_offloader.kv_manager.cuda_dma_bridge import run_native_dma_bench
from p03_tiered_kv_offloader.kv_manager.kv_quantizer import dequantize_kv_int8, quantize_kv_int8
from p03_tiered_kv_offloader.kv_manager.tier_storage import TieredKVStorage


class TestStage3TieredKV(unittest.TestCase):
    def test_prefix_sharing_and_three_tier_nvme_restore(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            table = PagedBlockTable(block_size=4)
            storage = TieredKVStorage(Path(tmp), gpu_capacity_blocks=1, cpu_capacity_blocks=1)
            offloader = AsyncKVOffloader(table, storage, simulated_nvme_delay_s=0.01)

            # 分配 3 个无引用的块触发 GPU -> CPU -> NVMe 逐级溢出
            for idx in range(3):
                bids, _ = table.allocate_sequence(f"s{idx}", [idx * 10 + j for j in range(4)], step=idx)
                storage.put_gpu(bids[0], f"data_{idx}".encode())
                table.release_sequence(f"s{idx}")
                offloader.enforce_watermarks()

            cold_blocks = [b for b in table.blocks.values() if b.tier == BlockTier.COLD_NVME]
            self.assertEqual(len(cold_blocks), 1)
            cold_id = cold_blocks[0].block_id

            # 非阻塞预取调用应立即返回（远小于 10ms NVMe 延迟）
            t0 = time.perf_counter()
            offloader.prefetch_async(cold_id)
            call_ms = (time.perf_counter() - t0) * 1000.0
            self.assertLess(call_ms, 8.0)

            while not offloader.poll_ready(cold_id):
                time.sleep(0.002)
            self.assertEqual(table.blocks[cold_id].tier, BlockTier.HOT_GPU)
            self.assertEqual(storage.gpu_pool[cold_id], b"data_0")
            offloader.shutdown()

            # 多轮会话前缀复用命中测试
            _, hits1 = table.allocate_sequence("turn1", [1, 2, 3, 4, 5, 6], step=10)
            _, hits2 = table.allocate_sequence("turn2", [1, 2, 3, 4, 9, 9], step=11)
            self.assertEqual(hits1, 0)
            self.assertEqual(hits2, 1)

    def test_chunked_prefill_protects_decode_requests(self) -> None:
        sched = ChunkedPrefillScheduler(max_tokens_per_step=128)
        seqs = [
            ActiveSequenceState("decode_1", total_prompt_tokens=100, prefilled_tokens=100, max_new_tokens=5),
            ActiveSequenceState("long_prefill", total_prompt_tokens=300, prefilled_tokens=0, max_new_tokens=5),
        ]
        plan = sched.schedule_step(seqs)
        self.assertEqual(plan.decode_seq_ids, ["decode_1"])
        self.assertEqual(plan.prefill_chunks, [("long_prefill", 127)])
        self.assertEqual(plan.total_tokens_scheduled, 128)

    def test_kv_int8_roundtrip_error_bounded(self) -> None:
        vec = [0.25, -1.5, 3.0, -0.1, 0.8]
        packed, scale = quantize_kv_int8(vec)
        restored = dequantize_kv_int8(packed, scale)
        for a, b in zip(vec, restored):
            self.assertLess(abs(a - b), 0.03)

    def test_native_cuda_dma_bridge_handles_headless_gracefully(self) -> None:
        res = run_native_dma_bench(kv_bytes=1024 * 1024)
        self.assertIsInstance(res.available, bool)


if __name__ == "__main__":
    unittest.main()
