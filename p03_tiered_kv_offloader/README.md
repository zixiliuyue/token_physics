# Stage 3：KV 缓存与内存层次结构 (`p03_tiered_kv_offloader`)

> **第一性原理**：长上下文服务中最大的成本是显存。最便宜的 Token，就是把历史前缀缓存并复用、在冷热层级间异步迁出迁入、而不是同步阻塞重算的那个。

---

## 学习目标 & 前置依赖

1. **PagedAttention 与前缀共享**：通过固定块表与链式前缀哈希（CoW），消除外部碎片并复用多轮对话公共前缀。
2. **分块预填充（Chunked Prefill）**：按单步 Token 预算混排长 Prompt 与活跃 Decode，保护 ITL 尾延迟。
3. **三级零阻塞卸载**：实现 **GPU VRAM → Pinned CPU RAM → NVMe SSD** 溢出与异步预取，结合原生长时间流 DMA 实测 PCIe 重叠隐藏比例。
4. **前置**：Stage 2 KV Cache 显存公式；`cuda_learning` Day 10 (CUDA Streams)、Day 50 (PagedAttention)。

---

## 三级存储与双流重叠架构

```text
  [GPU 显存池 HOT_GPU] ◄── cudaMemcpyAsync (offload_stream) ──► [Pinned CPU RAM WARM_CPU]
         ▲                                                               │
         │ (compute_stream 同时跑 Decode，不阻塞！)                        ▼ 后台线程池/NVMe IO
         └─────────────── 预取提前就绪后切回 HOT_GPU ────────────── [NVMe SSD COLD_NVME]
```

---

## 目录与文件职责

```text
p03_tiered_kv_offloader/
├── CMakeLists.txt                   # 编译共享库 libtp_p03_dma.so 与独立基准 p03_async_dma_bench
├── cuda/async_dma_kv.cu             # Pageable vs Pinned 带宽对比 + Compute/Offload 双流重叠内核
├── kv_manager/
│   ├── block_table.py               # PagedBlockTable：物理块池、引用计数与链式 Prefix Hash
│   ├── chunked_prefill.py           # Token 预算调度器（优先保证 Decode 不被长 Prefill 饿死）
│   ├── kv_quantizer.py              # 对称 INT8 KV 落盘压缩，减半 PCIe/NVMe 迁移字节
│   ├── tier_storage.py              # 三级存储容器（真实写入临时 NVMe 二进制文件）
│   ├── eviction_policy.py           # LRU / LFU / Session-Aware 淘汰策略
│   ├── async_offloader.py           # 后台线程池非阻塞预取与水位线自动溢出
│   └── cuda_dma_bridge.py           # ctypes 调用 libtp_p03_dma.so
├── bench/sim_decode_loop.py         # 模拟 SSD 恢复下异步预取对 Decode ITL P99 的保护效果
└── tests/test_tiered_kv.py          # 前缀复用、NVMe 恢复、Chunked Prefill、INT8 精度与 DMA 桥接单测
```

---

## 编译与运行

```bash
# 1. 在 5060 Ti 实测 Pageable vs Pinned D2H 带宽及双流计算/卸载重叠比例
./build/p03_tiered_kv_offloader/p03_async_dma_bench

# 2. 运行 Python 三级 NVMe 卸载与非阻塞解码步仿真（无 GPU 可跑）
PYTHONPATH=. python3 p03_tiered_kv_offloader/bench/sim_decode_loop.py
```

---

## 量化验收标准（DoD）与动手挑战

- [ ] `p03_async_dma_bench` 验证 `Pinned` (cudaHostAlloc) 拷贝带宽显著高于 `Pageable`，且双流重叠相对串行有效隐藏传输延迟。
- [ ] `sim_decode_loop.py` 在触发 15ms NVMe 恢复期间，Decode 循环调用 `prefetch_async` 耗时 `< 8ms`、活跃步长不阻塞。
- **挑战**：在 `eviction_policy.py` 中接入前缀命中频率加权，测试多轮系统提示词在高压淘汰下的保留率。
