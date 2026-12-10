# Stage 3: KV 缓存与内存层次结构 (`p03_tiered_kv_offloader`)

实现 PagedAttention 物理页表、前缀哈希共享、分块预填充（Chunked Prefill）、KV INT8 压缩以及 **GPU VRAM → Pinned CPU RAM → NVMe SSD** 异步非阻塞分级卸载与预取。

```bash
python3 p03_tiered_kv_offloader/bench/sim_decode_loop.py
```
