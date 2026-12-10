# 内核融合为什么比买更贵的卡更有效：以 Triton Fused RMSNorm 与 FlashAttention 为例

## 1. 问题的物理本质
在 RTX 5060 Ti (448 GB/s GDDR7) 或 H100 (3.35 TB/s HBM3) 上，逐元素算子（Residual Add、RMSNorm、Softmax）的算术强度通常低于 **2 FLOP/Byte**，处于极度 **Memory-bound** 区间。未融合时，每次中间张量写回再读出都在白白消耗显存带宽。

## 2. 融合前后的 DRAM 流量核算
- **Residual + RMSNorm**：从 5 次全量张量访存压至 4 次（原地残差可至 3 次），直接节省 20%~40% HBM 流量。
- **FlashAttention (Online Softmax)**：在 `seq_len=8192, 32 heads` 下，彻底消除 `O(S²)` 注意力矩阵落地，DRAM 访问降低 **20 倍以上**。

## 3. CUDA Graph 消除 Launch Overhead
Decode 阶段每步只算 1 个 token，Python 逐层发射内核的 CPU 开销可达数毫秒。按 Batch 桶 `[1,2,4,8,16,32]` 捕获 CUDA Graph 后，整轮前向仅需一次图回放指令。
