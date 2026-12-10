# Stage 7: 内核级优化 (`p07_triton_kernel_opt`)

对比 PyTorch Eager、`torch.compile`、Triton 融合算子（Fused Residual+RMSNorm / Tiled FlashAttention）、FlashAttention-3（TMA/WGMMA/FP8）与 CUDA Graph 在减少 HBM 往返访问和 Kernel Launch 开销上的收益。

```bash
# 运行数值对齐与性能对比（无 Triton/GPU 环境自动验证数学参考路径）
python3 p07_triton_kernel_opt/bench/compare_pytorch.py
```
