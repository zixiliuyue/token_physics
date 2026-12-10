# Stage 7：内核级优化 (`p07_triton_kernel_opt`)

> **第一性原理**：PyTorch 框架抽象虽然好写，但每个独立算子都会把中间张量写回 HBM 再读出。用 Triton 或手写 `.cu` 把 `Residual Add + RMSNorm` 与 `Attention` 融进片上 SRAM/寄存器，再套上 CUDA Graph 消除 CPU Launch 开销，能解锁硬件采购都追不上的收益。

---

## 学习目标 & 前置依赖

1. **Triton 融合算子**：掌握 `triton_fused_rmsnorm.py` 与 `triton_flash_attn.py`（Tiled Online-Softmax）片上融合写法。
2. **手写 CUDA `.cu` 对标**：用 `float4` 向量化 + 两级 Warp-Shuffle 归约编写 `fused_rmsnorm.cu`，与 Triton 和 PyTorch 四方同台测速。
3. **FlashAttention-3 & CUDA Graph**：理解 Hopper TMA/WGMMA/FP8 异步流水机制，并使用 Batch 分桶预捕获 CUDA Graph。
4. **前置**：Stage 1 Roofline（理解带宽节省对 Memory-bound 算子的直接收益）；`cuda_learning` Day 41–47 (Triton)。

---

## 算子融合 HBM 流量对比

```text
  未融合 PyTorch: Add(读x, 读res, 写new_res = 3T) ──► RMSNorm(读new_res, 写out = 2T)  [共 5T]
  融合 Triton/.cu: 单核读 x, res 进寄存器 ──► 写入 new_res, out，中间结果不回落 HBM [共 4T，节省 20%+]
  FlashAttention:  片上分块 Online Softmax (m_i, l_i)，彻底消灭 S×S 中间矩阵落地    [节省 15x~20x+]
```

---

## 目录与文件职责

```text
p07_triton_kernel_opt/
├── CMakeLists.txt                   # 编译 libtp_p07_rmsnorm.so 与 p07_fused_rmsnorm_bench
├── cuda/fused_rmsnorm.cu            # float4 + Warp-Shuffle 手写 CUDA 融合核与 data_ptr 入口
├── kernels/
│   ├── triton_fused_rmsnorm.py      # Triton 融合 Add+RMSNorm（附纯 Python FP32 参考与 PyTorch 降级）
│   ├── triton_flash_attn.py         # Triton Online-Softmax FlashAttention 内核与参考实现
│   ├── fa3_hopper_bench.py          # FA-2 / FA-3 (TMA/WGMMA/FP8) / Triton 架构对照与设备检测
│   ├── cuda_graph_wrapper.py        # 静态 Batch 桶 [1,2,4,8,16,32] CUDA Graph 捕获回放封装
│   └── cuda_rmsnorm_bridge.py       # ctypes 调用 libtp_p07_rmsnorm.so
├── bench/
│   ├── compare_pytorch.py           # PyTorch Eager vs Triton vs 手写 CUDA 四方延迟对比
│   └── ncu_bandwidth_audit.sh       # Nsight Compute 抓取 dram__bytes.sum 对比脚本
├── docs/kernel_teardown_draft.md    # 公开内核优化技术拆解文章草稿
└── tests/test_triton_correctness.py # RMSNorm 精度、Online Softmax 等价性与 CUDA Graph 分桶单测
```

---

## 编译与运行

```bash
# 1. 在 5060 Ti 实测手写 CUDA float4 融合 Add+RMSNorm 带宽 (4096x4096 FP32)
./build/p07_triton_kernel_opt/p07_fused_rmsnorm_bench

# 2. 运行四方对比与 FA-3 架构适配检测（安装 PyTorch+Triton 后自动跑真实 GPU 计时）
PYTHONPATH=. python3 p07_triton_kernel_opt/bench/compare_pytorch.py
```

---

## 量化验收标准（DoD）与动手挑战

- [ ] `test_online_softmax_matches_naive_attention_exactly` 证明分块 Online Softmax 与标准两遍法误差 `< 1e-6`。
- [ ] `test_compiled_so_numerical_parity` 证明手写 `.cu` 融合核与参考实现误差 `< 1e-5`。
- **挑战**：在 5060 Ti 上跑通 `ncu_bandwidth_audit.sh`，把真实抓到的 DRAM 字节对比图填入 `docs/kernel_teardown_draft.md`。
