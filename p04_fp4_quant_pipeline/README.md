# Stage 4：大规模量化与压缩 (`p04_fp4_quant_pipeline`)

> **第一性原理**：Decode 受显存带宽限制。把权重从 FP16 压缩到 FP4（每个权重 4-bit + 分组 Scale），理论上把每次解码必须搬运的显存字节压至 ~27.5%；但离群值会让粗糙量化毁掉困惑度，必须靠数学与分组校准证明精度权衡。

---

## 学习目标 & 前置依赖

1. **低比特谱系**：掌握 FP4 (E2M1 分组量化)、INT8 SmoothQuant (W8A8)、AWQ/GPTQ、2:4 半结构化稀疏与逐层混合精度。
2. **真 4-bit 位打包 CUDA 算子**：手写 `uint4`（128-bit 合并事务，一次读 32 个 FP4 权重）反量化 GEMV 内核，对比 FP16 基线实测加速比。
3. **困惑度评估**：使用滑窗 NLL 精准测量量化前后 $\Delta\text{PPL}$。
4. **前置**：Stage 1 Roofline（理解为什么 Decode 减字节就能加速）。

---

## E2M1 位打包与向量化访存布局

```text
  1 字节 uint8 = [ high_nibble (w[2i+1]) | low_nibble (w[2i]) ]   (bit3=符号, bit2..0=E2M1 码本索引)
  1 个 uint4 (16 字节) = 32 个连续 FP4 权重 ──► 刚好对齐 group_size=32 的单个 float Scale！
  Warp (32 线程) 协同读取一行权重并在寄存器内反量化累加，最后用 __shfl_down_sync 归约输出 y[row]。
```

---

## 目录与文件职责

```text
p04_fp4_quant_pipeline/
├── CMakeLists.txt                   # 编译 libtp_p04_fp4.so 与 p04_fp4_gemv_bench
├── cuda/fp4_e2m1_gemv.cu            # uint4 向量化 FP4 GEMV、FP16 对照内核、C ABI 与 PyTorch data_ptr 入口
├── quant/
│   ├── fp4_simulator.py             # E2M1 码本分组伪量化与 MSE / 余弦相似度分析
│   ├── cuda_fp4_bridge.py           # nibble 打包工具 + ctypes 调用主机/GPU 指针接口
│   ├── int8_smoothquant.py          # SmoothQuant 通道迁移因子 s_j 计算与对称 INT8
│   ├── sparsity_pruner.py           # 2:4 半结构化稀疏剪枝与硬件掩码验证
│   ├── mixed_precision_policy.py    # 首尾层/Router/高敏感层保留 FP8/FP16 混合精度策略
│   ├── calibrator.py                # 校准集激活范围统计与基础 PPL 公式
│   ├── ppl_evaluator.py             # 滑窗困惑度（NLL 序列 + HF/PyTorch 真模型评测）
│   └── awq_gptq_runner.py           # vLLM 各量化格式启动配方生成器
├── bench/vllm_quant_bench.py        # 跨模型系列（3B/7B/Mixtral/70B）5060 Ti 显存适配对比
└── tests/test_fp4_math.py           # 分组 MSE、SmoothQuant、2:4 稀疏与位打包尺寸单测
```

---

## 编译与运行

```bash
# 1. 在 5060 Ti 实测 FP16 vs uint4 向量化 FP4 GEMV 延迟与加速比 (N=4096, K=14336)
./build/p04_fp4_quant_pipeline/p04_fp4_gemv_bench

# 2. 生成 Dense/MoE 多模型量化显存对比矩阵（无卡可跑）
PYTHONPATH=. python3 p04_fp4_quant_pipeline/bench/vllm_quant_bench.py
```

---

## 量化验收标准（DoD）与动手挑战

- [ ] `test_compiled_so_numerical_parity` 核验 Python `pack_row_major_fp4` 与编译好的 `libtp_p04_fp4.so` 计算内积误差 `< 1e-4`。
- [ ] 在 `p04_fp4_gemv_bench` 实测出 FP4 向量化内核显著快于同矩阵 FP16 基线内核。
- **挑战**：用 `ppl_evaluator.py` 在 5060 Ti 上对比 `Qwen2.5-3B` FP16 与 AWQ/FP4 在 WikiText 片段上的实测 $\Delta\text{PPL}$。
