# Stage 1：系统基础与 GPU 架构 (`p01_silicon_roofline`)

> **第一性原理**：推理性能不是玄学，而是电子在硅片内的物理移动速度。如果你不知道算子受限于 **GDDR7/HBM 显存带宽** 还是 **Tensor Core 算力**，所有调优都是盲人摸象。

---

## 学习目标 & 前置依赖

1. **量化测量**：实测 GPU 的真实显存拷贝带宽（`float4` 合并访存）、CUDA Core FP32 峰值、Tensor Core WMMA FP16 峰值。
2. **屋顶线扫频**：用可调算术强度内核实测 $I \in [0.25, 256]$ 曲线，精准定位拐点 $I^* = \Pi_{\text{peak}} / \beta_{\text{peak}}$。
3. **系统与内核层**：掌握 Linux Pageable vs Pinned 内存、`mlock`、NUMA/PCIe 拓扑及 Rust (`cudarc`) 零 GC 系统底座。
4. **前置建议**：建议已具备 `cuda_learning` Day 1–10（合并访存、Occupancy、CUDA Event 计时）基础。

---

## 核心概念与架构图

```text
  算力天花板 Π_peak (e.g. 5060Ti FP16 Tensor = 94.8 TFLOPS)
        ┌──────────────────────────────────────  Compute-bound (计算受限: Prefill)
       ╱
      ╱  斜率 = 显存带宽 β_peak (5060Ti GDDR7 = 448 GB/s)
     ╱
  ──┴──────────────────────────────────────────► 算术强度 I = FLOPs / Bytes
          ▲ 拐点 I* = 211.6 FLOP/Byte (Memory-bound vs Compute-bound 分界)
```

---

## 目录与文件职责

```text
p01_silicon_roofline/
├── CMakeLists.txt                 # 构建独立基准可执行文件 p01_roofline_bench
├── src/
│   ├── roofline_kernels.cuh       # 统一 CUDA 错误检查宏 TP_CUDA_CHECK 与接口声明
│   ├── bw_copy_kernel.cu          # float4 (128-bit) 向量化合并访存带宽内核
│   ├── compute_fma_kernel.cu      # 4路独立 FMA 链（ILP 指令级并行）FP32 峰值内核
│   ├── wmma_tensor_kernel.cu      # nvcuda::wmma 16x16x16 Tensor Core FP16 峰值内核
│   ├── mixed_roofline_kernel.cu   # 可调 FMA 步数（I = 0.25 * steps）的扫频内核
│   └── main.cu                    # C++ 驱动、CUDA Event 计时与 --csv 导出
├── rust_sys/                      # Rust mlock 锁页与 cudarc 底座原型
├── scripts/
│   ├── linux_mem_probe.py         # /proc/meminfo、NUMA、PCIe 链路与主机拷贝带宽探测
│   ├── monitor_dcgm.py            # nvidia-smi / NVML 实时采样对比
│   ├── profile_ncu.sh             # Nsight Compute 计数器自动采集脚本
│   └── plot_roofline.py           # 读取实测 CSV / NCU CSV 生成诊断报告与 SVG
└── tests/test_roofline_parser.py  # Roofline 分类与 Linux 探针单测
```

---

## 编译与运行（RTX 5060 Ti 16GB vs 无卡环境）

```bash
# 1. 在仓库根目录编译全部 CUDA 目标（5060 Ti CUDA 12.8+ 自动启用 sm_120）
cmake -S . -B build && cmake --build build -j

# 2. 实机运行并导出扫频 CSV（若无 GPU，会安全打印未检测到设备并退出）
./build/p01_silicon_roofline/p01_roofline_bench --csv p01_silicon_roofline/measured.csv

# 3. 绘制 Roofline SVG（无 --bench-csv 时自动使用标定样例点，无卡可跑）
python3 p01_silicon_roofline/scripts/plot_roofline.py --profile rtx_5060_ti_16g --bench-csv p01_silicon_roofline/measured.csv --out docs/assets/roofline_5060ti_baseline.svg

# 4. 运行 Linux 主机内存与 PCIe 拓扑探测
python3 p01_silicon_roofline/scripts/linux_mem_probe.py
```

---

## 常见问题与排查

- **`nvcc` 提示不支持 `sm_120`**：说明工具链为 CUDA 12.0~12.7，根目录 `CMakeLists.txt` 会自动降级到 `sm_90` 并生成 PTX，在 5060 Ti 上通过驱动 JIT 正常运行；推荐升级至 CUDA 12.8+。
- **`ncu` 报权限不足**：在 Windows 宿主 NVIDIA 控制面板开启 Developer GPU Performance Counters。

---

## 量化验收标准（DoD）与动手挑战

- [ ] 实测 `bw_copy_vec4` 达到 5060 Ti 理论 GDDR7 带宽（448 GB/s）的 75% 以上。
- [ ] 使用 `plot_roofline.py` 生成包含 6 个扫频实测点的 SVG，确认 `sweep_steps_1`~`64` 落在 Memory-bound，`sweep_steps_1024` 落在 Compute-bound。
- **挑战**：尝试在 `bw_copy_kernel.cu` 把 `float4` 改成逐 `float` 拷贝，观察带宽下降幅度并用 `ncu` 核对内存事务数变化。
