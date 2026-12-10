# Stage 1: 系统基础与 GPU 架构 (`p01_silicon_roofline`)

本模块通过原生 CUDA C++（兼容 RTX 5060 Ti `sm_120`）、Rust `cudarc` 系统原型与 Linux 内核探针，测量真实显存带宽、计算吞吐与算术强度拐点（Ridge Point），并输出 Roofline 诊断图。

## 快速运行

```bash
# 1. 在项目根目录构建 CUDA 基准（Ubuntu WSL2 / Linux）
cmake -B build && cmake --build build -j
./build/p01_silicon_roofline/p01_roofline_bench

# 2. Linux 主机内存与 NUMA 探测
python3 p01_silicon_roofline/scripts/linux_mem_probe.py

# 3. 绘制 RTX 5060 Ti 16GB（或实测 NCU CSV）Roofline 图
python3 p01_silicon_roofline/scripts/plot_roofline.py --profile rtx_5060_ti_16g --out p01_silicon_roofline/roofline_5060ti.svg
```
