#!/usr/bin/env bash
set -euo pipefail

# 用途：使用 Nsight Compute 对比融合前 PyTorch 算子与 Triton 融合内核的 DRAM 读写字节差异
if ! command -v ncu >/dev/null 2>&1; then
    echo "[SKIP] 未检测到 ncu，请在具备 GPU 驱动的 WSL2/Linux 环境运行。"
    exit 0
fi

ncu --csv --metrics dram__bytes.sum,gpu__time_duration.sum \
    python3 p07_triton_kernel_opt/bench/compare_pytorch.py > p07_triton_kernel_opt/ncu_fusion_audit.csv
