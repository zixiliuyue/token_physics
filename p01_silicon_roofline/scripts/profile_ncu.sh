#!/usr/bin/env bash
set -euo pipefail

# 用途：使用 Nsight Compute (ncu) 采集 p01_roofline_bench 的 DRAM 流量、FMA 指令与 SM 占用率
# 执行目录：token_physics 仓库根目录
# 风险：需宿主机具备 GPU 性能计数器权限（WSL2 需在 Windows NVIDIA 控制面板启用 Developer Counters）

BIN_PATH="${1:-./build/p01_silicon_roofline/p01_roofline_bench}"
OUT_CSV="${2:-./p01_silicon_roofline/ncu_roofline.csv}"

if ! command -v ncu >/dev/null 2>&1; then
    echo "[SKIP] 未检测到 ncu，请在安装 CUDA Toolkit Nsight Compute 的 GPU 环境执行。"
    exit 0
fi

ncu --csv \
    --metrics gpu__time_duration.sum,dram__bytes.sum,sm__sass_thread_inst_executed_op_ffma_pred_on.sum,sm__warps_active.avg.pct_of_peak_sustained_active \
    "${BIN_PATH}" > "${OUT_CSV}"

echo "[OK] 已保存 NCU 剖析结果到 ${OUT_CSV}"
