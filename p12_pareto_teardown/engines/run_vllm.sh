#!/usr/bin/env bash
set -euo pipefail

# 用途：在 RTX 5060 Ti 16GB 或单卡数据中心 GPU 上按固定超参启动 vLLM 基准对照服务
MODEL="${1:-Qwen/Qwen2.5-7B-Instruct-AWQ}"
PORT="${2:-8001}"

if ! command -v vllm >/dev/null 2>&1; then
    echo "[SKIP] 未检测到 vllm，请先在 WSL2 虚拟环境安装 vllm>=0.8.0。"
    exit 0
fi

vllm serve "${MODEL}" \
    --port "${PORT}" \
    --max-model-len 16384 \
    --gpu-memory-utilization 0.90 \
    --enable-prefix-caching
