#!/usr/bin/env bash
set -euo pipefail

# 用途：使用 TensorRT-LLM (trtllm-serve) 启动对齐的基准对照服务
MODEL="${1:-Qwen/Qwen2.5-7B-Instruct}"
PORT="${2:-8003}"

if ! command -v trtllm-serve >/dev/null 2>&1; then
    echo "[SKIP] 未检测到 trtllm-serve，建议使用 NVIDIA 官方 TensorRT-LLM Docker 镜像运行。"
    exit 0
fi

trtllm-serve "${MODEL}" --port "${PORT}" --max_batch_size 64
