#!/usr/bin/env bash
set -euo pipefail

# 用途：按与 vLLM 完全对齐的模型/上下文参数启动 SGLang (RadixAttention) 基准对照服务
MODEL="${1:-Qwen/Qwen2.5-7B-Instruct-AWQ}"
PORT="${2:-8002}"

if ! python3 -c "import sglang" >/dev/null 2>&1; then
    echo "[SKIP] 未检测到 sglang，请先安装 sglang。"
    exit 0
fi

python3 -m sglang.launch_server \
    --model-path "${MODEL}" \
    --port "${PORT}" \
    --context-length 16384 \
    --mem-fraction-static 0.88
