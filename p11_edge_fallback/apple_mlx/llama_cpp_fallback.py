"""通用 Linux/Windows CPU/GPU llama.cpp 边缘回退适配器。"""

from __future__ import annotations

import json
import shutil
import urllib.error
import urllib.request
from typing import Optional


def query_llama_cpp_server(prompt: str, server_url: str = "http://127.0.0.1:8080/v1/chat/completions", timeout_s: float = 5.0) -> str:
    """调用本地运行的 llama-server OpenAI 兼容接口执行 3B 量化模型离线推理。"""
    payload = json.dumps({
        "model": "local-3b-q4",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
    }).encode("utf-8")
    req = urllib.request.Request(server_url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]


def detect_llama_cpp_binary() -> Optional[str]:
    """探测宿主机是否安装 llama-server 或 llama-cli。"""
    return shutil.which("llama-server") or shutil.which("llama-cli")
