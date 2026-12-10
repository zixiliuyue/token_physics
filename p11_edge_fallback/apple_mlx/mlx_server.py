"""Apple Silicon MLX 与通用 llama.cpp 503 本地回退网关客户端。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from p10_semantic_gateway.gateway.main import GatewayResponse


@dataclass(frozen=True)
class EdgeResult:
    text: str
    backend_header: str  # x-inference-backend: cloud | mlx-edge | llama-cpp-edge
    fallback_triggered: bool


def detect_local_edge_runtime() -> str:
    """按平台能力选择最优本地回退引擎（macOS ARM 优先 mlx，其余平台走 llama.cpp）。"""
    try:
        import mlx.core  # type: ignore  # noqa: F401
        return "mlx-edge"
    except ImportError:
        return "llama-cpp-edge"


def call_with_edge_fallback(
    prompt: str,
    cloud_fn: Callable[[str], GatewayResponse],
    local_edge_fn: Callable[[str], str],
) -> EdgeResult:
    """优先请求云端 AI 网关；若返回 503/429 或抛出连接异常，立刻切换本地 3B 量化模型。"""
    try:
        resp = cloud_fn(prompt)
        if resp.status_code not in (503, 429) and resp.status_code < 500:
            return EdgeResult(
                text=resp.text,
                backend_header=f"cloud:{resp.backend_used}",
                fallback_triggered=False,
            )
    except RuntimeError:
        pass

    runtime_tag = detect_local_edge_runtime()
    local_out = local_edge_fn(prompt)
    return EdgeResult(
        text=local_out,
        backend_header=runtime_tag,
        fallback_triggered=True,
    )
