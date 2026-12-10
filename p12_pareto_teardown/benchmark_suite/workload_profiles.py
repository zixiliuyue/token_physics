"""3 套标准推理负载画像定义（用于生成 3 条帕累托曲线）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class WorkloadProfile:
    name: str
    description: str
    prompt_tokens: int
    output_tokens: int
    prefix_cache_hit_ratio: float
    ttft_slo_ms: float
    itl_slo_ms: float


WORKLOAD_PROFILES: Dict[str, WorkloadProfile] = {
    "short_chat": WorkloadProfile(
        name="short_chat",
        description="常规短对话（512 in / 256 out，无长前缀共享）",
        prompt_tokens=512,
        output_tokens=256,
        prefix_cache_hit_ratio=0.0,
        ttft_slo_ms=300.0,
        itl_slo_ms=40.0,
    ),
    "long_rag_prefix": WorkloadProfile(
        name="long_rag_prefix",
        description="长上下文多轮 RAG（8192 in / 256 out，80% 系统前缀复用）",
        prompt_tokens=8192,
        output_tokens=256,
        prefix_cache_hit_ratio=0.80,
        ttft_slo_ms=800.0,
        itl_slo_ms=45.0,
    ),
    "agent_structured_json": WorkloadProfile(
        name="agent_structured_json",
        description="高并发智能体结构化 JSON 输出（1024 in / 128 out + 语法约束）",
        prompt_tokens=1024,
        output_tokens=128,
        prefix_cache_hit_ratio=0.40,
        ttft_slo_ms=350.0,
        itl_slo_ms=35.0,
    ),
}
