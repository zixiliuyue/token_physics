"""主流推理引擎（vLLM / SGLang / TGI / TensorRT-LLM）约束解码机制适配与对比。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class EngineConstrainedProfile:
    engine: str
    grammar_backend: str
    supports_jump_forward: bool
    continuous_batching_mode: str
    request_payload_key: str


ENGINE_CONSTRAINED_PROFILES: Dict[str, EngineConstrainedProfile] = {
    "vllm": EngineConstrainedProfile(
        engine="vLLM",
        grammar_backend="xgrammar (下推自动机 + 自适应位掩码缓存)",
        supports_jump_forward=False,
        continuous_batching_mode="Orca/PagedAttention Iteration-level",
        request_payload_key="guided_json",
    ),
    "sglang": EngineConstrainedProfile(
        engine="SGLang",
        grammar_backend="Compressed FSM + RadixAttention",
        supports_jump_forward=True,
        continuous_batching_mode="Zero-overhead Overlap Scheduler",
        request_payload_key="json_schema",
    ),
    "tgi": EngineConstrainedProfile(
        engine="HuggingFace TGI",
        grammar_backend="Outlines FSM",
        supports_jump_forward=False,
        continuous_batching_mode="FlashDecoding Continuous Batching",
        request_payload_key="grammar",
    ),
    "trtllm": EngineConstrainedProfile(
        engine="TensorRT-LLM",
        grammar_backend="xgrammar / Guided Decoding Logits Processor",
        supports_jump_forward=False,
        continuous_batching_mode="In-flight Batching",
        request_payload_key="guided_decoding_params",
    ),
}


def build_openai_constrained_request(engine: str, model: str, prompt: str, json_schema: dict) -> dict:
    """按目标引擎格式生成结构化输出 HTTP 请求体。"""
    key = engine.strip().lower()
    prof = ENGINE_CONSTRAINED_PROFILES[key]
    return {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "extra_body": {prof.request_payload_key: json_schema},
    }
