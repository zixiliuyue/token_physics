"""主流 Dense 与 MoE 大模型结构参数定义，支持 HuggingFace config.json 自动解析。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict


@dataclass(frozen=True)
class ModelArchitectureSpec:
    """描述决定推理算力与 KV 显存占用的全部核心超参。"""

    name: str
    total_params_b: float
    active_params_b: float  # MoE 模型每 token 实际激活参数量（Dense 模型等于 total_params_b）
    num_layers: int
    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    vocab_size: int
    num_experts: int = 1
    experts_per_tok: int = 1
    max_position_embeddings: int = 131072

    @property
    def gqa_group_size(self) -> int:
        """每个 KV 头服务的 Query 头数（1 表示标准 MHA，>1 表示 GQA/MQA）。"""
        return max(1, self.num_attention_heads // self.num_key_value_heads)


MODEL_SPECS: Dict[str, ModelArchitectureSpec] = {
    # 大纲阶段 2 核心算例：70B, 80层, GQA=8 (64Q / 8KV), head_dim=128
    "llama3_70b": ModelArchitectureSpec(
        name="Llama-3.1-70B",
        total_params_b=70.6,
        active_params_b=70.6,
        num_layers=80,
        hidden_size=8192,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=128,
        intermediate_size=28672,
        vocab_size=128256,
        max_position_embeddings=131072,
    ),
    # 对照组：若 70B 退化为传统 MHA (64 KV 头) 时的显存爆炸基准
    "llama_70b_mha": ModelArchitectureSpec(
        name="Llama-70B (MHA Baseline)",
        total_params_b=70.0,
        active_params_b=70.0,
        num_layers=80,
        hidden_size=8192,
        num_attention_heads=64,
        num_key_value_heads=64,
        head_dim=128,
        intermediate_size=28672,
        vocab_size=32000,
        max_position_embeddings=131072,
    ),
    # RTX 5060 Ti 16GB 本地主力实测模型（INT4/FP4 权重约 4~5GB，留出 >10GB KV 空间）
    "qwen25_7b": ModelArchitectureSpec(
        name="Qwen2.5-7B",
        total_params_b=7.6,
        active_params_b=7.6,
        num_layers=28,
        hidden_size=3584,
        num_attention_heads=28,
        num_key_value_heads=4,
        head_dim=128,
        intermediate_size=18944,
        vocab_size=152064,
        max_position_embeddings=131072,
    ),
    # 阶段 6/11 边缘与草稿模型主力：3B 量化后仅 ~1.8GB，5060 Ti/浏览器/MLX 均可跑
    "qwen25_3b": ModelArchitectureSpec(
        name="Qwen2.5-3B",
        total_params_b=3.09,
        active_params_b=3.09,
        num_layers=36,
        hidden_size=2048,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=128,
        intermediate_size=11008,
        vocab_size=151936,
        max_position_embeddings=32768,
    ),
    # MoE 架构路由与显存剖析算例
    "mixtral_8x7b": ModelArchitectureSpec(
        name="Mixtral-8x7B",
        total_params_b=46.7,
        active_params_b=12.9,
        num_layers=32,
        hidden_size=4096,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        intermediate_size=14336,
        vocab_size=32000,
        num_experts=8,
        experts_per_tok=2,
        max_position_embeddings=32768,
    ),
}


def get_model_spec(name: str) -> ModelArchitectureSpec:
    """按预设名称获取模型规格。"""
    key = name.strip().lower()
    if key not in MODEL_SPECS:
        valid = ", ".join(sorted(MODEL_SPECS))
        raise KeyError(f"未知模型预设 '{name}'，可选: {valid}")
    return MODEL_SPECS[key]


def spec_from_hf_config(config_data: Dict[str, Any], name: str = "custom_hf_model") -> ModelArchitectureSpec:
    """从 HuggingFace config.json 字典解析推理相关结构参数。"""
    num_layers = int(config_data["num_hidden_layers"])
    hidden = int(config_data["hidden_size"])
    n_q = int(config_data["num_attention_heads"])
    n_kv = int(config_data.get("num_key_value_heads", n_q))
    head_dim = int(config_data.get("head_dim", hidden // n_q))
    inter = int(config_data.get("intermediate_size", hidden * 4))
    vocab = int(config_data.get("vocab_size", 32000))
    n_exp = int(config_data.get("num_local_experts", config_data.get("num_experts", 1)))
    k_exp = int(config_data.get("num_experts_per_tok", 1))

    # 近似估算总参数量（Embedding + Attention + FFN/MoE）
    attn_params = 2 * hidden * hidden + 2 * hidden * (n_kv * head_dim)
    ffn_params = n_exp * (3 * hidden * inter)
    total_b = (vocab * hidden * 2 + num_layers * (attn_params + ffn_params)) / 1e9
    active_ffn = k_exp * (3 * hidden * inter)
    active_b = (vocab * hidden * 2 + num_layers * (attn_params + active_ffn)) / 1e9

    return ModelArchitectureSpec(
        name=name,
        total_params_b=round(total_b, 2),
        active_params_b=round(active_b, 2),
        num_layers=num_layers,
        hidden_size=hidden,
        num_attention_heads=n_q,
        num_key_value_heads=n_kv,
        head_dim=head_dim,
        intermediate_size=inter,
        vocab_size=vocab,
        num_experts=n_exp,
        experts_per_tok=k_exp,
        max_position_embeddings=int(config_data.get("max_position_embeddings", 32768)),
    )


def load_spec_from_file(path: Path) -> ModelArchitectureSpec:
    """从本地 HuggingFace config.json 文件加载模型规格。"""
    data = json.loads(path.read_text(encoding="utf-8"))
    return spec_from_hf_config(data, name=data.get("_name_or_path", path.parent.name))
