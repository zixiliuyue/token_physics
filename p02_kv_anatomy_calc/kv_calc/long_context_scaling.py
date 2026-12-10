"""长上下文扩展机制分析：RoPE/YaRN 外推、O(S²) 注意力爆炸 vs FlashAttention O(S)、Ring Attention 切分。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from p02_kv_anatomy_calc.kv_calc.memory_estimator import compute_kv_bytes_per_token
from p02_kv_anatomy_calc.kv_calc.model_specs import ModelArchitectureSpec


@dataclass(frozen=True)
class ContextScalingPoint:
    """特定上下文长度下的内存与多卡 Ring Attention 切分分析。"""

    seq_len: int
    naive_attn_matrix_gb: float  # 朴素注意力 SxS 分数矩阵单层峰值（FP16）
    flash_attn_lse_mb: float     # FlashAttention 仅保存 O(S) LSE 统计量
    kv_cache_gb: float           # 单请求全层 KV Cache (FP16)
    rope_scale_factor: float     # 相对训练原生长上下文的 RoPE/YaRN 缩放倍率
    ring_attn_min_gpus_16g: int  # 若按单卡 16GB (5060 Ti) 承载 KV 所需最少 Ring 节点数


def analyze_long_context_scaling(
    spec: ModelArchitectureSpec,
    seq_lengths: List[int] | None = None,
    native_ctx_len: int = 8192,
    kv_dtype: str = "fp16",
    per_gpu_kv_budget_gb: float = 10.0,
) -> List[ContextScalingPoint]:
    """扫描不同上下文长度，量化 FlashAttention 与 Ring Attention 的必要性。"""
    targets = seq_lengths or [4096, 32768, 131072, 524288, 1048576]
    gib = 1024.0 ** 3
    mib = 1024.0 ** 2
    kv_per_tok = compute_kv_bytes_per_token(spec, kv_dtype=kv_dtype)

    out: List[ContextScalingPoint] = []
    for s in targets:
        # 单层朴素 Attention: n_q_heads * S * S * 2 bytes (FP16)
        naive_bytes = spec.num_attention_heads * s * s * 2.0
        # FlashAttention 仅需保留 O(S) 的 logsumexp 向量 (FP32)
        lse_bytes = spec.num_attention_heads * s * 4.0
        kv_gb = (kv_per_tok * s) / gib
        rope_factor = max(1.0, s / float(native_ctx_len))
        ring_gpus = max(1, int((kv_gb + per_gpu_kv_budget_gb - 1e-9) // per_gpu_kv_budget_gb) + 1) if kv_gb > per_gpu_kv_budget_gb else 1

        out.append(
            ContextScalingPoint(
                seq_len=s,
                naive_attn_matrix_gb=round(naive_bytes / gib, 3),
                flash_attn_lse_mb=round(lse_bytes / mib, 2),
                kv_cache_gb=round(kv_gb, 3),
                rope_scale_factor=round(rope_factor, 2),
                ring_attn_min_gpus_16g=ring_gpus,
            )
        )
    return out
