"""精确 KV Cache 显存计算与 RTX 5060 Ti / 数据中心卡部署可行性评估。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from common.hardware_profiles import GPUHardwareProfile
from p02_kv_anatomy_calc.kv_calc.model_specs import ModelArchitectureSpec

DTYPE_BYTES: Dict[str, float] = {
    "fp32": 4.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "int4": 0.55,  # 含分组 Scale 元数据开销，按 0.55 B/param 估算实际显存占用
    "fp4": 0.55,
}


@dataclass(frozen=True)
class MemoryBreakdown:
    """推理单节点显存占用详细拆解（单位：GB，按 1024^3 字节换算为 GiB）。"""

    model_name: str
    seq_len: int
    batch_size: int
    weights_gb: float
    kv_cache_gb: float
    kv_per_token_kb: float
    activation_overhead_gb: float
    cuda_context_gb: float
    total_required_gb: float
    fits_in_gpu: bool
    gpu_vram_gb: float
    vram_headroom_gb: float


def compute_kv_bytes_per_token(spec: ModelArchitectureSpec, kv_dtype: str = "fp16") -> float:
    """计算单个 Token 在全部层中的 KV Cache 占用（字节）。

    公式: 2 (K与V) * L * n_kv_heads * head_dim * bytes_per_elem
    """
    bpe = DTYPE_BYTES[kv_dtype.lower()]
    return 2.0 * spec.num_layers * spec.num_key_value_heads * spec.head_dim * bpe


def estimate_inference_memory(
    spec: ModelArchitectureSpec,
    gpu: GPUHardwareProfile,
    seq_len: int,
    batch_size: int = 1,
    weight_dtype: str = "fp16",
    kv_dtype: str = "fp16",
    block_fragmentation_ratio: float = 0.04,
) -> MemoryBreakdown:
    """完整核算权重 + KV Cache（含分页碎片）+ 激活值 + CUDA 运行时上下文显存。"""
    gib = 1024.0 ** 3
    w_bytes = spec.total_params_b * 1e9 * DTYPE_BYTES[weight_dtype.lower()]
    kv_per_tok_bytes = compute_kv_bytes_per_token(spec, kv_dtype=kv_dtype)
    kv_bytes = kv_per_tok_bytes * seq_len * batch_size * (1.0 + block_fragmentation_ratio)

    # 激活缓冲区主要受单次 Prefill/Chunk 大小与隐藏维度影响（假设 512 token chunk）
    act_tokens = min(seq_len, 2048) * batch_size
    act_bytes = act_tokens * spec.hidden_size * 8.0 * 2.0  # FP16 中间张量估算
    cuda_ctx_gb = 0.65  # CUDA Context + cuBLAS/cuDNN Workspace 约占 600~800MB

    weights_gb = w_bytes / gib
    kv_gb = kv_bytes / gib
    act_gb = act_bytes / gib
    total_gb = weights_gb + kv_gb + act_gb + cuda_ctx_gb

    return MemoryBreakdown(
        model_name=spec.name,
        seq_len=seq_len,
        batch_size=batch_size,
        weights_gb=round(weights_gb, 3),
        kv_cache_gb=round(kv_gb, 3),
        kv_per_token_kb=round(kv_per_tok_bytes / 1024.0, 2),
        activation_overhead_gb=round(act_gb, 3),
        cuda_context_gb=cuda_ctx_gb,
        total_required_gb=round(total_gb, 3),
        fits_in_gpu=total_gb <= gpu.vram_gb,
        gpu_vram_gb=gpu.vram_gb,
        vram_headroom_gb=round(gpu.vram_gb - total_gb, 3),
    )
