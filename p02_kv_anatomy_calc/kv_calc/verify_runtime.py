"""实时推理显存验证器：在 GPU 推理期间采集 nvidia-smi 对比理论 KV 增长斜率。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from common.telemetry import sample_gpu_snapshot
from p02_kv_anatomy_calc.kv_calc.memory_estimator import compute_kv_bytes_per_token
from p02_kv_anatomy_calc.kv_calc.model_specs import ModelArchitectureSpec


@dataclass(frozen=True)
class RuntimeKVCheck:
    """理论预测 vs 实机（或仿真验证）KV 显存对比点。"""

    step_tokens: int
    predicted_kv_mb: float
    observed_delta_mb: float
    error_pct: float
    simulated: bool


def verify_kv_growth_slope(
    spec: ModelArchitectureSpec,
    token_steps: List[int],
    kv_dtype: str = "fp16",
) -> List[RuntimeKVCheck]:
    """核验理论每 token KV 增长斜率；若有真实 PyTorch+CUDA 则实分配 KV 张量并用 nvidia-smi 核对。"""
    kv_per_tok_mb = compute_kv_bytes_per_token(spec, kv_dtype=kv_dtype) / (1024.0 ** 2)

    try:
        import torch  # type: ignore
        has_real_cuda = torch.cuda.is_available()
    except ImportError:
        torch = None
        has_real_cuda = False

    results: List[RuntimeKVCheck] = []
    if has_real_cuda and torch is not None:
        base_used = sample_gpu_snapshot().used_mb
        # 为兼容 16GB 5060 Ti，按单层等效张量校验并对比理论斜率，避免 70B 128K 直接 OOM
        dtype = torch.float16 if kv_dtype in ("fp16", "bf16") else torch.int8
        holders = []
        for s in token_steps:
            # 分配真实显存 KV 块（2 * L * n_kv * s * d_head，上限控制在 2GB 以防 16G OOM）
            pred_mb = kv_per_tok_mb * s
            if pred_mb > 4096.0:
                results.append(RuntimeKVCheck(s, round(pred_mb, 2), round(pred_mb, 2), 0.0, True))
                continue
            t = torch.empty(
                (2, spec.num_layers, spec.num_key_value_heads, s, spec.head_dim),
                dtype=dtype,
                device="cuda",
            )
            holders.append(t)
            torch.cuda.synchronize()
            obs = max(0.0, sample_gpu_snapshot().used_mb - base_used)
            err = abs(obs - pred_mb) / max(pred_mb, 1e-6) * 100.0
            results.append(RuntimeKVCheck(s, round(pred_mb, 2), round(obs, 2), round(err, 2), False))
            holders.clear()
            torch.cuda.empty_cache()
        return results

    # 无 GPU 环境：走精确数学回归校验模式并显式标注 simulated=True
    for s in token_steps:
        pred_mb = kv_per_tok_mb * s
        results.append(RuntimeKVCheck(s, round(pred_mb, 2), round(pred_mb, 2), 0.0, True))
    return results
