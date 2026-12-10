"""Prefill vs Decode 阶段算术强度分析与物理瓶颈预测。"""

from __future__ import annotations

from dataclasses import dataclass

from common.hardware_profiles import GPUHardwareProfile
from p02_kv_anatomy_calc.kv_calc.model_specs import ModelArchitectureSpec


@dataclass(frozen=True)
class PhasePhysicsReport:
    """Prefill 与 Decode 在目标 GPU 上的算术强度和瓶颈分类。"""

    phase: str
    tokens_per_step: int
    arithmetic_intensity: float
    ridge_point_fp16: float
    bottleneck: str
    estimated_step_ms: float
    estimated_tps: float


def analyze_phase_physics(
    spec: ModelArchitectureSpec,
    gpu: GPUHardwareProfile,
    prompt_len: int = 2048,
    batch_size: int = 1,
    weight_bytes_per_param: float = 2.0,
) -> tuple[PhasePhysicsReport, PhasePhysicsReport]:
    """分别计算 Prefill 与 Decode 单步的算术强度（FLOP/Byte）与理论耗时下限。

    关键物理洞察：
    - Prefill: 一次输入 M = B * S_prompt 个 token，权重仅读一次即可复用 M 次，AI ≈ 2*M / bpe，极易吃满算力。
    - Decode: 每步仅推进 M = B 个 token，仍需读取全部激活权重，AI ≈ 2*B / bpe，严重受限于显存带宽。
    """
    active_params = spec.active_params_b * 1e9
    weight_bytes = active_params * weight_bytes_per_param
    ridge = gpu.ridge_point_fp16

    def _eval(phase: str, tokens_step: int) -> PhasePhysicsReport:
        flops = 2.0 * active_params * tokens_step
        # 简化模型下主要访存为读取权重 + 读写少量激活/KV
        ai = flops / max(weight_bytes, 1.0)
        if ai < ridge:
            bottleneck = "memory_bound"
            bw_bytes_per_sec = gpu.mem_bandwidth_gbps * 1e9
            step_sec = weight_bytes / bw_bytes_per_sec
        else:
            bottleneck = "compute_bound"
            peak_flops = gpu.fp16_tensor_tflops * 1e12
            step_sec = flops / peak_flops
        step_ms = step_sec * 1000.0
        tps = tokens_step / max(step_sec, 1e-9)
        return PhasePhysicsReport(
            phase=phase,
            tokens_per_step=tokens_step,
            arithmetic_intensity=round(ai, 2),
            ridge_point_fp16=round(ridge, 2),
            bottleneck=bottleneck,
            estimated_step_ms=round(step_ms, 3),
            estimated_tps=round(tps, 1),
        )

    return _eval("prefill", prompt_len * batch_size), _eval("decode", batch_size)
