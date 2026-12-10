"""FlashAttention-3 (Hopper TMA/WGMMA/FP8) 架构对比与设备能力检查器。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from common.telemetry import detect_active_profile


@dataclass(frozen=True)
class FlashAttentionArchComparison:
    """对比 FlashAttention-2、FlashAttention-3 与 Triton FA 的核心硬件机制差异。"""

    version: str
    target_arch: str
    async_copy_hw: str
    mma_instruction: str
    fp8_incoherent_processing: bool
    overlap_gemm_softmax: bool


def get_fa_comparisons() -> Dict[str, FlashAttentionArchComparison]:
    """返回 FA-2 / FA-3 / Triton FA 的核心硬件机制对照表。"""
    return {
        "flash_attn_2": FlashAttentionArchComparison(
            version="FlashAttention-2",
            target_arch="Ampere / Ada / Blackwell (sm_80/89/120)",
            async_copy_hw="cp.async (共享内存同步屏障)",
            mma_instruction="mma.sync (Warp 级同步矩阵乘)",
            fp8_incoherent_processing=False,
            overlap_gemm_softmax=False,
        ),
        "flash_attn_3": FlashAttentionArchComparison(
            version="FlashAttention-3",
            target_arch="Hopper (sm_90 / H100 / H200)",
            async_copy_hw="TMA (Tensor Memory Accelerator 异步硬件引擎)",
            mma_instruction="WGMMA (Warp-Group 异步矩阵乘)",
            fp8_incoherent_processing=True,
            overlap_gemm_softmax=True,
        ),
        "triton_flash_attn": FlashAttentionArchComparison(
            version="Triton Fused Attention",
            target_arch="跨平台通用 (sm_80 ~ sm_120)",
            async_copy_hw="编译器自动插入软件流水线",
            mma_instruction="由后端自动降级到 mma.sync / wgmma",
            fp8_incoherent_processing=False,
            overlap_gemm_softmax=False,
        ),
    }


def check_fa3_eligibility() -> dict:
    """检查当前设备是否具备原生 FA-3 (Hopper sm_90) 或需走 FA-2/Triton 路径（如 RTX 5060 Ti sm_120）。"""
    profile = detect_active_profile()
    is_hopper = profile.compute_capability.startswith("9.")
    return {
        "gpu_name": profile.name,
        "compute_capability": profile.compute_capability,
        "native_fa3_hopper_ready": is_hopper,
        "recommended_kernel": "flash_attn_3" if is_hopper else "triton_flash_attn / flash_attn_2",
    }
