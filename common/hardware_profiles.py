"""GPU 硬件规格档案与运行环境自动探测模块。

为什么需要集中管理硬件规格：
1. Roofline 分析、KV 显存预算、P/D 分离配比求解都依赖准确的峰值算力与显存带宽。
2. 当代码运行在无物理 GPU 的 CI/容器环境时，可以无缝回退到用户目标硬件（默认 RTX 5060 Ti 16GB）进行建模与单元测试。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass(frozen=True)
class GPUHardwareProfile:
    """描述单张 GPU 的物理天花板与云端参考价格。"""

    name: str
    arch: str
    compute_capability: str
    vram_gb: float
    mem_bandwidth_gbps: float  # 显存带宽（GB/s，如 GDDR7 或 HBM3e）
    fp32_tflops: float
    fp16_tensor_tflops: float
    fp8_tensor_tflops: float
    fp4_tensor_tflops: float
    nvlink_bw_gbps: float  # 卡间互联总带宽（无 NVLink 填 PCIe 带宽）
    hourly_price_usd: float  # 按需云卡参考小时价（用于 FinOps 与 TCO 估算）
    spot_price_usd: float  # 竞价实例参考小时价

    @property
    def ridge_point_fp16(self) -> float:
        """计算 FP16 Tensor Core 拐点算术强度 I* = Peak_FLOPs / Peak_BW (FLOP/Byte)。

        当算子算术强度低于此值时受显存带宽限制（Memory-bound），高于此值时受算力限制（Compute-bound）。
        """
        # 1 TFLOP/s = 1000 GFLOP/s，因此 TFLOPS * 1000 / GBps 即为 FLOP/Byte
        return (self.fp16_tensor_tflops * 1000.0) / self.mem_bandwidth_gbps

    @property
    def ridge_point_fp32(self) -> float:
        """计算 FP32 CUDA Core 拐点算术强度（FLOP/Byte）。"""
        return (self.fp32_tflops * 1000.0) / self.mem_bandwidth_gbps


# 覆盖开发环境（RTX 5060 Ti 16GB）与数据中心推理主力卡的物理规格库
HARDWARE_PROFILES: Dict[str, GPUHardwareProfile] = {
    "rtx_5060_ti_16g": GPUHardwareProfile(
        name="NVIDIA GeForce RTX 5060 Ti 16GB",
        arch="Blackwell",
        compute_capability="12.0",
        vram_gb=16.0,
        mem_bandwidth_gbps=448.0,  # 128-bit GDDR7 @ 28 Gbps
        fp32_tflops=23.7,
        fp16_tensor_tflops=94.8,   # 稠密 FP16 Tensor Core 理论参考值
        fp8_tensor_tflops=189.6,
        fp4_tensor_tflops=379.2,   # Blackwell 原生支持 FP4
        nvlink_bw_gbps=64.0,       # PCIe 5.0 x8 / x16 系统总线级估算
        hourly_price_usd=0.35,     # 消费级租卡参考价
        spot_price_usd=0.18,
    ),
    "rtx_4090_24g": GPUHardwareProfile(
        name="NVIDIA GeForce RTX 4090 24GB",
        arch="Ada Lovelace",
        compute_capability="8.9",
        vram_gb=24.0,
        mem_bandwidth_gbps=1008.0,
        fp32_tflops=82.6,
        fp16_tensor_tflops=330.0,
        fp8_tensor_tflops=660.0,
        fp4_tensor_tflops=0.0,
        nvlink_bw_gbps=64.0,
        hourly_price_usd=0.69,
        spot_price_usd=0.39,
    ),
    "l40s_48g": GPUHardwareProfile(
        name="NVIDIA L40S 48GB",
        arch="Ada Lovelace",
        compute_capability="8.9",
        vram_gb=48.0,
        mem_bandwidth_gbps=864.0,
        fp32_tflops=91.6,
        fp16_tensor_tflops=362.0,
        fp8_tensor_tflops=733.0,
        fp4_tensor_tflops=0.0,
        nvlink_bw_gbps=64.0,
        hourly_price_usd=1.15,
        spot_price_usd=0.65,
    ),
    "h100_sxm_80g": GPUHardwareProfile(
        name="NVIDIA H100 SXM 80GB",
        arch="Hopper",
        compute_capability="9.0",
        vram_gb=80.0,
        mem_bandwidth_gbps=3350.0,  # HBM3
        fp32_tflops=67.0,
        fp16_tensor_tflops=989.0,
        fp8_tensor_tflops=1979.0,
        fp4_tensor_tflops=0.0,
        nvlink_bw_gbps=900.0,
        hourly_price_usd=2.89,
        spot_price_usd=1.45,
    ),
    "h200_sxm_141g": GPUHardwareProfile(
        name="NVIDIA H200 SXM 141GB",
        arch="Hopper",
        compute_capability="9.0",
        vram_gb=141.0,
        mem_bandwidth_gbps=4800.0,  # HBM3e
        fp32_tflops=67.0,
        fp16_tensor_tflops=989.0,
        fp8_tensor_tflops=1979.0,
        fp4_tensor_tflops=0.0,
        nvlink_bw_gbps=900.0,
        hourly_price_usd=3.79,
        spot_price_usd=1.95,
    ),
}


def get_profile(key: str = "rtx_5060_ti_16g") -> GPUHardwareProfile:
    """按标识获取硬件规格；未找到时抛出明确异常以防静默用错规格。"""
    normalized = key.strip().lower()
    if normalized not in HARDWARE_PROFILES:
        valid = ", ".join(sorted(HARDWARE_PROFILES))
        raise KeyError(f"未知硬件标识 '{key}'，可选值: {valid}")
    return HARDWARE_PROFILES[normalized]


def match_profile_by_name(gpu_name: str) -> Optional[GPUHardwareProfile]:
    """根据 nvidia-smi/NVML 返回的显卡名称模糊匹配最接近的物理规格。"""
    upper = gpu_name.upper()
    if "5060 TI" in upper:
        return HARDWARE_PROFILES["rtx_5060_ti_16g"]
    if "4090" in upper:
        return HARDWARE_PROFILES["rtx_4090_24g"]
    if "L40S" in upper or "L40" in upper:
        return HARDWARE_PROFILES["l40s_48g"]
    if "H200" in upper:
        return HARDWARE_PROFILES["h200_sxm_141g"]
    if "H100" in upper:
        return HARDWARE_PROFILES["h100_sxm_80g"]
    return None
