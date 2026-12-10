"""GPU 遥测采集与 Nsight Compute (NCU) 指标解析工具。

设计原则：
1. 优先尝试 pynvml / nvidia-smi 采集真实显卡状态；
2. 若当前机器无物理 GPU（例如容器编译机或无卡开发机），显式标记 simulated=True 并回退到预设档案，不静默伪造实机数据。
"""

from __future__ import annotations

import csv
import io
import shutil
import subprocess
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from common.hardware_profiles import GPUHardwareProfile, get_profile, match_profile_by_name


@dataclass
class GPUMemorySnapshot:
    """单次显存与利用率快照。"""

    device_index: int
    name: str
    total_mb: float
    used_mb: float
    free_mb: float
    gpu_util_pct: float
    mem_util_pct: float
    power_w: float
    temperature_c: float
    simulated: bool = False


def sample_gpu_snapshot(
    device_index: int = 0,
    fallback_profile: str = "rtx_5060_ti_16g",
) -> GPUMemorySnapshot:
    """采样单张 GPU 实时状态；优先 nvidia-smi，失败则回退到仿真占位快照。"""
    if shutil.which("nvidia-smi"):
        cmd = [
            "nvidia-smi",
            f"--id={device_index}",
            "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu,utilization.memory,power.draw,temperature.gpu",
            "--format=csv,noheader,nounits",
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=3)
            line = proc.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in line.split(",")]
            return GPUMemorySnapshot(
                device_index=device_index,
                name=parts[0],
                total_mb=float(parts[1]),
                used_mb=float(parts[2]),
                free_mb=float(parts[3]),
                gpu_util_pct=float(parts[4]),
                mem_util_pct=float(parts[5]),
                power_w=float(parts[6]) if parts[6] != "[N/A]" else 0.0,
                temperature_c=float(parts[7]),
                simulated=False,
            )
        except (subprocess.SubprocessError, ValueError, IndexError):
            # 某些容器虽映射了命令但权限或驱动不完整，继续走回退路径
            pass

    profile = get_profile(fallback_profile)
    total_mb = profile.vram_gb * 1024.0
    return GPUMemorySnapshot(
        device_index=device_index,
        name=f"{profile.name} [SIMULATED]",
        total_mb=total_mb,
        used_mb=0.0,
        free_mb=total_mb,
        gpu_util_pct=0.0,
        mem_util_pct=0.0,
        power_w=0.0,
        temperature_c=0.0,
        simulated=True,
    )


def detect_active_profile(default_key: str = "rtx_5060_ti_16g") -> GPUHardwareProfile:
    """探测本机真实 GPU 并映射到最接近的规格，未检测到 GPU 时返回默认规格。"""
    snap = sample_gpu_snapshot(fallback_profile=default_key)
    if not snap.simulated:
        matched = match_profile_by_name(snap.name)
        if matched is not None:
            return matched
    return get_profile(default_key)


@dataclass
class NCUKernelMetrics:
    """从 Nsight Compute CSV 提取的内核级屋顶线指标。"""

    kernel_name: str
    duration_us: float
    dram_bytes: float
    flops_f32: float
    sm_occupancy_pct: float

    @property
    def arithmetic_intensity(self) -> float:
        """计算实测算术强度 FLOP/Byte。"""
        if self.dram_bytes <= 0:
            return 0.0
        return self.flops_f32 / self.dram_bytes

    @property
    def achieved_gflops(self) -> float:
        """计算实测吞吐 GFLOP/s。"""
        if self.duration_us <= 0:
            return 0.0
        return (self.flops_f32 / (self.duration_us * 1e-6)) / 1e9

    @property
    def achieved_gbps(self) -> float:
        """计算实测显存读写带宽 GB/s。"""
        if self.duration_us <= 0:
            return 0.0
        return (self.dram_bytes / (self.duration_us * 1e-6)) / 1e9


def parse_ncu_csv(csv_text: str) -> List[NCUKernelMetrics]:
    """解析 `ncu --csv` 导出的内核指标，支持标准或简化列名。"""
    lines = [ln for ln in csv_text.splitlines() if ln.strip() and not ln.startswith("==")]
    if not lines:
        return []

    reader = csv.DictReader(io.StringIO("\n".join(lines)))
    results: List[NCUKernelMetrics] = []
    for row in reader:
        name = row.get("Kernel Name") or row.get("kernel_name") or "unknown_kernel"
        # NCU CSV 数值可能带千分位逗号
        def _num(keys: List[str]) -> float:
            for k in keys:
                val = row.get(k)
                if val is not None and val != "":
                    return float(str(val).replace(",", ""))
            return 0.0

        results.append(
            NCUKernelMetrics(
                kernel_name=name,
                duration_us=_num(["Duration (us)", "gpu__time_duration.sum", "duration_us"]),
                dram_bytes=_num(["dram__bytes.sum", "dram_bytes"]),
                flops_f32=_num(["sm__sass_thread_inst_executed_op_ffma_pred_on.sum", "flops_f32"]) * 2.0
                if "sm__sass_thread_inst_executed_op_ffma_pred_on.sum" in row
                else _num(["flops_f32"]),
                sm_occupancy_pct=_num([
                    "sm__warps_active.avg.pct_of_peak_sustained_active",
                    "sm_occupancy_pct",
                ]),
            )
        )
    return results


def summarize_telemetry_env() -> Dict[str, Any]:
    """生成可直接写入测试/基准报告的环境指纹，确保基准结论可追溯。"""
    snap = sample_gpu_snapshot()
    profile = detect_active_profile()
    return {
        "device_name": snap.name,
        "simulated_gpu": snap.simulated,
        "vram_total_mb": snap.total_mb,
        "profile_arch": profile.arch,
        "profile_bw_gbps": profile.mem_bandwidth_gbps,
        "profile_fp16_tflops": profile.fp16_tensor_tflops,
    }
