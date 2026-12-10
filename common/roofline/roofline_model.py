"""Roofline 屋顶线模型计算、瓶颈诊断与纯 Python SVG 绘图工具。

选择纯 Python 生成 SVG 而非强依赖 matplotlib：
保证在精简容器、CI 或无 GUI 环境下也能零额外依赖产出高质量矢量屋顶线图。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Literal

from common.hardware_profiles import GPUHardwareProfile


@dataclass(frozen=True)
class RooflinePoint:
    """Roofline 图上的单个实测算子/内核点。"""

    label: str
    arithmetic_intensity: float  # FLOP / Byte
    achieved_tflops: float       # 实测 TFLOP/s


@dataclass(frozen=True)
class RooflineDiagnosis:
    """单个数据点相对硬件屋顶线的定量诊断结果。"""

    label: str
    arithmetic_intensity: float
    achieved_tflops: float
    theoretical_ceiling_tflops: float
    efficiency_pct: float
    bottleneck: Literal["memory_bound", "compute_bound"]
    headroom_tflops: float


def ceiling_tflops(
    profile: GPUHardwareProfile,
    arithmetic_intensity: float,
    precision: Literal["fp32", "fp16", "fp8", "fp4"] = "fp16",
) -> float:
    """给定算术强度与精度，计算 Roofline 理论性能上限 min(Peak_FLOPS, I * BW)。"""
    peak_map = {
        "fp32": profile.fp32_tflops,
        "fp16": profile.fp16_tensor_tflops,
        "fp8": profile.fp8_tensor_tflops,
        "fp4": profile.fp4_tensor_tflops,
    }
    peak = peak_map[precision]
    if peak <= 0:
        raise ValueError(f"{profile.name} 不支持 {precision} 硬件算力基线")
    # mem_bandwidth_gbps 单位为 GB/s，I * BW 得到 GFLOP/s，除以 1000 转为 TFLOP/s
    bw_bound_tflops = (arithmetic_intensity * profile.mem_bandwidth_gbps) / 1000.0
    return min(peak, bw_bound_tflops)


def diagnose_point(
    profile: GPUHardwareProfile,
    point: RooflinePoint,
    precision: Literal["fp32", "fp16", "fp8", "fp4"] = "fp16",
) -> RooflineDiagnosis:
    """判断算子受限于显存带宽还是峰值算力，并计算硬件利用率。"""
    peak_map = {
        "fp32": profile.fp32_tflops,
        "fp16": profile.fp16_tensor_tflops,
        "fp8": profile.fp8_tensor_tflops,
        "fp4": profile.fp4_tensor_tflops,
    }
    peak = peak_map[precision]
    ridge = (peak * 1000.0) / profile.mem_bandwidth_gbps
    ceil = ceiling_tflops(profile, point.arithmetic_intensity, precision=precision)
    bottleneck: Literal["memory_bound", "compute_bound"] = (
        "memory_bound" if point.arithmetic_intensity < ridge else "compute_bound"
    )
    eff = (point.achieved_tflops / ceil * 100.0) if ceil > 0 else 0.0
    return RooflineDiagnosis(
        label=point.label,
        arithmetic_intensity=point.arithmetic_intensity,
        achieved_tflops=point.achieved_tflops,
        theoretical_ceiling_tflops=ceil,
        efficiency_pct=eff,
        bottleneck=bottleneck,
        headroom_tflops=max(0.0, ceil - point.achieved_tflops),
    )


def render_roofline_svg(
    profile: GPUHardwareProfile,
    points: Iterable[RooflinePoint],
    output_path: Optional[Path] = None,
    precision: Literal["fp32", "fp16"] = "fp16",
) -> str:
    """绘制对数坐标 Roofline SVG 图并可选落盘。"""
    pts = list(points)
    width, height = 820, 480
    pad_l, pad_r, pad_t, pad_b = 75, 40, 50, 60
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    x_min_exp, x_max_exp = -2, 3   # 0.01 ~ 1000 FLOP/Byte
    y_min_exp, y_max_exp = -2, 3.5 # 0.01 ~ ~3162 TFLOP/s

    def _sx(val: float) -> float:
        lv = math.log10(max(val, 10 ** x_min_exp))
        return pad_l + (lv - x_min_exp) / (x_max_exp - x_min_exp) * plot_w

    def _sy(val: float) -> float:
        lv = math.log10(max(val, 10 ** y_min_exp))
        return pad_t + plot_h - (lv - y_min_exp) / (y_max_exp - y_min_exp) * plot_h

    peak = profile.fp16_tensor_tflops if precision == "fp16" else profile.fp32_tflops
    ridge = (peak * 1000.0) / profile.mem_bandwidth_gbps

    # 屋顶线三点：左端、拐点、右端
    x0 = 10 ** x_min_exp
    x2 = 10 ** x_max_exp
    y0 = ceiling_tflops(profile, x0, precision=precision)
    y_ridge = peak
    y2 = ceiling_tflops(profile, x2, precision=precision)

    lines: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#0f172a"/>',
        f'<text x="{pad_l}" y="28" fill="#f8fafc" font-size="16" font-family="monospace">Roofline: {profile.name} ({precision.upper()}, BW={profile.mem_bandwidth_gbps:.0f} GB/s, Peak={peak:.1f} TFLOPS)</text>',
    ]

    # 对数网格线
    for exp in range(x_min_exp, x_max_exp + 1):
        x = _sx(10 ** exp)
        lines.append(f'<line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{pad_t + plot_h}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{x:.1f}" y="{height - 25}" fill="#94a3b8" font-size="11" text-anchor="middle" font-family="monospace">1e{exp}</text>')
    for exp in range(-2, 4):
        y = _sy(10 ** exp)
        lines.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l + plot_w}" y2="{y:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" fill="#94a3b8" font-size="11" text-anchor="end" font-family="monospace">1e{exp}</text>')

    # 坐标轴与屋顶线折线
    lines.append(f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" fill="none" stroke="#475569" stroke-width="1.5"/>')
    lines.append(
        f'<polyline points="{_sx(x0):.1f},{_sy(y0):.1f} {_sx(ridge):.1f},{_sy(y_ridge):.1f} {_sx(x2):.1f},{_sy(y2):.1f}" '
        f'fill="none" stroke="#38bdf8" stroke-width="3"/>'
    )
    # 拐点虚线
    lines.append(
        f'<line x1="{_sx(ridge):.1f}" y1="{_sy(y_ridge):.1f}" x2="{_sx(ridge):.1f}" y2="{pad_t + plot_h}" '
        f'stroke="#38bdf8" stroke-dasharray="4,4" stroke-width="1.2"/>'
    )
    lines.append(
        f'<text x="{_sx(ridge) + 6:.1f}" y="{_sy(y_ridge) - 8:.1f}" fill="#38bdf8" font-size="11" font-family="monospace">Ridge I*={ridge:.1f}</text>'
    )

    # 实测散点
    for pt in pts:
        diag = diagnose_point(profile, pt, precision=precision)
        cx, cy = _sx(pt.arithmetic_intensity), _sy(pt.achieved_tflops)
        color = "#f59e0b" if diag.bottleneck == "memory_bound" else "#22c55e"
        lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" fill="{color}" stroke="#0f172a" stroke-width="1.5"/>')
        lines.append(
            f'<text x="{cx + 8:.1f}" y="{cy + 4:.1f}" fill="#e2e8f0" font-size="11" font-family="monospace">{pt.label} ({diag.efficiency_pct:.0f}%)</text>'
        )

    lines.append(f'<text x="{pad_l + plot_w / 2:.1f}" y="{height - 6}" fill="#cbd5e1" font-size="12" text-anchor="middle" font-family="monospace">Arithmetic Intensity (FLOP / Byte)</text>')
    lines.append("</svg>")
    svg = "\n".join(lines)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(svg, encoding="utf-8")
    return svg
