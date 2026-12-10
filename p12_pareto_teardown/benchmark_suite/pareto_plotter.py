"""帕累托前沿（Pareto Frontier）支配点筛选算法与纯 Python SVG 绘图器。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional


@dataclass(frozen=True)
class EngineBenchmarkPoint:
    """单个引擎在某并发度下的性能与成本坐标点。"""

    engine: str          # "vLLM" | "SGLang" | "TensorRT-LLM"
    concurrency: int
    ttft_p95_ms: float   # 越小越好
    throughput_tps: float  # 越大越好
    cost_per_1m_usd: float  # 越小越好


def compute_pareto_frontier(points: Iterable[EngineBenchmarkPoint]) -> List[EngineBenchmarkPoint]:
    """筛选三维优化目标的非支配解（最小化 ttft_p95_ms 与 cost_per_1m_usd，最大化 throughput_tps）。"""
    pts = list(points)
    frontier: List[EngineBenchmarkPoint] = []
    for cand in pts:
        dominated = False
        for other in pts:
            if other is cand:
                continue
            not_worse = (
                other.ttft_p95_ms <= cand.ttft_p95_ms
                and other.cost_per_1m_usd <= cand.cost_per_1m_usd
                and other.throughput_tps >= cand.throughput_tps
            )
            strictly_better = (
                other.ttft_p95_ms < cand.ttft_p95_ms
                or other.cost_per_1m_usd < cand.cost_per_1m_usd
                or other.throughput_tps > cand.throughput_tps
            )
            if not_worse and strictly_better:
                dominated = True
                break
        if not dominated:
            frontier.append(cand)
    return sorted(frontier, key=lambda p: p.ttft_p95_ms)


def render_pareto_svg(
    title: str,
    points: Iterable[EngineBenchmarkPoint],
    output_path: Optional[Path] = None,
) -> str:
    """绘制 TTFT (X轴，越左越快) vs 吞吐量 (Y轴，越高越好) 的多引擎对比与帕累托前沿 SVG。"""
    pts = list(points)
    frontier = set(compute_pareto_frontier(pts))
    w, h = 760, 440
    pl, pr, pt, pb = 70, 30, 50, 55
    pw, ph = w - pl - pr, h - pt - pb

    max_x = max((p.ttft_p95_ms for p in pts), default=100.0) * 1.1
    max_y = max((p.throughput_tps for p in pts), default=100.0) * 1.1

    def _sx(x: float) -> float:
        return pl + (x / max(max_x, 1e-6)) * pw

    def _sy(y: float) -> float:
        return pt + ph - (y / max(max_y, 1e-6)) * ph

    color_map = {"vLLM": "#38bdf8", "SGLang": "#a855f7", "TensorRT-LLM": "#22c55e"}
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#0f172a"/>',
        f'<text x="{pl}" y="28" fill="#f8fafc" font-size="15" font-family="monospace">{title}</text>',
        f'<rect x="{pl}" y="{pt}" width="{pw}" height="{ph}" fill="none" stroke="#475569" stroke-width="1.5"/>',
    ]

    f_pts = sorted(frontier, key=lambda p: p.ttft_p95_ms)
    if len(f_pts) >= 2:
        poly = " ".join(f"{_sx(p.ttft_p95_ms):.1f},{_sy(p.throughput_tps):.1f}" for p in f_pts)
        lines.append(f'<polyline points="{poly}" fill="none" stroke="#facc15" stroke-dasharray="5,4" stroke-width="2"/>')

    for p in pts:
        cx, cy = _sx(p.ttft_p95_ms), _sy(p.throughput_tps)
        col = color_map.get(p.engine, "#e2e8f0")
        ring = ' stroke="#facc15" stroke-width="2.5"' if p in frontier else ""
        lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.5" fill="{col}"{ring}/>')
        lines.append(
            f'<text x="{cx + 7:.1f}" y="{cy + 4:.1f}" fill="#cbd5e1" font-size="10" font-family="monospace">{p.engine} c={p.concurrency} (${p.cost_per_1m_usd:.2f}/1M)</text>'
        )

    lines.append(f'<text x="{pl + pw / 2:.1f}" y="{h - 12}" fill="#94a3b8" font-size="12" text-anchor="middle" font-family="monospace">TTFT P95 (ms) - Lower is Better</text>')
    lines.append("</svg>")
    svg = "\n".join(lines)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(svg, encoding="utf-8")
    return svg
