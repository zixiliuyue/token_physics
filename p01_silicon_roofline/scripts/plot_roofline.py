"""根据 p01_roofline_bench CSV、NCU CSV 或内置扫频样本生成 Roofline 诊断报告与 SVG 图。"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import List

from common.hardware_profiles import get_profile
from common.roofline import RooflinePoint, diagnose_point, render_roofline_svg
from common.telemetry import parse_ncu_csv


def default_demo_points() -> List[RooflinePoint]:
    """提供从纯访存到高算力密度的标准扫频样例点，用于验证绘图与分类逻辑。"""
    return [
        RooflinePoint("bw_copy_vec4", arithmetic_intensity=0.125, achieved_tflops=0.05),
        RooflinePoint("sweep_steps_4", arithmetic_intensity=1.0, achieved_tflops=0.40),
        RooflinePoint("sweep_steps_64", arithmetic_intensity=16.0, achieved_tflops=6.20),
        RooflinePoint("sweep_steps_1024", arithmetic_intensity=256.0, achieved_tflops=68.0),
    ]


def parse_bench_csv(csv_path: Path) -> List[RooflinePoint]:
    """解析 `p01_roofline_bench --csv` 输出的标准扫频文件。"""
    pts: List[RooflinePoint] = []
    with csv_path.open("r", encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            pts.append(
                RooflinePoint(
                    label=row["kernel_label"],
                    arithmetic_intensity=float(row["arithmetic_intensity_flop_per_byte"]),
                    achieved_tflops=float(row["achieved_tflops"]),
                )
            )
    return pts


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 Roofline 诊断图")
    parser.add_argument("--profile", default="rtx_5060_ti_16g")
    parser.add_argument("--bench-csv", type=Path, default=None, help="来自 p01_roofline_bench --csv 的实测 CSV")
    parser.add_argument("--ncu-csv", type=Path, default=None, help="来自 Nsight Compute --csv 的计数器文件")
    parser.add_argument("--out", type=Path, default=Path("p01_silicon_roofline/roofline.svg"))
    args = parser.parse_args()

    profile = get_profile(args.profile)
    if args.bench_csv and args.bench_csv.exists():
        points = parse_bench_csv(args.bench_csv)
    elif args.ncu_csv and args.ncu_csv.exists():
        metrics = parse_ncu_csv(args.ncu_csv.read_text(encoding="utf-8"))
        points = [
            RooflinePoint(m.kernel_name, m.arithmetic_intensity, m.achieved_gflops / 1000.0)
            for m in metrics
        ]
    else:
        points = default_demo_points()

    render_roofline_svg(profile, points, output_path=args.out)
    for pt in points:
        d = diagnose_point(profile, pt)
        print(f"{d.label}: AI={d.arithmetic_intensity:.2f}, ceil={d.theoretical_ceiling_tflops:.2f} TFLOPS, bottleneck={d.bottleneck}, eff={d.efficiency_pct:.1f}%")


if __name__ == "__main__":
    main()
