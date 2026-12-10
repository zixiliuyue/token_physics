"""nvidia-smi / DCGM 实时采样对比脚本。"""

from __future__ import annotations

import argparse
import json
import time

from common.telemetry import sample_gpu_snapshot


def main() -> None:
    parser = argparse.ArgumentParser(description="采样 GPU 显存与功耗利用率")
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--interval", type=float, default=0.5)
    parser.add_argument("--profile", default="rtx_5060_ti_16g")
    args = parser.parse_args()

    records = []
    for i in range(args.samples):
        snap = sample_gpu_snapshot(fallback_profile=args.profile)
        records.append(snap.__dict__)
        if i + 1 < args.samples:
            time.sleep(args.interval)
    print(json.dumps(records, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
