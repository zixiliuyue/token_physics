"""RTX 5060 Ti 16GB (sm_120) 与全仓运行环境一键体检脚本。"""

from __future__ import annotations

import importlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from common.telemetry import summarize_telemetry_env


def _pkg_version(name: str) -> str | None:
    try:
        mod = importlib.import_module(name)
        return getattr(mod, "__version__", "installed")
    except ImportError:
        return None


def _cmd_line(cmd: list[str]) -> str | None:
    if not shutil.which(cmd[0]):
        return None
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=5)
        return proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "ok"
    except subprocess.SubprocessError:
        return None


def inspect_environment() -> Dict[str, Any]:
    root = Path(__file__).resolve().parents[1]
    build_dir = root / "build"
    so_targets = [
        "p03_tiered_kv_offloader/libtp_p03_dma.so",
        "p04_fp4_quant_pipeline/libtp_p04_fp4.so",
        "p05_constrained_decoder/libtp_p05_bitmask.so",
        "p07_triton_kernel_opt/libtp_p07_rmsnorm.so",
    ]
    return {
        "python": sys.version.split()[0],
        "gpu_telemetry": summarize_telemetry_env(),
        "toolchains": {
            "nvcc": _cmd_line(["nvcc", "--version"]),
            "cmake": _cmd_line(["cmake", "--version"]),
            "ncu": shutil.which("ncu"),
            "cargo": shutil.which("cargo"),
            "llama_cpp": shutil.which("llama-server") or shutil.which("llama-cli"),
        },
        "python_packages": {
            pkg: _pkg_version(pkg)
            for pkg in ("torch", "triton", "vllm", "sglang", "transformers", "xgrammar", "pytest")
        },
        "compiled_cuda_shared_libs": {
            rel: (build_dir / rel).exists() for rel in so_targets
        },
    }


if __name__ == "__main__":
    print(json.dumps(inspect_environment(), indent=2, ensure_ascii=False))
