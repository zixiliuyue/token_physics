"""Stage 3 原生 CUDA 双流异步 Pinned DMA 桥接器（ctypes）。"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class DMABenchResult:
    available: bool
    pageable_gbps: float
    pinned_gbps: float
    serial_ms: float
    overlap_ms: float


def find_dma_shared_lib(build_dir: Optional[Path] = None) -> Optional[Path]:
    candidates = []
    if build_dir is not None:
        candidates.append(build_dir / "p03_tiered_kv_offloader" / "libtp_p03_dma.so")
        candidates.append(build_dir / "libtp_p03_dma.so")
    root = Path(__file__).resolve().parents[2]
    candidates.append(root / "build" / "p03_tiered_kv_offloader" / "libtp_p03_dma.so")
    for p in candidates:
        if p.exists():
            return p
    return None


def run_native_dma_bench(kv_bytes: int = 32 * 1024 * 1024, build_dir: Optional[Path] = None) -> DMABenchResult:
    lib_path = find_dma_shared_lib(build_dir)
    if lib_path is None:
        return DMABenchResult(False, 0.0, 0.0, 0.0, 0.0)

    lib = ctypes.CDLL(str(lib_path))
    fn = lib.tp_run_async_dma_benchmark
    fn.argtypes = [
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    fn.restype = ctypes.c_int

    pag, pin, ser, ovl = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
    rc = fn(kv_bytes, ctypes.byref(pag), ctypes.byref(pin), ctypes.byref(ser), ctypes.byref(ovl))
    if rc != 0:
        return DMABenchResult(False, 0.0, 0.0, 0.0, 0.0)
    return DMABenchResult(True, round(pag.value, 2), round(pin.value, 2), round(ser.value, 3), round(ovl.value, 3))
