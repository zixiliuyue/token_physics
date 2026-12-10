"""KV 块对称 INT8 量化压缩：将卸载到 CPU/NVMe 的 KV 带宽需求减半。"""

from __future__ import annotations

import struct
from typing import List, Sequence, Tuple


def quantize_kv_int8(values: Sequence[float]) -> Tuple[bytes, float]:
    """将一组 FP32/FP16 KV 值对称量化为 int8 字节流 + float32 scale。"""
    if not values:
        return b"", 1.0
    max_abs = max(abs(v) for v in values)
    scale = max(max_abs / 127.0, 1e-8)
    q_vals = [max(-127, min(127, int(round(v / scale)))) for v in values]
    packed = struct.pack(f"{len(q_vals)}b", *q_vals)
    return packed, scale


def dequantize_kv_int8(packed: bytes, scale: float) -> List[float]:
    """将落盘的 int8 KV 字节流反量化恢复为浮点向量。"""
    if not packed:
        return []
    q_vals = struct.unpack(f"{len(packed)}b", packed)
    return [float(q) * scale for q in q_vals]
