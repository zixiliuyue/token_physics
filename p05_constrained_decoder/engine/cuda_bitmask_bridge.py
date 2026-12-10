"""Stage 5 位掩码压缩打包与 CUDA `.so` 桥接器。"""

from __future__ import annotations

import ctypes
import math
from pathlib import Path
from typing import List, Sequence


def pack_bool_mask_to_uint32(allowed_flags: Sequence[bool]) -> List[int]:
    """将词表级布尔合法标志压缩为紧凑的 uint32 位图（减少 32 倍 H2D 传输开销）。"""
    stride = (len(allowed_flags) + 31) // 32
    words = [0] * stride
    for idx, ok in enumerate(allowed_flags):
        if ok:
            words[idx >> 5] |= 1 << (idx & 31)
    return words


def apply_bitmask_c_ref(
    lib_path: Path,
    logits: Sequence[float],
    bitmask_words: Sequence[int],
    batch_size: int,
    vocab_size: int,
) -> List[float]:
    """直接调用编译好的共享库中的 tp_apply_bitmask_host_ref 执行原地掩码过滤。"""
    lib = ctypes.CDLL(str(lib_path))
    fn = lib.tp_apply_bitmask_host_ref
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    stride = (vocab_size + 31) // 32
    lg_arr = (ctypes.c_float * len(logits))(*logits)
    mk_arr = (ctypes.c_uint32 * len(bitmask_words))(*bitmask_words)
    fn(lg_arr, mk_arr, batch_size, vocab_size, stride)
    return [float(lg_arr[i]) for i in range(len(logits))]
