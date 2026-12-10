"""Stage 4 FP4 E2M1 位打包工具与 CUDA `.so` 桥接器。"""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from p04_fp4_quant_pipeline.quant.fp4_simulator import FP4_E2M1_MAX, FP4_E2M1_POSITIVE_LEVELS


def _encode_e2m1_nibble(norm_val: float) -> int:
    """将归一化到 [-6, 6] 的浮点编码为 4-bit E2M1 nibble（bit3=符号, bit2..0=幅值索引）。"""
    sign_bit = 0x8 if norm_val < 0 else 0x0
    mag = abs(norm_val)
    best_idx = min(range(8), key=lambda idx: abs(FP4_E2M1_POSITIVE_LEVELS[idx] - mag))
    if best_idx == 0:
        sign_bit = 0
    return sign_bit | best_idx


def pack_row_major_fp4(
    matrix_flat: Sequence[float],
    n_rows: int,
    k_cols: int,
    group_size: int = 32,
) -> Tuple[bytes, List[float]]:
    """将行优先浮点权重矩阵按 group_size 量化并每 2 个权重打包进 1 字节。"""
    if k_cols % 2 != 0 or k_cols % group_size != 0:
        raise ValueError("k_cols 必须是 2 和 group_size 的整数倍")
    if len(matrix_flat) != n_rows * k_cols:
        raise ValueError("矩阵元素数与 n_rows * k_cols 不匹配")

    packed = bytearray((n_rows * k_cols) // 2)
    scales: List[float] = []

    for r in range(n_rows):
        row_off = r * k_cols
        for g in range(k_cols // group_size):
            g_off = row_off + g * group_size
            chunk = matrix_flat[g_off : g_off + group_size]
            max_abs = max((abs(v) for v in chunk), default=0.0)
            scale = max(max_abs / FP4_E2M1_MAX, 1e-8)
            scales.append(scale)
            for j in range(0, group_size, 2):
                n0 = _encode_e2m1_nibble(chunk[j] / scale)
                n1 = _encode_e2m1_nibble(chunk[j + 1] / scale)
                packed[(g_off + j) // 2] = (n1 << 4) | n0
    return bytes(packed), scales


def run_fp4_gemv_c_ref(
    lib_path: Path,
    w_packed: bytes,
    scales: Sequence[float],
    x: Sequence[float],
    n_rows: int,
    k_cols: int,
    group_size: int = 32,
) -> List[float]:
    """直接调用编译好的 C/CUDA 共享库中的 tp_fp4_gemv_host_ref 验证位解包一致性。"""
    lib = ctypes.CDLL(str(lib_path))
    fn = lib.tp_fp4_gemv_host_ref
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    w_arr = (ctypes.c_uint8 * len(w_packed)).from_buffer_copy(w_packed)
    s_arr = (ctypes.c_float * len(scales))(*scales)
    x_arr = (ctypes.c_float * len(x))(*x)
    y_arr = (ctypes.c_float * n_rows)()
    fn(w_arr, s_arr, x_arr, y_arr, n_rows, k_cols, group_size)
    return [float(y_arr[i]) for i in range(n_rows)]


def run_fp4_gemv_cuda_tensor(
    lib_path: Path,
    w_packed_cuda,
    scales_cuda,
    x_cuda,
    y_cuda,
    n_rows: int,
    k_cols: int,
    group_size: int = 32,
    stream_ptr: int = 0,
) -> int:
    """直接向编译好的 CUDA `.so` 传入 PyTorch CUDA Tensor 的 data_ptr()，实现零拷贝推理计算。"""
    lib = ctypes.CDLL(str(lib_path))
    fn = lib.tp_fp4_gemv_cuda_ptr
    fn.argtypes = [
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
    ]
    fn.restype = ctypes.c_int
    return int(
        fn(
            int(w_packed_cuda.data_ptr()),
            int(scales_cuda.data_ptr()),
            int(x_cuda.data_ptr()),
            int(y_cuda.data_ptr()),
            n_rows,
            k_cols,
            group_size,
            int(stream_ptr),
        )
    )
