"""Stage 7 手写 CUDA 融合 RMSNorm C ABI 桥接器。"""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import List, Sequence, Tuple


def run_fused_rmsnorm_c_ref(
    lib_path: Path,
    x: Sequence[float],
    residual: Sequence[float],
    weight: Sequence[float],
    rows: int,
    hidden_dim: int,
    eps: float = 1e-6,
) -> Tuple[List[float], List[float]]:
    """调用编译好的 libtp_p07_rmsnorm.so 验证 CUDA C++ 参考数值对齐。"""
    lib = ctypes.CDLL(str(lib_path))
    fn = lib.tp_fused_add_rmsnorm_host_ref
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
    ]
    n = rows * hidden_dim
    x_arr = (ctypes.c_float * n)(*x)
    r_arr = (ctypes.c_float * n)(*residual)
    w_arr = (ctypes.c_float * hidden_dim)(*weight)
    out_arr = (ctypes.c_float * n)()
    nr_arr = (ctypes.c_float * n)()
    fn(x_arr, r_arr, w_arr, out_arr, nr_arr, rows, hidden_dim, eps)
    return [float(out_arr[i]) for i in range(n)], [float(nr_arr[i]) for i in range(n)]


def run_fused_rmsnorm_cuda_tensor(
    lib_path: Path,
    x_cuda,
    res_cuda,
    w_cuda,
    out_cuda,
    new_res_cuda,
    eps: float = 1e-6,
    stream_ptr: int = 0,
) -> int:
    """直接传入 PyTorch FP32 CUDA Tensor 指针运行手写 `.cu` 融合核。"""
    lib = ctypes.CDLL(str(lib_path))
    fn = lib.tp_fused_rmsnorm_cuda_ptr
    fn.argtypes = [
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_uint64,
    ]
    fn.restype = ctypes.c_int
    rows, hidden_dim = x_cuda.shape
    return int(
        fn(
            int(x_cuda.data_ptr()),
            int(res_cuda.data_ptr()),
            int(w_cuda.data_ptr()),
            int(out_cuda.data_ptr()),
            int(new_res_cuda.data_ptr()),
            rows,
            hidden_dim,
            eps,
            int(stream_ptr),
        )
    )
