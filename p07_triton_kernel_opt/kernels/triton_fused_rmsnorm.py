"""Triton 融合 Residual + RMSNorm 内核与 HBM 访存节流分析。

为什么必须融合 Residual + RMSNorm：
标准 PyTorch 写法需要两次独立读写：
  1. y = x + residual   (读 x, residual；写 y → HBM 3N)
  2. out = rmsnorm(y)   (读 y, weight；写 out → HBM 2N+W)
融合后把中间张量 y 留在 SRAM/寄存器内，总 DRAM 访问从 ~5N 降到 ~3N（节省约 40% 带宽）。
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

try:
    import torch
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    torch = None  # type: ignore
    triton = None  # type: ignore
    tl = None  # type: ignore
    HAS_TRITON = False


if HAS_TRITON:
    @triton.jit
    def _fused_add_rmsnorm_kernel(
        x_ptr,
        res_ptr,
        w_ptr,
        out_ptr,
        new_res_ptr,
        stride_row,
        n_cols,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        row_idx = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols

        offset = row_idx * stride_row + cols
        # 用 FP32 加载累加，防止 FP16 下平方求和溢出
        x = tl.load(x_ptr + offset, mask=mask, other=0.0).to(tl.float32)
        res = tl.load(res_ptr + offset, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=1.0).to(tl.float32)

        summed = x + res
        # 保存更新后的残差流供后续层使用，但无需再额外启动一次加法内核
        tl.store(new_res_ptr + offset, summed, mask=mask)

        var = tl.sum(summed * summed, axis=0) / n_cols
        rstd = tl.rsqrt(var + eps)
        normed = summed * rstd * w
        tl.store(out_ptr + offset, normed, mask=mask)


def reference_add_rmsnorm_row(
    x: Sequence[float],
    residual: Sequence[float],
    weight: Sequence[float],
    eps: float = 1e-6,
) -> Tuple[List[float], List[float]]:
    """纯 Python FP32 精确参考实现，用于在无 GPU 环境与 Triton/PyTorch 结果做数值对齐测试。"""
    n = len(x)
    new_res = [float(a) + float(b) for a, b in zip(x, residual)]
    mean_sq = sum(v * v for v in new_res) / n
    rstd = 1.0 / math.sqrt(mean_sq + eps)
    out = [v * rstd * float(w) for v, w in zip(new_res, weight)]
    return out, new_res


def estimate_hbm_bytes_saved(rows: int, hidden_dim: int, elem_bytes: int = 2) -> dict:
    """定量计算融合前后理论 HBM 读写字节数与带宽节省比例。"""
    tensor_bytes = rows * hidden_dim * elem_bytes
    # 未融合：Add(读x, 读res, 写new_res = 3T) + RMSNorm(读new_res, 写out = 2T) = 5T
    unfused = 5 * tensor_bytes
    # 融合后：读x, 读res, 写new_res, 写out = 4T（若原地更新残差可再降至 3T）
    fused = 4 * tensor_bytes
    saved_pct = (unfused - fused) / unfused * 100.0
    return {"unfused_bytes": unfused, "fused_bytes": fused, "saved_pct": round(saved_pct, 2)}


def run_fused_add_rmsnorm(x_tensor, res_tensor, w_tensor, eps: float = 1e-6):
    """统一调度入口：GPU+Triton 可用时走融合内核，否则走 PyTorch 参考路径。"""
    if HAS_TRITON and torch is not None and x_tensor.is_cuda:
        rows, n_cols = x_tensor.shape
        out = torch.empty_like(x_tensor)
        new_res = torch.empty_like(res_tensor)
        block_size = triton.next_power_of_2(n_cols)
        _fused_add_rmsnorm_kernel[(rows,)](
            x_tensor,
            res_tensor,
            w_tensor,
            out,
            new_res,
            x_tensor.stride(0),
            n_cols,
            eps,
            BLOCK_SIZE=block_size,
        )
        return out, new_res
    if torch is not None:
        new_res = x_tensor + res_tensor
        var = new_res.float().pow(2).mean(dim=-1, keepdim=True)
        out = (new_res.float() * torch.rsqrt(var + eps)).to(x_tensor.dtype) * w_tensor
        return out, new_res
    raise RuntimeError("PyTorch 未安装，请调用 reference_add_rmsnorm_row 进行数学校验。")
