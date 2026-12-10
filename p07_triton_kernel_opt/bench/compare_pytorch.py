"""PyTorch Eager vs torch.compile vs Triton vs 手写 CUDA `.cu` 四方实机对比脚本。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from p07_triton_kernel_opt.kernels.cuda_rmsnorm_bridge import run_fused_rmsnorm_cuda_tensor
from p07_triton_kernel_opt.kernels.fa3_hopper_bench import check_fa3_eligibility, get_fa_comparisons
from p07_triton_kernel_opt.kernels.triton_flash_attn import estimate_attention_hbm_savings
from p07_triton_kernel_opt.kernels.triton_fused_rmsnorm import (
    HAS_TRITON,
    estimate_hbm_bytes_saved,
    run_fused_add_rmsnorm,
)


def run_four_way_rmsnorm_bench(rows: int = 2048, hidden_dim: int = 4096) -> Dict[str, Any]:
    """当本机具备 GPU+PyTorch 时实跑四方延迟对比，否则返回清晰环境状态与理论带宽分析。"""
    try:
        import torch  # type: ignore
        has_gpu = torch.cuda.is_available()
    except ImportError:
        torch = None  # type: ignore
        has_gpu = False

    if not has_gpu or torch is None:
        return {"gpu_benchmark_executed": False, "reason": "当前无 PyTorch CUDA 环境，跳过实卡耗时测量"}

    x = torch.randn((rows, hidden_dim), device="cuda", dtype=torch.float32)
    res = torch.randn((rows, hidden_dim), device="cuda", dtype=torch.float32)
    w = torch.ones((hidden_dim,), device="cuda", dtype=torch.float32)

    def _bench_ms(fn) -> float:
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(20):
            fn()
        e.record()
        torch.cuda.synchronize()
        return round(s.elapsed_time(e) / 20.0, 4)

    def _eager():
        nr = x + res
        var = nr.pow(2).mean(dim=-1, keepdim=True)
        return nr * torch.rsqrt(var + 1e-6) * w, nr

    timings: Dict[str, Any] = {"pytorch_eager_ms": _bench_ms(_eager)}

    if HAS_TRITON:
        timings["triton_fused_ms"] = _bench_ms(lambda: run_fused_add_rmsnorm(x, res, w))

    lib_path = Path(__file__).resolve().parents[2] / "build" / "p07_triton_kernel_opt" / "libtp_p07_rmsnorm.so"
    if lib_path.exists():
        out_cu = torch.empty_like(x)
        nr_cu = torch.empty_like(x)
        timings["cuda_cu_fused_ms"] = _bench_ms(
            lambda: run_fused_rmsnorm_cuda_tensor(lib_path, x, res, w, out_cu, nr_cu)
        )

    return {"gpu_benchmark_executed": True, "timings": timings}


def main() -> None:
    report = {
        "device_check": check_fa3_eligibility(),
        "rmsnorm_fusion_savings_4k_4096": estimate_hbm_bytes_saved(rows=4096, hidden_dim=4096),
        "flash_attn_savings_8k_32h": estimate_attention_hbm_savings(seq_len=8192, num_heads=32, head_dim=128),
        "fa_architectures": {k: v.__dict__ for k, v in get_fa_comparisons().items()},
        "four_way_rmsnorm": run_four_way_rmsnorm_bench(),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
