"""TP / PP / EP / 序列并行（Ulysses & Ring SP）通信量与单卡显存建模器。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ParallelismEstimate:
    strategy: str
    world_size: int
    weights_per_gpu_gb: float
    kv_per_gpu_gb: float
    comm_bytes_per_layer_per_token: int
    primary_collective: str


def estimate_parallelism_overhead(
    total_weights_gb: float,
    total_kv_gb: float,
    hidden_size: int,
    tp_size: int = 1,
    pp_size: int = 1,
    ep_size: int = 1,
    sp_size: int = 1,
    elem_bytes: int = 2,
) -> ParallelismEstimate:
    """量化不同并行策略的单卡显存缩减效果与层间集合通信开销。"""
    world = tp_size * pp_size * sp_size
    w_per_gpu = total_weights_gb / max(tp_size * pp_size, 1)
    # 序列并行 (SP) 与 TP 都能按比例分摊长上下文 KV Cache
    kv_per_gpu = total_kv_gb / max(tp_size * sp_size, 1)

    if ep_size > 1:
        collective = "All-to-All (MoE Token Dispatch/Combine)"
        comm = 2 * hidden_size * elem_bytes
        strategy = f"TP{tp_size}-PP{pp_size}-EP{ep_size}-SP{sp_size}"
    elif sp_size > 1:
        collective = "All-to-All (Ulysses) / P2P Ring SendRecv (Ring SP)"
        comm = 2 * hidden_size * elem_bytes
        strategy = f"TP{tp_size}-SP{sp_size}"
    elif tp_size > 1:
        collective = "AllReduce (2x per Transformer layer)"
        comm = 2 * hidden_size * elem_bytes
        strategy = f"TP{tp_size}"
    else:
        collective = "P2P SendRecv (PP stage boundary)"
        comm = hidden_size * elem_bytes
        strategy = f"PP{pp_size}"

    return ParallelismEstimate(
        strategy=strategy,
        world_size=world,
        weights_per_gpu_gb=round(w_per_gpu, 2),
        kv_per_gpu_gb=round(kv_per_gpu, 2),
        comm_bytes_per_layer_per_token=comm,
        primary_collective=collective,
    )
