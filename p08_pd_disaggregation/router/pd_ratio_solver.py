"""P:D 异构节点比例求解器：根据输入/输出长度分布与硬件规格求解最优 Prefill:Decode 节点比。"""

from __future__ import annotations

import math
from dataclasses import dataclass

from common.hardware_profiles import GPUHardwareProfile


@dataclass(frozen=True)
class PDRatioPlan:
    prefill_nodes: int
    decode_nodes: int
    prefill_capacity_tps: float
    decode_capacity_tps: float
    kv_transfer_ms_per_req: float
    hourly_cost_usd: float


def solve_pd_ratio(
    prefill_gpu: GPUHardwareProfile,
    decode_gpu: GPUHardwareProfile,
    avg_prompt_tokens: int,
    avg_output_tokens: int,
    target_rps: float,
    kv_bytes_per_token: int = 131072,  # 例如 70B GQA FP8 或 32K 中等模型
    rdma_bw_gbps: float = 45.0,
) -> PDRatioPlan:
    """分别计算满足目标 RPS 所需的计算卡（Prefill）与带宽卡（Decode）数量。"""
    # Prefill 吞吐（按 H100/目标卡 40% MFU 估算有效 token/s）
    # 70B 级别估算：单 token 140 GFLOP
    flops_per_tok = 1.4e11
    p_tok_per_sec = (prefill_gpu.fp16_tensor_tflops * 1e12 * 0.45) / flops_per_tok
    needed_p_tok_s = target_rps * avg_prompt_tokens
    p_nodes = max(1, math.ceil(needed_p_tok_s / max(p_tok_per_sec, 1.0)))

    # Decode 吞吐受显存带宽限制：每步需读取模型（按 70B FP8=70GB），多并发下估算有效输出 tok/s
    d_tok_per_sec = (decode_gpu.mem_bandwidth_gbps * 1e9 * 0.65) / 7e10 * 16.0  # batch=16 合并读权重
    needed_d_tok_s = target_rps * avg_output_tokens
    d_nodes = max(1, math.ceil(needed_d_tok_s / max(d_tok_per_sec, 1.0)))

    kv_bytes = avg_prompt_tokens * kv_bytes_per_token
    kv_xfer_ms = (kv_bytes / (rdma_bw_gbps * 1e6)) + 0.01  # 10us RDMA 握手

    return PDRatioPlan(
        prefill_nodes=p_nodes,
        decode_nodes=d_nodes,
        prefill_capacity_tps=round(p_nodes * p_tok_per_sec, 1),
        decode_capacity_tps=round(d_nodes * d_tok_per_sec, 1),
        kv_transfer_ms_per_req=round(kv_xfer_ms, 3),
        hourly_cost_usd=round(p_nodes * prefill_gpu.hourly_price_usd + d_nodes * decode_gpu.hourly_price_usd, 2),
    )
