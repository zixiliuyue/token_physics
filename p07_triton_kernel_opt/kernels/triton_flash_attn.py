"""Triton Tiled Online-Softmax 融合注意力内核与数值参考实现。

核心优化原理：
普通 PyTorch 注意力需要把 S×S 注意力分数矩阵与 Softmax 概率写回 HBM（O(S²) 显存与带宽）；
Online Softmax 在片上分块遍历 K/V 时动态修正局部最大值 m_i 与归一化分母 l_i，
全程无需落地 S×S 中间矩阵，将注意力带宽从 O(S²) 压缩至 O(S)。
"""

from __future__ import annotations

import math
from typing import List, Sequence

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
    def _triton_flash_attn_fwd_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        Out_ptr,
        stride_qb,
        stride_qh,
        stride_qm,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_kd,
        seq_len,
        sm_scale,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        # 简化为单头/展平 batch*head 偏移，便于教学对照与 5060 Ti 调试
        q_base = Q_ptr + pid_bh * stride_qh
        k_base = K_ptr + pid_bh * stride_kh
        v_base = V_ptr + pid_bh * stride_kh
        o_base = Out_ptr + pid_bh * stride_qh

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        q_ptrs = q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
        q = tl.load(q_ptrs, mask=offs_m[:, None] < seq_len, other=0.0)

        m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        for start_n in range(0, seq_len, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            k_ptrs = k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd
            v_ptrs = v_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd
            k = tl.load(k_ptrs, mask=offs_n[:, None] < seq_len, other=0.0)
            v = tl.load(v_ptrs, mask=offs_n[:, None] < seq_len, other=0.0)

            qk = tl.dot(q, tl.trans(k)) * sm_scale
            qk = tl.where(offs_n[None, :] < seq_len, qk, -float("inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.exp(qk - m_ij[:, None])
            alpha = tl.exp(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_ij

        acc = acc / l_i[:, None]
        o_ptrs = o_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
        tl.store(o_ptrs, acc.to(Out_ptr.dtype.element_ty), mask=offs_m[:, None] < seq_len)


def tiled_online_softmax_attention_ref(
    q: Sequence[Sequence[float]],
    k: Sequence[Sequence[float]],
    v: Sequence[Sequence[float]],
    tile_n: int = 2,
) -> List[List[float]]:
    """分块 Online-Softmax 纯 Python 数学等价验证实现（不物化完整 S×S 矩阵）。"""
    seq_len = len(q)
    head_dim = len(q[0])
    scale = 1.0 / math.sqrt(head_dim)
    outputs: List[List[float]] = []

    for i in range(seq_len):
        m_i = -float("inf")
        l_i = 0.0
        acc = [0.0] * head_dim

        for start_n in range(0, seq_len, tile_n):
            end_n = min(seq_len, start_n + tile_n)
            scores = [
                sum(q[i][d] * k[j][d] for d in range(head_dim)) * scale
                for j in range(start_n, end_n)
            ]
            m_ij = max(m_i, max(scores))
            alpha = 0.0 if m_i == -float("inf") else math.exp(m_i - m_ij)
            exps = [math.exp(s - m_ij) for s in scores]
            l_i = l_i * alpha + sum(exps)
            for d in range(head_dim):
                pv = sum(exps[idx] * v[start_n + idx][d] for idx in range(end_n - start_n))
                acc[d] = acc[d] * alpha + pv
            m_i = m_ij

        outputs.append([x / l_i for x in acc])
    return outputs


def estimate_attention_hbm_savings(seq_len: int, num_heads: int, head_dim: int, elem_bytes: int = 2) -> dict:
    """对比朴素注意力与 FlashAttention 在 HBM 读写量上的数量级差异。"""
    # 朴素注意力：写 S×S 分数 + 读 S×S 写 S×S Softmax + 读 S×S 乘 V ≈ 4 * H * S^2 * elem_bytes
    naive_ss_bytes = 4 * num_heads * seq_len * seq_len * elem_bytes
    qkv_io_bytes = 4 * num_heads * seq_len * head_dim * elem_bytes
    naive_total = naive_ss_bytes + qkv_io_bytes
    flash_total = qkv_io_bytes
    return {
        "naive_hbm_mb": round(naive_total / (1024 ** 2), 2),
        "flash_hbm_mb": round(flash_total / (1024 ** 2), 2),
        "reduction_ratio": round(naive_total / max(flash_total, 1), 2),
    }
