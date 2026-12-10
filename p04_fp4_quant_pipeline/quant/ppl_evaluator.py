"""滑窗困惑度（Sliding-Window Perplexity）评测引擎。

支持两种运行路径：
1. 纯数学概率/对数似然序列评测（用于基线对齐与单测验证）；
2. 在安装 PyTorch + Transformers 的 GPU 环境直接对真实量化模型按 stride=512 滑窗计算 WikiText-2 PPL。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class PerplexityReport:
    num_tokens_evaluated: int
    mean_nll: float
    perplexity: float
    delta_vs_baseline_pct: float


def evaluate_sliding_window_nll(
    token_probs: Sequence[float],
    baseline_ppl: float | None = None,
) -> PerplexityReport:
    """根据逐 token 条件概率序列计算困惑度及相对基线的退化百分比。"""
    if not token_probs:
        raise ValueError("token_probs 不能为空")
    nlls = [-math.log(max(p, 1e-12)) for p in token_probs]
    mean_nll = sum(nlls) / len(nlls)
    ppl = math.exp(mean_nll)
    delta_pct = ((ppl - baseline_ppl) / baseline_ppl * 100.0) if (baseline_ppl and baseline_ppl > 0) else 0.0
    return PerplexityReport(
        num_tokens_evaluated=len(token_probs),
        mean_nll=round(mean_nll, 6),
        perplexity=round(ppl, 4),
        delta_vs_baseline_pct=round(delta_pct, 3),
    )


def evaluate_hf_model_ppl(model_id: str, text_corpus: str, stride: int = 512, max_length: int = 1024) -> PerplexityReport:
    """使用真实 PyTorch + Transformers 模型在 GPU 上计算滑窗困惑度。"""
    import torch  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="auto", device_map="auto" if device == "cuda" else None)
    enc = tok(text_corpus, return_tensors="pt")
    seq_len = enc.input_ids.size(1)

    nll_sum = 0.0
    total_toks = 0
    prev_end = 0
    for begin in range(0, seq_len, stride):
        end = min(begin + max_length, seq_len)
        trg_len = end - prev_end
        input_ids = enc.input_ids[:, begin:end].to(device)
        target_ids = input_ids.clone()
        target_ids[:, :-trg_len] = -100
        with torch.no_grad():
            outputs = model(input_ids, labels=target_ids)
            nll_sum += float(outputs.loss) * trg_len
        total_toks += trg_len
        prev_end = end
        if end == seq_len:
            break

    mean_nll = nll_sum / max(total_toks, 1)
    return PerplexityReport(total_toks, round(mean_nll, 6), round(math.exp(mean_nll), 4), 0.0)
