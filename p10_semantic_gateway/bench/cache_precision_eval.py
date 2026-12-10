"""评估不同语义相似度阈值（0.95 vs 0.98 vs 0.99）的召回率与误命中率（False Positive）。"""

from __future__ import annotations

import json
from typing import List, Tuple

from p10_semantic_gateway.gateway.semantic_cache import SemanticCache


def evaluate_cache_thresholds() -> List[dict]:
    seed_pairs: List[Tuple[str, str]] = [
        ("Explain PagedAttention memory blocks", "PagedAttention manages KV in non-contiguous pages."),
        ("How to compute 70B KV cache size?", "Use 2 * L * n_kv * d_head * S * bytes."),
    ]
    # (query, expected_hit_answer_substring_or_None)
    eval_queries: List[Tuple[str, str | None]] = [
        ("Explain PagedAttention memory blocks", "PagedAttention"),      # 精确复用 -> 应命中
        ("Explain PagedAttention memory block", "PagedAttention"),       # 微小同义改写 -> 理想命中
        ("Explain FlashAttention memory tiles", None),                   # 概念完全不同 -> 绝不可误命中！
        ("How to compute 8B KV cache size?", None),                      # 参数量不同 -> 绝不可误命中！
    ]

    rows = []
    for thresh in (0.90, 0.95, 0.98, 0.99):
        cache = SemanticCache(similarity_threshold=thresh)
        for p, a in seed_pairs:
            cache.put(p, a, model="qwen7b")
        tp = fp = fn = tn = 0
        for q, expected in eval_queries:
            hit = cache.lookup(q, model="qwen7b")
            if expected is not None:
                if hit is not None and expected in hit[0]:
                    tp += 1
                else:
                    fn += 1
            else:
                if hit is not None:
                    fp += 1
                else:
                    tn += 1
        rows.append({
            "threshold": thresh,
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "true_negatives": tn,
        })
    return rows


if __name__ == "__main__":
    print(json.dumps(evaluate_cache_thresholds(), indent=2, ensure_ascii=False))
