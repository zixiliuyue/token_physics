"""语义缓存引擎（>0.98 相似度零 GPU 命中）与防串台命名空间隔离。"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


def simple_char_ngram_embedding(text: str, dim: int = 128) -> List[float]:
    """轻量零外部依赖 3-gram 特征哈希嵌入，用于本地单测与快速前置过滤（生产可替换为 bge-small/e5）。"""
    vec = [0.0] * dim
    cleaned = re.sub(r"\s+", " ", text.strip().lower())
    if not cleaned:
        return vec
    padded = f"^{cleaned}$"
    for i in range(max(1, len(padded) - 2)):
        gram = padded[i : i + 3]
        idx = int.from_bytes(hashlib.blake2b(gram.encode("utf-8"), digest_size=4).digest(), "little") % dim
        vec[idx] += 1.0
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm > 0 else vec


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 0 or nb <= 0:
        return 0.0
    return dot / (na * nb)


@dataclass
class CacheEntry:
    namespace: str
    prompt: str
    embedding: List[float]
    response_text: str


class SemanticCache:
    """按 model+system_prompt 分桶存储的语义缓存，默认仅在相似度 > 0.98 时零 GPU 返回。"""

    def __init__(self, similarity_threshold: float = 0.98) -> None:
        self.similarity_threshold = similarity_threshold
        self._store: Dict[str, List[CacheEntry]] = {}
        self.hits: int = 0
        self.misses: int = 0

    @staticmethod
    def make_namespace(model: str, system_prompt: str = "") -> str:
        raw = f"{model}::{system_prompt}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]

    @staticmethod
    def should_bypass(prompt: str, temperature: float = 0.0) -> bool:
        """高温度创意采样或含实时时间/随机关键词时旁路缓存，防错误复用。"""
        if temperature > 0.3:
            return True
        volatile_markers = ("current time", "now", "today", "现在几点", "今天新闻", "random")
        low = prompt.lower()
        return any(m in low for m in volatile_markers)

    def lookup(
        self,
        prompt: str,
        model: str,
        system_prompt: str = "",
        temperature: float = 0.0,
    ) -> Optional[Tuple[str, float]]:
        if self.should_bypass(prompt, temperature=temperature):
            self.misses += 1
            return None

        ns = self.make_namespace(model, system_prompt)
        entries = self._store.get(ns, [])
        if not entries:
            self.misses += 1
            return None

        q_emb = simple_char_ngram_embedding(prompt)
        best_score = -1.0
        best_resp: Optional[str] = None
        for entry in entries:
            sim = cosine_similarity(q_emb, entry.embedding)
            if sim > best_score:
                best_score = sim
                best_resp = entry.response_text

        if best_resp is not None and best_score >= self.similarity_threshold:
            self.hits += 1
            return best_resp, round(best_score, 4)

        self.misses += 1
        return None

    def put(self, prompt: str, response_text: str, model: str, system_prompt: str = "") -> None:
        ns = self.make_namespace(model, system_prompt)
        emb = simple_char_ngram_embedding(prompt)
        self._store.setdefault(ns, []).append(CacheEntry(ns, prompt, emb, response_text))
