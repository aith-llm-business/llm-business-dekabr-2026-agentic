"""Поиск фрагментов алгоритмом BM25 (Okapi BM25).

score(q, d) = Σ_t IDF(t) · tf(t,d)·(k1+1) / (tf(t,d) + k1·(1 − b + b·|d|/avgdl))
IDF(t)      = ln(1 + (N − n_t + 0.5) / (n_t + 0.5))

Вариант IDF с «+1» под логарифмом не даёт отрицательных весов для частых
терминов (например, «PORTAL-2026» встречается почти везде).
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from .chunker import Chunk
from .text_processing import date_tokens, tokenize

DEFAULT_TOP_K = 5


@dataclass(frozen=True)
class ScoredChunk:
    chunk: Chunk
    score: float


class BM25Retriever:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        if not chunks:
            raise ValueError("Нет фрагментов для индексации")
        self.chunks = chunks
        self.k1 = k1
        self.b = b

        years = {int(token[:4]) for chunk in chunks
                 for token in date_tokens(chunk.search_text) if token[:4].isdigit()}
        self.default_year = next(iter(years)) if len(years) == 1 else None

        self._tf: list[Counter[str]] = []
        self._len: list[int] = []
        df: Counter[str] = Counter()
        for chunk in chunks:
            tokens = tokenize(chunk.search_text, self.default_year)
            tf = Counter(tokens)
            self._tf.append(tf)
            self._len.append(len(tokens))
            df.update(tf.keys())

        self.n_docs = len(chunks)
        self.avgdl = sum(self._len) / self.n_docs
        self.idf = {
            term: math.log(1 + (self.n_docs - n + 0.5) / (n + 0.5)) for term, n in df.items()
        }

    def score(self, query_tokens: list[str], index: int) -> float:
        tf = self._tf[index]
        norm = self.k1 * (1 - self.b + self.b * self._len[index] / self.avgdl)
        total = 0.0
        for term in query_tokens:
            freq = tf.get(term)
            if not freq:
                continue
            total += self.idf[term] * freq * (self.k1 + 1) / (freq + norm)
        return total

    def search(self, query: str, top_k: int = DEFAULT_TOP_K) -> list[ScoredChunk]:
        """До ``top_k`` фрагментов с ненулевой оценкой, по убыванию релевантности.

        Повторы терминов в запросе учитываются один раз.
        При равных оценках порядок определяется ID фрагмента (детерминизм).
        """
        if top_k <= 0:
            return []
        query_tokens = list(dict.fromkeys(tokenize(query, self.default_year)))
        if not query_tokens:
            return []
        scored = [
            ScoredChunk(chunk=self.chunks[i], score=s)
            for i in range(self.n_docs)
            if (s := self.score(query_tokens, i)) > 0
        ]
        scored.sort(key=lambda sc: (-sc.score, sc.chunk.chunk_id))
        return scored[:top_k]
