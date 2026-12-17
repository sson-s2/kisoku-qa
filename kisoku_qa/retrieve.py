"""検索。文字 bigram の BM25 (モデル不要) と、埋め込みの近さ、その 2 つを混ぜる RRF。"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .ingest import ROOT, Chunk
from .normalize import normalize

CACHE_DIR = ROOT / ".cache" / "embeddings"


@dataclass
class Hit:
    chunk: Chunk
    score: float


class Retriever(Protocol):
    def search(self, query: str, k: int) -> list[Hit]: ...


class Embedder(Protocol):
    embed_model: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


def index_text(chunk: Chunk) -> str:
    """検索の対象にする文字。見出し (label) も入れる (「試用期間」の語が本文に無くても拾えるように)。"""
    return f"{chunk.label}\n{chunk.text}"


def bigrams(text: str) -> list[str]:
    s = normalize(text)
    return [s[i : i + 2] for i in range(len(s) - 1)] or ([s] if s else [])


class BM25Retriever:
    """日本語は単語の切れ目が無いので、形態素解析を入れずに文字 2-gram で引く。"""

    def __init__(self, chunks: list[Chunk], k1: float = 1.2, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.docs = [Counter(bigrams(index_text(c))) for c in chunks]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.lengths) / len(self.lengths)
        df: Counter[str] = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        q = Counter(bigrams(query))
        out = []
        for d, length in zip(self.docs, self.lengths):
            s = 0.0
            for t in q:
                tf = d.get(t)
                if tf:
                    s += self.idf[t] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * length / self.avg))
            out.append(s)
        return out

    def search(self, query: str, k: int) -> list[Hit]:
        return _top(self.chunks, self.scores(query), k)


class DenseRetriever:
    """埋め込みの cos 類似度。文書側の埋め込みは .cache/ に保存して使い回す。"""

    def __init__(self, chunks: list[Chunk], embedder: Embedder, query_prefix: str = "") -> None:
        self.chunks = chunks
        self.embedder = embedder
        self.query_prefix = query_prefix
        self.vectors = self._load_or_build()
        self._query_cache: dict[str, list[float]] = {}

    def _load_or_build(self) -> list[list[float]]:
        texts = [index_text(c) for c in self.chunks]
        key = hashlib.sha256(("\x00".join(texts) + self.embedder.embed_model).encode()).hexdigest()[:16]
        path = CACHE_DIR / f"{self.embedder.embed_model.replace(':', '_')}-{key}.json"
        if path.exists():
            return json.loads(path.read_text())
        vectors: list[list[float]] = []
        for i in range(0, len(texts), 16):
            vectors.extend(self.embedder.embed(texts[i : i + 16]))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(vectors))
        return vectors

    def prepare_queries(self, queries: list[str]) -> None:
        """評価の時に問いの埋め込みを先にまとめて作る (生成モデルとの入れ替えを減らす)。"""
        todo = [q for q in queries if q not in self._query_cache]
        for i in range(0, len(todo), 16):
            batch = todo[i : i + 16]
            for q, v in zip(batch, self.embedder.embed([self.query_prefix + q for q in batch])):
                self._query_cache[q] = v

    def scores(self, query: str) -> list[float]:
        if query not in self._query_cache:
            self.prepare_queries([query])
        qv = self._query_cache[query]
        return [_cos(qv, v) for v in self.vectors]

    def search(self, query: str, k: int) -> list[Hit]:
        return _top(self.chunks, self.scores(query), k)


class HybridRetriever:
    """BM25 と埋め込みの順位を Reciprocal Rank Fusion で混ぜる (点数の尺度が違っても混ぜられる)。"""

    def __init__(self, bm25: BM25Retriever, dense: DenseRetriever, rrf_k: int = 60) -> None:
        self.bm25, self.dense, self.rrf_k = bm25, dense, rrf_k
        self.chunks = bm25.chunks

    def search(self, query: str, k: int) -> list[Hit]:
        fused = [0.0] * len(self.chunks)
        for scores in (self.bm25.scores(query), self.dense.scores(query)):
            order = sorted(range(len(scores)), key=lambda i: -scores[i])
            for rank, i in enumerate(order):
                fused[i] += 1 / (self.rrf_k + rank + 1)
        return _top(self.chunks, fused, k)


def _top(chunks: list[Chunk], scores: list[float], k: int) -> list[Hit]:
    order = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
    return [Hit(chunks[i], scores[i]) for i in order]


def _cos(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def article_key(chunk_id: str) -> str:
    """チャンクの id から条の id を取る: art-019-v2-r1 → art-019、intro-1-2 → intro。"""
    if chunk_id.startswith("art-"):
        return chunk_id[:7]
    if chunk_id.startswith("intro"):
        return "intro"
    if chunk_id.startswith("suppl"):
        return "suppl-001"
    return chunk_id
