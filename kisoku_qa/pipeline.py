"""設定の名前から、検索と LLM の組み合わせを作る。評価と画面と CLI が同じ物を使う。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache

from .ingest import Chunk, load_chunks
from .llm import LLM, OllamaProvider
from .retrieve import BM25Retriever, DenseRetriever, HybridRetriever, Retriever


@dataclass(frozen=True)
class Settings:
    name: str
    retriever: str  # bm25 | dense | hybrid
    k: int  # LLM に渡す抜粋の数
    note: str


CONFIGS: dict[str, Settings] = {
    "v0": Settings("v0", "bm25", 5, "最初の形: 文字 bigram の BM25 で上位 5 件を渡す"),
}
DEFAULT_CONFIG = "v0"


@lru_cache(maxsize=1)
def chunks() -> list[Chunk]:
    return load_chunks()


def make_retriever(settings: Settings, embedder: OllamaProvider | None = None) -> Retriever:
    bm25 = BM25Retriever(chunks())
    if settings.retriever == "bm25":
        return bm25
    if embedder is None:
        raise ValueError("埋め込みを使う設定には embedder が要ります")
    dense = DenseRetriever(chunks(), embedder)
    return dense if settings.retriever == "dense" else HybridRetriever(bm25, dense)


def make(config: str = DEFAULT_CONFIG, llm: LLM | None = None) -> tuple[Settings, Retriever, LLM]:
    settings = CONFIGS[config]
    provider = llm or OllamaProvider()
    embedder = provider if isinstance(provider, OllamaProvider) else None
    return settings, make_retriever(settings, embedder), provider


def settings_dict(settings: Settings) -> dict[str, object]:
    return asdict(settings)
