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
    repair: bool | str = False  # True: 見出しの写し込みを外し番号違いを付け直す / "sentence": さらに文ごとに確かめる
    query_prefix: str = ""  # 埋め込みで問いの前に付ける指示 (qwen3-embedding の推奨の形)
    prompt: str = "p1"  # 指示文の版 (answer.PROMPTS)

    def query_rewrite(self, question: str) -> str:
        """検索に使う文字。今は問いをそのまま使う。"""
        return question


QWEN3_EMBED_INSTRUCT = "Instruct: Given a question about work rules, retrieve passages that answer the question\nQuery: "

CONFIGS: dict[str, Settings] = {
    "v0": Settings("v0", "bm25", 5, "最初の形: 文字 bigram の BM25 で上位 5 件を渡す"),
    "v1": Settings("v1", "dense", 5, "直し 1: 検索を埋め込み (問いに指示文) に替える", query_prefix=QWEN3_EMBED_INSTRUCT),
    "v2": Settings("v2", "dense", 5, "直し 2: v1 + 引用の付け直し (見出しの写し込みを外す・抜粋の番号を直す)",
                   repair=True, query_prefix=QWEN3_EMBED_INSTRUCT),
    "v3": Settings("v3", "dense", 5, "直し 3: v2 + 引用を文に分けて確かめ、原文に在る文だけ出す",
                   repair="sentence", query_prefix=QWEN3_EMBED_INSTRUCT),
    "v4": Settings("v4", "dense", 5, "直し 4: v3 + 指示文の直し (出典の行を分ける・空欄は空白のまま写す・無い数字を作らない)",
                   repair="sentence", query_prefix=QWEN3_EMBED_INSTRUCT, prompt="p2"),
    "v5": Settings("v5", "dense", 5, "直し 5: v3 + 指示文に「答えは抜粋の数字や語をそのまま使って 1〜2 文」の 1 行だけ足す",
                   repair="sentence", query_prefix=QWEN3_EMBED_INSTRUCT, prompt="p3"),
    # 検索だけの実験 (生成はしない)
    "r-dense": Settings("r-dense", "dense", 5, "検索の実験: 埋め込みだけ (指示なし)"),
    "r-dense-inst": Settings("r-dense-inst", "dense", 5, "検索の実験: 埋め込みだけ (問いに指示文を付ける)", query_prefix=QWEN3_EMBED_INSTRUCT),
    "r-hybrid": Settings("r-hybrid", "hybrid", 5, "検索の実験: BM25 と埋め込み (指示なし) を RRF で混ぜる"),
    "r-hybrid-inst": Settings("r-hybrid-inst", "hybrid", 5, "検索の実験: BM25 と埋め込み (指示つき) を RRF で混ぜる", query_prefix=QWEN3_EMBED_INSTRUCT),
}
DEFAULT_CONFIG = "v5"  # 開発用の問いで「正しく答えた」が一番高かった設定


@lru_cache(maxsize=1)
def chunks() -> list[Chunk]:
    return load_chunks()


def make_retriever(settings: Settings, embedder: OllamaProvider | None = None) -> Retriever:
    bm25 = BM25Retriever(chunks())
    if settings.retriever == "bm25":
        return bm25
    if embedder is None:
        raise ValueError("埋め込みを使う設定には embedder が要ります")
    dense = DenseRetriever(chunks(), embedder, query_prefix=settings.query_prefix)
    return dense if settings.retriever == "dense" else HybridRetriever(bm25, dense)


def make(config: str = DEFAULT_CONFIG, llm: LLM | None = None) -> tuple[Settings, Retriever, LLM]:
    settings = CONFIGS[config]
    provider = llm or OllamaProvider()
    embedder = provider if isinstance(provider, OllamaProvider) else None
    return settings, make_retriever(settings, embedder), provider


def settings_dict(settings: Settings) -> dict[str, object]:
    return asdict(settings)
