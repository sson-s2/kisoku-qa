"""質問 → 検索 → LLM の答え → 引用の確かめ。引用が原文に無ければ答えに出さない。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .llm import LLM
from .normalize import normalize
from .retrieve import Hit, Retriever

MIN_QUOTE_CHARS = 6  # 正規化した後でこれより短い引用は根拠として認めない (「解雇」だけ、などを防ぐ)

NOT_FOUND_MESSAGE = "モデル就業規則には、この質問に答える記載が見つかりませんでした（書いていません）。"
UNVERIFIED_MESSAGE = "答えの根拠にした原文を確かめられなかったため、答えを出しません。"

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "found": {"type": "boolean"},
        "answer": {"type": "string"},
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"source": {"type": "integer"}, "quote": {"type": "string"}},
                "required": ["source", "quote"],
            },
        },
    },
    "required": ["found", "answer", "citations"],
}

SYSTEM_PROMPT = """あなたは厚生労働省「モデル就業規則」の内容だけを根拠に答える係です。
- 渡された [番号] の抜粋だけを使い、自分の知識で補わない
- 抜粋に答えが書かれていなければ found を false にし、answer は空、citations は空にする
- 答える時は found を true にし、answer に日本語で短く答え、citations に根拠を入れる
- citations の quote は、抜粋の文をそのまま写す (言い換え・要約・省略をしない)。source はその抜粋の番号
- 規程例の空欄 (「　　か月」のような空白) は、各社が決める所なので数字を作らず「各社が定める (規程例では空欄)」と答える"""


@dataclass
class Citation:
    chunk_id: str
    label: str
    quote: str
    verified: bool
    reason: str = ""  # 落とした理由


@dataclass
class Answer:
    question: str
    status: str  # answered | not_found | unverified
    answer: str
    citations: list[Citation] = field(default_factory=list)  # 確かめた引用
    dropped: list[Citation] = field(default_factory=list)  # 原文に無かった引用
    retrieved: list[str] = field(default_factory=list)  # 検索で拾ったチャンクの id (順位順)
    raw: dict[str, Any] = field(default_factory=dict)  # LLM の返事そのまま

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_prompt(question: str, hits: list[Hit]) -> str:
    parts = [f"[{i}] {h.chunk.label}\n{h.chunk.text}" for i, h in enumerate(hits, 1)]
    return "抜粋:\n\n" + "\n\n".join(parts) + f"\n\n質問: {question}"


def verify_quote(quote: str, source_text: str) -> tuple[bool, str]:
    """引用が原文に一字一句在るか。全角半角と空白の違いは無視する。"""
    q = normalize(quote)
    if len(q) < MIN_QUOTE_CHARS:
        return False, "too_short"
    if q not in normalize(source_text):
        return False, "not_in_source"
    return True, ""


def answer(question: str, retriever: Retriever, llm: LLM, k: int = 5) -> Answer:
    hits = retriever.search(question, k)
    raw = llm.chat_json(SYSTEM_PROMPT, build_prompt(question, hits), SCHEMA)
    return assemble(question, hits, raw)


def assemble(question: str, hits: list[Hit], raw: dict[str, Any]) -> Answer:
    """LLM の返事を確かめて、利用者に出す形にする。"""
    retrieved = [h.chunk.id for h in hits]
    if not raw.get("found"):
        return Answer(question, "not_found", NOT_FOUND_MESSAGE, retrieved=retrieved, raw=raw)

    kept: list[Citation] = []
    dropped: list[Citation] = []
    seen: set[tuple[str, str]] = set()
    for c in raw.get("citations") or []:
        quote = str(c.get("quote", ""))
        src = c.get("source")
        if not isinstance(src, int) or not 1 <= src <= len(hits):
            dropped.append(Citation("", "", quote, False, "bad_source"))
            continue
        chunk = hits[src - 1].chunk
        ok, reason = verify_quote(quote, chunk.text)
        cite = Citation(chunk.id, chunk.label, quote, ok, reason)
        key = (chunk.id, normalize(quote))
        if ok and key in seen:
            continue
        seen.add(key)
        (kept if ok else dropped).append(cite)

    if not kept:
        return Answer(question, "unverified", UNVERIFIED_MESSAGE, dropped=dropped, retrieved=retrieved, raw=raw)
    return Answer(question, "answered", str(raw.get("answer", "")).strip(), kept, dropped, retrieved, raw)
