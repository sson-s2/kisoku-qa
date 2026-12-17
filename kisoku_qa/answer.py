"""質問 → 検索 → LLM の答え → 引用の確かめ。引用が原文に無ければ答えに出さない。"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

from .llm import LLM
from .normalize import find_span, normalize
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

# 直し 4 の指示文。v3 までの落ち方 (見出しの行まで写す・空欄に「各社が定める」と書き込む・
# 抜粋に無い数字を作る・答えの文が問いに答えていない) に 1 つずつ当てた
SYSTEM_PROMPT_V2 = """あなたは厚生労働省「モデル就業規則」の内容だけを根拠に答える係です。
渡される抜粋は「[番号] 出典: 見出し」の行と、その下の本文からなります。

答え方:
1. 抜粋の本文に、質問の答えが直接書かれているかを確かめる
2. 書かれていなければ found を false にし、answer と citations は空にする。抜粋に無い数字・割合・名前を自分で作らない
3. 書かれていれば found を true にし、answer に質問への答えを 1〜2 文で書く。抜粋にある数字や語をそのまま使う
4. citations には根拠の本文を 1〜3 か所入れる。source はその抜粋の番号

引用 (quote) の決まり:
- 本文の 1 文をそのまま写す。言い換え・要約・つなぎ合わせをしない
- 「[番号] 出典: …」の行は引用に入れない
- 本文の空欄 (「　　か月」のような空白) は、引用の中でも空白のまま写す

空欄の扱い: 質問の答えが規程例で空欄になっている時は、answer に「各社が定める (規程例では空欄)」と書く"""


def build_prompt(question: str, hits: list[Hit]) -> str:
    parts = [f"[{i}] {h.chunk.label}\n{h.chunk.text}" for i, h in enumerate(hits, 1)]
    return "抜粋:\n\n" + "\n\n".join(parts) + f"\n\n質問: {question}"


def build_prompt_v2(question: str, hits: list[Hit]) -> str:
    parts = [f"[{i}] 出典: {h.chunk.label}\n{h.chunk.text}" for i, h in enumerate(hits, 1)]
    return "抜粋:\n\n" + "\n\n".join(parts) + f"\n\n質問: {question}"


# 直し 5: v4 で良くなった「答えの文」の 1 行だけを、v3 の指示文に足す (ほかは v3 と同じ)
SYSTEM_PROMPT_V3 = SYSTEM_PROMPT.replace(
    "- 答える時は found を true にし、answer に日本語で短く答え、citations に根拠を入れる",
    "- 答える時は found を true にし、answer に質問への答えを 1〜2 文で書き (抜粋にある数字や語をそのまま使う)、"
    "citations に根拠を入れる",
)
assert SYSTEM_PROMPT_V3 != SYSTEM_PROMPT

PROMPTS: dict[str, tuple[str, Callable[[str, list[Hit]], str]]] = {
    "p1": (SYSTEM_PROMPT, build_prompt),
    "p2": (SYSTEM_PROMPT_V2, build_prompt_v2),
    "p3": (SYSTEM_PROMPT_V3, build_prompt),
}


@dataclass
class Citation:
    chunk_id: str
    label: str
    quote: str
    verified: bool
    reason: str = ""  # 落とした理由
    repaired: str = ""  # 付け直した中身 (label_stripped: 見出しの写し込みを外した / source_fixed: 抜粋の番号を直した)


@dataclass
class Answer:
    question: str
    status: str  # answered | not_found | unverified
    answer: str
    citations: list[Citation] = field(default_factory=list)  # 確かめた引用
    dropped: list[Citation] = field(default_factory=list)  # 原文に無かった引用
    retrieved: list[str] = field(default_factory=list)  # 検索で拾ったチャンクの id (順位順)
    outcomes: list[str] = field(default_factory=list)  # LLM が出した引用 1 件ごと: exact / repaired / partial / dropped
    raw: dict[str, Any] = field(default_factory=dict)  # LLM の返事そのまま

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)




def verify_quote(quote: str, source_text: str) -> tuple[bool, str]:
    """引用が原文に一字一句在るか。全角半角と空白の違いは無視する。"""
    q = normalize(quote)
    if len(q) < MIN_QUOTE_CHARS:
        return False, "too_short"
    if q not in normalize(source_text):
        return False, "not_in_source"
    return True, ""


def answer(question: str, retriever: Retriever, llm: LLM, k: int = 5, query: str | None = None,
           repair: bool | str = False, prompt: str = "p1") -> Answer:
    """query を渡すと、検索だけはそれで引く。repair は引用の付け直し (下の _repair)、prompt は指示文の版。"""
    hits = retriever.search(query or question, k)
    system, builder = PROMPTS[prompt]
    raw = llm.chat_json(system, builder(question, hits), SCHEMA)
    return assemble(question, hits, raw, repair)


def _repair(quote: str, src: int | None, hits: list[Hit], by_sentence: bool = False) -> list[tuple[Hit, str, str]]:
    """引用の付け直し。文そのものは一字一句のまま確かめる (言い換えは救わない)。

    1. 小さいモデルは抜粋の見出し (「第23条（年次有給休暇）の解説」) まで写すことがあるので、頭の見出しを外す
    2. 指した番号の抜粋に無くても、ほかの抜粋に一字一句在れば、そちらを引用元にする
    3. by_sentence のとき、引用全体が無くても「。」と改行で文に分け、原文に在る文だけを残す
    返り値は (引用元, 確かめた引用 (正規化済み), 付け直した中身) の並び。何も確かめられなければ空。
    """
    how = []
    nq = normalize(quote)
    for h in hits:
        nl = normalize(h.chunk.label)
        if nq.startswith(nl) and len(nq) > len(nl):
            nq = nq[len(nl):]
            how.append("label_stripped")
            break
    cited = hits[src - 1] if isinstance(src, int) and 1 <= src <= len(hits) else None
    order = ([cited] if cited else []) + [h for h in hits if h is not cited]

    def locate(piece: str) -> Hit | None:
        if len(piece) < MIN_QUOTE_CHARS:
            return None
        return next((h for h in order if piece in normalize(h.chunk.text)), None)

    h = locate(nq)
    if h is not None:
        return [(h, nq, "+".join(how + (["source_fixed"] if h is not cited else [])))]
    if not by_sentence:
        return []
    out = []
    body = quote
    if "label_stripped" in how:  # 見出しを外した残りを、原文の文字のまま分ける
        body = quote.split("\n", 1)[1] if "\n" in quote else quote
    for piece in re.split(r"(?<=。)|\n", body):
        np_ = normalize(piece)
        h = locate(np_)
        if h is not None:
            out.append((h, np_, "+".join(how + ["sentence"] + (["source_fixed"] if h is not cited else []))))
    return out


def assemble(question: str, hits: list[Hit], raw: dict[str, Any], repair: bool | str = False) -> Answer:
    """LLM の返事を確かめて、利用者に出す形にする。"""
    retrieved = [h.chunk.id for h in hits]
    if not raw.get("found"):
        return Answer(question, "not_found", NOT_FOUND_MESSAGE, retrieved=retrieved, raw=raw)

    kept: list[Citation] = []
    dropped: list[Citation] = []
    seen: set[tuple[str, str]] = set()
    outcomes: list[str] = []
    for c in raw.get("citations") or []:
        quote = str(c.get("quote", ""))
        src = c.get("source")
        valid_src = isinstance(src, int) and 1 <= src <= len(hits)
        if valid_src:
            chunk = hits[src - 1].chunk
            ok, reason = verify_quote(quote, chunk.text)
        else:
            chunk, ok, reason = None, False, "bad_source"
        candidates: list[tuple[Any, str, bool, str, str]] = [(chunk, quote, ok, reason, "")]
        outcome = "exact" if ok else "dropped"
        if not ok and repair:
            fixed = _repair(quote, src if isinstance(src, int) else None, hits, by_sentence=repair == "sentence")
            if fixed:
                candidates = [(h.chunk, q, True, "", how) for h, q, how in fixed]
                partial = any("sentence" in how for _, _, how in fixed)
                outcome = "partial" if partial else "repaired"
                if partial:  # 原文に無かった部分があった事を隠さない
                    dropped.append(Citation("", "", quote, False, "partly_verified"))
        outcomes.append(outcome)
        for chunk, quote, ok, reason, how in candidates:
            if chunk is None:
                dropped.append(Citation("", "", quote, False, reason))
                continue
            if ok:
                span = find_span(quote, chunk.text)
                if span:
                    quote = chunk.text[span[0] : span[1]]  # 画面と記録には原文の文字のまま出す
            key = (chunk.id, normalize(quote))
            if ok and key in seen:
                continue
            seen.add(key)
            (kept if ok else dropped).append(Citation(chunk.id, chunk.label, quote, ok, reason, how))

    if not kept:
        return Answer(question, "unverified", UNVERIFIED_MESSAGE, dropped=dropped, retrieved=retrieved, raw=raw,
                      outcomes=outcomes)
    return Answer(question, "answered", str(raw.get("answer", "")).strip(), citations=kept, dropped=dropped,
                  retrieved=retrieved, raw=raw, outcomes=outcomes)
