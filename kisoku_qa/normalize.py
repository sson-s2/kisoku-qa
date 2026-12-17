"""検索と引用照合で使う正規化。画面には原文をそのまま出し、比べる時だけこれを通す。"""

import re
import unicodedata

_SPACES = re.compile(r"\s+")


def normalize(text: str) -> str:
    """NFKC (全角数字・全角英字を半角へ) をかけ、空白と改行を全部取り除く。"""
    return _SPACES.sub("", unicodedata.normalize("NFKC", text))


def find_span(quote: str, text: str) -> list[int] | None:
    """正規化して見つけた引用の位置を、原文の文字の位置 [start, end) に戻す。"""
    norm_chars: list[str] = []
    origin: list[int] = []
    for i, ch in enumerate(text):
        for n in unicodedata.normalize("NFKC", ch):
            if not n.isspace():
                norm_chars.append(n)
                origin.append(i)
    q = normalize(quote)
    pos = "".join(norm_chars).find(q)
    if not q or pos < 0:
        return None
    return [origin[pos], origin[pos + len(q) - 1] + 1]
