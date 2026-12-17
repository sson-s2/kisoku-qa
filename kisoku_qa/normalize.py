"""検索と引用照合で使う正規化。画面には原文をそのまま出し、比べる時だけこれを通す。"""

import re
import unicodedata

_SPACES = re.compile(r"\s+")


def normalize(text: str) -> str:
    """NFKC (全角数字・全角英字を半角へ) をかけ、空白と改行を全部取り除く。"""
    return _SPACES.sub("", unicodedata.normalize("NFKC", text))
