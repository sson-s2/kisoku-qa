"""評価セットそのものの確かめ。正解の根拠 (note) と正解の語が、正解の条の原文に本当に在るか。

取り分けた問いも機械では確かめる (中身は表に出さない。直しの途中で人が読まないため)。
"""

import json
from collections import Counter

import pytest

from kisoku_qa.evaluate import SPLITS
from kisoku_qa.normalize import normalize
from kisoku_qa.retrieve import article_key


def load(split):
    with SPLITS[split].open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@pytest.fixture(scope="module")
def article_texts(chunks):
    out: dict[str, list[str]] = {}
    for c in chunks:
        out.setdefault(article_key(c.id), []).append(normalize(c.text))
    return out


@pytest.mark.parametrize("split", ["dev", "holdout"])
def test_gold_evidence_is_in_source(split, article_texts):
    bad = []
    for q in load(split):
        if q["type"] == "unanswerable":
            assert q["gold_articles"] == [] and q["must_include"] == []
            continue
        texts = [t for a in q["gold_articles"] for t in article_texts[a]]
        if not any(normalize(q["note"]) in t for t in texts):
            bad.append((q["id"], "note"))
        for m in q["must_include"]:
            if not any(normalize(m) in t for t in texts):
                bad.append((q["id"], m))
    assert bad == []


def test_set_size_and_mix():
    qs = load("dev") + load("holdout")
    types = Counter(q["type"] for q in qs)
    assert len(qs) >= 40 and types["unanswerable"] >= 10
    assert types["multi"] > 0 and types["paraphrase"] > 0
    assert len({q["id"] for q in qs}) == len(qs)  # dev と holdout で重ならない
