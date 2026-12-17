"""回答の流れと引用の確かめ。LLM は偽物を使う (ollama なしで通る)。"""

from kisoku_qa.answer import answer, verify_quote
from kisoku_qa.llm import FakeProvider
from kisoku_qa.normalize import normalize
from kisoku_qa.retrieve import BM25Retriever, article_key

QUOTE = "試用期間は、勤続年数に通算する。"


def test_normalize_fullwidth_and_spaces():
    assert normalize("第１４条　 ２ ") == "第14条2"


def test_verify_quote():
    src = "３　試用期間中に労働者として不適格と認めた者は、解雇することがある。ただし、入社後１４日を経過した者については"
    assert verify_quote("入社後14日を経過した者", src) == (True, "")  # 全角と半角の違いは許す
    assert verify_quote("入社後２週間を経過した者", src) == (False, "not_in_source")  # 言い換えは不可
    assert verify_quote("解雇", src) == (False, "too_short")


def test_bm25_finds_probation(chunks):
    hits = BM25Retriever(chunks).search("試用期間は何か月ですか", 3)
    assert "art-006" in [article_key(h.chunk.id) for h in hits]


def test_article_key():
    assert article_key("art-019-v2-r1") == "art-019"
    assert article_key("intro-3-1") == "intro"
    assert article_key("suppl-001") == "suppl-001"


def _retriever(chunks):
    return BM25Retriever(chunks)


def test_answered_with_verified_quote(chunks):
    r = _retriever(chunks)
    hits = r.search("試用期間は勤続年数に入りますか", 5)
    src = 1 + [h.chunk.id for h in hits].index("art-006-r1")
    llm = FakeProvider({"found": True, "answer": "通算します。", "citations": [{"source": src, "quote": QUOTE}]})
    res = answer("試用期間は勤続年数に入りますか", r, llm)
    assert res.status == "answered"
    assert res.citations[0].chunk_id == "art-006-r1"
    assert res.citations[0].label == "第6条（試用期間）"


def test_fabricated_quote_is_dropped(chunks):
    llm = FakeProvider({"found": True, "answer": "通算します。",
                        "citations": [{"source": 1, "quote": "試用期間は勤続年数に必ず含めるものとする。"}]})
    res = answer("試用期間は勤続年数に入りますか", _retriever(chunks), llm)
    assert res.status == "unverified"
    assert res.citations == []
    assert res.dropped[0].reason == "not_in_source"


def test_out_of_range_source_is_dropped(chunks):
    llm = FakeProvider({"found": True, "answer": "x", "citations": [{"source": 99, "quote": QUOTE}]})
    res = answer("試用期間", _retriever(chunks), llm)
    assert res.status == "unverified" and res.dropped[0].reason == "bad_source"


def test_not_found(chunks):
    res = answer("社員食堂のメニューは誰が決めますか", _retriever(chunks), FakeProvider())
    assert res.status == "not_found"
    assert "書いていません" in res.answer


def test_prompt_carries_numbered_excerpts(chunks):
    llm = FakeProvider()
    answer("試用期間", _retriever(chunks), llm, k=3)
    user = llm.calls[0][1]
    assert "[1] " in user and "[3] " in user and "[4] " not in user


def _hits_for(chunks, ids):
    from kisoku_qa.retrieve import Hit

    by = {c.id: c for c in chunks}
    return [Hit(by[i], 1.0) for i in ids]


def test_repair_strips_copied_label(chunks):
    from kisoku_qa.answer import assemble

    hits = _hits_for(chunks, ["art-006-r1", "art-053-r1"])
    raw = {"found": True, "answer": "通算します。",
           "citations": [{"source": 1, "quote": "第6条（試用期間）\n試用期間は、勤続年数に通算する。"}]}
    assert assemble("q", hits, raw, repair=False).status == "unverified"
    res = assemble("q", hits, raw, repair=True)
    assert res.status == "answered"
    assert res.citations[0].repaired == "label_stripped"
    assert res.citations[0].quote == "試用期間は、勤続年数に通算する。"


def test_repair_fixes_wrong_source_number(chunks):
    from kisoku_qa.answer import assemble

    hits = _hits_for(chunks, ["art-053-r1", "art-006-r1"])
    raw = {"found": True, "answer": "通算します。", "citations": [{"source": 1, "quote": "試用期間は、勤続年数に通算する。"}]}
    res = assemble("q", hits, raw, repair=True)
    assert res.citations[0].chunk_id == "art-006-r1" and res.citations[0].repaired == "source_fixed"


def test_repair_does_not_rescue_paraphrase(chunks):
    from kisoku_qa.answer import assemble

    hits = _hits_for(chunks, ["art-006-r1"])
    raw = {"found": True, "answer": "x", "citations": [{"source": 1, "quote": "試用期間は勤続年数に含める。"}]}
    assert assemble("q", hits, raw, repair=True).status == "unverified"


def test_cached_llm_reuses_reply(tmp_path):
    from kisoku_qa.llm import CachedLLM

    inner = FakeProvider({"found": False, "answer": "", "citations": []})
    llm = CachedLLM(inner, tmp_path)
    llm.chat_json("s", "u", {})
    llm.chat_json("s", "u", {})
    assert (llm.hits, llm.misses, len(inner.calls)) == (1, 1, 1)


def test_sentence_repair_keeps_only_real_sentences_and_flags_it(chunks):
    """q19 の形: 頭の文が問いの言い回しを混ぜた作文、続く文は原文どおり。在る文だけ出し、落とした事を記録する。"""
    from kisoku_qa.answer import assemble

    hits = _hits_for(chunks, ["art-006-r1"])
    quote = "最初のお試しの期間に不適格と認めた者は解雇することがある。ただし、入社後１４日を経過した者については、第５３条第２項に定める手続によって行う。"
    raw = {"found": True, "answer": "解雇されることがあります。", "citations": [{"source": 1, "quote": quote}]}
    assert assemble("q", hits, raw, repair=True).status == "unverified"
    res = assemble("q", hits, raw, repair="sentence")
    assert res.status == "answered"
    assert [c.quote for c in res.citations] == ["ただし、入社後１４日を経過した者については、第５３条第２項に定める手続によって行う。"]
    assert res.outcomes == ["partial"]
    assert any(d.reason == "partly_verified" for d in res.dropped)
