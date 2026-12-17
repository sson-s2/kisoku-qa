"""画面の見本 (web/demo-data.js) は、採点の記録の文をそのまま載せている。"""

import json

from kisoku_qa import demo

DATA = demo.OUT


def _load():
    text = DATA.read_text(encoding="utf-8")
    prefix = "window.KISOKU_DEMO = "
    assert text.startswith(prefix)
    return json.loads(text[len(prefix):].rstrip().rstrip(";"))


def _record():
    return json.loads(demo.RECORD.read_text(encoding="utf-8"))


def test_demo_sentences_match_record_exactly():
    rec = {q["id"]: q["result"] for q in _record()["per_question"]}
    data = _load()
    assert [(i["id"], i["group"]) for i in data["items"]] == demo.PICKS
    for item in data["items"]:
        r = rec[item["id"]]
        assert item["question"] == r["question"]
        assert item["answer"] == r["answer"]
        assert item["status"] == r["status"]
        assert [c["quote"] for c in item["citations"]] == [c["quote"] for c in r["citations"]]
        assert [c["quote"] for c in item["dropped"]] == [c["quote"] for c in r["dropped"]]


def test_demo_data_is_in_sync_with_generator(chunks):
    """web/demo-data.js は、今の記録と demo.py から作り直した物と同じ。"""
    assert _load() == json.loads(json.dumps(demo.build(_record(), chunks)))


def test_demo_meta_comes_from_record():
    rec = _record()
    meta = _load()["meta"]
    assert meta["date"] == rec["meta"]["date"][:10]
    assert meta["chat_model"] == rec["meta"]["models"]["chat_model"]


def test_failure_example_is_tagged_and_others_are_not():
    items = {i["id"]: i for i in _load()["items"]}
    assert items["q54"]["group"] == "fail"
    assert [i["id"] for i in items.values() if i["group"] == "fail"] == ["q54"]
    assert items["q42"]["status"] == "unverified" and items["q47"]["status"] == "not_found"
    app_js = (demo.ROOT / "web" / "app.js").read_text(encoding="utf-8")
    assert "失敗の例: 書いていない事に答えました。引用は原文どおりですが、答えの根拠になっていません" in app_js
    assert 'data.group === "fail"' in app_js


def test_demo_spans_point_at_quote_in_source():
    from kisoku_qa.normalize import normalize

    for item in _load()["items"]:
        for c in item["citations"]:
            src = item["sources"][c["chunk_id"]]["text"]
            assert c["span"] is not None
            assert normalize(src[c["span"][0]:c["span"][1]]) == normalize(c["quote"])


def test_ask_form_hidden_attribute_wins():
    css = (demo.ROOT / "web" / "style.css").read_text(encoding="utf-8")
    assert ".ask[hidden]" in css
