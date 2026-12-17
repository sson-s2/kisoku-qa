"""画面の API。LLM は偽物に差し替える。"""

from fastapi.testclient import TestClient

from kisoku_qa import server
from kisoku_qa.llm import FakeProvider
from kisoku_qa.pipeline import CONFIGS, chunks
from kisoku_qa.retrieve import BM25Retriever


import pytest


@pytest.fixture
def client_with(monkeypatch):
    def make(reply):
        llm = FakeProvider(reply)
        monkeypatch.setattr(server, "_pipeline", lambda: (CONFIGS["v0"], BM25Retriever(chunks()), llm))
        return TestClient(server.app)

    return make


def test_find_span_maps_back_to_original():
    text = "３　試用期間中に労働者として不適格と認めた者は、解雇することがある。ただし、入社後１４日を経過した者"
    span = server.find_span("入社後14日を経過", text)
    assert span is not None and text[span[0] : span[1]] == "入社後１４日を経過"
    assert server.find_span("書いていない文", text) is None


def test_ask_returns_sources_and_span(client_with):
    hits = BM25Retriever(chunks()).search("試用期間は勤続年数に入りますか", 5)
    src = 1 + [h.chunk.id for h in hits].index("art-006-r1")
    c = client_with({"found": True, "answer": "通算します。",
                     "citations": [{"source": src, "quote": "試用期間は、勤続年数に通算する。"}]})
    res = c.post("/api/ask", json={"question": "試用期間は勤続年数に入りますか"})
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "answered"
    cite = data["citations"][0]
    text = data["sources"]["art-006-r1"]["text"]
    assert text[cite["span"][0] : cite["span"][1]] == "試用期間は、勤続年数に通算する。"
    assert "raw" not in data


def test_ask_not_found_and_validation(client_with):
    c = client_with({"found": False, "answer": "", "citations": []})
    assert c.post("/api/ask", json={"question": "社員食堂のメニュー"}).json()["status"] == "not_found"
    assert c.post("/api/ask", json={"question": ""}).status_code == 422


def test_static_pages_served(client_with):
    c = client_with(None)
    assert "モデル就業規則 QA" in c.get("/").text
    assert c.get("/app.js").status_code == 200
