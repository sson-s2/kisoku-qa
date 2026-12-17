"""画面の API。`kisoku-qa serve` で立てて http://127.0.0.1:8000 を開く。"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .answer import Answer, answer
from .ingest import ROOT, Chunk
from .normalize import find_span
from .pipeline import DEFAULT_CONFIG, chunks, make

WEB = ROOT / "web"
app = FastAPI(title="kisoku-qa")


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=300)


@lru_cache(maxsize=1)
def _pipeline():  # 初回の質問の時に作る (テストでは差し替える)
    return make(DEFAULT_CONFIG)


def to_view(result: Answer, all_chunks: list[Chunk]) -> dict[str, Any]:
    """画面に返す形。引用した条の全文と、引用の位置を付ける。"""
    by_id = {c.id: c for c in all_chunks}
    data = result.to_dict()
    data.pop("raw", None)
    sources: dict[str, Any] = {}
    for c in data["citations"]:
        chunk = by_id[c["chunk_id"]]
        c["span"] = find_span(c["quote"], chunk.text)
        sources[chunk.id] = {"label": chunk.label, "kind": chunk.kind, "chapter": chunk.chapter, "text": chunk.text}
    data["sources"] = sources
    data["retrieved"] = [{"id": cid, "label": by_id[cid].label} for cid in data["retrieved"]]
    return data


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"ok": True, "chunks": len(chunks())}


@app.post("/api/ask")
def ask(req: AskRequest) -> dict[str, Any]:
    settings, retriever, llm = _pipeline()
    try:
        result = answer(req.question.strip(), retriever, llm, k=settings.k, repair=settings.repair, prompt=settings.prompt)
    except Exception as e:  # ollama が止まっている時など
        raise HTTPException(status_code=503, detail=f"LLM に繋がりません: {type(e).__name__}") from e
    return to_view(result, chunks())


@app.get("/")
def index() -> FileResponse:
    return FileResponse(Path(WEB / "index.html"))


app.mount("/", StaticFiles(directory=WEB), name="web")
