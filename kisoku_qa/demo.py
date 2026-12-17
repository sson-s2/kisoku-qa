"""静的な見本 (web/demo.html) に載せる答えを、採点の記録から取り出して作る。LLM は走らせない。

出力の文は記録のまま (1 字も直さない)。画面のデータの形は server.to_view と同じ。
サーバーも鍵も無しで開ける形にする。
"""

from __future__ import annotations

import json

from .ingest import ROOT
from .pipeline import chunks
from .server import view_from_dict

OUT = ROOT / "web" / "demo-data.js"
RECORD = ROOT / "eval" / "runs" / "20261217-204638-v5-dev-full.json"

# (問いの id, 札)。札: ok = 答えられた例 / stop = 答えなかった例 / fail = 失敗の例。先頭の 1 問が最初に開く
PICKS = [
    ("q28", "ok"), ("q08", "ok"), ("q16", "ok"), ("q29", "ok"),
    ("q42", "stop"), ("q47", "stop"),
    ("q54", "fail"),
]


def build(record: dict, all_chunks) -> dict:
    by_id = {q["id"]: q for q in record["per_question"]}
    items = []
    for qid, group in PICKS:
        item = view_from_dict(dict(by_id[qid]["result"]), all_chunks)
        item["id"] = qid
        item["group"] = group
        items.append(item)
    meta = {
        "date": record["meta"]["date"][:10],  # 採点を走らせた日
        "config": record["meta"]["config"]["name"],
        "chat_model": record["meta"]["models"]["chat_model"],
        "record": RECORD.name,
        "note": "採点の記録から選んだ出力。文は直していない",
    }
    return {"meta": meta, "items": items}


def main() -> None:
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    data = build(record, chunks())
    # file:// で開いても読めるよう、JSON ではなく <script> で読む js にする (fetch は file:// で失敗する)
    OUT.write_text("window.KISOKU_DEMO = " + json.dumps(data, ensure_ascii=False, indent=1) + ";\n", encoding="utf-8")
    for it in data["items"]:
        print(f"{it['group']:5} {it['status']:10} {it['id']} {it['question']}")
    print(f"-> {OUT.relative_to(ROOT)}")
