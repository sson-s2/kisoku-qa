"""静的な見本 (web/demo.html) に載せる答えを、実際に走らせて記録する。サーバーも鍵も無しで開ける形にする。"""

from __future__ import annotations

import datetime as dt
import json

from .answer import answer
from .ingest import ROOT
from .pipeline import DEFAULT_CONFIG, chunks, make
from .server import to_view

OUT = ROOT / "web" / "demo-data.js"

QUESTIONS = [
    "試用期間中に解雇されることはありますか",
    "年次有給休暇は入社後いつ、何日もらえますか",
    "副業をするとき会社に何をする必要がありますか",
    "結婚したときに特別な休みはもらえますか",
    "試用期間は何か月ですか",
    "社員食堂のメニューは誰が決めますか",
    "在宅勤務の手当はいくらですか",
]


def main(config: str = DEFAULT_CONFIG) -> None:
    settings, retriever, llm = make(config)
    items = []
    for q in QUESTIONS:
        res = answer(q, retriever, llm, k=settings.k, repair=settings.repair, prompt=settings.prompt)
        items.append(to_view(res, chunks()))
        print(f"{res.status:10} {q}", flush=True)
    meta = {"date": dt.date.today().isoformat(), "config": settings.name, "chat_model": llm.chat_model,
            "note": "kisoku-qa record-demo で記録した実際の出力"}
    # file:// で開いても読めるよう、JSON ではなく <script> で読む js にする (fetch は file:// で失敗する)
    OUT.write_text("window.KISOKU_DEMO = " + json.dumps({"meta": meta, "items": items}, ensure_ascii=False, indent=1) + ";\n",
                   encoding="utf-8")
    print(f"-> {OUT.relative_to(ROOT)}")
