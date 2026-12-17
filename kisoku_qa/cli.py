"""コマンドライン: `kisoku-qa ask "質問"` / `kisoku-qa ingest` / `kisoku-qa serve`。"""

from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="kisoku-qa", description="モデル就業規則に条番号と引用つきで答える")
    sub = parser.add_subparsers(dest="cmd", required=True)
    ask = sub.add_parser("ask", help="1 問だけ聞く")
    ask.add_argument("question")
    ask.add_argument("--config", default=None)
    ask.add_argument("--json", action="store_true", help="結果を JSON で出す")
    sub.add_parser("ingest", help="公式の Word を取り込んで data/chunks.jsonl を作り直す")
    ev = sub.add_parser("eval", help="正解つきの問いで測り、eval/runs/ に記録する")
    ev.add_argument("--config", default="v0")
    ev.add_argument("--split", default="dev", choices=["dev", "holdout"])
    ev.add_argument("--retrieval-only", action="store_true", help="検索だけ測る (LLM を呼ばない)")
    ev.add_argument("--final", action="store_true", help="取り分けた問いを測る時に付ける (最後に 1 回だけ)")
    ev.add_argument("--limit", type=int, default=None)
    demo = sub.add_parser("record-demo", help="静的な見本 web/demo-data.js を実際に走らせて作る")
    demo.add_argument("--config", default=None)
    sub.add_parser("report", help="eval/runs/ から eval/RESULTS.md を作る")
    serve = sub.add_parser("serve", help="画面を立てる (http://127.0.0.1:8000)")
    serve.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    if args.cmd == "ingest":
        from .ingest import main as ingest_main

        ingest_main()
    elif args.cmd == "eval":
        from .evaluate import run

        run(args.config, args.split, args.retrieval_only, args.final, args.limit)
    elif args.cmd == "record-demo":
        from .demo import main as demo_main
        from .pipeline import DEFAULT_CONFIG

        demo_main(args.config or DEFAULT_CONFIG)
    elif args.cmd == "report":
        from .report import main as report_main

        report_main()
    elif args.cmd == "serve":
        import uvicorn

        uvicorn.run("kisoku_qa.server:app", host="127.0.0.1", port=args.port)
    elif args.cmd == "ask":
        from .answer import answer
        from .pipeline import DEFAULT_CONFIG, make

        settings, retriever, llm = make(args.config or DEFAULT_CONFIG)
        result = answer(args.question, retriever, llm, k=settings.k, repair=settings.repair, prompt=settings.prompt)
        if args.json:
            json.dump(result.to_dict(), sys.stdout, ensure_ascii=False, indent=2)
            print()
            return
        print(f"[{result.status}] {result.answer}")
        for c in result.citations:
            print(f"  根拠 {c.label}: 「{c.quote}」")
        for c in result.dropped:
            print(f"  落とした引用 ({c.reason}) {c.label}: 「{c.quote}」")


if __name__ == "__main__":
    main()
