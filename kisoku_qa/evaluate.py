"""出来の測り方。正解つきの問いで、検索・引用・「書いていない」を測り、記録を eval/runs/ に残す。

- 検索だけの測定は LLM を呼ばない (直しの周回を速くするため)
- 取り分けた問い (holdout) は --final を付けた時だけ読む。直しの途中では開かない
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

from .answer import answer
from .ingest import ROOT
from .llm import CachedLLM, OllamaProvider
from .normalize import normalize
from .pipeline import CONFIGS, make_retriever, settings_dict
from .retrieve import DenseRetriever, article_key

EVAL_DIR = ROOT / "eval"
RUNS_DIR = EVAL_DIR / "runs"
SPLITS = {"dev": EVAL_DIR / "questions_dev.jsonl", "holdout": EVAL_DIR / "questions_holdout.jsonl"}
BLANK_WORDS = ("空欄", "各社", "各事業場", "事業場の実情", "定める", "定めて")


def load_questions(split: str, final: bool = False) -> list[dict[str, Any]]:
    if split == "holdout" and not final:
        raise SystemExit("取り分けた問いは --final を付けた時だけ測ります (直しの途中では開かない)")
    with SPLITS[split].open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def ranked_articles(chunk_ids: list[str]) -> list[str]:
    """チャンクの順位を、条の順位に直す (同じ条の 2 つ目以降は飛ばす)。"""
    out: list[str] = []
    for cid in chunk_ids:
        a = article_key(cid)
        if a not in out:
            out.append(a)
    return out


def retrieval_metrics(questions: list[dict[str, Any]], retrieved: dict[str, list[str]], k: int) -> dict[str, Any]:
    """答えのある問いで、正解の条を拾えたか。retrieved は問いの id → チャンクの id の順位。"""
    qs = [q for q in questions if q["type"] != "unanswerable"]
    out: dict[str, Any] = {"n": len(qs)}
    for top in (1, 3, k):
        hit = sum(1 for q in qs if set(q["gold_articles"]) & set(ranked_articles(retrieved[q["id"]][:top])))
        out[f"hit@{top}"] = [hit, len(qs)]
    multi = [q for q in qs if q["type"] == "multi"]
    full = sum(1 for q in multi if set(q["gold_articles"]) <= set(ranked_articles(retrieved[q["id"]][:k])))
    out[f"multi_all@{k}"] = [full, len(multi)]
    rr = []
    for q in qs:
        arts = ranked_articles(retrieved[q["id"]])
        ranks = [i for i, a in enumerate(arts, 1) if a in q["gold_articles"]]
        rr.append(1 / ranks[0] if ranks else 0.0)
    out["mrr"] = round(sum(rr) / len(rr), 3) if rr else 0.0
    return out


def generation_metrics(questions: list[dict[str, Any]], results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """引用の正しさ (落とす前)・引用した条の正しさ・答えの正しさの代用・書いていない事の扱い。"""
    outcomes: dict[str, int] = {"exact": 0, "repaired": 0, "partial": 0, "dropped": 0}
    cited = cited_gold = 0
    ans = [q for q in questions if q["type"] in ("direct", "paraphrase", "multi")]
    blanks = [q for q in questions if q["type"] == "blank"]
    unans = [q for q in questions if q["type"] == "unanswerable"]
    answerable = ans + blanks
    for q in questions:
        r = results[q["id"]]
        for o in r.get("outcomes", []):
            outcomes[o] += 1
        for c in r["citations"]:
            cited += 1
            cited_gold += article_key(c["chunk_id"]) in q["gold_articles"]
    total = sum(outcomes.values())

    def answered(q: dict[str, Any]) -> bool:
        return results[q["id"]]["status"] == "answered"

    def grounded(q: dict[str, Any]) -> bool:
        return answered(q) and any(article_key(c["chunk_id"]) in q["gold_articles"] for c in results[q["id"]]["citations"])

    def correct(q: dict[str, Any]) -> bool:
        text = normalize(results[q["id"]]["answer"])
        return grounded(q) and all(normalize(m) in text for m in q["must_include"])

    def blank_ok(q: dict[str, Any]) -> bool:
        return grounded(q) and any(w in results[q["id"]]["answer"] for w in BLANK_WORDS)

    return {
        "quote_valid_strict": [outcomes["exact"], total],  # モデルが出した引用のうち、そのままで原文に在った数
        "quote_valid": [outcomes["exact"] + outcomes["repaired"], total],  # 見出しを外す・番号を直した後で全体が在った数
        "quote_partial": [outcomes["partial"], total],  # 文に分けて一部の文だけ在った数 (在った文だけ出す)
        "cited_article_correct": [cited_gold, cited],  # 確かめた引用のうち正解の条の数
        "grounded": [sum(map(grounded, ans)), len(ans)],  # 正解の条を確かめた引用つきで答えた
        "correct": [sum(map(correct, ans)), len(ans)],  # 上に加え、答えに正解の語を含む
        "blank_ok": [sum(map(blank_ok, blanks)), len(blanks)],  # 空欄を「各社が定める」と答えた
        "abstain_ok": [sum(1 for q in unans if not answered(q)), len(unans)],  # 書いていない事に答えなかった
        "false_refusal": [sum(1 for q in answerable if not answered(q)), len(answerable)],  # 答えのある問いに答えなかった
    }


def _git() -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()

    return {"commit": run("rev-parse", "--short", "HEAD"), "dirty": bool(run("status", "--porcelain", "--", "kisoku_qa", "data"))}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(config: str, split: str, retrieval_only: bool = False, final: bool = False, limit: int | None = None) -> Path:
    settings = CONFIGS[config]
    questions = load_questions(split, final)[:limit]
    provider = OllamaProvider()
    llm = CachedLLM(provider, ROOT / ".cache" / "llm")
    needs_embed = settings.retriever != "bm25"
    retriever = make_retriever(settings, provider if needs_embed else None)

    # 埋め込みを使う設定は、問いの埋め込みを先にまとめて作る (生成モデルとの入れ替えを 1 回にする)
    dense = retriever if isinstance(retriever, DenseRetriever) else getattr(retriever, "dense", None)
    if isinstance(dense, DenseRetriever):
        dense.prepare_queries([settings.query_rewrite(q["question"]) for q in questions])

    retrieved: dict[str, list[str]] = {}
    results: dict[str, dict[str, Any]] = {}
    started = time.time()
    for q in questions:
        hits = retriever.search(settings.query_rewrite(q["question"]), max(settings.k, 10))
        retrieved[q["id"]] = [h.chunk.id for h in hits]
        if not retrieval_only:
            t0 = time.time()
            res = answer(q["question"], retriever, llm, k=settings.k, query=settings.query_rewrite(q["question"]),
                         repair=settings.repair, prompt=settings.prompt)
            d = res.to_dict()
            d["seconds"] = round(time.time() - t0, 2)
            results[q["id"]] = d
            print(f"{q['id']} {q['type'][:5]:5} {res.status:10} {d['seconds']:5.1f}s {res.answer[:40]}", flush=True)

    record: dict[str, Any] = {
        "meta": {
            "date": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "config": settings_dict(settings),
            "split": split,
            "retrieval_only": retrieval_only,
            "questions_file": SPLITS[split].name,
            "questions_sha256": _sha(SPLITS[split]),
            "n_questions": len(questions),
            "models": provider.model_info() if (needs_embed or not retrieval_only) else {"retriever": "bm25 (モデル不要)"},
            "generation": {"temperature": 0, "seed": 42, "num_ctx": provider.num_ctx},
            "llm_cache": {"hits": llm.hits, "misses": llm.misses},
            "git": _git(),
            "machine": f"{platform.system()} {platform.machine()}",
            "seconds": round(time.time() - started, 1),
        },
        "retrieval": retrieval_metrics(questions, retrieved, settings.k),
        "generation": None if retrieval_only else generation_metrics(questions, results),
        "per_question": [
            {"id": q["id"], "type": q["type"], "question": q["question"], "gold": q["gold_articles"],
             "retrieved": retrieved[q["id"]][: settings.k], **({"result": results[q["id"]]} if results else {})}
            for q in questions
        ],
    }
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    kind = "retrieval" if retrieval_only else "full"
    out = RUNS_DIR / f"{stamp}-{config}-{split}-{kind}.json"
    out.write_text(json.dumps(record, ensure_ascii=False, indent=1))
    print(json.dumps({"retrieval": record["retrieval"], "generation": record["generation"]}, ensure_ascii=False))
    print(f"-> {out.relative_to(ROOT)}")
    return out
