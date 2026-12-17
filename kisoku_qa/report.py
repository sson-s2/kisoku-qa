"""eval/runs/*.json から eval/RESULTS.md の表を作る。数字は手で書かず、記録から写すだけ。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .evaluate import EVAL_DIR, RUNS_DIR

OUT = EVAL_DIR / "RESULTS.md"
README = EVAL_DIR.parent / "README.md"
START, END = "<!-- results:start -->", "<!-- results:end -->"


def _f(pair: list[int] | None) -> str:
    if not pair:
        return "-"
    n, d = pair
    return f"{n}/{d} ({n / d:.0%})" if d else "-"


def load_runs() -> list[tuple[Path, dict[str, Any]]]:
    runs = []
    for p in sorted(RUNS_DIR.glob("*.json")):
        runs.append((p, json.loads(p.read_text())))
    return runs


def latest(runs: list[tuple[Path, dict[str, Any]]]) -> list[tuple[Path, dict[str, Any]]]:
    """同じ (設定, 問いの組, 種類) は最後の 1 回だけ表に出す (前の回のファイルも runs/ に残っている)。"""
    keep: dict[tuple[str, str, bool], tuple[Path, dict[str, Any]]] = {}
    for p, r in runs:
        m = r["meta"]
        keep[(m["config"]["name"], m["split"], m["retrieval_only"])] = (p, r)
    return sorted(keep.values(), key=lambda x: (x[1]["meta"]["split"] != "dev", x[1]["meta"]["config"]["name"]))


def render(runs: list[tuple[Path, dict[str, Any]]]) -> str:
    rows = latest(runs)
    k = lambda r: r["meta"]["config"]["k"]  # noqa: E731
    lines = [
        "# 測った結果",
        "",
        "このファイルは `uv run kisoku-qa report` が `eval/runs/` の記録から作る。手で数字を書かない。",
        "各行の記録ファイルに、日時・モデルの名前と digest・設定・問いのファイルの sha256・git の commit が入っている。",
        "",
        "## 検索 (LLM なし、答えのある問いだけ)",
        "",
        "| 設定 | 問いの組 | 正解の条が 1 位 | 3 位以内 | k 位以内 | 複数の条を全部 (k 位以内) | MRR | 内容 | 記録 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for p, r in rows:
        m, ret = r["meta"], r["retrieval"]
        kk = k(r)
        lines.append(
            f"| {m['config']['name']} | {m['split']} | {_f(ret['hit@1'])} | {_f(ret['hit@3'])} | "
            f"{_f(ret.get(f'hit@{kk}'))} (k={kk}) | {_f(ret.get(f'multi_all@{kk}'))} | {ret['mrr']} | "
            f"{m['config']['note']} | [{p.name}](runs/{p.name}) |"
        )
    lines += [
        "",
        "## 答え (生成まで)",
        "",
        "- 引用が原文に在った: モデルが出した引用のうち、引用元の抜粋に一字一句在った数 (落とす前に数える)",
        "- 引用した条が正解: 確かめて残した引用のうち、正解の条のものの数",
        "- 根拠つきで答えた: 答えのある問いで、正解の条の引用を確かめて答えた数",
        "- 正しく答えた: 上に加え、答えの文に正解の語 (must_include) を含む数",
        "- 書いていない事に答えなかった: 答えの無い問いで「書いていません」か「確かめられない」を返した数",
        "- 答えのある問いに答えなかった: 低いほど良い。全部「書いていません」と返せば上の数字は満点になるので、必ず並べて見る",
        "",
        "| 設定 | 問いの組 | 引用が原文に在った | 引用した条が正解 | 根拠つきで答えた | 正しく答えた | 空欄を空欄と答えた | 書いていない事に答えなかった | 答えのある問いに答えなかった | 1 問の秒数 (中央値) | 記録 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for p, r in rows:
        g = r.get("generation")
        if not g:
            continue
        m = r["meta"]
        secs = sorted(q["result"]["seconds"] for q in r["per_question"] if "result" in q)
        med = secs[len(secs) // 2] if secs else 0
        lines.append(
            f"| {m['config']['name']} | {m['split']} | {_f(g['quote_valid'])} | {_f(g['cited_article_correct'])} | "
            f"{_f(g['grounded'])} | {_f(g['correct'])} | {_f(g['blank_ok'])} | {_f(g['abstain_ok'])} | "
            f"{_f(g['false_refusal'])} | {med} | [{p.name}](runs/{p.name}) |"
        )
    models = {json.dumps(r["meta"]["models"], ensure_ascii=False, sort_keys=True) for _, r in rows if "chat_model" in r["meta"]["models"]}
    lines += ["", "## 使ったモデル", ""] + [f"- `{m}`" for m in sorted(models)] + [""]
    return "\n".join(lines)


def summary(runs: list[tuple[Path, dict[str, Any]]]) -> str:
    """README に載せる短い表 (生成まで測った回だけ)。"""
    lines = [
        "| 設定 | 問いの組 | 直した事 | 正解の条を 3 位以内に拾えた | 根拠つきで答えた | 正しく答えた | 引用がそのまま原文に在った | 書いていない事に答えなかった | 答えのある問いに答えなかった (低いほど良い) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in latest(runs):
        g = r.get("generation")
        if not g:
            continue
        m = r["meta"]
        split = "**取り分け (最後に 1 回)**" if m["split"] == "holdout" else "開発用"
        lines.append(
            f"| {m['config']['name']} | {split} | {m['config']['note']} | {_f(r['retrieval']['hit@3'])} | {_f(g['grounded'])} | "
            f"{_f(g['correct'])} | {_f(g['quote_valid_strict'])} | {_f(g['abstain_ok'])} | {_f(g['false_refusal'])} |"
        )
    return "\n".join(lines)


def main() -> None:
    runs = load_runs()
    OUT.write_text(render(runs), encoding="utf-8")
    print(f"-> {OUT}")
    if README.exists():
        text = README.read_text(encoding="utf-8")
        if START in text and END in text:
            head, rest = text.split(START, 1)
            _, tail = rest.split(END, 1)
            README.write_text(f"{head}{START}\n{summary(runs)}\n{END}{tail}", encoding="utf-8")
            print(f"-> {README} (表を差し替え)")
