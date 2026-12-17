.PHONY: setup test ingest models serve eval report demo

setup:          ## 依存を入れる (Python 3.12 を uv が用意する)
	uv sync

test: setup     ## テスト (ollama なしで通る)
	uv run pytest -q

ingest:         ## 公式の Word を落として data/chunks.jsonl を作り直す (sha256 を照合)
	uv run kisoku-qa ingest

models:         ## 手元の LLM を落とす (計 約2.6GB)
	ollama pull qwen2.5:3b
	ollama pull qwen3-embedding:0.6b

serve:          ## 画面を立てる http://127.0.0.1:8000 (ollama serve が要る)
	uv run kisoku-qa serve

eval:           ## 開発用の問いで既定の設定 (v5) を測る (ollama serve が要る)
	uv run kisoku-qa eval --config v5

report:         ## eval/runs/ から eval/RESULTS.md と README の表を作る
	uv run kisoku-qa report

demo:           ## 採点の記録から選んだ 7 問で画面の見本 web/demo-data.js を作り直す (LLM は走らせない)
	uv run kisoku-qa record-demo
