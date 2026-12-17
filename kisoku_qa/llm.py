"""LLM の差し替え口。既定は手元の ollama。Claude の API は口だけ作ってある (鍵が要る)。"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Protocol

import httpx

OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
DEFAULT_CHAT_MODEL = os.environ.get("KISOKU_CHAT_MODEL", "qwen2.5:3b")
DEFAULT_EMBED_MODEL = os.environ.get("KISOKU_EMBED_MODEL", "qwen3-embedding:0.6b")
SEED = 42


class LLM(Protocol):
    chat_model: str

    def chat_json(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        """system と user を渡し、schema に沿った JSON (dict) を返す。"""
        ...


class OllamaProvider:
    """ollama の HTTP API。temperature 0・seed 固定で、同じ入力には同じ答えを返させる。"""

    def __init__(self, chat_model: str = DEFAULT_CHAT_MODEL, embed_model: str = DEFAULT_EMBED_MODEL,
                 url: str = OLLAMA_URL, num_ctx: int = 8192, timeout: float = 300) -> None:
        self.chat_model, self.embed_model, self.url, self.num_ctx = chat_model, embed_model, url, num_ctx
        self.client = httpx.Client(timeout=timeout)

    def chat_json(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        resp = self.client.post(f"{self.url}/api/chat", json={
            "model": self.chat_model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "format": schema,  # ollama の structured outputs: JSON schema に沿った出力に絞る
            "stream": False,
            "options": {"temperature": 0, "seed": SEED, "num_ctx": self.num_ctx},
        })
        resp.raise_for_status()
        return _parse_json(resp.json()["message"]["content"])

    def embed(self, texts: list[str]) -> list[list[float]]:
        resp = self.client.post(f"{self.url}/api/embed", json={"model": self.embed_model, "input": texts})
        resp.raise_for_status()
        return resp.json()["embeddings"]

    def model_info(self) -> dict[str, str]:
        """評価の記録に残すため、使ったモデルの digest を引く。"""
        tags = self.client.get(f"{self.url}/api/tags").json().get("models", [])
        digests = {m["name"]: m.get("digest", "") for m in tags}
        version = self.client.get(f"{self.url}/api/version").json().get("version", "")
        return {"ollama_version": version, "chat_model": self.chat_model, "chat_digest": digests.get(self.chat_model, ""),
                "embed_model": self.embed_model, "embed_digest": digests.get(self.embed_model, "")}


class AnthropicProvider:
    """Claude (Messages API) への差し替え口。ANTHROPIC_API_KEY が要る。この repo の数字はこれでは測っていない。"""

    def __init__(self, chat_model: str = "claude-haiku-5-5", api_key: str | None = None, timeout: float = 120) -> None:
        self.chat_model = chat_model
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self.client = httpx.Client(timeout=timeout)

    def chat_json(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        if not self.api_key:
            raise RuntimeError("ANTHROPIC_API_KEY が設定されていません")
        prompt = f"{user}\n\n次の JSON schema に沿った JSON だけを返してください:\n{json.dumps(schema, ensure_ascii=False)}"
        resp = self.client.post("https://api.anthropic.com/v1/messages", headers={
            "x-api-key": self.api_key, "anthropic-version": "2023-06-01", "content-type": "application/json",
        }, json={"model": self.chat_model, "max_tokens": 1024, "temperature": 0, "system": system,
                 "messages": [{"role": "user", "content": prompt}]})
        resp.raise_for_status()
        text = "".join(b.get("text", "") for b in resp.json()["content"] if b.get("type") == "text")
        return _parse_json(text)


class CachedLLM:
    """同じ (モデル・指示・入力・schema) の返事をファイルに取っておく。

    temperature 0・seed 固定なので、同じ入力なら返事も同じ。評価で、生成の後ろ (引用の確かめ) だけを
    変えた設定を測る時に、LLM を呼び直さずに済む。何件をキャッシュから返したかは hits で数える。
    """

    def __init__(self, inner: LLM, cache_dir: Path) -> None:
        self.inner, self.cache_dir = inner, cache_dir
        self.chat_model = inner.chat_model
        self.hits = self.misses = 0

    def chat_json(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        key = hashlib.sha256(json.dumps([self.chat_model, system, user, schema], ensure_ascii=False).encode()).hexdigest()
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            self.hits += 1
            return json.loads(path.read_text())
        self.misses += 1
        out = self.inner.chat_json(system, user, schema)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, ensure_ascii=False))
        return out


class FakeProvider:
    """テスト用。決めた返事を返し、受け取った入力を記録する。"""

    chat_model = "fake"
    embed_model = "fake-embed"

    def __init__(self, reply: dict[str, Any] | None = None) -> None:
        self.reply = reply or {"found": False, "answer": "", "citations": []}
        self.calls: list[tuple[str, str]] = []

    def chat_json(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((system, user))
        return self.reply

    def embed(self, texts: list[str]) -> list[list[float]]:
        # 文字の出現で作る素朴なベクトル (テストで埋め込みの経路を通すためだけ)
        return [[float(t.count(ch)) for ch in "休暇賃金解雇試用時間"] for t in texts]


def _parse_json(text: str) -> dict[str, Any]:
    """前後に余計な文字が付いても、最初の { から最後の } までを JSON として読む。"""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError(f"JSON が返りませんでした: {text[:200]}")
    return json.loads(text[start : end + 1])
