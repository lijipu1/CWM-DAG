"""Minimal OpenAI-compatible chat client shared by the LLM hooks.

Works with a local vLLM / llama.cpp server.  ``extra_body`` is merged into the
request (for example ``{"chat_template_kwargs": {"enable_thinking": false}}``
for Qwen3).  Only a JSON object is ever accepted from the model.
"""

from __future__ import annotations

import json
import time
from typing import Any, Mapping
import urllib.parse
import urllib.request


def chat_json(
    *,
    endpoint: str,
    model: str,
    prompt: str,
    timeout_s: float,
    seed: int = 0,
    max_tokens: int = 300,
    extra_body: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "seed": seed,
        "max_tokens": max_tokens,
        **dict(extra_body or {}),
    }
    request = urllib.request.Request(
        str(endpoint),
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    # A local server must never be reached through the machine's HTTP proxy.
    host = urllib.parse.urlsplit(str(endpoint)).hostname
    opener = (
        urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if host in {"127.0.0.1", "localhost", "::1"}
        else urllib.request.build_opener()
    )
    started = time.monotonic()
    with opener.open(request, timeout=timeout_s) as response:
        payload = json.loads(response.read().decode("utf-8"))
    text = payload["choices"][0]["message"]["content"] or ""
    answer = parse_json_object(text)
    answer["model_latency_s"] = round(time.monotonic() - started, 3)
    answer["completion_tokens"] = (payload.get("usage") or {}).get("completion_tokens")
    answer["raw"] = text[:800]
    return answer


def parse_json_object(text: str) -> dict[str, Any]:
    # Qwen3 thinking output precedes the answer; only the final object counts.
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return {"error": "no JSON object", "raw": text[:200]}
    try:
        value = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        return {"error": f"invalid JSON: {exc}", "raw": text[:200]}
    return value if isinstance(value, dict) else {"error": "not an object"}


__all__ = ["chat_json", "parse_json_object"]
