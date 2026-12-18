"""Shared helpers for calling Ollama's native API with a consistent context window.

Ollama reloads a model whenever a request asks for a different ``num_ctx`` than the loaded
runner, and its OpenAI-compatible endpoint cannot pass ``num_ctx`` at all. Every direct Ollama
call in the platform therefore goes through these helpers so all requests share one window.
"""
from __future__ import annotations

import json
import os
import urllib.request
from typing import Any, Dict, List, Optional

import httpx

DEFAULT_OLLAMA_NUM_CTX = 8192


def ollama_num_ctx() -> int:
    try:
        return int(os.getenv("OLLAMA_NUM_CTX", str(DEFAULT_OLLAMA_NUM_CTX)))
    except ValueError:
        return DEFAULT_OLLAMA_NUM_CTX


def is_ollama_url(base_url: str) -> bool:
    return ":11434" in (base_url or "") or "ollama" in (base_url or "").lower()


def ollama_root(base_url: str) -> str:
    root = (base_url or "").strip().rstrip("/")
    return root[: -len("/v1")] if root.endswith("/v1") else root


def _payload(
    model: str,
    messages: List[Dict[str, Any]],
    *,
    temperature: Optional[float],
    max_tokens: Optional[int],
    response_format: Optional[str],
    think: Optional[bool] = None,
) -> Dict[str, Any]:
    options: Dict[str, Any] = {"num_ctx": ollama_num_ctx()}
    if temperature is not None:
        options["temperature"] = temperature
    if max_tokens is not None:
        options["num_predict"] = max_tokens
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
        "keep_alive": -1,
        "options": options,
    }
    if response_format:
        payload["format"] = response_format
    if think is not None:
        payload["think"] = think
    return payload


async def ollama_chat(
    base_url: str,
    model: str,
    messages: List[Dict[str, Any]],
    *,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    timeout: float = 30.0,
    response_format: Optional[str] = None,
    think: Optional[bool] = None,
) -> str:
    payload = _payload(model, messages, temperature=temperature, max_tokens=max_tokens, response_format=response_format, think=think)
    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.post(f"{ollama_root(base_url)}/api/chat", json=payload)
        resp.raise_for_status()
        return ((resp.json().get("message") or {}).get("content") or "").strip()


def ollama_chat_sync(
    base_url: str,
    model: str,
    messages: List[Dict[str, Any]],
    *,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    timeout: float = 30.0,
    response_format: Optional[str] = None,
) -> str:
    payload = _payload(model, messages, temperature=temperature, max_tokens=max_tokens, response_format=response_format)
    req = urllib.request.Request(
        f"{ollama_root(base_url)}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return ((data.get("message") or {}).get("content") or "").strip()
