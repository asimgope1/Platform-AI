"""OpenRouter Rerank adapter (`POST /api/v1/rerank`), feature-flagged.

Disabled by default (`OPENROUTER_RERANK_ENABLED=false`).
Sorts candidate RAG chunks by relevance score (e.g. `cohere/rerank-v3.5`).
"""
from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, List, Optional, Sequence

import httpx

logger = logging.getLogger(__name__)


def is_openrouter_rerank_enabled() -> bool:
    return os.getenv("OPENROUTER_RERANK_ENABLED", "false").strip().lower() in ("1", "true", "yes")


class OpenRouterRerankAdapter:
    """Pooled async client for OpenRouter `POST /api/v1/rerank`."""

    ENDPOINT = "https://openrouter.ai/api/v1/rerank"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "cohere/rerank-v3.5",
        timeout_s: float = 8.0,
    ) -> None:
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY", "")
        self.model = model
        self.timeout_s = timeout_s
        self._client: Optional[httpx.AsyncClient] = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=self.timeout_s,
                limits=httpx.Limits(max_connections=50, max_keepalive_connections=25),
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    async def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_n: Optional[int] = None,
        model: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Return documents sorted by relevance_score using OpenRouter Rerank."""
        if not self.api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not configured")
        if not documents:
            return {"results": [], "latency_ms": 0.0, "model": model or self.model}
        payload: Dict[str, Any] = {
            "model": model or self.model,
            "query": query,
            "documents": list(documents),
        }
        if top_n is not None and top_n >= 1:
            payload["top_n"] = int(top_n)
        client = self._get_client()
        t0 = time.perf_counter()
        resp = await client.post(
            self.ENDPOINT,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        resp.raise_for_status()
        data = resp.json()
        return {
            "results": data.get("results") or [],
            "model": data.get("model") or (model or self.model),
            "provider": data.get("provider"),
            "usage": data.get("usage") or {},
            "latency_ms": latency_ms,
        }
