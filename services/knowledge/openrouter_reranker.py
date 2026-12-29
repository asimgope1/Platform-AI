"""Optional OpenRouter Rerank API client (`POST /api/v1/rerank`).

Feature-flagged via `OPENROUTER_RERANK_ENABLED` (default: false).
Always returns `None` on error, timeout, or disabled state so callers can
safely fall back to local hybrid lexical/vector reranking.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, List, Optional, Tuple

import httpx

logger = logging.getLogger(__name__)

_RERANK_CLIENT: Optional[httpx.AsyncClient] = None
_RERANK_CLIENT_TIMEOUT: Optional[float] = None


def is_openrouter_rerank_enabled() -> bool:
    return os.getenv("OPENROUTER_RERANK_ENABLED", "false").strip().lower() in ("1", "true", "yes", "on")


def _get_client(timeout_s: float) -> httpx.AsyncClient:
    global _RERANK_CLIENT, _RERANK_CLIENT_TIMEOUT
    if _RERANK_CLIENT is None or _RERANK_CLIENT.is_closed or _RERANK_CLIENT_TIMEOUT != timeout_s:
        _RERANK_CLIENT = httpx.AsyncClient(
            timeout=timeout_s,
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
        )
        _RERANK_CLIENT_TIMEOUT = timeout_s
    return _RERANK_CLIENT


def _doc_text(chunk: Any, max_chars: int = 1200) -> str:
    content = getattr(chunk, "content", None)
    if content is None and isinstance(chunk, str):
        content = chunk
    return str(content or "").strip()[:max_chars]


async def rerank_candidates_openrouter(
    query: str,
    candidates: List[Tuple[Any, float]],
    *,
    top_k: int = 4,
    model: Optional[str] = None,
    timeout_seconds: Optional[float] = None,
    force: bool = False,
) -> Optional[List[Tuple[Any, float]]]:
    """Rerank `(chunk, vector_score)` candidates using OpenRouter `/api/v1/rerank`.

    Returns `[(chunk, relevance_score), ...]` up to `top_k`, or `None` when
    disabled, unconfigured, or if the API call fails/times out.
    """
    if not force and not is_openrouter_rerank_enabled():
        return None
    clean_q = (query or "").strip()
    if not clean_q or not candidates:
        return None

    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        logger.debug("[OpenRouterRerank] OPENROUTER_API_KEY missing; falling back to local rerank.")
        return None

    rerank_model = (model or os.getenv("OPENROUTER_RERANK_MODEL", "cohere/rerank-v3.5")).strip()
    timeout_s = (
        timeout_seconds
        if timeout_seconds is not None
        else float(os.getenv("OPENROUTER_RERANK_TIMEOUT_SECONDS", "1.5"))
    )
    top_n = max(1, min(int(top_k), len(candidates)))

    docs = [_doc_text(chunk) for chunk, _ in candidates]
    if not any(docs):
        return None

    t0 = time.perf_counter()
    try:
        client = _get_client(timeout_s)
        resp = await client.post(
            "https://openrouter.ai/api/v1/rerank",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": rerank_model,
                "query": clean_q,
                "documents": docs,
                "top_n": top_n,
            },
        )
        resp.raise_for_status()
        payload = resp.json()
        results = payload.get("results") or []
        if not results:
            return None

        reranked: List[Tuple[Any, float]] = []
        seen_idx: set[int] = set()
        for item in results:
            idx = item.get("index")
            if not isinstance(idx, int) or idx < 0 or idx >= len(candidates) or idx in seen_idx:
                continue
            seen_idx.add(idx)
            score = float(item.get("relevance_score", 0.0))
            reranked.append((candidates[idx][0], round(score, 4)))

        if not reranked:
            return None

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.info(
            "[OpenRouterRerank] model=%s docs=%d top_n=%d best=%.4f %.2fms",
            rerank_model,
            len(docs),
            top_n,
            reranked[0][1],
            elapsed_ms,
        )
        return reranked[:top_k]
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.warning(
            "[OpenRouterRerank] failed after %.2fms (%s); falling back to local hybrid rerank.",
            elapsed_ms,
            exc,
        )
        return None
