"""Live web lookup for out-of-guide IVR questions (Ollama-phrased, scraped context).

Used when curated/RAG knowledge abstains, so a caller asking a new factual
question still gets a short telephone answer. Context comes from:
  1) DuckDuckGo HTML search snippets
  2) optional scrape of the top public page(s) via web_scraper

Ollama phrases 1–2 spoken sentences from that context only. On any failure
this returns ``None`` so the caller path can fall back to the honest
no-knowledge + agent-transfer message.
"""
from __future__ import annotations

import asyncio
import html as html_module
import logging
import os
import re
import urllib.parse
from typing import List, Optional, Tuple

import httpx

logger = logging.getLogger(__name__)

# Prefer official / known citizen-service hosts when ranking scrape targets.
_PREFERRED_HOST_HINTS = (
    "odisha.gov.in",
    "gov.in",
    "janasevaodisha.com",
    "uidai.gov.in",
    "incometax.gov.in",
    "india.gov.in",
)


def _enabled() -> bool:
    return os.getenv("IVR_WEB_LOOKUP_ENABLED", "true").strip().lower() in ("1", "true", "yes")


def _scrape_enabled() -> bool:
    return os.getenv("IVR_WEB_SCRAPE_ENABLED", "true").strip().lower() in ("1", "true", "yes")


def _strip_tags(s: str) -> str:
    return html_module.unescape(re.sub(r"<[^>]+>", " ", s or "")).strip()


def _host_priority(url: str) -> int:
    try:
        host = (urllib.parse.urlparse(url).hostname or "").lower()
    except Exception:
        return 99
    for i, hint in enumerate(_PREFERRED_HOST_HINTS):
        if host == hint or host.endswith(f".{hint}"):
            return i
    return 50


async def _search_snippets(
    query: str, max_results: int = 4, timeout: float = 5.0
) -> List[Tuple[str, str, str]]:
    """Return (url, title, snippet) triples scraped from DuckDuckGo HTML."""
    url = "https://html.duckduckgo.com/html/?q=" + urllib.parse.quote((query or "")[:200])
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
        resp = await client.get(url, headers={"User-Agent": "Mozilla/5.0 (IVR knowledge lookup)"})
        resp.raise_for_status()
        page = resp.text
    links = re.findall(r'href="//duckduckgo\.com/l/\?uddg=([^"]+)"', page)
    titles = [_strip_tags(m) for m in re.findall(r'class="result__a"[^>]*>(.*?)</a>', page, re.S)]
    snippets = [_strip_tags(m) for m in re.findall(r'class="result__snippet"[^>]*>(.*?)</a>', page, re.S)]
    # Some DDG layouts use result__snippet without nested </a>
    if not snippets:
        snippets = [_strip_tags(m) for m in re.findall(r'class="result__snippet"[^>]*>(.*?)</(?:a|td|div)>', page, re.S)]
    out: List[Tuple[str, str, str]] = []
    seen: set[str] = set()
    for i, enc in enumerate(links):
        target = urllib.parse.unquote(enc.replace("&amp;", "&")).split("&rut=")[0].strip()
        if not target.startswith(("https://", "http://")) or target in seen:
            continue
        seen.add(target)
        title = titles[i] if i < len(titles) else ""
        snip = snippets[i] if i < len(snippets) else ""
        if snip or title:
            out.append((target, title, snip))
        if len(out) >= max_results:
            break
    out.sort(key=lambda t: _host_priority(t[0]))
    return out


async def _scrape_page_text(url: str, *, timeout: float = 4.0) -> str:
    """Fetch one public page and return a short plain-text extract."""
    try:
        from services.knowledge.web_scraper import scrape_and_chunk_url

        allowed_raw = os.getenv("IVR_WEB_SCRAPE_DOMAINS", "").strip()
        allowed = [d.strip() for d in allowed_raw.split(",") if d.strip()] or None
        res = await scrape_and_chunk_url(
            url,
            tenant_id="ivr-web",
            document_id="live-lookup",
            allowed_domains=allowed,
            timeout_seconds=timeout,
            max_chars=700,
            min_text_chars=40,
        )
        chunks = res.get("chunks") or []
        parts = [(c.get("content") or "").strip() for c in chunks if (c.get("content") or "").strip()]
        if parts:
            return "\n".join(parts)[:1200]
        title = (res.get("title") or "").strip()
        return title[:400]
    except Exception as exc:  # noqa: BLE001
        logger.debug(f"[WebLookup] page scrape skipped for {url[:80]}: {exc}")
        return ""


async def _phrase_with_ollama(query: str, context: str, language: str, timeout: float) -> Optional[str]:
    """Phrase a short telephone answer from scraped facts via Ollama."""
    base_url = os.getenv("OLLAMA_BASE_URL", "").strip()
    if not base_url:
        return None
    model = os.getenv("OLLAMA_GEMMA_MODEL", "qwen3:1.7b")
    lang_name = {"en": "English", "hi": "Hindi", "or": "Odia"}.get(language, "English")
    try:
        from providers.chat.ollama_native import ollama_chat

        reply = await ollama_chat(
            base_url,
            model,
            [
                {
                    "role": "system",
                    "content": (
                        f"You are a warm Indian citizen-service phone helpline agent speaking {lang_name}. "
                        "Answer the caller in 1 or 2 short spoken sentences using ONLY the web facts given. "
                        "Sound natural (India accent English / native Hindi / native Odia). "
                        "Do not invent fees, dates, account numbers, or guarantees. "
                        "Never say the word 'guide'. No markdown, bullets, or prefixes."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Caller asked: {query}\n\nWeb facts:\n{context[:1600]}\n\n"
                        f"Spoken {lang_name} answer:"
                    ),
                },
            ],
            temperature=0.2,
            max_tokens=100,
            timeout=timeout,
            think=False,
        )
        answer = (reply or "").strip().strip("\"'")
        if not answer or len(answer) < 12:
            return None
        low = answer.lower()
        if any(x in low for x in ("could not find", "don't know", "do not know", "no information")):
            return None
        return answer[:420]
    except Exception as exc:  # noqa: BLE001
        logger.debug(f"[WebLookup] Ollama phrasing failed: {exc}")
        return None


async def _phrase_with_orchestrator(
    query: str, context: str, language: str, orchestrator, timeout: float
) -> Optional[str]:
    if orchestrator is None:
        return None
    from platform_core.contracts.requests import ChatMessage as CM, NormalizedChatRequest as NCR

    lang_name = {"en": "English", "hi": "Hindi", "or": "Odia"}.get(language, "English")
    req = NCR(
        model_alias=os.getenv("IVR_COLLAB_MODEL_ALIAS", "gemma2"),
        messages=[
            CM(
                role="system",
                content=(
                    f"You are a concise IVR assistant speaking {lang_name}. Answer in one or "
                    "two short sentences (max 35 words) using ONLY the web facts given. "
                    "If the facts do not answer, say you could not find it. No prefixes."
                ),
            ),
            CM(role="user", content=f"Question: {query}\n\nWeb facts:\n{context[:1200]}\n\nAnswer:"),
        ],
        stream=False,
        max_tokens=90,
        temperature=0.2,
    )
    try:
        res = await asyncio.wait_for(
            orchestrator.execute(req, context=None, intelligence_context=None),
            timeout=timeout,
        )
        answer = (res.choices[0].message.content or "").strip()
    except Exception as exc:  # noqa: BLE001
        logger.debug(f"[WebLookup] orchestrator phrasing failed: {exc}")
        return None
    if not answer or len(answer) < 10 or "could not find" in answer.lower():
        return None
    return answer[:400]


async def web_search_answer(
    query: str,
    language: str = "en",
    orchestrator=None,
    timeout_seconds: float = 6.0,
) -> Optional[str]:
    """Search + optional page scrape, then phrase a short spoken answer."""
    q = (query or "").strip()
    lang = (language or "en").lower()
    if lang not in ("en", "hi", "or"):
        lang = "en"
    if not _enabled() or len(q) < 4:
        return None
    low = q.lower()
    # Live transactional data is never answered from the open web.
    if any(
        k in low
        for k in (
            "complaint",
            "ticket",
            "grievance",
            "order status",
            "my aadhaar number",
            "my pan number",
            "otp",
            "password",
            "account balance",
        )
    ):
        return None

    search_timeout = min(timeout_seconds, float(os.getenv("IVR_WEB_SEARCH_TIMEOUT", "5.0")))
    try:
        hits = await asyncio.wait_for(_search_snippets(q), timeout=search_timeout)
    except Exception as exc:  # noqa: BLE001
        logger.debug(f"[WebLookup] search failed: {exc}")
        return None

    snippet_block = "".join(f"{title}: {snip}\n" for _, title, snip in hits if snip)[:1400].strip()

    page_block = ""
    if _scrape_enabled() and hits:
        scrape_budget = min(3.5, max(1.5, timeout_seconds - 1.5))
        # Scrape up to 2 highest-priority pages in parallel
        targets = [u for u, _, _ in hits[:3]]
        try:
            scraped = await asyncio.wait_for(
                asyncio.gather(*[_scrape_page_text(u, timeout=scrape_budget) for u in targets[:2]]),
                timeout=scrape_budget + 0.5,
            )
            page_block = "\n".join(t for t in scraped if t)[:1400].strip()
        except Exception as exc:  # noqa: BLE001
            logger.debug(f"[WebLookup] parallel scrape skipped: {exc}")

    context = (page_block or snippet_block).strip()
    if len(context) < 50 and snippet_block:
        context = f"{snippet_block}\n{page_block}".strip()
    if len(context) < 60:
        return None

    phrase_timeout = min(timeout_seconds, float(os.getenv("IVR_WEB_PHRASE_TIMEOUT", "3.5")))
    answer = await _phrase_with_ollama(q, context, lang, phrase_timeout)
    if not answer:
        answer = await _phrase_with_orchestrator(q, context, lang, orchestrator, phrase_timeout)
    if not answer:
        return None

    logger.info(
        f"[WebLookup] Answered from web (hits={len(hits)} scraped={bool(page_block)} "
        f"lang={lang}): {answer[:100]!r}"
    )
    return answer
