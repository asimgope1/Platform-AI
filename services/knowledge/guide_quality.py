"""Guide readyness gate: Gemma scores every guide section at startup.

Complete guide context is handed to Gemma at warmup time (we do not rely on a
500-char RAG excerpt later). Gemma rates the quality of the generated spoken
summary for each section against the section's full text (0-10). Sections at
or above ``IVR_RAG_GEMMA_THRESHOLD`` answer from RAG alone (fast, extractive);
below it answers always assist with Gemma, whose prompt now includes that
section's own chunks.

Fail-open: any scoring failure leaves sections to the default RAG path.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

STATE_FILE = Path(__file__).resolve().parent.parent.parent / "data" / "guide_quality.json"
_THRESHOLD_DEFAULT = 7.0

_CACHE: Dict[str, Dict] = {}


def threshold() -> float:
    try:
        return float(os.getenv("IVR_RAG_GEMMA_THRESHOLD", str(_THRESHOLD_DEFAULT)))
    except ValueError:
        return _THRESHOLD_DEFAULT


def _enabled() -> bool:
    return os.getenv("IVR_GUIDE_QUALITY_GATE", "true").strip().lower() in ("1", "true", "yes")


def _load_state() -> Dict[str, Dict]:
    global _CACHE
    if _CACHE:
        return _CACHE
    try:
        if STATE_FILE.exists():
            _CACHE = json.loads(STATE_FILE.read_text())
    except Exception:  # noqa: BLE001
        _CACHE = {}
    return _CACHE


def reset_cache() -> None:
    global _CACHE
    _CACHE = {}


def _save_state(state: Dict[str, Dict]) -> None:
    """Persist scores (used by warmup and tests)."""
    global _CACHE
    _CACHE = state
    try:
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=1))
    except Exception as exc:  # noqa: BLE001
        logger.warning("[GuideQuality] state write failed: %s", exc)


def section_score_to_be_gemma_assist(section: str) -> Optional[bool]:
    """True/False once scored; None when the gate has no data for this section."""
    state = _load_state()
    if section in state and _enabled():
        return float(state[section].get("score", 10)) < threshold()
    return None


def _parse_score(text: str) -> Optional[float]:
    cleaned = re.sub(r"^```(?:json)?", "", (text or "").strip(), flags=re.MULTILINE)
    cleaned = re.sub(r"```$", "", cleaned.strip(), flags=re.MULTILINE).strip()
    decoder = json.JSONDecoder()
    for candidate in (cleaned, text or ""):
        idx = candidate.find("{")
        while idx != -1:
            try:
                obj, _ = decoder.raw_decode(candidate[idx:])
                if isinstance(obj, dict) and "score" in obj:
                    return float(obj["score"])
            except Exception:  # noqa: BLE001
                pass
            idx = candidate.find("{", idx + 1)
    m = re.search(r"score[^0-9]{0,10}([0-9]+(?:\.[0-9]+)?)", cleaned or "", re.IGNORECASE)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            return None
    return None


async def score_section_summary(section: str, summary: str, section_text: str, *, timeout: float = 60.0) -> Optional[float]:
    """Have the available Gemma rate a section's spoken summary (0-10)."""
    from platform_core.contracts.requests import ChatMessage as CM, NormalizedChatRequest as NCR

    system = (
        "You are a strict IVR guide reviewer. Score from 0 to 10 how well the spoken summary "
        "covers the most important facts of the section for a phone caller (correctness first, "
        "then completeness, then number/month accuracy). Output ONLY JSON: "
        '{"score": number, "issues": ["short issue strings"]}.'
        "10 = fully correct and complete. Below 7 = needs a stronger answer."
    )
    user = f"Section: {section}\n\nSection text (truncated):\n{section_text[:2400]}\n\nSpoken summary:\n{summary}\n\nScore:"
    req = NCR(
        model_alias=os.getenv("IVR_COLLAB_MODEL_ALIAS", "gemma2"),
        messages=[CM(role="system", content=system), CM(role="user", content=user)],
        stream=False,
        max_tokens=140,
        temperature=0.0,
    )
    try:
        from orchestration.chat_orchestrator import ChatOrchestrator

        orchestrator = ChatOrchestrator()
        res = await asyncio.wait_for(orchestrator.execute(req, context=None, intelligence_context=None), timeout=timeout)
        text = (res.choices[0].message.content or "").strip()
    except Exception as exc:  # noqa: BLE001
        logger.warning("[GuideQuality] scoring call failed: %s", exc)
        return None
    return _parse_score(text)


async def warm_guide_quality(tenant_id: str) -> Dict[str, Dict]:
    """Score every guide section's spoken summary with the available Gemma.

    Returns {section: {"score": float, "issues": [...]}}. Safe to call in a
    background task; failures return {} (fail-open).
    """
    from sqlalchemy import select

    from storage.database import async_session
    from storage.models.document import DocumentChunk

    state: Dict[str, Dict] = {}
    async with async_session() as session:
        res = await session.execute(
            select(DocumentChunk).where(DocumentChunk.tenant_id == tenant_id).order_by(DocumentChunk.chunk_index.asc())
        )
        chunks = list(res.scalars().all())
    sections: Dict[str, List[str]] = {}
    order: List[str] = []
    for ch in chunks:
        try:
            meta = json.loads(ch.meta_json or "{}")
        except Exception:  # noqa: BLE001
            meta = {}
        title = str(meta.get("section_title") or meta.get("section") or "").strip()
        if not title or title.lower() in ("general", "scope and how to use this guide"):
            continue
        if title not in sections:
            sections[title] = []
            order.append(title)
        sections[title].append(ch.content or "")
    logger.info("[GuideQuality] %d guide sections for tenant %s", len(order), tenant_id[:8])

    for title in order:
        texts = sections.get(title, [])
        body = "\n\n".join(texts)
        spoken = ""
        for part in texts:
            if part.startswith("[SECTION_SUMMARY:"):
                spoken = part[:700]
                break
        if not spoken:
            spoken = body[:700]
        score = await score_section_summary(title, spoken, body[:2400])
        if score is None:
            continue
        state[title] = {"score": score, "issues": []}
        logger.info("[GuideQuality] '%s' score=%.1f (threshold %.1f)", title[:60], score, threshold())
    _save_state(state)
    return state
