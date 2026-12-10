"""Per-tenant answer cache for repeated, self-contained guide questions.

Key = tenant + guide version + language + normalized question, so a re-ingested guide never serves
stale answers (the version changes, and ``guide_events`` clears the tenant on every change).
Only grounded guide answers are stored; live-data, tool, transfer, clarification and fallback turns
are never cached.
"""
from __future__ import annotations

import os
import re
import threading
import time
from collections import OrderedDict
from typing import Any, Optional, Tuple

CACHEABLE_SOURCES = frozenset(
    {
        "full_guide_gemma",
        "section_guide_gemma",
        "deterministic_engine",
        "guide_fact",
        "cag_rag_hybrid",
        "slm_curated_guide",
    }
)

_ANAPHORA = re.compile(
    r"\b(?:it|its|this|that|these|those|they|them|he|she|same|above|previous|earlier|"
    r"iska|uska|yeh|woh|ye|wo|iske|uske)\b",
    re.IGNORECASE,
)
_PERSONAL_OR_LIVE = re.compile(
    r"\b(?:my|mine|status|track|ticket|complaint|order|refund|balance|otp|transfer|agent)\b"
    r"|\d{3,}",
    re.IGNORECASE,
)


def normalize_question(text: str) -> str:
    t = (text or "").lower()
    t = re.sub(r"[^\w\s\u0900-\u097f\u0b00-\u0b7f]", " ", t)
    t = re.sub(r"\b(?:please|kindly|can you|could you|tell me|i want to know|ok|okay|hello|hi|sir|madam)\b", " ", t)
    return " ".join(t.split())


_INCOMPLETE_FOLLOWUP = re.compile(
    r"\b(?:this|that|the)\s+(?:scheme|yojana|benefit|one)\b|"
    r"\b(?:apply|application|eligib\w*|document\w*|benefit|amount)\s+for\s+(?:the|this|that)\s*$|"
    r"\bhow\s+(?:can|do|to)\s+i\s+apply\s+for\s+(?:the|this|that)\b|"
    r"\bhow\s+much\b.*\b(?:this|that)\s+(?:scheme|yojana|benefit)\b|"
    r"\bwhat do you mean by\b|"
    r"\b(?:which|where is)\s+(?:the\s+)?(?:centr(?:e|er)|kendra)\b",
    re.IGNORECASE,
)


_BARE_ASPECT = re.compile(
    r"\b(?:typical\s+)?(?:application\s+)?steps\b|"
    r"\b(?:document\s+)?checklist\b|"
    r"\bhow\s+(?:can|do|to|may)\s+(?:i\s+)?apply\b|"
    r"\bwhere\s+(?:can|do|to)\s+(?:i\s+)?(?:apply|get)\b|"
    r"\bwhat\s+(?:is|are)\s+(?:the\s+)?eligib|"
    r"\bwho\s+(?:may|can)\s+apply\b|"
    r"\bdocuments?\s+needed\b",
    re.IGNORECASE,
)

# Clearly outside Jana Seva / citizen-service scope — never cache, never reuse.
_OFF_TOPIC = re.compile(
    r"\b(?:weather|temperature|forecast|humidity|rain(?:ing)?|climate|"
    r"cricket|football|soccer|ipl|match score|who won|world cup|"
    r"movie|film|netflix|song|lyrics|recipe|cooking|pasta|"
    r"bitcoin|crypto|stock market|share price|"
    r"horoscope|zodiac|joke|poem|riddle|"
    r"quantum(?:\s+entanglement)?|math equation|prime minister of uk|"
    r"play a song|write a poem)\b",
    re.IGNORECASE,
)


def is_off_topic_question(text: str) -> bool:
    """True for asks outside citizen-service / complaint scope (e.g. weather)."""
    return bool(_OFF_TOPIC.search(text or ""))


def topics_compatible(question: str, answer_text: str) -> bool:
    """Reject cache hits where the answer is about a different service than the ask.

    A question with no named Jana Seva topic must not reuse a service-specific
    answer (weather → Aadhaar). Named topics must overlap when both sides have one.
    """
    try:
        from services.conversation.dialogue_state import detect_topics
    except Exception:
        return True
    q_topics = set(detect_topics(question or ""))
    a_topics = set(detect_topics(answer_text or ""))
    if not q_topics:
        return not a_topics
    if a_topics and not (q_topics & a_topics):
        return False
    return True


def is_cacheable_question(text: str) -> bool:
    """Self-contained knowledge questions only: no follow-up pronouns, no personal/live data."""
    if is_off_topic_question(text):
        return False
    norm = normalize_question(text)
    if len(norm.split()) < 3:
        return False
    if _ANAPHORA.search(norm) or _PERSONAL_OR_LIVE.search(text or ""):
        return False
    # Context-bound follow-ups must recompute against dialogue topic — never reuse a solo cache hit.
    if _INCOMPLETE_FOLLOWUP.search(text or "") or _INCOMPLETE_FOLLOWUP.search(norm):
        return False
    # "typical application steps" / "how may I apply" without naming a service must not
    # reuse another service's cached answer (e.g. Bonafide after Voter ID).
    try:
        from services.conversation.dialogue_state import detect_topics

        if _BARE_ASPECT.search(norm) and not detect_topics(text or ""):
            return False
    except Exception:
        if _BARE_ASPECT.search(norm):
            return False
    return True


def should_store(response: Any, question: str, *, tool_output: str = "") -> bool:
    if tool_output or not is_cacheable_question(question):
        return False
    if getattr(response, "used_fallback", False) or not getattr(response, "grounded", False):
        return False
    if getattr(response, "source", "") not in CACHEABLE_SOURCES:
        return False
    text = str(getattr(response, "text", "") or "").strip()
    if len(text) < 15:
        return False
    if not topics_compatible(question, text):
        return False
    return True


class AnswerCache:
    def __init__(self, ttl_seconds: Optional[float] = None, max_entries: int = 1000) -> None:
        if ttl_seconds is None:
            try:
                ttl_seconds = float(os.getenv("IVR_ANSWER_CACHE_TTL_SECONDS", "1800"))
            except ValueError:
                ttl_seconds = 1800.0
        self.ttl = ttl_seconds
        self.max_entries = max_entries
        self._data: "OrderedDict[Tuple[str, str, str, str], Tuple[float, str, str]]" = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def enabled() -> bool:
        return os.getenv("IVR_ANSWER_CACHE_ENABLED", "true").lower() in ("1", "true", "yes")

    @staticmethod
    def _key(tenant_id: str, version: str, language: str, question: str) -> Tuple[str, str, str, str]:
        return (tenant_id or "", version or "", (language or "en").split("-")[0].lower(), normalize_question(question))

    def get(self, tenant_id: str, version: str, language: str, question: str) -> Optional[Tuple[str, str]]:
        """Returns (text, original_source) or None."""
        if not self.enabled() or self.ttl <= 0 or not is_cacheable_question(question):
            return None
        key = self._key(tenant_id, version, language, question)
        with self._lock:
            hit = self._data.get(key)
            if hit is None:
                return None
            stored_at, text, source = hit
            if time.monotonic() - stored_at > self.ttl:
                self._data.pop(key, None)
                return None
            # Drop polluted entries (e.g. weather keyed to an Aadhaar blurb).
            if not topics_compatible(question, text):
                self._data.pop(key, None)
                return None
            self._data.move_to_end(key)
            return text, source

    def put(self, tenant_id: str, version: str, language: str, question: str, text: str, source: str) -> None:
        if not self.enabled() or self.ttl <= 0:
            return
        key = self._key(tenant_id, version, language, question)
        with self._lock:
            self._data[key] = (time.monotonic(), text, source)
            self._data.move_to_end(key)
            while len(self._data) > self.max_entries:
                self._data.popitem(last=False)

    def clear(self, tenant_id: Optional[str] = None) -> None:
        with self._lock:
            if tenant_id is None:
                self._data.clear()
                return
            for key in [k for k in self._data if k[0] == tenant_id]:
                self._data.pop(key, None)

    def __len__(self) -> int:
        return len(self._data)


answer_cache = AnswerCache()
