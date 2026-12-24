"""
RAG-First Response Generator
============================
Orchestrates the bounded agentic RAG + Collaborative Gemma + Grounded Validation voice pipeline:
  1. Agent planner chooses intent, subquestions, retrieval budget, and full-guide use.
  2. Hybrid retrieval over pgvector + FAQ cache, with one focused refinement pass when weak.
  3. Retrieval relevance & confidence evaluation
  4. Instant mini-brain RAG synthesis (zero latency)
  5. Collaborative Gemma enrichment  (fills gaps when mini-brain is weak)
  6. Dynamic behavioral context construction
  7. Gemma multi-turn generation via ChatOrchestrator
  8. Groundedness & script validation via AnswerEvaluator
  9. Graceful technical fallback (ivr_mini_brain) + metrics recording
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

from orchestration.chat_orchestrator import ChatOrchestrator
from platform_core.contracts.requests import ChatMessage, NormalizedChatRequest
from platform_core.security.tenant_context import TenantContext
from providers.chat.ivr_mini_model import ivr_mini_brain
from services.conversation.context_builder import ConversationContextBuilder
from services.conversation.agentic_rag import (
    merge_retrieved,
    plan_ivr_turn,
    refinement_queries,
    should_refine_retrieval,
)
from services.evaluation.answer_evaluator import AnswerEvaluator
from services.evaluation.retrieval_evaluator import (
    RetrievalConfidenceTier,
    RetrievalEvaluation,
    RetrievalEvaluator,
)
from services.conversation.answer_cache import (
    answer_cache,
    is_cacheable_question,
    is_off_topic_question,
    should_store,
)
from services.knowledge import domain_packs, guide_profile
from services.knowledge.extractive_answer import extract_spoken_answer
from services.knowledge.retrieval_service import HybridRetrievalService, RetrievedContext

logger = logging.getLogger(__name__)


@dataclass
class GeneratedResponse:
    text: str
    source: str  # "tool" | "gemma_rag" | "fallback_mini_brain"
    retrieval_eval: RetrievalEvaluation
    grounded: bool
    used_fallback: bool
    latency_ms: float
    rag_context_text: str = ""
    cache_hit: bool = False
    resolved_customer_id: Optional[str] = None
    # Task 21321 — transcript identity (optional; empty when unused)
    original_transcript: str = ""
    normalized_transcript: str = ""
    retrieval_query: str = ""
    detected_topics: Optional[List[str]] = None
    normalization_reason: str = ""
    pending_clarification: Optional[Dict[str, Any]] = None
    # Task 21322 — evidence-bound answer metadata
    answerability: str = ""
    abstained: bool = False
    evidence_attributions: Optional[List[Dict[str, Any]]] = None
    grounding_reason: str = ""
    validation_mode: str = ""
    # When True, telephony should arm transfer-confirmation (caller can say yes / press 9)
    offer_transfer: bool = False
    # Conditional STT normalization telemetry
    normalization_attempted: bool = False
    normalization_skipped_reason: str = ""
    normalization_latency_ms: float = 0.0
    normalization_changed: bool = False
    normalization_validation_failed: bool = False


def _redact_pii(text: str) -> str:
    """Redact Aadhaar-like 12-digit numbers and PAN-like 10-char tokens before logging."""
    import re as _re
    s = _re.sub(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b", "[REDACTED_AADHAAR]", text or "")
    s = _re.sub(r"\b[A-Z]{5}\d{4}[A-Z]\b", "[REDACTED_PAN]", s)
    return s


def _is_handoff_request(user_query: str) -> bool:
    """Explicit caller requests for a human/agent — must short-circuit before RAG/Gemma.

    Catches 'hand me/them', 'hand off', 'transfer ... to an agent', 'connect me to a human',
    'talk to an agent' style requests without mis-firing on guide questions.
    Also tolerates common STT mangling: 'head of the call', 'head off'.
    """
    q = (user_query or "").strip().lower()
    if not q:
        return False
    return bool(re.search(
        r"(hand\s*off\b|handoff\b|hand\s+me\s+over\b|hand\s+me\b|hand\s+them\b|hand\s+over\b|"
        # STT: "hand off" → "head of" / "head off"
        r"head\s*off\b|"
        r"head\s+of\s+(?:the\s+)?call\b|"
        r"you\s+can\s+(?:head|hand)\s+(?:of|off)\b|"
        r"transfer\b[^.]{0,40}\bagents?\b|"
        r"transfer\b[^.]{0,40}\bhuman\b|connect\s+me\b[^.]{0,40}\b(?:agent|human|representative)\b|"
        r"connect\s+(?:me\s+)?to\s+(?:an?\s+)?(?:agent|human|representative)\b|"
        r"talk\s+to\s+(?:a\s+)?(?:human|agent|representative|person)\b|"
        r"speak\s+to\s+(?:a\s+)?(?:human|agent|representative|person)\b|"
        r"speak\s+with\s+(?:a\s+)?(?:human|agent|representative|person)\b|"
        r"talk\s+with\s+(?:a\s+)?(?:human|agent|representative|person)\b|"
        r"(?:human|live)\s+agent\b|"
        r"want\s+to\s+speak\s+with\s+(?:a\s+)?(?:human|agent|representative)\b|"
        r"don't\s+need\s+your\s+further\s+help|"
        r"transfer\s+the\s+call\b|"
        r"transfer\s+(?:my\s+)?call\b|"
        r"please\s+transfer\b|"
        r"agent\s+please\b|"
        r"customer\s+care\b|"
        r"live\s+agent\b|"
        r"real\s+person\b|"
        r"एजेंट\s+से\s+बात|प्रतिनिधि\s+से\s+बात|ଏଜେଣ୍ଟ|ପ୍ରତିନିଧି)",
        q,
    ))


def validate_response_relevance(user_query: str, reply_text: str) -> tuple[bool, str]:
    """Ensure a general service/knowledge query never returns an unrelated CRM ticket status."""
    q = (user_query or "").lower()
    r = (reply_text or "").lower()
    is_crm_reply = ("complaint status for ticket" in r) or ("cmp/" in r)
    is_crm_query = any(k in q for k in ("complaint", "ticket", "cmp/", "grievance", "status of my"))
    if is_crm_reply and not is_crm_query:
        return False, "blocked_unrelated_crm_ticket"
    if not (reply_text or "").strip():
        return False, "empty_reply"
    return True, "valid"


def build_rag_context_with_summaries(retrieved: Any, max_chars: int = 6000) -> str:
    """Build RAG context including deduplicated [SECTION_SUMMARY: ...] blocks and raw chunks.

    Complete [SECTION_SUMMARY: ...] blocks are always preserved without mid-summary truncation.
    """
    import json as _json

    raw_texts = list(getattr(retrieved, "chunk_texts", []) or [])
    chunks = list(getattr(retrieved, "chunks", []) or [])
    seen_titles: set[str] = set()
    summary_blocks: list[str] = []

    for ch in chunks:
        raw_meta = getattr(ch, "meta_json", None)
        if not raw_meta:
            continue
        try:
            meta = raw_meta if isinstance(raw_meta, dict) else _json.loads(raw_meta)
        except Exception:
            continue
        if not isinstance(meta, dict):
            continue
        sm = (meta.get("spoken_summary") or "").strip()
        title = (meta.get("section_title") or meta.get("section") or "General").strip()
        if sm and title.lower() not in seen_titles:
            seen_titles.add(title.lower())
            summary_blocks.append(f"[SECTION_SUMMARY: {title}]\n{sm}")

    kept_parts: list[str] = list(summary_blocks)
    current_len = sum(len(p) for p in kept_parts) + max(0, len(kept_parts) - 1) * 2
    for raw in raw_texts:
        raw_s = (raw or "").strip()
        if not raw_s:
            continue
        sep = 2 if kept_parts else 0
        if current_len + sep + len(raw_s) <= max_chars:
            kept_parts.append(raw_s)
            current_len += sep + len(raw_s)
        else:
            remaining = max_chars - current_len - sep
            if remaining > 120:
                kept_parts.append(raw_s[:remaining].rstrip())
            break
    return "\n\n".join(kept_parts)


def BuildSectionContext(retrieved: Any, section: str) -> str:
    """Markdown-ish context limited to retrieved chunks for one guide section.

    Chunks carry section metadata (preferably `section_title`/`section` inside
    `meta_json`); chunks without a resolvable section are excluded.
    """
    import json as _json

    want = (section or "").strip().lower()
    if not want:
        return ""
    chunks = list(getattr(retrieved, "chunks", []) or [])
    out: list[str] = []
    for ch in chunks:
        meta = getattr(ch, "meta_json", None)
        title = ""
        if meta:
            try:
                meta_d = meta if isinstance(meta, dict) else _json.loads(meta)
            except Exception:
                meta_d = {}
            if isinstance(meta_d, dict):
                title = (meta_d.get("section_title") or meta_d.get("section") or "").strip()
        if not title:
            title = str(getattr(ch, "section", "") or "").strip()
        if title.lower() == want:
            body = (getattr(ch, "content", "") or "").strip()
            if body:
                out.append(body)
    return "\n\n".join(out)


def _dominant_section(retrieved: Any) -> str:
    """Section title appearing most among retrieved chunks (meta_json first, else attr)."""
    import json as _json

    counts: dict[str, int] = {}
    for ch in list(getattr(retrieved, "chunks", []) or []):
        title = ""
        meta = getattr(ch, "meta_json", None)
        if meta:
            try:
                meta_d = meta if isinstance(meta, dict) else _json.loads(meta)
            except Exception:
                meta_d = {}
            if isinstance(meta_d, dict):
                title = (meta_d.get("section_title") or meta_d.get("section") or "").strip()
        if not title:
            title = str(getattr(ch, "section", "") or "").strip()
        if title:
            counts[title] = counts.get(title, 0) + 1
    if not counts:
        return ""
    return max(counts.items(), key=lambda kv: kv[1])[0]


def _preferred_gemma_alias() -> str:
    """Return a provider-registry alias (e.g. ``gemma2``), not a raw Ollama tag."""
    alias = (os.getenv("GEMMA_MODEL_ALIAS", "gemma2") or "gemma2").strip()
    if alias == "gemma2:2b":
        return "gemma2"
    if alias == "gemma4:latest":
        return "gemma4"
    return alias or "gemma2"


def _guide_model_alias() -> str:
    """Alias for guide-context answers; a dedicated endpoint keeps its prompt cache warm."""
    alias = (os.getenv("IVR_FULL_GUIDE_MODEL_ALIAS", "gemma-guide") or "").strip()
    try:
        from providers.registry import provider_registry

        provider_registry.get_model_metadata(alias)
        return alias
    except Exception:  # noqa: BLE001
        return _preferred_gemma_alias()


async def _load_complete_guide_context(
    tenant_id: str,
    *,
    session_factory: Optional[Any] = None,
    max_chars: Optional[int] = None,
) -> str:
    """Return the tenant's complete guide text from the in-memory guide cache."""
    from services.conversation.guide_context import get_guide

    guide = await get_guide(tenant_id, session_factory=session_factory)
    if guide is None:
        return ""
    return guide.text[:max_chars] if max_chars else guide.text


def _guide_helpline_name(tenant_id: Optional[str] = None) -> str:
    def _sanitize(name: str) -> str:
        n = (name or "").strip()
        if not n:
            return ""
        if "structured kb" in n.lower():
            return "Jana Seva Odisha Service Helpline"
        return n

    profile = guide_profile.get_profile(tenant_id)
    if profile is not None and profile.helpline_name:
        return _sanitize(profile.helpline_name) or "AI Helpline"
    try:
        from services.knowledge.slm_mini_ivr_model import slm_mini_ivr

        return _sanitize(getattr(slm_mini_ivr, "helpline_name", "") or "") or "AI Helpline"
    except Exception:  # noqa: BLE001
        return "AI Helpline"


_GUIDE_UNCLEAR_REPLY = "I could not understand that clearly. Could you please repeat your question?"


def build_guide_messages(
    selection: Any,
    questions: List[str],
    *,
    language: str = "en",
    conversation_history: Optional[List[ChatMessage]] = None,
    helpline_name: str = "",
) -> List[ChatMessage]:
    """Build [system, user] messages for a guide-context answer.

    The system message depends only on the tenant's guide (never on language, history or the
    question), so the LLM server can reuse its cached prompt prefix across calls and languages.
    History is sent once, inside the user message.
    """
    lang_label = {"en": "English", "hi": "Hindi", "or": "Odia"}.get(language, "English")
    name = helpline_name or _guide_helpline_name()
    if selection.mode == "full":
        source_rule = "Use ONLY the complete guide context below."
        context_block = f"Complete guide context:\n{selection.system_context}"
    else:
        source_rule = "Use ONLY the guide sections given with each caller question."
        context_block = selection.system_context
    system_msg = (
        f"You are the warm, natural, conversational phone assistant for {name}. "
        f"{source_rule} "
        "Return exactly one short spoken sentence in the language requested, with no bullets, no markdown, "
        "no headings, no lists, and no extra intro. "
        "Do not say you cannot answer unless the guide truly lacks the answer. "
        "Do not invent names, numbers, dates, places, or procedures. "
        "If the question is unclear, noisy, or not actually asked, say only: "
        f"'{_GUIDE_UNCLEAR_REPLY}'\n\n"
        f"{context_block}"
    )
    recent = [
        (getattr(m, "role", "user"), str(getattr(m, "content", "") or "")[:240])
        for m in (conversation_history or [])[-4:]
        if getattr(m, "role", None) in ("user", "assistant") and str(getattr(m, "content", "") or "").strip()
    ]
    parts: List[str] = []
    if selection.mode == "sections" and selection.turn_context:
        parts.append(f"Relevant guide sections:\n{selection.turn_context}")
    if recent:
        parts.append("Recent conversation:\n" + "\n".join(f"{r}: {c}" for r, c in recent))
    question_text = "\n".join(f"{i + 1}. {q}" for i, q in enumerate(questions))
    parts.append(f"Caller question(s):\n{question_text}")
    parts.append(f"Reply naturally in spoken {lang_label}:")
    return [
        ChatMessage(role="system", content=system_msg),
        ChatMessage(role="user", content="\n\n".join(parts)),
    ]


async def _answer_with_guide_context(
    tenant_id: str,
    questions: List[str],
    *,
    language: str = "en",
    orchestrator: Any = None,
    conversation_history: Optional[List[ChatMessage]] = None,
    session_factory: Optional[Any] = None,
    timeout_seconds: Optional[float] = None,
    retrieved: Any = None,
    allow_sections: bool = True,
) -> Optional[tuple[str, Any]]:
    """Ask Gemma with size-appropriate guide context; returns (text, selection) or None."""
    from services.conversation.guide_context import get_guide, select_context

    questions = [q.strip() for q in (questions or []) if q and str(q).strip()]
    if not questions or orchestrator is None:
        return None

    guide = await get_guide(tenant_id, session_factory=session_factory)
    alias = _guide_model_alias()
    helpline_name = _guide_helpline_name(tenant_id)
    selection = select_context(
        guide,
        model_alias=alias,
        retrieved=retrieved,
        question=" ".join(questions),
        helpline_name=helpline_name,
    )
    if selection.mode == "none" or (selection.mode == "sections" and not allow_sections):
        return None

    req = NormalizedChatRequest(
        model_alias=alias,
        messages=build_guide_messages(
            selection,
            questions,
            language=language,
            conversation_history=conversation_history,
            helpline_name=helpline_name,
        ),
        stream=False,
        max_tokens=180,
        temperature=0.2,
    )
    try:
        if timeout_seconds is None:
            timeout_seconds = float(os.getenv("IVR_FULL_GUIDE_GEMMA_TIMEOUT_SECONDS", "80"))
    except Exception:
        timeout_seconds = 80.0

    try:
        res = await asyncio.wait_for(
            orchestrator.execute(req, context=None, intelligence_context=None),
            timeout=max(2.0, timeout_seconds),
        )
        if getattr(res, "model", alias) != alias:
            logger.warning(f"[IVR] Guide-context answer came from fallback model '{getattr(res, 'model', '')}'; skipping.")
            return None
        text = ((res.choices[0].message.content if res and res.choices else "") or "").strip()
        if not text or len(text) < 15:
            return None
        grounding = f"{selection.system_context}\n{selection.turn_context}"
        if _introduces_new_facts(text, grounding):
            logger.warning("[IVR] Guide-context Gemma output introduced new facts; falling back.")
            return None
        logger.info(
            f"[IVR] 📘 Guide-context Gemma reply ready mode={selection.mode} "
            f"context_tokens~{selection.context_tokens}/{selection.budget_tokens} "
            f"sections={selection.section_titles[:3] if selection.mode == 'sections' else 'all'} ({len(text)} chars)"
        )
        return text, selection
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"[IVR] Guide-context Gemma answer failed ({type(exc).__name__}: {exc}); falling back to RAG/SLM.")
        return None


async def _answer_with_complete_guide_gemma(
    tenant_id: str,
    questions: List[str],
    *,
    language: str = "en",
    orchestrator: Any = None,
    conversation_history: Optional[List[ChatMessage]] = None,
    session_factory: Optional[Any] = None,
    timeout_seconds: Optional[float] = None,
) -> Optional[str]:
    """Ask Gemma with the complete guide only (no section fallback); returns None on failure."""
    out = await _answer_with_guide_context(
        tenant_id,
        questions,
        language=language,
        orchestrator=orchestrator,
        conversation_history=conversation_history,
        session_factory=session_factory,
        timeout_seconds=timeout_seconds,
        allow_sections=False,
    )
    return out[0] if out else None


async def _prime_full_guide_gemma_cache(
    tenant_id: str,
    *,
    language: str = "en",
    session_factory: Optional[Any] = None,
) -> bool:
    """Reload the in-memory guide and prefill the LLM prompt cache with its stable prefix.

    Best-effort and runs in the background (startup/ingestion), so the first real caller gets the
    cached-prefix path instead of a cold multi-thousand-token prefill.
    """
    if not os.getenv("IVR_FULL_GUIDE_GEMMA_ENABLED", "true").lower() in ("1", "true", "yes"):
        return False
    try:
        from orchestration.chat_orchestrator import ChatOrchestrator
        from services.conversation.guide_context import get_guide

        await get_guide(tenant_id, session_factory=session_factory, force_reload=True)
        orchestrator = ChatOrchestrator()
        # Same stable system prefix as live calls; the dummy question only fills the KV cache.
        await _answer_with_guide_context(
            tenant_id,
            ["Reply with OK."],
            language=language,
            orchestrator=orchestrator,
            session_factory=session_factory,
            timeout_seconds=float(os.getenv("IVR_FULL_GUIDE_GEMMA_PRIME_TIMEOUT_SECONDS", "120")),
        )
        logger.info("[IVR] 📘 Guide-context Gemma prompt cache primed in background.")
        return True
    except Exception as exc:  # noqa: BLE001
        logger.debug(f"[IVR] Guide-context Gemma cache prime skipped: {exc}")
        return False


# ── Compound (multi-question) helpers ──────────────────────────────────────

_FACT_MONTHS = (
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
)
_FACT_DIRECTIONS = ("north", "south", "east", "west", "northern", "southern", "eastern", "western", "central")


def _introduces_new_facts(polished: str, draft: str) -> bool:
    """True when polish adds months / directions / numbers absent from the grounded draft."""
    import re as _re

    p, d = (polished or "").lower(), (draft or "").lower()
    for fact_set in (_FACT_MONTHS, _FACT_DIRECTIONS):
        have = {w for w in fact_set if _re.search(r"\b" + w + r"\b", d)}
        invented = {w for w in fact_set if _re.search(r"\b" + w + r"\b", p)} - have
        if invented:
            return True
    p_nums = set(_re.findall(r"\b\d[\d,]*\b", p))
    d_nums = set(_re.findall(r"\b\d[\d,]*\b", d))
    if p_nums - d_nums:
        return True
    return False


def _apply_answer_grounding(
    *,
    query: str,
    retrieved: Any,
    draft: Optional[str],
    language: str,
    source: str,
    t_start: float,
    active_emotion: Any,
    previous_attempts: Any,
    original_transcript: str = "",
    normalized_transcript: str = "",
    normalization_reason: str = "",
    detected_topics: Optional[List[str]] = None,
) -> "GeneratedResponse":
    """Task 21322 — force every factual reply through evidence validation / abstention."""
    from services.knowledge.answer_grounding import decision_from_retrieved, ground_answer

    if (
        source in (
            "slm_curated_guide",
            "slm_curated_guide_translated",
            "slm_neural_e5_translated",
            "slm_neural_e5_translated_multi",
            "slm_multilingual_kb",
            "off_topic",
            "off_topic_translated",
        )
        and (draft or "").strip()
    ):
        _is_off = source.startswith("off_topic")
        formatted = ivr_mini_brain.apply_sentiment_tone(
            (draft or "").strip(),
            active_emotion,
            lang=language,
            previous_attempts=previous_attempts,
        )
        return GeneratedResponse(
            text=formatted,
            source=source,
            retrieval_eval=getattr(retrieved, "evaluation", None),
            grounded=not _is_off,
            used_fallback=_is_off,
            latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
            rag_context_text="",
            cache_hit=bool(getattr(retrieved, "cache_hit", False)),
            original_transcript=original_transcript,
            normalized_transcript=normalized_transcript or query,
            retrieval_query=query,
            detected_topics=detected_topics,
            normalization_reason=normalization_reason,
            answerability=("insufficient" if _is_off else "answered"),
            abstained=_is_off,
            offer_transfer=_is_off,
        )

    decision = decision_from_retrieved(query, retrieved)
    scored = list(getattr(retrieved, "scored_chunks", []) or [])
    result = ground_answer(
        query,
        scored,
        decision=decision,
        draft=draft,
        language=language,
    )
    formatted = ivr_mini_brain.apply_sentiment_tone(
        result.text,
        active_emotion,
        lang=language,
        previous_attempts=previous_attempts,
    )
    eval_obj = getattr(retrieved, "evaluation", None)
    offer_xfer = bool(result.abstained) or str(result.answerability.value or "") in (
        "insufficient",
        "partial",
    )
    # Fee/date partials already include transfer offer in text; arm confirmation either way
    _fmt_low = (formatted or "").lower()
    if not result.abstained and (
        "does not specify" in _fmt_low
        or "don't have" in _fmt_low
        or "do not have" in _fmt_low
    ):
        offer_xfer = True
    return GeneratedResponse(
        text=formatted,
        source=("abstention" if result.abstained else source),
        retrieval_eval=eval_obj,
        grounded=bool(result.grounded),
        used_fallback=bool(result.abstained),
        latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
        rag_context_text="",
        cache_hit=bool(getattr(retrieved, "cache_hit", False)),
        original_transcript=original_transcript,
        normalized_transcript=normalized_transcript or query,
        retrieval_query=query,
        detected_topics=detected_topics,
        normalization_reason=normalization_reason,
        answerability=result.answerability.value,
        abstained=bool(result.abstained),
        evidence_attributions=[asdict(a) for a in result.attributions],
        grounding_reason=result.reason,
        validation_mode=result.validation_mode,
        offer_transfer=offer_xfer,
    )


async def _try_web_augmented_answer(
    *,
    query: str,
    language: str,
    orchestrator,
    t_start: float,
    timeout_seconds: float = 6.0,
) -> Optional["GeneratedResponse"]:
    """For new/out-of-catalog questions: scrape web + Ollama phrase a spoken reply."""
    if os.getenv("IVR_WEB_LOOKUP_ENABLED", "true").lower() not in ("1", "true", "yes"):
        return None
    # Never invent exact fees / dates / processing times from the open web.
    ql = (query or "").lower()
    if re.search(r"\b(exact\s+)?(fee|fees|charge|charges|cost|price|₹|rs\.?|rupees?)\b", ql):
        return None
    if re.search(r"\b(exact\s+)?(date|deadline|processing\s+time|how\s+long|kitne\s+din)\b", ql):
        return None
    try:
        from services.knowledge.web_lookup import web_search_answer
        from services.conversation.multilang_ivr import localize_spoken_answer

        web_ans = await web_search_answer(
            query,
            language=language,
            orchestrator=orchestrator,
            timeout_seconds=timeout_seconds,
        )
        if not web_ans:
            return None
        spoken = localize_spoken_answer(web_ans, language=language)
        from types import SimpleNamespace

        logger.info(f"[IVR] 🌐 Web+Ollama answer for new question: '{query[:60]}'")
        return GeneratedResponse(
            text=spoken,
            source="web_ollama",
            retrieval_eval=SimpleNamespace(tier=SimpleNamespace(value="web")),
            grounded=True,
            used_fallback=False,
            latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
            offer_transfer=False,
            abstained=False,
            answerability="answerable",
        )
    except Exception as exc:  # noqa: BLE001
        logger.debug(f"[IVR] Web-augmented answer skipped: {exc}")
        return None


def _enrichment_is_faithful(polished: str, draft: str, original: str = "") -> bool:
    """Sentence-level overlap check + fact guard for the polished rewrite."""
    if not polished or not draft:
        return False
    if _introduces_new_facts(polished, draft):
        return False
    draft_sentences = [s.strip() for s in draft.strip().split(".") if s.strip()]
    polished_sentences = [s.strip() for s in polished.strip().split(".") if s.strip()]
    if not polished_sentences:
        return False
    for s in polished_sentences:
        tokens = [t for t in s.lower().split() if len(t) > 2]
        if not tokens:
            continue
        overlapped = False
        for d_s in draft_sentences:
            d_tokens = set(d_s.lower().split())
            shared = sum(1 for t in tokens if t in d_tokens)
            if shared >= max(2, int(len(tokens) * 0.5)):
                overlapped = True
                break
        if not overlapped:
            return False
    return True


async def _polish_compound_with_gemma(
    draft: str,
    questions: List[str],
    *,
    language: str = "en",
    orchestrator: Any = None,
    timeout_seconds: float = 8.0,
) -> str:
    """Gemma polish for multi-part answers. Returns the verified draft on any
    invented-fact/fidelity/timeout problem (never speaks hallucinated polish)."""
    if not draft or not orchestrator:
        return draft
    try:
        from platform_core.contracts.requests import ChatMessage as _CM, NormalizedChatRequest as _NCR

        system_msg = (
            "You rewrite a multi-part farming answer from the helpline into a natural spoken reply. "
            "Use ONLY the facts from the draft. Do not add new months, directions, numbers, crops, or claims. "
            "Keep each numbered question answered in the same order, in plain spoken sentences."
        )
        user_content = (
            f"Questions asked: {' / '.join(questions[:12])}\n\nVerified draft answer:\n{draft}"
        )
        req = _NCR(
            messages=[
                _CM(role="system", content=system_msg),
                _CM(role="user", content=user_content),
            ],
            stream=False,
            max_tokens=400,
            temperature=0.0,
        )
        res = await asyncio.wait_for(
            orchestrator.execute(req, context=None, intelligence_context=None),
            timeout=timeout_seconds,
        )
        polished = ""
        choices = getattr(res, "choices", []) or []
        if choices:
            first = choices[0]
            polished = (first.message.content if hasattr(first, "message") else (first.get("message", {}).get("content") if isinstance(first, dict) else "")) or ""
        polished = str(polished).strip()
        if polished and _enrichment_is_faithful(polished, draft, draft):
            logger.info(f"[IVR] 🤝 Compound polish applied ({len(polished)} chars).")
            return polished
        logger.warning("[IVR] Compound polish discarded (unfaithful or new facts) — keeping verified draft.")
        return draft
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"[IVR] Compound polish failed ({exc}) — keeping verified draft.")
        return draft


_OLLAMA_UNREACHABLE_UNTIL: float = 0.0
_SEMANTIC_CACHE: Dict[str, Tuple[float, Any]] = {}
_SEMANTIC_CACHE_TTL_SECONDS: float = 300.0


_PROTECTED_ENTITIES = (
    "subhadra", "bonafide", "residence", "income", "caste",
    "pension", "ration", "aadhaar", "aadhar", "pan",
)


_SHORT_BYPASS_TOKENS = frozenset({
    "yes", "no",
    "हाँ", "हां", "नहीं", "ना",
    "ହଁ", "ନା",
})

_NEGATION_RE = re.compile(
    r"(?:^|[\s,.;:!?])("
    r"not|no|never|cannot|can't|won't|don't|doesn't|didn't|"
    r"नहीं|मत|ना|"
    r"ନାହିଁ|ନୁହେଁ|ନା"
    r")(?=$|[\s,.;:!?।])",
    re.IGNORECASE,
)


def _should_normalize_stt(
    text: str,
    transcript_confidence: Optional[float] = None,
) -> tuple[bool, str]:
    """Return (should_call_ollama, reason) for conditional STT normalization."""
    clean = (text or "").strip()
    if not clean:
        return False, "empty_transcript"
    token_clean = clean.strip(" \t\r\n?.!,।\"'").lower()
    if token_clean in _SHORT_BYPASS_TOKENS or re.fullmatch(r"\d+", token_clean):
        return False, "short_utterance_bypass"
    if _is_garbled_stt(clean):
        return True, "garbled_stt"
    if transcript_confidence is None:
        return True, "missing_confidence"
    try:
        conf = float(transcript_confidence)
    except (TypeError, ValueError):
        return True, "missing_confidence"
    if conf < 0.75:
        return True, "low_confidence"
    return False, "clean_high_confidence"


def _validate_normalized_stt(original: str, normalized: str) -> tuple[bool, str]:
    """Validate Ollama-normalized STT text; reject truncation, entity, number, or negation changes."""
    orig = (original or "").strip()
    norm = (normalized or "").strip()
    if not norm:
        return False, "empty_result"
    if len(orig) >= 5 and len(norm) < 3:
        return False, "truncated"
    if len(orig) >= 12 and len(norm) < len(orig) * 0.45:
        return False, "truncated"
    if len(norm) > len(orig) * 2 + 40:
        return False, "expanded_too_much"

    # Preserve standalone numbers, monetary amounts (including Indian grouping), dates, years, and ref numbers
    orig_nums = [n.replace(",", "") for n in re.findall(r"\d+(?:,\d+)*(?:\.\d+)?", orig)]
    norm_nums = [n.replace(",", "") for n in re.findall(r"\d+(?:,\d+)*(?:\.\d+)?", norm)]
    if sorted(orig_nums) != sorted(norm_nums):
        return False, "protected_number_changed"

    # Preserve explicit negation polarity across English, Hindi, and Odia
    orig_negs = _NEGATION_RE.findall(orig)
    norm_negs = _NEGATION_RE.findall(norm)
    if len(orig_negs) != len(norm_negs):
        return False, "negation_changed"

    orig_lower = orig.lower()
    norm_lower = norm.lower()
    for ent in _PROTECTED_ENTITIES:
        if re.search(rf"\b{re.escape(ent)}\b", orig_lower) and not re.search(rf"\b{re.escape(ent)}\b", norm_lower):
            return False, f"protected_entity_changed:{ent}"
    # Preserve PAN-like tokens
    for pan in re.findall(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b", orig):
        if pan not in norm:
            return False, "protected_entity_changed:pan_id"
    # Preserve 12-digit Aadhaar-like numbers (with or without spaces)
    orig_digits = re.findall(r"\b\d{4}\s?\d{4}\s?\d{4}\b", orig)
    for aadhaar in orig_digits:
        if aadhaar.replace(" ", "") not in norm.replace(" ", ""):
            return False, "protected_entity_changed:aadhaar_id"
    return True, ""


async def normalize_stt_with_ollama(
    text: str,
    language: str = "en",
    transcript_confidence: Optional[float] = None,
    telemetry: Optional[Dict[str, Any]] = None,
) -> str:
    """Normalize STT transcripts using Ollama when quality gate requires it."""
    global _OLLAMA_UNREACHABLE_UNTIL
    meta = telemetry if telemetry is not None else {}
    meta.setdefault("normalization_attempted", False)
    meta.setdefault("normalization_skipped_reason", "")
    meta.setdefault("normalization_latency_ms", 0.0)
    meta.setdefault("normalization_changed", False)
    meta.setdefault("normalization_validation_failed", False)

    should_run, gate_reason = _should_normalize_stt(text, transcript_confidence=transcript_confidence)
    if not should_run:
        meta["normalization_skipped_reason"] = gate_reason
        return text
    if os.getenv("IVR_OLLAMA_NORMALIZE_ENABLED", "true").lower() not in ("1", "true", "yes"):
        meta["normalization_skipped_reason"] = "disabled"
        return text
    if time.monotonic() < _OLLAMA_UNREACHABLE_UNTIL:
        meta["normalization_skipped_reason"] = "ollama_backoff"
        return text

    base_url = os.getenv("OLLAMA_BASE_URL", "http://192.168.1.110:11434/v1")
    model = os.getenv("IVR_OLLAMA_NORMALIZE_MODEL") or os.getenv("OLLAMA_GEMMA_MODEL", "qwen3:1.7b")
    timeout = float(os.getenv("IVR_OLLAMA_NORMALIZE_TIMEOUT", "0.8"))

    system_prompt = (
        "You are an STT transcript normalizer for an Indian citizen-service IVR (Odisha / Jana Seva Kendra). "
        "Fix speech-to-text spelling errors, phonetic mishearings of scheme/certificate names "
        "(e.g., 'Subhadraya, Ujna' -> 'Subhadra Yojana', 'bona fide' -> 'bonafide', 'suvadra' -> 'Subhadra'), "
        "and punctuation. Keep the exact meaning, language, and question structure. "
        "Output ONLY the corrected text with no explanation or quotes."
    )
    meta["normalization_attempted"] = True
    t0 = time.perf_counter()
    try:
        from providers.chat.ollama_native import ollama_chat

        normalized = await ollama_chat(
            base_url,
            model,
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": text},
            ],
            temperature=0.0,
            max_tokens=128,
            timeout=timeout,
        )
        meta["normalization_latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        normalized = (normalized or "").strip().strip('"\'')
        valid, val_reason = _validate_normalized_stt(text, normalized)
        if not valid:
            meta["normalization_validation_failed"] = True
            meta["normalization_skipped_reason"] = val_reason
            return text
        if normalized != text.strip():
            meta["normalization_changed"] = True
            logger.info(f"[IVR] ✨ Ollama normalized: {text!r} -> {normalized!r}")
        return normalized
    except Exception as exc:  # noqa: BLE001
        meta["normalization_latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        _OLLAMA_UNREACHABLE_UNTIL = time.monotonic() + 60.0
        meta["normalization_skipped_reason"] = "ollama_error"
        logger.debug(f"[IVR] Ollama normalize skipped (backing off 60s): {exc}")
        return text


async def conversationalize_with_ollama(query: str, evidence_text: str, language: str = "en") -> str:
    """Rewrite retrieved RAG evidence into 1-2 natural spoken sentences using Ollama."""
    global _OLLAMA_UNREACHABLE_UNTIL
    if not evidence_text or not evidence_text.strip():
        return evidence_text
    if time.monotonic() < _OLLAMA_UNREACHABLE_UNTIL:
        return evidence_text
    if os.getenv("IVR_OLLAMA_CONVERSATIONALIZE_ENABLED", "true").lower() not in ("1", "true", "yes"):
        return evidence_text

    base_url = os.getenv("OLLAMA_BASE_URL", "http://192.168.1.121:11434/v1")
    model = os.getenv("OLLAMA_GEMMA_MODEL", "qwen3:1.7b")
    timeout = float(os.getenv("IVR_OLLAMA_CONVERSATIONALIZE_TIMEOUT", "3.5"))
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
                        f"You are a helpful Indian phone helpline agent speaking native {lang_name}. "
                        f"Reply ONLY in {lang_name}"
                        + (
                            " Devanagari script — no English sentences."
                            if language == "hi"
                            else " Odia script — no English sentences."
                            if language == "or"
                            else "."
                        )
                        + " Rewrite ONLY the provided facts into 1-2 short, natural spoken sentences "
                        "answering the caller's question. Do not invent facts, and never say 'guide' or 'website'."
                    ),
                },
                {"role": "user", "content": f"Question: {query}\n\nFacts:\n{evidence_text[:900]}"},
            ],
            temperature=0.2,
            max_tokens=90,
            timeout=timeout,
            think=False,
        )
        reply = (reply or "").strip()
        if len(reply) >= 15:
            return reply
    except Exception as exc:  # noqa: BLE001
        _OLLAMA_UNREACHABLE_UNTIL = time.monotonic() + 60.0
        logger.debug(f"[IVR] Ollama conversationalize skipped: {exc}")
    return evidence_text


def expand_retrieval_query(query: str) -> str:
    """Expand retrieval-only query forms without changing caller-facing wording.

    - Exact bare ``PAN`` → ``PAN Card services``
    - Guide-scope / indicative questions → anchor to the scope section so dedicated
      Aadhaar/PAN service chunks do not drown the indicative-guidance caveat.
    """
    raw = (query or "").strip()
    if raw.casefold() == "pan":
        return "PAN Card services"
    lower = raw.lower()
    if any(
        k in lower
        for k in (
            "indicative",
            "only indicative",
            "general guidance",
            "not confirmed website",
            "scope of this guide",
            "how to use this guide",
        )
    ):
        return f"{raw} scope and how to use this guide indicative general guidance"
    return query


def _is_garbled_stt(text: str) -> bool:
    """Detect obvious Whisper STT garble/noise so we ask for clarification instead of running RAG."""
    cleaned = re.sub(r"[^\w\s\u0900-\u097F\u0B00-\u0B7F]", "", (text or "")).strip()
    if len(cleaned) < 2:
        return True
    tokens = cleaned.split()
    # Repeated identical token 3+ times (e.g. "uh uh uh")
    if len(tokens) >= 3 and len(set(t.lower() for t in tokens)) == 1:
        return True
    # High ratio of rare/corrupted Devanagari characters (e.g. ऍ, ऎ, ऒ) or isolated 1-char tokens
    if len(tokens) >= 4 and sum(1 for t in tokens if len(t) == 1) / len(tokens) >= 0.6:
        return True
    if any(ch in cleaned for ch in ("ऍ", "ऎ", "ऒ", "ॱ")):
        return True
    return False


def split_subquestions(raw: str) -> List[str]:
    """Split a multi-question utterance into individual questions (max 12).

    Handles: sentence punctuation; Whisper output without question marks
    (question-word boundaries); comma/semicolon clauses; and conjunction+aux
    ("What is subsidy and can I get it", "Tell me about Kharif and tell me
    about subsidy", "What is the tractor subsidy and when is Kharif").
    A bare "X and Y" ("What crops are grown in Kharif and Rabi?") stays ONE.
    """
    import re as _re

    text = " ".join((raw or "").split()).strip()
    if not text:
        return []

    # Normalize known speech-recognition entity variants (from the active domain packs) before splitting
    for _topic in domain_packs.compound_topics():
        if _topic.get("pattern"):
            text = _re.sub(_topic["pattern"], _topic.get("canonical", ""), text)
    text = _re.sub(r"(?i)\bbona\s+fide\b", "bonafide", text)
    text = _re.sub(r"(?i)\bbona\s+fives?\s+certificates?\b", "bonafide certificate", text)
    text = _re.sub(
        r"(?i)\bone\s+of\s+(?:our\s+|the\s+)?five\s+certificates?\b",
        "bonafide certificate",
        text,
    )
    text = _re.sub(r"(?i)\bsubhadras?\s+seem\b", "Subhadra Scheme", text)
    text = _re.sub(r"(?i)\bsubhadra\s*vanifits?\b|\bsubhadravanifits?\b", "Subhadra benefit", text)
    text = _re.sub(r"(?i)\bpans\s+card\b", "PAN Card", text)
    text = _re.sub(r"(?i)\bsubhadr\s+ice[-\s]?cream\b", "Subhadra Scheme", text)
    text = _re.sub(r"(?i)\bsubhadr\b", "Subhadra", text)

    # 1) Sentence-level split, keeping terminal punctuation (never split on decimals like 15.5).
    parts = _re.findall(r"(?:[^.!?]|(?<=\d)\.(?=\d))+[.!?]?", text)
    parts = [p.strip() for p in parts if p.strip() and _re.search(r"[A-Za-z]", p)]
    if len(parts) >= 2:
        # A leading context sentence belongs to the question that follows it:
        # "I shifted districts. How can I change my voter address?"
        first_is_statement = not parts[0].rstrip().endswith("?") and not _re.match(
            r"^(?:what|when|where|who|which|why|how|is|are|do|does|can|could|"
            r"should|will|would|tell\s+me|explain)\b",
            parts[0],
            _re.IGNORECASE,
        )
        later_is_question = bool(
            _re.match(
                r"^(?:what|when|where|who|which|why|how|is|are|do|does|can|could|"
                r"should|will|would|tell\s+me|explain)\b",
                parts[1],
                _re.IGNORECASE,
            )
        )
        if first_is_statement and later_is_question:
            return [text]
        return parts[:12]

    whole = parts[0] if parts else text

    # 2) Clause separators: comma / semicolon — only split if clauses are genuinely independent questions.
    if "," in whole or ";" in whole:
        clauses = [c.strip() for c in _re.split(r"[,;]", whole) if c.strip()]
        _q_start = _re.compile(
            r"^(?:and\s+|then\s+|also\s+)?(?:what|when|where|who|whom|whose|which|why|how|is|are|do|does|can|could|should|will|would|tell\s+me|explain)\b",
            _re.IGNORECASE,
        )
        if len(clauses) >= 2 and all(len(c.split()) >= 3 and _q_start.search(c) for c in clauses):
            return [c for c in clauses[:12] if c]

    # 3) Conjunction + question-starter ("and when/can/tell me ...").
    conj_splits = _re.split(
        r"\s+(?=(?:and|so|then|also)\s+(?:when|what|where|how|which|who|is|are|do|does|can|could|should|will|would|tell\s+me)\b)",
        whole,
    )
    if len(conj_splits) >= 2:
        cleaned = []
        for seg in conj_splits:
            seg = seg.strip()
            seg = _re.sub(r"^(?:and|so|then|also)\s+", "", seg).strip()
            if seg:
                cleaned.append(seg)
        if len(cleaned) >= 2 and all(len(s.split()) >= 3 for s in cleaned) and not cleaned[0].endswith(","):
            return cleaned[:12]

    # 4) Whisper without question marks: split at strong question-word
    # boundaries only (NOT auxiliaries: "when is ..." must stay together).
    if "?" not in whole and "!" not in whole:
        starters = r"(?:when|what|where|how|which|who|whose|why|tell\s+me)"
        segments = _re.split(
            r"(?<!\bpeople)(?<!\bperson)(?<!\banyone)(?<!\bsomeone)(?<!\bthose)(?<!\bdocuments)\s+(?=" + starters + r"\s)",
            whole,
        )
        if len(segments) >= 2:
            # Guard: every segment except possibly the last must look like a
            # full clause (≥3 words) — prevents tearing "when is" apart.
            if all(len(s.split()) >= 3 for s in segments[1:]):
                return [s.strip() for s in segments if s.strip()][:12]

    # 4b) Shared-intent + two topics joined by "and"
    # e.g. "can I apply for PAN card and Aadhaar card", "tell me about caste and income"
    _m_pair = _re.match(
        r"^("
        r"(?:how\s+)?(?:can|do|to)\s+(?:i\s+)?(?:apply|get|register|enrol|enroll)\s+for|"
        r"can\s+i\s+(?:apply|get|register|enrol|enroll)\s+for|"
        r"i\s+(?:want|need)\s+(?:to\s+)?(?:apply|get|register)\s+for|"
        r"please\s+(?:apply|help)\s+(?:me\s+)?(?:for|with)|"
        r"tell\s+me\s+about|what\s+(?:is|are)|how\s+(?:do|to)\s+(?:i\s+)?(?:apply|get)"
        r")\s+(.+?)\s+and\s+(.+?)([?.!]*)$",
        whole,
        _re.IGNORECASE,
    )
    _short_ok = {
        "pan", "aadhaar", "aadhar", "subhadra", "voter", "caste", "income",
        "residence", "bonafide", "epic",
    }

    def _topic_ok(topic: str) -> bool:
        words = [w for w in topic.strip().split() if w]
        if not words:
            return False
        if len(words) >= 2:
            return True
        return words[0].lower().strip(".,?!") in _short_ok

    if _m_pair:
        prefix, left_topic, right_topic, punct = _m_pair.groups()
        # Drop trailing "card/certificate" noise when pairing short names is fine
        if _topic_ok(left_topic) and _topic_ok(right_topic):
            q_end = punct if punct else "?"
            pref = prefix.strip()
            return [f"{pref} {left_topic.strip()}{q_end}", f"{pref} {right_topic.strip()}{q_end}"]

    # 4c) Two+ known helpline services joined by "and" (even without a long prefix)
    try:
        from services.conversation.dialogue_state import detect_topics

        _topics = detect_topics(whole)
    except Exception:
        _topics = []
    relational_multi_topic = bool(
        _re.search(
            r"\b(?:do\s+not\s+match|does\s+not\s+match|mismatch|different|difference|"
            r"compare|versus|vs\.?|link|linked|between)\b",
            whole,
            _re.IGNORECASE,
        )
    )
    if len(_topics) >= 2 and _re.search(r"\band\b", whole, _re.I) and not relational_multi_topic:
        intent = "How can I apply for"
        low = whole.lower()
        if _re.search(r"\b(document|documents|papers|proof)\b", low):
            intent = "What documents are needed for"
        elif _re.search(r"\b(eligib|who can|who may)\b", low):
            intent = "What is the eligibility for"
        elif _re.search(r"\b(fee|fees|cost|charge|price|kitna)\b", low):
            intent = "What is the fee for"
        elif _re.search(r"\b(tell me about|what is|what are)\b", low):
            intent = "Tell me about"
        elif _re.search(r"\b(apply|application|register|enrol|enroll|get)\b", low):
            intent = "How can I apply for"
        return [f"{intent} {t}?" for t in _topics[:6]]

    return [whole]


def _prepare_compound_subs(
    subquestions: List[str],
    active_topic: Optional[str] = None,
) -> List[str]:
    """Bind follow-up fragments to the first topic and collapse same-aspect duplicates.

    "who may apply … and what is the eligibility" → one eligibility ask.
    Does NOT collapse eligibility with how-to-apply (both contain the word "apply").
    Uses dialogue active_topic when subquestions omit the service name
    (e.g. after "what is voter ID" → "how may I apply and what is the eligibility").
    """
    from services.conversation.dialogue_state import detect_topics
    from services.knowledge.slm_mini_ivr_model import _normalize_stt_entities

    _FILLER_SUBS = {"ok", "okay", "yes", "yeah", "sure", "please", "hello", "hi", "alright", "fine"}
    subs = [
        _normalize_stt_entities(s.strip())
        for s in subquestions
        if s and s.strip() and s.strip("?!., ").lower() not in _FILLER_SUBS
    ][:12]
    if not subs:
        return []

    _topics0 = detect_topics(subs[0])
    first_topic = _topics0[0] if _topics0 else None
    if not first_topic:
        for s in subs[1:]:
            found = detect_topics(s)
            if found:
                first_topic = found[0]
                break
    if not first_topic and active_topic:
        first_topic = str(active_topic).strip() or None
    if not first_topic:
        first_topic = re.sub(
            r"^(?:okay,?\s*|please\s*)?(?:tell\s+me\s+about|what\s+is|this)\s+",
            "",
            subs[0],
            flags=re.IGNORECASE,
        ).strip("?!. ")
        # Reject non-service leftovers like "how may I apply"
        if first_topic and (
            len(first_topic.split()) > 6
            or re.search(r"\b(how|what|where|who|eligib|apply|document)\b", first_topic, re.I)
        ):
            first_topic = active_topic

    def _bind_followup(s: str) -> str:
        low = s.lower()
        has_entity = bool(detect_topics(s)) or bool(
            re.search(
                r"\b(subhadra|aadhaar|aadhar|pan|caste|income|residence|bonafide|voter|legal)\b",
                low,
            )
        )
        if has_entity or not first_topic:
            return s
        if re.search(r"\bwhere\b.*\bapply\b|\bapply\s+it\b|\bhow\s+(?:can|do|to|may)\s+(?:i\s+)?apply\b", low):
            return f"How can I apply for {first_topic}?"
        if re.search(r"\b(eligib\w*|who\s+(?:can|may)\s+apply|criteria)\b", low):
            return f"Who can apply for {first_topic}?"
        if re.search(r"\b(how much|benefit|amount)\b", low):
            return f"How much benefit is given in {first_topic}?"
        if re.search(r"\b(document|documents|papers|checklist)\b", low):
            return f"What documents are required for {first_topic}?"
        if re.search(r"\bwhat should i do\b", low):
            return f"What should I do for {first_topic}?"
        if re.search(r"\b(apply|benefit|document|how much|steps|process|provide|proof|pension|salary|student|collect|status)\b", low):
            return f"{s} for {first_topic}"
        # Orphan clause in a multi-ask (e.g. pension details before "income certificate") —
        # always attach the sibling service so Subhadra/voter cards cannot win.
        return f"{s} regarding {first_topic}"

    if first_topic:
        # Bind EVERY sub that omitted the service — including the first clause.
        subs = [_bind_followup(s) for s in subs]

    def _aspect_key(s: str) -> str:
        """Collapse same-topic synonym aspects only — keep different services separate.

        "who may apply + eligibility for Subhadra" → one elig key.
        "apply for PAN and caste" → apply::pan + apply::caste (both kept).
        Off-topic clauses never collapse onto a prior service overview.
        """
        from services.conversation.answer_cache import is_off_topic_question

        low = re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
        own_topics = detect_topics(s)
        # Only inherit first_topic when this clause is a bare aspect follow-up
        # (eligibility / apply / docs) — never for off-topic or unrelated asks.
        bare_aspect = bool(
            re.search(
                r"\b(?:eligib|criteria|who\s+(?:may|can)\s+apply|documents?|checklist|"
                r"how\s+(?:can|do|to|may)\s+(?:i\s+)?apply|where\s+(?:can|do|to)\s+(?:i\s+)?(?:apply|get)|"
                r"how\s+much|benefit|amount|fee|fees)\b",
                low,
            )
        )
        if is_off_topic_question(s) or (not own_topics and not bare_aspect):
            return f"misc::{low[:80]}"
        topic = (own_topics[0] if own_topics else (first_topic or "")).lower()
        # Narrow questions must not collapse merely because their wording also
        # contains "apply" or "application".
        if re.search(r"\bwithout\b.*\bsalary\b|\bsalary slip\b", low):
            return f"docs_salary::{topic}"
        if re.search(r"\bstudent\b", low):
            return f"elig_student::{topic}"
        if re.search(r"\breject|rejected|rejection\b", low):
            return f"rejection::{topic}"
        if re.search(r"\bcorrect|correction|mistake|error\b", low):
            return f"correction::{topic}"
        if re.search(r"\bfather|parent\b", low) and re.search(r"\bscholarship\b", low):
            return f"parent_scholarship::{topic}"
        if re.search(r"\bcollege\b|\badmission\b", low):
            return f"college_admission::{topic}"
        if re.search(r"\bwho\s+(?:may|can)\b|\beligib|\bcriteria\b", low):
            return f"elig::{topic}"
        if re.search(r"\bwhere\b.*\b(?:apply|get)\b|\bwhere to (?:apply|get)\b", low):
            return f"loc::{topic}"
        if re.search(r"\b(document|documents|papers|checklist)\b", low):
            return f"docs::{topic}"
        if re.search(r"\b(how much|benefit|amount|rupees)\b", low):
            return f"amt::{topic}"
        if re.search(r"\b(fee|fees|cost|charge|price)\b", low):
            return f"fee::{topic}"
        if re.search(r"\b(apply|application|steps|process|procedure)\b", low):
            return f"apply::{topic}"
        if re.search(r"\b(what is|tell me about|explain|overview|meaning)\b", low):
            return f"overview::{topic}"
        if not topic:
            return f"misc::{low[:80]}"
        return f"other::{topic}::{low[:60]}"

    deduped: List[str] = []
    seen_keys: set[str] = set()
    for s in subs:
        key = _aspect_key(s)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        deduped.append(s)
    return deduped


async def _answer_compound(
    generator: Any,
    subquestions: List[str],
    *,
    tenant_id: str,
    service_category: Optional[str],
    session_factory: Optional[Any],
    language: str,
    orchestrator: Any,
    call_uuid: Optional[str],
    active_topic: Optional[str] = None,
) -> List[str]:
    """Answer every subquestion independently — curated SLM first (voice-test parity), then RAG."""
    from platform_core.contracts.requests import ChatMessage
    from services.conversation.dialogue_state import detect_topics
    from services.knowledge.slm_mini_ivr_model import slm_mini_ivr

    _ABSTAIN_MARKERS = (
        "i don't have that information",
        "i don't have verified information",
        "i could not retrieve",
        "transfer your call to an agent",
        "transfer you to an agent",
        "press 9",
    )
    _WEAK_META_MARKERS = (
        "how can you help me",
        "what can you do",
        "of course — i can help you with",
        "would you like me to proceed with this request",
        "just to confirm, would you like me to proceed",
    )
    _SUBHADRA_ONLY_RE = re.compile(
        r"\bsubhadra\b|\bN\s*F\s*S\s*A\b|\bS\s*F\s*S\s*S\b|\bration[- ]card\b|"
        r"\b14678\b|\bone four six seven eight\b|\b2\.?5\s+lakh\b|"
        r"\b2,?50,?000\b|subhadra\.odisha\.gov\.in",
        re.IGNORECASE,
    )

    subs = _prepare_compound_subs(subquestions, active_topic=active_topic)
    if not subs:
        return []

    _topics0 = detect_topics(subs[0])
    _first_topic = _topics0[0] if _topics0 else (active_topic or re.sub(
        r"^(?:okay,?\s*|please\s*)?(?:tell\s+me\s+about|what\s+is|this)\s+",
        "",
        subs[0],
        flags=re.IGNORECASE,
    ).strip("?!. "))

    _seed_hist = [ChatMessage(role="user", content=subs[0])]

    def _is_weak_answer(sub_q: str, text: str, matched_q: str = "") -> bool:
        low = (text or "").lower()
        mq = (matched_q or "").lower()
        if any(m in low for m in _ABSTAIN_MARKERS):
            return True
        if any(m in mq for m in _WEAK_META_MARKERS) or any(m in low[:80] for m in _WEAK_META_MARKERS):
            return True
        # Apply asks must not return generic capabilities / wrong-domain cards
        if re.search(r"\bapply\b", sub_q, re.I) and re.search(
            r"\b(how can you help|legal documents? —|stamp duty)\b", low
        ):
            return True
        # Income-certificate clauses must never inherit Subhadra eligibility,
        # portal, helpline, or ration-card facts from a neighboring retrieval.
        if (
            re.search(r"\bincome(?:\s+certificate)?\b", sub_q, re.I)
            and not re.search(r"\bsubhadra\b", sub_q, re.I)
            and _SUBHADRA_ONLY_RE.search(text or "")
        ):
            return True
        return False

    async def _solve_one(sub_q: str) -> str:
        try:
            from services.conversation.answer_cache import is_off_topic_question

            # Off-topic clause in a mixed ask — polite decline, keep on-topic siblings.
            if is_off_topic_question(sub_q):
                return slm_mini_ivr.polite_no_coverage(language=language or "en")

            sub_topics = detect_topics(sub_q)
            sub_topic = sub_topics[0] if sub_topics else _first_topic

            fast = slm_mini_ivr.answer(
                sub_q,
                conversation_history=_seed_hist,
                language=language,
                min_confidence=0.40,
                preferred_category=service_category,
            )
            _fsrc = str(getattr(fast, "source", "") or "") if fast else ""
            if (
                fast is not None
                and fast.text
                and _fsrc in ("slm_curated_guide", "slm_meta", "slm_meta_repeat")
                and float(fast.confidence or 0) >= (0.42 if _fsrc == "slm_curated_guide" else 0.9)
                and (
                    _fsrc.startswith("slm_meta")
                    or not _is_weak_answer(sub_q, fast.text, getattr(fast, "matched_question", "") or "")
                )
            ):
                return fast.text.strip()
            res = await generator.generate_response(
                user_message=sub_q,
                conversation_history=list(_seed_hist),
                tenant_id=tenant_id,
                orchestrator=orchestrator,
                language=language,
                service_category=service_category,
                session_factory=session_factory,
                call_uuid=call_uuid,
                _skip_compound=True,
                _omit_followup=True,
                intelligence_context={"active_topic": sub_topic or None, "last_user_query": sub_q},
            )
            if res and res.text and res.text.strip() and not _is_weak_answer(sub_q, res.text):
                return res.text.strip()
            # Last resort: explicit curated apply/where for THIS sub's topic
            if sub_topic and re.search(r"\bapply\b", sub_q, re.I):
                fallback_q = f"How can I apply for {sub_topic}?"
                fb = slm_mini_ivr.answer(fallback_q, language=language, min_confidence=0.35)
                if fb and fb.text and fb.source == "slm_curated_guide":
                    return fb.text.strip()
            return ""
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"[IVR] Subquestion failed ({sub_q!r}): {exc}")
            return ""

    results = await asyncio.gather(*(_solve_one(s) for s in subs))

    def _question_label(sub_q: str) -> str:
        low = sub_q.lower()
        if re.search(r"\bwithout\b.*\bsalary\b|\bsalary slip\b", low):
            return "Without a salary slip"
        if re.search(r"\bdocuments?|\bpapers?|\bchecklist\b", low):
            return "Documents"
        if re.search(r"\bwhose income\b|\bfamily income\b|\bincome is considered\b", low):
            return "Family income calculation"
        if re.search(r"\bstudent\b", low):
            return "Student applications"
        if re.search(r"\bverify|verified|verification\b", low):
            return "Verification"
        if re.search(r"\breject|rejected|rejection\b", low):
            return "Rejected applications"
        if re.search(r"\bfather|parent\b", low) and re.search(r"\bscholarship\b", low):
            return "Parent certificate for scholarship"
        if re.search(r"\bcorrect|correction|mistake|error\b", low):
            return "Corrections"
        if re.search(r"\bcollege\b|\badmission\b", low):
            return "College admission"
        if re.search(r"\bwhere\b", low):
            return "Where to apply"
        if re.search(r"\bhow\b.*\bapply\b|\bapplication process\b|\bsteps\b", low):
            return "How to apply"
        if re.search(r"\beligib|who can|who may\b", low):
            return "Eligibility"
        return "Answer"

    def _label_answer(sub_q: str, answer: str, *, include_topic: bool) -> str:
        from services.conversation.answer_cache import is_off_topic_question

        labels = detect_topics(sub_q) or ([_first_topic] if _first_topic else [])
        label = labels[0] if labels else ""
        ans = (answer or "").strip()
        if not ans:
            return ""
        # Strip an existing "For X:" prefix to avoid "For Subhadra: For Subhadra:"
        ans = re.sub(r"^(?:for\s+[^:]{2,40}:\s*)+", "", ans, flags=re.IGNORECASE).strip()
        if is_off_topic_question(sub_q):
            return ans  # already a polite decline — no fake service label
        aspect = _question_label(sub_q)
        if include_topic and label:
            return f"{label} — {aspect}: {ans}"
        return f"{aspect}: {ans}"

    spoken_parts: List[str] = []
    seen_bodies: set[str] = set()
    multi = len([a for a in results if a and not _is_weak_answer("", a)]) > 1
    distinct_topics = {
        topic
        for sub_q in subs
        for topic in (detect_topics(sub_q) or ([_first_topic] if _first_topic else []))
        if topic
    }
    for sub_q, ans in zip(subs, results):
        if not ans or _is_weak_answer(sub_q, ans):
            # Still surface off-topic declines even if they look like abstentions
            from services.conversation.answer_cache import is_off_topic_question

            if not (ans and is_off_topic_question(sub_q)):
                continue
        # Same-topic batches use aspect labels instead of repeating
        # "Also, For Income Certificate" before every answer.
        labeled = (
            _label_answer(sub_q, ans, include_topic=len(distinct_topics) > 1)
            if multi or len(subs) > 1
            else ans
        )
        if not multi and len(subs) <= 1:
            labeled = re.sub(r"^(?:for\s+[^:]{2,40}:\s*)+", "", labeled, flags=re.IGNORECASE).strip() or labeled
        body_key = re.sub(r"\s+", " ", labeled.lower())[:160]
        if body_key in seen_bodies:
            continue
        seen_bodies.add(body_key)
        spoken_parts.append(labeled)
    if not spoken_parts:
        return []
    if len(spoken_parts) == 1:
        only = re.sub(r"^(?:for\s+[^:]{2,40}:\s*)+", "", spoken_parts[0], flags=re.IGNORECASE).strip()
        return [only or spoken_parts[0]]
    numbered = [f"{idx}. {part}" for idx, part in enumerate(spoken_parts, start=1)]
    intro = (
        "That was a long list of questions. Here are the answers one by one. "
        if len(spoken_parts) >= 6
        else ""
    )
    return [intro + " ".join(numbered)]


def _extract_tool_names(tools: Optional[List[Dict[str, Any]]]) -> List[str]:
    names: List[str] = []
    for item in tools or []:
        fn = item.get("function") if isinstance(item, dict) else None
        if isinstance(fn, dict) and fn.get("name"):
            names.append(str(fn["name"]))
    return names


async def _sanitize_caller_query_with_gemma(
    user_query: str,
    orchestrator: ChatOrchestrator,
    timeout_seconds: float = 1.2,
) -> str:
    """
    Uses Gemma to clean/normalize noisy Whisper STT transcripts (e.g. a misheard scheme or product name -> the guide's spelling,
    'this is Kim' -> 'this scheme') before RAG retrieval. Falls back to original query on timeout/error.
    """
    if not user_query or len(user_query.strip()) < 4:
        return user_query
    from platform_core.contracts.requests import ChatMessage as CM, NormalizedChatRequest as NCR
    req = NCR(
        model_alias="gemma2",
        messages=[
            CM(
                role="system",
                content=(
                    "Fix speech-to-text transcription errors in this live phone helpline query. "
                    "Preserve the caller's exact intent and domain terms. "
                    "Return ONLY the corrected query, nothing else."
                ),
            ),
            CM(role="user", content=user_query),
        ],
        stream=False,
        max_tokens=40,
        temperature=0.0,
    )
    try:
        res = await asyncio.wait_for(orchestrator.execute(req, context=None, intelligence_context=None), timeout=timeout_seconds)
        cleaned = (res.choices[0].message.content or "").strip().strip('"\'')
        if cleaned and len(cleaned) >= 4:
            logger.info(f"[IVR] 🧹 Gemma sanitized query: '{user_query}' -> '{cleaned}'")
            return cleaned
    except Exception:
        pass
    return user_query


async def _build_cag_rag_context(
    *,
    tenant_id: str,
    question: str,
    retrieved: Any,
    session_factory: Optional[Any] = None,
    rag_context: str = "",
) -> tuple[str, bool]:
    """Merge guide CAG snippets with pgvector RAG chunks for hybrid knowledge answers."""
    rag = (rag_context or "").strip() or build_rag_context_with_summaries(retrieved)
    used_cag = False
    try:
        from services.conversation.guide_context import get_guide, rank_sections, select_context

        guide = await get_guide(tenant_id, session_factory=session_factory)
        if guide is None:
            return rag, False
        selection = select_context(
            guide,
            model_alias=_guide_model_alias(),
            retrieved=retrieved,
            question=question,
            helpline_name=_guide_helpline_name(tenant_id),
            max_sections=3,
        )
        cag_blocks: List[str] = []
        if selection.mode == "sections" and selection.turn_context:
            cag_blocks.append(selection.turn_context.strip())
            used_cag = True
        elif selection.mode == "full":
            # Keep hybrid lean: top matching sections, not the entire guide dump.
            for sec in rank_sections(guide, retrieved, question)[:3]:
                body = (sec.text or "")[:1400].rstrip()
                if body:
                    cag_blocks.append(f"[{sec.title}]\n{body}")
            used_cag = bool(cag_blocks)
        if not cag_blocks:
            return rag, False
        cag_text = "\n\n".join(cag_blocks)
        if rag:
            return f"[GUIDE_CAG]\n{cag_text}\n\n[RAG_CHUNKS]\n{rag}", used_cag
        return f"[GUIDE_CAG]\n{cag_text}", used_cag
    except Exception as exc:  # noqa: BLE001
        logger.debug(f"[IVR] CAG+RAG merge skipped: {exc}")
        return rag, False


async def _force_reply_language(
    draft: str,
    *,
    query: str,
    language: str,
    evidence: str = "",
    orchestrator: Optional[ChatOrchestrator] = None,
) -> str:
    """Ensure hi/or drafts use native script; never ship English for a Hindi/Odia session."""
    from services.conversation.multilang_ivr import localize_spoken_answer, reply_matches_language

    lang = (language or "en").lower().split("-")[0]
    text = (draft or "").strip()
    if not text or lang not in ("hi", "or"):
        return text
    if reply_matches_language(text, language=lang):
        return text

    localized = localize_spoken_answer(text, language=lang)
    if localized and reply_matches_language(localized, language=lang):
        return localized

    # Topic-known curated i18n (e.g. Hindi Subhadra overview) before LLM rewrite
    try:
        from services.conversation.multilang_ivr import curated_i18n_for_query

        topic_hit = curated_i18n_for_query(query, language=lang)
        if topic_hit and reply_matches_language(topic_hit, language=lang):
            return topic_hit
    except Exception:  # noqa: BLE001
        pass

    # Prefer curated SLM answer already stored in the target language
    try:
        from services.knowledge.slm_mini_ivr_model import slm_mini_ivr

        slm = slm_mini_ivr.answer(query, language=lang, min_confidence=0.40)
        if slm is not None and slm.text and reply_matches_language(slm.text, language=lang):
            return slm.text.strip()
        if slm is not None and slm.text:
            again = localize_spoken_answer(slm.text, language=lang)
            if again and reply_matches_language(again, language=lang):
                return again
    except Exception:  # noqa: BLE001
        pass

    rewritten = await conversationalize_with_ollama(query, evidence or text, language=lang)
    if rewritten and reply_matches_language(rewritten, language=lang):
        return rewritten.strip()

    if orchestrator is not None:
        enriched = await _collaborative_enrich(
            mini_reply=text,
            user_query=query,
            rag_context=evidence or text,
            language=lang,
            orchestrator=orchestrator,
            timeout_seconds=3.0,
        )
        if enriched and reply_matches_language(enriched, language=lang):
            return enriched.strip()

    logger.info(f"[IVR] Language force kept English draft for lang={lang} (no native rewrite available).")
    return text


async def _collaborative_enrich(
    mini_reply: str,
    user_query: str,
    rag_context: str,
    language: str,
    orchestrator: ChatOrchestrator,
    timeout_seconds: float = 1.5,
) -> str:
    """
    Collaborative Gemma enrichment pass.
    Sends the mini-brain draft + RAG context to Colab Gemma GPU to fix gaps,
    expand brevity, correct language tone, and ensure completeness.
    Falls back to the original mini_reply on any error.
    """
    from services.conversation.multilang_ivr import reply_matches_language

    lang_instruction = {
        "hi": (
            "Reply ONLY in Hindi Devanagari script. Do not use English sentences. "
            "Telephone-style: short, clear, friendly."
        ),
        "or": (
            "Reply ONLY in Odia (ଓଡ଼ିଆ) script. Do not use English sentences. "
            "Telephone-style: short, clear, friendly."
        ),
        "en": "Reply in English. Telephone-style: short, clear, friendly.",
    }.get(language, "Reply in English. Telephone-style: short, clear, friendly.")

    system_msg = (
        "You are a concise IVR assistant. Given the user's exact question, RAG context, and draft answer, "
        "reply directly and point-to-point to what was asked (if asked 'where', state where to apply/submit; "
        "if asked 'fees/charges', state the fee; if asked 'documents', list them). "
        f"{lang_instruction} "
        "Max 30 words. No story or fluff. No prefixes like 'Answer:'. Only use facts from the RAG context."
    )
    user_content = (
        f"Question: {user_query}\n\n"
        f"Reference facts:\n{rag_context[:500] if rag_context else 'No context available.'}\n\n"
        f"Draft answer: {mini_reply}\n\n"
        "Spoken reply:"
    )

    from platform_core.contracts.requests import ChatMessage as CM, NormalizedChatRequest as NCR
    collab_req = NCR(
        model_alias="gemma-gpu",   # Colab GPU path
        messages=[
            CM(role="system", content=system_msg),
            CM(role="user",   content=user_content),
        ],
        stream=False,
        max_tokens=60,
        temperature=0.2,
    )
    try:
        res = await asyncio.wait_for(
            orchestrator.execute(collab_req, context=None, intelligence_context=None),
            timeout=timeout_seconds,
        )
        enriched = (res.choices[0].message.content or "").strip()
        if enriched and len(enriched) > 10:
            _low_e = enriched.lower()
            if any(m in _low_e for m in ("mini-model draft:", "caller:", "draft answer:", "reference facts:", "q intent=")):
                logger.warning("[IVR] 🤝 Collab enrich rejected (leaked internal prompt markers).")
                return mini_reply
            lang = (language or "en").lower().split("-")[0]
            if lang in ("hi", "or") and not reply_matches_language(enriched, language=lang):
                logger.info("[IVR] 🤝 Collab enrich rejected (wrong script for session language).")
                return mini_reply
            logger.info(f"[IVR] 🤝 Collaborative Gemma enrichment applied ({len(enriched)} chars).")
            return enriched
    except Exception as collab_err:
        logger.debug(f"[IVR] Collaborative enrichment skipped ({collab_err}); using mini-brain reply.")
    return mini_reply


def _needs_live_action_fallback(user_message: str, service_category: Optional[str]) -> bool:
    lower = (user_message or "").lower()
    # Digits, complaint ticket numbers, CMP codes, phone lookups can be synthesized instantly without slow LLM tool loops
    from providers.chat.ivr_mini_model import extract_complaint_identifier, extract_order_last4_digits, ivr_mini_brain
    if extract_complaint_identifier(user_message, allow_bare_digits=True) or extract_order_last4_digits(user_message, allow_bare_digits=True):
        return False
    # Informational guide questions should go straight to RAG, never live_action confirmation
    if any(k in lower for k in ("how can i apply", "how to apply", "how do i apply", "tell me", "what ", "why ", "how ", "who ", "where ", "when ", "documents required")):
        return False
    # Status checks for complaints, orders, or tickets can be synthesized instantly via RAG
    if any(k in lower for k in ("status", "check", "what is", "where is", "track", "tracking", "cmp", "ticket", "case", "phone", "mobile", "number", "स्थिति", "zero", "one", "two", "three")):
        return False
    # Complaint registration flows (intent or details) are handled instantly by ivr_mini_brain without slow LLM tool stalls
    if ivr_mini_brain._is_complaint_register_intent(lower) or any(k in lower for k in ("register a complaint", "file a complaint", "book a complaint", "दर्ज करें", "दर्ज करनी", "नया शिकायत", "new complaint", "register complaint", "register new complain", "शिकायत दर्ज", "ଅଭିଯୋଗ")):
        return False
    return any(
        k in lower
        for k in (
            "book", "invoice",
        )
    )


def _is_subhadra_specific_question(text: str) -> bool:
    """True for Subhadra asks that need curated eligibility/application guidance."""
    lower = (text or "").lower()
    if re.search(r"\b(?:complaint|ticket|cmp)\b", lower):
        return False
    explicit_subhadra = bool(
        re.search(r"\b(?:subhadra|subadra|suvadra|yojana)\b", lower)
        and re.search(
            r"\b(?:application|apply|status|track|rejected|rejection|eligible|eligibility|"
            r"aadhaar|aadhar|bank|benefit|married|age)\b",
            lower,
        )
    )
    contextual_variant = bool(
        re.search(r"\bmarried\s+woman\b.*\bapply\b", lower)
        or (
            re.search(r"\bwoman\b.*\bapply\b", lower)
            and re.search(r"\b(?:without|does not have|no)\s+(?:an?\s+)?(?:aadhaar|aadhar)\b", lower)
        )
        or (
            re.search(r"\bapply\b", lower)
            and re.search(r"\banother\s+government\s+(?:benefit|assistance|scheme)\b", lower)
        )
        or (
            re.search(r"\b(?:aadhaar|aadhar)\b", lower)
            and re.search(r"\bbank\s+account\b", lower)
            and re.search(r"\b(?:different\s+names?|name\s+mismatch|names?\s+differ)\b", lower)
        )
    )
    return explicit_subhadra or contextual_variant


def _is_service_knowledge_question(text: str) -> bool:
    """Keep clear citizen-service questions out of stale/false complaint routing."""
    lower = (text or "").lower()
    if re.search(r"\b(?:complaint|ticket|cmp|grievance)\b", lower):
        return False
    has_service = bool(
        re.search(
            r"\b(?:subhadra|yojana|aadhaar|aadhar|uidai|pan|voter|epic|form\s*[68]|"
            r"caste|income|residence|bonafide|affidavit|notary|notarisation|"
            r"power\s+of\s+attorney|poa|rental?\s+agreement)\b",
            lower,
        )
    )
    has_knowledge_shape = bool(
        re.search(
            r"\b(?:what|why|who|where|when|how|can\s+i|should\s+i|do\s+i|"
            r"used\s+for|apply|update|change|correct|mismatch|match|shift|"
            r"eligible|documents?|prepare|two\s+(?:voter\s+)?ids?)\b",
            lower,
        )
    )
    return has_service and has_knowledge_shape


class RAGFirstResponseGenerator:
    """Centralized RAG-first + Gemma response generator with groundedness validation."""

    def __init__(
        self,
        retrieval_service: Optional[HybridRetrievalService] = None,
        context_builder: Optional[ConversationContextBuilder] = None,
        answer_evaluator: Optional[AnswerEvaluator] = None,
        retrieval_evaluator: Optional[RetrievalEvaluator] = None,
    ) -> None:
        self.retrieval_service = retrieval_service or HybridRetrievalService()
        self.context_builder = context_builder or ConversationContextBuilder()
        self.answer_evaluator = answer_evaluator or AnswerEvaluator()
        self.retrieval_evaluator = retrieval_evaluator or RetrievalEvaluator()

    async def generate_response(
        self,
        user_message: str,
        conversation_history: List[ChatMessage],
        tenant_id: str,
        language: str,
        orchestrator: ChatOrchestrator,
        model_alias: str = "gemma",
        service_category: Optional[str] = None,
        service_name: str = "Customer Support",
        intelligence_context: Optional[Dict[str, Any]] = None,
        tool_output: str = "",
        required_token: Optional[str] = None,
        active_emotion: str = "neutral",
        previous_attempts: int = 0,
        timeout_seconds: float = 3.5,
        session_factory: Optional[Any] = None,
        context: Optional[TenantContext] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        authorized_customer_id: Optional[str] = None,
        call_uuid: Optional[str] = None,
        caller_number: Optional[str] = None,
        tools_require_remote: bool = False,
        _skip_compound: bool = False,
        _omit_followup: bool = False,
    ) -> GeneratedResponse:
        """Answer cache and exact guide facts first, then the full RAG/guide pipeline.

        Every normal answer gets a spoken "another question?" invite unless omitted
        (compound sub-answers) or the reply already asks for the next need.
        """
        from dataclasses import replace

        from services.ivr.jana_seva_topics import ensure_post_answer_followup

        resp = await self._generate_response_impl(
            user_message,
            conversation_history,
            tenant_id,
            language,
            orchestrator,
            model_alias=model_alias,
            service_category=service_category,
            service_name=service_name,
            intelligence_context=intelligence_context,
            tool_output=tool_output,
            required_token=required_token,
            active_emotion=active_emotion,
            previous_attempts=previous_attempts,
            timeout_seconds=timeout_seconds,
            session_factory=session_factory,
            context=context,
            tools=tools,
            authorized_customer_id=authorized_customer_id,
            call_uuid=call_uuid,
            caller_number=caller_number,
            tools_require_remote=tools_require_remote,
            _skip_compound=_skip_compound,
        )
        if _omit_followup or resp is None:
            return resp
        # Prefer this turn's topic so follow-up examples match the latest ask,
        # not a sticky previous active_topic.
        _topic = None
        try:
            from services.conversation.dialogue_state import detect_topics

            _cur = detect_topics(user_message)
            if _cur:
                _topic = _cur[0]
        except Exception:
            _topic = None
        if not _topic:
            _topics = getattr(resp, "detected_topics", None) or []
            if isinstance(_topics, (list, tuple)) and _topics:
                _topic = str(_topics[0])
        if not _topic and isinstance(intelligence_context, dict):
            _topic = intelligence_context.get("active_topic") or None
        if not _topic:
            _topic = user_message
        text = ensure_post_answer_followup(
            resp.text or "",
            language,
            source=str(getattr(resp, "source", "") or ""),
            topic=str(_topic) if _topic else None,
        )
        if text == (resp.text or ""):
            return resp
        return replace(resp, text=text)

    async def _generate_response_impl(
        self,
        user_message: str,
        conversation_history: List[ChatMessage],
        tenant_id: str,
        language: str,
        orchestrator: ChatOrchestrator,
        model_alias: str = "gemma",
        service_category: Optional[str] = None,
        service_name: str = "Customer Support",
        intelligence_context: Optional[Dict[str, Any]] = None,
        tool_output: str = "",
        required_token: Optional[str] = None,
        active_emotion: str = "neutral",
        previous_attempts: int = 0,
        timeout_seconds: float = 3.5,
        session_factory: Optional[Any] = None,
        context: Optional[TenantContext] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        authorized_customer_id: Optional[str] = None,
        call_uuid: Optional[str] = None,
        caller_number: Optional[str] = None,
        tools_require_remote: bool = False,
        _skip_compound: bool = False,
        norm_telemetry: Optional[Dict[str, Any]] = None,
    ) -> GeneratedResponse:
        """Answer cache and exact guide facts first, then the full RAG/guide pipeline."""
        t_start = time.perf_counter()
        # Off-topic (weather, sports, …) — never serve/store a wrong Jana Seva card.
        if is_off_topic_question(user_message) and not tool_output:
            from types import SimpleNamespace

            from services.knowledge.slm_mini_ivr_model import slm_mini_ivr

            logger.info(f"[IVR] 🚫 Off-topic ask call_uuid={call_uuid}: '{user_message[:80]}'")
            return GeneratedResponse(
                text=slm_mini_ivr.polite_no_coverage(language=language or "en"),
                source="off_topic",
                retrieval_eval=SimpleNamespace(tier=SimpleNamespace(value="none")),
                grounded=False,
                used_fallback=True,
                latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                abstained=True,
            )
        guide_version = ""
        cache_eligible = (
            not tool_output
            and not _is_handoff_request(user_message)
            and not _needs_live_action_fallback(user_message, service_category)
            and not _is_subhadra_specific_question(user_message)
            and is_cacheable_question(user_message)
        )
        if cache_eligible:
            try:
                from services.conversation.guide_context import get_guide

                _guide = await get_guide(tenant_id, session_factory=session_factory)
                guide_version = _guide.version if _guide is not None else ""
            except Exception as _ver_exc:  # noqa: BLE001
                logger.debug(f"[IVR] Guide version lookup skipped: {_ver_exc}")
        if guide_version:
            cached = answer_cache.get(tenant_id, guide_version, language, user_message)
            if cached:
                logger.info(f"[IVR] ♻️ Answer cache hit call_uuid={call_uuid} (from {cached[1]})")
                from types import SimpleNamespace

                return GeneratedResponse(
                    text=cached[0],
                    source="answer_cache",
                    retrieval_eval=SimpleNamespace(tier=SimpleNamespace(value="strong")),
                    grounded=True,
                    used_fallback=False,
                    latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                    cache_hit=True,
                )
            if (language or "en").split("-")[0].lower() == "en":
                if domain_packs.background_loads_enabled():
                    try:
                        await guide_profile.ensure_profile(tenant_id)
                    except Exception as _prof_exc:  # noqa: BLE001
                        logger.debug(f"[IVR] Guide profile load skipped: {_prof_exc}")
                fact = guide_profile.lookup_fact(user_message, tenant_id)
                if fact is not None:
                    from types import SimpleNamespace

                    logger.info(f"[IVR] 📌 Exact guide fact type={fact.type} section='{fact.section}' call_uuid={call_uuid}")
                    response = GeneratedResponse(
                        text=guide_profile.spoken_fact(fact),
                        source="guide_fact",
                        retrieval_eval=SimpleNamespace(tier=SimpleNamespace(value="strong")),
                        grounded=True,
                        used_fallback=False,
                        latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                    )
                    answer_cache.put(tenant_id, guide_version, language, user_message, response.text, response.source)
                    return response

        _norm_telemetry: Dict[str, Any] = {}
        response = await self._generate_uncached(
            user_message,
            conversation_history,
            tenant_id,
            language,
            orchestrator,
            model_alias=model_alias,
            service_category=service_category,
            service_name=service_name,
            intelligence_context=intelligence_context,
            tool_output=tool_output,
            required_token=required_token,
            active_emotion=active_emotion,
            previous_attempts=previous_attempts,
            timeout_seconds=timeout_seconds,
            session_factory=session_factory,
            context=context,
            tools=tools,
            authorized_customer_id=authorized_customer_id,
            call_uuid=call_uuid,
            caller_number=caller_number,
            tools_require_remote=tools_require_remote,
            norm_telemetry=_norm_telemetry,
        )
        if _norm_telemetry and isinstance(response, GeneratedResponse):
            response.normalization_attempted = bool(_norm_telemetry.get("normalization_attempted", False))
            response.normalization_skipped_reason = str(_norm_telemetry.get("normalization_skipped_reason", ""))
            response.normalization_latency_ms = float(_norm_telemetry.get("normalization_latency_ms", 0.0))
            response.normalization_changed = bool(_norm_telemetry.get("normalization_changed", False))
            response.normalization_validation_failed = bool(_norm_telemetry.get("normalization_validation_failed", False))
        if guide_version and should_store(response, user_message, tool_output=tool_output):
            answer_cache.put(tenant_id, guide_version, language, user_message, response.text, response.source)
        return response

    async def _generate_uncached(
        self,
        user_message: str,
        conversation_history: List[ChatMessage],
        tenant_id: str,
        language: str,
        orchestrator: ChatOrchestrator,
        model_alias: str = "gemma",
        service_category: Optional[str] = None,
        service_name: str = "Customer Support",
        intelligence_context: Optional[Dict[str, Any]] = None,
        tool_output: str = "",
        required_token: Optional[str] = None,
        active_emotion: str = "neutral",
        previous_attempts: int = 0,
        timeout_seconds: float = 3.5,
        session_factory: Optional[Any] = None,
        context: Optional[TenantContext] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        authorized_customer_id: Optional[str] = None,
        call_uuid: Optional[str] = None,
        caller_number: Optional[str] = None,
        tools_require_remote: bool = False,
        _skip_compound: bool = False,
        norm_telemetry: Optional[Dict[str, Any]] = None,
    ) -> GeneratedResponse:
        t_start = time.perf_counter()

        # Hard pre-check: explicit transfer / handoff requests go to a human
        # immediately. Never let RAG/Gemma fabricate a reassuring answer for
        # callers who explicitly asked to be handed over.
        if _is_handoff_request(user_message):
            from types import SimpleNamespace
            logger.info(f"[IVR] 🎧 Handoff pre-check hit for call_uuid={call_uuid}: '{user_message}'")
            handoff_text = {
                "en": "Connecting you with an agent now. Please hold on.",
                "hi": "मैं आपको अभी एजेंट से जोड़ रही हूँ। कृपया लाइन पर बने रहें।",
                "or": "ମୁଁ ଆପଣଙ୍କୁ ଏବେ ଏଜେଣ୍ଟଙ୍କ ସହ ସଂଯୋଗ କରୁଛି। ଦୟାକରି ଲାଇନରେ ରୁହନ୍ତୁ।",
            }.get(language, "Connecting you with an agent now. Please hold on.")
            return GeneratedResponse(
                text=handoff_text,
                source="human_agent",
                retrieval_eval=SimpleNamespace(tier=SimpleNamespace(value="strong")),
                grounded=True,
                used_fallback=False,
                latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                offer_transfer=True,
            )

        # Bare greeting ("hello", "hi", "namaste", etc.) — never run RAG on a greeting
        from types import SimpleNamespace
        _greet_clean = re.sub(r"[^\w\s]", "", (user_message or "").lower()).strip()
        if _greet_clean in ("hello", "hi", "hey", "namaste", "namaskar", "good morning", "good afternoon", "good evening", "हेलो", "नमस्ते", "ନମସ୍କାର"):
            _greet_replies = {
                "en": "Hello! How can I help you today?",
                "hi": "नमस्ते! बताइए, मैं आपकी क्या सहायता कर सकती हूँ?",
                "or": "ନମସ୍କାର! କୁହନ୍ତୁ, ମୁଁ ଆପଣଙ୍କୁ କିପରି ସାହାଯ୍ୟ କରିପାରିବି?",
            }
            _lang_key = (language or "en").lower().split("-")[0]
            return GeneratedResponse(
                text=_greet_replies.get(_lang_key, _greet_replies["en"]),
                source="greeting",
                retrieval_eval=SimpleNamespace(tier=SimpleNamespace(value="strong")),
                grounded=True,
                used_fallback=False,
                latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
            )

        # Menu navigation ("previous menu", "main menu", "go back")
        _low_nav = (user_message or "").lower()
        if any(p in _low_nav for p in ("previous menu", "main menu", "man menu", "go back", "back to menu")):
            _nav_replies = {
                "en": "Sure! I can help with support questions from our knowledge base, register a complaint, or check your complaint status. Please tell me how I can help, or press 9 to speak with a representative.",
                "hi": "बिल्कुल! मैं ज्ञान आधार से सहायता संबंधी सवालों में मदद कर सकती हूँ, शिकायत दर्ज कर सकती हूँ, या शिकायत की स्थिति बता सकती हूँ। कृपया बताइए मैं कैसे मदद करूँ, या प्रतिनिधि से बात के लिए 9 दबाएँ।",
                "or": "ନିଶ୍ଚିତ! ମୁଁ ଜ୍ଞାନ ଆଧାରରୁ ସହାୟତା ପ୍ରଶ୍ନ, ଅଭିଯୋଗ ପଞ୍ଜୀକରଣ, କିମ୍ବା ଅଭିଯୋଗ ସ୍ଥିତି ଯାଞ୍ଚରେ ସାହାଯ୍ୟ କରିପାରିବି। ଦୟାକରି କୁହନ୍ତୁ ମୁଁ କିପରି ସାହାଯ୍ୟ କରିବି, କିମ୍ବା ପ୍ରତିନିଧି ପାଇଁ 9 ଦବାନ୍ତୁ।",
            }
            _lang_key = (language or "en").lower().split("-")[0]
            return GeneratedResponse(
                text=_nav_replies.get(_lang_key, _nav_replies["en"]),
                source="menu_navigation",
                retrieval_eval=SimpleNamespace(tier=SimpleNamespace(value="strong")),
                grounded=True,
                used_fallback=False,
                latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
            )

        # Feature-flagged live ParallelVoiceOrchestrator (Tier 1 KB direct + clarification gates)
        if os.getenv("ENABLE_PARALLEL_VOICE_ORCHESTRATOR", "true").lower() in ("1", "true", "yes"):
            try:
                from orchestration.voice_agents import ParallelVoiceOrchestrator
                _pvo = getattr(self, "_parallel_voice_orch", None)
                if _pvo is None:
                    _pvo = ParallelVoiceOrchestrator()
                    self._parallel_voice_orch = _pvo
                _orch_res = await _pvo.orchestrate(user_message or "", language=language or "en")
                if _orch_res.tier in ("tier1_kb_direct", "tier1_clarify") and _orch_res.text and _orch_res.script_ok:
                    logger.info(
                        "[IVR] ⚡ ParallelVoiceOrchestrator hit tier=%s src=%s cat=%s %.2fms",
                        _orch_res.tier, _orch_res.source, _orch_res.response_category, _orch_res.total_ms,
                    )
                    return GeneratedResponse(
                        text=_orch_res.text,
                        source=_orch_res.source,
                        retrieval_eval=SimpleNamespace(tier=SimpleNamespace(value="strong")),
                        grounded=True,
                        used_fallback=False,
                        latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                    )
            except Exception as _pvo_exc:
                logger.debug("[IVR] ParallelVoiceOrchestrator skipped: %s", _pvo_exc)

        # Complaint cycle FIRST — before SLM meta soft-acks ("okay"/"thanks") which would
        # otherwise exit the "please describe the issue" wait and drop the registration.
        try:
            from providers.chat.ivr_mini_model import AUTONOMOUS_KNOWLEDGE, ivr_mini_brain

            _low_c = (user_message or "").lower()
            _intel_c = intelligence_context if isinstance(intelligence_context, dict) else {}
            # An explicit Subhadra application/status/rejection ask starts a scheme
            # knowledge turn even if a classifier or prior turn left complaint state set.
            _is_subhadra_application_ask = _is_subhadra_specific_question(_low_c)
            _is_service_ask = _is_service_knowledge_question(_low_c)
            _in_complaint = not (_is_subhadra_application_ask or _is_service_ask) and (
                ivr_mini_brain._is_complaint_register_intent(_low_c)
                or ivr_mini_brain._is_complaint_status_intent(_low_c)
                or ivr_mini_brain._was_asked_for_complaint_description(conversation_history)
                or ivr_mini_brain._was_asked_for_complaint_id(conversation_history)
                or bool(_intel_c.get("awaiting_complaint_slots"))
                or bool(service_category and "complaint" in str(service_category).lower())
            )
            if _in_complaint:
                from types import SimpleNamespace

                if ivr_mini_brain._was_asked_for_complaint_description(conversation_history):
                    _guide_kws = (
                        "subhadra", "legal", "affidavit", "notar", "will", "power of attorney", "agreement",
                        "caste", "income", "aadhaar", "aadhar", "uidai", "pan", "bonafide", "bona fide",
                        "residence", "domicile", "voter", "epic", "banking", "bank", "pdf", "photo", "resize",
                        "certificate", "scheme", "application", "apply", "portal", "edistrict", "jana seva",
                        "janaseva", "helpline", "document", "status", "fee", "kendra", "csc",
                        "सुभद्रा", "जाति", "आय", "आधार", "पैन", "निवास", "मतदाता", "प्रमाणपत्र", "योजना",
                        "ସୁଭଦ୍ରା", "ଜାତି", "ଆୟ", "ଆଧାର", "ପ୍ୟାନ୍", "ବାସିନ୍ଦା", "ଭୋଟର", "ପ୍ରମାଣପତ୍ର", "ଯୋଜନା",
                    )
                    if not any(kw in _low_c for kw in _guide_kws):
                        _off_topic_cmp = {
                            "en": "This complaint is not related to the helpline. If you want, I can connect you to an agent for further enquiry or information. Please say yes, or press 9.",
                            "hi": "यह शिकायत हेल्पलाइन से संबंधित नहीं है। यदि आप चाहें, तो मैं आपको अधिक जानकारी के लिए एजेंट से जोड़ सकती हूँ। कृपया हाँ कहें या 9 दबाएँ।",
                            "or": "ଏହି ଅଭିଯୋଗ ହେଲ୍ପଲାଇନ୍ ସହିତ ସମ୍ପର୍କିତ ନୁହେଁ। ଯଦି ଆପଣ ଚାହାଁନ୍ତି, ଅଧିକ ସୂଚନା ପାଇଁ ମୁଁ ଆପଣଙ୍କୁ ଏଜେଣ୍ଟଙ୍କ ସହିତ ସଂଯୋଗ କରିପାରିବି। ଦୟାକରି ହଁ କୁହନ୍ତୁ କିମ୍ବା 9 ଦବାନ୍ତୁ।",
                        }
                        _lk = (language or "en").lower().split("-")[0]
                        return GeneratedResponse(
                            text=_off_topic_cmp.get(_lk, _off_topic_cmp["en"]),
                            source="complaint_out_of_scope",
                            retrieval_eval=SimpleNamespace(tier=SimpleNamespace(value="weak")),
                            grounded=False,
                            used_fallback=True,
                            offer_transfer=True,
                            latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                        )

                complaint_reply = ivr_mini_brain.synthesize(
                    user_query=user_message,
                    messages=conversation_history,
                    rag_context="",
                    language=language,
                    service_category=service_category or "complaint",
                    intelligence_context=intelligence_context,
                    caller_phone=caller_number,
                    call_uuid=call_uuid,
                )
                generic_fb = AUTONOMOUS_KNOWLEDGE["fallback"].get(
                    language, AUTONOMOUS_KNOWLEDGE["fallback"]["en"]
                )
                if complaint_reply and complaint_reply.strip() and complaint_reply.strip() != generic_fb:
                    logger.info(
                        f"[IVR] 🎫 Complaint cycle hit call_uuid={call_uuid}: '{user_message[:80]}'"
                    )
                    return GeneratedResponse(
                        text=complaint_reply.strip(),
                        source="complaint_cycle",
                        retrieval_eval=SimpleNamespace(tier=SimpleNamespace(value="strong")),
                        grounded=True,
                        used_fallback=False,
                        latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                    )
        except Exception as _cmp_exc:
            logger.debug(f"[IVR] Complaint cycle short-circuit skipped: {_cmp_exc}")

        # Dynamic meta-intent check via our own trained SLM Mini IVR model
        # (greeting, "who are you?", "what can you do?") — 100% driven by the ingested data.
        # Skip for multi-part compounds so guarantee/thanks meta cannot swallow sibling asks.
        try:
            from services.knowledge.slm_mini_ivr_model import slm_mini_ivr

            _meta_subs = split_subquestions(user_message)
            if len(_meta_subs) < 2:
                meta_ans = slm_mini_ivr.answer_meta(
                    user_message,
                    language=language,
                    conversation_history=conversation_history,
                )
                if meta_ans is not None:
                    from types import SimpleNamespace

                    return GeneratedResponse(
                        text=meta_ans.text,
                        source="slm_mini_ivr_meta",
                        retrieval_eval=SimpleNamespace(tier=SimpleNamespace(value="strong")),
                        grounded=True,
                        used_fallback=False,
                        latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                    )
        except Exception as _meta_exc:
            logger.debug(f"[IVR] SLM meta check skipped: {_meta_exc}")

        # Native curated overview for hi/or (CAG language fidelity) before RAG/abstention.
        try:
            from types import SimpleNamespace

            from services.conversation.multilang_ivr import curated_i18n_for_query, reply_matches_language

            _lang0 = (language or "en").lower().split("-")[0]
            if _lang0 in ("hi", "or") and not tool_output:
                _i18n = curated_i18n_for_query(user_message, language=_lang0)
                if _i18n and reply_matches_language(_i18n, language=_lang0):
                    logger.info(
                        f"[IVR] 🌐 Curated i18n overview for lang={_lang0} call_uuid={call_uuid}"
                    )
                    return GeneratedResponse(
                        text=_i18n,
                        source="cag_rag_hybrid",
                        retrieval_eval=SimpleNamespace(tier=SimpleNamespace(value="curated")),
                        grounded=True,
                        used_fallback=False,
                        latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                    )
        except Exception as _i18n_exc:
            logger.debug(f"[IVR] Curated i18n overview skipped: {_i18n_exc}")

        # Task 21321 — preserve exact STT text; never overwrite original_transcript.
        original_transcript = (user_message or "").strip()
        _norm_reason = ""
        _detected_topics: Optional[List[str]] = None

        # Optional LLM polish is applied only to a working copy and never replaces the original.
        _norm_telemetry: Dict[str, Any] = norm_telemetry if isinstance(norm_telemetry, dict) else {}
        _stt_conf: Optional[float] = None
        if isinstance(intelligence_context, dict):
            if intelligence_context.get("transcript_confidence") is not None:
                try:
                    _stt_conf = float(intelligence_context["transcript_confidence"])
                except (TypeError, ValueError):
                    _stt_conf = None
            elif intelligence_context.get("transcript_quality") == "high":
                _stt_conf = 0.85
        _ollama_working = await normalize_stt_with_ollama(
            user_message,
            language=language,
            transcript_confidence=_stt_conf,
            telemetry=_norm_telemetry,
        )

        if _is_garbled_stt(original_transcript) and _is_garbled_stt(_ollama_working):
            from types import SimpleNamespace
            from telephony.ivr_prompts import CLARIFICATION_PROMPT, get_voice_prompt

            logger.info(f"[IVR] ❓ Garbled STT detected ({original_transcript!r}) — asking for clarification.")
            return GeneratedResponse(
                text=get_voice_prompt(CLARIFICATION_PROMPT, language),
                source="stt_clarification",
                retrieval_eval=SimpleNamespace(tier=SimpleNamespace(value="low")),
                grounded=False,
                used_fallback=True,
                latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                original_transcript=original_transcript,
                normalized_transcript=original_transcript,
                normalization_reason="garbled_stt",
            )

        # Deterministic confirmation / continue resolution (Task 21319).
        # Affirmatives must resolve against pending informational state — never
        # invent a submission action and never loop the same confirmation.
        from services.conversation.dialogue_state import (
            PendingInfoOffer,
            answer_service_comparison,
            expand_short_followup,
            is_affirmative,
            is_negative,
            resume_query_for_pending,
        )
        from services.conversation.stt_interpretation import (
            PendingClarification,
            clarification_resume_query,
            interpret_utterance,
            make_pending_clarification,
            resolve_clarification_reply,
        )

        _intel = intelligence_context or {}
        _pending = PendingInfoOffer.from_dict(_intel.get("pending_info") if isinstance(_intel, dict) else None)
        _pending_clar = PendingClarification.from_dict(
            _intel.get("pending_clarification") if isinstance(_intel, dict) else None
        )
        _active_topic = (_intel.get("active_topic") if isinstance(_intel, dict) else None) or None
        _last_user_query = (_intel.get("last_user_query") if isinstance(_intel, dict) else None) or None
        _compound_topics = dict(_intel.get("compound_topics") or {}) if isinstance(_intel, dict) else {}

        # Voice-test / paths without dialogue state: recover topic from recent user turns
        if (not _active_topic or not _last_user_query) and conversation_history:
            from services.conversation.dialogue_state import detect_topics as _detect_topics_hist

            for _m in reversed(list(conversation_history)):
                _role = getattr(_m, "role", None)
                if _role is None and isinstance(_m, dict):
                    _role = _m.get("role")
                if str(_role or "") != "user":
                    continue
                _content = getattr(_m, "content", None)
                if _content is None and isinstance(_m, dict):
                    _content = _m.get("content")
                _content_s = str(_content or "").strip()
                if not _content_s:
                    continue
                if not _last_user_query:
                    _last_user_query = _content_s
                if not _active_topic:
                    _found = _detect_topics_hist(_content_s)
                    if _found:
                        _active_topic = _found[0]
                if _active_topic and _last_user_query:
                    break

        # Resolve STT service-name clarification before pending-info / RAG.
        if _pending_clar is not None and _pending_clar.is_active():
            action, topic, detail = resolve_clarification_reply(original_transcript, _pending_clar)
            from types import SimpleNamespace

            if action in ("confirm", "correct") and topic:
                resume_q = clarification_resume_query(topic, _pending_clar.original_transcript)
                nested_intel = dict(_intel)
                nested_intel["pending_clarification"] = None
                nested_intel["pending_clarification_resolved"] = {
                    "action_id": _pending_clar.action_id,
                    "status": action,
                    "topic": topic,
                    "detail": detail,
                }
                nested_intel["active_topic"] = topic
                logger.info(
                    f"[IVR] ✅ STT clarification {action} call_uuid={call_uuid} "
                    f"topic={topic!r} original={_pending_clar.original_transcript!r}"
                )
                return await self._generate_uncached(
                    resume_q,
                    conversation_history,
                    tenant_id,
                    language,
                    orchestrator,
                    model_alias=model_alias,
                    service_category=service_category,
                    service_name=service_name,
                    intelligence_context=nested_intel,
                    tool_output=tool_output,
                    required_token=required_token,
                    active_emotion=active_emotion,
                    previous_attempts=previous_attempts,
                    timeout_seconds=timeout_seconds,
                    session_factory=session_factory,
                    context=context,
                    tools=tools,
                    authorized_customer_id=authorized_customer_id,
                    call_uuid=call_uuid,
                    caller_number=caller_number,
                    tools_require_remote=tools_require_remote,
                    _skip_compound=_skip_compound,
                )
            if action == "reject":
                return GeneratedResponse(
                    text="No problem. Which service or certificate did you mean?",
                    source="stt_clarification_rejected",
                    retrieval_eval=SimpleNamespace(tier=SimpleNamespace(value="strong")),
                    grounded=True,
                    used_fallback=False,
                    latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                    original_transcript=original_transcript,
                    normalized_transcript=original_transcript,
                    pending_clarification=None,
                    normalization_reason="clarification_rejected",
                )
            # Unclear reply while clarification pending — re-ask briefly.
            return GeneratedResponse(
                text=_pending_clar.prompt,
                source="stt_clarification_repeat",
                retrieval_eval=SimpleNamespace(tier=SimpleNamespace(value="strong")),
                grounded=True,
                used_fallback=False,
                latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                original_transcript=original_transcript,
                normalized_transcript=original_transcript,
                pending_clarification=_pending_clar.to_dict(),
                normalization_reason="clarification_unresolved",
            )

        # Contextual STT interpretation (deterministic). Prefer this over silent LLM rewrites.
        _interp = interpret_utterance(
            original_transcript,
            active_topic=_active_topic,
            language=language,
            compound_topics=_compound_topics,
            call_uuid=call_uuid or "unknown",
            turn_id=int((_intel.get("turn_id") if isinstance(_intel, dict) else 0) or 0),
        )
        if _interp.needs_clarification and _interp.clarification_prompt:
            from types import SimpleNamespace

            pending_clar = make_pending_clarification(
                _interp,
                call_uuid=call_uuid or "unknown",
                turn_id=int((_intel.get("turn_id") if isinstance(_intel, dict) else 0) or 0),
            )
            logger.info(
                f"[IVR] ❓ STT clarification call_uuid={call_uuid} "
                f"original={original_transcript!r} reason={_interp.normalization_reason}"
            )
            return GeneratedResponse(
                text=_interp.clarification_prompt,
                source="stt_service_clarification",
                retrieval_eval=SimpleNamespace(tier=SimpleNamespace(value="strong")),
                grounded=True,
                used_fallback=False,
                latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                original_transcript=original_transcript,
                normalized_transcript=_interp.normalized_transcript,
                retrieval_query=_interp.retrieval_query,
                detected_topics=list(_interp.detected_topics),
                normalization_reason=_interp.normalization_reason,
                pending_clarification=pending_clar.to_dict() if pending_clar else None,
            )

        # Working message for routing/retrieval — original remains immutable above.
        # Prefer multilang English retrieval_query for search/SLM; keep normalized for display/audit.
        user_message = _interp.normalized_transcript or original_transcript
        _retrieval_pref = (_interp.retrieval_query or "").strip() or user_message
        _norm_reason = _interp.normalization_reason
        _detected_topics = list(_interp.detected_topics)

        if is_affirmative(user_message):
            from types import SimpleNamespace

            if _pending is not None and _pending.is_active():
                resume_q = resume_query_for_pending(_pending)
                logger.info(
                    f"[IVR] ✅ Pending-info confirm call_uuid={call_uuid} "
                    f"action_id={_pending.action_id} -> resume_q={resume_q!r}"
                )
                # Clear pending in the nested call so we do not re-enter affirm branch.
                nested_intel = dict(_intel)
                nested_intel["pending_info"] = None
                nested_intel["pending_info_resolved"] = {
                    "action_id": _pending.action_id,
                    "status": "confirmed",
                    "topic": _pending.topic,
                }
                nested_intel["active_topic"] = _pending.topic or _active_topic
                return await self._generate_uncached(
                    resume_q,
                    conversation_history,
                    tenant_id,
                    language,
                    orchestrator,
                    model_alias=model_alias,
                    service_category=service_category,
                    service_name=service_name,
                    intelligence_context=nested_intel,
                    tool_output=tool_output,
                    required_token=required_token,
                    active_emotion=active_emotion,
                    previous_attempts=previous_attempts,
                    timeout_seconds=timeout_seconds,
                    session_factory=session_factory,
                    context=context,
                    tools=tools,
                    authorized_customer_id=authorized_customer_id,
                    call_uuid=call_uuid,
                    caller_number=caller_number,
                    tools_require_remote=tools_require_remote,
                    _skip_compound=_skip_compound,
                )
            if _active_topic:
                resume_q = f"Please continue explaining {_active_topic}, including eligibility, documents, and application steps."
                nested_intel = dict(_intel)
                nested_intel["pending_info"] = None
                return await self._generate_uncached(
                    resume_q,
                    conversation_history,
                    tenant_id,
                    language,
                    orchestrator,
                    model_alias=model_alias,
                    service_category=service_category,
                    service_name=service_name,
                    intelligence_context=nested_intel,
                    tool_output="",
                    required_token=required_token,
                    active_emotion=active_emotion,
                    previous_attempts=previous_attempts,
                    timeout_seconds=timeout_seconds,
                    session_factory=session_factory,
                    context=context,
                    tools=None,
                    authorized_customer_id=authorized_customer_id,
                    call_uuid=call_uuid,
                    caller_number=caller_number,
                    tools_require_remote=False,
                    _skip_compound=True,
                )
            return GeneratedResponse(
                text=(
                    "Could you clarify what you would like me to continue with — "
                    "for example eligibility, required documents, or application steps for a specific service?"
                ),
                source="confirmation_clarification",
                retrieval_eval=SimpleNamespace(tier=SimpleNamespace(value="strong")),
                grounded=True,
                used_fallback=False,
                latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
            )

        if is_negative(user_message):
            from types import SimpleNamespace

            return GeneratedResponse(
                text="No problem. What else can I help you with today?",
                source="confirmation_declined",
                retrieval_eval=SimpleNamespace(tier=SimpleNamespace(value="strong")),
                grounded=True,
                used_fallback=False,
                latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
            )

        # Bind short follow-ups to the active topic before retrieval.
        # Keep _retrieval_pref in sync — SLM/RAG search_query is built from it, not user_message.
        _expanded = expand_short_followup(user_message, _active_topic, _last_user_query)
        if _expanded and _expanded.strip().lower() != (user_message or "").strip().lower():
            logger.info(f"[IVR] 🔗 Follow-up expanded call_uuid={call_uuid}: {user_message!r} -> {_expanded!r}")
            user_message = _expanded
            _retrieval_pref = _expanded

            # Retrieval-first fast path: check ParallelVoiceOrchestrator on the expanded follow-up
            # BEFORE running expensive duplicate pgvector cosine searches (~5.1s saved on direct hits).
            if os.getenv("ENABLE_PARALLEL_VOICE_ORCHESTRATOR", "true").lower() in ("1", "true", "yes"):
                try:
                    from orchestration.voice_agents import ParallelVoiceOrchestrator
                    _pvo = getattr(self, "_parallel_voice_orch", None)
                    if _pvo is None:
                        _pvo = ParallelVoiceOrchestrator()
                        self._parallel_voice_orch = _pvo
                    _orch_exp = await _pvo.orchestrate(user_message, language=language or "en")
                    if _orch_exp.tier in ("tier1_kb_direct", "tier1_clarify") and _orch_exp.text and _orch_exp.script_ok:
                        logger.info(
                            "[IVR] ⚡ Retrieval-first expanded hit tier=%s src=%s %.2fms (pgvector skipped)",
                            _orch_exp.tier, _orch_exp.source, _orch_exp.total_ms,
                        )
                        return GeneratedResponse(
                            text=_orch_exp.text,
                            source=_orch_exp.source,
                            retrieval_eval=SimpleNamespace(tier=SimpleNamespace(value="strong")),
                            grounded=True,
                            used_fallback=False,
                            latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                        )
                except Exception as _pvo_exp_exc:
                    logger.debug("[IVR] Expanded ParallelVoiceOrchestrator skipped: %s", _pvo_exp_exc)

        _cache_key = f"{tenant_id}:{language}:{user_message.strip().lower()}"
        _cached = _SEMANTIC_CACHE.get(_cache_key)
        if _cached and (time.monotonic() - _cached[0]) < _SEMANTIC_CACHE_TTL_SECONDS and not tool_output:
            # Task 21322: semantic cache must not bypass evidence validation.
            logger.info(
                f"[IVR] ⏭ Semantic cache skipped for evidence-bound answering ({user_message!r})"
            )

        # Fast service-overview check for "what schemes/services are available"
        from services.conversation.dialogue_state import is_service_overview_question

        _q_low = user_message.lower().replace("'s", "s").replace("'", "")
        if is_service_overview_question(user_message) or any(
            kw in _q_low
            for kw in (
                "schemes available",
                "scheme available",
                "scheme is available",
                "what schemes",
                "what scheme",
                "which schemes",
                "which scheme",
                "services available",
                "what services",
                "which services",
                "list of services",
                "list of schemes",
            )
        ):
            from types import SimpleNamespace

            return GeneratedResponse(
                text=(
                    "We provide support for Subhadra Scheme, Legal Documents, Caste Certificate, "
                    "Income Certificate, Residence Certificate, Bonafide Certificate, Aadhaar Card, "
                    "PAN Card, and Voter ID. Which service would you like help with?"
                ),
                source="slm_service_overview",
                retrieval_eval=SimpleNamespace(tier=SimpleNamespace(value="strong")),
                grounded=True,
                used_fallback=False,
                latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
            )

        _cmp = answer_service_comparison(user_message)
        if _cmp:
            from types import SimpleNamespace

            return GeneratedResponse(
                text=_cmp,
                source="service_comparison",
                retrieval_eval=SimpleNamespace(tier=SimpleNamespace(value="strong")),
                grounded=True,
                used_fallback=False,
                latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
            )

        # Compound/multi-question dispatch: callers often ask many questions in
        # one breath ("multiple question, interrelative, one breath"). Split and
        # answer EVERY subquestion (batched, grounded) instead of answering only
        # the last (or first) one.
        _subs = split_subquestions(user_message)
        _guide_fits: Optional[bool] = None
        try:
            from services.conversation.guide_context import get_guide, guide_budget_tokens

            _guide = await get_guide(tenant_id, session_factory=session_factory)
            if _guide is not None:
                _guide_fits = _guide.tokens <= guide_budget_tokens(_guide_model_alias())
        except Exception as _fit_exc:  # noqa: BLE001
            logger.debug(f"[IVR] Guide budget check skipped: {_fit_exc}")
        _agent_plan = plan_ivr_turn(
            user_message,
            conversation_history,
            language=language,
            service_category=service_category,
            tool_output=tool_output,
            tools=tools,
            subquestions=_subs,
            action_intent=_needs_live_action_fallback(user_message, service_category),
            guide_fits_budget=_guide_fits,
        )
        logger.info(
            f"[IVR] 🧭 Agent plan call_uuid={call_uuid} intent={_agent_plan.intent} "
            f"passes={_agent_plan.max_retrieval_passes} queries={len(_agent_plan.retrieval_queries)} "
            f"full_guide={_agent_plan.use_full_guide} sections={_agent_plan.use_section_context} "
            f"rationale={_agent_plan.rationale}"
        )

        # Synonymous same-topic aspects ("who may apply" + "eligibility") collapse to one
        # ask — skip the compound path so curated SLM answers in ~tens of ms.
        if len(_subs) >= 2 and not _skip_compound:
            _collapsed = _prepare_compound_subs(_subs, active_topic=_active_topic)
            if len(_collapsed) == 1:
                user_message = _collapsed[0]
                _retrieval_pref = _collapsed[0]
                _subs = _collapsed
            elif _collapsed:
                _subs = _collapsed
        if len(_subs) >= 2 and not _skip_compound:
            from types import SimpleNamespace
            logger.info(f"[IVR] ❓ Compound question ({len(_subs)} subquestions) for call_uuid={call_uuid}")
            try:
                _answers = await _answer_compound(
                    self, _subs,
                    tenant_id=tenant_id, service_category=service_category,
                    session_factory=session_factory, language=language,
                    orchestrator=orchestrator, call_uuid=call_uuid,
                    active_topic=_active_topic,
                )
                if _answers and _answers[0].strip():
                    return GeneratedResponse(
                        text=_answers[0],
                        source="compound",
                        retrieval_eval=SimpleNamespace(tier=SimpleNamespace(value="partial")),
                        grounded=True,
                        used_fallback=False,
                        latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                    )
            except Exception as _compound_exc:
                logger.warning(f"[IVR] Compound answer failed ({_compound_exc}) — falling back to single-question path.")

        # Sanitize noisy Whisper transcript with Gemma only if explicitly enabled (off by default for <20ms latency)
        if os.getenv("IVR_GEMMA_SANITIZE_QUERY", "false").lower() in ("1", "true", "yes"):
            user_message = await _sanitize_caller_query_with_gemma(user_message, orchestrator, timeout_seconds=1.2)

        # Context-expand follow-up questions before RAG retrieval using dialogue history.
        # Prefer the (possibly topic-bound) user_message so we do not re-pollute intent by
        # concatenating a prior "who can apply..." turn onto an already-expanded apply/amount ask.
        search_query = expand_retrieval_query(_retrieval_pref or user_message)
        if conversation_history and "dark card" in search_query.lower():
            recent_txt = " ".join(str(getattr(m, "content", m)) for m in conversation_history[-4:]).lower()
            if "aadhaar" in recent_txt:
                search_query = re.sub(r"(?i)\bdark\s+card\b", "Aadhaar card", search_query)
        if conversation_history and len(conversation_history) >= 2:
            lower_msg = (search_query or "").lower()
            already_bound = bool(
                re.search(
                    r"\b(subhadra|aadhaar|aadhar|pan|caste|income|residence|bonafide|voter|legal)\b",
                    lower_msg,
                )
            )
            is_short_followup = (not already_bound) and len(lower_msg.split()) <= 6 and any(
                w in lower_msg
                for w in ("apply", "process", "procedure", "how to", "eligibility", "document", "documents", "how much", "kitna", "kaise", "where", "when")
            )
            if is_short_followup:
                prev_user_turns = [
                    str(getattr(m, "content", "") or "").strip()
                    for m in conversation_history[-6:]
                    if getattr(m, "role", None) == "user"
                ]
                if prev_user_turns:
                    # Append topic entity words only — not the full prior WH question.
                    from services.knowledge.slm_mini_ivr_model import _service_entities as _ents_for_bind

                    prior = prev_user_turns[-1][:120]
                    ents = _ents_for_bind(prior)
                    if ents:
                        search_query = f"{search_query} {' '.join(sorted(ents))}".strip()
                    else:
                        search_query = f"{search_query} {prior}".strip()

        # Instant curated SLM path FIRST (voice-test parity): guide-faithful catalog
        # before Full-guide Gemma, which otherwise returns vague paraphrases (~30s).
        _session_lang = (language or "en").lower().split("-")[0]
        _fast_slm_enabled = os.getenv("IVR_CURATED_SLM_FASTPATH", "true").lower() in ("1", "true", "yes")
        if _fast_slm_enabled and not tool_output:
            try:
                from services.knowledge.slm_mini_ivr_model import slm_mini_ivr
                from services.knowledge.answer_grounding import to_voice_friendly
                from services.conversation.multilang_ivr import (
                    detect_ivr_language,
                    localize_spoken_answer,
                    reply_matches_language,
                )

                _min_conf = 0.42 if _session_lang in ("hi", "or") else 0.55
                _fast = slm_mini_ivr.answer(
                    search_query,
                    conversation_history=conversation_history,
                    language=_session_lang,
                    min_confidence=0.40 if _session_lang in ("hi", "or") else 0.42,
                    preferred_category=service_category,
                )
                _fast_src = str(getattr(_fast, "source", "") or "")
                _fast_ok_src = _fast_src in (
                    "slm_curated_guide",
                    "slm_meta",
                    "slm_meta_repeat",
                )
                if (
                    _fast is not None
                    and _fast.text
                    and _fast_ok_src
                    and float(_fast.confidence or 0) >= (_min_conf if _fast_src == "slm_curated_guide" else 0.9)
                ):
                    from services.knowledge.answer_grounding import with_agent_transfer_offer
                    from services.knowledge.slm_mini_ivr_model import _detect_intent

                    reply_lang = _session_lang if _session_lang in ("hi", "or", "en") else detect_ivr_language(
                        user_message, fallback=language
                    )
                    spoken = to_voice_friendly(_fast.text, query=search_query)
                    spoken = localize_spoken_answer(spoken, language=reply_lang)
                    if reply_lang in ("hi", "or") and not reply_matches_language(spoken, language=reply_lang):
                        spoken = await _force_reply_language(
                            spoken,
                            query=search_query,
                            language=reply_lang,
                            evidence=spoken,
                            orchestrator=orchestrator,
                        )
                    # If still English for a Hindi/Odia session, fall through to CAG+RAG hybrid
                    if reply_lang in ("hi", "or") and not reply_matches_language(spoken, language=reply_lang):
                        logger.info(
                            f"[IVR] Curated SLM English-only for lang={reply_lang}; continuing to CAG+RAG."
                        )
                    else:
                        _intent = _detect_intent(search_query)
                        _low = spoken.lower()
                        _offer = (
                            _intent in {"fee", "processing"}
                            or "does not specify" in _low
                            or "does not promise" in _low
                            or "don't have" in _low
                            or "do not have" in _low
                            or "शुल्क" in spoken
                            or "ଶୁଳ୍କ" in spoken
                            or "जानकारी नहीं" in spoken
                            or "ଜ୍ଞାନ ନାହିଁ" in spoken
                        )
                        if _offer and _fast_src == "slm_curated_guide":
                            spoken = with_agent_transfer_offer(spoken, language=reply_lang)
                        logger.info(
                            f"[IVR] ⚡ Curated SLM fast-path (conf={_fast.confidence}, lang={reply_lang}, "
                            f"q='{( _fast.matched_question or search_query)[:50]}')"
                        )
                        return GeneratedResponse(
                            text=spoken,
                            source=(
                                "slm_mini_ivr_meta"
                                if _fast_src.startswith("slm_meta")
                                else "slm_curated_guide"
                            ),
                            retrieval_eval=SimpleNamespace(tier=SimpleNamespace(value="curated")),
                            grounded=True,
                            used_fallback=False,
                            latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                            offer_transfer=_offer if _fast_src == "slm_curated_guide" else False,
                        )
            except Exception as _fast_exc:
                logger.debug(f"[IVR] Curated SLM fast-path skipped: {_fast_exc}")

        # Full-guide Gemma only after curated SLM miss (optional; often disabled in .env).
        if (
            os.getenv("IVR_FULL_GUIDE_GEMMA_ENABLED", "true").lower() in ("1", "true", "yes")
            and _agent_plan.use_full_guide
            and not tool_output
            and not _needs_live_action_fallback(user_message, service_category)
        ):
            try:
                _guide_questions = _subs if len(_subs) >= 2 else [user_message]
                guide_reply = await _answer_with_complete_guide_gemma(
                    tenant_id,
                    _guide_questions,
                    language=language,
                    orchestrator=orchestrator,
                    conversation_history=conversation_history,
                    session_factory=session_factory,
                )
                if guide_reply:
                    from types import SimpleNamespace

                    from services.knowledge.answer_grounding import to_voice_friendly

                    spoken = to_voice_friendly(guide_reply, query=user_message, evidence_text=guide_reply)
                    if (language or "").lower().split("-")[0] in ("hi", "or"):
                        spoken = await _force_reply_language(
                            spoken,
                            query=user_message,
                            language=language,
                            evidence=guide_reply,
                            orchestrator=orchestrator,
                        )
                    return GeneratedResponse(
                        text=spoken,
                        source="full_guide_gemma",
                        retrieval_eval=SimpleNamespace(tier=SimpleNamespace(value="strong")),
                        grounded=True,
                        used_fallback=False,
                        latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                    )
            except Exception as _guide_exc:  # noqa: BLE001
                logger.warning(f"[IVR] Full-guide Gemma path failed ({_guide_exc}); falling back to RAG/SLM.")

        # Only Jana Seva topic keys get retrieval affinity; ignore crop_soil / other leftovers.
        try:
            from services.ivr.jana_seva_topics import JANA_SEVA_SERVICE_KEYS

            _pref_cat = service_category if (service_category or "") in JANA_SEVA_SERVICE_KEYS else None
        except Exception:
            _pref_cat = service_category

        # 1 & 2. Retrieve relevant knowledge and evaluate retrieval confidence.
        # Agentic RAG: the planner may trigger one focused second retrieval pass
        # when the first pass is only partial/none and the voice time budget allows.
        retrieved: RetrievedContext = await self.retrieval_service.search(
            query=search_query,
            tenant_id=tenant_id,
            top_k=_agent_plan.top_k,
            preferred_category=_pref_cat,
            session_factory=session_factory,
        )
        if (
            _agent_plan.max_retrieval_passes > 1
            and should_refine_retrieval(retrieved, tool_output=tool_output, action_intent=_agent_plan.needs_live_action)
            and ((time.perf_counter() - t_start) * 1000.0) < float(os.getenv("IVR_AGENTIC_RAG_TIME_BUDGET_MS", "2500"))
        ):
            for refine_q in refinement_queries(search_query, retrieved, _dominant_section(retrieved)):
                logger.info(f"[IVR] 🔁 Agent retrieval refinement call_uuid={call_uuid} q='{refine_q[:80]}'")
                extra = await self.retrieval_service.search(
                    query=refine_q,
                    tenant_id=tenant_id,
                    top_k=_agent_plan.top_k,
                    preferred_category=_pref_cat,
                    session_factory=session_factory,
                )
                merged = merge_retrieved(retrieved, extra, top_k=_agent_plan.top_k)
                if len(merged.chunk_texts) > len(retrieved.chunk_texts) or merged.evaluation.top_score > retrieved.evaluation.top_score:
                    retrieved = merged
                    logger.info(
                        f"[IVR] 🧭 Agent merged retrieval tier={retrieved.evaluation.tier.value} "
                        f"score={retrieved.evaluation.top_score:.3f} chunks={len(retrieved.chunk_texts)}"
                    )
                break
        # Large guide: answer from the retrieved sections + guide map instead of the whole guide.
        if (
            _agent_plan.use_section_context
            and not tool_output
            and os.getenv("IVR_FULL_GUIDE_GEMMA_ENABLED", "true").lower() in ("1", "true", "yes")
        ):
            try:
                _section_out = await _answer_with_guide_context(
                    tenant_id,
                    _subs if len(_subs) >= 2 else [user_message],
                    language=language,
                    orchestrator=orchestrator,
                    conversation_history=conversation_history,
                    session_factory=session_factory,
                    timeout_seconds=float(os.getenv("IVR_SECTION_CONTEXT_TIMEOUT_SECONDS", "25")),
                    retrieved=retrieved,
                    allow_sections=True,
                )
                if _section_out:
                    return _apply_answer_grounding(
                        query=search_query,
                        retrieved=retrieved,
                        draft=_section_out[0],
                        language=language,
                        source="section_guide_gemma",
                        t_start=t_start,
                        active_emotion=active_emotion,
                        previous_attempts=previous_attempts,
                        original_transcript=original_transcript,
                        normalized_transcript=user_message,
                        normalization_reason=_norm_reason,
                        detected_topics=_detected_topics,
                    )
            except Exception as _section_exc:  # noqa: BLE001
                logger.warning(f"[IVR] Section-context Gemma path failed ({_section_exc}); continuing with RAG/SLM.")

        rag_context_str = build_rag_context_with_summaries(retrieved)
        if tool_output:
            rag_context_str = f"{rag_context_str}\n\nVerified Backend Tool Result:\n{tool_output}".strip()

        # CAG + RAG hybrid: inject ranked guide sections alongside retrieved chunks.
        _used_cag = False
        if not tool_output and os.getenv("IVR_CAG_RAG_HYBRID", "true").lower() in ("1", "true", "yes"):
            rag_context_str, _used_cag = await _build_cag_rag_context(
                tenant_id=tenant_id,
                question=search_query,
                retrieved=retrieved,
                session_factory=session_factory,
                rag_context=rag_context_str,
            )
            if _used_cag:
                logger.info(
                    f"[IVR] 📚 CAG+RAG hybrid context ready "
                    f"(chars={len(rag_context_str)}, call_uuid={call_uuid})"
                )

        # If knowledge exists in RAG or can be answered autonomously by the mini-model (complaint IDs, citizen services FAQs),
        # synthesize instantly with zero latency, without stalling on slow CPU LLMs.
        rag_first_enabled = os.getenv("IVR_RAG_FIRST_INSTANT", "true").lower() in ("1", "true", "yes")
        action_intent = _needs_live_action_fallback(user_message, service_category)

        # Guide-readiness gate: score sections at startup; weak sections get
        # Gemma-assisted phrasing even when RAG confidently confirms the topic.
        guide_gate_assist: Optional[bool] = None
        try:
            from services.knowledge.guide_quality import section_score_to_be_gemma_assist
            _section = _dominant_section(retrieved)
            if _section:
                guide_gate_assist = section_score_to_be_gemma_assist(_section)
                logger.info(
                    f"[IVR] Guide gate: section='{_section}' gemma_assist={guide_gate_assist} "
                    f"(True=Gemma helps weak section, False=RAG alone, None=no data)"
                )
        except Exception as _gate_exc:
            logger.warning(f"[IVR] Guide gate skipped: {_gate_exc}")
            guide_gate_assist = None

        # Dual-Engine Conversational Synthesis:
        # 1) Query our own trained SLM Mini IVR model (auto-trained from ingested data).
        # 2) Take help of Ollama (Gemma) with conversation history + retrieved chunks + SLM draft
        #    for natural, warm, completely conversational replies grounded in ANY ingested data.
        # 3) Seamlessly fall back to our own trained SLM Mini IVR answer if Ollama is offline/slow.
        slm_ans = None
        try:
            from services.knowledge.slm_mini_ivr_model import slm_mini_ivr

            slm_ans = slm_mini_ivr.answer(
                search_query,
                conversation_history=conversation_history,
                language=language,
                preferred_category=service_category,
            )
            if slm_ans is not None:
                logger.info(
                    f"[IVR] 🧠 SLM Mini IVR hit (conf={slm_ans.confidence}, src={slm_ans.source}, sec='{slm_ans.section[:40]}')"
                )
        except Exception as _slm_exc:
            logger.debug(f"[IVR] SLM Mini IVR lookup skipped: {_slm_exc}")

        if rag_first_enabled and not action_intent and not tool_output:
            rag_reply = None
            response_source = "capability_fallback"
            grounded_evidence = rag_context_str.strip()
            if slm_ans is not None and slm_ans.text:
                grounded_evidence = (
                    f"[SLM_TRAINED_ANSWER ({slm_ans.section})]\n{slm_ans.text}\n\n{grounded_evidence}"
                ).strip()

            # Only bypass OpenRouter synthesis for explicit off-topic refusals (or when OpenRouter is not configured).
            _use_openrouter_always = bool(os.getenv("OPENROUTER_API_KEY", "").strip())
            if (
                not rag_reply
                and slm_ans is not None
                and slm_ans.text
                and (
                    slm_ans.source in ("off_topic", "off_topic_translated")
                    or (
                        not _use_openrouter_always
                        and slm_ans.source in (
                            "slm_curated_guide",
                            "slm_curated_guide_translated",
                            "slm_neural_e5_translated",
                            "slm_neural_e5_translated_multi",
                            "slm_multilingual_kb",
                        )
                    )
                )
                and float(slm_ans.confidence or 0) >= 0.55
            ):
                _dev_cnt = len(re.findall(r"[\u0900-\u097F]", slm_ans.text))
                _odi_cnt = len(re.findall(r"[\u0B00-\u0B7F]", slm_ans.text))
                _lat_cnt = len(re.findall(r"[A-Za-z]", slm_ans.text))
                _script_ok = (
                    (_dev_cnt >= 5 and _dev_cnt >= _lat_cnt * 0.5)
                    if language == "hi"
                    else (_odi_cnt >= 5 and _odi_cnt >= _lat_cnt * 0.5)
                    if language == "or"
                    else True
                )
                if _script_ok:
                    rag_reply = slm_ans.text
                    response_source = slm_ans.source
                    logger.info("[IVR] ⚡ Using curated SLM (skipping LLM synthesis)")
                else:
                    logger.info("[IVR] 🌐 SLM reply language mismatch (lang=%s) — routing to OpenRouter synthesis", language)

            # Try OpenRouter / Ollama conversational synthesis whenever we have grounded evidence.
            if not rag_reply and grounded_evidence and (guide_gate_assist is not False or _use_openrouter_always):
                try:
                    from platform_core.contracts.requests import ChatMessage as _CM, NormalizedChatRequest as _NCR
                    from services.knowledge.slm_mini_ivr_model import slm_mini_ivr as _slm_ref

                    lang_label = {"en": "English", "hi": "Hindi", "or": "Odia"}.get(language, "English")
                    hl_name = _slm_ref.helpline_name or service_name or "AI Helpline"
                    recent_hist = [
                        _CM(role=getattr(m, "role", "user"), content=str(getattr(m, "content", "") or "")[:240])
                        for m in (conversation_history or [])[-4:]
                        if getattr(m, "role", None) in ("user", "assistant") and str(getattr(m, "content", "") or "").strip()
                    ]
                    sys_msg = (
                        f"You are the warm, natural phone assistant for {hl_name}, speaking like a native "
                        f"{lang_label} helpline agent in India. "
                        f"Answer the caller in 1 to 2 clear spoken sentences in {lang_label} using ONLY the verified knowledge below. "
                        f"Never use bullet points, markdown, the word 'guide', or invented names/numbers/dates. "
                        f"Keep the caller engaged — sound helpful, not robotic."
                    )
                    conv_req = _NCR(
                        model_alias=_preferred_gemma_alias(),
                        messages=[
                            _CM(role="system", content=sys_msg),
                            *recent_hist,
                            _CM(
                                role="user",
                                content=(
                                    f"Caller asked: {user_message}\n\n"
                                    f"Verified knowledge:\n{grounded_evidence[:1800]}\n\n"
                                    f"Reply naturally in spoken {lang_label}:"
                                ),
                            ),
                        ],
                        stream=False,
                        max_tokens=110,
                        temperature=0.2,
                    )
                    oll_res = await asyncio.wait_for(
                        orchestrator.execute(conv_req, context=None, intelligence_context=None),
                        timeout=min(timeout_seconds, 4.0),
                    )
                    oll_text = ((oll_res.choices[0].message.content if oll_res and oll_res.choices else "") or "").strip()
                    if oll_text and len(oll_text) >= 15 and not _introduces_new_facts(oll_text, grounded_evidence):
                        ok_oll, _ = validate_response_relevance(user_message, oll_text)
                        if ok_oll:
                            rag_reply = oll_text
                            response_source = "ollama_conversational"
                            logger.info(f"[IVR] 🗣️ Ollama conversational reply ready ({len(oll_text)} chars)")
                except Exception as _oll_exc:
                    logger.debug(f"[IVR] Ollama conversational synthesis skipped ({_oll_exc}); using SLM Mini IVR / RAG.")

            # Seamless fallback to our own trained SLM Mini IVR model
            if not rag_reply and slm_ans is not None and slm_ans.text:
                rag_reply = slm_ans.text
                response_source = slm_ans.source

            # Fallback to extractive synthesis from retrieved RAG chunks
            if not rag_reply and rag_context_str.strip():
                from providers.chat.ivr_mini_model import IVRRAGMiniModelAdapter
                if guide_gate_assist is False:
                    confirmed = "rag"
                    logger.info("[IVR] Guide gate: section scored above threshold — RAG answering alone.")
                elif guide_gate_assist is True:
                    confirmed = await IVRRAGMiniModelAdapter()._confirm_topic_with_gemma(
                        user_message, BuildSectionContext(retrieved, _dominant_section(retrieved))
                    )
                else:
                    confirmed = await IVRRAGMiniModelAdapter()._confirm_topic_with_gemma(
                        user_message, rag_context_str
                    )
                if confirmed == "rag":
                    rag_reply = ivr_mini_brain._synthesize_from_rag_chunks(
                        rag_context_str, user_message.lower(), language
                    )
                    if rag_reply:
                        response_source = "rag_llm"
                else:
                    rag_reply = ivr_mini_brain._synthesize_from_rag_chunks(
                        rag_context_str, user_message.lower(), language
                    )
                    if rag_reply:
                        response_source = "extractive_fallback"
            if rag_reply and (
                (rag_reply.count(",") >= 4 and "." not in rag_reply)
                or rag_reply.lower().startswith(("website:", "http://", "https://"))
                or len(rag_reply.strip()) < 45
            ):
                rag_reply = None
            if rag_reply:
                is_valid, val_status = validate_response_relevance(user_message, rag_reply)
                if not is_valid:
                    logger.warning(
                        f"[IVR] Response validation blocked reply call_uuid={call_uuid} "
                        f"status={val_status} transcript='{_redact_pii(user_message)[:80]}'"
                    )
                    rag_reply = None
            if not rag_reply:
                from services.knowledge.answer_engine import deterministic_answer_engine
                det_reply = deterministic_answer_engine.answer(user_message, call_uuid=call_uuid, language=language, tenant_id=tenant_id)
                if det_reply:
                    rag_reply = det_reply
                    response_source = "deterministic_engine"
            if not rag_reply and rag_context_str.strip():
                enriched_fb = await _collaborative_enrich(
                    mini_reply="",
                    user_query=user_message,
                    rag_context=rag_context_str,
                    language=language,
                    orchestrator=orchestrator,
                    timeout_seconds=3.5,
                )
                if enriched_fb:
                    ok_fb, _ = validate_response_relevance(user_message, enriched_fb)
                    if ok_fb:
                        rag_reply = enriched_fb
                        response_source = "rag_llm"
            if not rag_reply:
                rag_reply = ivr_mini_brain.synthesize(
                    user_query=user_message,
                    messages=conversation_history,
                    rag_context=rag_context_str,
                    language=language,
                    service_category=service_category,
                    intelligence_context=intelligence_context,
                    caller_phone=caller_number,
                    call_uuid=call_uuid,
                )
            # Language fidelity gate (CAG+RAG): Hindi/Odia sessions must not get English RAG drafts.
            if rag_reply and (language or "").lower().split("-")[0] in ("hi", "or"):
                rag_reply = await _force_reply_language(
                    rag_reply,
                    query=search_query,
                    language=language,
                    evidence=rag_context_str,
                    orchestrator=orchestrator,
                )
            logger.info(
                f"[IVR] Grounded reply call_uuid={call_uuid} "
                f"retrieval_chunk_count={len(retrieved.chunk_texts)} "
                f"context_available={bool(rag_context_str.strip())} "
                f"response_source={response_source} cag={_used_cag}"
            )
            from providers.chat.ivr_mini_model import AUTONOMOUS_KNOWLEDGE
            generic_fallback = AUTONOMOUS_KNOWLEDGE["fallback"].get(language, AUTONOMOUS_KNOWLEDGE["fallback"]["en"])

            def _tag_knowledge_source(base: str) -> str:
                if _used_cag and base in {
                    "instant_rag_collab",
                    "instant_rag",
                    "instant_mini_brain",
                    "ollama_conversational",
                    "rag_llm",
                    "extractive_fallback",
                }:
                    return "cag_rag_hybrid"
                return base

            # Synthesize instantly if mini-brain answered with knowledge/catalog/chunk or if no tools to call
            if rag_reply and (rag_reply != generic_fallback or retrieved.chunk_texts or not tools):
                # ── Collaborative Gemma Confirmation & Enrichment ────────────────
                # Always consult Colab Gemma GPU when RAG chunks are retrieved
                # (unless IVR_COLLAB_ENRICH_ENABLED=false) so Gemma confirms that
                # the mini-brain draft accurately answers the caller from RAG, or
                # refines it if needed. Falls back to mini-brain on timeout/error.
                _COLLAB_THRESHOLD = int(os.getenv("IVR_COLLAB_ENRICH_THRESHOLD", "35"))
                _COLLAB_ENABLED   = os.getenv("IVR_COLLAB_ENRICH_ENABLED", "true").lower() in ("1", "true", "yes")
                _COLLAB_ALWAYS    = os.getenv("IVR_COLLAB_CONFIRM_RAG", "true").lower() in ("1", "true", "yes")
                reply_is_weak = len(rag_reply.strip()) < _COLLAB_THRESHOLD
                rich_rag_available = bool(len(retrieved.chunk_texts) >= 1 and rag_context_str.strip())
                is_strong_instant = (
                    (retrieved.cache_hit or retrieved.evaluation.tier == RetrievalConfidenceTier.STRONG)
                    and len(rag_reply.strip()) >= 40
                    and rag_reply != generic_fallback
                )
                skip_strong = os.getenv("IVR_COLLAB_SKIP_STRONG", "false").lower() in ("1", "true", "yes")
                _CERT_CARD_TERMS = domain_packs.term_list("direct_answer_terms", tenant_id)
                if any(t in user_message.lower() for t in _CERT_CARD_TERMS) and "where" not in user_message.lower() and rag_reply != generic_fallback:
                    return _apply_answer_grounding(
                        query=search_query,
                        retrieved=retrieved,
                        draft=rag_reply,
                        language=language,
                        source=_tag_knowledge_source("instant_mini_brain"),
                        t_start=t_start,
                        active_emotion=active_emotion,
                        previous_attempts=previous_attempts,
                        original_transcript=original_transcript,
                        normalized_transcript=user_message,
                        normalization_reason=_norm_reason,
                        detected_topics=_detected_topics,
                    )
                if retrieved.evaluation.tier == RetrievalConfidenceTier.PARTIAL and rag_reply == generic_fallback:
                    logger.info(
                        f"[IVR] ⚠️ Partial RAG tier with generic fallback for '{user_message[:60]}' — trying web+Ollama before abstain."
                    )
                    web_hit = await _try_web_augmented_answer(
                        query=search_query,
                        language=language,
                        orchestrator=orchestrator,
                        t_start=t_start,
                        timeout_seconds=min(6.0, max(3.0, timeout_seconds)),
                    )
                    if web_hit:
                        return web_hit
                    return _apply_answer_grounding(
                        query=search_query,
                        retrieved=retrieved,
                        draft=None,
                        language=language,
                        source="fallback",
                        t_start=t_start,
                        active_emotion=active_emotion,
                        previous_attempts=previous_attempts,
                        original_transcript=original_transcript,
                        normalized_transcript=user_message,
                        normalization_reason=_norm_reason,
                        detected_topics=_detected_topics,
                    )
                if _COLLAB_ENABLED and rich_rag_available and reply_is_weak:
                    logger.info(
                        f"[IVR] 🤝 Consulting Gemma to confirm/refine RAG reply "
                        f"(reply_len={len(rag_reply)}, weak={reply_is_weak}, chunks={len(retrieved.chunk_texts)})."
                    )
                    enriched = await _collaborative_enrich(
                        mini_reply=rag_reply,
                        user_query=user_message,
                        rag_context=rag_context_str,
                        language=language,
                        orchestrator=orchestrator,
                        timeout_seconds=3.5,
                    )
                    if enriched:
                        ok_enr, _ = validate_response_relevance(user_message, enriched)
                        if ok_enr:
                            rag_reply = enriched
                    # Re-assert session language after collab (may regress to English).
                    if (language or "").lower().split("-")[0] in ("hi", "or"):
                        rag_reply = await _force_reply_language(
                            rag_reply,
                            query=search_query,
                            language=language,
                            evidence=rag_context_str,
                            orchestrator=orchestrator,
                        )
                # ─────────────────────────────────────────────────────────────────
                _src = _tag_knowledge_source(
                    "instant_rag_collab" if _COLLAB_ENABLED else "instant_rag"
                )
                logger.info(
                    f"[IVR] ⚡ Instant RAG Synthesis ({len(retrieved.chunk_texts)} chunks, "
                    f"tier={retrieved.evaluation.tier.value}, source={_src}) "
                    f"for query: '{user_message[:60]}'"
                )
                return _apply_answer_grounding(
                    query=search_query,
                    retrieved=retrieved,
                    draft=rag_reply,
                    language=language,
                    source=_src,
                    t_start=t_start,
                    active_emotion=active_emotion,
                    previous_attempts=previous_attempts,
                    original_transcript=original_transcript,
                    normalized_transcript=user_message,
                    normalization_reason=_norm_reason,
                    detected_topics=_detected_topics,
                )
            # No synthesised draft — try live web+Ollama for new questions, else honest abstain.
            if not tools:
                # Last-chance native curated overview before abstaining (hi/or Subhadra etc.)
                try:
                    from services.conversation.multilang_ivr import curated_i18n_for_query, reply_matches_language

                    _lang_abs = (language or "en").lower().split("-")[0]
                    if _lang_abs in ("hi", "or"):
                        _rescue = curated_i18n_for_query(user_message, language=_lang_abs) or curated_i18n_for_query(
                            search_query, language=_lang_abs
                        )
                        if _rescue and reply_matches_language(_rescue, language=_lang_abs):
                            return _apply_answer_grounding(
                                query=search_query,
                                retrieved=retrieved,
                                draft=_rescue,
                                language=language,
                                source="cag_rag_hybrid",
                                t_start=t_start,
                                active_emotion=active_emotion,
                                previous_attempts=previous_attempts,
                                original_transcript=original_transcript,
                                normalized_transcript=user_message,
                                normalization_reason=_norm_reason,
                                detected_topics=_detected_topics,
                            )
                except Exception:
                    pass
                web_hit = await _try_web_augmented_answer(
                    query=search_query,
                    language=language,
                    orchestrator=orchestrator,
                    t_start=t_start,
                    timeout_seconds=min(6.0, max(3.0, timeout_seconds)),
                )
                if web_hit:
                    return web_hit
                return _apply_answer_grounding(
                    query=search_query,
                    retrieved=retrieved,
                    draft=None,
                    language=language,
                    source="evidence_abstention",
                    t_start=t_start,
                    active_emotion=active_emotion,
                    previous_attempts=previous_attempts,
                    original_transcript=original_transcript,
                    normalized_transcript=user_message,
                    normalization_reason=_norm_reason,
                    detected_topics=_detected_topics,
                )

        if retrieved.cache_hit:
            logger.info(
                f"[IVR] ⚡ Instant RAG hit ({len(retrieved.chunk_texts)} chunks, tier={retrieved.evaluation.tier.value})."
            )
        elif retrieved.chunk_texts:
            logger.info(
                f"[IVR] ✓ Hybrid RAG retrieved {len(retrieved.chunk_texts)} chunks "
                f"(tier={retrieved.evaluation.tier.value}, score={retrieved.evaluation.top_score:.2f})."
            )

        tool_names = _extract_tool_names(tools)
        # 3. Build dynamic behavioral Gemma prompt (last 8 turns + retrieved policy docs + call tools)
        messages = self.context_builder.build_messages(
            history=conversation_history,
            retrieved=retrieved,
            language=language,
            service_name=service_name,
            tool_output=tool_output,
            service_category=service_category,
            available_tools=tool_names,
            tenant_id=tenant_id,
        )

        req_metadata: Dict[str, Any] = {"source_channel": "voice_ivr"}
        if authorized_customer_id:
            req_metadata["authorized_customer_id"] = authorized_customer_id
        if call_uuid and call_uuid != "unknown":
            req_metadata["call_uuid"] = call_uuid
        if caller_number and caller_number != "unknown":
            req_metadata["caller_number"] = caller_number
        if service_category:
            req_metadata["service_category"] = service_category

        gemma_req = NormalizedChatRequest(
            model_alias=model_alias,
            messages=messages,
            stream=False,
            max_tokens=160 if (tool_output or tools) else 75,
            temperature=0.35,
            tools=tools,
            metadata=req_metadata,
        )

        # 4 & 5. Generate with Gemma and validate groundedness + script compliance
        reply_text = ""
        grounded = True
        used_fallback = False
        source = "gemma_rag"

        try:
            logger.info(
                f"[IVR] 🗣️ Conversational turn with Gemma (model={model_alias}, "
                f"rag_tier={retrieved.evaluation.tier.value}, tools={len(tools or [])}, history={len(messages) - 1}): "
                f"'{user_message[:60]}'..."
            )
            gemma_res = await asyncio.wait_for(
                orchestrator.execute(
                    gemma_req,
                    context=context,
                    intelligence_context=intelligence_context,
                ),
                timeout=timeout_seconds,
            )
            candidate = (gemma_res.choices[0].message.content or "").strip()
            validation = self.answer_evaluator.validate_response(
                response=candidate,
                retrieved_chunks=retrieved.chunks,
                retrieval_quality=retrieved.evaluation,
                language=language,
                required_token=required_token,
                dynamic_tool_used=bool(tool_output or tools),
            )
            if validation.valid:
                reply_text = ivr_mini_brain.apply_sentiment_tone(
                    candidate,
                    active_emotion,
                    lang=language,
                    previous_attempts=previous_attempts,
                )
                grounded = validation.grounded
                logger.info(
                    f"[IVR] 🌟 Gemma conversational reply (grounded={grounded}, "
                    f"score={validation.groundedness_score}): '{reply_text}'"
                )
            else:
                logger.warning(
                    f"[IVR] Validation rejected Gemma candidate (issues={validation.issues}): '{candidate[:80]}'"
                )
        except Exception as gemma_err:
            logger.warning(f"[IVR] Gemma conversational turn error ({gemma_err}); falling back to mini-brain.")

        # 6. Technical fallback ONLY when Gemma fails, times out, or fails safety validation
        if not reply_text:
            used_fallback = True
            if tool_output:
                source = "tool"
                reply_text = ivr_mini_brain.apply_sentiment_tone(
                    tool_output,
                    active_emotion,
                    lang=language,
                    previous_attempts=previous_attempts,
                )
            elif tools and (
                _needs_live_action_fallback(user_message, service_category)
                or (tools_require_remote and retrieved.evaluation.tier == RetrievalConfidenceTier.NONE)
            ):
                source = "tool_unavailable_fallback"
                unavailable_msgs = {
                    "en": (
                        "I'm sorry, our citizen services verification system is temporarily unavailable right now. "
                        "Please try again in a moment, or press 9 to speak with a representative."
                    ),
                    "hi": (
                        "माफ़ कीजिए, हमारा नागरिक सेवा सत्यापन सिस्टम अभी अस्थायी रूप से अनुपलब्ध है। "
                        "कृपया थोड़ी देर बाद प्रयास करें, या प्रतिनिधि से बात करने के लिए 9 दबाएं।"
                    ),
                    "or": (
                        "କ୍ଷମା କରିବେ, ଆମର ନାଗରିକ ସେବା ସତ୍ୟାପନ ସିଷ୍ଟମ୍ ଏବେ ଅସ୍ଥାୟୀ ଭାବରେ ଉପଲବ୍ଧ ନାହିଁ। "
                        "ଦୟାକରି କିଛି ସମୟ ପରେ ଚେଷ୍ଟା କରନ୍ତୁ, କିମ୍ବା ପ୍ରତିନିଧିଙ୍କ ସହ କଥା ହେବାକୁ 9 ଦବାନ୍ତୁ।"
                    ),
                }
                reply_text = ivr_mini_brain.apply_sentiment_tone(
                    unavailable_msgs.get(language, unavailable_msgs["en"]),
                    active_emotion,
                    lang=language,
                    previous_attempts=previous_attempts,
                )
            else:
                source = "fallback_mini_brain"
                reply_text = ivr_mini_brain.synthesize(
                    user_query=user_message,
                    messages=conversation_history,
                    rag_context=rag_context_str,
                    language=language,
                    service_category=service_category,
                    intelligence_context=intelligence_context,
                    caller_phone=caller_number,
                    call_uuid=call_uuid,
                )
            grounded = bool(tool_output or (not tools and retrieved.evaluation.tier != RetrievalConfidenceTier.NONE))
            logger.info(f"[IVR] 🧠 Technical fallback reply (source={source}): '{reply_text}'")

        latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        self.retrieval_evaluator.record_turn(
            evaluation=retrieved.evaluation,
            latency_ms=latency_ms,
            used_fallback=used_fallback,
        )

        return GeneratedResponse(
            text=reply_text,
            source=source,
            retrieval_eval=retrieved.evaluation,
            grounded=grounded,
            used_fallback=used_fallback,
            latency_ms=latency_ms,
            rag_context_text=rag_context_str,
            cache_hit=retrieved.cache_hit,
            resolved_customer_id=req_metadata.get("resolved_customer_id"),
        )
