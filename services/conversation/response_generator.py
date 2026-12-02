"""
RAG-First Response Generator
============================
Orchestrates the 7-step RAG + Collaborative Gemma + Grounded Validation voice pipeline:
  1. Hybrid retrieval over pgvector + FAQ cache
  2. Retrieval relevance & confidence evaluation
  3. Instant mini-brain RAG synthesis (zero latency)
  4. Collaborative Gemma enrichment  (Colab GPU, fills gaps when mini-brain is weak)
  5. Dynamic behavioral context construction
  6. Gemma multi-turn generation via ChatOrchestrator
  7. Groundedness & script validation via AnswerEvaluator
  8. Graceful technical fallback (ivr_mini_brain) + metrics recording
"""
from __future__ import annotations

import asyncio
import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from orchestration.chat_orchestrator import ChatOrchestrator
from platform_core.contracts.requests import ChatMessage, NormalizedChatRequest
from platform_core.security.tenant_context import TenantContext
from providers.chat.ivr_mini_model import ivr_mini_brain
from services.conversation.context_builder import ConversationContextBuilder
from services.evaluation.answer_evaluator import AnswerEvaluator
from services.evaluation.retrieval_evaluator import (
    RetrievalConfidenceTier,
    RetrievalEvaluation,
    RetrievalEvaluator,
)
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


def _redact_pii(text: str) -> str:
    """Redact Aadhaar-like 12-digit numbers and PAN-like 10-char tokens before logging."""
    import re as _re
    s = _re.sub(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b", "[REDACTED_AADHAAR]", text or "")
    s = _re.sub(r"\b[A-Z]{5}\d{4}[A-Z]\b", "[REDACTED_PAN]", s)
    return s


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
    Uses Gemma to clean/normalize noisy Whisper STT transcripts (e.g. 'subadre scheme' -> 'Subhadra scheme',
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
                    "Fix speech-to-text errors in this Indian citizen-services IVR query "
                    "(e.g. Subhadra Scheme, Caste/Income/Residence Certificate, Aadhaar, PAN, Voter ID). "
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
    lang_instruction = {
        "hi": "Reply in Hindi (Devanagari). Telephone-style: short, clear, friendly.",
        "or": "Reply in Odia (ଓଡ଼ିଆ). Telephone-style: short, clear, friendly.",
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
        f"User question: {user_query}\n\n"
        f"RAG knowledge:\n{rag_context[:500] if rag_context else 'No context available.'}\n\n"
        f"Mini-model draft: {mini_reply}\n\n"
        "Improved answer:"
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
    ) -> GeneratedResponse:
        t_start = time.perf_counter()

        # Sanitize noisy Whisper transcript with Gemma only if explicitly enabled (off by default for <20ms latency)
        if os.getenv("IVR_GEMMA_SANITIZE_QUERY", "false").lower() in ("1", "true", "yes"):
            user_message = await _sanitize_caller_query_with_gemma(user_message, orchestrator, timeout_seconds=1.2)

        # Context-expand follow-up questions before RAG retrieval using dialogue history
        search_query = user_message
        if conversation_history and len(conversation_history) >= 2:
            # Fast-path: if DeterministicAnswerEngine has a direct grounded answer, return immediately (< 1s)
            if not _needs_live_action_fallback(user_message, service_category) and not tool_output:
                from services.knowledge.answer_engine import deterministic_answer_engine
                fast_det = deterministic_answer_engine.answer(user_message, call_uuid=call_uuid, language=language)
                if fast_det:
                    from types import SimpleNamespace
                    return GeneratedResponse(
                        text=ivr_mini_brain.apply_sentiment_tone(fast_det, active_emotion, lang=language, previous_attempts=previous_attempts),
                        source="deterministic_engine",
                        retrieval_eval=SimpleNamespace(tier=SimpleNamespace(value="strong")),
                        grounded=True,
                        used_fallback=False,
                        latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                    )

            prev_turns = " ".join(
                str(getattr(m, "content", "") or "") for m in conversation_history[-4:]
            ).lower()
            lower_msg = (user_message or "").lower()
            has_explicit_topic = any(
                t in lower_msg
                for t in ("caste", "cost", "jati", "income", "aay", "residence", "domicile", "niwas", "bonafide", "bona fide", "pan", "voter", "aadhaar", "aadhar", "subhadra", "legal", "affidavit", "notary")
            )
            if not has_explicit_topic and any(w in lower_msg for w in ["apply", "kaise apply", "kahan", "process", "procedure", "how to", "eligibility", "document", "documents", "money", "kitna"]):
                if ("subhadra" in prev_turns or "bedrosky" in prev_turns or "18 to 60" in prev_turns or "50,000" in prev_turns or "yojana" in prev_turns) and "subhadra" not in lower_msg:
                    search_query = f"{user_message} subhadra scheme"
                elif ("caste" in prev_turns or "jati" in prev_turns) and "caste" not in lower_msg:
                    search_query = f"{user_message} caste certificate"
                elif ("income" in prev_turns or "aay" in prev_turns) and "income" not in lower_msg:
                    search_query = f"{user_message} income certificate"
                elif ("residence" in prev_turns or "niwas" in prev_turns) and "residence" not in lower_msg:
                    search_query = f"{user_message} residence certificate"
                elif ("pan" in prev_turns) and "pan" not in lower_msg:
                    search_query = f"{user_message} pan card"
                elif ("voter" in prev_turns) and "voter" not in lower_msg:
                    search_query = f"{user_message} voter id card"

        # 1 & 2. Retrieve relevant knowledge and evaluate retrieval confidence
        retrieved: RetrievedContext = await self.retrieval_service.search(
            query=search_query,
            tenant_id=tenant_id,
            top_k=4,
            preferred_category=service_category,
            session_factory=session_factory,
        )
        rag_context_str = build_rag_context_with_summaries(retrieved)
        if tool_output:
            rag_context_str = f"{rag_context_str}\n\nVerified Backend Tool Result:\n{tool_output}".strip()

        # If knowledge exists in RAG or can be answered autonomously by the mini-model (complaint IDs, citizen services FAQs),
        # synthesize instantly with zero latency, without stalling on slow CPU LLMs.
        rag_first_enabled = os.getenv("IVR_RAG_FIRST_INSTANT", "true").lower() in ("1", "true", "yes")
        action_intent = _needs_live_action_fallback(user_message, service_category)
        if rag_first_enabled and not action_intent and not tool_output:
            rag_reply = None
            response_source = "capability_fallback"
            if rag_context_str.strip():
                from providers.chat.ivr_mini_model import IVRRAGMiniModelAdapter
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
                    # Gemma timed out or declined: try extractive fallback from verified chunks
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
                det_reply = deterministic_answer_engine.answer(user_message, call_uuid=call_uuid, language=language)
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
            logger.info(
                f"[IVR] Grounded reply call_uuid={call_uuid} "
                f"retrieval_chunk_count={len(retrieved.chunk_texts)} "
                f"context_available={bool(rag_context_str.strip())} "
                f"response_source={response_source}"
            )
            from providers.chat.ivr_mini_model import AUTONOMOUS_KNOWLEDGE
            generic_fallback = AUTONOMOUS_KNOWLEDGE["fallback"].get(language, AUTONOMOUS_KNOWLEDGE["fallback"]["en"])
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
                _CERT_CARD_TERMS = (
                    "subhadra",
                    "residence", "residential", "resident", "domicile", "niwas",
                    "caste", "cost certificate", "jati",
                    "income certificate", "aay praman",
                    "bonafide", "bona fide", "bonafied", "student certificate",
                    "aadhaar", "aadhhar", "aadhar", "adhaar",
                    "pan card", "pancard", "voter id", "epic card",
                )
                if any(t in user_message.lower() for t in _CERT_CARD_TERMS) and "where" not in user_message.lower() and rag_reply != generic_fallback:
                    formatted_reply = ivr_mini_brain.apply_sentiment_tone(
                        rag_reply,
                        active_emotion,
                        lang=language,
                        previous_attempts=previous_attempts,
                    )
                    return GeneratedResponse(
                        text=formatted_reply,
                        source="instant_mini_brain",
                        retrieval_eval=retrieved.evaluation,
                        grounded=True,
                        used_fallback=False,
                        latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                        rag_context_text=rag_context_str,
                        cache_hit=retrieved.cache_hit,
                    )
                if retrieved.evaluation.tier == RetrievalConfidenceTier.PARTIAL and rag_reply == generic_fallback:
                    logger.info(
                        f"[IVR] ⚠️ Partial RAG tier with generic fallback for '{user_message[:60]}' — returning agent-handoff fallback."
                    )
                    formatted_reply = ivr_mini_brain.apply_sentiment_tone(
                        generic_fallback,
                        active_emotion,
                        lang=language,
                        previous_attempts=previous_attempts,
                    )
                    return GeneratedResponse(
                        text=formatted_reply,
                        source="fallback",
                        retrieval_eval=retrieved.evaluation,
                        grounded=False,
                        used_fallback=True,
                        latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                        rag_context_text=rag_context_str,
                        cache_hit=retrieved.cache_hit,
                    )
                if _COLLAB_ENABLED and rich_rag_available:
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
                # ─────────────────────────────────────────────────────────────────
                logger.info(
                    f"[IVR] ⚡ Instant RAG Synthesis ({len(retrieved.chunk_texts)} chunks, tier={retrieved.evaluation.tier.value}) "
                    f"for query: '{user_message[:60]}'"
                )
                formatted_reply = ivr_mini_brain.apply_sentiment_tone(
                    rag_reply,
                    active_emotion,
                    lang=language,
                    previous_attempts=previous_attempts,
                )
                latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                return GeneratedResponse(
                    text=formatted_reply,
                    source="instant_rag_collab" if _COLLAB_ENABLED else "instant_rag",
                    retrieval_eval=retrieved.evaluation,
                    grounded=True,
                    used_fallback=False,
                    latency_ms=latency_ms,
                    rag_context_text=rag_context_str,
                    cache_hit=retrieved.cache_hit,
                    resolved_customer_id=None,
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
