"""
IVR Agentic RAG planner/reflector helpers.

This module is intentionally small and deterministic for live voice latency:
the agent plans a bounded retrieval strategy, then the response generator can
run one focused second retrieval pass when the first pass is weak. It does not
replace the existing handoff/meta/full-guide/compound safety paths.
"""
from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from services.evaluation.retrieval_evaluator import RetrievalConfidenceTier, evaluate_relevance
from services.knowledge.retrieval_service import RetrievedContext

logger = logging.getLogger(__name__)

_FOLLOWUP_WORDS = (
    "apply", "process", "procedure", "how to", "eligibility", "document", "documents",
    "how much", "kitna", "kaise", "where", "when", "fee", "fees", "cost", "charge",
    "valid", "validity", "expire", "renew",
)

_GENERIC_TOPIC_TERMS = ("certificate", "card", "scheme", "policy", "plan", "account", "loan", "order", "appointment")


def _topic_terms() -> tuple:
    """Words that make even a one/two-word utterance a real topic (generic + active domain packs)."""
    from services.knowledge import domain_packs

    return _GENERIC_TOPIC_TERMS + domain_packs.term_list("topic_terms")


@dataclass
class AgentPlan:
    intent: str
    retrieval_queries: List[str] = field(default_factory=list)
    subquestions: List[str] = field(default_factory=list)
    top_k: int = 4
    max_retrieval_passes: int = 1
    use_full_guide: bool = True
    use_section_context: bool = False
    needs_live_action: bool = False
    needs_clarification: bool = False
    rationale: str = ""


def _previous_user_turn(history: Optional[List[Any]]) -> str:
    for msg in reversed(list(history or [])[-8:]):
        if getattr(msg, "role", None) == "user":
            text = str(getattr(msg, "content", "") or "").strip()
            if text:
                return text
    return ""


def plan_ivr_turn(
    user_message: str,
    conversation_history: Optional[List[Any]] = None,
    *,
    language: str = "en",
    service_category: Optional[str] = None,
    tool_output: str = "",
    tools: Optional[List[Dict[str, Any]]] = None,
    subquestions: Optional[List[str]] = None,
    action_intent: bool = False,
    guide_fits_budget: Optional[bool] = None,
) -> AgentPlan:
    """Create a bounded, voice-safe retrieval plan for one IVR turn.

    ``guide_fits_budget``: True when the whole guide fits the model context (full-guide answer),
    False when it does not (answer from retrieved sections), None when unknown (full guide).
    """
    text = (user_message or "").strip()
    lower = text.lower()
    subs = [q.strip() for q in (subquestions or []) if q and str(q).strip()]

    prev_user = _previous_user_turn(conversation_history)
    is_short_followup = len(lower.split()) <= 6 and any(w in lower for w in _FOLLOWUP_WORDS)
    search_query = text
    if is_short_followup and prev_user:
        search_query = f"{text} {prev_user[:120]}".strip()

    queries: List[str] = [search_query]
    if is_short_followup and prev_user:
        queries.append(prev_user[:160])
    if service_category:
        queries.append(f"{search_query} {service_category}".strip())

    intent = "knowledge"
    if action_intent or tool_output or tools:
        intent = "live_action"
    elif len(subs) >= 2:
        intent = "compound"
        queries = subs[:4] + queries
    elif not text or len(text.split()) <= 2 and not any(t in lower for t in _topic_terms()):
        intent = "clarify_or_knowledge"

    max_passes = 1
    if os.getenv("IVR_AGENTIC_RAG_ENABLED", "true").lower() in ("1", "true", "yes"):
        try:
            max_passes = int(os.getenv("IVR_AGENTIC_RAG_MAX_PASSES", "2"))
        except Exception:
            max_passes = 2
        max_passes = max(1, min(2, max_passes))
        if intent in ("live_action",) or tool_output:
            max_passes = 1

    guide_eligible = intent in ("knowledge", "compound", "clarify_or_knowledge") and not action_intent
    return AgentPlan(
        intent=intent,
        retrieval_queries=[q for q in queries if q],
        subquestions=subs,
        top_k=4,
        max_retrieval_passes=max_passes,
        use_full_guide=guide_eligible and guide_fits_budget is not False,
        use_section_context=guide_eligible and guide_fits_budget is False,
        needs_live_action=action_intent,
        needs_clarification=intent == "clarify_or_knowledge" and len(text.split()) <= 2,
        rationale=f"intent={intent}; followup={is_short_followup}; passes={max_passes}; guide_fits={guide_fits_budget}",
    )


def _chunk_key(chunk: Any) -> str:
    cid = getattr(chunk, "id", None)
    if cid:
        return str(cid)
    content = str(getattr(chunk, "content", "") or "").strip()
    return re.sub(r"\s+", " ", content[:160].lower())


def merge_retrieved(primary: RetrievedContext, extra: RetrievedContext, top_k: int = 4) -> RetrievedContext:
    """Merge two retrieval results, dedupe chunks, keep best scores, re-evaluate tier."""
    by_key: Dict[str, Any] = {}
    scores: Dict[str, float] = {}
    for ctx in (primary, extra):
        for chunk, score in list(getattr(ctx, "scored_chunks", []) or []):
            key = _chunk_key(chunk)
            try:
                s = float(score)
            except Exception:
                s = 0.0
            if key not in by_key or s > scores.get(key, -1.0):
                by_key[key] = chunk
                scores[key] = s
    scored = sorted(((by_key[k], scores[k]) for k in by_key), key=lambda item: item[1], reverse=True)[: max(1, top_k)]

    strong_th = float(os.getenv("RAG_MATCH_THRESHOLD", "0.55"))
    partial_th = max(0.34, strong_th - 0.20)
    evaluation = evaluate_relevance(scored, strong_threshold=strong_th, partial_threshold=partial_th)
    chunks = [c for c, s in scored if s >= partial_th]
    chunk_texts = [str(getattr(c, "content", "") or "") for c in chunks if str(getattr(c, "content", "") or "").strip()]
    return RetrievedContext(
        chunks=chunks,
        chunk_texts=chunk_texts,
        scored_chunks=scored,
        evaluation=evaluation,
        cache_hit=bool(getattr(primary, "cache_hit", False) or getattr(extra, "cache_hit", False)),
    )


def refinement_queries(user_message: str, retrieved: RetrievedContext, dominant_section: str = "") -> List[str]:
    """Focused second-pass queries derived from the first retrieval result."""
    queries: List[str] = []
    base = (user_message or "").strip()
    if dominant_section:
        queries.append(f"{base} {dominant_section}".strip())
        queries.append(dominant_section)
    if any(t in (base or "").lower() for t in _topic_terms()):
        queries.append(f"{base} documents eligibility apply where to submit".strip())
    # De-dupe while preserving order.
    seen: set[str] = set()
    out: List[str] = []
    for q in queries:
        q = re.sub(r"\s+", " ", q).strip()
        if q and q.lower() not in seen:
            seen.add(q.lower())
            out.append(q)
    return out[:2]


def tier_rank(tier: RetrievalConfidenceTier) -> int:
    return {RetrievalConfidenceTier.NONE: 0, RetrievalConfidenceTier.PARTIAL: 1, RetrievalConfidenceTier.STRONG: 2}.get(tier, 0)


def should_refine_retrieval(retrieved: RetrievedContext, *, tool_output: str = "", action_intent: bool = False) -> bool:
    if tool_output or action_intent:
        return False
    if getattr(retrieved, "cache_hit", False):
        return False
    return retrieved.evaluation.tier != RetrievalConfidenceTier.STRONG
