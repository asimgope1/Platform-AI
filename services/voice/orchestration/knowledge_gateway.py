"""Controlled Knowledge Gateway for Hybrid Realtime voice sessions.

Derives tenant_id and domain_id strictly from the authenticated VoiceSessionContext;
the realtime model can never override tenant/domain scope.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from services.knowledge.retrieval_service import HybridRetrievalService
from services.voice.session.session_context import VoiceSessionContext


class KnowledgeGateway:
    """Wraps HybridRetrievalService with session-scoped authorization."""

    def __init__(self, retrieval_service: Optional[HybridRetrievalService] = None) -> None:
        self.retrieval_service = retrieval_service or HybridRetrievalService()

    async def search_domain_knowledge(
        self,
        session: VoiceSessionContext,
        query: str,
        *,
        language: Optional[str] = None,
        top_k: int = 2,
        max_chunk_chars: int = 240,
    ) -> Dict[str, Any]:
        clean_query = (query or "").strip()
        if not clean_query:
            return {"status": "empty", "answer_context": [], "sources": [], "language": language or session.language}

        if "knowledge:read" not in session.permissions:
            return {"status": "forbidden", "answer_context": [], "sources": [], "language": language or session.language}

        lang = language or session.language
        # Fast-path curated answers (zero embedding/DB cost, <1ms) for default domain only
        if session.domain_id is None:
            try:
                from services.conversation.multilang_ivr import curated_i18n_for_query

                curated = curated_i18n_for_query(clean_query, language=lang)
                if curated:
                    return {
                        "status": "grounded",
                        "answer_context": [curated[:max_chunk_chars]],
                        "sources": [{"document_id": "curated_kb", "chunk_id": "fast_path"}],
                        "language": lang,
                    }
            except Exception:
                pass

        ctx = await self.retrieval_service.search(
            query=clean_query,
            tenant_id=session.tenant_id,
            domain_id=session.domain_id,
            top_k=top_k,
        )

        sources: List[Dict[str, Any]] = []
        for chunk in ctx.chunks:
            sources.append(
                {
                    "document_id": getattr(chunk, "document_id", None),
                    "chunk_id": getattr(chunk, "id", None),
                }
            )

        import os
        min_score = float(os.getenv("KNOWLEDGE_MIN_SCORE", "0.84"))
        scored = getattr(ctx, "scored_chunks", None) or []
        top_score = float(scored[0][1]) if scored else 0.0
        relevant_texts = [
            str(t)[:max_chunk_chars]
            for (c, s), t in zip(scored[:top_k], ctx.chunk_texts[:top_k])
            if float(s) >= min_score
        ] if scored else [str(t)[:max_chunk_chars] for t in ctx.chunk_texts[:top_k]]

        status = "grounded" if relevant_texts else "not_found"
        result: Dict[str, Any] = {
            "status": status,
            "answer_context": relevant_texts,
            "sources": sources if status == "grounded" else [],
            "top_score": round(top_score, 3),
            "language": lang,
        }
        if status == "not_found":
            result["fallback_reason"] = "out_of_scope_or_not_in_kb"
            result["fallback_message"] = (
                "REFUSAL REQUIRED: This question is outside the Odisha Jana Seva knowledge base. "
                "Do NOT answer it from general knowledge. Politely say you can only help with "
                "Odisha Jana Seva topics (Subhadra Yojana, Caste/Income/Residence/Bonafide certificates, "
                "Voter ID, PAN, and Aadhaar) and offer to connect a human agent."
            )
        return result
