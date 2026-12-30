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

        status = "grounded" if ctx.chunk_texts else "not_found"
        result: Dict[str, Any] = {
            "status": status,
            "answer_context": [str(t)[:max_chunk_chars] for t in ctx.chunk_texts[:top_k]],
            "sources": sources,
            "language": lang,
        }
        if status == "not_found":
            result["fallback_reason"] = "out_of_scope_or_not_in_kb"
            result["fallback_message"] = (
                "No verified Odisha Jana Seva record was found for this question. "
                "Do not guess. Politely state that this topic is outside your available "
                "Jana Seva information and offer to connect a human agent or help with "
                "Subhadra Yojana, certificates, Voter ID, PAN, or Aadhaar."
            )
        return result
