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
        top_k: int = 4,
    ) -> Dict[str, Any]:
        clean_query = (query or "").strip()
        if not clean_query:
            return {"status": "empty", "answer_context": [], "sources": [], "language": language or session.language}

        if "knowledge:read" not in session.permissions:
            return {"status": "forbidden", "answer_context": [], "sources": [], "language": language or session.language}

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
        return {
            "status": status,
            "answer_context": list(ctx.chunk_texts),
            "sources": sources,
            "language": language or session.language,
        }
