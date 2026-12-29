from typing import List, Optional, Tuple
from storage.repositories.document_repo import DocumentRepository
from storage.models.document import DocumentChunk
from retrieval.embedding_service import EmbeddingService


def _format_e5_query(query: str) -> str:
    """Apply E5 ``query: `` prefix (kept local to avoid import cycles)."""
    q = (query or "").strip()
    return q if q.startswith("query: ") else f"query: {q}"


class SemanticSearchService:
    """Executes similarity and hybrid searches across tenant document chunks."""

    def __init__(self, doc_repo: DocumentRepository, embedding_service: EmbeddingService):
        self.doc_repo = doc_repo
        self.embedding_service = embedding_service

    async def search(
        self,
        tenant_id: str,
        query: str,
        top_k: int = 4,
        *,
        apply_e5_prefix: bool = True,
        domain_id: Optional[str] = None,
    ) -> List[Tuple[DocumentChunk, float]]:
        # Guide corpus is embedded with E5 ``passage:`` prefixes; queries must use ``query:``.
        q = _format_e5_query(query) if apply_e5_prefix else query
        query_embedding = await self.embedding_service.embed_query(q)
        return await self.doc_repo.search_similar_chunks(
            tenant_id=tenant_id,
            query_embedding=query_embedding,
            top_k=top_k,
            domain_id=domain_id,
        )

    async def hybrid_search(
        self,
        tenant_id: str,
        query: str,
        top_k: int = 4,
        preferred_category: Optional[str] = None,
        domain_id: Optional[str] = None,
    ) -> List[Tuple[DocumentChunk, float]]:
        """Execute semantic search over a wider candidate pool and rerank with lexical/metadata signals."""
        from services.knowledge.retrieval_service import HybridRetrievalService

        raw_results = await self.search(
            tenant_id=tenant_id,
            query=query,
            top_k=max(top_k * 3, 12),
            domain_id=domain_id,
        )
        return HybridRetrievalService.hybrid_rerank(
            query=query,
            raw_results=raw_results,
            preferred_category=preferred_category,
            top_k=top_k,
        )
