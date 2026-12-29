import math
import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from sqlalchemy import select, delete
from sqlalchemy.orm import selectinload
from sqlalchemy.ext.asyncio import AsyncSession
from platform_core.observability.logging import logger
from storage.models.document import Document, DocumentChunk


def cosine_similarity(v1: List[float], v2: List[float]) -> float:
    dot = sum(a * b for a, b in zip(v1, v2))
    norm1 = math.sqrt(sum(a * a for a in v1))
    norm2 = math.sqrt(sum(b * b for b in v2))
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot / (norm1 * norm2)


class DocumentRepository:

    def __init__(self, session: AsyncSession):
        self.session = session

    async def create_document(
        self,
        tenant_id: str,
        title: str,
        source_type: str = "text",
    ) -> Document:
        doc = Document(tenant_id=tenant_id, title=title, source_type=source_type)
        self.session.add(doc)
        await self.session.commit()
        await self.session.refresh(doc)
        return doc

    async def add_chunks(
        self,
        document_id: str,
        tenant_id: str,
        chunks_data: List[Tuple[int, str, List[float]]],
    ) -> List[DocumentChunk]:
        created_chunks = []
        for idx, text, emb in chunks_data:
            emb_384 = emb if len(emb) == 384 else None
            emb_768 = emb if len(emb) == 768 else None
            chunk = DocumentChunk(
                document_id=document_id,
                tenant_id=tenant_id,
                chunk_index=idx,
                content=text,
                embedding=emb_384,
                embedding_768=emb_768,
                embedding_json=json.dumps(emb),
            )
            self.session.add(chunk)
            created_chunks.append(chunk)

        # Update document count
        doc = await self.session.get(Document, document_id)
        if doc:
            doc.total_chunks = len(created_chunks)

        await self.session.commit()
        return created_chunks

    async def list_by_tenant(self, tenant_id: str) -> List[Document]:
        stmt = select(Document).where(Document.tenant_id == tenant_id)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_by_id(self, document_id: str, tenant_id: str) -> Optional[Document]:
        stmt = (
            select(Document)
            .options(selectinload(Document.chunks))
            .where(Document.id == document_id, Document.tenant_id == tenant_id)
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def delete_document(self, document_id: str, tenant_id: str) -> bool:
        doc = await self.get_by_id(document_id, tenant_id)
        if not doc:
            return False
        await self.session.delete(doc)
        await self.session.commit()
        return True

    async def replace_chunks(
        self,
        document_id: str,
        tenant_id: str,
        chunks_data: List[Tuple[int, str, List[float]]],
        *,
        new_title: Optional[str] = None,
        new_source_type: Optional[str] = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> Optional[Document]:
        """Atomically replace all chunks of a tenant document during re-indexing."""
        doc = await self.get_by_id(document_id, tenant_id)
        if not doc:
            return None

        await self.session.execute(
            delete(DocumentChunk).where(
                DocumentChunk.document_id == document_id,
                DocumentChunk.tenant_id == tenant_id,
            )
        )

        if new_title:
            doc.title = new_title
        if new_source_type:
            doc.source_type = new_source_type

        meta_str = json.dumps(meta, ensure_ascii=False) if meta else None
        for idx, text, emb in chunks_data:
            emb_384 = emb if len(emb) == 384 else None
            emb_768 = emb if len(emb) == 768 else None
            chunk = DocumentChunk(
                document_id=document_id,
                tenant_id=tenant_id,
                chunk_index=idx,
                content=text,
                embedding=emb_384,
                embedding_768=emb_768,
                embedding_json=json.dumps(emb),
                meta_json=meta_str,
            )
            self.session.add(chunk)

        doc.total_chunks = len(chunks_data)
        await self.session.commit()
        await self.session.refresh(doc)
        return doc

    async def search_similar_chunks(
        self,
        tenant_id: str,
        query_embedding: List[float],
        top_k: int = 5,
        include_episodes: bool = False,
        domain_id: Optional[str] = None,
    ) -> List[Tuple[DocumentChunk, float]]:
        # Native pgvector cosine distance on PostgreSQL
        from services.conversation.guide_context import NON_GUIDE_SOURCE_TYPES

        bind = self.session.bind
        is_postgres = bind and "postgresql" in str(bind.url)
        is_768 = len(query_embedding) == 768
        target_col = DocumentChunk.embedding_768 if is_768 else DocumentChunk.embedding

        if is_postgres:
            try:
                distance_expr = target_col.cosine_distance(query_embedding)
                filters = [DocumentChunk.tenant_id == tenant_id, target_col != None]
                if domain_id is not None:
                    filters.append(Document.domain_id == domain_id)
                if not include_episodes:
                    # Primary isolation: exclude non-guide document source types.
                    filters.append(Document.source_type.notin_(NON_GUIDE_SOURCE_TYPES))
                    # Defense in depth: content-prefix filters for episode/candidate drafts.
                    filters.append(~DocumentChunk.content.startswith("Call Conversation Episode"))
                    filters.append(~DocumentChunk.content.startswith("[CANDIDATE - PENDING REVIEW]"))
                stmt = (
                    select(DocumentChunk, (1.0 - distance_expr).label("score"))
                    .join(Document, Document.id == DocumentChunk.document_id)
                    .where(*filters)
                    .order_by(distance_expr.asc())
                    .limit(top_k)
                )
                res = await self.session.execute(stmt)
                rows = res.all()
                logger.info(
                    f"Executed native pgvector cosine search for tenant {tenant_id}, "
                    f"selected_chunk_count={len(rows)} include_episodes={include_episodes}."
                )
                return [(row[0], round(float(row[1]), 4)) for row in rows]
            except Exception as e:
                logger.warning(f"Native pgvector search failed ({e}), falling back to in-memory cosine search.")

        # In-memory cosine similarity fallback (for SQLite unit tests)
        fallback_filters = [DocumentChunk.tenant_id == tenant_id]
        if domain_id is not None:
            fallback_filters.append(Document.domain_id == domain_id)
        stmt = (
            select(DocumentChunk, Document.source_type)
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(*fallback_filters)
        )
        result = await self.session.execute(stmt)
        rows = list(result.all())
        all_chunks: List[DocumentChunk] = []
        for chunk, source_type in rows:
            if not include_episodes:
                if source_type in NON_GUIDE_SOURCE_TYPES:
                    continue
                if (chunk.content or "").startswith("Call Conversation Episode"):
                    continue
                if (chunk.content or "").startswith("[CANDIDATE - PENDING REVIEW]"):
                    continue
            all_chunks.append(chunk)

        scored_chunks = []
        for chunk in all_chunks:
            chunk_emb = chunk.embedding_768 if is_768 else chunk.embedding
            if chunk_emb is None and chunk.embedding_json:
                chunk_emb = json.loads(chunk.embedding_json)
            if chunk_emb:
                score = cosine_similarity(query_embedding, chunk_emb)
                scored_chunks.append((chunk, score))

        scored_chunks.sort(key=lambda x: x[1], reverse=True)
        return scored_chunks[:top_k]

    async def get_or_create_document(
        self,
        tenant_id: str,
        title: str,
        source_type: str = "voice_call",
    ) -> Document:
        """Find an existing document by title for the tenant, or create a new one."""
        stmt = select(Document).where(
            Document.tenant_id == tenant_id,
            Document.title == title,
        )
        res = await self.session.execute(stmt)
        doc = res.scalar_one_or_none()
        if not doc:
            doc = Document(tenant_id=tenant_id, title=title, source_type=source_type)
            self.session.add(doc)
            await self.session.commit()
            await self.session.refresh(doc)
        return doc

    async def append_chunk(
        self,
        document_id: str,
        tenant_id: str,
        content: str,
        embedding: List[float],
        meta: Optional[dict] = None,
    ) -> DocumentChunk:
        """Append a single newly learned knowledge chunk into pgvector."""
        stmt = select(DocumentChunk).where(DocumentChunk.document_id == document_id)
        res = await self.session.execute(stmt)
        existing_chunks = list(res.scalars().all())
        next_idx = len(existing_chunks)

        emb_384 = embedding if len(embedding) == 384 else None
        emb_768 = embedding if len(embedding) == 768 else None

        chunk = DocumentChunk(
            document_id=document_id,
            tenant_id=tenant_id,
            chunk_index=next_idx,
            content=content,
            embedding=emb_384,
            embedding_768=emb_768,
            embedding_json=json.dumps(embedding),
            meta_json=json.dumps(meta) if meta else None,
        )
        self.session.add(chunk)

        doc = await self.session.get(Document, document_id)
        if doc:
            doc.total_chunks = next_idx + 1

        await self.session.commit()
        await self.session.refresh(chunk)
        return chunk

    async def record_chunk_hit(
        self,
        chunk: DocumentChunk,
        variant_query: Optional[str] = None,
        updated_content: Optional[str] = None,
        updated_embedding: Optional[List[float]] = None,
    ) -> DocumentChunk:
        """Increment ask_count, track caller phrasing variants, and optionally refresh chunk content."""
        meta: Dict[str, Any] = {}
        if chunk.meta_json:
            try:
                parsed = json.loads(chunk.meta_json)
                if isinstance(parsed, dict):
                    meta = parsed
            except json.JSONDecodeError:
                meta = {}

        meta["ask_count"] = int(meta.get("ask_count", 1) or 1) + 1
        meta["last_asked_at"] = datetime.now(timezone.utc).isoformat()

        variants: List[str] = list(meta.get("variants") or [])
        if variant_query:
            clean_v = variant_query.strip()
            if clean_v and clean_v.lower() not in {v.lower() for v in variants}:
                variants.append(clean_v)
                meta["variants"] = variants[-5:]

        chunk.meta_json = json.dumps(meta, ensure_ascii=False)

        if updated_content:
            chunk.content = updated_content
        if updated_embedding:
            chunk.embedding = updated_embedding if len(updated_embedding) == 384 else None
            chunk.embedding_768 = updated_embedding if len(updated_embedding) == 768 else None
            chunk.embedding_json = json.dumps(updated_embedding)

        await self.session.commit()
        await self.session.refresh(chunk)
        return chunk
