"""Cross-tenant and cross-domain retrieval isolation tests (SQLite in-memory)."""

from __future__ import annotations

import json
import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from storage.database import Base
from storage.models.tenant import Tenant
from storage.models.domain import Domain
from storage.models.document import Document, DocumentChunk
from storage.repositories.document_repo import DocumentRepository


@pytest.mark.asyncio
async def test_domain_and_tenant_isolation_in_search_similar_chunks():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False)
    async with engine.begin() as conn:
        await conn.run_sync(
            Base.metadata.create_all,
            tables=[
                Tenant.__table__,
                Domain.__table__,
                Document.__table__,
                DocumentChunk.__table__,
            ],
        )

    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    emb = [1.0, 0.0, 0.0, 0.0]

    async with session_factory() as session:
        t_a = Tenant(id="tenant-a", name="Tenant A")
        t_b = Tenant(id="tenant-b", name="Tenant B")
        d_a1 = Domain(id="dom-a1", tenant_id="tenant-a", slug="janaseva", name="Jana Seva")
        d_a2 = Domain(id="dom-a2", tenant_id="tenant-a", slug="banking", name="Banking")
        d_b1 = Domain(id="dom-b1", tenant_id="tenant-b", slug="health", name="Health")
        session.add_all([t_a, t_b, d_a1, d_a2, d_b1])

        doc_a1 = Document(id="doc-a1", tenant_id="tenant-a", domain_id="dom-a1", title="Subhadra Guide", source_type="guide")
        doc_a2 = Document(id="doc-a2", tenant_id="tenant-a", domain_id="dom-a2", title="Savings Account", source_type="guide")
        doc_b1 = Document(id="doc-b1", tenant_id="tenant-b", domain_id="dom-b1", title="Clinic Hours", source_type="guide")
        session.add_all([doc_a1, doc_a2, doc_b1])

        session.add_all([
            DocumentChunk(id="c-a1", document_id="doc-a1", tenant_id="tenant-a", chunk_index=0, content="Subhadra scheme eligibility", embedding_json=json.dumps(emb)),
            DocumentChunk(id="c-a2", document_id="doc-a2", tenant_id="tenant-a", chunk_index=0, content="Savings account interest rate", embedding_json=json.dumps(emb)),
            DocumentChunk(id="c-b1", document_id="doc-b1", tenant_id="tenant-b", chunk_index=0, content="Clinic open 9am to 5pm", embedding_json=json.dumps(emb)),
        ])
        await session.commit()

        repo = DocumentRepository(session)

        # 1. Domain A1 only
        res_a1 = await repo.search_similar_chunks("tenant-a", emb, top_k=5, domain_id="dom-a1")
        assert [c.id for c, _ in res_a1] == ["c-a1"]

        # 2. Domain A2 only
        res_a2 = await repo.search_similar_chunks("tenant-a", emb, top_k=5, domain_id="dom-a2")
        assert [c.id for c, _ in res_a2] == ["c-a2"]

        # 3. Tenant A requesting Tenant B's domain -> empty (no cross-tenant leakage)
        res_cross = await repo.search_similar_chunks("tenant-a", emb, top_k=5, domain_id="dom-b1")
        assert res_cross == []

        # 4. No matching domain -> empty (no cross-domain fallback)
        res_missing = await repo.search_similar_chunks("tenant-a", emb, top_k=5, domain_id="dom-nonexistent")
        assert res_missing == []

        # 5. Legacy call without domain_id -> preserves existing tenant-wide behavior
        res_legacy = await repo.search_similar_chunks("tenant-a", emb, top_k=5)
        assert {c.id for c, _ in res_legacy} == {"c-a1", "c-a2"}

    await engine.dispose()
