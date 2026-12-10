"""Regression tests for configurable Gemma timeout and extractive RAG fallback."""

import asyncio
from unittest.mock import AsyncMock, patch

from providers.chat.ivr_mini_model import IVRRAGMiniModelAdapter, ivr_mini_brain


def test_gemma_timeout_defaults_and_env_override(monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1")
    monkeypatch.setenv("OLLAMA_GEMMA_MODEL", "gemma2:2b")
    monkeypatch.setenv("GEMMA_TOPIC_TIMEOUT_SECONDS", "4.5")

    adapter = IVRRAGMiniModelAdapter()
    with patch("httpx.AsyncClient.post", side_effect=TimeoutError("timed out")):
        res = asyncio.run(adapter._confirm_topic_with_gemma("What is Subhadra?", "Subhadra Scheme text"))
    assert res is None


def test_extractive_fallback_synthesizes_from_verified_chunks():
    rag_ctx = (
        "Subhadra Scheme provides financial assistance of Rs 50,000 to eligible women "
        "residents of Odisha aged 21 to 60."
    )
    ans = ivr_mini_brain._synthesize_from_rag_chunks(rag_ctx, "tell me about subhadra scheme", "en")
    assert ans is not None
    assert "Subhadra" in ans


def test_source_aware_retrieval_excludes_voice_learning_by_default():
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
    from storage.database import Base
    from storage.models.tenant import Tenant
    from storage.models.document import Document, DocumentChunk
    from storage.repositories.document_repo import DocumentRepository

    async def _run():
        engine = create_async_engine("sqlite+aiosqlite:///:memory:")
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        SessionLocal = async_sessionmaker(engine, expire_on_commit=False)

        async with SessionLocal() as s:
            t = Tenant(id="t-src", name="Test Org")
            d = Document(id="d-src", tenant_id="t-src", title="Guide", source_type="upload", total_chunks=2)
            s.add_all([t, d])
            await s.flush()

            vec = [0.2] * 768
            s.add_all([
                DocumentChunk(
                    id="c-ep",
                    document_id="d-src",
                    tenant_id="t-src",
                    chunk_index=0,
                    content="Call Conversation Episode [Session 1]: I can assist you with Subhadra Scheme.",
                    embedding_768=vec,
                ),
                DocumentChunk(
                    id="c-pdf",
                    document_id="d-src",
                    tenant_id="t-src",
                    chunk_index=1,
                    content="Subhadra Scheme supports eligible women residents of Odisha.",
                    embedding_768=vec,
                ),
            ])
            await s.commit()

            repo = DocumentRepository(s)
            default_hits = await repo.search_similar_chunks("t-src", vec, top_k=5)
            assert [c.id for c, _ in default_hits] == ["c-pdf"]

            all_hits = await repo.search_similar_chunks("t-src", vec, top_k=5, include_episodes=True)
            assert len(all_hits) == 2

        await engine.dispose()

    asyncio.run(_run())


def test_source_type_voice_call_excluded_even_without_episode_prefix():
    """Factual retrieval must exclude source_type=voice_call, not only content prefixes."""
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
    from storage.database import Base
    from storage.models.tenant import Tenant
    from storage.models.document import Document, DocumentChunk
    from storage.repositories.document_repo import DocumentRepository

    async def _run():
        engine = create_async_engine("sqlite+aiosqlite:///:memory:")
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        SessionLocal = async_sessionmaker(engine, expire_on_commit=False)

        async with SessionLocal() as s:
            t = Tenant(id="t-src2", name="Test Org")
            d_guide = Document(id="d-guide", tenant_id="t-src2", title="Guide", source_type="pdf", total_chunks=1)
            d_voice = Document(id="d-voice", tenant_id="t-src2", title="Learnings", source_type="voice_call", total_chunks=1)
            s.add_all([t, d_guide, d_voice])
            await s.flush()

            # Voice chunk intentionally lacks the conversation-episode prefix.
            vec_guide = [0.1] * 768
            vec_voice = [0.9] * 768
            s.add_all([
                DocumentChunk(
                    id="c-guide",
                    document_id="d-guide",
                    tenant_id="t-src2",
                    chunk_index=0,
                    content="Subhadra Scheme supports eligible women residents of Odisha.",
                    embedding_768=vec_guide,
                ),
                DocumentChunk(
                    id="c-voice-noprefix",
                    document_id="d-voice",
                    tenant_id="t-src2",
                    chunk_index=0,
                    content="Subhadra pays exactly on the first of every month.",
                    embedding_768=vec_voice,
                ),
            ])
            await s.commit()

            repo = DocumentRepository(s)
            default_hits = await repo.search_similar_chunks("t-src2", vec_voice, top_k=5)
            assert [c.id for c, _ in default_hits] == ["c-guide"]
            assert all(c.id != "c-voice-noprefix" for c, _ in default_hits)

            all_hits = await repo.search_similar_chunks("t-src2", vec_voice, top_k=5, include_episodes=True)
            assert {c.id for c, _ in all_hits} == {"c-guide", "c-voice-noprefix"}

        await engine.dispose()

    asyncio.run(_run())


def test_portal_list_excluded_and_bare_ack_does_not_trigger_ticket():
    rag_ctx = (
        "Odisha government portals, the official Subhadra portal and guidelines, UIDAI, Income Tax Department/PAN service.\n"
        "The website describes Subhadra as an Odisha Government financial-assistance programme intended to support eligible women."
    )
    ans = ivr_mini_brain._synthesize_from_rag_chunks(rag_ctx, "tell me about the subhadra scheme", "en")
    assert ans is not None
    assert "financial-assistance programme" in ans
    assert "UIDAI" not in ans

    # Bare acknowledgement must not trigger ticket lookup
    ack_reply = ivr_mini_brain.synthesize(
        user_query="Okay.",
        messages=[],
        rag_context="",
        language="en",
        caller_phone="9876543210",
    )
    assert "Ticket" not in ack_reply
    assert "How else can I assist" in ack_reply

    # Explicit complaint status with 'Okay,' still proceeds
    explicit_reply = ivr_mini_brain.synthesize(
        user_query="Okay, check my complaint status",
        messages=[],
        rag_context="",
        language="en",
    )
    assert "How else can I assist" not in explicit_reply


def test_question_aware_extractive_prefers_substantive_over_directory():
    # Real Subhadra chunks 1, 3, 4
    rag_ctx = (
        "The Jana Seva Odisha Services page visibly lists eight service cards: Subhadra Scheme, Legal Documents, Caste.\n"
        "The website describes Subhadra as an Odisha Government financial-assistance programme intended to support eligible women.\n"
        "The application and supporting records undergo verification by the competent authority. Benefit is released only after approval."
    )
    ans = ivr_mini_brain._synthesize_from_rag_chunks(rag_ctx, "tell me about the subhadra scheme", "en")
    assert ans is not None
    assert "visibly lists" not in ans
    assert "financial-assistance programme" in ans

    # Generic non-Subhadra document
    other_ctx = (
        "Service Directory | Page 1.\n"
        "A Caste Certificate is an official proof of caste identity used for education and employment."
    )
    other_ans = ivr_mini_brain._synthesize_from_rag_chunks(other_ctx, "what is a caste certificate", "en")
    assert other_ans is not None
    assert "proof of caste identity" in other_ans
