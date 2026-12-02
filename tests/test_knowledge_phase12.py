"""Phase 12 tests: Grounded answer engine, follow-up resolution, live-data separation, and evaluation."""

from services.knowledge.answer_engine import (
    answer_from_knowledge,
    is_live_operational_query,
    resolve_follow_up_query,
)
from services.knowledge.semantic_chunker import SemanticChunk


def _make_chunk(
    doc_id: str,
    page: int,
    section: str,
    content: str,
    vec: list[float],
    status: str = "draft",
) -> SemanticChunk:
    return SemanticChunk(
        chunk_id=f"{doc_id}-{page}",
        tenant_id="t1",
        document_id=doc_id,
        chunk_index=0,
        content=content,
        page_number=page,
        section=section,
        category="government",
        subcategory="SUBHADRA",
        organization_id="org1",
        document_version="1.0",
        language="en",
        source_reference=f"{doc_id}#p{page}",
        content_hash=f"h-{doc_id}-{page}",
        status=status,
        embedding=vec,
    )


def test_published_only_visibility_blocks_drafts():
    vec = [0.1] * 768
    draft_chunk = _make_chunk("doc-draft", 3, "Subhadra Scheme", "Subhadra Scheme provides Rs 50000.", vec)
    res = answer_from_knowledge(
        "What is Subhadra Scheme?",
        chunks=[draft_chunk],
        query_embedding=vec,
        published_doc_ids=set(),
        include_drafts=False,
    )
    assert res.abstained is True
    assert res.abstention_reason == "no_published_knowledge"


def test_follow_up_context_resolution():
    history = [{"role": "user", "content": "What is the Subhadra Scheme?"}]
    resolved = resolve_follow_up_query("Who is eligible?", history)
    assert "Subhadra Scheme" in resolved
    assert "Who is eligible?" in resolved


def test_live_operational_query_separated_from_static_rag():
    assert is_live_operational_query("What is my order status?") is True
    res = answer_from_knowledge(
        "What is my order status?",
        chunks=[],
        query_embedding=[0.1] * 768,
    )
    assert res.requires_live_tool is True
    assert res.abstained is True


def test_multilingual_grounded_answer_with_citations():
    vec = [0.2] * 768
    pub_chunk = _make_chunk(
        "doc-pub",
        3,
        "Subhadra Scheme",
        "Subhadra Scheme supports eligible women residents of Odisha aged 21 to 60.",
        vec,
        status="published",
    )
    for lang, q in [
        ("en", "What is Subhadra Scheme?"),
        ("hi", "सुभद्रा योजना क्या है?"),
        ("or", "ସୁଭଦ୍ରା ଯୋଜନା କଣ?"),
        ("hinglish", "Subhadra scheme ke liye eligibility kya hai?"),
    ]:
        res = answer_from_knowledge(
            q,
            chunks=[pub_chunk],
            query_embedding=vec,
            language=lang,
            published_doc_ids={"doc-pub"},
        )
        assert res.abstained is False
        assert res.language == lang
        assert len(res.citations) >= 1
        assert res.citations[0]["page_number"] == 3


def test_security_matrix_blocks_non_published_statuses():
    vec = [0.2] * 768
    for blocked_status in ("draft", "pending_approval", "approved", "superseded", "archived"):
        c = _make_chunk(
            f"doc-{blocked_status}",
            1,
            "Test",
            "Sensitive unpublished content.",
            vec,
            status=blocked_status,
        )
        res = answer_from_knowledge(
            "Sensitive unpublished content",
            chunks=[c],
            query_embedding=vec,
            published_doc_ids={f"doc-{blocked_status}"},
        )
        assert res.abstained is True
        assert res.citations == []
