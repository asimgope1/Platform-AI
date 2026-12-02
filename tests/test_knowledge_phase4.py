"""Phase 4 tests for universal semantic chunking & 768-dim E5 embedding pipeline."""

import pytest
from services.knowledge.document_intelligence import ExtractedPage
from services.knowledge.semantic_chunker import chunk_extracted_pages, embed_semantic_chunks


def _fake_e5_embed(texts: list[str]) -> list[list[float]]:
    assert all(t.startswith("passage: ") for t in texts)
    return [[0.01] * 768 for _ in texts]


def test_heading_table_multilingual_chunking_and_traceability() -> None:
    pages = [
        ExtractedPage(
            page_number=3,
            section="Fees & Eligibility",
            text="Eligible applicants must be residents.\n\nProcessing time is 15 days.",
            tables=[[["Category", "Fee"], ["General", "₹30"]]],
        )
    ]
    res = chunk_extracted_pages(
        tenant_id="t1",
        organization_id="org1",
        document_id="doc1",
        filename="Guide.pdf",
        pages=pages,
        category="banking",
        document_version="2.0",
    )
    assert not res.ocr_incomplete
    assert len(res.chunks) == 2
    assert all(c.status == "draft" for c in res.chunks)
    assert all(c.page_number == 3 and c.section == "Fees & Eligibility" for c in res.chunks)
    assert "General | ₹30" in res.chunks[1].content


def test_duplicate_prevention_and_tenant_isolation() -> None:
    pages = [
        ExtractedPage(page_number=1, section="S1", text="Same policy paragraph repeated twice."),
        ExtractedPage(page_number=2, section="S2", text="Same policy paragraph repeated twice."),
    ]
    r1 = chunk_extracted_pages(tenant_id="t1", document_id="d1", filename="a.txt", pages=pages)
    r2 = chunk_extracted_pages(tenant_id="t2", document_id="d1", filename="a.txt", pages=pages)
    assert len(r1.chunks) == 1
    assert r1.chunks[0].content_hash != r2.chunks[0].content_hash


def test_ocr_incomplete_page_blocks_empty_embedding() -> None:
    pages = [ExtractedPage(page_number=1, section="Scan", text="", ocr_required=True, ocr_applied=False, ocr_error="no tesseract")]
    res = chunk_extracted_pages(tenant_id="t1", document_id="d1", filename="scan.pdf", pages=pages)
    assert res.ocr_incomplete is True
    assert len(res.chunks) == 0
    assert len(res.warnings) == 1


def test_e5_embedding_validation_retry_and_zero_vector_rejection() -> None:
    pages = [ExtractedPage(page_number=1, section="Policy", text="Return policy allows 7-day returns.")]
    res = chunk_extracted_pages(tenant_id="t1", document_id="d1", filename="shop.txt", pages=pages, category="ecommerce")

    attempts = {"n": 0}

    def flaky_embed(texts: list[str]) -> list[list[float]]:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise TimeoutError("transient")
        return _fake_e5_embed(texts)

    embedded = embed_semantic_chunks(res.chunks, embed_fn=flaky_embed, max_retries=2)
    assert attempts["n"] == 2
    assert len(embedded[0].embedding) == 768

    with pytest.raises(ValueError, match="zero-vector"):
        embed_semantic_chunks(res.chunks, embed_fn=lambda ts: [[0.0] * 768 for _ in ts])

    with pytest.raises(ValueError, match="dimension"):
        embed_semantic_chunks(res.chunks, embed_fn=lambda ts: [[0.1] * 384 for _ in ts])
