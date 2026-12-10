from dataclasses import asdict
import pytest
from services.knowledge.semantic_chunker import (
    CanonicalChunk,
    ChunkType,
    KnowledgeCategory,
    SemanticChunk,
    semantic_chunk_text,
)


def test_all_15_chunk_types_and_categories_defined():
    expected_types = {
        "FACT", "FAQ", "PROCEDURE", "ELIGIBILITY", "DOCUMENT_LIST",
        "FEE", "TIMELINE", "POLICY", "CONTACT", "TROUBLESHOOTING",
        "COMPARISON", "EXCEPTION", "GENERAL", "GLOSSARY", "WORKFLOW",
    }
    assert {ct.value for ct in ChunkType} == expected_types
    assert len(KnowledgeCategory) == 17


def test_procedure_with_attached_warning_stays_together():
    doc = (
        "Application Process\n\n"
        "Step 1: Visit the designated service centre.\n"
        "Step 2: Submit the required documents.\n"
        "Step 3: Complete the application process.\n"
        "Important: Additional requirements may apply in specific circumstances."
    )
    chunks = semantic_chunk_text(doc, document_id="d1", document_name="Guide.pdf")
    assert len(chunks) == 1
    assert chunks[0].chunk_type == ChunkType.PROCEDURE
    assert "Important: Additional requirements" in chunks[0].content


def test_eligibility_documents_faq_and_fee_classification():
    doc = (
        "Eligibility Criteria\n\nEligible women residents aged 21 to 60.\n\n"
        "Required Documents\n\n- Aadhaar Card\n- Bank Passbook\n\n"
        "FAQ\n\nQuestion: How much does it cost?\nAnswer: 50 rupees.\n\n"
        "Service Fee\n\nThe application fee is Rs. 50."
    )
    chunks = semantic_chunk_text(doc, document_id="d2", document_name="Guide.pdf")
    types = {c.chunk_type for c in chunks}
    assert ChunkType.ELIGIBILITY in types
    assert ChunkType.DOCUMENT_LIST in types
    assert ChunkType.FAQ in types
    assert ChunkType.FEE in types


def test_long_document_splitting_no_midword_cut():
    para = " ".join(f"word{i}" for i in range(120))
    doc = f"Long Section\n\n{para}\n\n{para}"
    chunks = semantic_chunk_text(doc, document_id="d3", document_name="Long.pdf", max_words=100)
    assert len(chunks) >= 2
    for c in chunks:
        assert c.title == "Long Section"
        assert "Long Section" in c.content
        for w in c.content.split():
            if w.startswith("word"):
                assert w[4:].isdigit()


def test_multilingual_hindi_odia_and_mixed_preserved():
    doc = (
        "हिंदी जानकारी\n\nआप आवेदन पत्र जमा कर सकते हैं।\n\n"
        "ଓଡ଼ିଆ ସୂଚନା\n\nଆବେଦନକାରୀଙ୍କ ଆଧାର କାର୍ଡ ଆବଶ୍ୟକ।\n\n"
        "Mixed Section\n\nYour PAN application जमा हो गया है।"
    )
    chunks = semantic_chunk_text(doc, document_id="d4", document_name="Multi.pdf")
    joined = "\n".join(c.content for c in chunks)
    assert "आवेदन पत्र" in joined
    assert "ଆଧାର କାର୍ଡ" in joined
    assert "PAN application जमा हो गया है।" in joined


def test_canonical_chunk_serialization_and_governance_alias():
    assert SemanticChunk is CanonicalChunk
    chunk = CanonicalChunk(
        chunk_id="c1",
        document_id="d1",
        chunk_type=ChunkType.FACT,
        category=KnowledgeCategory.GENERAL_INFO,
        title="Test",
        topic="test",
        content="Verified fact.",
        source={"document_name": "Guide.pdf", "page_start": 1},
    )
    data = asdict(chunk)
    assert data["chunk_type"] == ChunkType.FACT
    assert data["source"]["document_name"] == "Guide.pdf"


def test_bullets_do_not_overwrite_parent_heading():
    doc = (
        "3. Caste Certificate\n\n"
        "\x7f Aadhaar card\n\n"
        "• Residence certificate\n\n"
        "- Income-related documents\n\n"
        "* Passport-size photograph"
    )
    chunks = semantic_chunk_text(doc, document_id="d5", document_name="Bullets.pdf")
    assert len(chunks) >= 1
    for c in chunks:
        assert c.title == "3. Caste Certificate"
        assert "3. Caste Certificate" in c.content
