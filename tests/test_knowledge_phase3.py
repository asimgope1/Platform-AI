"""Phase 3 tests for structured knowledge extraction, conflict detection & multilingual questions."""

from services.knowledge.document_intelligence import ExtractedPage
from services.knowledge.structured_knowledge import (
    check_ocr_readiness,
    extract_structured_knowledge,
    generate_multilingual_questions,
)


def test_structured_extraction_and_page_traceability() -> None:
    pages = [
        ExtractedPage(
            page_number=2,
            section="Eligibility & Documents",
            text="Residents of Odisha are eligible. Required documents: Aadhaar card and salary slip.",
        ),
        ExtractedPage(
            page_number=4,
            section="Fees & Processing",
            text="Government fee is Rs. 30. Processing time is within 15 days.",
        ),
    ]
    facts = extract_structured_knowledge(
        tenant_id="t1",
        service_code="income_certificate",
        filename="Income_Guide.pdf",
        pages=pages,
    )
    assert all(f.verification_status == "pending" for f in facts)
    fee_facts = [f for f in facts if f.fact_type == "government_fees"]
    assert len(fee_facts) == 1
    assert fee_facts[0].page_number == 4
    assert fee_facts[0].section == "Fees & Processing"


def test_conflicting_fees_are_flagged() -> None:
    pages = [
        ExtractedPage(page_number=1, section="Summary", text="Government fee is ₹30."),
        ExtractedPage(page_number=5, section="Annexure", text="Application fee is ₹50."),
    ]
    facts = extract_structured_knowledge(
        tenant_id="t1",
        service_code="income_certificate",
        filename="Income_Guide.pdf",
        pages=pages,
    )
    fee_facts = [f for f in facts if f.fact_type == "government_fees"]
    assert len(fee_facts) == 2
    assert all(f.conflict_flagged for f in fee_facts)


def test_invalid_llm_json_recovery_and_no_invented_facts() -> None:
    pages = [ExtractedPage(page_number=1, section="Docs", text="Submit Aadhaar card for verification.")]
    facts = extract_structured_knowledge(
        tenant_id="t1",
        service_code="income_certificate",
        filename="Guide.pdf",
        pages=pages,
        llm_json_fn=lambda _: "{broken json",
    )
    assert len(facts) == 1
    assert not any(f.fact_type == "government_fees" for f in facts)


def test_multilingual_question_generation_and_deduplication() -> None:
    pages = [
        ExtractedPage(
            page_number=1,
            section="Overview",
            text="Government fee is Rs. 30. Processing time is within 15 days.",
        ),
        ExtractedPage(
            page_number=2,
            section="Duplicate",
            text="Government fee is Rs. 30.",
        ),
    ]
    facts = extract_structured_knowledge(
        tenant_id="t1",
        service_code="income_certificate",
        filename="Income_Guide.pdf",
        pages=pages,
    )
    qs = generate_multilingual_questions(facts, "Income Certificate")
    langs = {q.language for q in qs}
    assert {"en", "hi", "or", "hinglish"}.issubset(langs)
    # Deduplicated: only 1 COST question per language even though 2 fee facts existed
    en_cost = [q for q in qs if q.intent_type == "COST" and q.language == "en"]
    assert len(en_cost) == 1


def test_ocr_readiness_check_returns_structured_status() -> None:
    status = check_ocr_readiness()
    assert "tesseract_installed" in status
    assert set(status["languages"].keys()) == {"eng", "hin", "ori"}
