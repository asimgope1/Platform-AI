"""Tests for Universal Multi-Domain Knowledge Extraction & Question Generation."""

from services.knowledge.document_intelligence import ExtractedPage
from services.knowledge.universal_knowledge import (
    DomainSchema,
    classify_universal_document,
    extract_universal_facts,
    generate_universal_questions,
    register_domain_schema,
)


def test_banking_domain_extraction_and_questions() -> None:
    pages = [
        ExtractedPage(
            page_number=1,
            section="Home Loan Terms",
            text="Home Loan interest rate is 8.5% per annum. Processing fee is ₹2500. CIBIL score 700+ is eligible.",
        )
    ]
    cls = classify_universal_document(pages)
    assert cls["category"] == "banking"
    facts = extract_universal_facts(
        tenant_id="t-bank",
        category=cls["category"],
        subject_code="home_loan",
        filename="HomeLoan.pdf",
        pages=pages,
    )
    types = {f.fact_type for f in facts}
    assert {"interest_rates", "pricing_or_fees", "eligibility"}.issubset(types)
    qs = generate_universal_questions(facts, "Home Loan")
    assert any(q.language == "hinglish" and "interest rate" in q.question_text for q in qs)


def test_ecommerce_domain_extraction_and_questions() -> None:
    pages = [
        ExtractedPage(
            page_number=1,
            section="Returns & Warranty",
            text="1 year manufacturer warranty included. Easy return within 7 days of delivery.",
        )
    ]
    cls = classify_universal_document(pages)
    assert cls["category"] == "ecommerce"
    facts = extract_universal_facts(
        tenant_id="t-shop",
        category="ecommerce",
        subject_code="smart_watch",
        filename="Warranty.pdf",
        pages=pages,
    )
    assert any(f.fact_type == "returns_and_refunds" for f in facts)
    qs = generate_universal_questions(facts, "Smart Watch")
    assert any(q.intent_type == "POLICY" and q.language == "en" for q in qs)


def test_custom_category_without_code_changes() -> None:
    register_domain_schema(
        DomainSchema(
            category="agriculture",
            keywords=("crop", "fertilizer", "subsidy"),
            field_rules=[("pricing_or_fees", r"(subsidy|rs\.?|₹)")],
        )
    )
    pages = [ExtractedPage(page_number=1, section="Subsidy", text="Kharif crop fertilizer subsidy is ₹1500 per acre.")]
    cls = classify_universal_document(pages, explicit_category="agriculture")
    assert cls["category"] == "agriculture"
    facts = extract_universal_facts(
        tenant_id="t-agri",
        category="agriculture",
        subject_code="crop_subsidy",
        filename="Agri.pdf",
        pages=pages,
    )
    assert len(facts) == 1
    assert facts[0].category == "agriculture"
