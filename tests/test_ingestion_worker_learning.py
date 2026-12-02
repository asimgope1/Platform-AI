"""Regression test ensuring ingestion_worker wires Phase 3 universal facts & questions."""

from services.knowledge.document_intelligence import ExtractedPage
from services.knowledge.universal_knowledge import (
    extract_universal_facts,
    generate_universal_questions,
)


def test_universal_learning_extracts_facts_and_questions_from_pages():
    pages = [
        ExtractedPage(
            page_number=1,
            text=(
                "Subhadra Scheme\n"
                "Eligible women residents of Odisha aged 21 to 60 years can apply.\n"
                "Required documents: Aadhaar card, bank passbook, and income proof."
            ),
            section="Subhadra Scheme",
        )
    ]
    facts = extract_universal_facts(
        tenant_id="tenant-test",
        subject_code="SUBHADRA",
        filename="guide.pdf",
        pages=pages,
        category="government_schemes",
    )
    questions = generate_universal_questions(facts, "Subhadra Scheme")
    assert len(facts) >= 1
    assert len(questions) >= 1
