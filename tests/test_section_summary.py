"""Phase 6 tests: Generic section-aware parsing, spoken summaries, and retrieval selection."""

from providers.chat.ivr_mini_model import ivr_mini_brain
from services.knowledge.document_intelligence import ExtractedPage
from services.knowledge.section_summary import build_spoken_summary, parse_sections


def test_numbered_and_named_sections_with_subsections():
    pages = [
        ExtractedPage(
            page_number=1,
            text=(
                "Table of Contents\n"
                "1. Home Loan .... 2\n"
                "Research date: 01 Jan 2026\n"
                "1. Home Loan\n"
                "Home Loan provides housing finance for salaried and self-employed applicants.\n"
                "Eligibility\n"
                "- Age 21 to 60 years\n"
                "- Minimum monthly income Rs 25,000\n"
                "Required documents\n"
                "- ID proof\n"
                "- Salary slips\n"
                "How to apply\n"
                "- Submit application online or at any branch\n"
            ),
            section="General",
        )
    ]
    secs = parse_sections(pages)
    assert len(secs) == 1
    assert secs[0].section_title == "Home Loan"
    summary = build_spoken_summary(secs[0])
    assert summary is not None
    assert "housing finance" in summary
    assert "Age 21 to 60 years" in summary
    assert "ID proof" in summary
    assert "Submit application online" in summary
    assert "Table of Contents" not in summary


def test_named_unnumbered_heading_and_missing_subsections():
    pages = [
        ExtractedPage(
            page_number=2,
            text=(
                "Account Opening\n"
                "Savings accounts can be opened with basic KYC verification.\n"
            ),
            section="General",
        )
    ]
    secs = parse_sections(pages)
    assert len(secs) == 1
    summary = build_spoken_summary(secs[0])
    assert summary is not None
    assert "KYC verification" in summary
    assert "Eligibility:" not in summary


def test_multiple_sections_and_insufficient_section_rejected():
    pages = [
        ExtractedPage(
            page_number=1,
            text=(
                "1. Empty Notice\n"
                "Short.\n"
                "2. Crop Insurance\n"
                "Crop Insurance protects registered farmers against natural calamity losses.\n"
            ),
            section="General",
        )
    ]
    secs = parse_sections(pages)
    assert len(secs) == 2
    assert build_spoken_summary(secs[0]) is None
    s2 = build_spoken_summary(secs[1])
    assert s2 is not None and "natural calamity losses" in s2


def test_synthesize_prefers_matching_section_summary_and_rejects_unrelated():
    rag_ctx = (
        "[SECTION_SUMMARY: Home Loan]\n"
        "Home Loan provides housing finance for salaried applicants. Required documents: ID proof, Salary slips.\n"
        "[SECTION_SUMMARY: Crop Insurance]\n"
        "Crop Insurance protects registered farmers against natural calamity losses."
    )
    ans = ivr_mini_brain._synthesize_from_rag_chunks(rag_ctx, "tell me about home loan", "en")
    assert ans is not None
    assert "housing finance" in ans
    assert "Crop Insurance" not in ans

    # Unrelated query does not match either section summary
    unrelated = ivr_mini_brain._synthesize_from_rag_chunks(rag_ctx, "what is the weather on mars", "en")
    assert unrelated is None or "mars" not in unrelated.lower()
