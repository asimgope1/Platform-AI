"""Regression tests for section_summary RAG context injection and follow-up routing."""

import json
from types import SimpleNamespace

from providers.chat.ivr_mini_model import ivr_mini_brain
from services.conversation.response_generator import build_rag_context_with_summaries


def test_build_rag_context_with_summaries_dedup_and_malformed():
    c1 = SimpleNamespace(meta_json=json.dumps({"section_title": "Home Loan", "spoken_summary": "Home Loan overview."}))
    c2 = SimpleNamespace(meta_json=json.dumps({"section_title": "Home Loan", "spoken_summary": "Duplicate."}))
    c3 = SimpleNamespace(meta_json="{bad-json")
    retrieved = SimpleNamespace(chunks=[c1, c2, c3], chunk_texts=["Raw chunk 1", "Raw chunk 2"])

    ctx = build_rag_context_with_summaries(retrieved)
    assert ctx.count("[SECTION_SUMMARY: Home Loan]") == 1
    assert "Raw chunk 1" in ctx
    assert "Raw chunk 2" in ctx


def test_followup_application_location_eligibility_and_missing():
    ctx = (
        "[SECTION_SUMMARY: Home Loan]\n"
        "Home Loan provides housing finance. Eligibility: Age 21 to 60. "
        "Required documents: ID proof, Salary slips. "
        "Application steps: Visit any branch or apply online."
    )
    loc = ivr_mini_brain._synthesize_from_rag_chunks(ctx, "okay, where can i apply for this?", "en")
    assert loc is not None
    assert "Visit any branch" in loc
    assert "housing finance" not in loc  # did not repeat overview

    elig = ivr_mini_brain._synthesize_from_rag_chunks(ctx, "who is eligible?", "en")
    assert elig is not None and "Age 21 to 60" in elig

    docs = ivr_mini_brain._synthesize_from_rag_chunks(ctx, "what documents are required?", "en")
    assert docs is not None and "ID proof" in docs

    # Missing location abstains cleanly
    no_loc_ctx = "[SECTION_SUMMARY: Notice]\nGeneral information about the programme."
    no_loc = ivr_mini_brain._synthesize_from_rag_chunks(no_loc_ctx, "where can i apply for this?", "en")
    assert no_loc == "The available guide does not specify the exact application location."
