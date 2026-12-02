import json
from types import SimpleNamespace

from providers.chat.ivr_mini_model import ivr_mini_brain
from services.conversation.response_generator import build_rag_context_with_summaries
from services.knowledge.retrieval_service import HybridRetrievalService


def _make_chunk(content: str, title: str, spoken_summary: str = "") -> SimpleNamespace:
    meta = {"section_title": title}
    if spoken_summary:
        meta["spoken_summary"] = spoken_summary
    return SimpleNamespace(content=content, meta_json=json.dumps(meta))


def test_context_truncation_preserves_complete_section_summary():
    """Q2: Complete [SECTION_SUMMARY: ...] blocks survive even when raw chunks exceed max_chars."""
    subhadra_summary = (
        "Eligibility: Women aged 21 to 60 with annual family income up to Rs 2,50,000. "
        "Required documents: Aadhaar card, bank passbook, income certificate. "
        "Application steps: Apply at Mo Seba Kendra or Jana Seva Kendra."
    )
    chunks = [
        _make_chunk("Income Certificate raw chunk " * 40, "Income Certificate", "Income certificate summary."),
        _make_chunk("Subhadra raw chunk with 2,50,000 limit " * 40, "Subhadra Scheme", subhadra_summary),
    ]
    retrieved = SimpleNamespace(
        chunks=chunks,
        chunk_texts=[c.content for c in chunks],
    )
    ctx = build_rag_context_with_summaries(retrieved, max_chars=500)
    assert f"[SECTION_SUMMARY: Subhadra Scheme]\n{subhadra_summary}" in ctx
    assert "[SECTION_SUMMARY: Income Certificate]\nIncome certificate summary." in ctx


def test_org_identity_hybrid_boost_retrieves_status_chunk():
    """Q19: Organisation-status chunk is boosted above generic Odisha/Government chunks."""
    generic_chunk = _make_chunk(
        "Jana Seva Kendra helps citizens in Odisha apply for government schemes.",
        "General Services",
    )
    status_chunk = _make_chunk(
        "Jana Seva is an independent facilitation centre and is not a government organisation.",
        "About Jana Seva",
    )
    reranked = HybridRetrievalService.hybrid_rerank(
        query="Is Jana Seva directly connected to the Odisha Government?",
        raw_results=[(generic_chunk, 0.80), (status_chunk, 0.75)],
        top_k=2,
    )
    assert reranked[0][0] is status_chunk


def test_missing_org_evidence_causes_abstention():
    """Q19: Without organisation-status evidence, never claim positive government affiliation."""
    ctx = "[SECTION_SUMMARY: General]\nJana Seva helps with Odisha certificates."
    reply = ivr_mini_brain._synthesize_from_rag_chunks(
        ctx,
        "is jana seva directly connected to the odisha government?",
        "en",
    )
    assert reply is not None
    assert "does not confirm" in reply.lower()
    assert "yes" not in reply.lower()


def test_lost_pan_does_not_invent_income_tax_department():
    """Q15: Lost PAN question must not invent contacting the Income Tax Department."""
    ctx = (
        "[SECTION_SUMMARY: PAN Card Services]\n"
        "PAN correction and reprint are supported through an authorised PAN service provider or official channel."
    )
    reply = ivr_mini_brain._synthesize_from_rag_chunks(
        ctx,
        "what should i do if i lose my pan card?",
        "en",
    )
    assert reply is not None
    assert "income tax department" not in reply.lower()
    assert "authorised pan service provider" in reply.lower() or "official pan channel" in reply.lower()


def test_existing_followup_routing_preserved():
    """Existing eligibility, documents, and application-location routing still works."""
    ctx = (
        "[SECTION_SUMMARY: Subhadra Scheme]\n"
        "Eligibility: Women aged 21 to 60. "
        "Required documents: Aadhaar and bank passbook. "
        "Application steps: Apply at Jana Seva Kendra."
    )
    assert "Women aged 21 to 60" in ivr_mini_brain._synthesize_from_rag_chunks(ctx, "who is eligible?", "en")
    assert "Aadhaar and bank passbook" in ivr_mini_brain._synthesize_from_rag_chunks(ctx, "what documents are required?", "en")
    assert "Jana Seva Kendra" in ivr_mini_brain._synthesize_from_rag_chunks(ctx, "where can i apply?", "en")
