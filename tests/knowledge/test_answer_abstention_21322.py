"""Task 21322 — evidence-grounded answering and abstention suite."""
from __future__ import annotations

import json
import re
from types import SimpleNamespace

import pytest

from services.knowledge.answer_grounding import (
    Answerability,
    abstention_text,
    answer_supported_by_evidence,
    ensure_caveats,
    find_forbidden_inventions,
    ground_answer,
    ground_compound_answers,
    to_voice_friendly,
)
from services.knowledge.evidence_acceptance import EvidenceOutcome, accept_evidence


GUIDE = "a360feef-af2c-4f81-8af8-3959ab4e3484"
VOICE = "07d6f8d5-f03f-40bd-b80d-8107ee19922b"

PAN_A = "586bcc81-4d0a-4273-8acb-6dac8bc39429"
PAN_B = "0268e40a-aaa9-44e5-8c2b-5ca22470ab4a"
BONA_A = "6c3a6040-1719-4b9f-b855-c636ffd802b2"
BONA_B = "6cbfa457-780d-487a-b174-cbac7b92e4d3"
SUB_A = "adc18a61-1de1-4de4-a583-d47ac70b0661"
SUB_B = "67254a2f-508e-40eb-acd2-a1afc4d13775"
INC = "ab0d3624-6a7b-4096-bd91-a93f6e041aa6"
SCOPE = "0ad0b1bf-150f-47a1-b71f-007a246b9f46"
OVERVIEW = "e16fc2be-7419-48cd-b468-9e6098155d5e"


def _chunk(cid, *, page, section, content, document_id=GUIDE, category="service"):
    return SimpleNamespace(
        id=cid,
        document_id=document_id,
        content=content,
        meta_json=json.dumps(
            {
                "page_number": page,
                "section_title": section,
                "category": category,
                "verified": True,
            }
        ),
    )


PAN_CONTENT = (
    "PAN Card Services. The Services page advertises PAN application, correction and duplicate services. "
    "It does not publish detailed eligibility or document requirements. "
    "Never apply for a second PAN."
)
BONA_CONTENT = (
    "Bonafide Certificate. The Services page advertises application and acquisition assistance for bonafide certificates. "
    "There is no single statewide eligibility rule; each institution sets its own criteria. "
    "Documents often required are indicative general guidance and may vary by institution."
)
SUB_CONTENT = (
    "Subhadra Scheme provides financial assistance for eligible women residents of Odisha aged 18 to 60 "
    "with annual family income up to Rs 2,50,000. Receiving Rs 50,000 is not a guarantee; "
    "final approval rests with the competent authority."
)
INC_CONTENT = (
    "Income Certificate certifies annual family income. Eligibility requires identity, residence and income proof. "
    "Documents typically include Aadhaar, salary slip or ITR, and residence proof. Fees are set by the authority."
)


# ── Supported ───────────────────────────────────────────────────────────────


def test_pan_application_supported():
    scored = [(_chunk(PAN_A, page=8, section="7. PAN Card", content=PAN_CONTENT), 0.82)]
    res = ground_answer("How do I apply for a PAN card?", scored)
    assert res.abstained is False
    assert res.grounded is True
    assert res.answerability == Answerability.ANSWERABLE
    assert "pan" in res.text.lower()
    assert any(a.chunk_id == PAN_A for a in res.attributions)
    assert any(8 in a.page_numbers for a in res.attributions)


def test_pan_correction_supported():
    scored = [(_chunk(PAN_A, page=8, section="7. PAN Card", content=PAN_CONTENT), 0.8)]
    res = ground_answer("How do I correct my PAN card details?", scored)
    assert res.grounded is True
    assert "correction" in res.text.lower() or "pan" in res.text.lower()


def test_bonafide_availability_supported():
    scored = [(_chunk(BONA_A, page=9, section="8. Bonafide", content=BONA_CONTENT), 0.81)]
    res = ground_answer("Can I apply for a bonafide certificate at Jana Seva?", scored)
    assert res.grounded is True
    assert "bonafide" in res.text.lower()


def test_bonafide_eligibility_caveat_preserved():
    scored = [(_chunk(BONA_B, page=9, section="8. Bonafide notes", content=BONA_CONTENT), 0.84)]
    res = ground_answer("Is there a statewide bonafide eligibility rule?", scored, draft="You are eligible for Bonafide.")
    assert "statewide" in res.text.lower() or "institution" in res.text.lower()
    assert "no single statewide" in " ".join(res.caveats_preserved) or "institution" in res.text.lower()


def test_bonafide_indicative_checklist():
    scored = [(_chunk(BONA_A, page=9, section="8. Bonafide docs", content=BONA_CONTENT), 0.8)]
    res = ground_answer(
        "What documents are needed for bonafide certificate?",
        scored,
        draft="You must submit Aadhaar and school ID for every institution.",
    )
    assert "indicative" in res.text.lower() or "may vary" in res.text.lower()


def test_income_certificate_supported():
    scored = [(_chunk(INC, page=6, section="5. Income", content=INC_CONTENT), 0.83)]
    res = ground_answer("What is an income certificate used for?", scored)
    assert res.grounded is True
    assert "income" in res.text.lower()


def test_subhadra_supported_with_caveat():
    scored = [
        (_chunk(SUB_A, page=3, section="Subhadra", content=SUB_CONTENT), 0.85),
        (_chunk(SUB_B, page=3, section="Subhadra notes", content=SUB_CONTENT), 0.8),
    ]
    res = ground_answer("Is the Subhadra benefit of 50000 guaranteed?", scored, draft="Yes, you get 50000.")
    assert "not a guarantee" in res.text.lower() or "guarantee" in res.text.lower()


# ── Unsupported ─────────────────────────────────────────────────────────────


def test_exact_pan_fee_abstains():
    scored = [(_chunk(PAN_A, page=8, section="7. PAN Card", content=PAN_CONTENT), 0.77)]
    res = ground_answer("What is the exact government fee for a PAN card?", scored)
    assert res.abstained is True or res.answerability in (Answerability.INSUFFICIENT, Answerability.PARTIAL)
    assert "fee" in res.text.lower()
    assert "does not specify" in res.text.lower() or "don't have" in res.text.lower() or "do not have" in res.text.lower()
    assert "₹" not in res.text and not re_search_amount_claim(res.text)


def re_search_amount_claim(text: str) -> bool:
    import re

    return bool(re.search(r"(?i)(?:fee|cost)\s+is\s+(?:rs\.?|₹)?\s*\d", text or ""))


def test_exact_bonafide_fee_abstains():
    scored = [(_chunk(BONA_A, page=9, section="8. Bonafide", content=BONA_CONTENT), 0.7)]
    res = ground_answer("What is the exact Bonafide application fee?", scored)
    assert res.answerability in (Answerability.INSUFFICIENT, Answerability.PARTIAL)
    assert "fee" in res.text.lower()
    assert "does not specify" in res.text.lower() or "don't have" in res.text.lower() or "do not have" in res.text.lower()


def test_exact_processing_time_abstains():
    scored = [(_chunk(INC, page=6, section="Income", content=INC_CONTENT), 0.7)]
    res = ground_answer("What is the exact processing time for an income certificate?", scored)
    assert (
        "processing time" in res.text.lower()
        or "does not specify" in res.text.lower()
        or "don't have" in res.text.lower()
        or "do not have" in res.text.lower()
    )


def test_exact_subhadra_date_abstains():
    scored = [(_chunk(SUB_A, page=3, section="Subhadra", content=SUB_CONTENT), 0.75)]
    res = ground_answer("What is the exact Subhadra instalment payment date?", scored)
    assert res.abstained or res.answerability in (Answerability.INSUFFICIENT, Answerability.PARTIAL)
    assert "date" in res.text.lower()


def test_unsupported_pan_eligibility_not_invented():
    scored = [(_chunk(PAN_A, page=8, section="PAN", content=PAN_CONTENT), 0.8)]
    res = ground_answer(
        "Who is eligible for a PAN card under Odisha state rules?",
        scored,
        draft="All Odisha residents aged 18+ with Aadhaar are mandatory eligible for PAN.",
    )
    # Draft invents eligibility — must be rejected or rewritten from evidence
    assert "mandatory eligible" not in res.text.lower()


def test_unsupported_pan_documents_not_invented():
    scored = [(_chunk(PAN_A, page=8, section="PAN", content=PAN_CONTENT), 0.8)]
    res = ground_answer(
        "What documents are mandatory for every PAN application?",
        scored,
        draft="You must submit passport, utility bill and Rs 110 fee for every PAN.",
    )
    assert "rs 110" not in res.text.lower()
    assert "passport" not in res.text.lower() or answer_supported_by_evidence(res.text, PAN_CONTENT)


def test_unrelated_weather_abstains():
    scored = [(_chunk(OVERVIEW, page=1, section="Cover", content="Service directory listing."), 0.4)]
    res = ground_answer("What is the weather in Bhubaneswar today?", scored, guide_sufficient=False)
    assert res.abstained is True
    assert res.grounded is False


# ── Partial ─────────────────────────────────────────────────────────────────


def test_partial_process_plus_unsupported_fee():
    scored = [(_chunk(PAN_A, page=8, section="PAN", content=PAN_CONTENT), 0.82)]
    res = ground_answer("How do I apply for PAN and what is the exact government fee?", scored)
    assert res.answerability == Answerability.PARTIAL
    assert "fee" in res.text.lower()
    assert "does not specify" in res.text.lower() or "don't have" in res.text.lower() or "do not have" in res.text.lower()
    assert "pan" in res.text.lower() or "application" in res.text.lower() or "correction" in res.text.lower()


def test_partial_availability_vs_universal_eligibility():
    scored = [(_chunk(BONA_B, page=9, section="Bonafide notes", content=BONA_CONTENT), 0.84)]
    res = ground_answer(
        "What is the Bonafide Certificate eligibility and exact application fee?",
        scored,
    )
    assert res.answerability in (Answerability.PARTIAL, Answerability.ANSWERABLE)
    assert "statewide" in res.text.lower() or "institution" in res.text.lower()
    assert "fee" in res.text.lower()
    assert "does not specify" in res.text.lower() or "don't have" in res.text.lower() or "do not have" in res.text.lower()


def test_compound_one_supported_one_unsupported():
    pan = [(_chunk(PAN_A, page=8, section="PAN", content=PAN_CONTENT), 0.8)]
    bona = [(_chunk(BONA_B, page=9, section="Bonafide", content=BONA_CONTENT), 0.8)]
    res = ground_compound_answers(
        ["What is the exact PAN fee?", "What is Bonafide eligibility?"],
        {"pan": pan, "bonafide": bona},
    )
    assert res.answerability == Answerability.PARTIAL
    assert "fee" in res.text.lower()
    assert "bonafide" in res.text.lower() or "institution" in res.text.lower() or "statewide" in res.text.lower()


def test_compound_both_insufficient():
    scored = [(_chunk(OVERVIEW, page=1, section="Cover", content="Directory only."), 0.3)]
    res = ground_compound_answers(
        ["What is the weather today?", "Who won the cricket world cup?"],
        {"all": scored},
    )
    assert res.answerability == Answerability.INSUFFICIENT
    assert res.abstained is True


# ── Evidence integrity ──────────────────────────────────────────────────────


def test_attribution_includes_chunk_and_page():
    scored = [(_chunk(PAN_A, page=8, section="PAN", content=PAN_CONTENT), 0.9)]
    res = ground_answer("Tell me about PAN application", scored)
    assert res.attributions
    assert res.attributions[0].chunk_id == PAN_A
    assert 8 in res.attributions[0].page_numbers


def test_rejected_voice_evidence_not_used_as_support():
    voice = _chunk(
        "voice-1",
        page=0,
        section="call",
        content="Caller said PAN fee is Rs 110 always.",
        document_id=VOICE,
    )
    decision = accept_evidence(
        "What is the exact PAN fee?",
        [(voice, 0.95)],
        expected_chunk_ids=[PAN_A],
        expected_pages=[8],
        guide_sufficient=False,
    )
    res = ground_answer("What is the exact PAN fee?", [(voice, 0.95)], decision=decision)
    assert res.abstained is True
    assert "110" not in res.text


def test_overview_not_stronger_than_dedicated_for_eligibility():
    overview = _chunk(OVERVIEW, page=1, section="Cover / Service Directory", content="Lists Bonafide among services.")
    bona = _chunk(BONA_B, page=9, section="Bonafide notes", content=BONA_CONTENT)
    scored = [(overview, 0.78), (bona, 0.76)]
    res = ground_answer("Is there a statewide bonafide eligibility rule?", scored)
    assert "statewide" in res.text.lower() or "institution" in res.text.lower()


def test_indicative_vs_mandatory_forbidden_invention():
    forbidden = find_forbidden_inventions(
        "These documents are mandatory for every applicant.",
        "Documents often required are indicative general guidance.",
    )
    assert forbidden


def test_empty_retrieval_abstains():
    res = ground_answer("How do I apply for PAN?", [])
    assert res.abstained is True
    assert res.grounded is False


def test_slm_draft_with_invented_fee_blocked():
    scored = [(_chunk(PAN_A, page=8, section="PAN", content=PAN_CONTENT), 0.8)]
    res = ground_answer(
        "How much is the PAN fee?",
        scored,
        draft="The government fee is Rs 107 for PAN application.",
    )
    assert "107" not in res.text
    assert "does not specify" in res.text.lower() or res.abstained or res.answerability == Answerability.PARTIAL


def test_ensure_caveats_appends_missing_bonafide_rule():
    text, preserved = ensure_caveats(
        "Bonafide certificates are available.",
        BONA_CONTENT,
        "What is the eligibility for bonafide?",
    )
    assert preserved
    assert "institution" in text.lower() or "statewide" in text.lower()


def test_validation_mode_is_context_level_not_claim_level():
    scored = [(_chunk(PAN_A, page=8, section="PAN", content=PAN_CONTENT), 0.8)]
    res = ground_answer("Tell me about PAN", scored)
    assert res.validation_mode == "context_level"


def test_abstention_voice_friendly():
    msg = abstention_text("What is the exact government fee?", language="en")
    assert "fee" in msg.lower()
    assert "guide" not in msg.lower()
    assert "agent" in msg.lower() or "press 9" in msg.lower()


def test_abstention_offers_agent_transfer():
    msg = abstention_text("What is the weather in Mars?", language="en")
    assert "don't have knowledge" in msg.lower() or "do not have knowledge" in msg.lower()
    assert "guide" not in msg.lower()
    assert "press 9" in msg.lower()
    assert "agent" in msg.lower()
    assert "yes" in msg.lower()


def test_income_certificate_not_brochure_readout():
    from services.knowledge.answer_grounding import to_voice_friendly

    brochure = (
        "Income Certificate The website describes an income certificate as an official record "
        "of an individual’s or family’s annual income, commonly used for schemes, scholarships "
        "and social-security benefits."
    )
    spoken = to_voice_friendly(brochure, query="What is income certificate?", evidence_text=brochure)
    assert "the website describes" not in spoken.lower()
    assert not spoken.lower().startswith("income certificate the")
    assert "income certificate" in spoken.lower()
    assert "annual income" in spoken.lower() or "official record" in spoken.lower()


def test_ground_answer_strips_website_blurb():
    content = (
        "Income Certificate. The website describes an income certificate as an official record "
        "of an individual's or family's annual income, commonly used for schemes and scholarships."
    )
    scored = [(_chunk("inc-1", page=5, section="Income", content=content), 0.85)]
    res = ground_answer("What is income certificate?", scored)
    assert res.grounded is True
    assert "the website describes" not in res.text.lower()


def test_subhadra_release_date_partial_not_exact_schedule():
    content = (
        "Subhadra Scheme. Benefit is released only after approval under the official scheme rules. "
        "The site page's statement of up to Rs 50,000 is not a guarantee of payment."
    )
    scored = [(_chunk("sub-1", page=3, section="Subhadra", content=content), 0.84)]
    res = ground_answer("When is the Subhadra benefit released?", scored)
    assert res.answerability in (Answerability.PARTIAL, Answerability.INSUFFICIENT, Answerability.ANSWERABLE)
    # Must not invent an instalment/calendar date
    assert not re.search(r"\b\d{1,2}\s+(january|february|march|april|may|june|july|august|september|october|november|december)\b", res.text.lower())
    if res.answerability == Answerability.PARTIAL or res.abstained:
        assert "date" in res.text.lower() or "authority" in res.text.lower() or "approval" in res.text.lower()


@pytest.mark.asyncio
async def test_response_generator_fee_question_abstains_or_partial():
    from services.conversation.response_generator import RAGFirstResponseGenerator

    rg = RAGFirstResponseGenerator()
    # Without DB chunks this still exercises interpret + retrieval attempt; accept abstention/clarification/grounded path.
    res = await rg.generate_response(
        user_message="What is the exact government fee for a PAN card?",
        conversation_history=[],
        orchestrator=None,
        tenant_id="879e9bda-8049-4824-9aa0-fc5e9f0012d9",
        language="en",
    )
    # Must not invent a numeric fee.
    assert "rs 107" not in res.text.lower()
    assert "₹107" not in res.text
    # Prefer abstention language when evidence gate runs.
    if res.abstained or res.answerability in ("insufficient", "partial", ""):
        assert "fee" in res.text.lower() or "office" in res.text.lower() or "agent" in res.text.lower()
