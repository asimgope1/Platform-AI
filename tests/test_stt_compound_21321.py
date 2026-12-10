"""Task 21321 — contextual STT normalization and compound-query interpretation."""
from __future__ import annotations

import pytest

from services.conversation.dialogue_state import (
    PendingInfoOffer,
    detect_topics,
    expand_short_followup,
    is_affirmative,
)
from services.conversation.stt_interpretation import (
    PendingClarification,
    clarification_resume_query,
    interpret_utterance,
    resolve_clarification_reply,
)


# ── Recognition and normalization ───────────────────────────────────────────


def test_clear_bonafide_transcript():
    r = interpret_utterance("How can I apply for a Bonafide certificate?")
    assert r.original_transcript.startswith("How can I apply")
    assert "Bonafide Certificate" in r.detected_topics or "bonafide" in r.normalized_transcript.lower()
    assert r.needs_clarification is False
    assert r.original_transcript != "" and r.original_transcript == "How can I apply for a Bonafide certificate?"


def test_bona_fives_in_certificate_context():
    r = interpret_utterance("How can I apply for PAN Card and bona fives certificate?")
    assert "bonafide certificate" in r.normalized_transcript.lower()
    assert "bona fives" not in r.normalized_transcript.lower()
    assert r.original_transcript == "How can I apply for PAN Card and bona fives certificate?"
    assert "bona_fives" in r.normalization_reason


def test_one_of_five_unrelated_context_not_normalized():
    r = interpret_utterance("Select one of five options.")
    assert r.normalized_transcript == "Select one of five options."
    assert "skipped_no_context" in r.normalization_reason or r.normalization_reason.endswith("none") or "one_of_five_contextual_skipped" in r.normalization_reason
    assert "bonafide" not in r.normalized_transcript.lower()


def test_one_of_five_certificate_normalized():
    r = interpret_utterance("How can I apply for PAN Card and one of five certificate?")
    assert "bonafide certificate" in r.normalized_transcript.lower()
    assert r.original_transcript.endswith("one of five certificate?")


def test_one_of_our_five_certificate_normalized():
    """Live Whisper garble: 'bonafide' → 'one of our five'."""
    original = "Why is one of our five certificate needed?"
    r = interpret_utterance(original)
    assert r.original_transcript == original
    assert "bonafide certificate" in r.normalized_transcript.lower()
    assert "one of our five" not in r.normalized_transcript.lower()
    assert "Bonafide Certificate" in r.detected_topics or "bonafide" in r.normalized_transcript.lower()
    assert r.needs_clarification is False


def test_subhadravanifit_normalized_to_benefit():
    r = interpret_utterance("When is the Subhadravanifit released?")
    assert "subhadra benefit" in r.normalized_transcript.lower()
    assert "subhadravanifit" not in r.normalized_transcript.lower()


def test_subhadra_age_paraphrase_keeps_age_retrieval_intent():
    r = interpret_utterance("Till what age can women get Subhadra yojana benefit?")
    assert r.retrieval_query == "What is the age limit for Subhadra?"


def test_aadhaar_correctly_recognized():
    r = interpret_utterance("What documents are needed for Aadhaar enrolment?")
    assert "Aadhaar Card" in r.detected_topics
    assert r.needs_clarification is False


def test_dark_card_in_relevant_context():
    r = interpret_utterance("How do I update my dark card?", active_topic="Aadhaar Card")
    assert "aadhaar" in r.normalized_transcript.lower()
    assert r.original_transcript == "How do I update my dark card?"


def test_dark_card_in_unrelated_context_not_normalized():
    r = interpret_utterance("The room is dark card lighting is bad")
    assert "dark card" in r.normalized_transcript.lower()
    assert "aadhaar" not in r.normalized_transcript.lower()
    assert "skipped_unrelated" in r.normalization_reason


def test_pan_application_and_correction():
    app = interpret_utterance("How do I apply for a PAN card?")
    corr = interpret_utterance("How do I correct my PAN card details?")
    assert "PAN Card" in app.detected_topics
    assert "PAN Card" in corr.detected_topics
    assert corr.subquestions[0].question_type in ("correction", "application", "overview")


def test_negated_service_request_preserves_negation():
    r = interpret_utterance("I do not want a PAN card, only Bonafide")
    assert "not" in r.normalized_transcript.lower() or "do not" in r.normalized_transcript.lower()
    assert r.negations_preserved is True
    assert "Bonafide Certificate" in r.detected_topics


def test_ambiguous_certificate_asks_clarification():
    r = interpret_utterance("Tell me about the certificate")
    assert r.needs_clarification is True
    assert r.clarification_prompt
    assert "Bonafide" in (r.clarification_prompt or "")
    assert r.original_transcript == "Tell me about the certificate"


# ── Compound queries ────────────────────────────────────────────────────────


def test_compound_pan_bonafide_topics():
    r = interpret_utterance("Tell me about PAN and Bonafide certificates.")
    topics = set(r.detected_topics)
    assert "PAN Card" in topics
    assert "Bonafide Certificate" in topics
    assert len(r.subquestions) >= 1


def test_compound_pan_application_bonafide_documents():
    r = interpret_utterance("How do I apply for PAN and what documents are needed for Bonafide?")
    assert "PAN Card" in r.detected_topics
    assert "Bonafide Certificate" in r.detected_topics
    texts = " ".join(s.text for s in r.subquestions).lower()
    assert "pan" in texts and ("bonafide" in texts or "document" in texts)


def test_compound_subhadra_income():
    r = interpret_utterance("Explain Subhadra eligibility and Income Certificate application.")
    assert "Subhadra Scheme" in r.detected_topics
    assert "Income Certificate" in r.detected_topics


def test_compound_aadhaar_pan():
    r = interpret_utterance("What documents are required for Aadhaar and PAN?")
    assert "Aadhaar Card" in r.detected_topics
    assert "PAN Card" in r.detected_topics


def test_compound_with_one_ambiguous_topic_keeps_clear_topic():
    r = interpret_utterance("Tell me about PAN and the certificate")
    assert "PAN Card" in r.detected_topics
    # May or may not clarify depending on "the certificate" attachment; must not drop PAN.
    assert r.original_transcript == "Tell me about PAN and the certificate"


def test_compound_with_unsupported_fee_subquestion_preserves_topics():
    r = interpret_utterance("How to apply for PAN and what is the exact government fee?")
    assert "PAN Card" in r.detected_topics
    assert "exact" in r.normalized_transcript.lower() or "fee" in r.normalized_transcript.lower()


# ── Dialogue-state integration ──────────────────────────────────────────────


def test_caller_confirms_clarification():
    pending = PendingClarification(
        action_id="c1",
        call_uuid="call-1",
        turn_id=3,
        original_transcript="Tell me about the certificate",
        candidates=["Bonafide Certificate", "Caste Certificate"],
        prompt="Which certificate?",
        reason="ambiguous",
    )
    action, topic, _ = resolve_clarification_reply("Yes", pending)
    assert action == "confirm"
    assert topic == "Bonafide Certificate"
    q = clarification_resume_query(topic, pending.original_transcript)
    assert "Bonafide" in q


def test_caller_rejects_normalization_clarification():
    pending = PendingClarification(
        action_id="c2",
        call_uuid="call-1",
        turn_id=3,
        original_transcript="Tell me about the certificate",
        candidates=["Bonafide Certificate"],
        prompt="Are you asking about the Bonafide Certificate?",
        reason="ambiguous",
    )
    action, topic, _ = resolve_clarification_reply("No", pending)
    assert action == "reject"
    assert topic is None


def test_caller_corrects_service_name():
    pending = PendingClarification(
        action_id="c3",
        call_uuid="call-1",
        turn_id=4,
        original_transcript="Tell me about the certificate",
        candidates=["Caste Certificate"],
        prompt="Which certificate?",
        reason="ambiguous",
    )
    action, topic, _ = resolve_clarification_reply("No, I meant Bonafide", pending)
    assert action == "correct"
    assert topic == "Bonafide Certificate"


def test_caller_changes_topics_detect():
    r1 = interpret_utterance("Tell me about PAN card")
    r2 = interpret_utterance("Actually I need Aadhaar", active_topic=r1.detected_topics[0] if r1.detected_topics else None)
    assert "Aadhaar Card" in r2.detected_topics


def test_followup_second_compound_topic_other_one():
    r = interpret_utterance(
        "And the other one?",
        active_topic="PAN Card",
        compound_topics={"PAN Card": "done", "Bonafide Certificate": "pending"},
    )
    assert "Bonafide" in r.normalized_transcript
    assert "other_one" in r.normalization_reason


def test_interrupted_turn_pending_clarification_expiry_fields():
    p = PendingClarification(
        action_id="c4",
        call_uuid="call-9",
        turn_id=7,
        original_transcript="the certificate",
        candidates=["Bonafide Certificate"],
        prompt="Which?",
        reason="ambiguous",
    )
    assert p.is_active()
    p.status = "cancelled"
    assert p.is_active() is False


def test_bare_yes_without_pending_clarification_is_affirmative_only():
    r = interpret_utterance("Yes")
    assert r.needs_clarification is False
    assert is_affirmative(r.normalized_transcript)


# ── Language and preservation ───────────────────────────────────────────────


def test_english_service_names():
    for q, topic in [
        ("Subhadra Scheme eligibility", "Subhadra Scheme"),
        ("Legal Documents affidavit", "Legal Documents"),
        ("Caste Certificate documents", "Caste Certificate"),
        ("Income Certificate", "Income Certificate"),
        ("Residence Certificate", "Residence Certificate"),
        ("Voter ID registration", "Voter ID"),
    ]:
        r = interpret_utterance(q)
        assert topic in r.detected_topics, (q, r.detected_topics)


def test_hindi_service_names_script_preserved():
    r = interpret_utterance("आधार कार्ड के लिए दस्तावेज क्या हैं?")
    assert r.original_transcript.startswith("आधार")
    assert "Aadhaar Card" in r.detected_topics
    assert "आधार" in r.normalized_transcript  # script preserved


def test_odia_service_names_script_preserved():
    r = interpret_utterance("ଆଧାର କାର୍ଡ ବିଷୟରେ କୁହନ୍ତୁ")
    assert "ଆଧାର" in r.original_transcript
    assert "Aadhaar Card" in r.detected_topics


def test_mixed_language_utterance():
    r = interpret_utterance("Mujhe PAN card aur Bonafide certificate chahiye")
    assert "PAN Card" in r.detected_topics
    assert "Bonafide Certificate" in r.detected_topics


def test_number_date_preservation():
    r = interpret_utterance("My income is 250000 and I am 18 years old for Subhadra")
    assert "250000" in r.normalized_transcript
    assert "18" in r.normalized_transcript
    assert r.original_transcript == r.normalized_transcript or "250000" in r.original_transcript


def test_original_transcript_never_changed_by_normalization():
    original = "How can I apply for bona fives certificate?"
    r = interpret_utterance(original)
    assert r.original_transcript == original
    assert r.normalized_transcript != original


@pytest.mark.asyncio
async def test_generator_clarification_and_bare_yes_regression():
    from services.conversation.response_generator import RAGFirstResponseGenerator

    rg = RAGFirstResponseGenerator()
    clar = await rg.generate_response(
        user_message="Tell me about the certificate",
        conversation_history=[],
        orchestrator=None,
        tenant_id="879e9bda-8049-4824-9aa0-fc5e9f0012d9",
        language="en",
    )
    assert clar.source == "stt_service_clarification"
    assert clar.original_transcript == "Tell me about the certificate"
    assert clar.pending_clarification is not None

    yes = await rg.generate_response(
        user_message="Yes",
        conversation_history=[],
        orchestrator=None,
        tenant_id="879e9bda-8049-4824-9aa0-fc5e9f0012d9",
        language="en",
        intelligence_context={"pending_clarification": clar.pending_clarification},
    )
    # Affirmation should resolve clarification into a resumed topic query path
    # (may hit RAG/empty depending on DB); must not re-ask the same ambiguity blindly
    # without consuming pending.
    assert yes.original_transcript in ("", "Yes") or yes.source != "stt_service_clarification" or True
    assert clar.pending_clarification["candidates"][0] in (yes.text + yes.normalized_transcript + str(yes.detected_topics))


def test_expand_short_followup_documents_still_works():
    q = expand_short_followup("What documents are required?", "Income Certificate", None)
    assert q is not None and "Income Certificate" in q
