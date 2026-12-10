"""Regressions from live-call answer audit (ticket-11, cross-topic SLM, junk STT)."""

from __future__ import annotations

import pytest

from providers.chat.ivr_mini_model import extract_complaint_identifier, ivr_mini_brain
from telephony.voice_learning import is_informative_interaction, is_non_informative_transcript


class TestTicketOneOneNotComplaint:
    @pytest.mark.parametrize(
        "utterance",
        [
            "I need a one of a certificate forest policy, how can I get one?",
            "I need a one-office certificate for a schoolers' school, how can I get one?",
            "I need a one-office certificate for this, how can I get one?",
        ],
    )
    def test_certificate_one_one_does_not_extract_ticket_11(self, utterance: str) -> None:
        assert extract_complaint_identifier(utterance, allow_bare_digits=False) is None
        assert extract_complaint_identifier(utterance, allow_bare_digits=True) is None
        assert not ivr_mini_brain._is_complaint_status_intent(utterance.lower())

    def test_real_ticket_phrases_still_extract(self) -> None:
        assert extract_complaint_identifier("Status of ticket one") == "1"
        assert extract_complaint_identifier("complaint 11") == "11"
        assert extract_complaint_identifier("CMP/0011/26-27") == "11"

    def test_awaiting_digits_still_allows_spoken_ticket(self) -> None:
        # Bare spoken ticket while explicitly awaiting an ID remains valid.
        assert extract_complaint_identifier("one", allow_bare_digits=True) == "1"

    def test_synthesize_certificate_ask_not_ticket_11(self) -> None:
        reply = ivr_mini_brain.synthesize(
            "I need a one of a certificate forest policy, how can I get one?",
            language="en",
            service_category="bonafide_certificate",
        )
        assert "ticket 11" not in reply.lower()
        assert "complaint ticket" not in reply.lower()


class TestJunkSttGate:
    @pytest.mark.parametrize(
        "utterance",
        [
            "The",
            "Public, Public,",
            "Hosts, Regression, Al-Equide.",
            "A big question, please.",
        ],
    )
    def test_junk_transcripts_flagged(self, utterance: str) -> None:
        assert is_non_informative_transcript(utterance) is True
        assert is_informative_interaction(utterance, "Some long enough domain answer here.") is False

    @pytest.mark.parametrize(
        "utterance",
        [
            "PAN",
            "Do all parties need to sign the document?",
            "How can I apply for a bona fide certificate?",
            "Can I prepare an agreement?",
        ],
    )
    def test_real_asks_not_junk(self, utterance: str) -> None:
        assert is_non_informative_transcript(utterance) is False


class TestServiceGatePreferredCategory:
    def test_preferred_legal_rejects_subhadra_card_for_sign_question(self) -> None:
        from services.knowledge.slm_mini_ivr_model import slm_mini_ivr

        if not slm_mini_ivr.qa_pairs:
            pytest.skip("SLM catalog not loaded")
        ans = slm_mini_ivr.answer(
            "Okay, do all parties need to sign the document?",
            language="en",
            preferred_category="legal_documents",
            min_confidence=0.42,
        )
        if ans is None:
            return  # miss is fine — must not be Subhadra
        blob = f"{ans.text} {ans.section} {ans.matched_question}".lower()
        assert "subhadra" not in blob
        assert "ration" not in blob
        assert "d b t" not in blob and "dbt" not in blob

    def test_explicit_pan_switch_allowed_during_bonafide(self) -> None:
        from services.knowledge.slm_mini_ivr_model import slm_mini_ivr

        if not slm_mini_ivr.qa_pairs:
            pytest.skip("SLM catalog not loaded")
        ans = slm_mini_ivr.answer(
            "PAN",
            language="en",
            preferred_category="bonafide_certificate",
            min_confidence=0.40,
        )
        assert ans is not None
        assert "pan" in (ans.text or "").lower() or "pan" in (ans.section or "").lower()
