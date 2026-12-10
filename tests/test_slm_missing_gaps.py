"""Curated SLM must cover pension/complaint status and college-ID income gaps."""
from services.knowledge.slm_mini_ivr_model import _detect_intent, _service_entities, slm_mini_ivr


def test_sc_st_obc_aliases_map_to_caste_definition():
    assert "caste" in _service_entities("What is SC certificate?")
    ans = slm_mini_ivr.answer("What is SC certificate?", language="en", min_confidence=0.35)
    assert ans is not None
    low = (ans.text or "").lower()
    assert "caste" in low
    assert "s c" in low or "sc" in low or "scheduled" in low or "identity" in low


def test_domicile_maps_to_residence_answer():
    ans = slm_mini_ivr.answer("What is domicile certificate?", language="en", min_confidence=0.35)
    assert ans is not None
    low = (ans.text or "").lower()
    assert "residence" in low or "domicile" in low


def test_mbpy_yojana_not_subhadra_entity():
    ents = _service_entities("What is Madhu Babu Pension Yojana?")
    assert "pension" in ents
    assert "subhadra" not in ents


def test_off_topic_bitcoin_refused():
    ans = slm_mini_ivr.answer("bitcoin price", language="en", min_confidence=0.35)
    assert ans is not None
    assert ans.source == "off_topic"
    assert "don't have that information" in (ans.text or "").lower()


def test_pension_status_intent_not_apply():
    assert _detect_intent("How can I check my pension application status?") == "status"


def test_pension_status_answer_not_sticky_voter_or_bonafide():
    ans = slm_mini_ivr.answer(
        "How can I check my pension application status?",
        language="en",
        min_confidence=0.35,
    )
    assert ans is not None
    low = (ans.text or "").lower()
    assert "pension" in low or "s s e p d" in low or "madhu" in low
    assert "bonafide" not in low
    assert "election commission" not in low
    assert "voter" not in low or "pension" in low


def test_madhu_babu_status():
    ans = slm_mini_ivr.answer("Madhu Babu pension status", language="en", min_confidence=0.35)
    assert ans is not None
    low = (ans.text or "").lower()
    assert "s s e p d" in low or "beneficiary" in low or "application" in low


def test_college_id_income_not_generic_apply():
    ans = slm_mini_ivr.answer(
        "I don't have college ID can I still apply for income certificate?",
        language="en",
        min_confidence=0.35,
    )
    assert ans is not None
    low = (ans.text or "").lower()
    assert "college" in low
    assert "register or sign in at edistrict" not in low


def test_complaint_status_not_bonafide():
    ans = slm_mini_ivr.answer(
        "How to check complaint status with ticket number",
        language="en",
        min_confidence=0.35,
    )
    assert ans is not None
    low = (ans.text or "").lower()
    assert "ticket" in low or "complaint" in low
    assert "bonafide" not in low


def test_pension_status_not_treated_as_crm_complaint():
    from providers.chat.ivr_mini_model import ivr_mini_brain

    assert ivr_mini_brain._is_complaint_status_intent("madhu babu pension status") is False
    assert ivr_mini_brain._is_complaint_status_intent("how can i check my pension application status?") is False
    assert ivr_mini_brain._is_complaint_status_intent("what is the status of my complaint?") is True


def test_schemes_available_not_sticky_aadhaar():
    from types import SimpleNamespace
    from services.conversation.dialogue_state import expand_short_followup, is_service_overview_question
    from services.knowledge.slm_mini_ivr_model import slm_mini_ivr

    q = "what are the scheme's available?"
    assert is_service_overview_question(q)
    assert expand_short_followup(q, "Aadhaar Card", "How can I update my Aadhaar address?") is None
    hist = [
        SimpleNamespace(role="user", content="How can I update my Aadhaar address?"),
        SimpleNamespace(role="assistant", content="Tell me which one you need for Aadhaar."),
    ]
    ans = slm_mini_ivr.answer(
        q, language="en", min_confidence=0.35, conversation_history=hist, preferred_category="aadhaar"
    )
    assert ans is not None
    low = (ans.text or "").lower()
    assert "subhadra" in low
    assert "enrolment" not in low
    assert "which one shall we talk" in low or "which service" in low
