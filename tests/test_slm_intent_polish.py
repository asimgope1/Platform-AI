"""SLM intent meaning + spoken sentence polish."""
from types import SimpleNamespace

from services.knowledge.slm_mini_ivr_model import (
    _collapse_spaced_acronyms,
    _detect_intent,
    _polish_spoken_sentence,
    slm_mini_ivr,
)


def test_polish_collapses_acronyms_and_completes_sentence():
    raw = "most places ask for your i d or enrolment record"
    out = _polish_spoken_sentence(raw)
    assert "ID" in out
    assert "I D" not in out
    assert out[0].isupper()
    assert out.endswith(".")


def test_collapse_obc_sc():
    assert "OBC" in _collapse_spaced_acronyms("People from O B C community")
    assert "SC" in _collapse_spaced_acronyms("notified S C category")


def test_detect_status_and_complaint_intents():
    assert _detect_intent("check complaint status") == "status"
    assert _detect_intent("register a complaint") == "complaint"
    assert _detect_intent("what documents are required for caste") == "documents"


def test_yes_after_anything_else_asks_next_need():
    history = [
        SimpleNamespace(
            role="assistant",
            content=(
                "Your complaint has been successfully registered under ticket number 42. "
                "Is there anything else I can help you with today?"
            ),
        )
    ]
    ans = slm_mini_ivr.answer_meta("yes", language="en", conversation_history=history)
    assert ans is not None
    low = (ans.text or "").lower()
    assert "what would you like" in low or "help with next" in low
    # Must be a continue prompt, not sticky TF-IDF caste/docs retrieval.
    assert "father" not in low and "sibling" not in low
    assert "edistrict" not in low


def test_bare_yes_without_offer_clarifies():
    ans = slm_mini_ivr.answer_meta("yes", language="en", conversation_history=[])
    assert ans is not None
    assert "what you need" in (ans.text or "").lower() or "help with" in (ans.text or "").lower()
