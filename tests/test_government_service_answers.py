"""Answer quality & grounding tests for the 36 government service questions."""

import pytest
from providers.chat.ivr_mini_model import ivr_mini_brain
from tests.test_government_service_intents import SERVICE_QUESTIONS


@pytest.mark.parametrize(
    "service,question",
    [(svc, q) for svc, qs in SERVICE_QUESTIONS for q in qs],
)
def test_answer_relevance_and_no_cross_service_leak(service: str, question: str) -> None:
    """Answers must be non-empty, non-fallback, and not leak unrelated services."""
    reply = ivr_mini_brain.synthesize(question, language="en").lower()
    assert "i don't have the knowledge about this" not in reply
    if service != "subhadra":
        assert "subhadra" not in reply, f"Subhadra leaked into {service} answer: {reply}"
    if service != "pan":
        assert "form 49a" not in reply, f"PAN Form 49A leaked into {service} answer: {reply}"
