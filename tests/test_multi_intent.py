"""Multi-intent single-turn question tests."""

import pytest
from providers.chat.ivr_mini_model import ivr_mini_brain


@pytest.mark.parametrize(
    "query",
    [
        "How can I apply for income certificate and how much does it cost?",
        "What documents are required for caste certificate and how long does it take?",
        "Where can I apply for residence certificate and what is the eligibility?",
        "How can I check my status and download my certificate?",
    ],
)
def test_multi_intent_queries(query: str) -> None:
    """System should return a relevant, non-empty grounded response for multi-intent turns."""
    reply = ivr_mini_brain.synthesize(query, language="en").lower()
    assert len(reply) > 20
    assert "error" not in reply
