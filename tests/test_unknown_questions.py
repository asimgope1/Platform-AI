"""Unknown / out-of-domain question fallback tests."""

import pytest
from providers.chat.ivr_mini_model import ivr_mini_brain


@pytest.mark.parametrize(
    "query",
    [
        "What is the capital of India?",
        "Who won the cricket match yesterday?",
        "Tell me a joke about space.",
    ],
)
def test_unknown_question_fallback(query: str) -> None:
    """Out-of-domain questions must trigger the agent-handoff fallback."""
    reply = ivr_mini_brain.synthesize(query, language="en").lower()
    assert "agent" in reply or "don't have the knowledge" in reply, (
        f"Expected fallback for '{query}', got: {reply}"
    )
