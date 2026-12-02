"""Multi-turn conversation context retention & service switching tests."""

from providers.chat.ivr_mini_model import ivr_mini_brain


def test_context_retention_and_service_switching() -> None:
    """Verify caller context stays on income certificate, then switches to caste certificate."""
    history = [
        {"role": "user", "content": "I want an income certificate."},
        {"role": "assistant", "content": "I can help you with that."},
    ]
    r1 = ivr_mini_brain.synthesize("How much does it cost?", messages=history, language="en").lower()
    assert "income" in r1 or "fee" in r1 or "jana seva" in r1

    history.extend([
        {"role": "user", "content": "How much does it cost?"},
        {"role": "assistant", "content": r1},
    ])
    r2 = ivr_mini_brain.synthesize("What documents are required?", messages=history, language="en").lower()
    assert "income" in r2 or "salary" in r2 or "aadhaar" in r2

    history.extend([
        {"role": "user", "content": "What documents are required?"},
        {"role": "assistant", "content": r2},
    ])
    r3 = ivr_mini_brain.synthesize("What about the caste certificate?", messages=history, language="en").lower()
    assert "caste" in r3
