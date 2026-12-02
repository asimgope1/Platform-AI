from services.conversation.response_generator import (
    _redact_pii,
    validate_response_relevance,
)


def test_pan_card_question_blocks_crm_ticket_reply():
    ok, status = validate_response_relevance(
        "Okay, tell me about the PAN Card.",
        "Complaint Status for Ticket CMP/0022/26-27 (Customer)",
    )
    assert ok is False
    assert status == "blocked_unrelated_crm_ticket"


def test_pan_card_question_allows_pan_card_reply():
    ok, status = validate_response_relevance(
        "Okay, tell me about the PAN Card.",
        "For a new PAN card or correction, apply via Form 49A with Aadhaar e-KYC.",
    )
    assert ok is True
    assert status == "valid"


def test_crm_complaint_question_allows_matching_ticket_reply():
    ok, status = validate_response_relevance(
        "What is the complaint status for my ticket CMP/0022/26-27?",
        "Complaint Status for Ticket CMP/0022/26-27 (Customer)",
    )
    assert ok is True
    assert status == "valid"


def test_pii_redaction_masks_aadhaar_and_pan():
    raw = "My Aadhaar is 1234 5678 9012 and PAN is ABCDE1234F."
    redacted = _redact_pii(raw)
    assert "1234 5678 9012" not in redacted
    assert "ABCDE1234F" not in redacted
    assert "[REDACTED_AADHAAR]" in redacted
    assert "[REDACTED_PAN]" in redacted
