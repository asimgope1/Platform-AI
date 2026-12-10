"""Tests for Benzfab SOW dependency-free core modules."""

from services.knowledge.kyc_extractor import extract_kyc_fields, mask_aadhaar
from telephony.dnc_manager import DNCAndThrottleManager
from telephony.intelligence.call_quality import score_call_session


def test_aadhaar_masking_never_leaks_plaintext():
    masked, last4 = mask_aadhaar("Applicant Aadhaar: 1234 5678 9012")
    assert "1234 5678 9012" not in masked
    assert last4 == "XXXX-XXXX-9012"
    assert "XXXX-XXXX-9012" in masked


def test_kyc_extraction_fields_and_confidence():
    text = "Tender Ref: TND-2026-0091 | PAN: ABCDE1234F | Aadhaar: 9876-5432-1098 | Date: 07/12/2026 | Rs. 25,000"
    res = extract_kyc_fields(text, document_type="tender_kyc")
    assert res.aadhaar_masked == "XXXX-XXXX-1098"
    assert res.pan_number == "ABCDE1234F"
    assert res.reference_id == "TND-2026-0091"
    assert res.dates == ["07/12/2026"]
    assert res.amounts == ["25,000"]
    assert res.confidence >= 0.9
    assert res.needs_manual_review is False


def test_call_quality_and_sentiment():
    report = score_call_session(["My issue is resolved, thank you"], resolved=True, avg_latency_ms=650.0)
    assert report.sentiment_label == "positive"
    assert report.quality_score >= 0.9


def test_dnc_and_throttling():
    mgr = DNCAndThrottleManager(max_calls_per_minute=2)
    mgr.add_dnc("+91-9876543210")
    assert mgr.can_dial("9876543210", now=100.0) == (False, "dnc_suppressed")
    assert mgr.can_dial("9111111111", now=100.0) == (True, "allowed")
    assert mgr.can_dial("9222222222", now=101.0) == (True, "allowed")
    assert mgr.can_dial("9333333333", now=102.0) == (False, "throttled")
