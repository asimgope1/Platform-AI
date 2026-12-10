"""KYC & Tender Document Field Extractor with Aadhaar Masking (Section 1.7)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

_AADHAAR_RE = re.compile(r"\b(\d{4})[\s-]?(\d{4})[\s-]?(\d{4})\b")
_PAN_RE = re.compile(r"\b([A-Z]{5}\d{4}[A-Z])\b")
_DATE_RE = re.compile(r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b")
_AMOUNT_RE = re.compile(r"(?:Rs\.?|INR|₹)\s*([\d,]+(?:\.\d{1,2})?)", re.IGNORECASE)
_APP_REF_RE = re.compile(
    r"(?:App(?:lication)?|Tender|Ref(?:erence)?|Case)\s*(?:No\.?|ID|#|:)?\s*[:#-]?\s*([A-Z0-9/-]{5,24})",
    re.IGNORECASE,
)


@dataclass
class KYCExtractionResult:
    document_type: str
    masked_text: str
    aadhaar_masked: Optional[str] = None
    pan_number: Optional[str] = None
    reference_id: Optional[str] = None
    dates: list[str] = field(default_factory=list)
    amounts: list[str] = field(default_factory=list)
    confidence: float = 0.0
    needs_manual_review: bool = False


def mask_aadhaar(text: str) -> tuple[str, Optional[str]]:
    """Mask all 12-digit Aadhaar numbers as XXXX-XXXX-1234; never return plaintext."""
    first_masked: Optional[str] = None

    def _repl(match: re.Match[str]) -> str:
        nonlocal first_masked
        masked = f"XXXX-XXXX-{match.group(3)}"
        if first_masked is None:
            first_masked = masked
        return masked

    return _AADHAAR_RE.sub(_repl, text), first_masked


def extract_kyc_fields(raw_text: str, *, document_type: str = "kyc_document") -> KYCExtractionResult:
    """Extract structured KYC/tender fields with Aadhaar masking and confidence scoring."""
    masked_text, aadhaar_masked = mask_aadhaar(raw_text or "")
    pan_match = _PAN_RE.search(masked_text)
    ref_match = _APP_REF_RE.search(masked_text)
    dates = _DATE_RE.findall(masked_text)
    amounts = _AMOUNT_RE.findall(masked_text)

    found_signals = sum(
        [
            bool(aadhaar_masked),
            bool(pan_match),
            bool(ref_match),
            bool(dates),
            bool(amounts),
        ]
    )
    confidence = round(min(1.0, 0.35 + found_signals * 0.15), 2)
    needs_review = confidence < 0.65

    return KYCExtractionResult(
        document_type=document_type,
        masked_text=masked_text,
        aadhaar_masked=aadhaar_masked,
        pan_number=pan_match.group(1) if pan_match else None,
        reference_id=ref_match.group(1) if ref_match else None,
        dates=dates,
        amounts=amounts,
        confidence=confidence,
        needs_manual_review=needs_review,
    )
