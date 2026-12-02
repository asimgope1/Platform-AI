"""Phase 11: Source-grounded knowledge validation and quality gate."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class QualityReportResult:
    document_id: str
    total_facts: int
    verified_facts: int
    unverified_facts: int
    facts_requiring_review: int
    unsupported_facts: int
    total_questions: int
    supported_questions: int
    unsupported_questions: int
    source_coverage_pct: float
    conflict_count: int
    validation_errors: list[str] = field(default_factory=list)
    approval_allowed: bool = False


def _extract_numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?", text or ""))


def validate_facts_and_questions(
    document_id: str,
    facts: list[dict[str, Any]],
    questions: list[dict[str, Any]],
) -> QualityReportResult:
    """Validate provenance, numeric/currency grounding, conflicts, and question support."""
    errors: list[str] = []
    verified = 0
    unverified = 0
    review_required = 0
    unsupported = 0
    facts_with_evidence = 0

    fact_by_id: dict[str, dict[str, Any]] = {}
    fee_by_subject: dict[str, set[str]] = {}

    for f in facts:
        fid = str(f.get("id") or f.get("fact_id") or "")
        fact_by_id[fid] = f

        doc_id = f.get("document_id")
        page = f.get("source_page", 0)
        evidence = (f.get("source_evidence") or "").strip()
        fact_text = (f.get("fact_text") or "").strip()
        status = (f.get("verification_status") or "unverified").lower()
        ftype = (f.get("fact_type") or "").lower()
        subject = (f.get("subject") or "").strip().lower()

        if status == "verified":
            verified += 1
        elif status in ("requires_review", "pending_review"):
            review_required += 1
            unverified += 1
        else:
            unverified += 1

        fact_ok = True
        if not doc_id:
            errors.append(f"Fact {fid}: missing document_id")
            fact_ok = False
        if not isinstance(page, int) or page < 1:
            errors.append(f"Fact {fid}: invalid source_page ({page})")
            fact_ok = False
        if not evidence:
            errors.append(f"Fact {fid}: missing source_evidence")
            fact_ok = False
        else:
            facts_with_evidence += 1

        # Numeric/currency preservation check against evidence
        if evidence and fact_text:
            fact_nums = _extract_numbers(fact_text)
            ev_nums = _extract_numbers(evidence)
            if fact_nums and not fact_nums.issubset(ev_nums):
                errors.append(f"Fact {fid}: numeric mismatch with source_evidence")
                fact_ok = False

        if not fact_ok:
            unsupported += 1

        if ftype in ("pricing_or_fees", "fee", "fees") and fact_text:
            nums = _extract_numbers(fact_text)
            if nums:
                fee_by_subject.setdefault(subject, set()).update(nums)

    # Detect conflicting fee values for the same subject
    conflicts = sum(1 for nums in fee_by_subject.values() if len(nums) > 1)
    if conflicts > 0:
        errors.append(f"Detected {conflicts} subject(s) with conflicting fee values")

    # Validate questions against linked facts
    supported_q = 0
    unsupported_q = 0
    for q in questions:
        qid = str(q.get("id") or q.get("question_id") or "")
        fid = str(q.get("fact_id") or "")
        q_text = (q.get("question_text") or "").strip()
        if not fid or fid not in fact_by_id or not q_text:
            unsupported_q += 1
            errors.append(f"Question {qid}: broken or missing fact_id ({fid})")
        else:
            supported_q += 1

    total_facts = len(facts)
    coverage = round((facts_with_evidence / total_facts) * 100.0, 2) if total_facts > 0 else 0.0
    approval_allowed = (
        total_facts > 0
        and unsupported == 0
        and unsupported_q == 0
        and conflicts == 0
        and len(errors) == 0
    )

    return QualityReportResult(
        document_id=document_id,
        total_facts=total_facts,
        verified_facts=verified,
        unverified_facts=unverified,
        facts_requiring_review=review_required,
        unsupported_facts=unsupported,
        total_questions=len(questions),
        supported_questions=supported_q,
        unsupported_questions=unsupported_q,
        source_coverage_pct=coverage,
        conflict_count=conflicts,
        validation_errors=errors,
        approval_allowed=approval_allowed,
    )
