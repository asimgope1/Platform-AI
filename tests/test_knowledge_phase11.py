"""Phase 11 regression & quality gate tests."""

from services.knowledge.quality_gate import validate_facts_and_questions


def test_valid_facts_and_questions_pass_quality_gate():
    facts = [
        {
            "id": "f1",
            "document_id": "doc1",
            "source_page": 3,
            "source_evidence": "Subhadra Scheme provides Rs 50000 assistance.",
            "fact_text": "Subhadra Scheme provides Rs 50000 assistance.",
            "fact_type": "benefit",
            "subject": "Subhadra Scheme",
            "verification_status": "unverified",
        }
    ]
    questions = [
        {"id": "q1", "fact_id": "f1", "question_text": "What is Subhadra Scheme?"}
    ]
    report = validate_facts_and_questions("doc1", facts, questions)
    assert report.approval_allowed is True
    assert report.source_coverage_pct == 100.0
    assert report.unsupported_facts == 0
    assert report.unsupported_questions == 0


def test_missing_evidence_and_invalid_page_block_approval():
    facts = [
        {
            "id": "f1",
            "document_id": "doc1",
            "source_page": 0,
            "source_evidence": "",
            "fact_text": "Some fact",
            "fact_type": "general",
            "subject": "Test",
            "verification_status": "unverified",
        }
    ]
    report = validate_facts_and_questions("doc1", facts, [])
    assert report.approval_allowed is False
    assert report.unsupported_facts == 1
    assert report.source_coverage_pct == 0.0
    assert len(report.validation_errors) >= 2


def test_conflicting_fees_and_unsupported_question_block_approval():
    facts = [
        {
            "id": "f1",
            "document_id": "doc1",
            "source_page": 2,
            "source_evidence": "Fee is Rs 30.",
            "fact_text": "Fee is Rs 30.",
            "fact_type": "pricing_or_fees",
            "subject": "Caste Certificate",
        },
        {
            "id": "f2",
            "document_id": "doc1",
            "source_page": 5,
            "source_evidence": "Fee is Rs 50.",
            "fact_text": "Fee is Rs 50.",
            "fact_type": "pricing_or_fees",
            "subject": "Caste Certificate",
        },
    ]
    questions = [
        {"id": "q_bad", "fact_id": "missing-fact", "question_text": "What is the fee?"}
    ]
    report = validate_facts_and_questions("doc1", facts, questions)
    assert report.approval_allowed is False
    assert report.conflict_count == 1
    assert report.unsupported_questions == 1


def test_multilingual_evidence_passes():
    facts = [
        {
            "id": "f_hi",
            "document_id": "doc1",
            "source_page": 1,
            "source_evidence": "सुभद्रा योजना के लिए आधार कार्ड आवश्यक है।",
            "fact_text": "सुभद्रा योजना के लिए आधार कार्ड आवश्यक है।",
            "fact_type": "requirements",
            "subject": "Subhadra",
        }
    ]
    report = validate_facts_and_questions("doc1", facts, [])
    assert report.approval_allowed is True
    assert report.source_coverage_pct == 100.0
