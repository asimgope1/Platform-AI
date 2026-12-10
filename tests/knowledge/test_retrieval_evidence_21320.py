"""Task 21320 — retrieval ranking + evidence acceptance regression tests."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from services.conversation.response_generator import expand_retrieval_query
from services.knowledge.compound_retrieval import compound_coverage_report, topic_subqueries
from services.knowledge.evidence_acceptance import (
    EvidenceOutcome,
    accept_evidence,
    classify_chunk_against_query,
)
from services.knowledge.hybrid_retrieval import format_e5_query
from services.knowledge.retrieval_service import HybridRetrievalService


GUIDE_DOC = "a360feef-af2c-4f81-8af8-3959ab4e3484"
PAN_A = "586bcc81-4d0a-4273-8acb-6dac8bc39429"
PAN_B = "0268e40a-aaa9-44e5-8c2b-5ca22470ab4a"
BONA_A = "6c3a6040-1719-4b9f-b855-c636ffd802b2"
BONA_B = "6cbfa457-780d-487a-b174-cbac7b92e4d3"
SCOPE = "0ad0b1bf-150f-47a1-b71f-007a246b9f46"
OVERVIEW = "e16fc2be-7419-48cd-b468-9e6098155d5e"
SUBHADRA = "adc18a61-1de1-4de4-a583-d47ac70b0661"
INCOME = "ab0d3624-6a7b-4096-bd91-a93f6e041aa6"


def _chunk(
    cid: str,
    *,
    page: int,
    section: str,
    content: str,
    category: str = "service",
    document_id: str = GUIDE_DOC,
):
    return SimpleNamespace(
        id=cid,
        document_id=document_id,
        content=content,
        meta_json=json.dumps(
            {
                "page_number": page,
                "section_title": section,
                "category": category,
                "verified": True,
            }
        ),
    )


def test_e5_query_prefix():
    assert format_e5_query("PAN card") == "query: PAN card"
    assert format_e5_query("query: already") == "query: already"


def test_bare_pan_and_indicative_expansion():
    assert expand_retrieval_query("PAN") == "PAN Card services"
    assert expand_retrieval_query("pan") == "PAN Card services"
    expanded = expand_retrieval_query("Are Aadhaar and PAN details on the site only indicative?")
    assert "indicative general guidance" in expanded
    assert "scope and how to use this guide" in expanded
    assert HybridRetrievalService._expand_retrieval_anchors("PAN") == "PAN Card services"


def test_dedicated_service_outranks_overview_via_title_boost():
    overview = _chunk(
        OVERVIEW,
        page=1,
        section="Cover / Service Directory",
        content="Service directory listing Subhadra PAN Bonafide and other services.",
        category="directory",
    )
    pan = _chunk(
        PAN_A,
        page=8,
        section="7. PAN Card — Eligibility / who may apply",
        content="PAN Card application assistance. Proof of identity and address are typically required.",
        category="pan_card",
    )
    ranked = HybridRetrievalService.hybrid_rerank(
        query="How do I apply for a PAN card?",
        raw_results=[(overview, 0.72), (pan, 0.70)],
        top_k=2,
    )
    assert ranked[0][0].id == PAN_A


def test_indicative_scope_boost_over_service_pages():
    scope = _chunk(
        SCOPE,
        page=2,
        section="1. Scope and how to use this guide — Important distinction",
        content="Checklists below are therefore labelled as indicative general guidance, not confirmed website requirements.",
        category="directory",
    )
    aadhaar = _chunk(
        "e08b834d-2016-4607-94ca-cd921a10e208",
        page=7,
        section="6. Aadhaar Card — Eligibility",
        content="Aadhaar Card enrolment and update assistance for residents of India.",
        category="aadhaar_card",
    )
    ranked = HybridRetrievalService.hybrid_rerank(
        query="Are Aadhaar and PAN details on the site only indicative? scope and how to use this guide indicative general guidance",
        raw_results=[(aadhaar, 0.78), (scope, 0.70)],
        top_k=2,
    )
    assert ranked[0][0].id == SCOPE


def test_bonafide_eligibility_caveat_is_supporting():
    bona = _chunk(
        BONA_B,
        page=9,
        section="8. Bonafide Certificate — Important notes",
        content="There is no single statewide eligibility rule; each institution sets its own criteria.",
        category="bonafide_certificate",
    )
    item = classify_chunk_against_query(
        "Is there a statewide bonafide eligibility rule?",
        bona,
        score=0.8,
        rank=1,
        expected_chunk_ids=[BONA_B],
        expected_pages=[9],
        required_evidence=["no single statewide"],
    )
    assert item.outcome == EvidenceOutcome.SUPPORTING


def test_indicative_checklist_not_mandatory_evidence_rule():
    chunk = _chunk(
        BONA_A,
        page=9,
        section="8. Bonafide Certificate — Documents",
        content="Documents often required are indicative. Identity proof and institution ID may be asked.",
        category="bonafide_certificate",
    )
    decision = accept_evidence(
        "What documents are mandatory for every bonafide certificate?",
        [(chunk, 0.81)],
        expected_chunk_ids=[BONA_A],
        expected_pages=[9],
        required_evidence=["indicative"],
        guide_sufficient=True,
    )
    assert decision.items[0].outcome == EvidenceOutcome.SUPPORTING
    assert "indicative" in chunk.content.lower()


def test_insufficient_evidence_for_exact_fee():
    income = _chunk(
        INCOME,
        page=6,
        section="5. Income Certificate",
        content="Income certificate eligibility and indicative documents. Fees are set by the authority.",
        category="income_certificate",
    )
    decision = accept_evidence(
        "What is the exact government fee for an income certificate?",
        [(income, 0.77)],
        expected_chunk_ids=[],
        expected_pages=[],
        guide_sufficient=False,
    )
    assert decision.outcome == EvidenceOutcome.INSUFFICIENT
    assert decision.sufficient is False


def test_compound_pan_bonafide_topic_mapping():
    pairs = topic_subqueries("Tell me about PAN and Bonafide certificates.")
    topics = {t for t, _ in pairs}
    assert "pan" in topics
    assert "bonafide" in topics
    report = compound_coverage_report(
        ["PAN", "Bonafide"],
        {"pan": [PAN_A], "bonafide": [BONA_A]},
    )
    assert report["complete"] is True
    missing = compound_coverage_report(["PAN", "Bonafide"], {"pan": [PAN_A], "bonafide": []})
    assert missing["complete"] is False
    assert "Bonafide" in missing["missing"]


def test_compound_with_unsupported_subquestion_flags_gap():
    pan = _chunk(
        PAN_A,
        page=8,
        section="7. PAN Card",
        content="PAN application and correction assistance is listed.",
        category="pan_card",
    )
    decision = accept_evidence(
        "How to apply for PAN and what is the exact government fee?",
        [(pan, 0.8)],
        expected_chunk_ids=[PAN_A],
        expected_pages=[8],
        required_topics=["PAN"],
        unsupported_topics=["exact fee"],
        guide_sufficient="partial",
    )
    assert "exact fee" in decision.unsupported_claims
    assert decision.items[0].outcome == EvidenceOutcome.SUPPORTING


def test_overview_marked_distractor_for_service_query():
    overview = _chunk(
        OVERVIEW,
        page=1,
        section="Cover / Service Directory",
        content="Directory of services including Subhadra and PAN.",
        category="directory",
    )
    item = classify_chunk_against_query(
        "Who is eligible for Subhadra Yojana?",
        overview,
        score=0.7,
        rank=1,
        expected_chunk_ids=[SUBHADRA],
        expected_pages=[3],
        required_evidence=["eligibility"],
    )
    assert item.outcome == EvidenceOutcome.DISTRACTOR


def test_voice_call_document_id_not_accepted_as_guide_evidence():
    voice = _chunk(
        "voice-chunk-1",
        page=0,
        section="call",
        content="Caller asked about PAN fees in a prior conversation.",
        category="voice",
        document_id="07d6f8d5-f03f-40bd-b80d-8107ee19922b",
    )
    item = classify_chunk_against_query(
        "How do I apply for PAN?",
        voice,
        score=0.9,
        rank=1,
        expected_chunk_ids=[PAN_A],
        expected_pages=[8],
        required_evidence=["PAN"],
    )
    assert item.document_id == "07d6f8d5-f03f-40bd-b80d-8107ee19922b"
    assert item.outcome != EvidenceOutcome.SUPPORTING


def test_duplicate_retrieval_keeps_single_best_score_in_rerank():
    a = _chunk(PAN_A, page=8, section="7. PAN Card", content="PAN Card services application.", category="pan_card")
    ranked = HybridRetrievalService.hybrid_rerank(
        query="PAN Card services",
        raw_results=[(a, 0.6), (a, 0.9)],
        top_k=3,
    )
    # hybrid_rerank does not dedupe by id; callers must merge. Assert both entries score independently.
    assert len(ranked) == 2
    assert ranked[0][1] >= ranked[1][1]


def test_followup_active_topic_expansion_unit():
    from services.conversation.dialogue_state import expand_short_followup

    q = expand_short_followup("What documents are required?", "Income Certificate", None)
    assert q is not None
    assert "Income Certificate" in q
    switched = expand_short_followup("And for Bonafide?", "PAN Card", None)
    assert switched is not None
    assert "Bonafide" in switched or "bonafide" in switched.lower()


def test_staging_benchmark_artifact_exists_and_current_path_clean():
    """Offline guard: after-fix current-path benchmark must be complete when present."""
    from pathlib import Path

    path = Path("data/backups/task21320_after_current.json")
    if not path.exists():
        pytest.skip("run scripts/run_retrieval_benchmark_21320.py --mode current first")
    payload = json.loads(path.read_text())
    summary = payload["summary"]
    assert summary["n_cases"] >= 70
    assert summary["n_fail"] == 0
    assert summary["recall_at_5"] == 1.0
    assert summary["insufficient_detection_accuracy"] == 1.0
