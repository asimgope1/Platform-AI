"""Regression tests for STT entity normalization and safe compound question splitting."""

import pytest
from services.conversation.response_generator import split_subquestions


def test_stt_entity_normalization_and_splitting():
    assert split_subquestions("Can you tell me about Subhadra Yojana?") == [
        "Can you tell me about Subhadra Yojana?"
    ]
    assert split_subquestions("Can you tell me about Subhadraya, Ujna?") == [
        "Can you tell me about Subhadra Yojana?"
    ]
    assert split_subquestions("What is Subhadra Yojana and who is eligible?") == [
        "What is Subhadra Yojana",
        "who is eligible?",
    ]
    assert split_subquestions("How do I apply for a caste certificate, and what documents are needed?") == [
        "How do I apply for a caste certificate",
        "and what documents are needed?",
    ]
    assert split_subquestions("Tell me about PAN card.") == ["Tell me about PAN card."]
    assert split_subquestions("What is the eligibility for Subhadra Scheme?") == [
        "What is the eligibility for Subhadra Scheme?"
    ]
    assert split_subquestions("Tell me about bona fide certificate.") == [
        "Tell me about bonafide certificate."
    ]


def test_expand_retrieval_query_bare_pan_only():
    from services.conversation.response_generator import expand_retrieval_query

    assert expand_retrieval_query("PAN") == "PAN Card services"
    assert expand_retrieval_query(" PAN ") == "PAN Card services"
    assert expand_retrieval_query("pan") == "PAN Card services"
    assert expand_retrieval_query("PAN card") == "PAN card"
    assert expand_retrieval_query("PAN correction") == "PAN correction"
    assert expand_retrieval_query("PAN reprint") == "PAN reprint"
    assert expand_retrieval_query("PAN and bona fide certificate") == "PAN and bona fide certificate"


def test_bonafide_stt_variants_scoped_to_certificate():
    assert split_subquestions("How can I apply for PAN Card and bona fives certificate?") == [
        "How can I apply for PAN Card?",
        "How can I apply for bonafide certificate?",
    ]
    assert split_subquestions("How can I apply for PAN Card and one of five certificate?") == [
        "How can I apply for PAN Card?",
        "How can I apply for bonafide certificate?",
    ]
    assert split_subquestions("Select one of five options.") == ["Select one of five options."]


@pytest.mark.asyncio
async def test_continue_confirmation_does_not_loop():
    from services.conversation.response_generator import RAGFirstResponseGenerator

    rg = RAGFirstResponseGenerator()
    res = await rg.generate_response(
        user_message="Continue.",
        conversation_history=[],
        orchestrator=None,
        tenant_id="879e9bda-8049-4824-9aa0-fc5e9f0012d9",
        language="en",
    )
    assert res.source == "confirmation_clarification"
    assert "would you like me to proceed" not in res.text.lower()
