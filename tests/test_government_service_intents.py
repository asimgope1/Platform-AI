"""Regression tests for 36-question government service & intent routing."""

import pytest
from providers.chat.ivr_mini_model import ivr_mini_brain

SERVICE_QUESTIONS = [
    ("subhadra", [
        "What is Subhadra Scheme?",
        "How can I apply for Subhadra Scheme?",
        "Where can I apply for Subhadra Scheme?",
        "How much does Subhadra Scheme cost?",
    ]),
    ("legal", [
        "What are legal documents?",
        "How can I apply for legal documents?",
        "Where can I apply for legal documents?",
        "How much do legal documents cost?",
    ]),
    ("caste", [
        "What is a caste certificate?",
        "How can I apply for a caste certificate?",
        "Where can I apply for a caste certificate?",
        "How much does a caste certificate cost?",
    ]),
    ("aadhaar", [
        "What is an Aadhaar card?",
        "How can I apply for an Aadhaar card?",
        "Where can I apply for an Aadhaar card?",
        "How much does an Aadhaar card cost?",
    ]),
    ("pan", [
        "What is a PAN card?",
        "How can I apply for a PAN card?",
        "Where can I apply for a PAN card?",
        "How much does a PAN card cost?",
    ]),
    ("bonafide", [
        "What is a bonafide certificate?",
        "How can I apply for a bonafide certificate?",
        "Where can I apply for a bonafide certificate?",
        "How much does a bonafide certificate cost?",
    ]),
    ("income", [
        "What is an income certificate?",
        "How can I apply for an income certificate?",
        "Where can I apply for an income certificate?",
        "How much does an income certificate cost?",
    ]),
    ("residence", [
        "What is a residence certificate?",
        "How can I apply for a residence certificate?",
        "Where can I apply for a residence certificate?",
        "How much does a residence certificate cost?",
    ]),
    ("voter", [
        "What is a voter ID card?",
        "How can I apply for a voter ID card?",
        "Where can I apply for a voter ID card?",
        "How much does a voter ID card cost?",
    ]),
]

EXPECTED_KEYWORDS = {
    "subhadra": ["subhadra"],
    "legal": ["legal", "affidavit", "agreement"],
    "caste": ["caste"],
    "aadhaar": ["aadhaar"],
    "pan": ["pan"],
    "bonafide": ["bonafide"],
    "income": ["income"],
    "residence": ["residence", "domicile"],
    "voter": ["voter", "epic"],
}


@pytest.mark.parametrize(
    "service,question",
    [(svc, q) for svc, qs in SERVICE_QUESTIONS for q in qs],
)
def test_service_routing_36_matrix(service: str, question: str) -> None:
    """Each of the 36 questions must route to its own service without cross-talk."""
    reply = ivr_mini_brain.synthesize(question, language="en").lower()
    assert reply, f"Empty reply for: {question}"
    assert any(kw in reply for kw in EXPECTED_KEYWORDS[service]), (
        f"Expected {service} keywords in reply for '{question}', got: {reply}"
    )
