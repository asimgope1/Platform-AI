"""Tests for the self-training, domain-agnostic SLM Mini IVR Model + auto-finetune wiring."""
from __future__ import annotations

import json
from types import SimpleNamespace

from scripts.expand_jana_seva_permutations import build_catalog
from services.knowledge.slm_mini_ivr_model import SLMMiniIVRModel


def test_slm_trains_and_answers_any_arbitrary_domain(tmp_path):
    model_file = tmp_path / "slm_test.json"
    slm = SLMMiniIVRModel(model_path=model_file)

    # Train on a completely non-farming, non-citizen domain (Hospital Helpline)
    status = slm.train_from_sections(
        helpline_name="Sunrise City Hospital Helpline",
        tenant_id="tenant-hospital",
        document_titles=["Sunrise_City_Hospital_Guide.pdf"],
        sections=[
            (
                "OPD Timings",
                "Outpatient department OPD runs Monday to Saturday from 8 AM to 4 PM. "
                "Emergency trauma care is open 24 hours every day.",
            ),
            (
                "Lab Reports",
                "Blood test and radiology reports can be downloaded from the patient portal within 6 hours. "
                "Bring your hospital registration number to collect printed copies.",
            ),
        ],
        ollama_results={
            "OPD Timings": {
                "summary": "OPD is open Monday to Saturday from 8 AM to 4 PM, and emergency care is open 24 hours.",
                "qa_pairs": [
                    {
                        "question": "What are the OPD timings?",
                        "answer": "Our OPD runs Monday to Saturday from 8 AM to 4 PM, and emergency care is open 24 hours.",
                        "section": "OPD Timings",
                        "keywords": ["opd", "timings", "monday", "saturday", "emergency"],
                        "source": "ollama_distilled",
                    }
                ],
            }
        },
    )

    assert status["ready"] is True
    assert status["helpline_name"] == "Sunrise City Hospital Helpline"
    assert status["ollama_distilled_sections"] == 1
    assert status["extractive_sections"] == 1
    assert model_file.exists()

    # Meta intents dynamically reflect the ingested hospital guide
    greet = slm.answer("hello")
    assert greet is not None and "Sunrise City Hospital Helpline" in greet.text
    who = slm.answer("What is your name?")
    assert who is not None and "Sunrise City Hospital Helpline" in who.text
    caps = slm.answer("What can you do?")
    assert caps is not None and "OPD Timings" in caps.text

    # Ollama-distilled Q&A match
    opd = slm.answer("When is OPD open?")
    assert opd is not None and "8 AM to 4 PM" in opd.text
    assert opd.source == "slm_ollama_distilled"

    # Extractive-distilled Q&A match (even when Ollama didn't distill this section)
    lab = slm.answer("How do I get my blood test lab reports?")
    assert lab is not None and "6 hours" in lab.text

    # Multi-turn follow-up context awareness
    hist = [SimpleNamespace(role="user", content="Tell me about lab reports")]
    followup = slm.answer("how?", conversation_history=hist)
    assert followup is not None and ("portal" in followup.text or "reports" in followup.text)

    # Reload from disk works identically
    reloaded = SLMMiniIVRModel(model_path=model_file)
    assert reloaded.helpline_name == "Sunrise City Hospital Helpline"
    assert reloaded.answer("What are the OPD timings?") is not None


def test_subhadra_specific_curated_answers(tmp_path):
    catalog_file = tmp_path / "jana_seva_catalog.json"
    catalog_file.write_text(json.dumps(build_catalog()), encoding="utf-8")
    model = SLMMiniIVRModel(model_path=tmp_path / "slm.json")
    model.merge_curated_catalog(catalog_file)

    cases = [
        ("What is the age limit for Subhadra?", ("twenty-one", "below sixty")),
        ("Can a married woman apply?", ("married woman", "can apply")),
        ("Can a woman apply if she does not have an Aadhaar card?", ("aadhaar is required", "first")),
        ("How can I check my Subhadra application status?", ("official portal", "application")),
        ("What should I do if my Subhadra application gets rejected?", ("rejection reason", "correct")),
        ("Can I apply if I already receive another government benefit?", ("one thousand five hundred", "eighteen thousand")),
        ("Is a bank account mandatory for Subhadra?", ("yes", "d b t enabled")),
        ("My Aadhaar and bank account have different names. Can I still apply?", ("should match", "update")),
    ]
    for question, expected_phrases in cases:
        answer = model.answer(question, language="en", min_confidence=0.42)
        assert answer is not None
        assert answer.source == "slm_curated_guide"
        assert all(phrase in answer.text.lower() for phrase in expected_phrases)


def test_jana_seva_priority_curated_answers_do_not_cross_services(tmp_path):
    catalog_file = tmp_path / "jana_seva_catalog.json"
    catalog_file.write_text(json.dumps(build_catalog()), encoding="utf-8")
    model = SLMMiniIVRModel(model_path=tmp_path / "slm.json")
    model.merge_curated_catalog(catalog_file)

    cases = [
        ("What is Form 6 used for?", ("form 6", "new voter")),
        ("What is Form 8 used for?", ("form 8", "correct")),
        ("Can I have two voter IDs if I live in two different states?", ("only one", "do not keep two")),
        ("What should I do if my PAN and Aadhaar details do not match?", ("pan and aadhaar", "update")),
        ("Can I update my date of birth on Aadhaar?", ("date-of-birth update", "document")),
        ("What happens if my caste certificate application is rejected?", ("rejection reason", "reapply")),
        ("Who issues a bonafide certificate?", ("school", "institution")),
        ("Can I share my Aadhaar OTP with your agent?", ("never share", "o t p")),
        ("Till what age can women get Subhadra yojana benefit?", ("twenty-one", "below sixty")),
    ]
    for question, expected_phrases in cases:
        answer = model.answer(question, language="en", min_confidence=0.42)
        assert answer is not None
        assert answer.source == "slm_curated_guide"
        assert "subhadra" not in answer.text.lower() or "subhadra" in question.lower()
        assert all(phrase in answer.text.lower() for phrase in expected_phrases)


def test_domain_help_request_is_not_treated_as_meta_help(tmp_path):
    catalog_file = tmp_path / "jana_seva_catalog.json"
    catalog_file.write_text(json.dumps(build_catalog()), encoding="utf-8")
    model = SLMMiniIVRModel(model_path=tmp_path / "slm.json")
    model.merge_curated_catalog(catalog_file)

    answer = model.answer("Can Jana Seva help me prepare a power of attorney?")
    assert answer is not None
    assert answer.source == "slm_curated_guide"
    assert "power of attorney" in answer.text.lower()
