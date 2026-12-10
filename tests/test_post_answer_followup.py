"""Every normal answer should invite another query with supports + examples."""
from services.ivr.jana_seva_topics import (
    ensure_post_answer_followup,
    jana_seva_post_answer_followup,
    reply_already_offers_more,
)


def test_followup_appended_to_plain_answer():
    body = "Subhadra pays up to fifty thousand rupees over five years."
    out = ensure_post_answer_followup(
        body, "en", source="slm_curated_guide", topic="Subhadra Scheme"
    )
    assert body in out
    low = out.lower()
    assert "would you also like" in low
    assert "eligibility" in low or "benefit amount" in low
    assert "another question" in low
    # Default follow-up stays short — no full supports dump every turn.
    assert "i support" not in low
    assert "register complaint" not in low
    assert out.endswith(jana_seva_post_answer_followup("en", topic="Subhadra Scheme"))


def test_followup_not_duplicated_when_already_present():
    body = "Done. Is there anything else I can help you with today?"
    assert reply_already_offers_more(body)
    out = ensure_post_answer_followup(body, "en", source="complaint_cycle")
    assert out == body


def test_followup_skipped_for_describe_prompt():
    body = "Certainly! Please describe the issue or problem you are experiencing."
    out = ensure_post_answer_followup(body, "en", source="complaint_cycle")
    assert out == body


def test_followup_skipped_for_farewell_sources():
    body = "Okay, you can drop the call now. Have a wonderful day!"
    out = ensure_post_answer_followup(body, "en", source="farewell_skip_rating")
    assert out == body


def test_hindi_followup_appended():
    body = "सुभद्रा योजना महिलाओं के लिए वित्तीय सहायता है।"
    out = ensure_post_answer_followup(body, "hi", source="slm_curated_guide", topic="subhadra")
    assert "जानना चाहेंगे" in out
    assert "पात्रता" in out or "दस्तावेज़" in out
    assert "मैं सुभद्रा" not in out


def test_caste_topic_examples():
    follow = jana_seva_post_answer_followup("en", topic="Caste Certificate").lower()
    assert "required documents" in follow or "how to apply" in follow
    assert "i support" not in follow
    full = jana_seva_post_answer_followup("en", topic="Caste Certificate", full=True).lower()
    assert "i support" in full
    assert "register complaint" in full


def test_services_overview_does_not_get_topic_followup():
    body = (
        "Of course — I can help you with Subhadra Scheme, legal documents, caste certificate, "
        "income certificate, Aadhaar, PAN, bonafide, residence certificate, and voter ID. "
        "Which one shall we talk about?"
    )
    assert reply_already_offers_more(body)
    out = ensure_post_answer_followup(body, "en", source="slm_curated_guide")
    assert out == body
    assert "would you also like" not in out.lower()


def test_clarifying_answer_skips_followup():
    body = (
        "Tell us if you need a new registration, address shift, correction, or replacement, "
        "and we'll follow the current Election Commission form for that."
    )
    out = ensure_post_answer_followup(body, "en", source="slm_curated_guide", topic="voter")
    assert out == body


def test_meta_greeting_source_skips_followup():
    body = "Hello! You're through to Jana Seva Odisha Service Helpline. How can I help you today?"
    out = ensure_post_answer_followup(body, "en", source="slm_mini_ivr_meta")
    assert out == body
    assert "would you also like" not in out.lower()


def test_choice_prompt_skips_followup():
    body = (
        "Tell me which one your notice asks for — bonafide, income, caste, or residence — "
        "and I will guide that checklist."
    )
    out = ensure_post_answer_followup(body, "en", source="slm_curated_guide")
    assert out == body
