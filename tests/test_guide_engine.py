"""Guide engine: auto profile, size-based context selection, prompt prefix stability, answer cache, facts.

Uses a synthetic hospital guide so nothing here depends on any specific production guide.
"""
import time
from types import SimpleNamespace

import pytest

from platform_core.contracts.requests import ChatMessage
from services.conversation import answer_cache as ac
from services.conversation.guide_context import build_guide_document, select_context
from services.conversation.response_generator import _is_subhadra_specific_question, build_guide_messages
from services.knowledge import domain_packs, guide_profile

TENANT = "test-hospital-tenant"

HOSPITAL_GUIDE = """1. About City Care Hospital
City Care Hospital is a multi-speciality hospital. The Cardiology Wing and the Maternity Wing are open to all patients.
The Cardiology Wing handles heart check-ups. Patients visit the Cardiology Wing with prior appointments.

2. OPD Timings
The outpatient department is open Monday to Saturday from 9:00 AM to 5:00 PM.
Emergency services run all day.

3. Consultation Fees
A general consultation costs Rs 500. A specialist consultation in the Cardiology Wing costs Rs 800.
Senior citizens above 60 years get a 20 percent discount.

4. Health Card
The Wellness Card gives free annual check-ups. Apply for the Wellness Card at the help desk with an ID proof.
The Wellness Card is valid for 365 days.

5. Contact
Helpline: +91 9876543210. Email: help@citycare.example. Website: https://citycare.example/contact
"""


def _rows(text: str, title: str = "City_Care_Hospital_Guide.pdf", pad_sections: int = 0):
    body = text
    for i in range(pad_sections):
        body += f"\n{6 + i}. Department Notes {i + 1}\n" + ("Ward procedures and visiting rules are explained here. " * 40) + "\n"
    chunks = [body[i:i + 900] for i in range(0, len(body), 900)]
    return [(title, f"c{i}", i, c) for i, c in enumerate(chunks)]


@pytest.fixture()
def hospital_guide():
    return build_guide_document(TENANT, _rows(HOSPITAL_GUIDE))


@pytest.fixture()
def hospital_profile(hospital_guide):
    profile = guide_profile.build_profile_from_guide(hospital_guide, helpline_name="City Care Helpline")
    guide_profile.set_profile(profile)
    domain_packs.set_active_packs(TENANT, [])
    yield profile
    guide_profile.set_profile(None, TENANT)


# ── Profile ──────────────────────────────────────────────────────────────────


def test_profile_sections_vocabulary_and_facts(hospital_profile):
    titles = [s["title"] for s in hospital_profile.sections]
    assert "OPD Timings" in titles and "Consultation Fees" in titles
    assert "Wellness" in hospital_profile.proper_terms
    assert "Wellness Card" in hospital_profile.vocabulary or "Health Card" in hospital_profile.vocabulary
    types = {f.type for f in hospital_profile.facts}
    assert {"phone", "email", "url", "timing", "fee", "limit"} <= types
    assert "City Care Helpline" in hospital_profile.guide_map


def test_profile_roundtrips_through_json(hospital_profile):
    again = guide_profile.GuideProfile.from_json(hospital_profile.to_json())
    assert again.version == hospital_profile.version
    assert [f.value for f in again.facts] == [f.value for f in hospital_profile.facts]


def test_vocabulary_correction_fixes_misheard_terms(hospital_profile):
    fixed = guide_profile.correct_with_vocabulary("how do i get the welness card", TENANT)
    assert "Wellness" in fixed
    assert guide_profile.correct_with_vocabulary("what are the opd timings", TENANT) == "what are the opd timings"


def test_profile_anchors_used_without_pack(hospital_profile):
    anchors = guide_profile.profile_query_anchors(TENANT)
    assert any("Consultation Fees" in exp for _t, exp in anchors)


# ── Facts ────────────────────────────────────────────────────────────────────


def test_fact_lookup_contact_and_amounts(hospital_profile):
    phone = guide_profile.lookup_fact("What is the helpline number?", TENANT)
    assert phone is not None and "9876543210" in guide_profile.spoken_fact(phone)
    fee = guide_profile.lookup_fact("How much is a specialist consultation fee?", TENANT)
    assert fee is not None and "800" in fee.sentence
    timing = guide_profile.lookup_fact("What are the OPD timings?", TENANT)
    assert timing is not None and "9:00 AM" in timing.sentence


def test_fact_lookup_refuses_unnamed_topic_amounts(hospital_profile):
    assert guide_profile.lookup_fact("How much does it cost?", TENANT) is None
    assert guide_profile.lookup_fact("How can I apply online on the website for a card?", TENANT) is None


# ── Context selection ────────────────────────────────────────────────────────


def test_small_guide_uses_full_mode(hospital_guide, monkeypatch):
    monkeypatch.setenv("IVR_LLM_CONTEXT_TOKENS", "8192")
    sel = select_context(hospital_guide, model_alias="gemma-guide", question="OPD timings")
    assert sel.mode == "full"
    assert "Consultation Fees" in sel.system_context


def test_large_guide_uses_section_mode(monkeypatch):
    big = build_guide_document(TENANT, _rows(HOSPITAL_GUIDE, pad_sections=12))
    monkeypatch.setenv("IVR_LLM_CONTEXT_TOKENS", "2600")
    sel = select_context(big, model_alias="gemma-guide", question="What are the consultation fees?", helpline_name="City Care Helpline")
    assert big.tokens > sel.budget_tokens
    assert sel.mode == "sections"
    assert sel.section_titles[0] == "Consultation Fees"
    assert sel.context_tokens <= sel.budget_tokens
    assert "Rs 800" in sel.turn_context
    assert "Ward procedures" not in sel.system_context


# ── Prompt layout ────────────────────────────────────────────────────────────


def test_system_prefix_identical_across_languages_and_history_once(hospital_guide, monkeypatch):
    monkeypatch.setenv("IVR_LLM_CONTEXT_TOKENS", "8192")
    sel = select_context(hospital_guide, model_alias="gemma-guide")
    history = [
        ChatMessage(role="user", content="Tell me about the Wellness Card"),
        ChatMessage(role="assistant", content="It gives free annual check-ups."),
    ]
    en = build_guide_messages(sel, ["How do I apply?"], language="en", conversation_history=history, helpline_name="City Care Helpline")
    hi = build_guide_messages(sel, ["How do I apply?"], language="hi", conversation_history=history, helpline_name="City Care Helpline")
    assert en[0].content == hi[0].content
    assert len(en) == 2
    joined = "\n".join(m.content for m in en)
    assert joined.count("Tell me about the Wellness Card") == 1


# ── Answer cache ─────────────────────────────────────────────────────────────


def test_answer_cache_skip_rules():
    assert ac.is_cacheable_question("What are the OPD timings?")
    assert not ac.is_cacheable_question("How do I apply for it?")
    assert not ac.is_cacheable_question("What is the status of my order 4821?")
    assert not ac.is_cacheable_question("timings?")
    assert ac.is_off_topic_question("what is the weather outside")
    assert not ac.is_cacheable_question("what is the weather outside")

    good = SimpleNamespace(text="The OPD is open from 9 AM to 5 PM.", source="full_guide_gemma", grounded=True, used_fallback=False)
    assert ac.should_store(good, "What are the OPD timings?")
    assert not ac.should_store(good, "What are the OPD timings?", tool_output="order: shipped")
    assert not ac.should_store(SimpleNamespace(**{**good.__dict__, "source": "capability_fallback"}), "What are the OPD timings?")
    assert not ac.should_store(SimpleNamespace(**{**good.__dict__, "used_fallback": True}), "What are the OPD timings?")
    # Polluted weather→Aadhaar must never be stored or returned.
    aadhaar = SimpleNamespace(
        text="We can help with Aadhaar enrolment, updates, and download.",
        source="slm_curated_guide",
        grounded=True,
        used_fallback=False,
    )
    assert not ac.should_store(aadhaar, "what is the weather outside")
    assert not ac.topics_compatible(
        "what is the weather outside",
        "We can help with Aadhaar enrolment, updates, and download.",
    )
    cache = ac.AnswerCache(ttl_seconds=60, max_entries=8)
    # Simulate a polluted entry already in memory from an older bug.
    key = cache._key(TENANT, "v1", "en", "what is the weather outside")
    cache._data[key] = (time.monotonic(), aadhaar.text, "slm_curated_guide")
    assert cache.get(TENANT, "v1", "en", "what is the weather outside") is None


def test_subhadra_specific_questions_bypass_generic_fact_and_answer_cache():
    assert _is_subhadra_specific_question("What is the age limit for Subhadra?")
    assert _is_subhadra_specific_question("Can I apply for Subhadra with another government benefit?")
    assert _is_subhadra_specific_question("How can I check my Subhadra application status?")
    assert _is_subhadra_specific_question("Can a woman apply if she does not have an Aadhaar card?")
    assert _is_subhadra_specific_question("My Aadhaar and bank account have different names. Can I still apply?")
    assert not _is_subhadra_specific_question("Check my complaint ticket status")


def test_answer_cache_versioning_and_clear():
    cache = ac.AnswerCache(ttl_seconds=60, max_entries=2)
    cache.put(TENANT, "v1", "en", "What are the OPD timings?", "9 to 5.", "full_guide_gemma")
    assert cache.get(TENANT, "v1", "en", "what are the  OPD timings") == ("9 to 5.", "full_guide_gemma")
    assert cache.get(TENANT, "v2", "en", "What are the OPD timings?") is None
    assert cache.get(TENANT, "v1", "hi", "What are the OPD timings?") is None
    cache.put(TENANT, "v1", "en", "What is the consultation fee?", "Rs 500.", "guide_fact")
    cache.put(TENANT, "v1", "en", "Where is the Cardiology Wing?", "Block B.", "full_guide_gemma")
    assert len(cache) == 2
    cache.clear(TENANT)
    assert len(cache) == 0


# ── Domain packs ─────────────────────────────────────────────────────────────


def test_packs_activate_from_document_titles():
    legacy = domain_packs.legacy_pack_ids()
    assert legacy, "a pack must declare legacy_env_flag"
    pack = domain_packs.load_packs()[legacy[0]]
    marker = pack.get("match")["title_markers"][0]
    assert legacy[0] in domain_packs.match_packs_for_titles([f"{marker} guide.pdf"])
    assert domain_packs.match_packs_for_titles(["City_Care_Hospital_Guide.pdf"]) == []


def test_tenant_without_packs_gets_only_generic_rules(hospital_profile):
    assert domain_packs.query_anchors(TENANT) == []
    assert domain_packs.term_list("direct_answer_terms", TENANT) == ()
    assert domain_packs.deterministic_catalog(TENANT) is None
    states, cities = domain_packs.locations()
    assert states and cities
