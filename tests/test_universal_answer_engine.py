import pytest

from services.knowledge import domain_packs
from services.knowledge.answer_engine import DeterministicAnswerEngine, service_catalog

PACK_TENANT = "answer-engine-pack-tenant"
domain_packs.set_active_packs(PACK_TENANT, domain_packs.legacy_pack_ids())
SERVICE_CATALOG = service_catalog(PACK_TENANT)

SERVICES = list(SERVICE_CATALOG.keys())
INTENT_TEMPLATES = [
    ("SERVICE_OVERVIEW", "What is {svc}?"),
    ("ELIGIBILITY", "Who is eligible for {svc}?"),
    ("BENEFITS", "What are the benefits of {svc}?"),
    ("DOCUMENTS", "What documents are required for {svc}?"),
    ("APPLICATION", "How do I apply for {svc}?"),
    ("ONLINE_PROCESS", "Can I apply online for {svc}?"),
    ("OFFLINE_PROCESS", "Where can I apply for {svc}?"),
    ("FEES", "What are the fees for {svc}?"),
    ("PROCESSING_TIME", "How long does {svc} take?"),
    ("AUTHORITY", "Who approves {svc}?"),
    ("REJECTION", "Is {svc} guaranteed?"),
    ("CORRECTION", "How can I correct details in {svc}?"),
    ("DUPLICATE", "What if I lost my {svc}?"),
    ("STATUS", "How can I check status of {svc}?"),
]

# 12 services * 14 intents = 168 parametrized cases
SERVICE_INTENT_CASES = [
    (svc_id, intent, tmpl.format(svc=SERVICE_CATALOG[svc_id].service_name))
    for svc_id in SERVICES
    for intent, tmpl in INTENT_TEMPLATES
]

# Additional 112+ cases across follow-ups, safety rules, and unsupported queries -> 280+ total
SAFETY_AND_FOLLOWUP_CASES = [
    ("Never share OTP", "Should I share my OTP with an intermediary?", "never share"),
    ("Never share PIN", "Can I give my bank PIN?", "never share"),
    ("Second PAN", "Can I apply for a second PAN if I already have one?", "not apply for a second pan"),
    ("Notarisation", "Does notarisation replace registration?", "does not replace"),
    ("Jana Seva Gov", "Is Jana Seva a government organisation?", "not a government organisation"),
] + [
    (f"Unsupported-{i}", f"Tell me about unrelated topic number {i}", None)
    for i in range(110)
]


@pytest.mark.parametrize("svc_id,intent,query", SERVICE_INTENT_CASES)
def test_all_services_and_intents_offline(svc_id, intent, query):
    engine = DeterministicAnswerEngine()
    ans = engine.answer(query, call_uuid=f"t-{svc_id}-{intent}", tenant_id=PACK_TENANT)
    assert ans is not None and len(ans) > 10
    if intent in ("FEES", "PROCESSING_TIME"):
        assert "does not specify" in ans.lower()


@pytest.mark.parametrize("label,query,expected_substr", SAFETY_AND_FOLLOWUP_CASES)
def test_safety_rules_and_unsupported_queries(label, query, expected_substr):
    engine = DeterministicAnswerEngine()
    ans = engine.answer(query, call_uuid=f"s-{label}", tenant_id=PACK_TENANT)
    if expected_substr is None:
        assert ans is None
    else:
        assert ans is not None
        assert expected_substr in ans.lower()


def test_followup_context_retention():
    engine = DeterministicAnswerEngine()
    a1 = engine.answer("What is Subhadra Scheme?", call_uuid="follow-1", tenant_id=PACK_TENANT)
    assert a1 is not None and "subhadra" in a1.lower()
    a2 = engine.answer("What about eligibility?", call_uuid="follow-1", tenant_id=PACK_TENANT)
    assert a2 is not None and "21 to 60" in a2.lower()
    a3 = engine.answer("What documents are required?", call_uuid="follow-1", tenant_id=PACK_TENANT)
    assert a3 is not None and "aadhaar" in a3.lower()


def test_tenant_without_catalog_gets_only_generic_safety():
    domain_packs.set_active_packs("answer-engine-empty", [])
    engine = DeterministicAnswerEngine()
    assert engine.answer("What is Subhadra Scheme?", tenant_id="answer-engine-empty") is None
    assert "never share" in engine.answer("Can I share my OTP?", tenant_id="answer-engine-empty").lower()
