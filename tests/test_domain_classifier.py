"""Unit tests for DomainDecisionClassifier (no model download required)."""

from __future__ import annotations

from services.voice.orchestration.domain_classifier import DomainDecisionClassifier
from services.voice.orchestration.domain_decision import DomainDecision


def _fake_embed(texts):
    out = []
    for t in texts:
        low = t.lower()
        if any(k in low for k in ("status", "application number", "bank balance", "credited", "स्टेटस")):
            out.append([0.0, 0.0, 1.0, 0.0])
        elif any(k in low for k in ("subhadra", "caste", "residence", "income", "aadhaar")):
            out.append([1.0, 0.0, 0.0, 0.0])
        elif any(k in low for k in ("swiggy", "weather", "train", "cricket", "zomato")):
            out.append([0.0, 1.0, 0.0, 0.0])
        else:
            out.append([0.5, 0.5, 0.0, 0.0])
    return out


def test_domain_classifier_all_four_decisions():
    clf = DomainDecisionClassifier(embed_fn=_fake_embed)
    assert clf.classify("Who is eligible for Subhadra Yojana?").decision == DomainDecision.IN_DOMAIN
    assert clf.classify("Order biryani from Swiggy").decision == DomainDecision.OUT_OF_DOMAIN
    assert clf.classify("What is my application number status?").decision == DomainDecision.IN_DOMAIN_UNSUPPORTED
    assert clf.classify("Tell me about my certificate").decision == DomainDecision.AMBIGUOUS
    assert clf.classify("").decision == DomainDecision.AMBIGUOUS


def test_domain_classifier_fails_closed_on_error():
    def _boom(_texts):
        raise RuntimeError("encoder unavailable")

    clf = DomainDecisionClassifier(embed_fn=_boom)
    res = clf.classify("Subhadra Yojana")
    assert res.decision == DomainDecision.AMBIGUOUS
    assert res.reason == "classifier_error"
