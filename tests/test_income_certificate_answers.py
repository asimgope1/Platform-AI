"""Regression coverage for Odisha income-certificate answers and compound isolation."""
from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

from scripts.expand_jana_seva_permutations import build_catalog
from services.conversation.response_generator import _answer_compound, split_subquestions
from services.knowledge import slm_mini_ivr_model as slm_module
from services.knowledge.slm_mini_ivr_model import SLMMiniIVRModel


QUESTIONS = [
    ("How can I apply for an income certificate in Odisha?", "edistrict.odisha.gov.in"),
    ("What documents are needed for an income certificate?", "copy of r o r"),
    ("Can I apply for an income certificate without a salary slip?", "one listed proof"),
    ("Whose income is considered when calculating family income?", "common mess"),
    ("Can a student apply for an income certificate?", "being a student"),
    ("Where can I get my income certificate verified?", "concerned tahasil"),
    ("What should I do if my income certificate application is rejected?", "rejection reason"),
    ("Can I use my father's income certificate for my scholarship?", "do not assume"),
    ("How can I correct a mistake in my income certificate?", "do not alter"),
    ("Is an income certificate required for college admission?", "not for every"),
]

FORBIDDEN_SUBHADRA_BLEED = (
    "subhadra",
    "nfsa",
    "sfss",
    "ration card",
    "14678",
    "one four six seven eight",
    "two lakh fifty thousand",
    "subhadra.odisha.gov.in",
)


def _income_model(tmp_path) -> SLMMiniIVRModel:
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps(build_catalog()), encoding="utf-8")
    model = SLMMiniIVRModel(model_path=tmp_path / "slm.json")
    model.merge_curated_catalog(catalog)
    return model


def test_all_income_questions_use_specific_curated_answers(tmp_path):
    model = _income_model(tmp_path)

    for question, expected in QUESTIONS:
        result = model.answer(question, language="en", min_confidence=0.42)
        assert result is not None, question
        assert result.source == "slm_curated_guide", question
        assert "income certificate" in result.section.lower(), question
        assert expected in result.text.lower(), (question, result.text)
        assert not any(term in result.text.lower() for term in FORBIDDEN_SUBHADRA_BLEED), (
            question,
            result.text,
        )


def test_income_batch_is_numbered_and_topic_isolated(tmp_path, monkeypatch):
    model = _income_model(tmp_path)
    monkeypatch.setattr(slm_module, "slm_mini_ivr", model)
    generator = MagicMock()
    generator.generate_response = AsyncMock()
    batch = " ".join(f"{number}. {question}" for number, (question, _) in enumerate(QUESTIONS, 11))
    subquestions = split_subquestions(batch)
    assert len(subquestions) == 10

    answers = asyncio.run(
        _answer_compound(
            generator,
            subquestions,
            tenant_id="test",
            service_category=None,
            session_factory=None,
            language="en",
            orchestrator=None,
            call_uuid="income-regression",
        )
    )

    assert answers
    text = answers[0]
    assert "That was a long list of questions" in text
    assert "1. How to apply:" in text
    assert "10. College admission:" in text
    assert "Also, For Income Certificate" not in text
    assert not any(term in text.lower() for term in FORBIDDEN_SUBHADRA_BLEED)
    for _, expected in QUESTIONS:
        assert expected in text.lower()
    generator.generate_response.assert_not_awaited()
