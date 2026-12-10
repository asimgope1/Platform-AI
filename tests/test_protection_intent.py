"""Regression (call e7b53c3c): 'How do I control best in my paddy field?' was
answered by the irrigation/waterlogging passage instead of the pest passage.

Lexical-only: the irrigation chunk wins coverage on the shared word 'paddy';
the plant-protection intent must out-rank it.
"""
import asyncio

from services.knowledge.extractive_answer import _query_intents, extract_spoken_answer


class _Chunk:
    def __init__(self, content: str, meta: dict):
        self.content = content
        self.meta_json = meta


def _paddy_chunks():
    irr = _Chunk(
        "Irrigation & Water Management — Typical Field Steps\n"
        "- Irrigate at critical stages first; avoid waterlogging — paddy is the exception, most pulses/oilseeds/vegetables rot in standing water.",
        {"section": "Irrigation & Water Management", "sublabel": "Typical Field Steps", "chunk_kind": "content"},
    )
    prot = _Chunk(
        "Plant Protection — Pest & Disease Management\n"
        "- Scout the paddy field weekly and control pests with neem and bio-pesticides first; use chemicals only when the pest crosses the economic threshold.",
        {"section": "Plant Protection — Pest & Disease Management", "sublabel": "Typical Field Steps", "chunk_kind": "content"},
    )
    return [(irr, 1.0), (prot, 0.95)]


def test_protection_intent_fires_on_control():
    assert "protection" in _query_intents("How do I control best in my paddy field?")


def test_control_question_prefers_pest_sentence_over_irrigation():
    ans = asyncio.run(extract_spoken_answer("How do I control best in my paddy field?", _paddy_chunks()))
    assert ans.text, ans
    assert "neem" in ans.text.lower() or "pest" in ans.text.lower(), ans.text
    assert "waterlog" not in ans.text.lower(), ans.text


def test_water_question_still_prefers_irrigation():
    irr = _Chunk(
        "Irrigation & Water Management — Typical Field Steps\n"
        "- Irrigate paddy at critical stages; avoid waterlogging, most pulses rot in standing water.",
        {"section": "Irrigation & Water Management", "sublabel": "Typical Field Steps", "chunk_kind": "content"},
    )
    prot = _Chunk(
        "Plant Protection — Pest & Disease Management\n"
        "- Scout the paddy field weekly; use neem first, chemicals only when the pest crosses the threshold.",
        {"section": "Plant Protection — Pest & Disease Management", "sublabel": "Typical Field Steps", "chunk_kind": "content"},
    )
    ans = asyncio.run(extract_spoken_answer("When should I irrigate my paddy field?", [(irr, 1.0), (prot, 0.95)]))
    assert ans.text and "irrigat" in ans.text.lower(), ans.text
    assert "neem" not in ans.text.lower(), ans.text
