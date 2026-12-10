"""Guide readyness gate: score parsing + threshold decisions."""
from __future__ import annotations

import pytest

from services.knowledge.guide_quality import (
    _parse_score,
    section_score_to_be_gemma_assist,
    threshold,
)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ('{"score": 8.5, "issues": []}', 8.5),
        ('```json\n{"score": 6, "issues": ["missing dates"]}\n```', 6.0),
        ('Here is the score: {"score": 9, "issues": []} done', 9.0),
        ('{"score": 5.5}\nSummary incomplete.', 5.5),
        ("score: 7", 7.0),
        ("no verdict here", None),
        ("", None),
    ],
)
def test_parse_score(raw, expected):
    assert _parse_score(raw) == expected


def test_threshold_default():
    assert threshold() == 7.0


def test_section_assist_gate(tmp_path, monkeypatch):
    import services.knowledge.guide_quality as gq

    monkeypatch.setattr(gq, "STATE_FILE", tmp_path / "gq.json")
    gq.reset_cache()
    monkeypatch.setenv("IVR_GUIDE_QUALITY_GATE", "true")

    # No state file: fail-open, current behavior (Gemma polishes if available).
    assert section_score_to_be_gemma_assist("Crop Basics") is None

    # Save: one section above threshold, one below.
    gq._save_state({"Crop Basics": {"score": 8.5, "issues": []}, "Water Care": {"score": 5.0, "issues": []}})
    monkeypatch.setenv("IVR_RAG_GEMMA_THRESHOLD", "7.0")
    assert section_score_to_be_gemma_assist("Crop Basics") is False  # RAG answers alone
    assert section_score_to_be_gemma_assist("Water Care") is True  # Gemma assists
    assert section_score_to_be_gemma_assist("Unknown Section") is None

    # Gate disabled: never defer (None == no deferral needed here too).
    monkeypatch.setenv("IVR_GUIDE_QUALITY_GATE", "false")
    assert section_score_to_be_gemma_assist("Water Care") is not True


def test_score_saved_roundtrip(tmp_path, monkeypatch):
    import services.knowledge.guide_quality as gq

    monkeypatch.setattr(gq, "STATE_FILE", tmp_path / "gq.json")
    gq.reset_cache()
    data = {"Crop Basics": {"score": 9.0, "issues": []}}
    gq._save_state(data)
    loaded = gq._load_state()
    assert loaded == data


def test_build_section_context():
    from services.conversation.response_generator import BuildSectionContext

    class FakeChunk:
        def __init__(self, content, section):
            self.content = content
            self.meta_json = '{"section_title": "%s"}' % section

    class FakeRetrieved:
        chunks = [
            FakeChunk("Drainage advice.", "Water Care"),
            FakeChunk("Sowing advice.", "Crop Basics"),
            FakeChunk("More water advice.", "Water Care"),
        ]

    ctx = BuildSectionContext(FakeRetrieved(), "Water Care")
    assert "Drainage advice." in ctx and "More water advice." in ctx
    assert "Sowing advice." not in ctx
