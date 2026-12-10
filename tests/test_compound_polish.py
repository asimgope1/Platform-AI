"""Compound polish must never invent facts (call f612de2a regression).

The old polish capped output at 60 tokens over a 500-char context and its 0.6
token-overlap check let "Kharief starts in November for western districts"
through. The dedicated polish must reject that and keep the verified draft.
"""
import asyncio
from unittest.mock import AsyncMock, MagicMock

from services.conversation.response_generator import (
    _enrichment_is_faithful,
    _introduces_new_facts,
    _polish_compound_with_gemma,
)

DRAFT = (
    "The Kharif season runs from June to October. Rabi crops include mustard and wheat. "
    "Summer season runs from March to June. Grow paddy in Kharif and pulses in Rabi."
)


def test_introduces_new_facts_catches_hallucinated_month_and_district():
    bad = "Kharif season starts in Odisha's western districts in November."
    assert _introduces_new_facts(bad, DRAFT)
    assert not _introduces_new_facts(
        "The Kharif season runs from June to October. Rabi crops include mustard and wheat.", DRAFT
    )


def test_faithful_check_rejects_hallucinated_rewrite():
    bad = (
        "Kharif season starts in Odisha's western districts in November. "
        "Rabi crops include pulses, mustard, and wheat."
    )
    assert not _enrichment_is_faithful(bad, DRAFT, DRAFT)
    assert _enrichment_is_faithful(
        "Kharif runs June to October. Rabi crops are mustard and wheat.", DRAFT, DRAFT
    )


def test_polish_replaces_hallucination_with_verbatim_draft():
    async def run():
        orchestrator = MagicMock()
        orchestrator.execute = AsyncMock(
            return_value=type(
                "R", (), {"choices": [{"message": {"content": (
                    "Kharif season starts in Odisha's western districts in November. "
                    "Rabi crops include pulses, mustard, and wheat. "
                    "Summer season is in March. Grow paddy then."
                )}}]}
            )()
        )
        out = await _polish_compound_with_gemma(
            DRAFT, ["kharif?", "rabi?"], language="en", orchestrator=orchestrator,
        )
        assert out == DRAFT  # hallucinated polish discarded, verified draft kept

    asyncio.run(run())


def test_polish_keeps_faithful_paraphrase():
    async def run():
        orchestrator = MagicMock()
        orchestrator.execute = AsyncMock(
            return_value=type(
                "R", (), {"choices": [{"message": {"content": (
                    "Kharif runs from June to October. Rabi crops include mustard and wheat. "
                    "Summer runs from March to June. Paddy suits Kharif and pulses suit Rabi."
                )}}]}
            )()
        )
        out = await _polish_compound_with_gemma(
            DRAFT, ["kharif?", "rabi?"], language="en", orchestrator=orchestrator,
        )
        assert "June to October" in out and "western" not in out.lower()

    asyncio.run(run())
