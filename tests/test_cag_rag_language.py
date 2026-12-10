"""CAG + RAG language fidelity helpers."""
from __future__ import annotations

import asyncio

from services.conversation.answer_cache import CACHEABLE_SOURCES
from services.conversation.multilang_ivr import (
    curated_i18n_for_query,
    reply_matches_language,
)
from services.conversation.response_generator import _force_reply_language


def test_reply_matches_language_scripts():
    assert reply_matches_language("जी — सुभद्रा योजना है।", language="hi")
    assert not reply_matches_language("Subhadra is an Odisha scheme.", language="hi")
    assert reply_matches_language("ସୁଭଦ୍ରା ଯୋଜନା।", language="or")
    assert reply_matches_language("Hello there.", language="en")


def test_curated_i18n_subhadra_hindi():
    hi = curated_i18n_for_query("सुभद्रा योजना के बारे में बताइए", language="hi")
    assert hi and reply_matches_language(hi, language="hi")
    assert "सुभद्रा" in hi


def test_cag_rag_hybrid_is_cacheable():
    assert "cag_rag_hybrid" in CACHEABLE_SOURCES


def test_force_reply_language_uses_curated_hindi():
    out = asyncio.run(
        _force_reply_language(
            "Eligible women of Odisha aged 18 to 60 may apply.",
            query="सुभद्रा योजना के बारे में बताइए",
            language="hi",
            evidence="Subhadra scheme eligibility",
            orchestrator=None,
        )
    )
    assert reply_matches_language(out, language="hi")
    assert "सुभद्रा" in out
