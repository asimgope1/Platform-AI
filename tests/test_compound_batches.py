"""Long lists in one breath: every question must be answered, not dropped."""
import asyncio
from unittest.mock import AsyncMock, MagicMock

from services.conversation.response_generator import _answer_compound, split_subquestions


def test_split_detects_all_ten_questions():
    raw = (
        "When does Kharif start in Odisha? What are the Rabi crops? "
        "When does summer start? Can I grow paddy after paddy? "
        "Where do I get my soil tested? What is a Soil Health Card? "
        "How much fertiliser do I need? When should I irrigate paddy? "
        "What is IPM? How much does PM-KISAN give?"
    )
    parts = split_subquestions(raw)
    assert len(parts) == 10, parts


def _retrieved():
    return MagicMock(
        scored_chunks=[],
        chunk_texts=[],
        evaluation=MagicMock(tier=MagicMock(value="none"), top_score=0.0),
        cache_hit=False,
    )


def test_compound_answers_all_ten_questions():
    async def run():
        generator = MagicMock()
        generator.retrieval_service.embedding_provider_id = "semantic-default"
        generator.retrieval_service.search = AsyncMock(return_value=_retrieved())

        from services.knowledge import extractive_answer as ea

        async def fake_extract(question, scored, **kwargs):
            return MagicMock(text=f"Answer to {question.strip()}", confidence=0.9, coverage=0.9)

        with MagicMock():
            pass

        import services.conversation.response_generator as rg

        orig_extract = rg.extract_spoken_answer
        rg.extract_spoken_answer = fake_extract
        try:
            subs = split_subquestions(
                "When does Kharif start? What are the Rabi crops? When does summer start? "
                "Can I grow paddy after paddy? Where do I get my soil tested? What is a Soil Health Card? "
                "How much fertiliser do I need? When should I irrigate paddy? What is IPM? "
                "How much does PM-KISAN give?"
            )
            assert len(subs) == 10
            answers = await _answer_compound(
                generator, subs,
                tenant_id="t", service_category=None, session_factory=None,
                language="en", orchestrator=None, call_uuid="x",
            )
            assert answers, "compound returned no answers"
            text = answers[0]
            assert "That was a long list of questions" in text
            # All ten answers are present — none silently dropped.
            for s in subs:
                assert f"Answer to {s}" in text, f"missing answer for: {s}"
        finally:
            rg.extract_spoken_answer = orig_extract

    asyncio.run(run())
