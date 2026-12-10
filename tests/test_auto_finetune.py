"""Auto fine-tuning after ingest: distilled per guide section, failures tolerated."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from services.knowledge.auto_finetune import finetune_document_from_pages, finetune_enabled


def _section(title: str, words: int = 40):
    return SimpleNamespace(
        section_title=title,
        overview=[" ".join(["word"] * words)],
        eligibility=[],
        documents=[],
        steps=[],
    )


def test_finetune_distills_each_guide_section_per_tenant():
    async def run():
        results = [
            {"doc_id": "d1", "title": "t", "category": "farming", "qa_count": 2, "status": "trained_and_persisted"},
            {"doc_id": "d2", "title": "t", "category": "farming", "qa_count": 3, "status": "trained_and_persisted"},
        ]
        trainer = MagicMock()
        trainer.model_name = "gemma2:2b"
        trainer.train_and_update_chunk = AsyncMock(side_effect=results)
        with patch("services.knowledge.auto_finetune.finetune_enabled", return_value=True), patch(
            "services.knowledge.auto_finetune.max_sections", return_value=5
        ), patch("services.knowledge.gemma_knowledge_trainer.GemmaKnowledgeTrainer", return_value=trainer):
            out = await finetune_document_from_pages(
                job_id="job-1",
                tenant_id="tenant-X",
                title="Guide",
                source_name="guide.pdf",
                pages=[],
                parsed_sections=[_section("Kharif Season"), _section("PM-KISAN")],
            )
        assert out["status"] == "trained"
        assert out["trained_sections"] == 2
        assert out["qa_pairs"] == 5
        assert trainer.train_and_update_chunk.await_count == 2
        for call in trainer.train_and_update_chunk.await_args_list:
            assert call.kwargs["tenant_id"] == "tenant-X"
            assert "Kharif" in call.kwargs["section_text"] or "PM-KISAN" in call.kwargs["section_text"]

    asyncio.run(run())


def test_finetune_caps_sections_and_tolerates_failures():
    async def run():
        trainer = MagicMock()
        trainer.model_name = "gemma2:2b"
        trainer.train_and_update_chunk = AsyncMock(
            side_effect=[
                RuntimeError("tunnel down"),
                {"doc_id": "d", "title": "t", "category": "c", "qa_count": 1, "status": "trained_and_persisted"},
            ]
        )
        with patch("services.knowledge.auto_finetune.finetune_enabled", return_value=True), patch(
            "services.knowledge.auto_finetune.max_sections", return_value=2
        ), patch("services.knowledge.gemma_knowledge_trainer.GemmaKnowledgeTrainer", return_value=trainer):
            out = await finetune_document_from_pages(
                job_id="job-1",
                tenant_id="tenant-X",
                title="Guide",
                source_name="guide.pdf",
                pages=[],
                parsed_sections=[_section("A"), _section("B"), _section("C")],
            )
        assert out["trained_sections"] == 1  # one failed, one trained, third capped out
        assert trainer.train_and_update_chunk.await_count == 2

    asyncio.run(run())


def test_finetune_disabled_by_env(monkeypatch):
    monkeypatch.delenv("IVR_AUTO_FINETUNE_ON_INGEST", raising=False)
    assert finetune_enabled() is True  # default on
    monkeypatch.setenv("IVR_AUTO_FINETUNE_ON_INGEST", "false")
    assert finetune_enabled() is False
