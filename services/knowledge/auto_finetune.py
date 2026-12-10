"""Auto fine-tuning (Gemma distillation) triggered after guide ingest.

"Fine-tuning" here is the active, guide-grounded form the platform already
ships: ``GemmaKnowledgeTrainer`` distills each guide section into a dense,
category-registered, embedded knowledge chunk (Q&As, eligibility facts,
documents) that retrieval serves immediately. Weights are not retrained;
the model copy already lives on the live Gemma tunnel, so the guide becomes
queryable the moment ingest finishes.

Runs with the tenant's own guide ("according to guide"): every section of
the ingested document becomes training input, scoped to the job's tenant.

Safety: failures never fail the ingest — they are recorded in the job
metadata and logged.
"""
from __future__ import annotations

import json
import os
from typing import Any, List, Optional

from platform_core.observability.logging import logger


def finetune_enabled() -> bool:
    return os.getenv("IVR_AUTO_FINETUNE_ON_INGEST", "true").strip().lower() in (
        "1", "true", "yes",
    )


def max_sections() -> int:
    try:
        return max(1, int(os.getenv("IVR_AUTO_FINETUNE_MAX_SECTIONS", "10")))
    except ValueError:
        return 10


async def finetune_document_from_pages(
    *,
    job_id: str,
    tenant_id: str,
    title: str,
    source_name: str,
    pages: List[Any],
    parsed_sections: List[Any],
) -> dict:
    """Distill guide sections into trained chunks. Returns a small status dict."""
    from services.knowledge.gemma_knowledge_trainer import GemmaKnowledgeTrainer

    trainer = GemmaKnowledgeTrainer()
    cap = max_sections()

    results: List[dict] = []
    for section in (parsed_sections or [])[:cap]:
        body_parts = [
            section.section_title,
            *section.overview,
            *section.eligibility,
            *section.documents,
            *section.steps,
        ]
        section_text = "\n".join(str(p).strip() for p in body_parts if str(p).strip())[:2500]
        if len(section_text) < 80:
            continue
        try:
            res = await trainer.train_and_update_chunk(
                tenant_id=tenant_id,
                section_text=section_text,
                title=title or section.section_title,
                source_name=source_name,
            )
            results.append(res)
            logger.info(
                f"[AutoFinetune] job={job_id} section='{section.section_title[:60]}' "
                f"category={res.get('category')} qa={res.get('qa_count')}"
            )
        except Exception as exc:  # noqa: BLE001
            # One bad section must not sink the rest of the guide.
            logger.warning(f"[AutoFinetune] job={job_id} section failed: {exc}")

    return {
        "status": "trained" if results else "no_sections",
        "trained_sections": len(results),
        "qa_pairs": sum(int(r.get("qa_count") or 0) for r in results),
        "categories": sorted({str(r.get("category")) for r in results}),
        "model": trainer.model_name,
    }


async def run_auto_finetune_for_job(job_id: str) -> None:
    """Background entry point: reload the job snapshot and finetune its guide.

    Called as a fire-and-forget task by the ingestion worker after the job is
    marked ``draft``, so IVR latency is never affected. Meta is updated with
    the outcome either way.
    """
    from sqlalchemy import select

    from storage.database import async_session
    from storage.models.knowledge import KnowledgeIngestionJob

    if not finetune_enabled():
        return
    try:
        async with async_session() as session:
            res = await session.execute(
                select(KnowledgeIngestionJob).where(KnowledgeIngestionJob.id == job_id)
            )
            job = res.scalar_one_or_none()
            if job is None or job.status == "failed":
                return
            job_id_s = job.id
            tenant_id = job.tenant_id
            filename = job.filename or ""
            meta = json.loads(job.metadata_json or "{}")
            storage_path = meta.get("storage_path")
            title = meta.get("source_name") or filename

        from pathlib import Path

        from services.knowledge.document_intelligence import ExtractedPage, run_document_intelligence
        from services.knowledge.section_summary import parse_sections

        if not storage_path or not Path(storage_path).exists():
            raise FileNotFoundError(f"guide bytes not found at {storage_path}")
        raw_bytes = Path(storage_path).read_bytes()
        intel = run_document_intelligence(filename, raw_bytes, explicit_service_code=meta.get("service_code"))
        pages = [
            ExtractedPage(
                page_number=p["page_number"],
                text=p["text"],
                section=p.get("section", "General"),
                tables=p.get("tables", []),
                ocr_required=p.get("ocr_required", False),
                ocr_applied=p.get("ocr_applied", False),
                ocr_error=p.get("ocr_error"),
            )
            for p in intel["pages"]
        ]
        parsed = parse_sections(pages)

        outcome = await finetune_document_from_pages(
            job_id=job_id_s,
            tenant_id=tenant_id,
            title=title,
            source_name=filename,
            pages=pages,
            parsed_sections=parsed,
        )
        # Also retrain & hot-reload our own local SLM Mini IVR model from the updated DB
        try:
            from services.knowledge.slm_mini_ivr_model import train_slm_mini_model_from_db

            slm_status = await train_slm_mini_model_from_db(tenant_id=tenant_id, use_ollama=True)
            outcome["slm_mini_ivr"] = {
                "qa_pairs": slm_status.get("qa_pairs_count", 0),
                "topics": slm_status.get("topics_count", 0),
                "ollama_sections": slm_status.get("ollama_distilled_sections", 0),
            }
        except Exception as slm_exc:  # noqa: BLE001
            logger.warning(f"[AutoFinetune] SLM mini-model retrain notice for job={job_id}: {slm_exc}")
        # Prime the stable full-guide Gemma prompt prefix so live calls are fast.
        try:
            from services.conversation.response_generator import _prime_full_guide_gemma_cache

            await _prime_full_guide_gemma_cache(tenant_id)
        except Exception as prime_exc:  # noqa: BLE001
            logger.debug(f"[AutoFinetune] Full-guide Gemma prime skipped for job={job_id}: {prime_exc}")
        meta["finetune"] = outcome
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"[AutoFinetune] job={job_id} failed (ingest unaffected): {exc}")
        try:
            async with async_session() as session:
                res = await session.execute(
                    select(KnowledgeIngestionJob).where(KnowledgeIngestionJob.id == job_id)
                )
                job = res.scalar_one_or_none()
                if job is not None:
                    meta = json.loads(job.metadata_json or "{}")
                    meta["finetune"] = {"status": "failed", "error": str(exc)[:500]}
                    job.metadata_json = json.dumps(meta)
                    await session.commit()
        except Exception:
            pass
        return

    try:
        async with async_session() as session:
            res = await session.execute(
                select(KnowledgeIngestionJob).where(KnowledgeIngestionJob.id == job_id)
            )
            job = res.scalar_one_or_none()
            if job is not None:
                job.metadata_json = json.dumps(meta)
                await session.commit()
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"[AutoFinetune] meta write failed job={job_id}: {exc}")
    logger.info(f"[AutoFinetune] job={job_id} done: {outcome}")


def schedule_auto_finetune_and_slm_train(
    *,
    tenant_id: str,
    job_id: Optional[str] = None,
) -> None:
    """Fire-and-forget post-ingest hook: runs Ollama distillation + retrains local SLM Mini IVR model."""
    if not finetune_enabled():
        return
    try:
        import asyncio

        loop = asyncio.get_running_loop()
        if job_id:
            loop.create_task(run_auto_finetune_for_job(job_id))
        else:
            from services.knowledge.slm_mini_ivr_model import train_slm_mini_model_from_db
            from services.conversation.response_generator import _prime_full_guide_gemma_cache

            async def _train_and_prime() -> None:
                await train_slm_mini_model_from_db(tenant_id=tenant_id, use_ollama=True)
                try:
                    await _prime_full_guide_gemma_cache(tenant_id)
                except Exception as prime_exc:  # noqa: BLE001
                    logger.debug(f"[AutoFinetune] Full-guide Gemma prime skipped: {prime_exc}")

            loop.create_task(_train_and_prime())
    except RuntimeError:
        pass
