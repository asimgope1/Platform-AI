"""Background worker loop for autonomous knowledge ingestion jobs (Phases 2-4)."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Optional

from sqlalchemy import select, update

from platform_core.observability.logging import logger
from services.knowledge.document_intelligence import (
    ExtractedPage,
    run_document_intelligence,
)
from services.knowledge.section_summary import (
    build_spoken_summary,
    parse_sections,
    refine_spoken_summary_with_gemma,
)
from services.knowledge.semantic_chunker import (
    build_chunk_meta,
    chunk_extracted_pages,
    embed_semantic_chunks,
)
from services.knowledge.universal_knowledge import (
    extract_universal_facts,
    generate_universal_questions,
)
from storage.database import async_session
from storage.models.document import Document, DocumentChunk
from storage.models.knowledge import (
    GeneratedKnowledgeQuestion,
    KnowledgeIngestionJob,
    StructuredKnowledgeFact,
)

_worker_task: Optional[asyncio.Task] = None
_embedder_model = None


def _get_embedder():
    global _embedder_model
    if _embedder_model is None:
        from providers.embeddings.sentence_transformers import SentenceTransformersEmbeddingAdapter

        model_key = "intfloat/multilingual-e5-base"
        with SentenceTransformersEmbeddingAdapter._GLOBAL_LOCK:
            shared = SentenceTransformersEmbeddingAdapter._GLOBAL_MODELS.get(model_key)
            if shared is None:
                from sentence_transformers import SentenceTransformer

                try:
                    shared = SentenceTransformer(model_key, device="cpu", local_files_only=True)
                except Exception:
                    shared = SentenceTransformer(model_key, device="cpu")
                SentenceTransformersEmbeddingAdapter._GLOBAL_MODELS[model_key] = shared
            _embedder_model = shared
    return _embedder_model


def _embed_passages(passages: list[str]) -> list[list[float]]:
    model = _get_embedder()
    vectors = model.encode(passages, normalize_embeddings=True, show_progress_bar=False)
    return [v.tolist() for v in vectors]


async def process_single_job(job_id: str) -> None:
    """Process one queued KnowledgeIngestionJob through Phases 2-4 into draft status."""
    async with async_session() as session:
        res = await session.execute(
            select(KnowledgeIngestionJob).where(KnowledgeIngestionJob.id == job_id)
        )
        job = res.scalar_one_or_none()
        if job is None or job.status != "queued":
            return

        job.status = "processing"
        await session.commit()

        try:
            meta = json.loads(job.metadata_json or "{}")
            storage_path = meta.get("storage_path")
            if not storage_path or not Path(storage_path).exists():
                raise FileNotFoundError(f"Uploaded file not found at {storage_path}")

            raw_bytes = Path(storage_path).read_bytes()
            intel = run_document_intelligence(
                job.filename,
                raw_bytes,
                explicit_service_code=meta.get("service_code"),
            )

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

            classification = intel["classification"]
            subject_code = (
                classification.get("service_code")
                or meta.get("service_code")
                or "GENERAL"
            )
            category = classification.get("category") or "general"

            # Phase 3: Autonomous universal fact extraction & question generation
            universal_facts = extract_universal_facts(
                tenant_id=job.tenant_id,
                subject_code=subject_code,
                filename=job.filename,
                pages=pages,
                category=category,
            )
            generated_questions = generate_universal_questions(
                universal_facts,
                meta.get("source_name") or job.filename,
            )

            doc = Document(
                tenant_id=job.tenant_id,
                title=meta.get("source_name") or job.filename,
                source_type="upload",
                total_chunks=0,
            )
            session.add(doc)
            await session.flush()

            # Persist Phase 3 structured facts & generated questions with deduplication
            fact_id_map: dict[str, str] = {}
            persisted_facts = 0
            persisted_questions = 0
            for fact in universal_facts:
                f_page = getattr(fact, "source_page", getattr(fact, "page_number", 1))
                f_text = getattr(fact, "extracted_value", getattr(fact, "fact_text", getattr(fact, "fact_value", ""))) or ""
                f_ev = getattr(fact, "original_evidence", getattr(fact, "source_evidence", f_text)) or f_text
                f_hash = hashlib.sha256(
                    f"{doc.id}:{fact.fact_type}:{f_page}:{f_text}".encode("utf-8")
                ).hexdigest()
                existing_f = await session.execute(
                    select(StructuredKnowledgeFact).where(
                        StructuredKnowledgeFact.document_id == doc.id,
                        StructuredKnowledgeFact.fact_hash == f_hash,
                    )
                )
                f_row = existing_f.scalar_one_or_none()
                if f_row is None:
                    f_row = StructuredKnowledgeFact(
                        document_id=doc.id,
                        source_version="1.0",
                        fact_category=fact.category,
                        fact_type=fact.fact_type,
                        subject=getattr(fact, "subject_name", getattr(fact, "subject_code", subject_code)) or subject_code,
                        attributes_json=json.dumps(getattr(fact, "attributes", {}) or {}),
                        fact_text=f_text,
                        language=getattr(fact, "language", classification.get("language", "en")) or "en",
                        source_page=f_page,
                        source_section=getattr(fact, "source_section", getattr(fact, "section", "General")) or "General",
                        source_evidence=f_ev,
                        confidence=float(getattr(fact, "extraction_confidence", getattr(fact, "confidence", 0.75))),
                        verification_status=getattr(fact, "verification_status", "unverified") or "unverified",
                        fact_hash=f_hash,
                    )
                    session.add(f_row)
                    await session.flush()
                    persisted_facts += 1
                fact_id_map[fact.fact_id] = f_row.id

            fallback_fact_id = next(iter(fact_id_map.values()), None)
            for q in generated_questions:
                q_fact_ref = getattr(q, "fact_id", getattr(q, "source_fact_id", None))
                db_fact_id = fact_id_map.get(q_fact_ref) or fallback_fact_id
                if not db_fact_id:
                    continue
                q_hash = hashlib.sha256(
                    f"{doc.id}:{db_fact_id}:{q.language}:{q.question_text}".encode("utf-8")
                ).hexdigest()
                existing_q = await session.execute(
                    select(GeneratedKnowledgeQuestion).where(
                        GeneratedKnowledgeQuestion.document_id == doc.id,
                        GeneratedKnowledgeQuestion.question_hash == q_hash,
                    )
                )
                if existing_q.scalar_one_or_none() is None:
                    session.add(
                        GeneratedKnowledgeQuestion(
                            document_id=doc.id,
                            fact_id=db_fact_id,
                            question_text=q.question_text,
                            language=getattr(q, "language", "en") or "en",
                            question_type=getattr(q, "question_type", getattr(q, "intent_type", "what")) or "what",
                            source_page=getattr(q, "source_page", getattr(q, "page_number", 1)),
                            confidence=float(getattr(q, "confidence", 0.75)),
                            question_hash=q_hash,
                        )
                    )
                    persisted_questions += 1

            chunk_res = chunk_extracted_pages(
                tenant_id=job.tenant_id,
                document_id=doc.id,
                filename=job.filename,
                pages=pages,
                category=classification.get("category") or "general",
                subcategory=classification.get("service_code") or meta.get("service_code"),
            )
            chunks = chunk_res.chunks
            doc.total_chunks = len(chunks)

            if chunks:
                embed_semantic_chunks(chunks, embed_fn=_embed_passages, expected_dim=768)

            parsed_sections = parse_sections(pages)
            section_summaries: dict[str, Optional[str]] = {}
            for s in parsed_sections:
                raw_sm = build_spoken_summary(s)
                if raw_sm:
                    section_summaries[s.section_title.lower()] = await refine_spoken_summary_with_gemma(
                        s.section_title, raw_sm
                    )
                else:
                    section_summaries[s.section_title.lower()] = None
            for idx, chunk in enumerate(chunks):
                sec_name = getattr(chunk, "section", "General") or "General"
                spoken_sum = section_summaries.get(sec_name.lower())
                chunk_meta = {
                    "status": "draft",
                    "job_id": job.id,
                    "chunk_type": "section_summary" if spoken_sum else "content",
                    "section_title": sec_name,
                    "spoken_summary": spoken_sum,
                    "summary_version": "1.0" if spoken_sum else None,
                    "page_number": getattr(chunk, "page_number", 1),
                    "section": sec_name,
                    "category": getattr(chunk, "category", "general"),
                    "subcategory": getattr(chunk, "subcategory", None),
                }
                session.add(
                    DocumentChunk(
                        document_id=doc.id,
                        tenant_id=job.tenant_id,
                        chunk_index=idx,
                        content=chunk.content,
                        embedding_768=chunk.embedding,
                        meta_json=json.dumps(chunk_meta),
                    )
                )

            job.document_id = doc.id
            job.total_chunks = len(chunks)
            job.embedded_chunks = sum(1 for c in chunks if c.embedding is not None)
            job.status = "draft"
            job.error_message = None
            meta["structured_facts_count"] = persisted_facts
            meta["generated_questions_count"] = persisted_questions
            meta["stage"] = "draft"
            meta["progress_pct"] = 100
            job.metadata_json = json.dumps(meta)
            await session.commit()
            try:
                from services.ivr.dynamic_config import auto_publish_ivr_from_document

                sec_titles = [
                    getattr(c, "section", "General") or "General"
                    for c in chunks
                ]
                await auto_publish_ivr_from_document(
                    session=session,
                    document_id=str(doc.id),
                    title=doc.title or job.filename,
                    section_titles=sec_titles,
                )
            except Exception as ivr_exc:
                logger.warning(f"[IngestionWorker] Auto-IVR update skipped for {doc.id}: {ivr_exc}")
            from services.knowledge.guide_events import schedule_guide_changed

            schedule_guide_changed(job.tenant_id)
            try:
                from services.knowledge.auto_finetune import schedule_auto_finetune_and_slm_train

                schedule_auto_finetune_and_slm_train(tenant_id=job.tenant_id, job_id=job.id)
                logger.info(f"[IngestionWorker] Scheduled automatic fine-tuning + SLM mini-model training for job {job.id}")
            except Exception as ft_exc:
                logger.warning(f"[IngestionWorker] Auto-finetune schedule skipped for {job.id}: {ft_exc}")
            logger.info(
                f"[IngestionWorker] Job {job.id} ({job.filename}) processed -> "
                f"status=draft, chunks={job.total_chunks}, embedded={job.embedded_chunks}"
            )
        except Exception as exc:
            await session.rollback()
            async with async_session() as err_session:
                err_res = await err_session.execute(
                    select(KnowledgeIngestionJob).where(KnowledgeIngestionJob.id == job_id)
                )
                err_job = err_res.scalar_one_or_none()
                if err_job is not None:
                    err_job.status = "failed"
                    err_job.error_message = str(exc)[:1000]
                    await err_session.commit()
            logger.error(f"[IngestionWorker] Job {job_id} failed: {exc}")


async def _worker_loop(poll_interval: float = 3.0) -> None:
    logger.info("[IngestionWorker] Background ingestion worker loop started.")
    # Recover any jobs left in 'processing' from an interrupted restart
    try:
        async with async_session() as rec_session:
            await rec_session.execute(
                update(KnowledgeIngestionJob)
                .where(KnowledgeIngestionJob.status == "processing")
                .values(status="queued")
            )
            await rec_session.commit()
    except Exception as rec_err:
        logger.warning(f"[IngestionWorker] Startup recovery check failed: {rec_err}")

    while True:
        try:
            async with async_session() as session:
                res = await session.execute(
                    select(KnowledgeIngestionJob.id)
                    .where(KnowledgeIngestionJob.status == "queued")
                    .order_by(KnowledgeIngestionJob.created_at.asc())
                    .limit(5)
                )
                queued_ids = [row[0] for row in res.fetchall()]

            for job_id in queued_ids:
                await process_single_job(job_id)
        except asyncio.CancelledError:
            task = asyncio.current_task()
            if task is None or task.cancelling() > 0:
                logger.info("[IngestionWorker] Background ingestion worker loop stopped.")
                break
            logger.warning("[IngestionWorker] Unexpected CancelledError while running; continuing loop.")
            await asyncio.sleep(1.0)
        except Exception as exc:
            logger.warning(f"[IngestionWorker] Poll error: {exc}")

        await asyncio.sleep(poll_interval)


def start_ingestion_worker() -> None:
    global _worker_task
    if _worker_task is None or _worker_task.done():
        _worker_task = asyncio.create_task(_worker_loop())


def stop_ingestion_worker() -> None:
    global _worker_task
    if _worker_task is not None and not _worker_task.done():
        _worker_task.cancel()
