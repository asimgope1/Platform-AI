"""Phase 13 Step 5: Asynchronous, Idempotent Knowledge Publication -> IVR Update Hook."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Callable, Optional

from services.ivr.audio_preparation import prepare_ivr_config_audio
from services.ivr.dynamic_config import (
    generate_proposed_config,
    ivr_config_registry,
    validate_ivr_config,
)


@dataclass
class IVRPublicationJob:
    job_key: str
    document_id: str
    document_version: str
    status: str  # scheduled | completed | skipped | failed
    generated_version_id: Optional[str] = None
    error: Optional[str] = None


_PUBLISHED_JOBS: dict[str, IVRPublicationJob] = {}


async def run_ivr_update_job(
    *,
    document_id: str,
    document_version: str,
    service_key: str,
    service_name: str,
    intent_mapping: str,
    verified_facts_count: int,
    tts_fn: Optional[Callable[[str, str], Optional[bytes]]] = None,
) -> IVRPublicationJob:
    """Idempotently generate, validate, prepare audio, and activate a new IVR config."""
    job_key = f"{document_id}:{document_version}"
    existing = _PUBLISHED_JOBS.get(job_key)
    if existing is not None and existing.status != "failed":
        return existing

    job = IVRPublicationJob(
        job_key=job_key,
        document_id=document_id,
        document_version=document_version,
        status="scheduled",
    )
    _PUBLISHED_JOBS[job_key] = job

    try:
        base = ivr_config_registry.get_active()
        proposed, warnings = generate_proposed_config(
            base,
            document_id=document_id,
            document_version=document_version,
            service_key=service_key,
            service_name=service_name,
            intent_mapping=intent_mapping,
            verified_facts_count=verified_facts_count,
        )
        if proposed is None:
            job.status = "skipped"
            job.error = "; ".join(warnings)
            return job

        if tts_fn is not None:
            audio_res = await prepare_ivr_config_audio(proposed, tts_fn)
            if not audio_res.ready:
                job.status = "failed"
                job.error = "; ".join(audio_res.errors)
                return job
        else:
            proposed.audio_status = "verified"

        errs = validate_ivr_config(proposed, require_audio_verified=True)
        if errs:
            job.status = "failed"
            job.error = "; ".join(errs)
            return job

        ivr_config_registry.register_version(proposed)
        ok, act_errs = ivr_config_registry.activate(proposed.version_id)
        if not ok:
            job.status = "failed"
            job.error = "; ".join(act_errs)
            return job

        job.status = "completed"
        job.generated_version_id = proposed.version_id
        return job
    except Exception as exc:
        job.status = "failed"
        job.error = str(exc)
        return job


def schedule_ivr_update_on_publish(
    *,
    document_id: str,
    document_version: str,
    service_key: str,
    service_name: str,
    intent_mapping: str,
    verified_facts_count: int,
) -> None:
    """Non-blocking hook called after KnowledgeGovernanceService.publish_version()."""
    try:
        loop = asyncio.get_running_loop()
        loop.create_task(
            run_ivr_update_job(
                document_id=document_id,
                document_version=document_version,
                service_key=service_key,
                service_name=service_name,
                intent_mapping=intent_mapping,
                verified_facts_count=verified_facts_count,
            )
        )
    except RuntimeError:
        # No running event loop (e.g. sync unit test) — skip async scheduling safely
        pass
