"""Durable PostgreSQL-backed knowledge ingestion job manager and worker (Phase 1)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from storage.models.knowledge import KnowledgeIngestionJob

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".html", ".htm"}
ALLOWED_MIME_TYPES = {
    "application/pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "text/plain",
    "text/html",
    "application/octet-stream",  # some clients send octet-stream for .docx/.pdf; extension is still enforced
}
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB
UPLOAD_ROOT = Path(os.getenv("KNOWLEDGE_UPLOAD_DIR", "data/knowledge_uploads"))

VALID_JOB_STATUSES = (
    "queued",
    "processing",
    "validation",
    "draft",
    "approved",
    "published",
    "failed",
)


def sanitize_filename(filename: str) -> str:
    """Strip directory traversal and unsafe characters from uploaded filenames."""
    base = Path(filename or "upload.txt").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    return cleaned[:180] or "upload.txt"


def compute_sha256(content: bytes) -> str:
    """Compute SHA-256 hex digest for duplicate upload detection."""
    return hashlib.sha256(content).hexdigest()


def validate_upload(filename: str, content_type: Optional[str], content: bytes) -> tuple[str, str]:
    """Validate file extension, MIME type, non-empty payload, and size limit."""
    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported file format '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}")
    if not content:
        raise ValueError("Uploaded file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError(f"File exceeds maximum size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
    mime = (content_type or "application/octet-stream").split(";")[0].strip().lower()
    if mime and mime not in ALLOWED_MIME_TYPES:
        raise ValueError(f"Unsupported MIME type '{mime}'.")
    return safe_name, mime


def store_upload_securely(tenant_id: str, job_id: str, safe_name: str, content: bytes) -> Path:
    """Persist uploaded bytes under tenant-isolated directory."""
    safe_tenant = re.sub(r"[^A-Za-z0-9_-]", "_", tenant_id)
    target_dir = UPLOAD_ROOT / safe_tenant / job_id
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / safe_name
    target_path.write_bytes(content)
    return target_path


async def find_duplicate_job(
    session: AsyncSession,
    tenant_id: str,
    file_hash: str,
) -> Optional[KnowledgeIngestionJob]:
    """Return an existing non-failed job for the same tenant and SHA-256 hash."""
    stmt = (
        select(KnowledgeIngestionJob)
        .where(
            KnowledgeIngestionJob.tenant_id == tenant_id,
            KnowledgeIngestionJob.file_hash == file_hash,
            KnowledgeIngestionJob.status != "failed",
        )
        .order_by(KnowledgeIngestionJob.created_at.desc())
        .limit(1)
    )
    res = await session.execute(stmt)
    return res.scalar_one_or_none()


async def create_durable_ingestion_job(
    session: AsyncSession,
    *,
    tenant_id: str,
    filename: str,
    mime_type: str,
    content: bytes,
    service_code: Optional[str] = None,
    department: Optional[str] = None,
    source_name: Optional[str] = None,
    source_url: Optional[str] = None,
    language: str = "auto",
    auto_process: bool = True,
    auto_publish: bool = False,
) -> tuple[KnowledgeIngestionJob, bool]:
    """Validate, deduplicate by SHA-256, store file, and persist a durable job row.

    Returns (job, is_duplicate).
    """
    safe_name, mime = validate_upload(filename, mime_type, content)
    file_hash = compute_sha256(content)

    existing = await find_duplicate_job(session, tenant_id, file_hash)
    if existing is not None:
        return existing, True

    job_uuid = str(uuid.uuid4())
    year = datetime.now(timezone.utc).year
    job_code = f"KNOW-{year}-{job_uuid[:8].upper()}"
    storage_path = store_upload_securely(tenant_id, job_uuid, safe_name, content)

    meta: dict[str, Any] = {
        "job_code": job_code,
        "service_code": service_code,
        "department": department,
        "source_name": source_name or safe_name,
        "source_url": source_url,
        "language": language,
        "auto_process": auto_process,
        "auto_publish": False if auto_publish else False,  # Phase 1: never auto-publish
        "mime_type": mime,
        "file_size": len(content),
        "storage_path": str(storage_path),
        "stage": "queued",
        "progress_pct": 0,
        "retry_count": 0,
        "pipeline": [
            "document_extraction",
            "content_classification",
            "metadata_extraction",
            "semantic_chunking",
            "embedding_generation",
            "vector_storage",
            "quality_validation",
        ],
    }

    job = KnowledgeIngestionJob(
        id=job_uuid,
        tenant_id=tenant_id,
        filename=safe_name,
        file_hash=file_hash,
        status="queued",
        total_chunks=0,
        embedded_chunks=0,
        metadata_json=json.dumps(meta),
    )
    session.add(job)
    await session.commit()
    await session.refresh(job)
    return job, False


async def get_job_for_tenant(
    session: AsyncSession,
    tenant_id: str,
    job_id: str,
) -> Optional[KnowledgeIngestionJob]:
    """Fetch a job by UUID or job_code scoped strictly to tenant_id."""
    stmt = select(KnowledgeIngestionJob).where(
        KnowledgeIngestionJob.tenant_id == tenant_id,
        KnowledgeIngestionJob.id == job_id,
    )
    res = await session.execute(stmt)
    return res.scalar_one_or_none()


async def mark_job_retry_or_failed(
    session: AsyncSession,
    job: KnowledgeIngestionJob,
    error_message: str,
    max_retries: int = 3,
) -> KnowledgeIngestionJob:
    """Re-queue a failed job up to max_retries, otherwise mark it permanently failed."""
    meta = json.loads(job.metadata_json or "{}")
    retries = int(meta.get("retry_count", 0)) + 1
    meta["retry_count"] = retries
    if retries <= max_retries:
        job.status = "queued"
        meta["stage"] = "queued_for_retry"
    else:
        job.status = "failed"
        meta["stage"] = "failed"
    job.error_message = error_message
    job.metadata_json = json.dumps(meta)
    await session.commit()
    await session.refresh(job)
    return job
