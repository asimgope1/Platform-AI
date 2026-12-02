"""Phase 13: Authenticated, RBAC-protected Dynamic IVR Configuration APIs."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from services.ivr.dynamic_config import (
    ivr_config_registry,
    validate_ivr_config,
)
from services.knowledge.auth import APIKeyRecord
from api.routes.universal_knowledge_api import require_permission

router = APIRouter(prefix="/api/v1/ivr/config", tags=["Dynamic IVR Config"])


@router.get("")
async def get_active_ivr_config(
    _: APIKeyRecord = Depends(require_permission("knowledge:read")),
) -> dict[str, Any]:
    return asdict(ivr_config_registry.get_active())


@router.get("/versions")
async def list_ivr_config_versions(
    limit: int = 50,
    offset: int = 0,
    _: APIKeyRecord = Depends(require_permission("knowledge:read")),
) -> list[dict[str, Any]]:
    versions = ivr_config_registry.list_versions()
    return [asdict(v) for v in versions[offset : offset + limit]]


@router.get("/versions/{version_id}")
async def get_ivr_config_version(
    version_id: str,
    _: APIKeyRecord = Depends(require_permission("knowledge:read")),
) -> dict[str, Any]:
    v = ivr_config_registry.get_version(version_id)
    if v is None:
        raise HTTPException(status_code=404, detail="IVR config version not found")
    return asdict(v)


@router.post("/validate")
async def validate_active_or_target_config(
    version_id: str | None = None,
    _: APIKeyRecord = Depends(require_permission("knowledge:approve")),
) -> dict[str, Any]:
    target = (
        ivr_config_registry.get_version(version_id)
        if version_id
        else ivr_config_registry.get_active()
    )
    if target is None:
        raise HTTPException(status_code=404, detail="IVR config version not found")
    errs = validate_ivr_config(target, require_audio_verified=True)
    return {"version_id": target.version_id, "valid": len(errs) == 0, "errors": errs}


@router.post("/activate/{version_id}")
async def activate_ivr_config_version(
    version_id: str,
    _: APIKeyRecord = Depends(require_permission("knowledge:publish")),
) -> dict[str, Any]:
    ok, errs = ivr_config_registry.activate(version_id)
    if not ok:
        raise HTTPException(status_code=400, detail={"errors": errs})
    return {"status": "active", "version_id": version_id}


@router.post("/rollback/{version_id}")
async def rollback_ivr_config_version(
    version_id: str,
    reason: str = "Manual rollback",
    actor: APIKeyRecord = Depends(require_permission("knowledge:publish")),
) -> dict[str, Any]:
    prev_id = ivr_config_registry.get_active().version_id
    ok, errs = ivr_config_registry.rollback(version_id)
    if not ok:
        raise HTTPException(status_code=400, detail={"errors": errs})
    return {
        "status": "active",
        "action": "rollback",
        "previous_version_id": prev_id,
        "rolled_back_to": version_id,
        "reason": reason,
        "actor": actor.key_id,
    }


@router.get("/jobs/{job_id}")
async def get_ivr_config_job(
    job_id: str,
    _: APIKeyRecord = Depends(require_permission("knowledge:read")),
) -> dict[str, Any]:
    from services.ivr.publication_hook import _PUBLISHED_JOBS

    if job_id in _PUBLISHED_JOBS:
        j = _PUBLISHED_JOBS[job_id]
        return {
            "job_id": j.job_key,
            "document_id": j.document_id,
            "document_version": j.document_version,
            "status": j.status,
            "generated_version_id": j.generated_version_id,
            "error": j.error,
        }
    v = ivr_config_registry.get_version(job_id)
    if v is None:
        raise HTTPException(status_code=404, detail="IVR config job/version not found")
    return {"job_id": job_id, "status": v.status, "audio_status": v.audio_status}
