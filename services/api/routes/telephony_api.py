"""Backend Integration APIs for Call Control, CDRs, AI Events, and Post-Call Quality Surveys."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from platform_core.security.authentication import TenantContext, get_current_tenant
from telephony.call_control import call_control_manager

router = APIRouter(prefix="/v1/telephony", tags=["telephony"])


class SurveyRequest(BaseModel):
    call_uuid: str = Field(..., min_length=1)
    rating: int = Field(..., ge=1, le=5)
    comment: str = ""


class ForwardRequest(BaseModel):
    target_ext: str = Field(..., min_length=1)


def _read_jsonl(path: Path, limit: int = 100) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    items: List[Dict[str, Any]] = []
    for line in lines[-limit:]:
        try:
            items.append(json.loads(line))
        except Exception:
            continue
    return items


@router.get("/cdrs")
async def list_cdrs(
    limit: int = 50,
    context: TenantContext = Depends(get_current_tenant),
) -> Dict[str, Any]:
    cdr_path = Path(os.getenv("CDR_LOG_PATH", "logs/cdr.jsonl"))
    items = _read_jsonl(cdr_path, limit=max(1, min(limit, 500)))
    return {"count": len(items), "cdrs": items}


@router.get("/events/{call_uuid}")
async def list_call_events(
    call_uuid: str,
    limit: int = 100,
    context: TenantContext = Depends(get_current_tenant),
) -> Dict[str, Any]:
    ev_path = Path(os.getenv("AI_EVENTS_LOG_PATH", "logs/ai_events.jsonl"))
    all_items = _read_jsonl(ev_path, limit=500)
    filtered = [e for e in all_items if e.get("call_uuid") == call_uuid][-limit:]
    return {"call_uuid": call_uuid, "count": len(filtered), "events": filtered}


@router.post("/calls/{call_uuid}/hold")
async def hold_call(
    call_uuid: str,
    context: TenantContext = Depends(get_current_tenant),
) -> Dict[str, Any]:
    if not call_control_manager.hold_call(call_uuid):
        raise HTTPException(status_code=404, detail=f"Active call '{call_uuid}' not found")
    return {"call_uuid": call_uuid, "state": "on_hold"}


@router.post("/calls/{call_uuid}/resume")
async def resume_call(
    call_uuid: str,
    context: TenantContext = Depends(get_current_tenant),
) -> Dict[str, Any]:
    if not call_control_manager.resume_call(call_uuid):
        raise HTTPException(status_code=404, detail=f"Held call '{call_uuid}' not found")
    return {"call_uuid": call_uuid, "state": "active"}


@router.post("/calls/{call_uuid}/forward")
async def forward_call(
    call_uuid: str,
    body: ForwardRequest,
    context: TenantContext = Depends(get_current_tenant),
) -> Dict[str, Any]:
    if not call_control_manager.forward_call(call_uuid, body.target_ext):
        raise HTTPException(status_code=404, detail=f"Active call '{call_uuid}' not found")
    return {"call_uuid": call_uuid, "state": "forwarded", "target_ext": body.target_ext}


@router.post("/survey")
async def submit_survey(
    body: SurveyRequest,
    context: TenantContext = Depends(get_current_tenant),
) -> Dict[str, Any]:
    try:
        entry = call_control_manager.record_survey(body.call_uuid, body.rating, body.comment)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"status": "recorded", "survey": entry}
