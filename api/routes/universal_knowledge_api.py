"""Phase 7: Universal Knowledge API (Single-Organization Deployment)."""

from __future__ import annotations

import time
import uuid
from typing import Any, Optional

from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel, Field

from services.knowledge.auth import APIKeyRecord, APIKeyStore
from services.knowledge.governance import KnowledgeGovernanceService
from services.knowledge.hybrid_retrieval import RetrievalFilter, build_grounded_answer, hybrid_retrieve
from services.knowledge.org_config import load_org_config
from services.knowledge.universal_knowledge import DomainSchema, _DOMAIN_REGISTRY, get_domain_schema, register_domain_schema

router = APIRouter(prefix="/api/v1/knowledge", tags=["Universal Knowledge API"])

_KEY_STORE = APIKeyStore()
_GOV_SERVICE = KnowledgeGovernanceService()
_RATE_WINDOW: dict[str, list[float]] = {}
_RATE_LIMIT_PER_MIN = 120


def get_key_store() -> APIKeyStore:
    return _KEY_STORE


def get_governance_service() -> KnowledgeGovernanceService:
    return _GOV_SERVICE


def require_permission(permission: str):
    async def _dep(
        x_api_key: Optional[str] = Header(default=None),
        store: APIKeyStore = Depends(get_key_store),
    ) -> APIKeyRecord:
        if not x_api_key:
            raise HTTPException(status_code=401, detail="Missing X-API-Key")
        rec = store.authenticate(x_api_key)
        if not rec:
            raise HTTPException(status_code=401, detail="Invalid, expired, or revoked API key")
        if not store.has_permission(rec, permission):
            raise HTTPException(status_code=403, detail=f"Missing permission: {permission}")

        now = time.time()
        bucket = [t for t in _RATE_WINDOW.get(rec.key_id, []) if now - t < 60.0]
        if len(bucket) >= _RATE_LIMIT_PER_MIN:
            raise HTTPException(status_code=429, detail="Rate limit exceeded")
        bucket.append(now)
        _RATE_WINDOW[rec.key_id] = bucket
        return rec

    return _dep


class SchemaCreateRequest(BaseModel):
    category: str
    keywords: list[str] = Field(default_factory=list)
    field_rules: list[list[str]] = Field(default_factory=list)
    default_subject: str = "service"


class SearchRequest(BaseModel):
    query: str
    category: Optional[str] = None
    language: Optional[str] = None
    top_k: int = 5


@router.get("/status")
async def knowledge_platform_status() -> dict[str, Any]:
    cfg = load_org_config()
    return {
        "organization": cfg.organization_name,
        "application": cfg.application_name,
        "default_language": cfg.default_language,
        "supported_languages": list(cfg.supported_languages),
        "embedding_model": cfg.embedding_model,
        "embedding_dimension": cfg.embedding_dimension,
        "registered_schemas": sorted(_DOMAIN_REGISTRY.keys()),
    }


@router.get("/schemas")
async def list_schemas(_: APIKeyRecord = Depends(require_permission("knowledge:read"))) -> list[dict[str, Any]]:
    return [
        {"schema_id": k, "category": v.category, "keywords": list(v.keywords), "field_count": len(v.field_rules)}
        for k, v in sorted(_DOMAIN_REGISTRY.items())
    ]


@router.post("/schemas", status_code=201)
async def create_or_update_schema(
    payload: SchemaCreateRequest,
    _: APIKeyRecord = Depends(require_permission("knowledge:admin")),
) -> dict[str, Any]:
    rules = [(r[0], r[1]) for r in payload.field_rules if len(r) == 2]
    register_domain_schema(
        DomainSchema(
            category=payload.category.lower(),
            keywords=tuple(payload.keywords or [payload.category.lower()]),
            field_rules=rules,
            default_subject=payload.default_subject,
        )
    )
    s = get_domain_schema(payload.category)
    return {"schema_id": s.category, "category": s.category, "field_count": len(s.field_rules)}


@router.post("/search")
async def search_knowledge(
    payload: SearchRequest,
    _: APIKeyRecord = Depends(require_permission("knowledge:read")),
    gov: KnowledgeGovernanceService = Depends(get_governance_service),
) -> dict[str, Any]:
    cfg = load_org_config()
    corpus = gov.get_active_chunks(cfg.legacy_tenant_id)
    hits = hybrid_retrieve(
        query=payload.query,
        corpus=corpus,
        flt=RetrievalFilter(tenant_id=cfg.legacy_tenant_id, category=payload.category, language=payload.language),
        embed_query_fn=lambda _: [0.01] * 768,
        final_top_k=payload.top_k,
    )
    return {
        "correlation_id": str(uuid.uuid4()),
        "count": len(hits),
        "results": [
            {
                "chunk_id": h.chunk.chunk_id,
                "content": h.chunk.content,
                "document_id": h.chunk.document_id,
                "document_version": h.chunk.document_version,
                "page_number": h.chunk.page_number,
                "section": h.chunk.section,
                "language": h.chunk.language,
                "source_reference": h.chunk.source_reference,
                "rrf_score": round(h.rrf_score, 6),
            }
            for h in hits
        ],
    }


@router.post("/ask")
async def ask_knowledge(
    payload: SearchRequest,
    _: APIKeyRecord = Depends(require_permission("knowledge:read")),
    gov: KnowledgeGovernanceService = Depends(get_governance_service),
) -> dict[str, Any]:
    cfg = load_org_config()
    corpus = gov.get_active_chunks(cfg.legacy_tenant_id)
    hits = hybrid_retrieve(
        query=payload.query,
        corpus=corpus,
        flt=RetrievalFilter(tenant_id=cfg.legacy_tenant_id, category=payload.category, language=payload.language),
        embed_query_fn=lambda _: [0.01] * 768,
        final_top_k=payload.top_k,
    )
    ans = build_grounded_answer(payload.query, hits)
    return {
        "correlation_id": str(uuid.uuid4()),
        "answer": ans.answer,
        "grounded": ans.grounded,
        "abstained": ans.abstained,
        "conflict_detected": ans.conflict_detected,
        "sources": ans.citations,
        "latency_ms": ans.latency_ms,
    }
