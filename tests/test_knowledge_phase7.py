"""Phase 7 tests: single-org config, hashed API keys, RBAC, schemas, search & ask API."""

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.routes.universal_knowledge_api import _GOV_SERVICE, _KEY_STORE, router
from services.knowledge.org_config import load_org_config
from services.knowledge.semantic_chunker import SemanticChunk


def _client() -> TestClient:
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


def test_api_key_hashing_rotation_revocation_and_rbac() -> None:
    raw_admin, admin_rec = _KEY_STORE.issue_key(role="admin")
    raw_ro, _ = _KEY_STORE.issue_key(role="read_only")
    assert admin_rec.key_hash != raw_admin

    client = _client()
    # Unauthenticated rejected
    assert client.get("/api/v1/knowledge/schemas").status_code == 401
    # Read-only cannot create schema
    assert client.post("/api/v1/knowledge/schemas", headers={"X-API-Key": raw_ro}, json={"category": "retail"}).status_code == 403
    # Admin can create schema
    res = client.post("/api/v1/knowledge/schemas", headers={"X-API-Key": raw_admin}, json={"category": "retail"})
    assert res.status_code == 201

    # Rotation revokes old key
    new_admin, _ = _KEY_STORE.rotate_key(admin_rec.key_id)
    assert client.get("/api/v1/knowledge/schemas", headers={"X-API-Key": raw_admin}).status_code == 401
    assert client.get("/api/v1/knowledge/schemas", headers={"X-API-Key": new_admin}).status_code == 200


def test_search_and_ask_single_org_published_only() -> None:
    cfg = load_org_config()
    raw_ro, _ = _KEY_STORE.issue_key(role="read_only")
    chunk = SemanticChunk(
        chunk_id="p7-c1",
        tenant_id=cfg.legacy_tenant_id,
        organization_id=None,
        document_id="p7-doc",
        document_version="1.0",
        chunk_index=0,
        content="Passport renewal fee is ₹1500.",
        language="en",
        category="government",
        subcategory=None,
        section="Fees",
        page_number=2,
        source_reference="Passport.pdf#page=2&section=Fees",
        content_hash="p7-h1",
        status="draft",
        embedding=[0.01] * 768,
    )
    _GOV_SERVICE.register_version(
        tenant_id=cfg.legacy_tenant_id,
        organization_id=None,
        document_id="p7-doc",
        version="1.0",
        chunks=[chunk],
        actor="admin",
    )
    _GOV_SERVICE.submit_for_approval(tenant_id=cfg.legacy_tenant_id, document_id="p7-doc", version="1.0", actor="admin")
    _GOV_SERVICE.approve_version(tenant_id=cfg.legacy_tenant_id, document_id="p7-doc", version="1.0", reviewer_id="rev")
    _GOV_SERVICE.publish_version(tenant_id=cfg.legacy_tenant_id, document_id="p7-doc", version="1.0", actor="admin")

    client = _client()
    s_res = client.post("/api/v1/knowledge/search", headers={"X-API-Key": raw_ro}, json={"query": "passport renewal fee"})
    assert s_res.status_code == 200
    assert s_res.json()["count"] >= 1

    a_res = client.post("/api/v1/knowledge/ask", headers={"X-API-Key": raw_ro}, json={"query": "passport renewal fee"})
    assert a_res.status_code == 200
    assert a_res.json()["grounded"] is True
    assert "Passport.pdf#page=2&section=Fees" in a_res.json()["sources"]
