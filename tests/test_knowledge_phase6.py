"""Phase 6 tests: lifecycle, multi-reviewer approval, atomic publish, rollback, isolation & audit."""

from datetime import datetime, timedelta, timezone

import pytest
from services.knowledge.governance import GovernanceError, KnowledgeGovernanceService
from services.knowledge.hybrid_retrieval import RetrievalFilter, hybrid_retrieve
from services.knowledge.semantic_chunker import SemanticChunk


def _chunk(doc_id: str, ver: str, text: str, valid_emb: bool = True) -> SemanticChunk:
    emb = [0.01] * 768 if valid_emb else None
    return SemanticChunk(
        chunk_id=f"{doc_id}-{ver}-0",
        tenant_id="t1",
        organization_id="org1",
        document_id=doc_id,
        document_version=ver,
        chunk_index=0,
        content=text,
        language="en",
        category="government",
        subcategory=None,
        section="Fees",
        page_number=1,
        source_reference=f"{doc_id}.pdf#page=1&section=Fees",
        content_hash=f"hash-{doc_id}-{ver}",
        status="draft",
        embedding=emb,
    )


def test_invalid_transitions_and_mandatory_rejection_reason() -> None:
    gov = KnowledgeGovernanceService()
    gov.register_version(tenant_id="t1", organization_id="org1", document_id="d1", version="1.0", chunks=[_chunk("d1", "1.0", "Fee is ₹30.")], actor="u1")

    with pytest.raises(GovernanceError, match="approved"):
        gov.publish_version(tenant_id="t1", document_id="d1", version="1.0", actor="admin")

    gov.submit_for_approval(tenant_id="t1", document_id="d1", version="1.0", actor="u1")
    with pytest.raises(GovernanceError, match="mandatory"):
        gov.reject_version(tenant_id="t1", document_id="d1", version="1.0", reviewer_id="rev1", reason="  ")


def test_multi_reviewer_atomic_publish_and_rollback() -> None:
    gov = KnowledgeGovernanceService()
    gov.register_version(
        tenant_id="t1",
        organization_id="org1",
        document_id="d1",
        version="1.0",
        chunks=[_chunk("d1", "1.0", "Income certificate fee is ₹30.")],
        actor="u1",
        required_approvals=2,
    )
    gov.submit_for_approval(tenant_id="t1", document_id="d1", version="1.0", actor="u1")
    r = gov.approve_version(tenant_id="t1", document_id="d1", version="1.0", reviewer_id="rev1")
    assert r.status == "pending_approval"
    r = gov.approve_version(tenant_id="t1", document_id="d1", version="1.0", reviewer_id="rev2")
    assert r.status == "approved"
    gov.publish_version(tenant_id="t1", document_id="d1", version="1.0", actor="admin")

    # Upload & publish v2.0 -> v1.0 becomes superseded atomically
    gov.register_version(
        tenant_id="t1",
        organization_id="org1",
        document_id="d1",
        version="2.0",
        chunks=[_chunk("d1", "2.0", "Income certificate fee is ₹50.")],
        actor="u1",
        previous_version="1.0",
    )
    gov.submit_for_approval(tenant_id="t1", document_id="d1", version="2.0", actor="u1")
    gov.approve_version(tenant_id="t1", document_id="d1", version="2.0", reviewer_id="rev1")
    gov.publish_version(tenant_id="t1", document_id="d1", version="2.0", actor="admin")

    active = gov.get_active_chunks("t1")
    assert len(active) == 1 and active[0].document_version == "2.0"

    # Rollback to v1.0
    gov.rollback_version(tenant_id="t1", document_id="d1", target_version="1.0", actor="admin", reason="Fee reverted")
    active_after = gov.get_active_chunks("t1")
    assert len(active_after) == 1 and active_after[0].document_version == "1.0"

    # Retrieval only sees v1.0
    hits = hybrid_retrieve(
        query="income certificate fee",
        corpus=active_after,
        flt=RetrievalFilter(tenant_id="t1", organization_id="org1"),
        embed_query_fn=lambda _: [0.01] * 768,
    )
    assert len(hits) == 1 and hits[0].chunk.document_version == "1.0"

    # Audit log is immutable tuple & tenant-isolated
    audits = gov.get_audit_history("t1", "d1")
    assert any(a.action == "ROLLBACK" for a in audits)
    assert gov.get_audit_history("t2", "d1") == ()


def test_incomplete_embeddings_cannot_publish_and_expiry_respected() -> None:
    gov = KnowledgeGovernanceService()
    gov.register_version(
        tenant_id="t1",
        organization_id="org1",
        document_id="d2",
        version="1.0",
        chunks=[_chunk("d2", "1.0", "Broken chunk", valid_emb=False)],
        actor="u1",
    )
    gov.submit_for_approval(tenant_id="t1", document_id="d2", version="1.0", actor="u1")
    gov.approve_version(tenant_id="t1", document_id="d2", version="1.0", reviewer_id="rev1")
    with pytest.raises(GovernanceError, match="768-dim"):
        gov.publish_version(tenant_id="t1", document_id="d2", version="1.0", actor="admin")

    past = datetime.now(timezone.utc) - timedelta(days=1)
    gov.register_version(
        tenant_id="t1",
        organization_id="org1",
        document_id="d3",
        version="1.0",
        chunks=[_chunk("d3", "1.0", "Expired policy")],
        actor="u1",
        expires_at=past,
    )
    gov.submit_for_approval(tenant_id="t1", document_id="d3", version="1.0", actor="u1")
    gov.approve_version(tenant_id="t1", document_id="d3", version="1.0", reviewer_id="rev1")
    gov.publish_version(tenant_id="t1", document_id="d3", version="1.0", actor="admin")
    assert gov.get_active_chunks("t1") == []
