"""Phase 5 tests: hybrid retrieval, RRF, reranker, tenant isolation, grounded answers & eval metrics."""

from services.knowledge.hybrid_retrieval import (
    RetrievalFilter,
    build_grounded_answer,
    evaluate_retrieval,
    format_e5_query,
    hybrid_retrieve,
)
from services.knowledge.semantic_chunker import SemanticChunk


def _vec(idx: int) -> list[float]:
    v = [0.001] * 768
    v[idx % 768] = 1.0
    return v


def _corpus() -> list[SemanticChunk]:
    return [
        SemanticChunk("c1", "t1", "org1", "doc-gov", "1.0", 0, "Income certificate fee is ₹30 at Jana Seva Kendra.", "en", "government", None, "Fees", 2, "Income.pdf#page=2&section=Fees", "h1", "published", embedding=_vec(1)),
        SemanticChunk("c2", "t1", "org1", "doc-bank", "1.0", 0, "Home loan interest rate is 8.5% per annum.", "en", "banking", None, "Rates", 1, "Loan.pdf#page=1&section=Rates", "h2", "published", embedding=_vec(2)),
        SemanticChunk("c3", "t1", "org1", "doc-draft", "2.0", 0, "Draft unapproved fee is ₹999.", "en", "government", None, "Draft", 1, "Draft.pdf#page=1&section=Draft", "h3", "draft", embedding=_vec(1)),
        SemanticChunk("c4", "t2", "org2", "doc-other", "1.0", 0, "Tenant 2 confidential HR leave policy is 20 days.", "en", "hr", None, "Leave", 1, "HR.pdf#page=1&section=Leave", "h4", "published", embedding=_vec(3)),
    ]


def test_e5_query_prefix_and_tenant_and_published_isolation() -> None:
    assert format_e5_query("income fee") == "query: income fee"
    corpus = _corpus()

    # Tenant 1 cannot see Tenant 2 or draft docs
    hits = hybrid_retrieve(
        query="confidential HR leave policy",
        corpus=corpus,
        flt=RetrievalFilter(tenant_id="t1", organization_id="org1"),
        embed_query_fn=lambda _: _vec(3),
    )
    assert all(h.chunk.tenant_id == "t1" and h.chunk.status == "published" for h in hits)
    assert not any(h.chunk.document_id == "doc-other" for h in hits)
    assert not any(h.chunk.document_id == "doc-draft" for h in hits)


def test_optional_reranker_and_grounded_answer_with_citations() -> None:
    corpus = _corpus()
    hits = hybrid_retrieve(
        query="income certificate fee",
        corpus=corpus,
        flt=RetrievalFilter(tenant_id="t1", organization_id="org1"),
        embed_query_fn=lambda _: _vec(1),
        rerank_fn=lambda q, hs: [0.95 for _ in hs],
    )
    assert len(hits) >= 1
    assert hits[0].rerank_score == 0.95
    ans = build_grounded_answer("income certificate fee", hits)
    assert ans.grounded is True
    assert "Income.pdf#page=2&section=Fees" in ans.citations


def test_insufficient_evidence_abstains() -> None:
    ans = build_grounded_answer("quantum physics", [])
    assert ans.abstained is True
    assert ans.grounded is False


def test_evaluation_framework_metrics() -> None:
    corpus = _corpus()
    dataset = [
        {"query": "income certificate fee", "tenant_id": "t1", "expected_doc_id": "doc-gov"},
        {"query": "home loan interest rate", "tenant_id": "t1", "expected_doc_id": "doc-bank"},
        {"query": "unknown space travel policy", "tenant_id": "t1", "expected_doc_id": None},
    ]

    def _ret(q: str, tid: str):
        v = _vec(1) if "income" in q else (_vec(2) if "loan" in q else _vec(99))
        return hybrid_retrieve(
            query=q,
            corpus=corpus,
            flt=RetrievalFilter(tenant_id=tid),
            embed_query_fn=lambda _: v,
        )

    metrics = evaluate_retrieval(dataset, _ret)
    assert metrics["recall_at_5"] == 1.0
    assert metrics["mrr"] == 1.0
    assert metrics["source_attribution_accuracy"] == 1.0
    assert metrics["abstention_accuracy"] == 1.0
    assert metrics["avg_latency_ms"] >= 0.0
