"""Phase 5: Hybrid Retrieval (E5 Vector + Multilingual Keyword + RRF + Optional Reranker + Grounded Answers)."""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from services.knowledge.semantic_chunker import SemanticChunk


@dataclass
class RetrievalFilter:
    tenant_id: str
    organization_id: Optional[str] = None
    allowed_statuses: tuple[str, ...] = ("published",)
    category: Optional[str] = None
    subcategory: Optional[str] = None
    document_id: Optional[str] = None
    document_version: Optional[str] = None
    language: Optional[str] = None


@dataclass
class RetrievedHit:
    chunk: SemanticChunk
    vector_score: float = 0.0
    keyword_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: Optional[float] = None


@dataclass
class GroundedAnswer:
    answer: str
    grounded: bool
    abstained: bool
    conflict_detected: bool
    citations: list[str] = field(default_factory=list)
    latency_ms: float = 0.0


def format_e5_query(query: str) -> str:
    """Apply E5 'query: ' prefix for retrieval queries."""
    q = (query or "").strip()
    return q if q.startswith("query: ") else f"query: {q}"


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return dot / (na * nb)


def _tokenize_multilingual(text: str) -> list[str]:
    return re.findall(r"[a-z0-9\u0900-\u097f\u0b00-\u0b7f]+", (text or "").lower())


def keyword_score(query: str, content: str) -> float:
    """Unicode-safe keyword & exact-phrase scoring for English, Hindi, Odia, and Hinglish."""
    q_tokens = set(_tokenize_multilingual(query))
    c_tokens = set(_tokenize_multilingual(content))
    if not q_tokens or not c_tokens:
        return 0.0
    overlap = len(q_tokens.intersection(c_tokens)) / len(q_tokens)
    phrase_bonus = 0.25 if query.strip().lower() in content.lower() else 0.0
    return min(1.0, overlap + phrase_bonus)


def _matches_filter(chunk: SemanticChunk, flt: RetrievalFilter) -> bool:
    if chunk.tenant_id != flt.tenant_id:
        return False
    if flt.organization_id and chunk.organization_id != flt.organization_id:
        return False
    if chunk.status not in flt.allowed_statuses:
        return False
    if flt.category and chunk.category != flt.category:
        return False
    if flt.subcategory and chunk.subcategory != flt.subcategory:
        return False
    if flt.document_id and chunk.document_id != flt.document_id:
        return False
    if flt.document_version and chunk.document_version != flt.document_version:
        return False
    if flt.language and chunk.language != flt.language:
        return False
    return True


def hybrid_retrieve(
    *,
    query: str,
    corpus: list[SemanticChunk],
    flt: RetrievalFilter,
    embed_query_fn: Callable[[str], list[float]],
    vector_top_k: int = 10,
    keyword_top_k: int = 10,
    final_top_k: int = 5,
    rrf_k: int = 60,
    min_vector_score: float = 0.25,
    rerank_fn: Optional[Callable[[str, list[RetrievedHit]], list[float]]] = None,
) -> list[RetrievedHit]:
    """Execute tenant-isolated, published-only hybrid retrieval with RRF and optional reranker."""
    eligible = [c for c in corpus if _matches_filter(c, flt)]
    if not eligible:
        return []

    q_vec = embed_query_fn(format_e5_query(query))
    if len(q_vec) != 768:
        raise ValueError(f"Query embedding dimension {len(q_vec)} != 768")

    vec_scored: list[tuple[SemanticChunk, float]] = []
    kw_scored: list[tuple[SemanticChunk, float]] = []
    for c in eligible:
        vs = cosine_similarity(q_vec, c.embedding or [])
        ks = keyword_score(query, c.content)
        if vs >= min_vector_score:
            vec_scored.append((c, vs))
        if ks > 0.0:
            kw_scored.append((c, ks))

    vec_scored.sort(key=lambda x: x[1], reverse=True)
    kw_scored.sort(key=lambda x: x[1], reverse=True)

    hits_by_id: dict[str, RetrievedHit] = {}
    for rank, (c, vs) in enumerate(vec_scored[:vector_top_k], start=1):
        h = hits_by_id.setdefault(c.chunk_id, RetrievedHit(chunk=c))
        h.vector_score = vs
        h.rrf_score += 1.0 / (rrf_k + rank)

    for rank, (c, ks) in enumerate(kw_scored[:keyword_top_k], start=1):
        h = hits_by_id.setdefault(c.chunk_id, RetrievedHit(chunk=c))
        h.keyword_score = ks
        h.rrf_score += 1.0 / (rrf_k + rank)

    fused = sorted(hits_by_id.values(), key=lambda h: h.rrf_score, reverse=True)
    if rerank_fn is not None and fused:
        scores = rerank_fn(query, fused)
        for h, rs in zip(fused, scores):
            h.rerank_score = rs
        fused.sort(key=lambda h: (h.rerank_score if h.rerank_score is not None else h.rrf_score), reverse=True)

    return fused[:final_top_k]


def build_grounded_answer(query: str, hits: list[RetrievedHit], min_rrf: float = 0.01) -> GroundedAnswer:
    """Synthesize a source-grounded answer with conflict detection and abstention."""
    t0 = time.perf_counter()
    if not hits or hits[0].rrf_score < min_rrf:
        return GroundedAnswer(
            answer="The available approved documents do not contain enough information to answer this.",
            grounded=False,
            abstained=True,
            conflict_detected=False,
            citations=[],
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    # Detect conflicting numeric fee/rate values across top hits
    fee_nums: set[str] = set()
    for h in hits[:3]:
        if any(w in h.chunk.content.lower() for w in ("fee", "₹", "rs", "interest", "%")):
            fee_nums.update(re.findall(r"\d+(?:\.\d+)?", h.chunk.content))
    conflict = len(fee_nums) > 1 and len(hits) > 1 and any(
        h.chunk.document_id != hits[0].chunk.document_id for h in hits[:3]
    )

    top = hits[0].chunk
    citations = [h.chunk.source_reference for h in hits[:2]]
    if conflict:
        ans = f"Conflicting values found across sources ({', '.join(citations)}): {top.content}"
    else:
        ans = f"{top.content} (Source: {top.source_reference})"

    return GroundedAnswer(
        answer=ans,
        grounded=True,
        abstained=False,
        conflict_detected=conflict,
        citations=citations,
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )


def evaluate_retrieval(
    dataset: list[dict[str, Any]],
    retrieve_fn: Callable[[str, str], list[RetrievedHit]],
) -> dict[str, float]:
    """Compute Recall@5, MRR, Source Attribution Accuracy, Abstention Accuracy, and Avg Latency."""
    recall_hits = 0
    mrr_sum = 0.0
    attr_hits = 0
    abstain_total = 0
    abstain_correct = 0
    latencies: list[float] = []

    for item in dataset:
        t0 = time.perf_counter()
        hits = retrieve_fn(item["query"], item["tenant_id"])
        latencies.append((time.perf_counter() - t0) * 1000.0)
        expected_doc = item.get("expected_doc_id")
        if expected_doc is None:
            abstain_total += 1
            ans = build_grounded_answer(item["query"], hits)
            if ans.abstained:
                abstain_correct += 1
            continue

        doc_ids = [h.chunk.document_id for h in hits[:5]]
        if expected_doc in doc_ids:
            recall_hits += 1
            rank = doc_ids.index(expected_doc) + 1
            mrr_sum += 1.0 / rank
            if hits[rank - 1].chunk.source_reference:
                attr_hits += 1

    answerable = max(1, len(dataset) - abstain_total)
    return {
        "recall_at_5": round(recall_hits / answerable, 4),
        "mrr": round(mrr_sum / answerable, 4),
        "source_attribution_accuracy": round(attr_hits / answerable, 4),
        "abstention_accuracy": round(abstain_correct / max(1, abstain_total), 4),
        "avg_latency_ms": round(sum(latencies) / max(1, len(latencies)), 3),
    }
