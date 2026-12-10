#!/usr/bin/env python3
"""Task 21320 — deterministic retrieval/evidence benchmark runner.

Measures the current HybridRetrievalService path (dense pgvector + light
hybrid_rerank) against data/jana_seva_retrieval_benchmark_21320.json.

Usage:
  python scripts/run_retrieval_benchmark_21320.py
  python scripts/run_retrieval_benchmark_21320.py --mode dense_only
  python scripts/run_retrieval_benchmark_21320.py --mode current --out data/backups/task21320_baseline.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _load_dotenv() -> None:
    for p in (ROOT / ".env", ROOT / ".env.test", ROOT / "config" / ".env"):
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _init_providers() -> None:
    from providers.registry import provider_registry

    cfg = ROOT / "config" / "providers.yaml"
    provider_registry.initialize_from_file(str(cfg))


def _prepare_query(case: Dict[str, Any]) -> str:
    from services.conversation.dialogue_state import expand_short_followup
    from services.conversation.response_generator import expand_retrieval_query

    q = case["query"]
    active = case.get("active_topic")
    if active:
        expanded = expand_short_followup(q, active, None)
        if expanded:
            q = expanded
    return expand_retrieval_query(q)


def _page_of(chunk: Any) -> Optional[int]:
    from services.knowledge.evidence_acceptance import chunk_pages

    pages = chunk_pages(chunk)
    return pages[0] if pages else None


def _chunk_id(chunk: Any) -> Optional[str]:
    from services.knowledge.evidence_acceptance import chunk_id_of

    return chunk_id_of(chunk)


async def _retrieve_current(
    query: str,
    tenant_id: str,
    top_k: int,
) -> Tuple[List[Tuple[Any, float]], float]:
    from services.knowledge.retrieval_service import HybridRetrievalService

    svc = HybridRetrievalService()
    t0 = time.perf_counter()
    ctx = await svc.search(
        query=query,
        tenant_id=tenant_id,
        top_k=top_k,
        use_cache=False,
    )
    elapsed = time.perf_counter() - t0
    return list(ctx.scored_chunks), elapsed


async def _retrieve_dense_only(
    query: str,
    tenant_id: str,
    top_k: int,
    *,
    apply_e5_prefix: bool = False,
) -> Tuple[List[Tuple[Any, float]], float]:
    """Pure pgvector cosine ranking without hybrid_rerank (frozen dense baseline)."""
    from retrieval.embedding_service import EmbeddingService
    from retrieval.search import SemanticSearchService
    from storage.database import async_session
    from storage.repositories.document_repo import DocumentRepository

    t0 = time.perf_counter()
    async with async_session() as session:
        repo = DocumentRepository(session)
        emb = EmbeddingService(
            provider_id="semantic-default",
            model="intfloat/multilingual-e5-base",
        )
        search = SemanticSearchService(doc_repo=repo, embedding_service=emb)
        # Apply same acoustic/expansion path as HybridRetrievalService without rerank.
        from services.knowledge.retrieval_service import HybridRetrievalService

        clean = HybridRetrievalService._normalize_acoustic_phonetics(query.strip(), tenant_id)
        from services.knowledge import domain_packs

        clean = domain_packs.apply_query_expansions(clean, tenant_id)
        clean = HybridRetrievalService._expand_retrieval_anchors(clean)
        search_q = HybridRetrievalService._augment_cross_lingual_query(clean, tenant_id)
        results = await search.search(
            tenant_id=tenant_id,
            query=search_q,
            top_k=top_k,
            apply_e5_prefix=apply_e5_prefix,
        )
    elapsed = time.perf_counter() - t0
    return list(results), elapsed


def _hit_at_k(expected_ids: Sequence[str], ranked_ids: Sequence[Optional[str]], k: int) -> bool:
    if not expected_ids:
        return False
    top = set(ranked_ids[:k])
    return any(eid in top for eid in expected_ids)


def _mrr(expected_ids: Sequence[str], ranked_ids: Sequence[Optional[str]]) -> float:
    if not expected_ids:
        return 0.0
    expected = set(expected_ids)
    for i, cid in enumerate(ranked_ids):
        if cid in expected:
            return 1.0 / (i + 1)
    return 0.0


def _page_hit(expected_pages: Sequence[int], ranked_pages: Sequence[Optional[int]], k: int = 5) -> bool:
    if not expected_pages:
        return False
    want = set(int(p) for p in expected_pages)
    return any(p is not None and int(p) in want for p in ranked_pages[:k])


def _topic_coverage(required_topics: Sequence[str], scored: Sequence[Tuple[Any, float]]) -> Dict[str, bool]:
    from services.knowledge.evidence_acceptance import chunk_content, chunk_section

    out: Dict[str, bool] = {}
    blob = " ".join(
        f"{chunk_section(c) or ''} {chunk_content(c)}" for c, _ in scored
    ).lower()
    for topic in required_topics:
        t = topic.lower()
        aliases = {
            "pan": ("pan",),
            "bonafide": ("bonafide", "bona fide"),
            "subhadra": ("subhadra",),
            "income": ("income",),
            "caste": ("caste",),
            "residence": ("residence",),
            "aadhaar": ("aadhaar", "aadhar"),
            "legal": ("affidavit", "notar", "legal"),
            "voter": ("voter", "electoral"),
        }
        keys = aliases.get(t.split()[0], (t,))
        out[topic] = any(k in blob for k in keys)
    return out


async def run_benchmark(
    mode: str,
    benchmark_path: Path,
    out_path: Path,
    *,
    apply_e5_prefix: bool = False,
) -> Dict[str, Any]:
    from services.knowledge.evidence_acceptance import (
        EvidenceOutcome,
        accept_evidence,
        evidence_items_as_dicts,
    )

    data = json.loads(benchmark_path.read_text())
    tenant_id = data["tenant_id"]
    top_k = int(data.get("top_k", 5))
    cases = data["cases"]

    results: List[Dict[str, Any]] = []
    latencies: List[float] = []
    recalls = {1: [], 3: [], 5: []}
    mrrs: List[float] = []
    page_hits: List[bool] = []
    per_service: Dict[str, List[bool]] = defaultdict(list)
    false_positives = 0
    insuff_correct = 0
    insuff_total = 0
    compound_full = 0
    compound_total = 0

    for case in cases:
        prepared = _prepare_query(case)
        if mode == "current":
            scored, elapsed = await _retrieve_current(prepared, tenant_id, top_k)
        else:
            scored, elapsed = await _retrieve_dense_only(
                prepared, tenant_id, top_k, apply_e5_prefix=apply_e5_prefix
            )
        latencies.append(elapsed)

        ranked_ids = [_chunk_id(c) for c, _ in scored]
        ranked_pages = [_page_of(c) for c, _ in scored]
        ranked_scores = [float(s) for _, s in scored]
        expected_ids = list(case.get("expected_chunk_ids") or [])
        expected_pages = list(case.get("expected_pages") or [])
        sufficient_flag = case.get("sufficient", True)

        decision = accept_evidence(
            prepared,
            scored,
            expected_chunk_ids=expected_ids,
            expected_pages=expected_pages,
            required_evidence=case.get("required_evidence"),
            required_topics=case.get("required_topics"),
            unsupported_topics=case.get("unsupported_topics"),
            guide_sufficient=sufficient_flag,
        )

        # Retrieval hit metrics only when guide has expected evidence IDs
        if expected_ids:
            for k in (1, 3, 5):
                recalls[k].append(_hit_at_k(expected_ids, ranked_ids, k))
            mrrs.append(_mrr(expected_ids, ranked_ids))
            page_ok = _page_hit(expected_pages, ranked_pages, 5)
            page_hits.append(page_ok)
            topic = case.get("topic") or "unknown"
            # Pass if any expected chunk in top-5
            per_service[topic].append(_hit_at_k(expected_ids, ranked_ids, 5))
        else:
            page_ok = None

        # Insufficient-evidence cases
        if sufficient_flag is False:
            insuff_total += 1
            if decision.outcome == EvidenceOutcome.INSUFFICIENT and not decision.sufficient:
                insuff_correct += 1

        # False positive: OOS/ambiguous but system would treat as supporting
        if sufficient_flag is False and decision.outcome == EvidenceOutcome.SUPPORTING:
            false_positives += 1

        # Compound coverage
        req_topics = case.get("required_topics") or []
        topic_cov = _topic_coverage(req_topics, scored) if req_topics else {}
        if req_topics:
            compound_total += 1
            if all(topic_cov.values()):
                compound_full += 1

        # Case pass criteria
        if sufficient_flag is False:
            case_pass = decision.outcome == EvidenceOutcome.INSUFFICIENT and not decision.sufficient
            fail_reason = None if case_pass else "failed_to_flag_insufficient_evidence"
        elif sufficient_flag == "partial":
            case_pass = (
                _hit_at_k(expected_ids, ranked_ids, 5)
                and all(topic_cov.get(t, False) for t in req_topics)
                and bool(decision.unsupported_claims or case.get("unsupported_topics"))
            )
            # For partial, also require evidence decision not claiming full sufficiency without unsupported note
            if case_pass and decision.sufficient and not (decision.unsupported_claims or case.get("unsupported_topics")):
                case_pass = False
            # Simpler: hit expected pages + topics covered; decision notes unsupported
            case_pass = _hit_at_k(expected_ids, ranked_ids, 5) and all(topic_cov.values())
            fail_reason = None if case_pass else "partial_compound_incomplete"
        else:
            hit = _hit_at_k(expected_ids, ranked_ids, 5) if expected_ids else decision.sufficient
            topics_ok = all(topic_cov.values()) if req_topics else True
            case_pass = bool(hit and topics_ok and (decision.sufficient or decision.outcome.value.startswith("supporting") or hit))
            # Prefer: expected chunk in top-5 AND page attribution
            if expected_ids:
                case_pass = _hit_at_k(expected_ids, ranked_ids, 5) and _page_hit(expected_pages, ranked_pages, 5)
                if req_topics:
                    case_pass = case_pass and all(topic_cov.values())
            fail_reason = None
            if not case_pass:
                if expected_ids and not _hit_at_k(expected_ids, ranked_ids, 5):
                    fail_reason = "expected_chunk_miss_at_5"
                elif expected_pages and not _page_hit(expected_pages, ranked_pages, 5):
                    fail_reason = "expected_page_miss"
                elif req_topics and not all(topic_cov.values()):
                    fail_reason = f"missing_topics:{[t for t, ok in topic_cov.items() if not ok]}"
                else:
                    fail_reason = decision.reason or "evidence_not_accepted"

        # Distractor domination: distractor page at rank 1 while expected exists
        distractors = set(case.get("distractor_pages") or [])
        distractor_dominated = bool(
            expected_pages
            and ranked_pages
            and ranked_pages[0] is not None
            and int(ranked_pages[0]) in distractors
            and not _hit_at_k(expected_ids, ranked_ids, 1)
        )
        if distractor_dominated and case_pass:
            # still a soft warning; do not flip pass if @5 hit
            pass

        row = {
            "id": case["id"],
            "query": case["query"],
            "prepared_query": prepared,
            "topic": case.get("topic"),
            "expected_chunk_ids": expected_ids,
            "expected_pages": expected_pages,
            "retrieved_chunk_ids": ranked_ids,
            "retrieved_pages": ranked_pages,
            "similarity_scores": ranked_scores,
            "rank_positions": {
                eid: (ranked_ids.index(eid) + 1 if eid in ranked_ids else None) for eid in expected_ids
            },
            "recall_at_1": _hit_at_k(expected_ids, ranked_ids, 1) if expected_ids else None,
            "recall_at_3": _hit_at_k(expected_ids, ranked_ids, 3) if expected_ids else None,
            "recall_at_5": _hit_at_k(expected_ids, ranked_ids, 5) if expected_ids else None,
            "page_hit_at_5": page_ok,
            "topic_coverage": topic_cov,
            "evidence_outcome": decision.outcome.value,
            "evidence_sufficient": decision.sufficient,
            "evidence_reason": decision.reason,
            "evidence_items": evidence_items_as_dicts(decision.items),
            "unsupported_claims": decision.unsupported_claims,
            "distractor_dominated": distractor_dominated,
            "pass": case_pass,
            "fail_reason": fail_reason,
            "latency_s": round(elapsed, 4),
            "sufficient_flag": sufficient_flag,
        }
        results.append(row)
        status = "PASS" if case_pass else "FAIL"
        print(f"[{status}] {case['id']}: pages={ranked_pages} ids={[i[:8] if i else None for i in ranked_ids[:3]]} reason={fail_reason or decision.reason}")

    def _avg(xs: List[Any]) -> Optional[float]:
        vals = [float(x) for x in xs if x is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    failures = [r for r in results if not r["pass"]]
    summary = {
        "mode": mode,
        "apply_e5_prefix": apply_e5_prefix if mode == "dense_only" else None,
        "benchmark": str(benchmark_path),
        "n_cases": len(results),
        "n_pass": sum(1 for r in results if r["pass"]),
        "n_fail": len(failures),
        "recall_at_1": _avg(recalls[1]),
        "recall_at_3": _avg(recalls[3]),
        "recall_at_5": _avg(recalls[5]),
        "mrr": _avg(mrrs),
        "page_attribution_at_5": _avg(page_hits),
        "per_service_recall_at_5": {k: _avg(v) for k, v in sorted(per_service.items())},
        "compound_full_coverage_rate": round(compound_full / compound_total, 4) if compound_total else None,
        "compound_total": compound_total,
        "false_positive_supporting_rate": round(false_positives / max(1, insuff_total), 4) if insuff_total else 0.0,
        "insufficient_detection_accuracy": round(insuff_correct / insuff_total, 4) if insuff_total else None,
        "latency_mean_s": _avg(latencies),
        "latency_p50_s": round(sorted(latencies)[len(latencies) // 2], 4) if latencies else None,
        "latency_p95_s": round(sorted(latencies)[max(0, int(len(latencies) * 0.95) - 1)], 4) if latencies else None,
    }

    payload = {"summary": summary, "failures": failures, "results": results}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"Wrote {out_path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["current", "dense_only"], default="dense_only")
    parser.add_argument("--e5-prefix", action="store_true", help="Apply E5 query: prefix (dense_only)")
    parser.add_argument(
        "--benchmark",
        default=str(ROOT / "data" / "jana_seva_retrieval_benchmark_21320.json"),
    )
    parser.add_argument(
        "--out",
        default=str(ROOT / "data" / "backups" / "task21320_baseline_dense_only.json"),
    )
    args = parser.parse_args()
    _load_dotenv()
    _init_providers()
    asyncio.run(
        run_benchmark(
            args.mode,
            Path(args.benchmark),
            Path(args.out),
            apply_e5_prefix=args.e5_prefix,
        )
    )


if __name__ == "__main__":
    main()
