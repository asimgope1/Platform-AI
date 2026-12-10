"""Compound-query topic coverage helpers (Task 21320 Phase 6).

Retrieves evidence independently per detected topic so one topic's chunks
cannot satisfy another topic's evidence requirement.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from services.knowledge.evidence_acceptance import (
    EvidenceDecision,
    accept_evidence,
    chunk_id_of,
    detect_query_services,
)


# Stable topic labels used by the Jana Seva benchmark / dialogue layer.
_TOPIC_QUERY_TEMPLATES = {
    "pan": "PAN Card application documents and correction",
    "bonafide": "Bonafide certificate eligibility documents and application",
    "subhadra": "Subhadra Scheme eligibility documents and application",
    "income": "Income Certificate eligibility documents and application",
    "caste": "Caste Certificate eligibility documents and application",
    "residence": "Residence Certificate eligibility documents and application",
    "aadhaar": "Aadhaar Card enrolment update documents and steps",
    "legal": "Legal Documents affidavit notarisation assistance",
    "voter": "Voter ID registration Form 6 Form 8 correction",
}


def topic_subqueries(query: str, topics: Optional[Sequence[str]] = None) -> List[Tuple[str, str]]:
    """Return (topic, subquery) pairs for independent retrieval."""
    detected = list(topics or detect_query_services(query))
    # Prefer service topics over safety/scope for compound factual coverage.
    service_topics = [t for t in detected if t in _TOPIC_QUERY_TEMPLATES]
    if not service_topics:
        return [("all", query)]
    out: List[Tuple[str, str]] = []
    for t in service_topics:
        template = _TOPIC_QUERY_TEMPLATES[t]
        # Keep original wording cues when present.
        out.append((t, f"{query} — {template}"))
    return out


async def retrieve_per_topic(
    query: str,
    *,
    search_fn,
    top_k: int = 4,
) -> Tuple[List[Tuple[Any, float]], Dict[str, List[str]], Dict[str, EvidenceDecision]]:
    """
    Run independent retrieval for each topic and merge unique chunks.

    search_fn(subquery) -> list[(chunk, score)]
    """
    pairs = topic_subqueries(query)
    merged: Dict[str, Tuple[Any, float]] = {}
    topic_map: Dict[str, List[str]] = {}
    decisions: Dict[str, EvidenceDecision] = {}

    for topic, sub_q in pairs:
        scored = await search_fn(sub_q)
        ids: List[str] = []
        for chunk, score in scored:
            cid = chunk_id_of(chunk)
            if not cid:
                continue
            ids.append(cid)
            prev = merged.get(cid)
            if prev is None or float(score) > float(prev[1]):
                merged[cid] = (chunk, float(score))
        topic_map[topic] = ids
        decisions[topic] = accept_evidence(
            sub_q,
            scored,
            required_topics=[topic] if topic != "all" else None,
            guide_sufficient=True,
        )

    ranked = sorted(merged.values(), key=lambda item: item[1], reverse=True)[: max(top_k * 2, 8)]
    return ranked, topic_map, decisions


def compound_coverage_report(
    required_topics: Sequence[str],
    topic_map: Dict[str, List[str]],
) -> Dict[str, Any]:
    covered = [t for t in required_topics if topic_map.get(t.lower()) or topic_map.get(t)]
    missing = [t for t in required_topics if t not in covered and t.lower() not in {c.lower() for c in covered}]
    # Normalize via lowercase keys
    covered_norm = []
    missing_norm = []
    for t in required_topics:
        key = t.lower().split()[0]
        hits = topic_map.get(key) or topic_map.get(t) or topic_map.get(t.lower())
        if hits:
            covered_norm.append(t)
        else:
            missing_norm.append(t)
    return {
        "required": list(required_topics),
        "covered": covered_norm,
        "missing": missing_norm,
        "complete": not missing_norm,
        "topic_chunk_ids": {t: topic_map.get(t.lower().split()[0], []) for t in required_topics},
    }
