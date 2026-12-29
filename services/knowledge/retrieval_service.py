"""
Hybrid Knowledge Retrieval Service
==================================
Primary factual retrieval engine combining:
  1. Sub-millisecond fast FAQ cache lookup
  2. Native pgvector cosine semantic search
  3. Lexical keyword/BM25-like overlap + verified source & ask_count reranking
  4. Multi-tier retrieval relevance evaluation
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

from retrieval.embedding_service import EmbeddingService
from retrieval.search import SemanticSearchService
from services.knowledge import domain_packs
from services.knowledge.guide_profile import correct_with_vocabulary as guide_profile_corrections
from services.knowledge.guide_profile import profile_query_anchors as guide_profile_anchors
from services.evaluation.retrieval_evaluator import (
    RetrievalConfidenceTier,
    RetrievalEvaluation,
    evaluate_relevance,
)
from storage.database import async_session
from storage.repositories.document_repo import DocumentRepository
from telephony.voice_learning import cache_rag_chunks, get_fast_rag_chunks

logger = logging.getLogger(__name__)


@dataclass
class RetrievedContext:
    chunks: List[Any]
    chunk_texts: List[str]
    scored_chunks: List[Tuple[Any, float]]
    evaluation: RetrievalEvaluation
    cache_hit: bool = False
    evidence: Optional[Any] = None
    topic_chunk_map: Dict[str, List[str]] = field(default_factory=dict)


# Generic CRM anchors; guide-specific anchors come from the tenant's domain packs.
_GENERIC_QUERY_ANCHORS = (
    (("शिकायत", "टिकट", "लोकपाल", "कम्प्लेन", "status", "track", "complaint", "shikayat", "ଅଭିଯୋଗ", "ଟିକେଟ୍", "ସ୍ଥିତି"), "customer complaint grievance ticket status tracking sla 24-48 hours resolution"),
    (("ऑर्डर", "डिलीवरी", "पार्सल", "ट्रैक", "डिस्पैच", "ଅର୍ଡର", "ଡେଲିଭରି"), "order id dispatch card shipment delivery tracking"),
)


class HybridRetrievalService:
    """RAG-first hybrid retriever over tenant-isolated pgvector knowledge documents."""

    def __init__(self, embedding_provider_id: str = "semantic-default") -> None:
        self.embedding_provider_id = embedding_provider_id

    @staticmethod
    def _normalize_acoustic_phonetics(text: str, tenant_id: Optional[str] = None) -> str:
        """Normalizes common telephone acoustic and Whisper mishearings before search."""
        if not text:
            return ""
        t = re.sub(r'(?i)\byou\s+can\s+apply\b', 'who can apply', text)
        t = domain_packs.apply_phonetic_corrections(t, tenant_id)
        t = guide_profile_corrections(t, tenant_id)
        t = re.sub(r'(?i)\bcertificat\w*\b', 'certificate', t)
        return t

    @staticmethod
    def _expand_retrieval_anchors(query: str) -> str:
        """Retrieval-only anchors: bare PAN + indicative/scope caveats."""
        raw = (query or "").strip()
        if not raw:
            return raw
        if raw.casefold() == "pan":
            return "PAN Card services"
        lower = raw.lower()
        if any(
            k in lower
            for k in (
                "indicative",
                "only indicative",
                "general guidance",
                "not confirmed website",
                "scope of this guide",
                "how to use this guide",
            )
        ):
            return f"{raw} scope and how to use this guide indicative general guidance"
        return raw

    @staticmethod
    def _augment_cross_lingual_query(query: str, tenant_id: Optional[str] = None) -> str:
        """Append English semantic anchors for Indic (Hindi/Odia) & Hinglish queries to bridge English embeddings."""
        lower_q = (query or "").lower()
        extras: List[str] = []
        anchors = list(domain_packs.query_anchors(tenant_id)) + list(_GENERIC_QUERY_ANCHORS)
        for triggers, anchor in anchors:
            if anchor and any(t in lower_q for t in triggers):
                extras.append(anchor)
        q_words = set(re.findall(r"[a-z]{4,}", lower_q))
        profile_hits = [
            (sum(1 for t in triggers if t in q_words), anchor)
            for triggers, anchor in guide_profile_anchors(tenant_id)
            if anchor and any(t in q_words for t in triggers)
        ]
        extras.extend(anchor for _score, anchor in sorted(profile_hits, key=lambda h: -h[0])[:2])
        return f"{query} {' '.join(extras)}".strip() if extras else query

    @staticmethod
    def _lexical_overlap(query: str, content: str) -> float:
        q_tokens = {w for w in re.findall(r"[a-zA-Z0-9\u0900-\u097f\u0b00-\u0b7f]{2,}", query.lower())}
        if not q_tokens:
            return 0.0
        c_tokens = {w for w in re.findall(r"[a-zA-Z0-9\u0900-\u097f\u0b00-\u0b7f]{2,}", content.lower())}
        if not c_tokens:
            return 0.0
        return len(q_tokens.intersection(c_tokens)) / len(q_tokens)

    @classmethod
    def hybrid_rerank(
        cls,
        query: str,
        raw_results: List[Tuple[Any, float]],
        preferred_category: Optional[str] = None,
        metadata_filters: Optional[Dict[str, Any]] = None,
        top_k: int = 4,
    ) -> List[Tuple[Any, float]]:
        """
        Blend semantic cosine similarity with keyword overlap, verified authority bonus,
        preferred category affinity, and logarithmic ask_count popularity boost.
        """
        reranked: List[Tuple[Any, float]] = []
        for chunk, sem_score in raw_results:
            content = getattr(chunk, "content", "") or ""
            lex_score = cls._lexical_overlap(query, content)

            meta = {}
            raw_meta = getattr(chunk, "meta_json", None)
            if raw_meta:
                try:
                    meta = json.loads(raw_meta) or {}
                except Exception:
                    meta = {}

            # Exclude unverified unanswered candidate drafts from primary factual answers
            if meta.get("type") == "unanswered_candidate" and meta.get("verified") is False:
                continue

            if metadata_filters:
                if any(str(meta.get(k, "")).lower() != str(v).lower() for k, v in metadata_filters.items()):
                    continue

            ask_count = max(1, int(meta.get("ask_count", 1) or 1))
            faq_boost = min(0.05, 0.015 * math.log1p(ask_count - 1))
            verified_boost = 0.03 if meta.get("verified") is True else 0.0
            cat_boost = (
                0.03
                if preferred_category and str(meta.get("category", "")).lower() == preferred_category.lower()
                else 0.0
            )
            # High-precision Q&A resolution boost
            qa_boost = 0.04 if ("Verified Resolution:" in content and lex_score >= 0.25) else 0.0
            # Scoped organisation-identity boost for government-affiliation queries
            q_lower = query.lower()
            c_lower = content.lower()
            org_query = any(k in q_lower for k in ("government", "affiliated", "connected", "official", "organisation", "organization"))
            org_evidence = any(k in c_lower for k in ("not a government", "not affiliated", "independent", "not directly connected", "authorised", "facilitation"))
            org_boost = 0.12 if (org_query and org_evidence) else 0.0
            # Scope / indicative-guidance boost: keep overview caveats above dedicated service pages
            # when the caller asks whether listed details are only indicative.
            scope_query = any(
                k in q_lower
                for k in ("indicative", "general guidance", "how to use this guide", "scope and how to use")
            )
            scope_evidence = any(
                k in c_lower or k in str(meta.get("section_title") or meta.get("section") or "").lower()
                for k in ("indicative general guidance", "scope and how to use this guide", "important distinction")
            )
            scope_boost = 0.14 if (scope_query and scope_evidence) else 0.0
            # Boost chunks whose section_title directly matches query keywords
            sec_title = str(meta.get("section_title") or meta.get("section") or "").lower()
            q_tokens = {w for w in q_lower.split() if len(w) >= 3}
            t_tokens = {w for w in sec_title.split() if len(w) >= 3}
            title_boost = 0.10 if (q_tokens and t_tokens and q_tokens.intersection(t_tokens)) else 0.0

            hybrid_score = (
                (0.74 * float(sem_score))
                + (0.26 * lex_score)
                + faq_boost
                + verified_boost
                + cat_boost
                + qa_boost
                + org_boost
                + scope_boost
                + title_boost
            )
            reranked.append((chunk, round(min(1.0, hybrid_score), 4)))

        reranked.sort(key=lambda item: item[1], reverse=True)
        return reranked[:top_k]

    async def search(
        self,
        query: str,
        tenant_id: str,
        top_k: int = 4,
        preferred_category: Optional[str] = None,
        strong_threshold: Optional[float] = None,
        partial_threshold: Optional[float] = None,
        use_cache: bool = True,
        session_factory: Optional[Any] = None,
        domain_id: Optional[str] = None,
    ) -> RetrievedContext:
        clean_query = self._normalize_acoustic_phonetics((query or "").strip(), tenant_id)
        clean_query = domain_packs.apply_query_expansions(clean_query, tenant_id)
        clean_query = self._expand_retrieval_anchors(clean_query)
        if not clean_query:
            eval_empty = evaluate_relevance([])
            return RetrievedContext(chunks=[], chunk_texts=[], scored_chunks=[], evaluation=eval_empty)

        strong_th = strong_threshold if strong_threshold is not None else float(os.getenv("RAG_MATCH_THRESHOLD", "0.55"))
        partial_th = partial_threshold if partial_threshold is not None else max(0.34, strong_th - 0.20)

        # Do not fast-cache live transactional or complaint status queries so dynamic CRM status changes are always fresh
        is_live_crm_query = bool(
            preferred_category == "crm_complaint_status"
            or any(kw in clean_query.lower() for kw in ("complaint", "ticket", "status", "cmp/", "ord-", "order", "status of"))
        )

        cache_scope = f"{tenant_id}:{domain_id}" if domain_id is not None else tenant_id
        if use_cache and not is_live_crm_query:
            cached_texts = get_fast_rag_chunks(cache_scope, clean_query)
            if cached_texts:
                synthetic_scored = [
                    (SimpleNamespace(content=t, meta_json=json.dumps({"verified": True, "cached": True})), 0.92)
                    for t in cached_texts[:top_k]
                ]
                eval_cached = evaluate_relevance(synthetic_scored, strong_threshold=strong_th, partial_threshold=partial_th)
                return RetrievedContext(
                    chunks=[c for c, _ in synthetic_scored],
                    chunk_texts=list(cached_texts[:top_k]),
                    scored_chunks=synthetic_scored,
                    evaluation=eval_cached,
                    cache_hit=True,
                )

        scored_chunks: List[Tuple[Any, float]] = []
        search_query = self._augment_cross_lingual_query(clean_query, tenant_id)
        db_factory = session_factory or async_session
        try:
            async with db_factory() as session:
                doc_repo = DocumentRepository(session)
                emb_service = EmbeddingService(provider_id=self.embedding_provider_id)
                search_service = SemanticSearchService(doc_repo=doc_repo, embedding_service=emb_service)

                # Multi-Query Fusion: Search with both augmented query and raw query
                pool_size = max(top_k * 4, 16)
                raw_results_map: Dict[Any, Tuple[Any, float]] = {}

                # 1. Augmented Cross-Lingual Query
                aug_results = await search_service.search(
                    tenant_id=tenant_id,
                    query=search_query,
                    top_k=pool_size,
                    domain_id=domain_id,
                )
                for c, s in aug_results:
                    c_id = getattr(c, "id", None) or str(getattr(c, "content", ""))[:64]
                    raw_results_map[c_id] = (c, float(s))

                # 2. Raw User Query (for exact literal terms)
                if search_query != clean_query:
                    raw_direct = await search_service.search(
                        tenant_id=tenant_id,
                        query=clean_query,
                        top_k=pool_size,
                        domain_id=domain_id,
                    )
                    for c, s in raw_direct:
                        c_id = getattr(c, "id", None) or str(getattr(c, "content", ""))[:64]
                        if c_id not in raw_results_map or float(s) > raw_results_map[c_id][1]:
                            raw_results_map[c_id] = (c, float(s))

                # 3. Optional cross-lingual query translation (feature-flagged; Odia/Hindi only)
                rerank_query = clean_query
                xlat_enabled = os.getenv("RETRIEVAL_QUERY_TRANSLATION_ENABLED", "false").strip().lower() in (
                    "1", "true", "yes", "on",
                )
                if xlat_enabled:
                    try:
                        from services.conversation.multilang_ivr import translate_query_for_retrieval

                        translated_q = await translate_query_for_retrieval(clean_query)
                        if translated_q and translated_q != clean_query:
                            rerank_query = translated_q
                            xlat_hits = await search_service.search(
                                tenant_id=tenant_id,
                                query=translated_q,
                                top_k=pool_size,
                                domain_id=domain_id,
                            )
                            for c, s in xlat_hits:
                                c_id = getattr(c, "id", None) or str(getattr(c, "content", ""))[:64]
                                if c_id not in raw_results_map or float(s) > raw_results_map[c_id][1]:
                                    raw_results_map[c_id] = (c, float(s))
                    except Exception as xlat_exc:
                        logger.debug(f"[HybridRetrieval] query translation skipped: {xlat_exc}")

                combined_raw = list(raw_results_map.values())

                # Compound coverage: independently retrieve for each detected service topic
                # so an overview name-drop cannot satisfy a second topic.
                try:
                    from services.knowledge.compound_retrieval import topic_subqueries

                    topic_pairs = [
                        (t, sq)
                        for t, sq in topic_subqueries(clean_query)
                        if t != "all"
                    ]
                except Exception:
                    topic_pairs = []
                if len(topic_pairs) >= 2:
                    for _topic, sub_q in topic_pairs:
                        sub_aug = self._augment_cross_lingual_query(sub_q, tenant_id)
                        sub_hits = await search_service.search(
                            tenant_id=tenant_id,
                            query=sub_aug,
                            top_k=max(top_k, 6),
                            domain_id=domain_id,
                        )
                        for c, s in sub_hits:
                            c_id = getattr(c, "id", None) or str(getattr(c, "content", ""))[:64]
                            if c_id not in raw_results_map or float(s) > raw_results_map[c_id][1]:
                                raw_results_map[c_id] = (c, float(s))
                    combined_raw = list(raw_results_map.values())

                local_scored = self.hybrid_rerank(
                    query=clean_query,
                    raw_results=combined_raw,
                    preferred_category=preferred_category,
                    top_k=top_k,
                )

                # Optional OpenRouter second-stage reranking (feature-flagged, falls back cleanly)
                scored_chunks = local_scored
                if combined_raw:
                    try:
                        from services.knowledge.openrouter_reranker import (
                            is_openrouter_rerank_enabled,
                            rerank_candidates_openrouter,
                        )

                        if is_openrouter_rerank_enabled():
                            candidate_pool = sorted(combined_raw, key=lambda item: item[1], reverse=True)[:pool_size]
                            or_reranked = await rerank_candidates_openrouter(
                                rerank_query,
                                candidate_pool,
                                top_k=top_k,
                            )
                            if or_reranked:
                                scored_chunks = or_reranked
                    except Exception as rerank_exc:
                        logger.debug(f"[HybridRetrieval] OpenRouter rerank skipped: {rerank_exc}")
        except Exception as exc:
            logger.debug(f"[HybridRetrieval] DB/pgvector search skipped cleanly: {exc}")
            scored_chunks = []

        eval_res = evaluate_relevance(scored_chunks, strong_threshold=strong_th, partial_threshold=partial_th)
        chunk_objs = [c for c, s in scored_chunks if s >= partial_th]
        chunk_texts = [getattr(c, "content", "") for c in chunk_objs if getattr(c, "content", "")]

        if use_cache and not is_live_crm_query and chunk_texts and eval_res.tier == RetrievalConfidenceTier.STRONG:
            cache_rag_chunks(cache_scope, clean_query, chunk_texts)

        # Evidence decision for later answer-generation abstention (Task 21321+).
        evidence = None
        topic_chunk_map: Dict[str, List[str]] = {}
        try:
            from services.knowledge.evidence_acceptance import (
                accept_evidence,
                chunk_id_of,
                detect_query_services,
                query_requests_unsupported_fact,
            )

            unsupported = query_requests_unsupported_fact(clean_query)
            guide_sufficient: Any = False if unsupported else True
            # Ambiguous ultra-short queries without a service cue → insufficient.
            services = detect_query_services(clean_query)
            if not services and len(clean_query.split()) <= 4 and not unsupported:
                guide_sufficient = False
            evidence = accept_evidence(
                clean_query,
                scored_chunks,
                guide_sufficient=guide_sufficient,
            )
            for svc in services:
                topic_chunk_map[svc] = [
                    cid
                    for c, _s in scored_chunks
                    for cid in [chunk_id_of(c)]
                    if cid
                    and svc
                    in (
                        str(getattr(c, "meta_json", "") or "")
                        + " "
                        + str(getattr(c, "content", "") or "")
                    ).lower()
                ]
        except Exception as exc:
            logger.debug(f"[HybridRetrieval] evidence acceptance skipped: {exc}")

        return RetrievedContext(
            chunks=chunk_objs,
            chunk_texts=chunk_texts,
            scored_chunks=scored_chunks,
            evaluation=eval_res,
            cache_hit=False,
            evidence=evidence,
            topic_chunk_map=topic_chunk_map,
        )

