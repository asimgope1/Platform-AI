"""In-memory guide context and size-aware context selection for Gemma IVR answers.

The guide for each tenant is assembled once from its published chunks (overlap removed, learned
call content excluded), split into sections and cached in memory until the next ingestion.

For each turn ``select_context`` decides what Gemma sees, based on the model's context window:

* ``full``      the whole guide fits the budget; it goes into the stable system prefix so the
                LLM server can reuse its prompt cache across calls and languages.
* ``sections``  the guide is too large; the best-matching whole sections (from retrieval) are
                sent with the turn, and the stable prefix carries only a short guide map.
* ``none``      nothing usable; callers fall back to top-k RAG.
"""
from __future__ import annotations

import hashlib
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

# Document sources that are learned or derived content, not the uploaded guide itself.
NON_GUIDE_SOURCE_TYPES = ("voice_call", "candidate_draft", "gemma_trained_chunk")

DEFAULT_CONTEXT_TOKENS = 4096
INSTRUCTION_RESERVE_TOKENS = 350
TURN_RESERVE_TOKENS = 350  # recent history + caller question(s)
OUTPUT_RESERVE_TOKENS = 200
SAFETY_MARGIN = 0.10
GUIDE_CACHE_TTL_SECONDS = 1800.0


@dataclass
class GuideSection:
    title: str
    text: str
    document_title: str
    tokens: int
    chunk_ids: set = field(default_factory=set)


@dataclass
class GuideDocument:
    tenant_id: str
    text: str
    sections: List[GuideSection]
    version: str
    tokens: int
    chunk_count: int
    document_titles: List[str]
    loaded_at: float = field(default_factory=time.monotonic)

    def guide_map(self, helpline_name: str = "", max_chars: int = 1200) -> str:
        titles: List[str] = []
        seen: set = {t.lower() for t in self.document_titles}
        for sec in self.sections:
            key = sec.title.lower()
            if key not in seen:
                seen.add(key)
                titles.append(sec.title)
        name = helpline_name or (self.document_titles[0] if self.document_titles else "the helpline")
        out = f"Guide: {name}\nSections: " + "; ".join(titles)
        return out[:max_chars]


@dataclass
class ContextSelection:
    mode: str  # "full" | "sections" | "none"
    system_context: str = ""
    turn_context: str = ""
    section_titles: List[str] = field(default_factory=list)
    context_tokens: int = 0
    budget_tokens: int = 0
    guide_version: str = ""


_GUIDES: Dict[str, GuideDocument] = {}


def estimate_tokens(text: str) -> int:
    """Cheap token estimate: ~4 chars/token for Latin text, ~1.5 for Indic scripts."""
    if not text:
        return 0
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    ascii_chars = len(text) - non_ascii
    return int(ascii_chars / 3.6 + non_ascii / 1.5) + 1


def model_context_tokens(model_alias: str) -> int:
    override = os.getenv("IVR_LLM_CONTEXT_TOKENS", "").strip()
    if override.isdigit():
        return int(override)
    try:
        from providers.registry import provider_registry

        meta = provider_registry.get_model_metadata(model_alias)
        if getattr(meta, "context_tokens", None):
            return int(meta.context_tokens)
    except Exception:  # noqa: BLE001
        pass
    return DEFAULT_CONTEXT_TOKENS


def guide_budget_tokens(model_alias: str) -> int:
    ctx = model_context_tokens(model_alias)
    usable = int(ctx * (1.0 - SAFETY_MARGIN))
    return max(512, usable - INSTRUCTION_RESERVE_TOKENS - TURN_RESERVE_TOKENS - OUTPUT_RESERVE_TOKENS)


def _strip_overlap(prev: str, nxt: str, max_overlap: int = 400) -> str:
    """Remove the prefix of ``nxt`` that repeats the end of ``prev`` (chunker overlap)."""
    limit = min(max_overlap, len(prev), len(nxt))
    for size in range(limit, 15, -1):
        if prev.endswith(nxt[:size]):
            return nxt[size:]
    return nxt


def _hard_cap_chars() -> int:
    try:
        return max(4000, int(os.getenv("IVR_FULL_GUIDE_CONTEXT_CHARS", "60000")))
    except ValueError:
        return 60000


def build_guide_document(tenant_id: str, rows: Sequence[Any]) -> Optional[GuideDocument]:
    """Build a GuideDocument from ordered (doc_title, chunk_id, chunk_index, content) rows."""
    from services.knowledge.section_summary import split_text_sections

    by_doc: Dict[str, List[Any]] = {}
    order: List[str] = []
    for row in rows:
        doc_title = str(row[0] or "Guide")
        if doc_title not in by_doc:
            by_doc[doc_title] = []
            order.append(doc_title)
        by_doc[doc_title].append(row)

    sections: List[GuideSection] = []
    doc_texts: List[str] = []
    hasher = hashlib.sha1()
    cap = _hard_cap_chars()
    total_chars = 0
    for doc_title in order:
        parts: List[str] = []
        spans: List[tuple] = []  # (start, end, chunk_id) offsets inside the document text
        cursor = 0
        prev = ""
        for _title, chunk_id, _idx, content in by_doc[doc_title]:
            content = (content or "").strip("\n")
            if not content.strip():
                continue
            piece = _strip_overlap(prev, content) if prev else content
            joiner = "" if (prev and piece is not content) else ("\n" if parts else "")
            parts.append(joiner + piece)
            start = cursor
            cursor += len(joiner) + len(piece)
            spans.append((start, cursor, str(chunk_id)))
            prev = content
            hasher.update(f"{chunk_id}:{len(content)};".encode())
        text = "".join(parts).strip()
        if not text:
            continue
        if total_chars + len(text) > cap:
            text = text[: max(0, cap - total_chars)].rstrip()
            if not text:
                break
        total_chars += len(text)
        doc_texts.append(f"[{doc_title}]\n{text}")

        offset = 0
        for sec_title, body in split_text_sections(text, default_title=doc_title):
            pos = text.find(body[:80], offset)
            if pos < 0:
                pos = offset
            end = pos + len(body)
            offset = max(offset, end - 1)
            chunk_ids = {cid for (s, e, cid) in spans if s < end and e > pos}
            sections.append(
                GuideSection(
                    title=sec_title,
                    text=body,
                    document_title=doc_title,
                    tokens=estimate_tokens(body),
                    chunk_ids=chunk_ids,
                )
            )

    full_text = "\n\n".join(doc_texts).strip()
    if not full_text:
        return None
    return GuideDocument(
        tenant_id=tenant_id,
        text=full_text,
        sections=sections,
        version=hasher.hexdigest()[:16],
        tokens=estimate_tokens(full_text),
        chunk_count=len(rows),
        document_titles=order,
    )


async def _fetch_rows(tenant_id: str, session_factory: Optional[Any]) -> List[Any]:
    from sqlalchemy import select

    from storage.database import async_session
    from storage.models.document import Document, DocumentChunk

    stmt = (
        select(Document.title, DocumentChunk.id, DocumentChunk.chunk_index, DocumentChunk.content)
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(
            DocumentChunk.tenant_id == tenant_id,
            Document.tenant_id == tenant_id,
            Document.source_type.notin_(NON_GUIDE_SOURCE_TYPES),
        )
        .order_by(Document.created_at, Document.title, DocumentChunk.chunk_index)
    )

    async def _run(session):  # type: ignore[no-untyped-def]
        return (await session.execute(stmt)).all()

    if session_factory is not None:
        try:
            maybe = session_factory() if callable(session_factory) else session_factory
            if hasattr(maybe, "__aiter__"):
                async for sess in maybe:
                    return await _run(sess)
            elif hasattr(maybe, "execute"):
                return await _run(maybe)
            elif hasattr(maybe, "__aenter__"):
                async with maybe as sess:
                    return await _run(sess)
        except Exception:  # noqa: BLE001
            pass
    async with async_session() as session:
        return await _run(session)


async def get_guide(
    tenant_id: str,
    *,
    session_factory: Optional[Any] = None,
    force_reload: bool = False,
) -> Optional[GuideDocument]:
    tenant_id = (tenant_id or "").strip()
    if not tenant_id:
        return None
    cached = _GUIDES.get(tenant_id)
    if cached and not force_reload and (time.monotonic() - cached.loaded_at) < GUIDE_CACHE_TTL_SECONDS:
        return cached
    try:
        rows = await _fetch_rows(tenant_id, session_factory)
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"[GuideContext] Guide load failed for tenant {tenant_id}: {exc}")
        return cached
    guide = build_guide_document(tenant_id, rows)
    if guide is None:
        _GUIDES.pop(tenant_id, None)
        return None
    _GUIDES[tenant_id] = guide
    logger.info(
        f"[GuideContext] Guide cached tenant={tenant_id} version={guide.version} "
        f"chunks={guide.chunk_count} sections={len(guide.sections)} tokens~{guide.tokens}"
    )
    return guide


def invalidate_guide(tenant_id: Optional[str] = None) -> None:
    if tenant_id:
        _GUIDES.pop(tenant_id, None)
    else:
        _GUIDES.clear()


def _retrieved_chunk_ids(retrieved: Any) -> List[str]:
    ids: List[str] = []
    for ch in list(getattr(retrieved, "chunks", []) or []):
        cid = getattr(ch, "id", None)
        if cid is not None:
            ids.append(str(cid))
    return ids


def rank_sections(guide: GuideDocument, retrieved: Any = None, question: str = "") -> List[GuideSection]:
    """Order guide sections by relevance: retrieved chunk hits first, then text/keyword overlap."""
    import re

    scores: Dict[int, float] = {}
    ids = _retrieved_chunk_ids(retrieved)
    for rank, cid in enumerate(ids):
        for i, sec in enumerate(guide.sections):
            if cid in sec.chunk_ids:
                scores[i] = scores.get(i, 0.0) + 10.0 / (rank + 1)
    for text in list(getattr(retrieved, "chunk_texts", []) or [])[:6]:
        probe = (text or "").strip()[:120]
        if len(probe) < 30:
            continue
        for i, sec in enumerate(guide.sections):
            if probe in sec.text:
                scores[i] = scores.get(i, 0.0) + 5.0
    q_tokens = {w for w in re.findall(r"\w{3,}", (question or "").lower())}
    if q_tokens:
        for i, sec in enumerate(guide.sections):
            title_tokens = set(re.findall(r"\w{3,}", sec.title.lower()))
            overlap = len(q_tokens & title_tokens)
            if overlap:
                scores[i] = scores.get(i, 0.0) + 3.0 * overlap
    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return [guide.sections[i] for i, _ in ordered]


def select_context(
    guide: Optional[GuideDocument],
    *,
    model_alias: str,
    retrieved: Any = None,
    question: str = "",
    helpline_name: str = "",
    max_sections: int = 3,
) -> ContextSelection:
    budget = guide_budget_tokens(model_alias)
    if guide is None:
        return ContextSelection(mode="none", budget_tokens=budget)
    if guide.tokens <= budget:
        return ContextSelection(
            mode="full",
            system_context=guide.text,
            context_tokens=guide.tokens,
            budget_tokens=budget,
            guide_version=guide.version,
            section_titles=[s.title for s in guide.sections],
        )

    guide_map = guide.guide_map(helpline_name)
    remaining = budget - estimate_tokens(guide_map)
    picked: List[GuideSection] = []
    blocks: List[str] = []
    used = 0
    for sec in rank_sections(guide, retrieved, question)[: max_sections * 2]:
        if len(picked) >= max_sections or remaining - used < 150:
            break
        body = sec.text
        if sec.tokens > remaining - used:
            # Keep the head of an oversized section rather than dropping it.
            body = body[: int((remaining - used) * 3.6)].rstrip()
        blocks.append(f"[{sec.title}]\n{body}")
        picked.append(sec)
        used += estimate_tokens(body)
    if not picked:
        return ContextSelection(mode="none", budget_tokens=budget, guide_version=guide.version, system_context=guide_map)
    return ContextSelection(
        mode="sections",
        system_context=guide_map,
        turn_context="\n\n".join(blocks),
        section_titles=[s.title for s in picked],
        context_tokens=estimate_tokens(guide_map) + used,
        budget_tokens=budget,
        guide_version=guide.version,
    )
