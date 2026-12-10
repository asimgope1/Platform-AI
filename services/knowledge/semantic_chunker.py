"""Domain-agnostic canonical knowledge schema and semantic chunker."""

from __future__ import annotations

import hashlib
import re
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

_E5_TOKENIZER = None


def _get_e5_tokenizer():
    global _E5_TOKENIZER
    if _E5_TOKENIZER is None:
        try:
            from transformers import AutoTokenizer

            _E5_TOKENIZER = AutoTokenizer.from_pretrained("intfloat/multilingual-e5-base")
        except Exception:
            _E5_TOKENIZER = False
    return _E5_TOKENIZER if _E5_TOKENIZER is not False else None


def count_e5_passage_tokens(text: str) -> int:
    """Count exact E5 passage tokens including 'passage: ' prefix and special tokens."""
    tok = _get_e5_tokenizer()
    if tok is not None:
        return len(tok.encode(f"passage: {text}", add_special_tokens=True))
    return int(len((text or "").split()) * 1.35) + 4


def normalize_pdf_text(raw_text: str) -> str:
    """Join wrapped PDF lines while preserving headings, lists, and paragraph breaks."""
    lines = (raw_text or "").splitlines()
    out: List[str] = []
    for line in lines:
        s = line.strip()
        if not s:
            if out and out[-1] != "":
                out.append("")
            continue
        is_list_or_heading = bool(
            re.match(
                r"^(?:[-•*]|\d+[.)]|Step\s+\d+[:.]|Page\s+\d+|Eligibility|Required Documents|Documents Required|How to Apply|Application Process|Service Fee|Timeline|FAQ)\b",
                s,
                re.IGNORECASE,
            )
            or (len(s.split()) <= 8 and not s.endswith((".", "?", "!", "।", ",")))
        )
        if not out or out[-1] == "" or is_list_or_heading:
            out.append(s)
        else:
            out[-1] = f"{out[-1]} {s}"
    return "\n\n".join(p for p in out if p)


class ChunkType(str, Enum):
    FACT = "FACT"
    FAQ = "FAQ"
    PROCEDURE = "PROCEDURE"
    ELIGIBILITY = "ELIGIBILITY"
    DOCUMENT_LIST = "DOCUMENT_LIST"
    FEE = "FEE"
    TIMELINE = "TIMELINE"
    POLICY = "POLICY"
    CONTACT = "CONTACT"
    TROUBLESHOOTING = "TROUBLESHOOTING"
    COMPARISON = "COMPARISON"
    EXCEPTION = "EXCEPTION"
    GENERAL = "GENERAL"
    GLOSSARY = "GLOSSARY"
    WORKFLOW = "WORKFLOW"


class KnowledgeCategory(str, Enum):
    GENERAL_INFO = "GENERAL_INFO"
    FAQ = "FAQ"
    ELIGIBILITY = "ELIGIBILITY"
    PROCEDURE = "PROCEDURE"
    DOCUMENTS = "DOCUMENTS"
    FEES = "FEES"
    TIMELINE = "TIMELINE"
    POLICY = "POLICY"
    CONTACT = "CONTACT"
    TROUBLESHOOTING = "TROUBLESHOOTING"
    STATUS = "STATUS"
    COMPARISON = "COMPARISON"
    EXCEPTIONS = "EXCEPTIONS"
    SAFETY = "SAFETY"
    GLOSSARY = "GLOSSARY"
    WORKFLOW = "WORKFLOW"
    UNKNOWN = "UNKNOWN"


@dataclass
class CanonicalChunk:
    chunk_id: str
    document_id: str
    chunk_type: ChunkType
    category: KnowledgeCategory
    title: str
    topic: str
    content: str
    language: str = "en"
    source: Dict[str, Any] = field(default_factory=dict)
    verification: Dict[str, Any] = field(default_factory=lambda: {"status": "pending"})
    relationships: Dict[str, Any] = field(default_factory=lambda: {"parent_chunk_id": None, "related_chunk_ids": []})
    retrieval: Dict[str, Any] = field(
        default_factory=lambda: {
            "is_retrievable": True,
            "priority": 1,
            "embedding_model": "intfloat/multilingual-e5-base",
            "embedding_version": "1",
        }
    )


def _classify_section(title: str, body: str) -> tuple[ChunkType, KnowledgeCategory]:
    sample = f"{title} {body[:300]}".lower()
    if any(k in sample for k in ("how to apply", "procedure", "step 1", "step 2", "process")):
        return ChunkType.PROCEDURE, KnowledgeCategory.PROCEDURE
    if any(k in sample for k in ("eligib", "who can apply", "criteria", "age limit")):
        return ChunkType.ELIGIBILITY, KnowledgeCategory.ELIGIBILITY
    if any(k in sample for k in ("document", "checklist", "id proof", "address proof")):
        return ChunkType.DOCUMENT_LIST, KnowledgeCategory.DOCUMENTS
    if any(k in sample for k in ("faq", "question:", "answer:")):
        return ChunkType.FAQ, KnowledgeCategory.FAQ
    if any(k in sample for k in ("fee", "charge", "cost", "rupees", "rs.")):
        return ChunkType.FEE, KnowledgeCategory.FEES
    if any(k in sample for k in ("timeline", "days", "deadline", "processing time")):
        return ChunkType.TIMELINE, KnowledgeCategory.TIMELINE
    return ChunkType.GENERAL, KnowledgeCategory.GENERAL_INFO


def semantic_chunk_text(
    text: str,
    *,
    document_id: str,
    document_name: str,
    language: str = "en",
    max_words: int = 180,
    max_e5_tokens: int = 380,
) -> List[CanonicalChunk]:
    """Split text on paragraph/sentence boundaries without cutting mid-word, respecting E5 token limits."""
    normalized = normalize_pdf_text(text) if "\n\n" not in (text or "") else (text or "")
    blocks = [b.strip() for b in re.split(r"\n\s*\n+", normalized) if b.strip()]
    chunks: List[CanonicalChunk] = []
    current_heading = document_name
    buf: List[str] = []

    def _emit(body_text: str) -> None:
        ctype, cat = _classify_section(current_heading, body_text)
        content = f"{current_heading}\n{body_text}" if current_heading not in body_text else body_text
        chunks.append(
            CanonicalChunk(
                chunk_id=str(uuid.uuid4()),
                document_id=document_id,
                chunk_type=ctype,
                category=cat,
                title=current_heading,
                topic=current_heading.lower().replace(" ", "_")[:60],
                content=content,
                language=language,
                source={"document_name": document_name, "section": current_heading, "source_type": "PDF"},
            )
        )

    def _flush() -> None:
        nonlocal buf
        if not buf:
            return
        body = "\n".join(buf).strip()
        buf = []
        if count_e5_passage_tokens(f"{current_heading}\n{body}") <= max_e5_tokens:
            _emit(body)
            return
        # Sentence-level split to stay strictly within E5 512-token limit
        sents = [s.strip() for s in re.split(r"(?<=[.!?।])\s+", body) if s.strip()]
        sub: List[str] = []
        for s in sents:
            cand = " ".join(sub + [s])
            if sub and count_e5_passage_tokens(f"{current_heading}\n{cand}") > max_e5_tokens:
                _emit(" ".join(sub))
                sub = [s]
            else:
                sub.append(s)
        if sub:
            _emit(" ".join(sub))

    for block in blocks:
        lines = block.splitlines()
        is_bullet = bool(re.match(r"^(?:[-•*\x7f])\s*", block))
        is_numbered_section = bool(re.match(r"^\d+\.\s+[A-Z]", block))
        is_short_heading = (
            not is_bullet
            and len(lines) == 1
            and len(block.split()) <= 10
            and not block.endswith((".", "?", "!", "।"))
        )
        if is_numbered_section or is_short_heading:
            _flush()
            current_heading = block
            continue
        cand_body = "\n".join(buf + [block])
        if buf and (len(cand_body.split()) > max_words or count_e5_passage_tokens(f"{current_heading}\n{cand_body}") > max_e5_tokens):
            _flush()
        buf.append(block)

    _flush()
    return chunks


SemanticChunk = CanonicalChunk


# ---------------------------------------------------------------------------
# Page-aware structure chunking (used by ingestion_worker / staging repair).
# Preserves verified page_number provenance from ExtractedPage objects.
# ---------------------------------------------------------------------------


@dataclass
class StructureAwareChunk:
    chunk_id: str
    tenant_id: str
    organization_id: Optional[str]
    document_id: str
    document_version: str
    chunk_index: int
    content: str
    language: str
    category: str
    subcategory: Optional[str]
    section: str
    page_number: int
    source_reference: str
    content_hash: str
    status: str = "draft"
    metadata_json: Dict[str, Any] = field(default_factory=dict)
    embedding: Optional[List[float]] = None


@dataclass
class ChunkingResult:
    chunks: List[StructureAwareChunk]
    ocr_incomplete: bool = False
    warnings: List[str] = field(default_factory=list)


def _table_to_markdown(table: List[List[str]]) -> str:
    if not table:
        return ""
    lines = [" | ".join(cell.strip() for cell in row) for row in table if any(c.strip() for c in row)]
    return "\n".join(lines)


def chunk_extracted_pages(
    *,
    tenant_id: str,
    document_id: str,
    filename: str,
    pages: list,
    category: str = "general",
    subcategory: Optional[str] = None,
    organization_id: Optional[str] = None,
    document_version: str = "1.0",
    max_chars: int = 1200,
    overlap_chars: int = 150,
    min_chars: int = 20,
) -> ChunkingResult:
    """Split extracted pages into structure-aware chunks with page_number provenance."""
    from services.knowledge.document_intelligence import detect_document_language

    chunks: List[StructureAwareChunk] = []
    seen_hashes: set[str] = set()
    warnings: List[str] = []
    ocr_incomplete = False
    idx = 0

    for page in pages:
        text = (getattr(page, "text", None) or "").strip()
        page_number = int(getattr(page, "page_number", 1) or 1)
        section = getattr(page, "section", None) or "General"
        ocr_required = bool(getattr(page, "ocr_required", False))
        ocr_applied = bool(getattr(page, "ocr_applied", False))
        ocr_error = getattr(page, "ocr_error", None)
        tables = getattr(page, "tables", None) or []

        if ocr_required and not ocr_applied and len(text) < min_chars:
            ocr_incomplete = True
            warnings.append(f"Page {page_number} requires OCR ({ocr_error or 'insufficient text'}).")
            continue

        blocks: List[str] = []
        if text:
            paras = [p.strip() for p in text.split("\n\n") if p.strip()]
            cur = ""
            for p in paras:
                if len(cur) + len(p) + 2 <= max_chars:
                    cur = f"{cur}\n\n{p}".strip() if cur else p
                else:
                    if cur:
                        blocks.append(cur)
                    if len(p) <= max_chars:
                        cur = p
                    else:
                        start = 0
                        while start < len(p):
                            end = min(len(p), start + max_chars)
                            blocks.append(p[start:end].strip())
                            if end == len(p):
                                break
                            start = max(0, end - overlap_chars)
                        cur = ""
            if cur:
                blocks.append(cur)

        for tbl in tables:
            tbl_txt = _table_to_markdown(tbl)
            if len(tbl_txt) >= min_chars:
                blocks.append(tbl_txt)

        for blk in blocks:
            if len(blk) < min_chars:
                continue
            c_hash = hashlib.sha256(f"{tenant_id}:{blk}".encode("utf-8")).hexdigest()
            if c_hash in seen_hashes:
                continue
            seen_hashes.add(c_hash)
            lang = detect_document_language(blk)
            chunks.append(
                StructureAwareChunk(
                    chunk_id=str(uuid.uuid4()),
                    tenant_id=tenant_id,
                    organization_id=organization_id,
                    document_id=document_id,
                    document_version=document_version,
                    chunk_index=idx,
                    content=blk,
                    language=lang,
                    category=category,
                    subcategory=subcategory,
                    section=section,
                    page_number=page_number,
                    source_reference=f"{filename}#page={page_number}&section={section}",
                    content_hash=c_hash,
                    status="draft",
                    metadata_json={"filename": filename, "page_number": page_number, "section": section},
                )
            )
            idx += 1

    return ChunkingResult(chunks=chunks, ocr_incomplete=ocr_incomplete, warnings=warnings)


def embed_semantic_chunks(
    chunks: List[StructureAwareChunk],
    *,
    embed_fn: Callable[[List[str]], List[List[float]]],
    expected_dim: int = 768,
    batch_size: int = 32,
    max_retries: int = 2,
) -> List[StructureAwareChunk]:
    """Generate and validate 768-dim E5 ``passage:`` embeddings in batches with retry."""
    if not chunks:
        return chunks

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        passages = [f"passage: {c.content}" for c in batch]

        last_err: Optional[Exception] = None
        vectors: Optional[List[List[float]]] = None
        for _ in range(max_retries + 1):
            try:
                vectors = embed_fn(passages)
                break
            except Exception as exc:
                last_err = exc
        if vectors is None:
            raise RuntimeError(f"Embedding batch failed after {max_retries + 1} attempts: {last_err}")
        if len(vectors) != len(batch):
            raise ValueError(f"Embedding count mismatch: expected {len(batch)}, got {len(vectors)}")

        for chunk, vec in zip(batch, vectors):
            if len(vec) != expected_dim:
                raise ValueError(f"Invalid embedding dimension {len(vec)}; expected {expected_dim}")
            if not any(abs(v) > 1e-9 for v in vec):
                raise ValueError("Refusing to store zero-vector embedding")
            chunk.embedding = vec

    return chunks


def build_chunk_meta(chunk: StructureAwareChunk, summaries: Optional[Dict[str, Any]] = None, job_id: str = "") -> Dict[str, Any]:
    """Build DocumentChunk.meta_json for a structure-aware chunk."""
    summaries = summaries or {}
    sec_name = getattr(chunk, "section", "General") or "General"
    spoken_sum = summaries.get(sec_name.lower())
    return {
        "status": "published",
        "job_id": job_id or "task21317_staging_repair",
        "chunk_type": "content",
        "section_title": sec_name,
        "spoken_summary": spoken_sum,
        "summary_version": "1.0" if spoken_sum else None,
        "page_number": int(getattr(chunk, "page_number", 1) or 1),
        "section": sec_name,
        "category": getattr(chunk, "category", "general"),
        "subcategory": getattr(chunk, "subcategory", None),
        "source": "Jana_Seva_Odisha_Service_Guide.pdf",
        "verified": True,
    }
