"""Phase 4: Universal Structure-Aware Semantic Chunking & E5 Embedding Pipeline."""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from services.knowledge.document_intelligence import ExtractedPage, detect_document_language


@dataclass
class SemanticChunk:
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
    metadata_json: dict[str, Any] = field(default_factory=dict)
    embedding: Optional[list[float]] = None


@dataclass
class ChunkingResult:
    chunks: list[SemanticChunk]
    ocr_incomplete: bool = False
    warnings: list[str] = field(default_factory=list)


def _table_to_markdown(table: list[list[str]]) -> str:
    if not table:
        return ""
    lines = [" | ".join(cell.strip() for cell in row) for row in table if any(c.strip() for c in row)]
    return "\n".join(lines)


def chunk_extracted_pages(
    *,
    tenant_id: str,
    document_id: str,
    filename: str,
    pages: list[ExtractedPage],
    category: str = "general",
    subcategory: Optional[str] = None,
    organization_id: Optional[str] = None,
    document_version: str = "1.0",
    max_chars: int = 1200,
    overlap_chars: int = 150,
    min_chars: int = 20,
) -> ChunkingResult:
    """Split extracted pages into structure-aware, deduplicated semantic chunks."""
    chunks: list[SemanticChunk] = []
    seen_hashes: set[str] = set()
    warnings: list[str] = []
    ocr_incomplete = False
    idx = 0

    for page in pages:
        text = (page.text or "").strip()
        if page.ocr_required and not page.ocr_applied and len(text) < min_chars:
            ocr_incomplete = True
            warnings.append(f"Page {page.page_number} requires OCR ({page.ocr_error or 'insufficient text'}).")
            continue

        blocks: list[str] = []
        if text:
            # Split by paragraph boundaries while keeping logical sections together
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
                        # Sliding window with overlap for oversized paragraphs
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

        # Preserve tables intact as dedicated blocks
        for tbl in page.tables:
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
                SemanticChunk(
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
                    section=page.section,
                    page_number=page.page_number,
                    source_reference=f"{filename}#page={page.page_number}&section={page.section}",
                    content_hash=c_hash,
                    status="draft",
                    metadata_json={"filename": filename, "page_number": page.page_number, "section": page.section},
                )
            )
            idx += 1

    return ChunkingResult(chunks=chunks, ocr_incomplete=ocr_incomplete, warnings=warnings)


def embed_semantic_chunks(
    chunks: list[SemanticChunk],
    *,
    embed_fn: Callable[[list[str]], list[list[float]]],
    expected_dim: int = 768,
    batch_size: int = 32,
    max_retries: int = 2,
) -> list[SemanticChunk]:
    """Generate and validate 768-dim E5 'passage:' embeddings in batches with retry."""
    if not chunks:
        return chunks

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        passages = [f"passage: {c.content}" for c in batch]

        last_err: Optional[Exception] = None
        vectors: Optional[list[list[float]]] = None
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
