#!/usr/bin/env python3
"""Re-chunk an already-ingested document with the structure-aware chunker.

Use when the original upload is no longer on disk (or after a chunker improvement).
Page text is reconstructed from the stored sliding-window chunks (their 150-char overlaps are
merged back together), then re-chunked per section, re-embedded with the E5 ``passage:`` prefix
and swapped in atomically. Learned/episode chunks that belong to other documents are untouched.

    python scripts/rechunk_document.py --title "Bhoomi_Krishi"          # dry run: show new chunks
    python scripts/rechunk_document.py --title "Bhoomi_Krishi" --apply   # write to the DB
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from collections import OrderedDict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def merge_overlapping(parts: list[str], max_overlap: int = 400, min_overlap: int = 10) -> str:
    """Join sequential sliding-window chunks, removing the duplicated overlap between neighbours."""
    out = parts[0]
    for nxt in parts[1:]:
        k = 0
        for n in range(min(len(out), len(nxt), max_overlap), min_overlap - 1, -1):
            if out.endswith(nxt[:n]):
                k = n
                break
        out = out + nxt[k:] if k else f"{out}\n\n{nxt}"
    return out


def reconstruct_pages(rows) -> "OrderedDict[int, str]":
    by_page: "OrderedDict[int, list[str]]" = OrderedDict()
    for r in sorted(rows, key=lambda r: r.chunk_index):
        try:
            meta = json.loads(r.meta_json or "{}")
        except Exception:
            meta = {}
        by_page.setdefault(int(meta.get("page_number", 1) or 1), []).append(r.content)
    return OrderedDict((pn, merge_overlapping(parts)) for pn, parts in sorted(by_page.items()))


async def run(title: str, apply: bool, show: int) -> int:
    from sqlalchemy import delete, select

    from providers.registry import provider_registry
    from services.knowledge.document_intelligence import ExtractedPage
    from services.knowledge.ingestion_worker import _embed_passages, build_chunk_meta
    from services.knowledge.section_summary import build_spoken_summary, parse_sections
    from services.knowledge.semantic_chunker import chunk_extracted_pages, embed_semantic_chunks
    from storage.database import async_session
    from storage.models.document import Document, DocumentChunk

    provider_registry.initialize_from_file("config/providers.yaml")

    async with async_session() as session:
        docs = (await session.execute(select(Document).where(Document.title.ilike(f"%{title}%")))).scalars().all()
        if len(docs) != 1:
            print(f"Expected exactly one document matching {title!r}, found {len(docs)}: {[d.title for d in docs]}")
            return 2
        doc = docs[0]
        rows = (await session.execute(select(DocumentChunk).where(DocumentChunk.document_id == doc.id))).scalars().all()
        print(f"Document: {doc.title}  id={doc.id}  stored_chunks={len(rows)}")

        page_text = reconstruct_pages(rows)
        pages = [ExtractedPage(page_number=pn, section=txt.splitlines()[0][:80], text=txt) for pn, txt in page_text.items()]
        print(f"Reconstructed {len(pages)} pages, {sum(len(p.text) for p in pages)} chars")

        res = chunk_extracted_pages(
            tenant_id=doc.tenant_id,
            document_id=doc.id,
            filename=doc.title,
            pages=pages,
            category="general",
        )
        chunks = res.chunks
        mid_word = [c for c in chunks if c.content[:1].islower()]
        print(f"New chunks: {len(chunks)}  (starting lowercase/mid-word: {len(mid_word)})")
        sections = OrderedDict()
        for c in chunks:
            sections.setdefault(c.section, 0)
            sections[c.section] += 1
        for name, n in sections.items():
            print(f"  {n:>2} chunks  {name}")
        for c in chunks[:show]:
            print(f"\n--- #{c.chunk_index} p{c.page_number} kind={c.metadata_json.get('chunk_kind')} len={len(c.content)}")
            print(c.content)

        if not apply:
            print("\n(dry run — pass --apply to write)")
            return 0

        embed_semantic_chunks(chunks, embed_fn=_embed_passages, expected_dim=768)
        summaries: dict = {}
        for s in parse_sections(pages):
            summaries[s.section_title.lower()] = build_spoken_summary(s)

        await session.execute(delete(DocumentChunk).where(DocumentChunk.document_id == doc.id))
        for idx, c in enumerate(chunks):
            session.add(
                DocumentChunk(
                    document_id=doc.id,
                    tenant_id=doc.tenant_id,
                    chunk_index=idx,
                    content=c.content,
                    embedding_768=c.embedding,
                    meta_json=json.dumps(build_chunk_meta(c, summaries, job_id="rechunk")),
                )
            )
        doc.total_chunks = len(chunks)
        await session.commit()
        print(f"\nApplied: replaced {len(rows)} chunks with {len(chunks)} structured chunks.")
    return 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--title", required=True, help="substring of the document title")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--show", type=int, default=6, help="how many new chunks to print")
    args = ap.parse_args()
    sys.exit(asyncio.run(run(args.title, args.apply, args.show)))


if __name__ == "__main__":
    main()
