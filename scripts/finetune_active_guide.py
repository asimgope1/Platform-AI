"""Fine-tune the available Gemma on the tenant's ACTIVE guide (from DB chunks).

Reads the live ingested guide (DocumentChunk rows for the tenant), groups
chunks by their metadata section title, and runs GemmaKnowledgeTrainer
distillation per section: category registration, multilingual Q&As,
eligibility/documentation facts, and embedded dense chunks.

Usage:
    .venv/bin/python scripts/finetune_active_guide.py \
        --tenant-id 879e9bda-8049-4824-9aa0-fc5e9f0012d9 \
        --sections 10
"""
import argparse
import asyncio
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dotenv import load_dotenv

load_dotenv(os.path.join(ROOT, ".env"))

from sqlalchemy import select  # noqa: E402

from providers.registry import provider_registry  # noqa: E402
from services.knowledge.gemma_knowledge_trainer import GemmaKnowledgeTrainer  # noqa: E402
from storage.database import async_session  # noqa: E402
from storage.models.document import DocumentChunk  # noqa: E402


async def main(tenant_id: str, cap: int, args_skip: int = 0) -> None:
    provider_registry.initialize_from_file(os.path.join(ROOT, "config/providers.yaml"))
    trainer = GemmaKnowledgeTrainer()
    print(f"Gemma: base_url={trainer.base_url} model={trainer.model_name}", flush=True)

    async with async_session() as session:
        res = await session.execute(
            select(DocumentChunk).where(DocumentChunk.tenant_id == tenant_id).order_by(DocumentChunk.chunk_index.asc())
        )
        chunks = list(res.scalars().all())
    print(f"Guide chunks in DB: {len(chunks)}", flush=True)
    if not chunks:
        print("No guide chunks found for tenant - nothing to fine-tune.")
        return

    sections: dict[str, list[str]] = {}
    order: list[str] = []
    for ch in chunks:
        try:
            meta = json.loads(ch.meta_json or "{}")
        except Exception:
            meta = {}
        title = (meta.get("section_title") or meta.get("section") or "General").strip()
        if title.lower() in ("general", "scope and how to use this guide"):
            continue
        if title not in sections:
            sections[title] = []
            order.append(title)
        sections[title].append(ch.content or "")
    print(f"Guide sections found: {len(order)} -> {order[:12]}", flush=True)

    trained = 0
    for title in order[args_skip : args_skip + cap] if args_skip else order[:cap]:
        body = "\n\n".join(sections[title])[:2500]
        if len(body.strip()) < 80:
            continue
        print(f"[{trained + 1}] Fine-tuning section: '{title}' ({len(body)} chars)...", flush=True)
        try:
            out = await trainer.train_and_update_chunk(
                tenant_id=tenant_id,
                section_text=body,
                title=title,
                source_name="Bhoomi_Krishi_Odisha_Farming_Guide.pdf",
            )
            print(
                f"    OK category={out['category']} qa={out['qa_count']} doc={out['doc_id']}",
                flush=True,
            )
            trained += 1
        except Exception as exc:  # noqa: BLE001
            print(f"    FAILED: {exc}", flush=True)
    print(f"DONE trained_sections={trained}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tenant-id", default="879e9bda-8049-4824-9aa0-fc5e9f0012d9")
    ap.add_argument("--sections", type=int, default=10)
    ap.add_argument("--skip", type=int, default=0)
    args = ap.parse_args()
    asyncio.run(main(args.tenant_id, args.sections, args.skip))
