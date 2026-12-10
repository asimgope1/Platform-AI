#!/usr/bin/env python3
"""Train Jana Seva IVR brain from the active guide (no voice contamination).

Steps:
  1. Backup current SLM JSON
  2. Retrain SLM from guide DocumentChunks only (extractive + optional Ollama)
  3. Merge curated spoken catalog (voice-friendly, guide-faithful Q&A)
  4. Hot-reload singleton and print sample answers

Does NOT rechunk, re-embed, or insert gemma_trained_chunk documents.
"""
from __future__ import annotations

import argparse
import asyncio
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

TENANT = "879e9bda-8049-4824-9aa0-fc5e9f0012d9"
CATALOG = ROOT / "data" / "jana_seva_spoken_catalog.json"
SLM_PATH = ROOT / "data" / "slm_mini_ivr_model.json"


async def main(use_ollama: bool, max_ollama: int) -> None:
    from services.knowledge.slm_mini_ivr_model import (
        MODEL_PATH,
        slm_mini_ivr,
        train_slm_mini_model_from_db,
    )

    bak = ROOT / "data" / "backups" / f"slm_mini_ivr_model_pre_smart_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    bak.parent.mkdir(parents=True, exist_ok=True)
    if SLM_PATH.exists():
        shutil.copy2(SLM_PATH, bak)
        print(f"Backup: {bak}")

    print(f"Training SLM from guide DB chunks (use_ollama={use_ollama})...")
    status = await train_slm_mini_model_from_db(
        tenant_id=TENANT,
        use_ollama=use_ollama,
        max_ollama_sections=max_ollama,
    )
    print("After DB train:", status)

    # Expand WH permutations into catalog before merge
    expand = ROOT / "scripts" / "expand_jana_seva_permutations.py"
    if expand.exists():
        import subprocess

        print(f"Expanding WH permutations via {expand.name}...")
        subprocess.check_call([sys.executable, str(expand)], cwd=str(ROOT))

    print(f"Merging curated catalog: {CATALOG}")
    status2 = slm_mini_ivr.merge_curated_catalog(CATALOG)
    print("After curated merge:", status2)
    curated_n = sum(1 for e in slm_mini_ivr.qa_pairs if e.get("source") == "curated_guide")
    print(f"Curated (with WH variants): {curated_n}")

    # Singleton already updated in memory + saved to disk
    print(f"Model path: {MODEL_PATH} exists={MODEL_PATH.exists()}")

    samples = [
        "What is income certificate?",
        "Why is income certificate needed?",
        "Where do I apply for caste certificate?",
        "When is residence certificate required?",
        "How to get PAN card?",
        "Who can get Subhadra?",
        "How much fees for bonafide certificate?",
        "How long does caste certificate take?",
        "Why is one of our five certificate needed?",
        "When is the Subhadravanifit released?",
        "Explain Aadhaar services",
        "What papers for residence certificate?",
    ]
    print("\n=== Sample SLM answers ===")
    for q in samples:
        from services.conversation.stt_interpretation import interpret_utterance

        interp = interpret_utterance(q)
        nq = interp.normalized_transcript or q
        ans = slm_mini_ivr.answer(nq, language="en")
        print(f"Q: {q}")
        print(f"  normalized: {nq}")
        if ans:
            print(f"  [{ans.source} conf={ans.confidence}] {ans.text}")
        else:
            print("  (no SLM hit)")
        print("---")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-ollama", action="store_true", help="Skip Ollama distillation")
    ap.add_argument("--max-ollama", type=int, default=12)
    args = ap.parse_args()
    asyncio.run(main(use_ollama=not args.no_ollama, max_ollama=args.max_ollama))
