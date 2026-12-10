"""Benchmark IVR answer latency for a fixed question set (cold pass, then warm pass).

Usage:
    .venv/bin/python scripts/bench_guide_latency.py --label before --out /tmp/bench_before.json

Runs the real RAGFirstResponseGenerator against the configured tenant, Postgres and Ollama, so
numbers reflect the full-guide / section / cache paths actually taken by live calls.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

DEFAULT_QUESTIONS = [
    "What documents are needed for an income certificate?",
    "Who is eligible for the scheme?",
    "What are the office timings?",
    "How can I apply for a caste certificate?",
]


async def _run(questions: list[str], tenant_id: str, timeout: float) -> list[dict]:
    from orchestration.chat_orchestrator import ChatOrchestrator
    from providers.registry import provider_registry
    from services.conversation.response_generator import RAGFirstResponseGenerator

    provider_registry.initialize_from_file(str(Path(__file__).resolve().parents[1] / "config" / "providers.yaml"))
    gen = RAGFirstResponseGenerator()
    orch = ChatOrchestrator()
    results: list[dict] = []
    for pass_name in ("cold", "warm"):
        for q in questions:
            t0 = time.perf_counter()
            try:
                res = await gen.generate_response(
                    user_message=q,
                    conversation_history=[],
                    tenant_id=tenant_id,
                    language="en",
                    orchestrator=orch,
                    model_alias=os.getenv("IVR_COLLAB_MODEL_ALIAS", "gemma2"),
                    timeout_seconds=timeout,
                )
                text, source = res.text, res.source
            except Exception as exc:  # noqa: BLE001
                text, source = f"ERROR: {exc}", "error"
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            results.append({"pass": pass_name, "question": q, "ms": ms, "source": source, "text": text[:200]})
            print(f"[{pass_name}] {ms:>9.1f} ms  {source:<28} {q}", flush=True)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="run")
    ap.add_argument("--out", default="")
    ap.add_argument("--tenant", default=os.getenv("IVR_TENANT_ID", "879e9bda-8049-4824-9aa0-fc5e9f0012d9"))
    ap.add_argument("--timeout", type=float, default=90.0)
    ap.add_argument("--question", action="append", default=[])
    args = ap.parse_args()

    questions = args.question or DEFAULT_QUESTIONS
    results = asyncio.run(_run(questions, args.tenant, args.timeout))
    summary = {}
    for p in ("cold", "warm"):
        vals = [r["ms"] for r in results if r["pass"] == p]
        summary[p] = {"avg_ms": round(sum(vals) / max(1, len(vals)), 1), "max_ms": max(vals or [0])}
    print(json.dumps({"label": args.label, "summary": summary}, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps({"label": args.label, "summary": summary, "results": results}, indent=2))


if __name__ == "__main__":
    main()
