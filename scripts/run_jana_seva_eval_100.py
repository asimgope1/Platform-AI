#!/usr/bin/env python3
"""Run Jana Seva IVR/RAG eval dataset (JSONL) against the live answer path.

Usage:
  .venv/bin/python scripts/run_jana_seva_eval_100.py
  .venv/bin/python scripts/run_jana_seva_eval_100.py --limit 20
  .venv/bin/python scripts/run_jana_seva_eval_100.py --category subhadra
  .venv/bin/python scripts/run_jana_seva_eval_100.py --via-http   # uses /api/v1/voice-test/turn
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = ROOT / "data" / "jana_seva_ivr_rag_eval_100.jsonl"
REPORT_PATH = ROOT / "data" / "jana_seva_ivr_rag_eval_100_report.json"


def _norm(text: str) -> str:
    t = (text or "").lower()
    t = t.replace("₹", "rs ").replace("—", "-").replace("–", "-")
    t = re.sub(r"\s+", " ", t)
    return t


def _has_any(hay: str, needles: list[str] | None) -> bool:
    if not needles:
        return True
    h = _norm(hay)
    return any(_norm(n) in h for n in needles if n)


def _has_none(hay: str, needles: list[str] | None) -> bool:
    if not needles:
        return True
    h = _norm(hay)
    return all(_norm(n) not in h for n in needles if n)


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


async def answer_local(question: str, history: list, language: str = "en") -> dict[str, Any]:
    from orchestration.chat_orchestrator import ChatOrchestrator
    from platform_core.contracts.requests import ChatMessage
    from services.conversation.response_generator import RAGFirstResponseGenerator
    from storage.database import async_session

    gen = RAGFirstResponseGenerator()
    orch = ChatOrchestrator()
    hist_msgs = []
    for role, content in history:
        hist_msgs.append(ChatMessage(role=role, content=content))
    t0 = time.perf_counter()
    resp = await gen.generate_response(
        question,
        hist_msgs,
        "879e9bda-8049-4824-9aa0-fc5e9f0012d9",
        language,
        orch,
        session_factory=async_session,
        call_uuid=f"eval-{int(time.time()*1000)}",
        intelligence_context={},
    )
    ms = int((time.perf_counter() - t0) * 1000)
    return {
        "text": resp.text or "",
        "source": getattr(resp, "source", None),
        "grounded": bool(getattr(resp, "grounded", False)),
        "latency_ms": getattr(resp, "latency_ms", None) or ms,
    }


def answer_http(question: str, session_id: str, language: str = "en", base: str = "http://127.0.0.1:8000") -> dict[str, Any]:
    payload = json.dumps(
        {"message": question, "language": language, "session_id": session_id}
    ).encode()
    req = urllib.request.Request(
        f"{base}/api/v1/voice-test/turn",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as r:
        body = json.loads(r.read().decode())
    body["latency_ms"] = body.get("latency_ms") or int((time.perf_counter() - t0) * 1000)
    return body


def score_row(row: dict[str, Any], answer: dict[str, Any]) -> dict[str, Any]:
    text = answer.get("text") or ""
    source = str(answer.get("source") or "")
    ok_include = _has_any(text, row.get("must_include_any"))
    ok_exclude = _has_none(text, row.get("must_not_include_any"))
    src_ok = True
    expected_sources = row.get("expected_source_any") or []
    if expected_sources:
        # answer_cache is acceptable when the cached text already satisfies content checks
        src_ok = any(s.lower() in source.lower() for s in expected_sources) or (
            "answer_cache" in source.lower() and ok_include and ok_exclude
        )
    passed = bool(ok_include and ok_exclude and src_ok and text.strip())
    return {
        "id": row.get("id"),
        "category": row.get("category"),
        "difficulty": row.get("difficulty"),
        "question": row.get("question"),
        "passed": passed,
        "checks": {
            "must_include": ok_include,
            "must_not_include": ok_exclude,
            "source": src_ok,
        },
        "source": source,
        "grounded": answer.get("grounded"),
        "latency_ms": answer.get("latency_ms"),
        "answer_preview": text[:280],
    }


async def run(args: argparse.Namespace) -> int:
    rows = load_rows(Path(args.dataset))
    if args.category:
        rows = [r for r in rows if r.get("category") == args.category]
    if args.limit:
        rows = rows[: args.limit]

    # Group conversation turns so prior context is preserved.
    conv_history: dict[str, list[tuple[str, str]]] = defaultdict(list)
    results: list[dict[str, Any]] = []

    for row in rows:
        q = row["question"]
        cid = row.get("conversation_id") or row["id"]
        hist = list(conv_history[cid])
        # Seed history from prior_user if provided and history empty
        if not hist and row.get("prior_user"):
            for pq in row["prior_user"]:
                hist.append(("user", pq))
                hist.append(("assistant", "(prior context)"))

        if args.via_http:
            ans = answer_http(q, session_id=f"eval-{cid}", language=args.language, base=args.base)
        else:
            ans = await answer_local(q, hist, language=args.language)

        scored = score_row(row, ans)
        results.append(scored)
        conv_history[cid].append(("user", q))
        conv_history[cid].append(("assistant", ans.get("text") or ""))
        mark = "PASS" if scored["passed"] else "FAIL"
        print(f"[{mark}] {row['id']} src={scored['source']} {scored['latency_ms']}ms :: {q[:60]}")
        if not scored["passed"]:
            print(f"       preview: {scored['answer_preview']!r}")

    by_cat: dict[str, dict[str, int]] = defaultdict(lambda: {"pass": 0, "fail": 0})
    for r in results:
        key = r["category"] or "unknown"
        by_cat[key]["pass" if r["passed"] else "fail"] += 1

    summary = {
        "total": len(results),
        "passed": sum(1 for r in results if r["passed"]),
        "failed": sum(1 for r in results if not r["passed"]),
        "by_category": dict(by_cat),
        "failed_ids": [r["id"] for r in results if not r["passed"]],
    }
    report = {"summary": summary, "results": results}
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"Wrote {REPORT_PATH}")
    return 0 if summary["failed"] == 0 else 1


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default=str(DEFAULT_DATASET))
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--category", default="")
    p.add_argument("--language", default="en")
    p.add_argument("--via-http", action="store_true")
    p.add_argument("--base", default="http://127.0.0.1:8000")
    args = p.parse_args()
    raise SystemExit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
