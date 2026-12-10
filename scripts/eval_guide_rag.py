#!/usr/bin/env python3
"""
Guide RAG Reply Evaluator
=========================
Replays realistic caller questions through the exact production reply path
(RAGFirstResponseGenerator -> HybridRetrievalService -> guide-aware extraction)
against the live ingested guide, with all remote LLMs disabled so the result is
the deterministic worst case that a caller hears when Ollama/Colab is down.

Each in-scope case lists keyword groups the spoken answer must contain (every group must be
matched by at least one of its words) and optional `forbid` words that prove the reply read the
wrong passage. Out-of-scope cases must be answered with an honest abstention and never with
guide text. The gold facts come from the Bhoomi Krishi Odisha guide.

Usage:
    python scripts/eval_guide_rag.py
    python scripts/eval_guide_rag.py --service crop_soil --verbose
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from typing import List, Optional, Sequence

# Deterministic offline mode: no remote LLM calls, no collaborative enrichment.
os.environ.setdefault("IVR_COLLAB_ENRICH_ENABLED", "false")
os.environ.setdefault("IVR_COLLAB_CONFIRM_RAG", "false")
os.environ["OLLAMA_BASE_URL"] = ""
os.environ["OLLAMA_GEMMA_MODEL"] = ""

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

TENANT_ID = os.getenv("IVR_TENANT_ID", "879e9bda-8049-4824-9aa0-fc5e9f0012d9")

# (question, gold keyword groups, label, forbidden words)
# `gold=None` -> out-of-scope: the reply must abstain.  `gold="abstain_ok"` -> garbled input: either a
# correct answer or an abstention is acceptable, but never text from an unrelated passage (see forbid).
IN_SCOPE: List[tuple] = [
    ("Which crops are grown in the Kharif season?", [["paddy"]], "kharif crops", []),
    ("When is the Rabi season?", [["nov"]], "rabi months", []),
    ("How do I get my soil tested?", [["sample", "free soil testing", "notified lab"]], "soil testing", ["lab dose"]),
    ("What should I do for acidic soil?", [["lime"]], "acidic soil lime", []),
    ("How many days before sowing should lime be applied?", [["15"]], "lime timing", []),
    ("Can I mix urea and DAP together?", [["never", "cake"]], "urea dap", []),
    ("How much money does PM-KISAN give?", [["6,000"]], "pm-kisan amount", []),
    ("How do I claim crop insurance after crop loss?", [["72"]], "insurance 72h", []),
    ("What is the Kisan call centre number?", [["1800-180-1556"]], "call centre", []),
    ("Is drip irrigation available on subsidy?", [["sanction", "pmksy", "midh"]], "drip subsidy", []),
    ("How can I sell my paddy at MSP?", [["procurement", "e-nam", "register", "token"]], "msp selling", []),
    ("What subsidy is there on tractors?", [["40"]], "tractor subsidy", []),
    ("How do I protect my crop from pests safely?", [["scout", "neem", "trap", "kvk-recommended", "label dose", "ipm"]], "pest protection", []),
    ("Is Bhoomi Krishi a government department?", [["not a government", "independent"]], "disclaimer", []),
    ("Tell me about crops.", [["season", "kharif", "rabi"]], "broad: crops", ["aadhaar"]),
    ("How deep should I sow seeds?", [["cm"]], "seed depth", ["plough"]),
    ("What documents do I need for PM-KISAN?", [["passbook", "landholding"]], "pm-kisan documents", []),
    ("Do I need Aadhaar for soil testing?", [["aadhaar"]], "aadhaar for soil test", []),
    ("What happens if I report crop loss after 72 hours?", [["72"], ["not"]], "late intimation", []),
    ("Should I spray pesticide when bees are active?", [["bees", "evening"]], "bees spraying", []),
    ("How much water does drip irrigation save?", [["30", "50"]], "drip water saving", []),
    ("What moisture should grain have when I sell it?", [["12", "14"]], "grain moisture", []),
    ("Can I store seed together with urea?", [["not"], ["urea", "fumes"]], "seed storage", []),
    ("Is the PM-KISAN instalment a loan?", [["not a loan", "income support"]], "pm-kisan loan", []),
]
OUT_OF_SCOPE: List[tuple] = [
    ("What is the weather in Delhi today?", None, "oos weather", []),
    ("How do I apply for a PAN card?", None, "oos pan card", []),
    ("Who won the cricket match yesterday?", None, "oos cricket", []),
    ("How do I get a driving licence?", None, "oos driving licence", []),
    ("Tell me about the Subhadra scheme.", None, "oos subhadra", []),
    ("What is the price of petrol?", None, "oos petrol", []),
    ("The", None, "STT fragment", []),
]
# Garbled STT of "tell me about the crops": must never read the PM-KISAN document checklist.
NOISY: List[tuple] = [
    ("Tell me about the crops icon.", "abstain_ok", "noisy: crops icon", ["aadhaar", "passport", "checklist"]),
]
CASES: List[tuple] = IN_SCOPE + NOISY + OUT_OF_SCOPE

# Phrases proving the reply is an honest abstention / clarification rather than guide text.
ABSTAIN_MARKERS = (
    "couldn't find", "could not find", "didn't catch", "repeat your", "not sure", "don't have the knowledge",
    "do not have", "speak with a representative", "please rephrase", "ask it in a different way",
)


def _matches(reply: str, groups: Sequence[Sequence[str]]) -> bool:
    low = reply.lower()
    return all(any(w.lower() in low for w in grp) for grp in groups)


def _abstained(reply: str) -> bool:
    low = reply.lower()
    return any(m in low for m in ABSTAIN_MARKERS)


def _forbidden(reply: str, forbid: Sequence[str]) -> Optional[str]:
    low = reply.lower()
    return next((w for w in forbid if w.lower() in low), None)


async def run(service: Optional[str], verbose: bool) -> int:
    from providers.registry import provider_registry
    from platform_core.contracts.requests import ChatMessage
    from orchestration.chat_orchestrator import ChatOrchestrator
    from services.conversation.response_generator import RAGFirstResponseGenerator
    from storage.database import async_session

    provider_registry.initialize_from_file("config/providers.yaml")
    gen = RAGFirstResponseGenerator()
    orch = ChatOrchestrator()

    passed = 0
    total = len(CASES)
    rows = []
    for question, gold, label, forbid in CASES:
        history = [
            ChatMessage(role="system", content="You are a helpline specialist."),
            ChatMessage(role="assistant", content="Sure, please tell me your question."),
            ChatMessage(role="user", content=question),
        ]
        t0 = time.perf_counter()
        try:
            res = await gen.generate_response(
                user_message=question,
                conversation_history=history,
                tenant_id=TENANT_ID,
                language="en",
                orchestrator=orch,
                model_alias="ivr-rag-mini",
                service_category=service,
                service_name="Farming Helpline",
                timeout_seconds=1.0,
                session_factory=async_session,
            )
            reply = (res.text or "").strip()
            source = res.source
            tier = getattr(getattr(res.retrieval_eval, "tier", None), "value", "?")
        except Exception as exc:  # noqa: BLE001
            reply, source, tier = f"<ERROR {type(exc).__name__}: {exc}>", "error", "?"
        ms = (time.perf_counter() - t0) * 1000

        bad_word = _forbidden(reply, forbid)
        if reply.startswith("<ERROR"):
            ok = False
        elif gold is None:
            ok = _abstained(reply)
        elif gold == "abstain_ok":
            ok = bad_word is None
        else:
            ok = _matches(reply, gold) and bad_word is None
        passed += int(ok)
        rows.append((ok, label, question, reply, source, tier, ms, bad_word))

    print(f"\n{'=' * 100}\nGuide RAG eval  service_category={service!r}  tenant={TENANT_ID[:8]}…\n{'=' * 100}")
    for ok, label, question, reply, source, tier, ms, bad_word in rows:
        flag = "PASS" if ok else "FAIL"
        print(f"[{flag}] {label:<24} src={source:<20} tier={tier:<8} {ms:6.0f}ms")
        if verbose or not ok:
            print(f"        Q: {question}")
            print(f"        A: {reply[:420]}")
            if bad_word:
                print(f"        !! wrong passage (contains {bad_word!r})")
    in_ok = sum(1 for r in rows[: len(IN_SCOPE)] if r[0])
    oos_ok = sum(1 for r in rows[len(IN_SCOPE) + len(NOISY):] if r[0])
    print(
        f"\nScore: {passed}/{total} correct ({100 * passed / total:.0f}%)   "
        f"in-scope {in_ok}/{len(IN_SCOPE)}   out-of-scope abstained {oos_ok}/{len(OUT_OF_SCOPE)}"
    )
    return 0 if passed == total else 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--service", default="crop_soil", help="selected IVR service key (soft context)")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    sys.exit(asyncio.run(run(args.service or None, args.verbose)))


if __name__ == "__main__":
    main()
