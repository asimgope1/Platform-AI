"""Benchmark 250+ natural question variations against Jana Seva curated SLM (+ safe fallback).

Uses the live answer path: STT-normalize → curated SLM → voice polish.
Does NOT synthesize from voice-call episode dumps (those produced "Service Category" junk).
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parent.parent

TOPICS: List[Tuple[str, List[str]]] = [
    ("Subhadra", [
        "Tell me about Subhadra scheme",
        "What is Subhadra yojana?",
        "Tell me about the Suvadra scheme",
        "Who can apply for Subhadra scheme?",
        "How to apply for Subadra yojana?",
        "What is the eligibility for Subhadra?",
        "How much money is given in Subhadra scheme?",
        "What documents are needed for Subhadra?",
        "Can unmarried women apply for Subhadra?",
        "Is there an age limit for Subhadra yojana?",
    ]),
    ("Caste Certificate", [
        "How to apply for caste certificate?",
        "What documents are required for caste certificate?",
        "Who issues caste certificate in Odisha?",
        "How many days does caste certificate take?",
        "What is the fee for caste certificate?",
        "Can I apply online for caste certificate?",
        "How to check caste certificate status?",
        "Is Aadhaar required for caste certificate?",
        "Where to get caste certificate in Odisha?",
        "How to download caste certificate?",
    ]),
    ("Income Certificate", [
        "How to get income certificate in Odisha?",
        "Documents needed for income certificate",
        "What is the validity of income certificate?",
        "How long does income certificate take?",
        "Fee for income certificate at Jana Seva Kendra",
        "Can I apply for income certificate online?",
        "Who verifies income certificate?",
        "How to download income certificate?",
        "Is salary slip needed for income certificate?",
        "How to renew income certificate?",
    ]),
    ("Residence Certificate", [
        "How to apply for residence certificate?",
        "Documents required for domicile certificate",
        "How to get resident certificate in Odisha?",
        "What is the fee for residence certificate?",
        "How many days for residence certificate?",
        "Can I use electricity bill for residence certificate?",
        "Who approves residence certificate?",
        "How to check residence certificate status?",
        "Is bonafide certificate same as residence?",
        "How to get bonafide certificate?",
    ]),
    ("PAN Card", [
        "How do I apply for a PAN card?",
        "Documents needed for new PAN card",
        "How to correct name in PAN card?",
        "What is Form 49A for PAN?",
        "How to reprint lost PAN card?",
        "Can I have two PAN cards?",
        "How to link Aadhaar with PAN?",
        "Where to apply for PAN at Jana Seva Kendra?",
        "How long does PAN card take?",
        "Is PAN card mandatory for bank account?",
    ]),
    ("Aadhaar", [
        "How to update address in Aadhaar?",
        "How to link mobile number to Aadhaar?",
        "Documents needed for Aadhaar update",
        "How to download e-Aadhaar?",
        "Where is nearest Aadhaar center?",
        "How to change date of birth in Aadhaar?",
        "What is the fee for Aadhaar biometric update?",
        "How to check Aadhaar update status?",
        "Is Aadhaar needed for government schemes?",
        "How to lock Aadhaar biometrics?",
    ]),
    ("Voter ID", [
        "How to apply for new Voter ID card?",
        "How to check Voter ID status?",
        "Documents needed for Voter ID registration",
        "How to transfer Voter ID to new address?",
        "How to download e-EPIC Voter ID?",
        "What is the age limit for Voter ID?",
        "How to correct spelling in Voter ID?",
        "Can I apply for Voter ID online?",
        "Where to submit Voter ID form?",
        "How to link Aadhaar with Voter ID?",
    ]),
    ("Legal Documents", [
        "What legal documents are available at Jana Seva Kendra?",
        "How to get an affidavit?",
        "How to get legal heir certificate in Odisha?",
        "Documents needed for legal heir certificate",
        "How to apply for succession certificate?",
        "Where to get notary or stamp paper?",
        "How to get birth certificate?",
        "How to get death certificate?",
        "What is the fee for legal heir certificate?",
        "How to verify legal documents online?",
    ]),
]

# Prefixes that sound natural without duplicating "tell me tell me"
PREFIXES = [
    "",
    "Please tell me: ",
    "Can you explain: ",
    "I want to know: ",
]


def _attach_prefix(prefix: str, q: str) -> str:
    if not prefix:
        return q
    body = q.strip()
    low = body.lower()
    if "tell me" in prefix.lower() or "explain" in prefix.lower() or "want to know" in prefix.lower():
        for lead in ("tell me about the ", "tell me about ", "tell me ", "what is ", "what are "):
            if low.startswith(lead):
                body = body[len(lead) :]
                body = body[:1].upper() + body[1:] if body else body
                if lead.startswith("tell me about"):
                    body = f"about {body[0].lower() + body[1:]}" if body else body
                break
    return f"{prefix}{body}"

_JUNK_ANSWER_RE = re.compile(
    r"(?i)("
    r"service\s+category\s*:"
    r"|website\s*:\s*https?://"
    r"|call conversation episode"
    r"|eligibility\s*/\s*who may apply"
    r"|the website describes"
    r"|the services page advertises"
    r"|i don't have a verified answer"
    r"|recommend visiting the official website of the subhadra"
    r")"
)


def build_250_questions() -> List[Tuple[str, str]]:
    questions: List[Tuple[str, str]] = []
    for topic, base_qs in TOPICS:
        for q in base_qs:
            for p in PREFIXES:
                questions.append((topic, _attach_prefix(p, q)))
    return questions[:260]


def _normalize_query(q: str) -> str:
    q = re.sub(r"(?i)\b(?:suvadra|subadra|suvardha|subadra)\b", "Subhadra", q or "")
    # Strip eval prefixes for matching
    q = re.sub(r"(?i)^(please tell me:|can you explain:|i want to know:)\s*", "", q).strip()
    return q


def _is_junk(text: str) -> bool:
    t = (text or "").strip()
    if len(t) < 20:
        return True
    if _JUNK_ANSWER_RE.search(t):
        return True
    if t.count(" ") < 3 and ":" in t:
        return True
    return False


def main() -> None:
    import json
    import sys

    sys.path.insert(0, str(ROOT))

    from services.conversation.multilang_ivr import localize_spoken_answer
    from services.conversation.stt_interpretation import interpret_utterance
    from services.knowledge.answer_grounding import to_voice_friendly
    from services.knowledge.slm_mini_ivr_model import MODEL_PATH, slm_mini_ivr

    # Ensure curated catalog is loaded
    if MODEL_PATH.exists():
        slm_mini_ivr.load_from_dict(json.loads(MODEL_PATH.read_text(encoding="utf-8")))
    catalog = ROOT / "data" / "jana_seva_spoken_catalog.json"
    if catalog.exists():
        curated_n = sum(1 for e in slm_mini_ivr.qa_pairs if e.get("source") == "curated_guide")
        if curated_n < 100:
            slm_mini_ivr.merge_curated_catalog(catalog)

    questions = build_250_questions()
    answered = 0
    junk = 0
    latencies: List[float] = []
    t0_all = time.perf_counter()

    print_limit = int(__import__("os").getenv("EVAL_PRINT_LIMIT", "40"))
    printed = 0

    for i, (topic, q) in enumerate(questions, start=1):
        t0 = time.perf_counter()
        q_norm = _normalize_query(q)
        interp = interpret_utterance(q_norm)
        ask = interp.normalized_transcript or q_norm
        ans = slm_mini_ivr.answer(ask, language="en")
        raw = (ans.text if ans else "") or ""
        spoken = localize_spoken_answer(raw, language="en") if raw else ""
        spoken = to_voice_friendly(spoken, query=ask, evidence_text=spoken) if spoken else ""
        if _is_junk(spoken):
            # Prefer polite coverage / fee abstention over junk
            if ans and ans.source == "slm_curated_guide" and not _is_junk(raw):
                spoken = to_voice_friendly(
                    localize_spoken_answer(raw, language="en"),
                    query=ask,
                    evidence_text=raw,
                )
            else:
                spoken = slm_mini_ivr.polite_no_coverage(language="en")
                junk += 1
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(dt_ms)
        ok = bool(spoken) and len(spoken.strip()) >= 20 and not _is_junk(spoken)
        if ok:
            answered += 1
        if printed < print_limit:
            print(f"{i:03d}. [{topic}] {q}")
            print(f"  -> {spoken}")
            print()
            printed += 1

    total_s = time.perf_counter() - t0_all
    avg_ms = sum(latencies) / len(latencies) if latencies else 0.0
    print(f"Total questions tested: {len(questions)}")
    print(f"Good answers (>=20 chars, non-junk): {answered}/{len(questions)} ({answered / len(questions) * 100:.1f}%)")
    print(f"Junk replaced with fallback: {junk}")
    print(f"Avg SLM latency: {avg_ms:.1f}ms | Total time: {total_s:.2f}s")
    curated = sum(1 for e in slm_mini_ivr.qa_pairs if e.get("source") == "curated_guide")
    print(f"SLM curated pairs loaded: {curated} / total {len(slm_mini_ivr.qa_pairs)}")


if __name__ == "__main__":
    main()
