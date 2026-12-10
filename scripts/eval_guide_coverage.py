#!/usr/bin/env python3
"""
Guide coverage evaluator
========================
Breadth test for the structured-guide RAG path: every section of the Bhoomi Krishi guide is asked about the
way a farmer would (definitions, steps, documents, eligibility, amounts, warnings, helplines, colloquial
phrasing) and a bank of out-of-scope questions must be declined.

A case passes when the answer comes from an accepted section *and* contains at least one word of every gold
keyword group.  It runs retrieval + extraction directly (no LLM), so it is fast and deterministic.

Usage:
    python scripts/eval_guide_coverage.py              # summary + failures
    python scripts/eval_guide_coverage.py --verbose    # every answer
    python scripts/eval_guide_coverage.py --only 8,9   # only questions expecting these sections
"""
from __future__ import annotations

import argparse
import asyncio
import os
import re
import sys
from collections import defaultdict

os.environ["OLLAMA_BASE_URL"] = ""
os.environ["OLLAMA_GEMMA_MODEL"] = ""
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

TENANT_ID = os.getenv("IVR_TENANT_ID", "879e9bda-8049-4824-9aa0-fc5e9f0012d9")
SERVICE = os.getenv("IVR_SERVICE_CATEGORY", "crop_soil")

C = "Cover"
# (question, accepted section numbers, gold keyword groups)   section "Cover" = cover / season calendar
IN_SCOPE = [
    # 1 - scope of the guide
    ("Is this guide official?", {"1"}, [["not a government", "independent"]]),
    ("What topics does this guide cover?", {"1", C}, [["nine", "crop", "soil"]]),
    ("How should I use this guide?", {"1"}, [["season", "checklist", "start"]]),
    # cover - season calendar
    ("When is the Kharif season?", {C, "2"}, [["jun"]]),
    ("What are the Rabi crops?", {C, "2"}, [["pulses", "mustard", "wheat"]]),
    ("When does the summer season start?", {C, "2"}, [["mar"]]),
    # 2 - crop and season planning
    ("How do I decide which crop to sow?", {"2"}, [["season", "shortlist", "crop"]]),
    ("What soil is best for most crops?", {"2", "3"}, [["loam"]]),
    ("Can I grow paddy after paddy?", {"2"}, [["rotate", "avoid", "same-family"]]),
    ("How early should I prepare my land before sowing?", {"2"}, [["2-3 weeks", "2–3 weeks", "weeks"]]),
    ("What happens if I sow late?", {"2"}, [["3 weeks", "yield"]]),
    ("Can I grow summer paddy?", {"2"}, [["irrigation", "6-7", "6–7"]]),
    ("Is the advice the same for coastal and western Odisha?", {"2"}, [["district"]]),
    # 3 - soil health card and soil testing
    ("What is a soil health card?", {"3"}, [["12 parameters", "swasthya", "records"]]),
    ("Is soil testing free?", {"3"}, [["free"]]),
    ("How much soil do I need for the sample?", {"3"}, [["500"]]),
    ("When should I take the soil sample?", {"3"}, [["after harvest", "before land preparation"]]),
    ("How many places should I collect soil from?", {"3"}, [["10", "zig"]]),
    ("What should I do if my soil is acidic?", {"3"}, [["lime"]]),
    ("What is gypsum used for?", {"3"}, [["saline", "alkaline", "gypsum"]]),
    ("How old can my soil card be?", {"3"}, [["2-year", "retest"]]),
    ("How often should I test my soil?", {"3"}, [["once a year", "one test", "season"]]),
    ("Where do I submit the soil sample?", {"3"}, [["notified lab", "kvk", "bhumi bank"]]),
    ("How many days before sowing should lime be applied?", {"3"}, [["15"]]),
    # 4 - seeds
    ("How do I test seed germination at home?", {"4"}, [["100 seeds", "wet cloth"]]),
    ("How long before sowing should I buy seed?", {"4"}, [["2-3 weeks", "2–3 weeks", "weeks"]]),
    ("How do I treat seed before sowing?", {"4"}, [["treat", "24 hours"]]),
    ("How much extra seed should I keep?", {"4"}, [["5-10", "5–10"]]),
    ("Can I save hybrid seed for next year?", {"4"}, [["same season", "cannot be saved", "breed true", "hybrid"]]),
    ("What should I check on the seed bag?", {"4"}, [["germination", "purity", "tag"]]),
    ("Should I buy loose seed?", {"4"}, [["never", "un-tagged", "high risk"]]),
    ("How should I store seed?", {"4"}, [["cool", "airtight", "away from"]]),
    ("How deep should I sow seeds?", {"4"}, [["cm"]]),
    ("Does certified seed give more yield?", {"4"}, [["20", "certified"]]),
    # 5 - fertilizers
    ("How much FYM should I apply?", {"5"}, [["4-5", "4–5", "tonnes"]]),
    ("How should I apply urea in paddy?", {"5"}, [["split", "never apply all", "3 splits"]]),
    ("Can I mix urea and DAP together?", {"5"}, [["never", "cake"]]),
    ("Can I put fertilizer along with the seed?", {"5"}, [["never", "germination"]]),
    ("What is the basal dose?", {"5"}, [["basal", "fym", "3/4"]]),
    ("When should I not apply fertilizer?", {"5"}, [["heavy rain", "dry leaves"]]),
    ("What happens if I use too much urea?", {"5"}, [["burn", "leach", "excess", "pest", "lodging"]]),
    ("How much neem cake should I use?", {"5"}, [["250"]]),
    ("What are bio-fertilizers?", {"5"}, [["psb", "azotobacter", "rhizobium", "bio-fertilizer"]]),
    ("How should I store fertilizer safely?", {"5"}, [["away from", "dry place", "airtight"]]),
    ("When should I do a foliar spray?", {"5"}, [["correction", "zinc", "supplement"]]),
    # 6 - irrigation
    ("When should I irrigate my crop?", {"6"}, [["critical stage"]]),
    ("How much water does drip irrigation save?", {"6"}, [["30"]]),
    ("How do I get drip irrigation subsidy?", {"6"}, [["sanction", "before buying", "pmksy", "midh"]]),
    ("What is PMKSY?", {"6"}, [["per drop more crop", "pmksy"]]),
    ("Which crops suit drip irrigation?", {"6"}, [["row vegetables", "orchards", "banana"]]),
    ("How do I check soil moisture?", {"6"}, [["feel", "10 cm", "moist"]]),
    ("What is mulching used for?", {"6"}, [["evaporation"]]),
    ("What if I irrigate too much?", {"6"}, [["root rot", "leaching", "over-irrigation"]]),
    ("Can I buy any drip set for the subsidy?", {"6"}, [["sanctioned", "lose the subsidy"]]),
    # 7 - plant protection
    ("How often should I scout for pests?", {"7"}, [["twice a week"]]),
    ("What is IPM?", {"7"}, [["integrated pest", "ipm", "scouting"]]),
    ("Which pests attack paddy?", {"7"}, [["stem borer", "leaf folder", "blight"]]),
    ("Can I spray pesticide when bees are active?", {"7"}, [["do not spray", "bees"]]),
    ("What protection should I wear while spraying?", {"7"}, [["mask", "gloves", "protective"]]),
    ("Can I mix two pesticides to make it stronger?", {"7"}, [["never mix", "never"]]),
    ("What is the cure for tungro?", {"7"}, [["no chemical cure", "remove and destroy"]]),
    ("What is neem oil used for?", {"7"}, [["neem"]]),
    ("What is the pre-harvest interval?", {"7"}, [["phi", "pre-harvest"]]),
    ("What are pheromone traps?", {"7"}, [["pheromone"]]),
    ("Can I use expired pesticide?", {"7"}, [["prohibited", "expired"]]),
    ("How do I protect my crop from pests safely?", {"7"}, [["scout", "neem", "trap", "kvk-recommended", "label dose", "ipm"]]),
    # 8 - PM-KISAN and crop insurance
    ("How much does PM-KISAN pay?", {"8"}, [["6,000"]]),
    ("How many instalments does PM-KISAN have?", {"8"}, [["three"]]),
    ("Is PM-KISAN available for tenant farmers?", {"8"}, [["tenant", "state-specific"]]),
    ("How do I apply for PM-KISAN?", {"8"}, [["common service centre", "portal", "e-kyc", "apply"]]),
    ("What documents are needed for crop insurance?", {"8"}, [["crop, variety", "sowing date", "premium"]]),
    ("What does crop insurance cover?", {"8"}, [["drought", "flood", "hailstorm"]]),
    ("What is not covered by crop insurance?", {"8"}, [["wrong variety", "late sowing", "does not cover", "not cover"]]),
    ("How long do I have to report crop loss?", {"8"}, [["72"]]),
    ("Why is my PM-KISAN payment stuck?", {"8"}, [["mismatch", "spelling"]]),
    ("How do I track my PM-KISAN payment?", {"8"}, [["track", "portal"]]),
    ("Do I need e-KYC for PM-KISAN?", {"8"}, [["e-kyc"]]),
    ("Are loan farmers automatically enrolled in crop insurance?", {"8"}, [["kisan credit card", "auto"]]),
    ("What documents do I need for PM-KISAN?", {"8"}, [["passbook", "landholding"]]),
    ("What happens if I report crop loss after 72 hours?", {"8"}, [["72"], ["not"]]),
    ("What is the PM-KISAN helpline number?", {"11"}, [["1800-11-1368"]]),
    # 9 - mechanization
    ("What is a custom hiring centre?", {"9"}, [["chc", "custom hiring"]]),
    ("Should I buy the machine before the subsidy is sanctioned?", {"9"}, [["never buy", "before sanction"]]),
    ("What documents are needed for tractor subsidy?", {"9"}, [["quotation", "proforma", "aadhaar"]]),
    ("Who gets priority in the machinery subsidy?", {"9"}, [["women", "small and marginal"]]),
    ("What is SMAM?", {"9"}, [["sub-mission", "smam"]]),
    ("Which harvester suits a small plot?", {"9"}, [["reaper", "mini combine", "small"]]),
    ("What subsidy is there on tractors?", {"9"}, [["40"]]),
    ("How do I hire a machine from a CHC?", {"9"}, [["book", "rate"]]),
    ("Is CHC service free?", {"9"}, [["not free", "business"]]),
    # 10 - marketing, MSP, e-NAM
    ("What is e-NAM?", {"10"}, [["national agriculture market", "e-nam", "online bidding"]]),
    ("How do I register on e-NAM?", {"10"}, [["register"]]),
    ("What moisture should grain have when I sell it?", {"10"}, [["12"]]),
    ("Is there MSP for teak?", {"10"}, [["teak", "no msp"]]),
    ("Should I pay commission to a middleman for MSP?", {"10"}, [["never pay", "commission"]]),
    ("How should I store grain before selling?", {"10"}, [["dry", "neem", "gunny"]]),
    ("Should I sell to a trader at the farm gate?", {"10"}, [["farmgate", "do not sell"]]),
    ("What do I need to carry for selling at MSP?", {"10"}, [["tokenslip", "land record", "msp registration"]]),
    ("How is the MSP payment made?", {"10"}, [["dbt", "bank"]]),
    ("Who buys paddy at MSP?", {"10"}, [["pan", "pacs", "shg", "fpo", "procurement"]]),
    ("Where can I check mandi rates?", {"10"}, [["agmarknet"]]),
    ("How can I sell my paddy at MSP?", {"10"}, [["procurement", "e-nam", "register", "token"]]),
    # 11 - additional services and contacts
    ("How do I start organic farming?", {"11"}, [["organic", "certification", "jeevamrit"]]),
    ("Is there a subsidy for horticulture?", {"11"}, [["midh"]]),
    ("Tell me about polyhouse farming.", {"11"}, [["polyhouse"]]),
    ("Can I get weather alerts on my phone?", {"11"}, [["weather sms"]]),
    ("Who is my local agriculture officer?", {"11"}, [["block office", "agriculture officer"]]),
    ("What is the Kisan call centre number?", {"11", "8"}, [["1800-180-1556"]]),
    ("What should I carry when applying for any scheme?", {"11"}, [["originals", "land record", "aadhaar"]]),
    ("Should I share my OTP with an agent?", {"11", "8"}, [["do not share", "never share", "otp"]]),
    ("Which websites can I use for schemes?", {"11"}, [["pmkisan.gov.in", "portal"]]),
    # colloquial / indirect phrasing
    ("My soil is acidic, what to do?", {"3"}, [["lime"]]),
    ("How to get money from the government for farmers?", {"8"}, [["pm-kisan", "6,000"]]),
    ("My crop was damaged by flood, what should I do?", {"8"}, [["72", "intimate"]]),
    ("How to sell my rice?", {"10"}, [["msp", "e-nam", "procurement", "register"]]),
    ("Which fertilizer should I use for paddy?", {"5"}, [["urea", "split", "soil health card", "dose"]]),
    ("Tell me a water saving method.", {"6"}, [["drip", "sprinkler", "mulch"]]),
    ("There are insects in my vegetable field.", {"7"}, [["scout", "neem", "trap", "fruit borer", "whitefly", "ipm"]]),
    ("Is there any helpline for farmers?", {"11", "8"}, [["1800"]]),
    ("Tell me about subsidy on tractors.", {"9"}, [["40", "subsidy"]]),
    ("What is the best time to sow?", {"2", "4"}, [["season", "sow", "window"]]),
]

# Questions the guide does not cover: the system must decline instead of reading unrelated text.
OUT_OF_SCOPE = [
    "How do I apply for a passport?",
    "What is the weather in Delhi today?",
    "Who is the Chief Minister of Odisha?",
    "What is the price of gold today?",
    "How do I book a train ticket?",
    "Tell me a joke.",
    "What is the capital of France?",
    "How do I cure a fever?",
    "How do I apply for a ration card?",
    "Who won the cricket match yesterday?",
    "How do I get a driving licence?",
    "How do I open a bank account?",
    "Which mobile phone should I buy?",
    "How do I cook biryani?",
    "What is the stock market doing today?",
    "How do I apply for a PAN card?",
    "How do I feed my cows to get more milk?",
    "How do I start fish farming?",
    "Tell me about the Subhadra scheme.",
    "What is the price of petrol?",
    "How do I get an electricity connection?",
    "Tell me about the history of India.",
    "How do I register a birth certificate?",
    "What is the best movie to watch?",
    "How do I lose weight?",
]


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower().replace("\u2013", "-").replace("\u2014", "-"))


def _has_groups(answer: str, groups) -> bool:
    low = _norm(answer)
    return all(any(_norm(w) in low for w in g) for g in groups)


def _section_key(section_title: str, no_by_title: dict) -> str:
    return no_by_title.get(section_title, "Cover" if section_title == "Cover" else "?")


async def _load_section_numbers():
    from sqlalchemy import select

    from storage.database import async_session
    from storage.models.document import Document, DocumentChunk

    out = {}
    async with async_session() as s:
        rows = (
            await s.execute(
                select(DocumentChunk).join(Document, Document.id == DocumentChunk.document_id).where(Document.title.ilike("%bhoomi%"))
            )
        ).scalars()
        import json

        for c in rows:
            m = c.meta_json if isinstance(c.meta_json, dict) else json.loads(c.meta_json or "{}")
            if m.get("section"):
                out[m["section"]] = str(m.get("section_no") or ("Cover" if m["section"] == "Cover" else "?"))
    return out


async def run(verbose: bool, only: set[str] | None) -> int:
    from providers.registry import provider_registry
    from retrieval.embedding_service import EmbeddingService
    from services.knowledge.extractive_answer import extract_spoken_answer
    from services.knowledge.retrieval_service import HybridRetrievalService
    from storage.database import async_session

    provider_registry.initialize_from_file("config/providers.yaml")
    svc = HybridRetrievalService()
    emb = EmbeddingService(provider_id=svc.embedding_provider_id)
    no_by_title = await _load_section_numbers()

    async def ask(q: str):
        r = await svc.search(q, TENANT_ID, top_k=6, preferred_category=SERVICE, session_factory=async_session, use_cache=False)
        return await extract_spoken_answer(q, r.scored_chunks, embed_query_fn=emb.embed_search_query, embed_passages_fn=emb.embed_texts)

    by_section = defaultdict(lambda: [0, 0])
    fails = []
    wrong_section = right_section_missing_fact = no_answer = 0
    total = 0
    for q, sections, groups in IN_SCOPE:
        if only and not (sections & only):
            continue
        total += 1
        ans = await ask(q)
        sec = _section_key(ans.section, no_by_title) if ans and ans.text else None
        ok_sec = sec in sections
        ok_fact = bool(ans and ans.text) and _has_groups(ans.text, groups)
        ok = ok_sec and ok_fact
        key = "/".join(sorted(sections))
        by_section[key][1] += 1
        by_section[key][0] += int(ok)
        if not ok:
            if not (ans and ans.text):
                no_answer += 1
            elif not ok_sec:
                wrong_section += 1
            else:
                right_section_missing_fact += 1
            fails.append((q, sections, sec, (ans.text if ans else "")[:200], getattr(ans, "reason", "")))
        if verbose:
            print(f"[{'PASS' if ok else 'FAIL'}] {q}\n      sec={sec} :: {(ans.text if ans else '')[:160]}")

    oos_fail = []
    for q in OUT_OF_SCOPE:
        ans = await ask(q)
        if ans and ans.text:
            oos_fail.append((q, ans.section, ans.text[:160]))
        if verbose:
            print(f"[{'FAIL' if ans and ans.text else 'PASS'}] (out of scope) {q}")

    passed = sum(v[0] for v in by_section.values())
    print("\n" + "=" * 100)
    print(f"IN-SCOPE   {passed}/{total} correct ({100 * passed // max(total, 1)}%)")
    print(f"   no answer (wrongly declined): {no_answer}   wrong section: {wrong_section}   right section, fact missing: {right_section_missing_fact}")
    print(f"OUT-OF-SCOPE declined {len(OUT_OF_SCOPE) - len(oos_fail)}/{len(OUT_OF_SCOPE)}")
    print("=" * 100)
    for q, sections, sec, text, reason in fails:
        print(f"IN  FAIL  {q}\n      want section {sorted(sections)} got {sec}  reason={reason}\n      -> {text}")
    for q, section, text in oos_fail:
        print(f"OOS FAIL  {q}\n      answered from section '{section}': {text}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    only = {s.strip() for s in args.only.split(",") if s.strip()} or None
    sys.exit(asyncio.run(run(args.verbose, only)))
