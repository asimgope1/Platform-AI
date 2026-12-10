#!/usr/bin/env python3
"""Generate ~100k related+unrelated questions and score Jana Seva SLM coverage.

Fast path: answer_meta → exact index → entity-filtered curated scoring (no full 7k scan).
Writes JSON summary for training prioritization.

  PYTHONPATH=. .venv/bin/python scripts/eval_100k_slm_coverage.py
  PYTHONPATH=. .venv/bin/python scripts/eval_100k_slm_coverage.py --limit 20000
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "evals" / "slm_100k_coverage.json"

SERVICES: List[Tuple[str, List[str], List[str]]] = [
    ("subhadra", ["Subhadra", "Subhadra Yojana", "Subhadra scheme", "Suvadra"], ["subhadra"]),
    ("caste", ["caste certificate", "SC certificate", "ST certificate", "OBC certificate"], ["caste", "edistrict", "tahasil", "s c", "s t", "o b c", "revenue"]),
    ("income", ["income certificate", "income cert"], ["income", "edistrict", "salary"]),
    ("residence", ["residence certificate", "domicile certificate", "resident certificate"], ["residence", "domicile", "edistrict", "tahasil", "resident"]),
    ("bonafide", ["bonafide certificate", "bona fide certificate"], ["bonafide", "college", "school", "institute", "workplace"]),
    ("aadhaar", ["Aadhaar", "Aadhar", "Aadhaar card"], ["aadhaar", "aadhar", "uidai", "u id a i"]),
    ("pan", ["PAN", "PAN card"], ["pan", "uti", "income tax"]),
    ("voter", ["voter ID", "voter card", "EPIC"], ["voter", "election", "epic"]),
    ("legal", ["legal documents", "affidavit", "notarized document"], ["legal", "affidavit", "jana seva", "notary", "attorney", "agreement"]),
    ("pension", ["pension", "Madhu Babu pension", "MBPY", "Madhu Babu Pension Yojana"], ["pension", "madhu", "s s e p d", "ssepd", "mbpy"]),
    ("complaint", ["complaint", "grievance"], ["complaint", "ticket", "describe", "grievance", "register"]),
]

INTENTS: List[Tuple[str, List[str]]] = [
    ("definition", [
        "What is {s}?", "Tell me about {s}", "Explain {s}", "What do you mean by {s}?",
        "Give information on {s}", "{s} details", "I want to know about {s}",
    ]),
    ("eligibility", [
        "Who can apply for {s}?", "Am I eligible for {s}?", "Eligibility for {s}",
        "Who is eligible for {s}?", "Criteria for {s}", "Can I get {s}?",
    ]),
    ("apply", [
        "How to apply for {s}?", "How can I apply for {s}?", "How do I get {s}?",
        "Steps to apply for {s}", "Process for {s} application", "I want to apply for {s}",
        "I am applying for {s}",
    ]),
    ("location", [
        "Where do I apply for {s}?", "Where should I visit for {s}?",
        "Which office for {s}?", "Where to submit {s} application?",
        "Where can I get {s}?", "Centre for {s}",
    ]),
    ("documents", [
        "What documents for {s}?", "Documents required for {s}", "Docs needed for {s}",
        "Checklist for {s}", "What papers for {s}?", "Proofs for {s}",
    ]),
    ("fee", [
        "What is the fee for {s}?", "How much fees for {s}?", "Cost of {s}",
        "Charges for {s}", "Is {s} free?",
    ]),
    ("status", [
        "How to check {s} status?", "Track my {s} application",
        "What is the status of my {s}?", "Check {s} application status",
    ]),
    ("timing", [
        "How long for {s}?", "How many days for {s}?", "Processing time for {s}",
        "When will I get {s}?",
    ]),
    ("reject", [
        "What if {s} is rejected?", "My {s} application was rejected",
        "How to correct rejected {s}?",
    ]),
]

PREFIXES = [
    "", "please ", "can you tell me ", "I need to know ", "sir ", "madam ",
    "hello ", "ji ", "actually ", "just asking ", "one question ",
]
SUFFIXES = ["", "?", " please", " in Odisha", " at Jana Seva", " online", " urgently"]
NOISE = ["", " uh"]

UNRELATED_SEEDS = [
    "what is the weather today", "will it rain tomorrow", "temperature in Bhubaneswar",
    "who won the cricket match", "IPL score today", "tell me a joke",
    "bitcoin price", "stock market news", "horoscope for aries",
    "best movie on Netflix", "write a poem", "cooking recipe for pasta",
    "who is the prime minister of UK", "solve this math equation 2+2",
    "play a song", "football world cup", "crypto trading tips",
    "what is quantum entanglement", "tell me a riddle", "latest movie songs",
]
UNRELATED_PREFIX = ["", "please ", "can you ", "I want ", "tell me ", "hey "]
UNRELATED_SUFFIX = ["", "?", " please", " now", " today"]


def _iter_service_qs(
    svc: str, names: List[str], must: List[str],
) -> Iterator[Tuple[str, str, str, List[str]]]:
    cycle = 0
    while True:
        for intent, templates in INTENTS:
            for name in names:
                for tmpl in templates:
                    for pre in PREFIXES:
                        for suf in SUFFIXES:
                            for noise in NOISE:
                                q = f"{pre}{tmpl.format(s=name)}{noise}{suf}".strip()
                                q = re.sub(r"\s+", " ", q)
                                if cycle:
                                    q = f"{q} c{cycle}"
                                yield q, svc, intent, must
        cycle += 1


def _gen_related(limit: int) -> Iterator[Tuple[str, str, str, List[str]]]:
    """Equal share per service so pension/aadhaar/etc. are not starved."""
    n_svc = len(SERVICES)
    base = limit // n_svc
    rem = limit % n_svc
    for i, (svc, names, must) in enumerate(SERVICES):
        need = base + (1 if i < rem else 0)
        gen = _iter_service_qs(svc, names, must)
        for _ in range(need):
            yield next(gen)


def _gen_unrelated(limit: int) -> Iterator[Tuple[str, str, str, List[str]]]:
    n = 0
    while n < limit:
        for seed in UNRELATED_SEEDS:
            for pre in UNRELATED_PREFIX:
                for suf in UNRELATED_SUFFIX:
                    for i in range(5):
                        q = f"{pre}{seed}{suf}".strip()
                        if i:
                            q = f"{q} variant{i}"
                        yield q, "unrelated", "off_topic", []
                        n += 1
                        if n >= limit:
                            return


def _classify(
    q: str,
    expected_svc: str,
    must: List[str],
    text: Optional[str],
    source: Optional[str],
) -> str:
    low = (text or "").lower()
    if expected_svc == "unrelated":
        if not text:
            return "unrelated_abstain"
        if source in ("off_topic",) or "don't have that information" in low or "transfer you to an agent" in low:
            return "unrelated_ok"
        if any(s in low for s in ("subhadra", "aadhaar", "caste certificate", "income certificate", "voter")):
            return "unrelated_leak"
        return "unrelated_other"
    if not text:
        return "related_miss"
    if "don't have that information" in low:
        return "related_false_offtopic"
    if must and not any(m in low for m in must):
        others = {
            "subhadra": "subhadra",
            "aadhaar": "aadhaar",
            "caste": "caste",
            "income": "income",
            "voter": "election",
            "pension": "pension",
        }
        for svc, marker in others.items():
            if svc != expected_svc and marker in low and (not must or must[0] not in low):
                return "related_wrong_topic"
        return "related_weak"
    return "related_ok"


class FastCuratedScorer:
    """Entity-pruned curated scoring approximating production answer() without full scan."""

    def __init__(self, model: Any) -> None:
        from services.knowledge.slm_mini_ivr_model import (
            _bigrams,
            _detect_intent,
            _norm_question_key,
            _service_entities,
            _tokenize,
            _normalize_stt_entities,
            _answer_conflicts_with_topic,
            _INTENT_KEEP,
            _polish_spoken_sentence,
        )

        self.model = model
        self._tokenize = _tokenize
        self._detect_intent = _detect_intent
        self._norm_question_key = _norm_question_key
        self._service_entities = _service_entities
        self._normalize_stt_entities = _normalize_stt_entities
        self._answer_conflicts_with_topic = _answer_conflicts_with_topic
        self._bigrams = _bigrams
        self._INTENT_KEEP = _INTENT_KEEP
        self._polish = _polish_spoken_sentence

        self.by_entity: Dict[str, List[int]] = defaultdict(list)
        self.no_entity: List[int] = []
        self.prep: List[Dict[str, Any]] = []

        for i, entry in enumerate(model.qa_pairs):
            if str(entry.get("source") or "") != "curated_guide":
                continue
            q_text = str(entry.get("question") or "")
            a_text = str(entry.get("answer") or "")
            sec = str(entry.get("section") or "")
            service = str(entry.get("service") or "")
            kws = " ".join(str(k) for k in (entry.get("keywords") or []))
            entry_entities = _service_entities(f"{service} {sec} {q_text} {kws}")
            body_tokens = _tokenize(f"{q_text} {kws}")
            cand_tokens = _tokenize(f"{sec} {q_text} {kws}")
            q_tok_set = set(_tokenize(q_text))
            intent = str(entry.get("intent") or "").strip() or _detect_intent(f"{q_text} {kws}")
            idx = len(self.prep)
            self.prep.append({
                "entry": entry,
                "entities": entry_entities,
                "body_set": set(body_tokens),
                "cand_tokens": cand_tokens,
                "cand_set": set(cand_tokens),
                "q_tok_set": q_tok_set,
                "bi": _bigrams(cand_tokens),
                "intent": intent,
                "a_text": a_text,
            })
            if entry_entities:
                for ent in entry_entities:
                    self.by_entity[ent].append(idx)
            else:
                self.no_entity.append(idx)

    def answer(self, query: str, *, min_confidence: float = 0.38) -> Tuple[Optional[str], Optional[str]]:
        try:
            from services.conversation.answer_cache import is_off_topic_question
        except Exception:  # noqa: BLE001
            is_off_topic_question = lambda _t: False  # type: ignore
        if is_off_topic_question(query or ""):
            return (
                "I'm sorry, I don't have that information with me. "
                "If you'd like, I can transfer you to an agent who may be able to help — "
                "just say yes, or press 9.",
                "off_topic",
            )

        meta = self.model.answer_meta(query, language="en")
        if meta and meta.text:
            return meta.text, meta.source

        raw_query = self._normalize_stt_entities((query or "").strip())
        raw_query = re.sub(
            r"^(?:hi+|hello+|hey+|namaste|namaskar|good morning|good afternoon|good evening)\b[\s,!.]*",
            "",
            raw_query,
            flags=re.I,
        ).strip() or raw_query

        exact_key = self._norm_question_key(raw_query)
        exact_entry = self.model._exact_index.get(exact_key) if exact_key else None
        if exact_entry is not None:
            from services.conversation.multilang_ivr import localize_spoken_answer, pick_curated_answer

            spoken = localize_spoken_answer(
                self._polish(pick_curated_answer(exact_entry, language="en"), max_chars=420),
                language="en",
            )
            return spoken, "slm_curated_guide"

        q_tokens = self._tokenize(raw_query)
        if not q_tokens:
            return None, None
        q_set = set(q_tokens)
        q_bi = self._bigrams(q_tokens)
        query_entities = self._service_entities(raw_query)
        query_intent = self._detect_intent(raw_query)
        q_weight_total = sum(self.model.idf.get(t, 1.5) for t in q_set) or 1.0

        # No named service → do not scan curated cards (matches OOD abstain; keeps eval fast).
        # Production also refuses most content-only asks; full 7k scan here was ~0.5s/q.
        if not query_entities:
            return None, None

        cand_ids: List[int] = []
        seen = set()
        for ent in query_entities:
            for idx in self.by_entity.get(ent, ()):
                if idx not in seen:
                    seen.add(idx)
                    cand_ids.append(idx)
        cand_ids.extend(self.no_entity)

        best_score = -1.0
        best_entry = None
        _strict = {
            "fee", "processing", "location", "documents", "eligibility",
            "status", "complaint", "amount", "apply",
        }
        filler = self._INTENT_KEEP | {
            "explain", "tell", "describe", "about", "mean", "meaning", "information",
            "details", "detail", "brief", "please", "know", "want", "need", "help",
            "certificate", "card", "scheme", "services", "service", "yojana", "today",
            "name", "your", "weather",
        }

        for idx in cand_ids:
            p = self.prep[idx]
            entry = p["entry"]
            entry_entities = p["entities"]
            a_text = p["a_text"]

            if query_entities:
                if self._answer_conflicts_with_topic(query_entities, a_text):
                    continue
                if entry_entities and query_entities.isdisjoint(entry_entities):
                    continue

            from services.knowledge.slm_mini_ivr_model import _intents_compatible

            entry_intent_tag = str(entry.get("intent") or "").strip()
            if (
                query_intent not in {"general", ""}
                and entry_intent_tag
                and not _intents_compatible(query_intent, entry_intent_tag)
                and query_intent in {
                    "fee", "processing", "documents", "eligibility", "apply", "location",
                    "purpose", "timing", "definition", "amount", "status", "complaint",
                }
            ):
                continue

            cand_set = p["cand_set"]
            overlap = q_set & cand_set
            if not overlap:
                continue

            if not query_entities and entry_entities:
                if not {t for t in overlap if t not in filler}:
                    continue
                q_content = {t for t in q_set if t not in filler}
                if q_content and not (q_content & cand_set):
                    continue

            body_set = p["body_set"]
            weighted_hit = sum(
                self.model.idf.get(t, 1.5) * (1.0 if t in body_set else 0.5)
                for t in overlap
            )
            recall = weighted_hit / q_weight_total
            q_only_overlap = q_set & p["q_tok_set"]
            if len(q_only_overlap) < 1:
                continue
            q_bonus = 0.35 * (len(q_only_overlap) / max(1, len(q_set)))
            bi_bonus = 0.12 if (q_bi & p["bi"]) else 0.0
            intent_bonus = 0.0
            entry_intent = p["intent"]
            if query_intent != "general":
                if entry_intent == query_intent:
                    intent_bonus = 0.45 if query_intent in _strict else 0.22
                else:
                    intent_bonus = -0.55 if query_intent in _strict else -0.25
            entity_bonus = 0.0
            if query_entities:
                shared = query_entities & entry_entities
                if shared:
                    entity_bonus = 0.30 * (len(shared) / len(query_entities))
                elif not entry_entities and query_intent in {"fee", "processing", "status", "documents"}:
                    entity_bonus = 0.35
                else:
                    entity_bonus = -0.35
            score = recall * 0.68 + q_bonus + bi_bonus + 0.18 + intent_bonus + entity_bonus
            if score > best_score:
                best_score = score
                best_entry = entry

        if best_entry is not None and best_score >= min_confidence:
            from services.conversation.multilang_ivr import localize_spoken_answer, pick_curated_answer

            spoken = localize_spoken_answer(
                self._polish(pick_curated_answer(best_entry, language="en"), max_chars=420),
                language="en",
            )
            return spoken, "slm_curated_guide"
        return None, None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=100_000, help="Total questions")
    ap.add_argument("--unrelated-ratio", type=float, default=0.15)
    ap.add_argument("--progress-every", type=int, default=5000)
    args = ap.parse_args()

    sys.path.insert(0, str(ROOT))
    from services.knowledge.slm_mini_ivr_model import slm_mini_ivr

    n_unrel = int(args.limit * args.unrelated_ratio)
    n_rel = args.limit - n_unrel

    print(f"Generating {n_rel} related + {n_unrel} unrelated = {args.limit}", flush=True)
    items = list(_gen_related(n_rel)) + list(_gen_unrelated(n_unrel))
    assert len(items) == args.limit

    print("Building fast curated scorer…", flush=True)
    scorer = FastCuratedScorer(slm_mini_ivr)
    print(f"  curated indexed={len(scorer.prep)} entities={len(scorer.by_entity)}", flush=True)

    counts: Counter = Counter()
    by_service: Dict[str, Counter] = defaultdict(Counter)
    by_intent: Dict[str, Counter] = defaultdict(Counter)
    examples: Dict[str, List[dict]] = defaultdict(list)
    t0 = time.perf_counter()

    for i, (q, svc, intent, must) in enumerate(items, 1):
        text, source = scorer.answer(q, min_confidence=0.38)
        bucket = _classify(q, svc, must, text, source)
        counts[bucket] += 1
        by_service[svc][bucket] += 1
        by_intent[intent][bucket] += 1
        if bucket not in ("related_ok", "unrelated_ok", "unrelated_abstain") and len(examples[bucket]) < 12:
            examples[bucket].append({
                "q": q,
                "expected_service": svc,
                "intent": intent,
                "source": source,
                "answer": (text or "")[:220],
            })

        if i % args.progress_every == 0:
            elapsed = time.perf_counter() - t0
            rate = i / max(elapsed, 1e-6)
            print(f"  {i}/{args.limit} ({100 * i / args.limit:.1f}%) {rate:.0f} q/s buckets={dict(counts)}", flush=True)

    elapsed = time.perf_counter() - t0
    related_n = sum(v for k, v in counts.items() if k.startswith("related_"))
    unrelated_n = sum(v for k, v in counts.items() if k.startswith("unrelated_"))
    related_ok = counts.get("related_ok", 0)
    unrelated_ok = counts.get("unrelated_ok", 0) + counts.get("unrelated_abstain", 0)

    train_priorities = []
    for svc, c in sorted(
        by_service.items(),
        key=lambda kv: -(
            kv[1].get("related_miss", 0)
            + kv[1].get("related_wrong_topic", 0)
            + kv[1].get("related_weak", 0)
            + kv[1].get("related_false_offtopic", 0)
            + kv[1].get("unrelated_leak", 0)
        ),
    ):
        fail = (
            c.get("related_miss", 0)
            + c.get("related_wrong_topic", 0)
            + c.get("related_weak", 0)
            + c.get("related_false_offtopic", 0)
        )
        total = sum(c.values())
        if svc == "unrelated":
            leak = c.get("unrelated_leak", 0)
            train_priorities.append({
                "area": svc,
                "fail_or_leak": leak,
                "total": total,
                "rate": round(leak / max(total, 1), 4),
                "action": "Tighten off-topic gate; add negative examples so unrelated never maps to service cards",
            })
        elif fail:
            train_priorities.append({
                "area": svc,
                "fail_or_leak": fail,
                "total": total,
                "rate": round(fail / max(total, 1), 4),
                "miss": c.get("related_miss", 0),
                "wrong_topic": c.get("related_wrong_topic", 0),
                "weak": c.get("related_weak", 0),
                "false_offtopic": c.get("related_false_offtopic", 0),
                "action": (
                    "Add curated Q&A variants for this service (WH + STT paraphrases); "
                    "boost intent/location/apply rows; merge via merge_curated_catalog"
                ),
            })

    intent_gaps = []
    for intent, c in sorted(
        by_intent.items(),
        key=lambda kv: -(
            kv[1].get("related_miss", 0)
            + kv[1].get("related_wrong_topic", 0)
            + kv[1].get("related_weak", 0)
        ),
    ):
        if intent == "off_topic":
            continue
        fail = (
            c.get("related_miss", 0)
            + c.get("related_wrong_topic", 0)
            + c.get("related_weak", 0)
            + c.get("related_false_offtopic", 0)
        )
        total = sum(c.values())
        if fail:
            intent_gaps.append({
                "intent": intent,
                "fail": fail,
                "total": total,
                "rate": round(fail / max(total, 1), 4),
            })

    report = {
        "generated": args.limit,
        "related": n_rel,
        "unrelated": n_unrel,
        "elapsed_sec": round(elapsed, 2),
        "qps": round(args.limit / max(elapsed, 1e-6), 1),
        "mode": "fast_entity_pruned_curated",
        "buckets": dict(counts),
        "related_ok_rate": round(related_ok / max(related_n, 1), 4),
        "unrelated_ok_rate": round(unrelated_ok / max(unrelated_n, 1), 4),
        "by_service": {k: dict(v) for k, v in by_service.items()},
        "by_intent": {k: dict(v) for k, v in by_intent.items()},
        "train_priorities": train_priorities[:15],
        "intent_gaps": intent_gaps[:12],
        "examples": {k: v for k, v in examples.items()},
        "how_to_train": [
            "1. Edit data/jana_seva_spoken_catalog.json — add question + variants + intent + service + spoken answer",
            "2. Merge without full DB retrain: PYTHONPATH=. .venv/bin/python -c \"from pathlib import Path; from services.knowledge.slm_mini_ivr_model import slm_mini_ivr; print(slm_mini_ivr.merge_curated_catalog(Path('data/jana_seva_spoken_catalog.json')))\"",
            "3. Optional full retrain from guide chunks: PYTHONPATH=. .venv/bin/python scripts/train_jana_seva_smart.py",
            "4. Re-run this eval with --limit 20000 to verify gap closure",
            "5. For unrelated leaks: extend is_off_topic_question / answer_meta refusal; do not add fake catalog answers",
            "6. Prefer WH paraphrases + STT mangling variants (scheme's, Aadhar, Suvadra) over raw PDF dumps",
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {OUT}", flush=True)
    print("buckets", dict(counts), flush=True)
    print(
        f"related_ok_rate={report['related_ok_rate']} unrelated_ok_rate={report['unrelated_ok_rate']} qps={report['qps']}",
        flush=True,
    )
    print("train_priorities:", flush=True)
    for row in train_priorities[:8]:
        print(f"  {row['area']}: fail/leak={row['fail_or_leak']}/{row['total']} rate={row['rate']}", flush=True)


if __name__ == "__main__":
    main()
