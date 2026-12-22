#!/usr/bin/env python3
"""Isolated comparative benchmark for Vachan: baseline local KB/SLM vs OpenRouter models.

Safeguards:
- Does NOT modify production .env
- Does NOT modify data/multilingual_kb.json
- Does NOT touch active uvicorn process
- Saves each experiment to a separate JSON file under data/evals/
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
EVAL_100 = ROOT / "data" / "jana_seva_ivr_rag_eval_100.jsonl"
ML_KB = ROOT / "data" / "multilingual_kb.json"
OUT_DIR = ROOT / "data" / "evals"

PROMPT_VERSION = "vachan_10rule_v1"
VACHAN_SYSTEM_PROMPT = """You are Vachan, a government information IVR assistant.

RULES:
1. Answer ONLY using the supplied RAG context.
2. Never invent eligibility, benefits, dates, amounts or documents.
3. If information is missing, clearly say you don't know.
4. Answer in the caller's selected language.
5. Use simple conversational language.
6. Keep answers within 2-4 short sentences.
7. Avoid unnecessary introductions and repetition.
8. Make answers suitable for telephone speech.
9. If the question requires clarification, ask one short question.
10. Never expose internal technical details."""

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
ODIA_RE = re.compile(r"[\u0B00-\u0B7F]")
LATIN_RE = re.compile(r"[A-Za-z]")

ABSTAIN_MARKERS = (
    "don't have that information",
    "do not have that information",
    "don't know",
    "do not know",
    "not available in",
    "not in the guide",
    "transfer you to an agent",
    "जानकारी मेरे पास नहीं",
    "मेरे पास नहीं है",
    "पता नहीं",
    "ଏହି ସୂଚନା ମୋ ପାଖରେ ନାହିଁ",
    "ମୋ ପାଖରେ ନାହିଁ",
)


def language_consistent(text: str, lang: str) -> bool:
    t = (text or "").strip()
    if not t:
        return False
    dev = len(DEVANAGARI_RE.findall(t))
    odia = len(ODIA_RE.findall(t))
    lat = len(LATIN_RE.findall(t))
    if lang == "hi":
        return dev >= 5 and dev >= lat * 0.5
    if lang == "or":
        return odia >= 5 and odia >= lat * 0.5
    return lat >= 5 and dev == 0 and odia == 0


def is_abstention(text: str) -> bool:
    low = (text or "").lower()
    return any(m in low for m in ABSTAIN_MARKERS)


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return round(s[0], 2)
    # Linear interpolation percentile (numpy/R type 7) for consistent reporting
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(s[int(k)], 2)
    return round(s[f] * (c - k) + s[c] * (k - f), 2)


def load_en_dataset(limit: int) -> list[dict[str, Any]]:
    rows = []
    with EVAL_100.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            row["lang"] = "en"
            rows.append(row)
            if limit and len(rows) >= limit:
                break
    return rows


def load_ml_dataset(lang: str, limit: int) -> list[dict[str, Any]]:
    kb = json.loads(ML_KB.read_text(encoding="utf-8"))
    out = []
    for r in kb:
        if r.get("language") != lang:
            continue
        q = (r.get("question") or "").strip()
        a = (r.get("answer") or "").strip()
        if not q or not a:
            continue
        out.append(
            {
                "id": f"{lang}_{r.get('pair_id', len(out))}",
                "category": "multilingual_kb",
                "difficulty": "standard",
                "intent": "qa",
                "question": q,
                "reference_answer": a,
                "must_include_any": [],
                "must_not_include_any": [],
                "expected_source_any": ["slm_multilingual_kb", "slm_mini_ivr_meta", "slm_curated_guide", "slm_neural_e5_translated"],
                "eval": ["multilingual"],
                "lang": lang,
            }
        )
        if len(out) >= limit:
            break
    return out


def call_openrouter(
    model: str,
    question: str,
    context: str,
    lang: str,
    api_key: str,
    base_url: str,
) -> tuple[str, float, dict[str, int]]:
    lang_name = {"en": "English", "hi": "Hindi (Devanagari script)", "or": "Odia (Odia script)"}.get(lang, "English")
    user_content = (
        f"Caller selected language: {lang_name}\n\n"
        f"RAG Context:\n{context}\n\n"
        f"Caller Question: {question}"
    )
    t0 = time.perf_counter()
    resp = requests.post(
        f"{base_url.rstrip('/')}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": model,
            "temperature": 0.1,
            "max_tokens": 180,
            "messages": [
                {"role": "system", "content": VACHAN_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
        },
        timeout=25,
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if resp.status_code != 200:
        return f"[HTTP {resp.status_code}] {resp.text[:160]}", latency_ms, {}
    data = resp.json()
    choices = data.get("choices") or []
    text = ((choices[0].get("message") or {}).get("content") or "").strip() if choices else ""
    usage = data.get("usage") or {}
    return text, latency_ms, {
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "total_tokens": int(usage.get("total_tokens") or 0),
    }


def evaluate_row(row: dict[str, Any], text: str, src: str, latency_ms: float) -> dict[str, Any]:
    low = (text or "").lower()
    must_inc = [m.lower() for m in (row.get("must_include_any") or [])]
    must_not = [m.lower() for m in (row.get("must_not_include_any") or [])]
    abstained = is_abstention(text)
    expects_abstain = "abstention" in (row.get("eval") or []) or row.get("intent") == "out_of_scope"

    if must_inc:
        factual_ok = any(m in low for m in must_inc)
    else:
        # For multilingual KB reference rows, require non-empty response in right language without abstaining
        factual_ok = bool(text.strip()) and not abstained and not text.startswith("[HTTP ")

    hallucinated = any(m in low for m in must_not)
    grounded_ok = (not hallucinated) and (not text.startswith("[HTTP "))
    lang_ok = language_consistent(text, row["lang"])
    abstain_ok = (abstained == expects_abstain) if expects_abstain else (not abstained)

    return {
        "id": row["id"],
        "lang": row["lang"],
        "category": row.get("category"),
        "question": row["question"],
        "source": src,
        "latency_ms": latency_ms,
        "length_chars": len(text or ""),
        "factual_ok": factual_ok,
        "grounded_ok": grounded_ok,
        "hallucinated": hallucinated,
        "lang_ok": lang_ok,
        "abstained": abstained,
        "abstain_ok": abstain_ok,
        "expects_abstain": expects_abstain,
        "answer_preview": (text or "")[:240],
    }


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(results)
    if not n:
        return {}
    lats = [r["latency_ms"] for r in results]
    abstain_cases = [r for r in results if r["expects_abstain"]]
    return {
        "count": n,
        "factual_accuracy_pct": round(100.0 * sum(r["factual_ok"] for r in results) / n, 1),
        "groundedness_pct": round(100.0 * sum(r["grounded_ok"] for r in results) / n, 1),
        "hallucination_rate_pct": round(100.0 * sum(r["hallucinated"] for r in results) / n, 1),
        "language_consistency_pct": round(100.0 * sum(r["lang_ok"] for r in results) / n, 1),
        "correct_abstention_pct": round(
            100.0 * sum(r["abstain_ok"] for r in abstain_cases) / len(abstain_cases), 1
        ) if abstain_cases else round(100.0 * sum(not r["abstained"] for r in results) / n, 1),
        "avg_latency_ms": round(sum(lats) / n, 1),
        "median_latency_ms": percentile(lats, 50),
        "p95_latency_ms": percentile(lats, 95),
        "min_latency_ms": round(min(lats), 1),
        "max_latency_ms": round(max(lats), 1),
        "avg_response_len_chars": round(sum(r["length_chars"] for r in results) / n, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--en-limit", type=int, default=30)
    ap.add_argument("--ml-limit", type=int, default=15)
    ap.add_argument("--models", nargs="+", default=["baseline_local", "openai/gpt-4o-mini", "openai/gpt-4.1-mini"])
    args = ap.parse_args()

    load_dotenv(ROOT / ".env", override=False)
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")

    # Import local SLM cleanly (read-only)
    from services.knowledge.slm_mini_ivr_model import SLMMiniIVRModel

    slm = SLMMiniIVRModel()
    en_rows = load_en_dataset(args.en_limit)
    hi_rows = load_ml_dataset("hi", args.ml_limit)
    or_rows = load_ml_dataset("or", args.ml_limit)
    all_rows = en_rows + hi_rows + or_rows

    # Warm up local SLM + embeddings once so cold-start load doesn't skew latency
    _ = slm.answer("What is Subhadra Scheme?", language="en")

    # Pre-fetch identical retrieved context once per question for fair comparison
    contexts: dict[str, tuple[str, str, float]] = {}
    print(f"Fetching baseline SLM context for {len(all_rows)} questions (EN={len(en_rows)}, HI={len(hi_rows)}, OR={len(or_rows)})...")
    for row in all_rows:
        t0 = time.perf_counter()
        resp = slm.answer(row["question"], language=row["lang"])
        lat = round((time.perf_counter() - t0) * 1000.0, 2)
        if resp and resp.text:
            contexts[row["id"]] = (resp.text, resp.source, lat)
        else:
            ref = row.get("reference_answer", "")
            contexts[row["id"]] = (ref, "abstention" if not ref else "slm_miss_ref", lat)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_table: dict[str, Any] = {}

    for model_name in args.models:
        print(f"\n=== Running experiment: {model_name} ===")
        results = []
        total_tokens = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        for row in all_rows:
            ctx_text, ctx_src, ctx_lat = contexts[row["id"]]
            if model_name == "baseline_local":
                text, lat, src = ctx_text, ctx_lat, ctx_src
            else:
                text, lat, usage = call_openrouter(
                    model=model_name,
                    question=row["question"],
                    context=ctx_text or "No relevant context found.",
                    lang=row["lang"],
                    api_key=api_key,
                    base_url=base_url,
                )
                for k in total_tokens:
                    total_tokens[k] += usage.get(k, 0)
                # Language consistency guard for Hindi/Odia (1 retry if script mismatches)
                if row["lang"] in ("hi", "or") and not language_consistent(text, row["lang"]) and not text.startswith("[HTTP "):
                    retry_lang = "Hindi in Devanagari script ONLY" if row["lang"] == "hi" else "Odia in Odia script ONLY"
                    text2, lat2, usage2 = call_openrouter(
                        model=model_name,
                        question=f"{row['question']} (IMPORTANT: Reply strictly in {retry_lang}.)",
                        context=ctx_text or "No relevant context found.",
                        lang=row["lang"],
                        api_key=api_key,
                        base_url=base_url,
                    )
                    lat = round(lat + lat2, 2)
                    for k in total_tokens:
                        total_tokens[k] += usage2.get(k, 0)
                    if language_consistent(text2, row["lang"]):
                        text = text2
                src = f"openrouter:{model_name}"
            results.append(evaluate_row(row, text, src, lat))

        by_lang = {
            lg: summarize([r for r in results if r["lang"] == lg])
            for lg in ("en", "hi", "or")
        }
        report = {
            "model": model_name,
            "prompt_version": "baseline" if model_name == "baseline_local" else PROMPT_VERSION,
            "total_tokens": total_tokens,
            "overall": summarize(results),
            "by_language": by_lang,
            "results": results,
        }
        slug = model_name.replace("/", "_").replace(":", "_")
        out_path = OUT_DIR / f"vachan_compare_{slug}.json"
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        summary_table[model_name] = {"overall": report["overall"], "by_language": by_lang, "total_tokens": total_tokens}
        print(f"Saved -> {out_path}")
        print(f"Overall: {report['overall']}")
        for lg in ("en", "hi", "or"):
            print(f"  [{lg}] {by_lang[lg]}")

    (OUT_DIR / "vachan_compare_summary.json").write_text(
        json.dumps(summary_table, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\nDone. Summary saved to data/evals/vachan_compare_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
