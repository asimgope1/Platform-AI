#!/usr/bin/env python3
"""
Resumable offline batch translator for Jana Seva Odisha Q&As (EN -> HI, OR).
Saves checkpointed multilingual records to data/multilingual_kb.json.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from services.knowledge.slm_mini_ivr_model import SLMMiniIVRModel

OLLAMA_CHAT_URL = os.getenv("OLLAMA_CHAT_URL", "http://192.168.1.112:11434/api/chat")
OLLAMA_MODEL = os.getenv("OLLAMA_GEMMA_MODEL", "gemma2:2b")
OUT_PATH = Path("data/multilingual_kb.json")


def _knowledge_id(question: str, answer: str) -> str:
    return hashlib.sha1(f"{question}\n{answer}".encode("utf-8")).hexdigest()[:12]


def _extract_numbers(text: str) -> List[str]:
    return re.findall(r"\d+(?:[.,]\d+)?", text or "")


def _translate_text(text: str, target_lang: str, retries: int = 2) -> str:
    if target_lang == "hi":
        lang_name = "Hindi (Devanagari)"
        style_notes = (
            "Write as a polite, fluent human phone-support agent speaking natural everyday Hindi "
            "(NOT literal word-for-word translation). "
            "Do NOT translate 'Sure' as 'सूर' — use 'जी हाँ,' or start directly. "
            "Use proper Hindi spellings for scheme/portal names: Subhadra -> सुभद्रा, "
            "PAN -> पैन कार्ड, eDistrict -> ई-डिस्ट्रिक्ट, Aadhaar -> आधार. "
        )
    else:
        lang_name = "Odia (Odia script)"
        style_notes = (
            "Write as a polite, fluent human phone-support agent speaking natural everyday Odia "
            "(NOT literal word-for-word translation). "
            "Use proper Odia spellings for scheme/portal names: Subhadra -> ସୁଭଦ୍ରା, "
            "PAN -> ପାନ୍ କାର୍ଡ, eDistrict -> ଇ-ଡିଷ୍ଟ୍ରିକ୍ଟ, Aadhaar -> ଆଧାର. "
        )
    prompt = (
        f"Translate the following government-service text into natural, polite spoken {lang_name}. "
        f"{style_notes}"
        f"Preserve all numbers, dates, amounts, and rules accurately. "
        f"Output ONLY the {lang_name} translation with no extra commentary or markdown.\n\n"
        f"Text: {text}"
    )
    or_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if or_key:
        or_base = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
        or_model = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
        for attempt in range(retries + 1):
            try:
                r = requests.post(
                    f"{or_base}/chat/completions",
                    headers={"Authorization": f"Bearer {or_key}", "Content-Type": "application/json"},
                    json={
                        "model": or_model,
                        "temperature": 0.1,
                        "max_tokens": 350,
                        "messages": [{"role": "user", "content": prompt}],
                    },
                    timeout=20,
                )
                if r.status_code == 200:
                    choices = r.json().get("choices") or []
                    if choices:
                        out = ((choices[0].get("message") or {}).get("content") or "").strip()
                        out = re.sub(r"\*+|`+|#+\s*", "", out).strip()
                        if out:
                            return out
            except Exception as exc:
                if attempt == retries:
                    raise exc
                time.sleep(1.0)
        return ""
    for attempt in range(retries + 1):
        try:
            r = requests.post(
                OLLAMA_CHAT_URL,
                proxies={"http": None, "https": None},
                json={
                    "model": OLLAMA_MODEL,
                    "stream": False,
                    "keep_alive": "30m",
                    "options": {"temperature": 0.1, "num_predict": 256},
                    "messages": [{"role": "user", "content": prompt}],
                },
                timeout=45,
            )
            if r.status_code == 200:
                out = (r.json().get("message") or {}).get("content", "").strip()
                out = re.sub(r"\*+|`+|#+\s*", "", out).strip()
                if out:
                    return out
        except Exception as exc:
            if attempt == retries:
                raise exc
            time.sleep(1.5)
    return ""


def load_unique_qas(limit: int) -> List[Dict[str, Any]]:
    slm = SLMMiniIVRModel(Path("data/slm_mini_ivr_model.json"))
    seen_ans = set()
    items = []
    for e in slm.qa_pairs:
        if str(e.get("source") or "") != "curated_guide":
            continue
        q = str(e.get("question") or "").strip()
        a = str(e.get("answer") or "").strip()
        if not q or not a or a in seen_ans:
            continue
        seen_ans.add(a)
        items.append({
            "knowledge_id": _knowledge_id(q, a),
            "topic": str(e.get("topic") or "general"),
            "intent": str(e.get("intent") or "general"),
            "question_en": q,
            "answer_en": a,
        })
        if len(items) >= limit:
            break
    return items


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--langs", nargs="+", default=["hi", "or"])
    args = parser.parse_args()

    existing: Dict[str, Dict[str, Any]] = {}
    if OUT_PATH.exists():
        try:
            for rec in json.loads(OUT_PATH.read_text(encoding="utf-8")):
                existing[f"{rec['knowledge_id']}:{rec['language']}"] = rec
        except Exception:
            pass

    items = load_unique_qas(args.limit)
    print(f"Loaded {len(items)} unique curated Q&As. Existing records: {len(existing)}")

    for idx, item in enumerate(items, 1):
        kid = item["knowledge_id"]
        # Store EN record
        en_key = f"{kid}:en"
        if en_key not in existing:
            existing[en_key] = {
                "knowledge_id": kid,
                "language": "en",
                "topic": item["topic"],
                "intent": item["intent"],
                "question": item["question_en"],
                "answer": item["answer_en"],
                "status": "verified",
            }

        for lang in args.langs:
            k = f"{kid}:{lang}"
            if k in existing and existing[k].get("answer"):
                continue
            t0 = time.perf_counter()
            try:
                q_tr = _translate_text(item["question_en"], lang)
                a_tr = _translate_text(item["answer_en"], lang)
                src_nums = _extract_numbers(item["answer_en"])
                tr_nums = _extract_numbers(a_tr)
                status = "verified" if (not src_nums or len(tr_nums) >= len(src_nums)) else "needs_review"
                existing[k] = {
                    "knowledge_id": kid,
                    "language": lang,
                    "topic": item["topic"],
                    "intent": item["intent"],
                    "question": q_tr,
                    "answer": a_tr,
                    "status": status,
                }
                OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
                OUT_PATH.write_text(
                    json.dumps(list(existing.values()), ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                print(f"[{idx}/{len(items)}] {kid}:{lang} ({status}, {round(time.perf_counter()-t0, 1)}s)")
            except Exception as exc:
                print(f"[{idx}/{len(items)}] {kid}:{lang} FAILED: {exc}")

    print(f"Done. Total records in {OUT_PATH}: {len(existing)}")


if __name__ == "__main__":
    main()
