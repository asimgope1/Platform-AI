"""Gemma quality review of every stored IVR call (yesterday → today).

For each stored conversation episode: split dialogue into caller→assistant
pairs, retrieve the closest guide chunks for the caller's question, and ask
the available Gemma (gemma2:2b on the tunnel) to score each answer 0-10
against those chunks. Output: per-question + per-call table, JSON saved to
data/call_eval.json.

Never crashes the run: on a Gemma failure a conservative lexical score is
used and the row is marked 'gemma_failed_fallback'.
"""
import asyncio
import json
import os
import re
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dotenv import load_dotenv

load_dotenv(os.path.join(ROOT, ".env"))

from sqlalchemy import select  # noqa: E402

from providers.registry import provider_registry  # noqa: E402
from services.knowledge.text_utils import content_tokens  # noqa: E402
from storage.database import async_session  # noqa: E402
from storage.models.document import DocumentChunk  # noqa: E402

TENANT = "879e9bda-8049-4824-9aa0-fc5e9f0012d9"
OUT = os.path.join(ROOT, "data", "call_eval.json")


def _parse_episode(content: str):
    pairs = []
    current_q = None
    for line in content.splitlines():
        line = line.strip()
        if line.startswith("Caller:"):
            current_q = line[7:].strip()
        elif line.startswith("Assistant:") and current_q:
            pairs.append((current_q, line[11:].strip()))
            current_q = None
    return pairs


def _keyword_rank(chunks, query: str, top_k: int = 3):
    q = set(content_tokens(query))
    scored = []
    for ch in chunks:
        meta_ch = set(content_tokens(ch[1]))
        overlap = len(q & meta_ch)
        score = overlap / max(1, len(q))
        if score > 0:
            scored.append((score, ch[0], ch[1]))
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:top_k]


async def _gemma_score(question: str, answer: str, chunk_text: str, model: str, base: str):
    import httpx

    system = (
        "You are a strict IVR answer reviewer for a farming guide assistant. "
        "Score the assistant answer from 0 to 10 against the guide excerpt. "
        "Output ONLY JSON: {\"score\": 0-10, \"issues\": [\"short issue strings\"], \"verdict\": \"pass|fail\"}. "
        "10 = fully correct, covers the question, no invented facts, no unrelated content. "
        "-2 if it states a wrong month/number/district. -2 if it invents any fact. "
        "-1 if it is off-topic but from the guide. -1 if it repeats the question or is vague. "
        "Any score below 5 is a fail."
    )
    user = (
        f"Question: {question[:300]}\n\n"
        f"Guide excerpt:\n{chunk_text[:2400]}\n\n"
        f"Assistant answer:\n{answer[:500]}\n\n"
        "Score:"
    )
    async with httpx.AsyncClient(timeout=90) as client:
        resp = await client.post(
            f"{base}/chat/completions",
            headers={"Authorization": "Bearer ollama", "Content-Type": "application/json"},
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "temperature": 0.0,
                "max_tokens": 220,
            },
        )
        resp.raise_for_status()
        data = resp.json()
        text = ((data.get("choices") or [{}])[0].get("message", {}) or {}).get("content") or ""
    # Gemma fences its JSON (```json ... ```) and may append prose; decode
    # the first JSON object instead of matching one greedy regex span.
    cleaned = re.sub(r"^```(?:json)?", "", text.strip(), flags=re.MULTILINE)
    cleaned = re.sub(r"```$", "", cleaned.strip(), flags=re.MULTILINE).strip()
    decoder = json.JSONDecoder()
    for candidate in (cleaned, text):
        idx = candidate.find("{")
        while idx != -1:
            try:
                obj, _ = decoder.raw_decode(candidate[idx:])
                if isinstance(obj, dict) and "score" in obj:
                    return obj
            except Exception:
                pass
            idx = candidate.find("{", idx + 1)
    raise ValueError("no json in gemma output")


async def main() -> None:
    provider_registry.initialize_from_file(os.path.join(ROOT, "config/providers.yaml"))
    base = os.getenv("OLLAMA_BASE_URL", "").rstrip("/") or "http://192.168.1.141:11434/v1"
    model = os.getenv("OLLAMA_GEMMA_MODEL", "gemma2:2b")
    print(f"Evaluator: Gemma {model} @ {base}", flush=True)

    async with async_session() as session:
        res = await session.execute(
            select(DocumentChunk).where(DocumentChunk.tenant_id == TENANT)
        )
        all_chunks = list(res.scalars().all())

    guide_chunks = []
    episodes = []
    for ch in all_chunks:
        try:
            meta = json.loads(ch.meta_json or "{}")
        except Exception:
            meta = {}
        st = meta.get("source_type") or ""
        if meta.get("type") == "conversation_episode":
            episodes.append((meta.get("call_uuid"), ch.content))
        elif st == "upload":
            guide_chunks.append((ch.meta_json, ch.content or ""))
    print(f"guide chunks={len(guide_chunks)} episodes={len(episodes)}", flush=True)
    if not guide_chunks:
        # fall back to any non-episode chunk
        for ch in all_chunks:
            guide_chunks.append((ch.meta_json, ch.content or ""))
        print(f"(no upload chunks; using all {len(guide_chunks)} chunks as guide)", flush=True)

    results = []
    for call_uuid, content in episodes:
        call_rows = []
        for qi, (q, a) in enumerate(_parse_episode(content)):
            topk = _keyword_rank(guide_chunks, q)
            chunk_text = "\n\n".join(f"[{i}] {t[:900]}" for i, (_, _, t) in enumerate(topk))
            try:
                sc = await _gemma_score(q, a, chunk_text, model, base)
                score, issues, verdict = int(sc.get("score", 0)), sc.get("issues", []), sc.get("verdict", "fail")
            except Exception as exc:
                # Conservative lexical fallback: token overlap of answer with guide chunks
                atoks = set(content_tokens(a))
                g = set(content_tokens(chunk_text))
                overlap = len(atoks & g) / max(1, len(atoks))
                score, issues, verdict = max(1, round(overlap * 10)), ["gemma_failed_fallback"], "fail" if overlap < 0.4 else "pass"
            call_rows.append(
                {
                    "call": (call_uuid or "")[:8],
                    "q": q[:110],
                    "a": a[:200],
                    "score": score,
                    "issues": issues,
                    "verdict": verdict,
                }
            )
            print(f"  {sys.argv[0]} {call_uuid[:8]} q{qi} score={score} {verdict}", flush=True)
        mean = round(sum(r["score"] for r in call_rows) / max(1, len(call_rows)), 2) if call_rows else 0.0
        results.append({"call": (call_uuid or "")[:8], "n_questions": len(call_rows), "mean_score": mean, "rows": call_rows})

    with open(OUT, "w") as f:
        json.dump(results, f, indent=1, ensure_ascii=False)
    total = sum(r["n_questions"] for r in results)
    scored = [r["mean_score"] for r in results]
    fails = sum(1 for r in results for row in r["rows"] if row["verdict"] == "fail")
    print(f"\nAggregated: {len(results)} calls, {total} questions, fails={fails}, mean call score={round(sum(scored)/max(1,len(scored)),2)}")
    print(f"saved -> {OUT}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
