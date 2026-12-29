"""
Self-Training SLM Mini IVR Model (Domain-Agnostic & Conversational)
===================================================================
A fast, lightweight local Small Language / Retrieval-Conversational model owned
by the platform that automatically trains/distills itself whenever ANY guide or
data is ingested:

  1. Reads all ingested documents & chunks for the tenant from PostgreSQL.
  2. Uses Ollama (Gemma) when available to distill each section into natural
     conversational Q&A pairs + spoken summaries; seamlessly falls back to
     extractive sentence/fact distillation if Ollama is offline/slow.
  3. Computes TF-IDF weights across the ingested corpus so domain vocabulary
     (farming, healthcare, banking, telecom, HR, education, etc.) is ranked
     accurately with zero hardcoded domain assumptions.
  4. Persists the trained model to `data/slm_mini_ivr_model.json` and
     hot-reloads the live singleton immediately (no server restart needed).
  5. At call time, answers meta-intents (greeting, identity, capabilities) and
     domain queries conversationally with multi-turn follow-up context, either
     as a grounded draft for Ollama or directly as a zero-latency voice brain.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from providers.chat.ollama_native import is_ollama_url, ollama_chat_sync

logger = logging.getLogger(__name__)

MODEL_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "slm_mini_ivr_model.json"

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "can", "could",
    "do", "does", "did", "for", "from", "get", "give", "got", "has", "have",
    "he", "her", "here", "him", "his", "i", "if", "in", "into", "is",
    "it", "its", "just", "know", "like", "me", "more", "my", "no", "not", "of",
    "on", "or", "our", "out", "please", "say", "she", "should", "so", "some",
    "tell", "than", "that", "the", "their", "them", "then", "there", "these",
    "they", "this", "to", "us", "was", "we", "were", "which", "will", "with",
    "would", "yes", "you", "your", "about", "also", "any", "much", "many",
    "very", "want", "need", "help",
})

# Keep WH / intent words — they disambiguate "what is X" vs "who can apply for X"
_INTENT_KEEP = frozenset({
    "how", "what", "when", "where", "who", "why", "fee", "fees", "cost", "charge",
    "charges", "document", "documents", "papers", "checklist", "eligib", "eligibility",
    "apply", "application", "needed", "require", "required", "processing", "time",
    "days", "released", "release", "payment", "instalment", "benefit", "update",
    "correct", "correction", "duplicate", "steps",
})


_TOKEN_ALIASES = {
    "fees": "fee",
    "charges": "charge",
    "documents": "document",
    "docs": "document",
    "doc": "document",
    "papers": "document",
    "aadhar": "aadhaar",
}


def _tokenize(text: str) -> List[str]:
    tokens = re.findall(r"[a-z0-9\u0900-\u097f\u0b00-\u0b7f]{2,}", (text or "").lower())
    out: List[str] = []
    for t in tokens:
        t = _TOKEN_ALIASES.get(t, t)
        if t in _INTENT_KEEP or t not in _STOPWORDS:
            out.append(t)
    return out


def _detect_intent(text: str) -> str:
    """Coarse ask-type for curated Q&A disambiguation."""
    q = (text or "").lower()
    # Benefit / money amount (e.g. Subhadra) is NOT a government fee question
    if re.search(r"\b(how much|kitna|amount)\b", q) and re.search(
        r"\b(money|benefit|rupees?|rs\.?|given|pay(?:ment)?|instalment|yojana|scheme)\b", q
    ):
        if not re.search(r"\b(fee|fees|cost|charge|charges|price)\b", q):
            return "amount"
    if re.search(r"\b(fee|fees|cost|charge|charges|price)\b", q) or re.search(
        r"\bhow much\b.*\b(fee|fees|cost|charge|price)\b|\b(fee|fees|cost|charge|price)\b.*\bhow much\b",
        q,
    ):
        return "fee"
    if re.search(
        r"\bage\s+limit\b|\btill\s+what\s+age\b|\bup\s+to\s+what\s+age\b|"
        r"\bhow\s+old\b|\bunmarried\b|\bmarried\b|\bcriteria\b|\beligib",
        q,
    ):
        return "eligibility"
    if re.search(
        r"\b(student|minor|child|children|kids?|guardian|family members?|"
        r"whose income|who(?:se)? income)\b",
        q,
    ):
        return "eligibility"
    # "Can a child/minor apply…" / STT doubles like "can a child can apply" — not how-to-apply
    if re.search(
        r"\bcan (?:a |an |the )?(?:\w+\s+){0,3}(?:child|children|minor|kid|student|guardian|"
        r"unmarried|married).{0,40}\b(?:apply|get|obtain|take|eligible)\b",
        q,
    ) or re.search(
        r"\b(?:child|children|minor|kid).{0,40}\bcan\s+apply\b",
        q,
    ):
        return "eligibility"
    if re.search(r"\b(processing|how long|days|timeline|time taken|tat)\b", q):
        return "timing"
    # Definition / overview before docs — "what do you mean by legal documents?"
    # must not become documents intent just because the service name contains "documents".
    if re.search(
        r"\b(?:what do you mean by|what(?:'s| is)|tell me about|explain|meaning(?:\s+of)?)\b",
        q,
    ) or (
        re.search(r"\bdetails\b", q)
        and not re.search(
            r"\b(?:docs?|documents|papers|checklist|proofs?).{0,16}(?:needed|required)\b|"
            r"\bwhat (?:docs?|documents|papers)\b",
            q,
        )
    ):
        return "definition"
    # Who/eligibility before bare "documents" token (service name "legal documents").
    if re.search(r"\b(who (?:can|may)|eligib|qualify|eligible|criteria)\b", q):
        return "eligibility"
    # Docs/papers asks — require checklist framing, not the service name alone.
    q_docs = re.sub(r"\blegal\s+documents?\b", "legal_service", q)
    if re.search(
        r"\bwhat (?:docs?|documents|papers|proofs?)\b"
        r"|\b(?:docs?|documents|papers|checklist|proofs?).{0,24}(?:needed|required|need)\b"
        r"|\b(?:needed|required|need).{0,24}(?:docs?|documents|papers|checklist|proofs?)\b"
        r"|\bwhat (?:do i |to )?need\b",
        q_docs,
    ):
        return "documents"
    # Status/track before apply — "check application status" must not become apply.
    if re.search(
        r"\b(status|track|tracking|pending|in progress)\b|"
        r"\bcheck(?:ing)?\s+(?:my\s+)?(?:complaint|application|ticket|pension)\b",
        q,
    ):
        return "status"
    if re.search(
        r"\b(complaint|complain|grievance|ticket)\b|"
        r"\b(?:file|register|lodge)\s+(?:a\s+)?complaint\b",
        q,
    ):
        return "complaint"
    # "where can I apply / where to visit for application" is location — not how/process
    if (
        (re.search(r"\bwhere\b", q) and re.search(r"\b(?:apply|get|submit|go|visit|application)\b", q))
        or re.search(
            r"\b(?:visit|go to|which)\b.{0,24}\b(?:centre|center|office|kendra|apply|application)\b",
            q,
        )
        or re.search(r"\bkahan\b", q)
        or re.search(r"\bwhich (?:centre|center|office|kendra)\b", q)
        or re.search(r"\b(?:verify|verified|verification)\b", q)
    ):
        return "location"
    if re.search(r"\b(how (?:do|to)|apply|application|steps|process|reject|rejected|correction|correct|mistake|error)\b", q):
        return "apply"
    if re.search(r"\b(when|released|release|payment|instalment)\b", q):
        return "timing"
    if re.search(r"\b(why|purpose|used for|use for|required for what|scholarship|college admission)\b", q) or (
        re.search(r"\bneeded for\b", q)
        and not re.search(r"\b(docs?|document|documents|papers|checklist|proofs?)\b", q)
    ):
        return "purpose"
    if re.search(r"\b(what is|tell me about|explain|meaning)\b", q):
        return "definition"
    return "general"


_SERVICE_ENTITIES = (
    # Do not map bare "yojana" → Subhadra (Madhu Babu Pension Yojana must stay pension-only).
    ("subhadra", ("subhadra",)),
    (
        "caste",
        (
            "caste",
            "scheduled caste",
            "scheduled tribe",
            "sc certificate",
            "st certificate",
            "obc certificate",
            "sebc certificate",
            "sc cert",
            "st cert",
            "obc cert",
            "sebc cert",
        ),
    ),
    ("income", ("income",)),
    ("aadhaar", ("aadhaar", "aadhar")),
    ("pan", ("pan",)),
    ("bonafide", ("bonafide",)),
    ("residence", ("residence", "residential", "resident certificate", "resident cert")),
    ("voter", ("voter", "epic", "form 6", "form 8")),
    ("legal", ("legal", "affidavit", "notar", "heir", "attorney", "poa", "rental", "rent agreement")),
    ("pension", ("pension", "madhu babu", "mbpy", "ssepd")),
    ("complaint", ("complaint", "complain", "grievance", "ticket")),
)

# Whisper often mangles Subhadra → Subhadras / Subhadraya / Subhadrai / etc.
_SUBHADRA_STT_RE = re.compile(
    r"\bsubhadr[a-z]{0,4}\b|\bsuvadr[a-z]{0,3}\b|\bsuvadha\b",
    re.IGNORECASE,
)


def _normalize_stt_entities(text: str) -> str:
    """Rewrite common STT mangling so curated matching sees canonical service names."""
    s = text or ""
    s = _SUBHADRA_STT_RE.sub("Subhadra", s)
    # Whisper often hears KYC as KYD / K Y C.
    s = re.sub(r"(?i)\bvideo\s*kyd\b", "Video KYC", s)
    s = re.sub(r"(?i)\bk\s*y\s*d\b", "KYC", s)
    s = re.sub(r"(?i)\bk\s*y\s*c\b", "KYC", s)
    s = re.sub(r"(?i)\billegal\s+documents?\b", "legal documents", s)
    s = re.sub(r"(?i)\bstudent\s+certificates?\b", "bonafide certificate", s)
    s = re.sub(r"सूभ\s*द़?रा|सुभ\s*द़?रा|सू\s*भगदरा|सुभदरा|सुबदरा|सॉभत?दरा", "सुभद्रा", s)
    s = re.sub(r"सुभद्रा\s+की\s+योजना", "सुभद्रा योजना", s)
    s = re.sub(r"हुयजिना|युयजिना|योजिना|हुर्युना|हुरयुना|यु+ना", "योजना", s)
    s = re.sub(r"बारहें|बारे\s*हैं|बारेम", "बारे में", s)
    s = re.sub(r"बोनफाइड|बोना\s*फाइड", "बोनाफाइड", s)
    s = re.sub(r"निबास|नीवास", "निवास", s)
    s = re.sub(r"आधार\s*काड|अधार", "आधार", s)
    s = re.sub(r"पैन\s*काड|पेन\s*कार्ड", "पैन कार्ड", s)
    s = re.sub(r"(?i)\baadhar\b", "Aadhaar", s)
    # Whisper mangles Aadhaar → Aadhaswara / Aadhaswar / Adhar / etc.
    s = re.sub(
        r"(?i)\ba+d+h+a+[a-z]{0,6}\b|\badhar\b|\badhaar\b|\baadhaa?r\b",
        "Aadhaar",
        s,
    )
    # Menu STT: "manual list" / "manu list" often means the service menu.
    s = re.sub(
        r"(?i)\b(?:complete\s+|full\s+|whole\s+|entire\s+)?"
        r"(?:manual|manu|meno|menue)\s+list\b",
        "menu list",
        s,
    )
    s = re.sub(r"(?i)\bbona\s*fide\b", "bonafide", s)
    # Filler / hesitation often breaks exact-index keys ("What is legal documents? uh").
    s = re.sub(r"(?i)\b(?:uh+|um+|erm+|ahh+)\b", " ", s)
    # Compact spaced caste category letters: "S C certificate" → "SC certificate".
    s = re.sub(r"(?i)\bs\s*c\s+(certificate|cert)\b", r"SC \1", s)
    s = re.sub(r"(?i)\bs\s*t\s+(certificate|cert)\b", r"ST \1", s)
    s = re.sub(r"(?i)\bo\s*b\s*c\s+(certificate|cert)\b", r"OBC \1", s)
    s = re.sub(r"(?i)\bs\s*e\s*b\s*c\s+(certificate|cert)\b", r"SEBC \1", s)
    # Drop polite/STT prefixes ("sir What is…", "please can you tell me…").
    s = re.sub(
        r"(?i)^(?:(?:sir|madam|ji|hello|hi|hey|actually|just asking|one question)\b[\s,]*)+",
        "",
        s,
    )
    s = re.sub(
        r"(?i)^(?:please\s+|can you tell me\s+|i need to know\s+)+",
        "",
        s,
    )
    # Drop trailing channel/place tails so exact index hits
    # ("…certificate? in <place>", "… online", "… at <centre name>").
    s = re.sub(r"(?i)[\s,?]+(?:online|urgently|please)\s*$", "", s)
    s = re.sub(r"(?i)[\s,?]+\bat\s+\w+(?:\s+\w+){0,3}\s*$", "", s)
    s = re.sub(r"(?i)[\s,?]+\bin\s+\w+\s*$", "", s)
    s = re.sub(r"\s+", " ", s).strip(" ?!,.")
    return s


def _service_entities(text: str) -> set[str]:
    q = _normalize_stt_entities(text or "").lower()
    hit: set[str] = set()
    for name, keys in _SERVICE_ENTITIES:
        if any(re.search(rf"\b{re.escape(k)}\b", q) for k in keys):
            hit.add(name)
    # Fuzzy Subhadra catch-all for residual STT variants
    if "subhadra" not in hit and _SUBHADRA_STT_RE.search(q):
        hit.add("subhadra")
    # SC/ST/OBC/SEBC + certificate phrasing (after normalize)
    if "caste" not in hit and re.search(
        r"\b(?:sc|st|obc|sebc)\s+(?:certificate|cert)\b|"
        r"\bscheduled\s+(?:caste|tribe)\b",
        q,
    ):
        hit.add("caste")
    return hit


# IVR menu service_key → SLM entity name used by _service_entities / curated cards
_PREFERRED_CATEGORY_ENTITY: Dict[str, str] = {
    "subhadra": "subhadra",
    "legal_documents": "legal",
    "legal": "legal",
    "caste_certificate": "caste",
    "caste": "caste",
    "income_certificate": "income",
    "income": "income",
    "residence_certificate": "residence",
    "residence": "residence",
    "bonafide_certificate": "bonafide",
    "bonafide": "bonafide",
    "aadhaar": "aadhaar",
    "pan": "pan",
    "voter": "voter",
    "voter_id": "voter",
}


def preferred_category_entity(category: Optional[str]) -> Optional[str]:
    """Map IVR selected_service / preferred_category to an SLM entity token."""
    key = (category or "").strip().lower()
    if not key or key in {"general", "complaint", "complaint_status", "crm_complaint_status"}:
        return None
    return _PREFERRED_CATEGORY_ENTITY.get(key)


def _intents_compatible(query_intent: str, entry_intent: str) -> bool:
    """True when curated intent tag may answer this ask (timing≈processing)."""
    qi = (query_intent or "").strip()
    ei = (entry_intent or "").strip()
    if not ei or qi in {"", "general"}:
        return True
    if qi == ei:
        return True
    return {qi, ei} <= {"timing", "processing"}


_SUBHADRA_ONLY_RE = re.compile(
    r"\bsubhadra\b|\bN\s*F\s*S\s*A\b|\bS\s*F\s*S\s*S\b|\bration[- ]card\b|"
    r"\b14678\b|\bone four six seven eight\b|\b(?:two|2(?:\.0)?)\s+lakh\s+fifty\s+thousand\b|"
    r"\b2\.?5\s+lakh\b|\b2,?50,?000\b|subhadra\.odisha\.gov\.in",
    re.IGNORECASE,
)


def _answer_conflicts_with_topic(query_entities: set[str], answer: str) -> bool:
    """Block known cross-service leakage before a retrieved card is spoken."""
    return "income" in query_entities and "subhadra" not in query_entities and bool(
        _SUBHADRA_ONLY_RE.search(answer or "")
    )


def _bigrams(tokens: Sequence[str]) -> set[Tuple[str, str]]:
    if len(tokens) < 2:
        return set()
    return {(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)}


def _collapse_spaced_acronyms(text: str) -> str:
    """Turn TTS-unfriendly 'I D' / 'O B C' into ID / OBC."""
    s = text or ""
    replacements = (
        (r"\bI\s+D\b", "ID"),
        (r"\bE\s+P\s+I\s+C\b", "EPIC"),
        (r"\bS\s+E\s+B\s+C\b", "SEBC"),
        (r"\bO\s+B\s+C\b", "OBC"),
        (r"\bS\s+C\b", "SC"),
        (r"\bS\s+T\b", "ST"),
        (r"\bC\s+S\s+C\b", "CSC"),
        (r"\bP\s+A\s+N\b", "PAN"),
        (r"\bU\s+I\s+D\s+A\s*I?\b", "UIDAI"),
    )
    for pat, repl in replacements:
        s = re.sub(pat, repl, s, flags=re.IGNORECASE)
    return s


def _polish_spoken_sentence(text: str, *, max_chars: int = 420) -> str:
    """Make curated answers sound like complete, correct spoken sentences."""
    s = _clean_spoken(text, max_chars=max_chars)
    if not s:
        return s
    s = _collapse_spaced_acronyms(s)
    s = re.sub(r"\s+([,.;:!?])", r"\1", s)
    s = re.sub(r"([,;:])(\S)", r"\1 \2", s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    # Capitalize sentence starts (English/basic Latin).
    parts = re.split(r"(?<=[.!?।])\s+", s)
    fixed: List[str] = []
    for part in parts:
        p = part.strip()
        if not p:
            continue
        if p[0].isalpha() and p[0].islower():
            p = p[0].upper() + p[1:]
        fixed.append(p)
    s = " ".join(fixed).strip() if fixed else s
    if s and s[-1] not in ".?!।":
        s += "."
    return s


def _clean_spoken(text: str, max_chars: int = 340) -> str:
    s = " ".join((text or "").split()).strip()
    s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
    s = re.sub(r"^\s*[-*•#]+\s*", "", s)
    s = re.sub(r"\[[^\]]+\]", "", s).strip()
    # Strip brochure / page artifacts before IVR playback
    s = re.sub(r"(?i)^page\s+\d+\s*", "", s)
    s = re.sub(
        r"(?i)^(Income Certificate|PAN Card Services?|Bonafide Certificate|Aadhaar Card Services?|"
        r"Residence Certificate|Caste Certificate|Subhadra Scheme|Legal Documents?|Voter ID[^\s.]*)\s+",
        "",
        s,
    )
    s = re.sub(r"(?i)\bthe\s+website\s+describes\s+(?:an?\s+)?", "", s)
    s = re.sub(r"(?i)\bthe\s+services\s+page\s+advertises\s+", "Help is available for ", s)
    s = re.sub(r"[\u007f•]+", " ", s)
    s = " ".join(s.split()).strip()
    if re.search(r"(?i)^\s*(?:an?\s+)?income\s+certificate\s+as\s+", s):
        s = re.sub(r"(?i)^\s*(?:an?\s+)?income\s+certificate\s+as\s+", "An income certificate is ", s)
    s = _collapse_spaced_acronyms(s)
    if len(s) <= max_chars:
        return s
    cut = s[:max_chars]
    last_end = max(cut.rfind("."), cut.rfind("!"), cut.rfind("?"))
    if last_end >= max_chars // 2:
        return cut[: last_end + 1].strip()
    return cut.rstrip(" ,;:-") + "."


def _split_clean_sentences(text: str) -> List[str]:
    # Strip page markers/headers like "-- 1 of 11 --" or "Title | Research date: ..."
    lines: List[str] = []
    for raw_line in (text or "").splitlines():
        line = " ".join(raw_line.split()).strip()
        if not line:
            continue
        if "|" in line and ("date" in line.lower() or "directory" in line.lower()):
            continue
        if re.match(r"^--\s*\d+\s+of\s+\d+\s*--$", line, re.IGNORECASE):
            continue
        lines.append(line)
    joined = " ".join(lines)
    raw_sents = re.split(r"(?<=[.!?।])\s+", joined)
    out: List[str] = []
    for s in raw_sents:
        s = _clean_spoken(s, max_chars=360)
        if len(s) >= 25 and len(s.split()) >= 5:
            out.append(s)
    return out


def _extractive_distill_section(section_title: str, section_text: str) -> Dict[str, Any]:
    """Deterministic zero-LLM distillation fallback so SLM training always succeeds."""
    sentences = _split_clean_sentences(section_text)
    if not sentences:
        return {"summary": "", "qa_pairs": []}

    summary = _clean_spoken(" ".join(sentences[:2]), max_chars=320)
    qa_pairs: List[Dict[str, Any]] = []

    # Pair 1: Overview question for the section
    if section_title and len(section_title) >= 3:
        qa_pairs.append({
            "question": f"Tell me about {section_title}",
            "answer": summary,
            "section": section_title,
            "keywords": _tokenize(f"{section_title} {summary}")[:16],
            "source": "extractive_distilled",
        })

    # Pair 2..N: Sentence-level factual entries (sliding 1-2 sentence windows)
    for idx, sent in enumerate(sentences[:10]):
        window = sent
        if idx + 1 < len(sentences) and len(sent) < 140:
            window = _clean_spoken(f"{sent} {sentences[idx + 1]}", max_chars=340)
        toks = _tokenize(f"{section_title} {window}")
        if len(toks) < 3:
            continue
        qa_pairs.append({
            "question": f"{section_title}: {' '.join(toks[:8])}",
            "answer": window,
            "section": section_title,
            "keywords": toks[:20],
            "source": "extractive_distilled",
        })

    return {"summary": summary, "qa_pairs": qa_pairs}


async def _ollama_distill_section(
    section_title: str,
    section_text: str,
    *,
    timeout_seconds: float = 25.0,
) -> Optional[Dict[str, Any]]:
    """Use Ollama (Gemma) to distill a section into natural conversational Q&A pairs."""
    base_url = os.getenv("OLLAMA_BASE_URL", "").strip().rstrip("/")
    model_name = os.getenv("OLLAMA_GEMMA_MODEL", "gemma2:2b").strip()
    if not base_url:
        return None

    # Support both OpenAI-compatible (/v1/chat/completions) and native Ollama (/api/chat)
    root = base_url[:-3] if base_url.endswith("/v1") else base_url
    endpoint = f"{root}/v1/chat/completions"

    system_prompt = (
        "You train a conversational telephone helpline assistant from any ingested document. "
        "Given a document section, output ONLY valid JSON (no markdown) with:\n"
        '{"summary": "1-2 natural spoken sentences summarizing this section", '
        '"qa_pairs": [{"q": "natural question a caller would ask", "a": "concise 1-2 sentence spoken answer strictly from the text"}]}\n'
        "Generate 3 to 5 Q&A pairs. Use ONLY facts present in the text. Never invent numbers, dates, or names."
    )
    user_prompt = f"Section: {section_title}\n\nContent:\n{section_text[:2200]}"
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.1,
        "max_tokens": 550,
        "stream": False,
    }

    def _call() -> str:
        if is_ollama_url(base_url):
            return ollama_chat_sync(
                base_url,
                model_name,
                payload["messages"],
                temperature=payload["temperature"],
                max_tokens=payload["max_tokens"],
                timeout=timeout_seconds,
            )
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            choices = data.get("choices") or []
            if choices:
                return ((choices[0].get("message") or {}).get("content") or "").strip()
            return ((data.get("message") or {}).get("content") or "").strip()

    try:
        raw = await asyncio.to_thread(_call)
        cleaned = re.sub(r"^```(?:json)?", "", raw.strip(), flags=re.MULTILINE)
        cleaned = re.sub(r"```$", "", cleaned.strip(), flags=re.MULTILINE).strip()
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1:
            return None
        parsed = json.loads(cleaned[start : end + 1])
        if not isinstance(parsed, dict):
            return None
        qa_out: List[Dict[str, Any]] = []
        for item in (parsed.get("qa_pairs") or []):
            if not isinstance(item, dict):
                continue
            q = str(item.get("q") or item.get("question") or "").strip()
            a = _clean_spoken(str(item.get("a") or item.get("answer") or ""), max_chars=340)
            if q and a and len(a) >= 15:
                qa_out.append({
                    "question": q,
                    "answer": a,
                    "section": section_title,
                    "keywords": _tokenize(f"{section_title} {q} {a}")[:20],
                    "source": "ollama_distilled",
                })
        summary = _clean_spoken(str(parsed.get("summary") or ""), max_chars=320)
        if qa_out or summary:
            return {"summary": summary, "qa_pairs": qa_out}
    except Exception as exc:
        logger.debug(f"[SLM Trainer] Ollama distillation skipped for '{section_title[:40]}': {exc}")
    return None


@dataclass
class SLMResponse:
    text: str
    confidence: float
    section: str
    source: str  # "slm_meta" | "slm_ollama_distilled" | "slm_extractive_distilled" | "slm_summary"
    matched_question: str = ""


def _norm_question_key(text: str) -> str:
    """Normalize question text for exact/instant catalog lookup.

    Drops filler stopwords but keeps WH/intent words so near-identical
    phrasings ("What documents needed" vs "What documents are needed") collide.
    """
    toks = re.findall(r"[a-z0-9\u0900-\u097f\u0b00-\u0b7f]+", (text or "").lower())
    out: List[str] = []
    for t in toks:
        t = _TOKEN_ALIASES.get(t, t)
        if t in _INTENT_KEEP or t not in _STOPWORDS:
            out.append(t)
    return " ".join(out)


def _split_multi_question(query: str) -> List[str]:
    """Split a caller turn into sub-questions only when it clearly joins 2+ intents."""
    q = (query or "").strip()
    if not q or len(q) < 18:
        return []
    parts = [p.strip(" ?!.,") for p in re.split(r"\s+(?:and|aur|और|ଏବଂ|ଓ)\s+|;\s*", q, flags=re.IGNORECASE) if p.strip()]
    if len(parts) < 2 or len(parts) > 3:
        return []
    intent_kw = (
        "what", "how", "who", "when", "where", "fee", "fees", "cost", "document", "eligib", "apply", "status", "time", "days",
        "क्या", "कैसे", "कौन", "कब", "फीस", "शुल्क", "दस्तावेज", "पात्रता", "आवेदन", "अप्लाई", "स्थिति", "कितने दिन",
        "kya", "kaise", "kaun", "kab", "kitni", "kitna", "dastavej", "patrata", "banaye", "chahiye", "lagenge",
        "କଣ", "କେମିତି", "କିଏ", "କେବେ", "ଫି", "ଡକୁମେଣ୍ଟ", "ଯୋଗ୍ୟତା", "ଆବେଦନ", "ସ୍ଥିତି",
    )
    if sum(1 for p in parts if any(k in p.lower() for k in intent_kw)) >= 2:
        return parts
    return []


def _resolve_multilang_followup(query: str, conversation_history: Optional[Sequence[Any]] = None) -> str:
    """Offline Hindi/Odia follow-up resolver using active topic from conversation_history."""
    q = (query or "").strip().lower()
    if not q:
        return ""
    intent_rules = [
        (("आवेदन कैसे", "हांवेदन", "आ वेदन", "अवेदन", "वेदन कैसे", "अप्लाई कैसे", "कैसे आवेदन", "कैसे करे", "कैसे करें", "कैसे बनेगा", "aavedan kaise", "apply kaise", "kaise apply", "kaise kare", "kaise karen", "kaise banega", "how to apply", "ଆବେଦନ କେମିତି", "କେମିତି କରିବି"), "how to apply"),
        (("दस्तावेज", "दस्तावेज़", "कागज", "कागज़", "डॉक्यूमेंट", "dastavej", "kagaj", "kagaz", "document", "ଡକୁମେଣ୍ଟ", "କାଗଜପତ୍ର"), "what documents are required"),
        (("पात्रता", "योग्यता", "कौन पात्र", "patrata", "yogyata", "kaun patra", "eligib", "ଯୋଗ୍ୟତା", "କିଏ ଯୋଗ୍ୟ"), "who is eligible"),
        (("फीस", "शुल्क", "कितना पैसा", "कितना खर्च", "fees", "fee", "shulk", "kitna paisa", "kitna kharch", "ଫି", "ଖର୍ଚ୍ଚ"), "what is the fee"),
        (("स्थिति", "स्टेटस", "कब मिलेगा", "sthiti", "status", "kab milega", "ସ୍ଥିତି", "ଷ୍ଟାଟସ୍", "କେବେ ମିଳିବ"), "how to check status"),
        (("कितना समय", "कितने दिन", "kitna samay", "kitna time", "kitne din", "କେତେ ଦିନ", "କେତେ ସମୟ"), "how long does it take"),
    ]
    en_intent = ""
    for keys, en_phrase in intent_rules:
        if any(k in q for k in keys):
            en_intent = en_phrase
            break
    if not en_intent:
        return ""
    topic_rules = [
        (("सुभद्रा", "subhadra", "ସୁଭଦ୍ରା"), "Subhadra scheme"),
        (("पैन", "pan", "ପାନ"), "PAN card"),
        (("आय प्रमाण", "income", "ଆୟ ପ୍ରମାଣ"), "income certificate"),
        (("जाति", "जातीय", "caste", "ଜାତି"), "caste certificate"),
        (("निवास", "residence", "domicile", "ବାସିନ୍ଦା"), "residence certificate"),
        (("आधार", "aadhaar", "ଆଧାର"), "Aadhaar"),
        (("वोटर", "voter", "epic", "ଭୋଟର"), "voter ID"),
        (("राशन", "ration", "ରାସନ"), "ration card"),
        (("पेंशन", "pension", "ପେନସନ"), "pension"),
    ]
    # Search latest query + recent history in reverse
    texts = [q]
    for m in reversed(list(conversation_history or [])):
        content = getattr(m, "content", None)
        if content is None and isinstance(m, dict):
            content = m.get("content")
        if content:
            texts.append(str(content).lower())
    for t in texts:
        for keys, topic_name in topic_rules:
            if any(k in t for k in keys):
                return f"{topic_name} {en_intent}"
    return en_intent


def _slm_translate(text: str, src_lang: str, dst_lang: str) -> str:
    """Translate short IVR queries/answers via OpenRouter (if configured) or local Ollama."""
    t = (text or "").strip()
    if not t or src_lang == dst_lang:
        return t
    import os
    import requests as _req

    if dst_lang == "en":
        prompt = (
            f"Translate this {src_lang} or Hinglish (Hindi written in English letters) phone-call question into concise natural English. "
            "Output ONLY the English translation.\n\nText: " + t
        )
    elif dst_lang == "hi":
        prompt = (
            "Rewrite into warm, natural, everyday spoken Hindi (Devanagari) like a friendly human helpline executive on a phone call. "
            "Answer directly with only the essential facts asked; skip unrelated notes, labels, or filler. "
            "Never output labels like 'विषय:', 'चाबी:', 'Topic:', 'Key:', or 'Q intent='. "
            "Do NOT translate 'Sure' as 'सूर' (use 'बिल्कुल,' or 'जी हाँ,' or start directly). "
            "Keep Subhadra -> सुभद्रा, PAN -> पैन कार्ड, eDistrict -> ई-डिस्ट्रिक्ट. "
            "Preserve all numbers, amounts, and rules accurately. "
            "Output ONLY the spoken Hindi reply.\n\nText: " + t
        )
    else:
        prompt = (
            "Rewrite into warm, natural, everyday spoken Odia (Odia script) like a friendly human helpline executive on a phone call. "
            "Answer directly with only the essential facts asked; skip unrelated notes, labels, or filler. "
            "Never output labels like 'Topic:', 'Key:', or 'Q intent='. "
            "Keep Subhadra -> ସୁଭଦ୍ରା, PAN -> ପାନ୍ କାର୍ଡ, eDistrict -> ଇ-ଡିଷ୍ଟ୍ରିକ୍ଟ. "
            "Preserve all numbers, amounts, and rules accurately. "
            "Output ONLY the spoken Odia reply.\n\nText: " + t
        )

    or_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if or_key:
        or_base = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
        or_model = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
        try:
            r = _req.post(
                f"{or_base}/chat/completions",
                headers={"Authorization": f"Bearer {or_key}", "Content-Type": "application/json"},
                json={
                    "model": or_model,
                    "temperature": 0.1,
                    "max_tokens": 350,
                    "messages": [{"role": "user", "content": prompt}],
                },
                timeout=12,
            )
            if r.status_code == 200:
                choices = r.json().get("choices") or []
                if choices:
                    out = ((choices[0].get("message") or {}).get("content") or "").strip()
                    out = re.sub(r"\*+|`+|#+\s*", "", out).strip()
                    if out:
                        return out
        except Exception as exc:
            logger.debug("[SLM Translate/OpenRouter] %s->%s failed: %s", src_lang, dst_lang, exc)

    base = os.getenv("OLLAMA_BASE_URL", "http://192.168.1.102:11434/v1").rstrip("/")
    if "openrouter.ai" in base.lower():
        return text
    chat_url = base[:-3] + "/api/chat" if base.endswith("/v1") else base + "/api/chat"
    model = os.getenv("OLLAMA_GEMMA_MODEL", "gemma2:2b")
    try:
        r = _req.post(
            chat_url,
            proxies={"http": None, "https": None},
            json={
                "model": model,
                "stream": False,
                "keep_alive": "30m",
                "options": {"temperature": 0.1, "num_predict": 220},
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=15,
        )
        if r.status_code == 200:
            out = (r.json().get("message") or {}).get("content", "").strip()
            out = re.sub(r"\*+|`+|#+\s*", "", out).strip()
            return out
    except Exception as exc:
        logger.debug("[SLM Translate] %s->%s failed: %s", src_lang, dst_lang, exc)
    return ""


class SLMMiniIVRModel:
    """Own self-training, domain-agnostic conversational mini IVR model."""

    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        self.model_path = model_path
        self.helpline_name: str = "AI Helpline"
        self.tenant_id: str = ""
        self.document_titles: List[str] = []
        self.topics: List[str] = []
        self.section_summaries: Dict[str, str] = {}
        self.qa_pairs: List[Dict[str, Any]] = []
        self.idf: Dict[str, float] = {}
        self.trained_at: Optional[str] = None
        self.ollama_distilled_sections: int = 0
        self.extractive_sections: int = 0
        self._exact_index: Dict[str, Dict[str, Any]] = {}
        self._load_if_exists()

    def _rebuild_exact_index(self) -> None:
        idx: Dict[str, Dict[str, Any]] = {}
        for entry in self.qa_pairs:
            if str(entry.get("source") or "") != "curated_guide":
                continue
            key = _norm_question_key(str(entry.get("question") or ""))
            if key and key not in idx:
                idx[key] = entry
        self._exact_index = idx

    def _load_if_exists(self) -> None:
        if not self.model_path.exists():
            return
        try:
            data = json.loads(self.model_path.read_text(encoding="utf-8"))
            self.load_from_dict(data)
        except Exception as exc:
            logger.warning(f"[SLM Mini IVR] Could not load {self.model_path}: {exc}")

    def load_from_dict(self, data: Dict[str, Any]) -> None:
        self.helpline_name = str(data.get("helpline_name") or "AI Helpline")
        self.tenant_id = str(data.get("tenant_id") or "")
        self.document_titles = list(data.get("document_titles") or [])
        self.topics = list(data.get("topics") or [])
        self.section_summaries = dict(data.get("section_summaries") or {})
        self.qa_pairs = list(data.get("qa_pairs") or [])
        self.idf = {str(k): float(v) for k, v in (data.get("idf") or {}).items()}
        self.trained_at = data.get("trained_at")
        self.ollama_distilled_sections = int(data.get("ollama_distilled_sections") or 0)
        self.extractive_sections = int(data.get("extractive_sections") or 0)
        self._rebuild_exact_index()
        if not self._exact_index and hasattr(self, "merge_curated_guide_qa"):
            try:
                self.merge_curated_guide_qa()
            except Exception as exc:
                logger.debug(f"[SLM Mini IVR] Curated Q&A auto-merge skipped: {exc}")

    def _neural_match(self, query: str, language: str = "en", min_sim: float = 0.80) -> Optional[SLMResponse]:
        """Multilingual neural embedding fallback (intfloat/multilingual-e5-base) over curated Q&As."""
        if not query or not self.qa_pairs:
            return None
        # Skip neural match on short follow-ups with no explicit topic/entity so CAG+RAG keeps conversation context
        if len(query.split()) <= 5 and not _service_entities(query) and not any(
            k in query for k in ("सुभद्रा", "आय", "जाति", "निवास", "पैन", "आधार", "वोटर", "बोनाफाइड", "ସୁଭଦ୍ରା", "ଆୟ", "ଜାତି", "ବାସସ୍ଥାନ", "ପାନ୍", "ଆଧାର", "ଭୋଟର")
        ):
            return None
        try:
            import numpy as np
            from sentence_transformers import SentenceTransformer
        except Exception:
            return None

        if not hasattr(self, "_neural_model") or self._neural_model is None:
            try:
                from providers.embeddings.sentence_transformers import SentenceTransformersEmbeddingAdapter
                _model_key = "intfloat/multilingual-e5-base"
                _shared = SentenceTransformersEmbeddingAdapter._GLOBAL_MODELS.get(_model_key)
                if _shared is not None:
                    self._neural_model = _shared
                else:
                    self._neural_model = SentenceTransformer(_model_key, device="cpu", local_files_only=True)
                    SentenceTransformersEmbeddingAdapter._GLOBAL_MODELS[_model_key] = self._neural_model
            except Exception:
                try:
                    self._neural_model = SentenceTransformer("intfloat/multilingual-e5-base", device="cpu")
                except Exception:
                    return None

        # Check language-specific multilingual_kb.json first for hi / or
        if language in ("hi", "or"):
            kb_path = Path("data/multilingual_kb.json")
            if not kb_path.exists():
                return None
            if not hasattr(self, "_ml_kb_cache"):
                self._ml_kb_cache = {}
            if language not in self._ml_kb_cache:
                try:
                    recs = [
                        r for r in json.loads(kb_path.read_text(encoding="utf-8"))
                        if r.get("language") == language and r.get("answer") and r.get("question")
                    ]
                except Exception:
                    recs = []
                if recs:
                    embs = self._neural_model.encode(
                        ["passage: " + str(r["question"]) for r in recs],
                        normalize_embeddings=True,
                        batch_size=64,
                    )
                    self._ml_kb_cache[language] = (recs, np.asarray(embs, dtype=np.float32))
                else:
                    self._ml_kb_cache[language] = ([], None)
            recs, mat = self._ml_kb_cache[language]
            if not recs or mat is None:
                return None
            q_emb = self._neural_model.encode("query: " + query, normalize_embeddings=True)
            sims = mat @ np.asarray(q_emb, dtype=np.float32)
            best_idx = int(np.argmax(sims))
            best_sim = float(sims[best_idx])
            if best_sim < max(min_sim, 0.89):
                return None
            best = recs[best_idx]
            return SLMResponse(
                text=str(best["answer"]),
                confidence=round(best_sim, 3),
                section=str(best.get("topic") or "general"),
                source="slm_multilingual_kb",
                matched_question=str(best["question"]),
            )

        if not hasattr(self, "_neural_index") or self._neural_index is None:
            seen_ans = set()
            entries = []
            for e in self.qa_pairs:
                ans = str(e.get("answer") or "").strip()
                q = str(e.get("question") or "").strip()
                if not ans or not q or ans in seen_ans:
                    continue
                seen_ans.add(ans)
                entries.append(e)
                if len(entries) >= 400:
                    break
            if not entries:
                return None
            embs = self._neural_model.encode(
                ["passage: " + str(e.get("question") or "") for e in entries],
                normalize_embeddings=True,
                batch_size=64,
            )
            self._neural_index = (entries, np.asarray(embs, dtype=np.float32))

        entries, mat = self._neural_index
        q_emb = self._neural_model.encode("query: " + query, normalize_embeddings=True)
        sims = mat @ np.asarray(q_emb, dtype=np.float32)
        best_idx = int(np.argmax(sims))
        best_sim = float(sims[best_idx])
        if best_sim < min_sim:
            return None
        best = entries[best_idx]
        return SLMResponse(
            text=str(best.get("answer") or ""),
            confidence=round(best_sim, 3),
            section=str(best.get("topic") or "general"),
            source="slm_neural_e5",
            matched_question=str(best.get("question") or ""),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": "1.0",
            "helpline_name": self.helpline_name,
            "tenant_id": self.tenant_id,
            "document_titles": self.document_titles,
            "topics": self.topics,
            "section_summaries": self.section_summaries,
            "qa_pairs": self.qa_pairs,
            "idf": self.idf,
            "trained_at": self.trained_at,
            "ollama_distilled_sections": self.ollama_distilled_sections,
            "extractive_sections": self.extractive_sections,
        }

    def save(self) -> None:
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        self.model_path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    def status(self) -> Dict[str, Any]:
        return {
            "ready": bool(self.qa_pairs or self.section_summaries),
            "helpline_name": self.helpline_name,
            "tenant_id": self.tenant_id,
            "document_titles": self.document_titles,
            "topics_count": len(self.topics),
            "topics": self.topics[:12],
            "qa_pairs_count": len(self.qa_pairs),
            "ollama_distilled_sections": self.ollama_distilled_sections,
            "extractive_sections": self.extractive_sections,
            "vocab_size": len(self.idf),
            "trained_at": self.trained_at,
        }

    def _compute_idf(self, entries: Sequence[Dict[str, Any]]) -> Dict[str, float]:
        doc_freq: Dict[str, int] = {}
        n_docs = max(1, len(entries))
        for item in entries:
            toks = set(_tokenize(f"{item.get('question', '')} {item.get('answer', '')} {item.get('section', '')}"))
            for t in toks:
                doc_freq[t] = doc_freq.get(t, 0) + 1
        return {
            t: round(math.log((n_docs + 1.0) / (df + 1.0)) + 1.0, 4)
            for t, df in doc_freq.items()
        }

    def train_from_sections(
        self,
        *,
        helpline_name: str,
        tenant_id: str,
        document_titles: List[str],
        sections: List[Tuple[str, str]],
        ollama_results: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Build & save the SLM mini-model from parsed sections + optional Ollama distillations."""
        ollama_results = ollama_results or {}
        qa_pairs: List[Dict[str, Any]] = []
        section_summaries: Dict[str, str] = {}
        topics: List[str] = []
        ollama_count = 0
        extractive_count = 0

        for sec_title, sec_text in sections:
            clean_title = " ".join((sec_title or "").split()).strip() or "General"
            if clean_title not in topics and clean_title.lower() != "general":
                topics.append(clean_title)

            oll = ollama_results.get(clean_title)
            ext = _extractive_distill_section(clean_title, sec_text)

            if oll and (oll.get("qa_pairs") or oll.get("summary")):
                ollama_count += 1
                if oll.get("summary"):
                    section_summaries[clean_title] = oll["summary"]
                elif ext.get("summary"):
                    section_summaries[clean_title] = ext["summary"]
                qa_pairs.extend(oll.get("qa_pairs") or [])
                # Keep extractive entries too as safety net for exact factual phrases
                qa_pairs.extend((ext.get("qa_pairs") or [])[:4])
            else:
                extractive_count += 1
                if ext.get("summary"):
                    section_summaries[clean_title] = ext["summary"]
                qa_pairs.extend(ext.get("qa_pairs") or [])

        self.helpline_name = helpline_name or "AI Helpline"
        self.tenant_id = tenant_id
        self.document_titles = document_titles
        self.topics = topics[:20]
        self.section_summaries = section_summaries
        self.qa_pairs = qa_pairs
        self.idf = self._compute_idf(qa_pairs)
        self.trained_at = datetime.now(timezone.utc).isoformat()
        self.ollama_distilled_sections = ollama_count
        self.extractive_sections = extractive_count
        self._rebuild_exact_index()
        if not self._exact_index and hasattr(self, "merge_curated_guide_qa"):
            try:
                self.merge_curated_guide_qa()
            except Exception as exc:
                logger.debug(f"[SLM Mini IVR] Curated Q&A auto-merge skipped: {exc}")
        self.save()
        logger.info(
            "[SLM Mini IVR] Trained for '%s': %d topics, %d QA pairs (ollama=%d, extractive=%d)",
            self.helpline_name,
            len(self.topics),
            len(self.qa_pairs),
            ollama_count,
            extractive_count,
        )
        return self.status()

    def merge_curated_catalog(self, catalog_path: str | Path) -> Dict[str, Any]:
        """Prepend curated spoken Q&A (guide-only) so IVR prefers natural answers.

        Expands optional `variants` / `aliases` lists into separate Q&A rows that
        share the same guide-faithful answer (WH permutations: what/why/where/when/how).
        """
        path = Path(catalog_path)
        if not path.exists():
            raise FileNotFoundError(str(path))
        data = json.loads(path.read_text(encoding="utf-8"))
        curated_raw = list(data.get("qa_pairs") or [])
        curated: List[Dict[str, Any]] = []
        seen_q: set[str] = set()
        for item in curated_raw:
            a = _clean_spoken(str(item.get("answer") or ""), max_chars=420)
            if not a:
                continue
            base_kws = item.get("keywords") or _tokenize(f"{item.get('question', '')} {a}")
            questions = [str(item.get("question") or "").strip()]
            for alt in list(item.get("variants") or []) + list(item.get("aliases") or []):
                questions.append(str(alt or "").strip())
            section = str(item.get("section") or "Guide")
            intent = str(item.get("intent") or "").strip()
            for q in questions:
                if not q:
                    continue
                q_key = " ".join(q.lower().split())
                if q_key in seen_q:
                    continue
                seen_q.add(q_key)
                kws = list(base_kws)[:20] + _tokenize(q)[:8]
                # Dedupe keywords while preserving order
                kw_out: List[str] = []
                kw_seen: set[str] = set()
                for k in kws:
                    ks = str(k).strip().lower()
                    if not ks or ks in kw_seen:
                        continue
                    kw_seen.add(ks)
                    kw_out.append(str(k).strip())
                entry = {
                    "question": q,
                    "answer": a,
                    "section": section,
                    "keywords": kw_out[:28],
                    "source": "curated_guide",
                }
                if intent:
                    entry["intent"] = intent
                service = str(item.get("service") or "").strip()
                if service:
                    entry["service"] = service
                for lang_key in ("answer_hi", "answer_or", "answer_hinglish", "answer_odia"):
                    v = str(item.get(lang_key) or "").strip()
                    if v:
                        entry[lang_key] = _clean_spoken(v, max_chars=420)
                curated.append(entry)
        if data.get("helpline_name"):
            self.helpline_name = str(data["helpline_name"])
        # Curated first so equal scores prefer spoken guide answers. Drop the
        # superseded 18–60 Subhadra extraction from the old centre brochure;
        # the official guideline-backed catalog says 21 to below 60.
        retained: List[Dict[str, Any]] = []
        for entry in self.qa_pairs:
            if str(entry.get("source") or "") == "curated_guide":
                continue
            section = str(entry.get("section") or "").lower()
            answer = str(entry.get("answer") or "")
            if "subhadra" in section and re.search(r"\b18\s*(?:[–-]|to)\s*60\b", answer, re.I):
                continue
            retained.append(entry)
        self.qa_pairs = curated + retained
        self.idf = self._compute_idf(self.qa_pairs)
        self.trained_at = datetime.now(timezone.utc).isoformat()
        self._rebuild_exact_index()
        if not self._exact_index and hasattr(self, "merge_curated_guide_qa"):
            try:
                self.merge_curated_guide_qa()
            except Exception as exc:
                logger.debug(f"[SLM Mini IVR] Curated Q&A auto-merge skipped: {exc}")
        self.save()
        logger.info(
            "[SLM Mini IVR] Merged %d curated guide Q&As incl. WH variants (total qa=%d, exact_index=%d)",
            len(curated),
            len(self.qa_pairs),
            len(self._exact_index),
        )
        return self.status()

    def answer_meta(
        self,
        query: str,
        language: str = "en",
        conversation_history: Optional[Sequence[Any]] = None,
    ) -> Optional[SLMResponse]:
        """Handle everyday phone conversation: greetings, identity, repeat, thanks, goodbye."""
        q = " ".join((query or "").lower().split()).strip(" ?!.,")
        if not q:
            return None
        if language != "en":
            return self._neural_match(query, language=language)

        hl = self.helpline_name or "AI Helpline"
        lang = (language or "en").lower()
        if lang not in ("en", "hi", "or"):
            lang = "en"

        def _meta(en: str, hi: str, od: str) -> SLMResponse:
            text = {"en": en, "hi": hi, "or": od}.get(lang, en)
            return SLMResponse(text=text, confidence=1.0, section="_meta", source="slm_meta")

        def _last_assistant() -> str:
            for m in reversed(list(conversation_history or [])):
                role = getattr(m, "role", None)
                if role is None and isinstance(m, dict):
                    role = m.get("role")
                content = getattr(m, "content", None)
                if content is None and isinstance(m, dict):
                    content = m.get("content")
                if str(role or "") == "assistant":
                    spoken = str(content or "").strip()
                    if spoken:
                        return spoken
            return ""

        # Clarify a term just used in the previous assistant turn
        # ("what do you mean by centre" after "bring proofs to the centre").
        clarify = re.search(
            r"^(?:ok[,.]?\s*)?(?:what do you mean by|what(?:'s| is)(?:\s+a|\s+the)?|"
            r"which|where is(?:\s+the)?|explain)\s+(.+)$",
            q,
        )
        if clarify:
            term = re.sub(r"[^\w\s\u0900-\u097f\u0b00-\u0b7f]", "", clarify.group(1)).strip().lower()
            term = re.sub(r"^(a|an|the)\s+", "", term).strip()
            prev = _last_assistant().lower()
            term_in_prev = bool(term) and (
                term in prev
                or any(alias in prev for alias in (term, term.replace("center", "centre"), term.replace("centre", "center")))
            )
            common_service_term = bool(
                re.fullmatch(
                    r"(centr(?:e|er)s?|kendra|kendras|office|offices|portal|portals|"
                    r"channel|channels|proofs?|papers?)",
                    term or "",
                )
            )
            if term and (term_in_prev or (common_service_term and prev)):
                if re.search(r"centr|kendra", term):
                    return _meta(
                        "By centre I mean a Jana Seva Kendra or Mo Seba Kendra — "
                        "the local service centre that helps you submit the application. "
                        "The government office still verifies and issues the certificate.",
                        "सेन्टर से मतलब जन सेवा केंद्र या मो सेवा केंद्र है — "
                        "वहीं आवेदन जमा कराने में मदद मिलती है। प्रमाणपत्र सरकारी दफ़्तर ही जारी करता है।",
                        "ସେଣ୍ଟର ଅର୍ଥ ଜନ ସେବା କେନ୍ଦ୍ର କିମ୍ବା ମୋ ସେବା କେନ୍ଦ୍ର — "
                        "ସେଠାରେ ଆବେଦନ ଜମା କରିବାରେ ସାହାଯ୍ୟ ମିଳେ। ପ୍ରମାଣପତ୍ର ସରକାରୀ କାର୍ଯ୍ୟାଳୟ ଜାରି କରେ।",
                    )
                if re.search(r"\boffice", term):
                    return _meta(
                        "By office I mean the concerned government office that verifies your papers "
                        "and issues the certificate. The service centre only helps you apply.",
                        "ऑफिस से मतलब संबंधित सरकारी दफ़्तर है जो कागज़ात जाँच कर प्रमाणपत्र जारी करता है। "
                        "सेवा केंद्र केवल आवेदन में मदद करता है।",
                        "ଅଫିସ ଅର୍ଥ ସମ୍ପର୍କିତ ସରକାରୀ କାର୍ଯ୍ୟାଳୟ ଯେଉଁଠି କାଗଜପତ୍ର ଯାଞ୍ଚ କରି ପ୍ରମାଣପତ୍ର ଜାରି ହୁଏ।",
                    )
                if re.search(r"portal|channel", term):
                    return _meta(
                        "By portal I mean the official online channel for that service, "
                        "for example edistrict.odisha.gov.in for many certificates.",
                        "पोर्टल से मतलब उस सेवा का आधिकारिक ऑनलाइन चैनल है, "
                        "जैसे कई प्रमाणपत्रों के लिए edistrict.odisha.gov.in।",
                        "ପୋର୍ଟାଲ ଅର୍ଥ ସେହି ସେବାର ଅଧିକାରିକ ଅନଲାଇନ୍ ଚ୍ୟାନେଲ, ଯଥା ଅନେକ ପ୍ରମାଣପତ୍ର ପାଇଁ edistrict.odisha.gov.in।",
                    )

        # Never promise / guarantee approvals, validity, or benefit payouts.
        # Tolerate STT: "legally varied" ≈ "legally valid".
        # Leave multi-clause compounds to the compound answerer (siblings must not be dropped).
        if re.search(
            r"\b(guarantee|guaranteed|promise|definitely (?:get|receive|approve)|"
            r"sure (?:to|i will) (?:get|receive)|cannot be rejected|"
            r"won't get rejected|will not (?:be )?rejected|"
            r"legally\s+valid|legally\s+varied|legal\s+validity)\b",
            q,
        ):
            if (
                len(re.findall(r"\b(?:and|also)\b", q)) >= 1
                and len(q.split()) >= 16
                and re.search(
                    r"\b(?:bonafide|caste|income|residence|aadhaar|pan|voter|subhadra|"
                    r"apply|institute|college|simultaneously|online)\b",
                    q,
                )
            ):
                return None
            if re.search(
                r"\b(?:affidavit|notary|notarisation|agreement|attorney|poa)\b|"
                r"\blegal(?:ly)?\s+(?:valid|varied|document|paper)\b|"
                r"\blegal\s+document\b",
                q,
            ):
                return _meta(
                    "No, Jana Seva cannot guarantee that a legal document will be legally valid. "
                    "Validity depends on correct drafting, stamp duty, signatures, witnesses, "
                    "notarisation or registration where required, and the law that applies. "
                    "We can help prepare a draft; a lawyer or the concerned authority confirms validity.",
                    "नहीं, जन सेवा गारंटी नहीं दे सकती कि कानूनी दस्तावेज़ वैध होगा। "
                    "वैधता सही ड्राफ्ट, स्टाम्प, हस्ताक्षर और जहाँ ज़रूरी हो नोटरी या रजिस्ट्रेशन पर निर्भर करती है।",
                    "ନା, ଜନ ସେବା ଗ୍ୟାରେଣ୍ଟି ଦେଇପାରିବ ନାହିଁ ଯେ ଆଇନଗତ ଦଲିଲ ବୈଧ ହେବ। "
                    "ବୈଧତା ସଠିକ୍ ଡ୍ରାଫ୍ଟ, ଷ୍ଟାମ୍ପ, ସ୍ୱାକ୍ଷର ଏବଂ ଆବଶ୍ୟକ ନୋଟାରୀ/ରେଜିଷ୍ଟ୍ରେସନ ଉପରେ ନିର୍ଭର କରେ।",
                )
            if re.search(r"\b(?:accept|acceptance)\b", q) and re.search(
                r"\b(?:organisation|organization|office|where i submit|submit it)\b", q
            ):
                return _meta(
                    "No, Jana Seva cannot guarantee acceptance by the organisation where you submit "
                    "a certificate or document. That organisation decides after its own checks. "
                    "Ask them their format and validity rules before you apply.",
                    "नहीं, जन सेवा गारंटी नहीं दे सकती कि जहाँ आप जमा करेंगे वह संस्था स्वीकार करेगी। "
                    "स्वीकृति उस संस्था के नियमों पर निर्भर करती है।",
                    "ନା, ଜନ ସେବା ଗ୍ୟାରେଣ୍ଟି ଦେଇପାରିବ ନାହିଁ ଯେ ଯେଉଁ ସଂସ୍ଥାରେ ଆପଣ ଜମା କରିବେ ସେ ଗ୍ରହଣ କରିବ।",
                )
            if re.search(r"\bsubhadra\b", q) or re.search(r"\b(?:receive|financial|assistance|benefit|money)\b", q):
                return _meta(
                    "No, Jana Seva cannot guarantee that you will receive Subhadra financial assistance. "
                    "Payment happens only after government verification and approval under the official "
                    "Subhadra eligibility rules. Check status on subhadra.odisha.gov.in or helpline "
                    "one four six seven eight.",
                    "नहीं, जन सेवा गारंटी नहीं दे सकती कि आपको सुभद्रा सहायता मिलेगी। "
                    "भुगतान सरकारी जाँच और पात्रता मंज़ूरी के बाद ही होता है।",
                    "ନା, ଜନ ସେବା ଗ୍ୟାରେଣ୍ଟି ଦେଇପାରିବ ନାହିଁ ଯେ ଆପଣ ସୁଭଦ୍ରା ସହାୟତା ପାଇବେ। "
                    "ସରକାରୀ ଯାଞ୍ଚ ଓ ଅନୁମୋଦନ ପରେ ହିଁ ପେମେଣ୍ଟ ହୁଏ।",
                )
            return _meta(
                "No, Jana Seva cannot guarantee approval. The concerned government authority decides "
                "after checking eligibility and documents. Submit accurate papers and track the status.",
                "नहीं, जन सेवा मंज़ूरी की गारंटी नहीं दे सकती। संबंधित सरकारी कार्यालय पात्रता और "
                "कागज़ात जाँच कर फ़ैसला करता है।",
                "ନା, ଜନ ସେବା ଅନୁମୋଦନର ଗ୍ୟାରେଣ୍ଟି ଦେଇପାରିବ ନାହିଁ। ସମ୍ପର୍କିତ ସରକାରୀ କାର୍ଯ୍ୟାଳୟ "
                "ଯୋଗ୍ୟତା ଓ କାଗଜପତ୍ର ଯାଞ୍ଚ କରି ନିଷ୍ପତ୍ତି ନିଏ।",
            )

        # Pure greeting only — "hello I want to apply…" must fall through to catalog/RAG.
        _greet = re.match(
            r"^(hi+|hello+|hey+|namaste|namaskar|good morning|good afternoon|good evening|"
            r"pranam|ନମସ୍କାର|नमस्ते|नमस्कार|hola)\b[\s,!.]*",
            q,
        )
        if _greet:
            _rest = q[_greet.end() :].strip(" ?.!,")
            if not _rest:
                return _meta(
                    f"Hello! You're through to {hl}. How can I help you today?",
                    f"नमस्ते! आप {hl} पर हैं। आज मैं आपकी कैसे मदद कर सकती हूँ?",
                    f"ନମସ୍କାର! ଆପଣ {hl}ରେ ଅଛନ୍ତି। ଆଜି ମୁଁ ଆପଣଙ୍କୁ କିପରି ସାହାଯ୍ୟ କରିପାରିବି?",
                )
            # Strip lead greeting and continue matching on the real ask.
            q = _rest
        elif q in (
            "hi", "hello", "hey", "namaste", "namaskar", "good morning", "good afternoon", "good evening",
            "pranam", "ନମସ୍କାର", "नमस्ते", "नमस्कार", "hola",
        ):
            return _meta(
                f"Hello! You're through to {hl}. How can I help you today?",
                f"नमस्ते! आप {hl} पर हैं। आज मैं आपकी कैसे मदद कर सकती हूँ?",
                f"ନମସ୍କାର! ଆପଣ {hl}ରେ ଅଛନ୍ତି। ଆଜି ମୁଁ ଆପଣଙ୍କୁ କିପରି ସାହାଯ୍ୟ କରିପାରିବି?",
            )

        # Where are you / office location — must run before "how are you".
        if re.search(
            r"\b(where are you|where r you|where're you|where is your (?:office|centre|center|kendra|location)|"
            r"your (?:office|centre|center) (?:address|location)|aap kahan|tum kahan|"
            r"ଆପଣ କେଉଁଠି|आप कहाँ)\b",
            q,
        ) or q in ("where are you", "where r you", "where is your office", "aap kahan ho", "आप कहाँ हो"):
            return _meta(
                "Our listed address is Jana Seva Kendra, Kalabuda, Kendrapara, Odisha, "
                "pin seven five four one five three. How else can I help?",
                "हमारा सूचीबद्ध पता जन सेवा केंद्र, कालबुड़ा, केंद्रापड़ा, ओडिशा, "
                "पिन सात पाँच चार एक पाँच तीन है। और कैसे मदद करूँ?",
                "ଆମ ତାଲିକାଭୁକ୍ତ ଠିକଣା ଜନ ସେବା କେନ୍ଦ୍ର, କାଳବୁଡ଼ା, କେନ୍ଦ୍ରାପଡ଼ା, ଓଡ଼ିଶା, "
                "ପିନ୍ ସାତ ପାଞ୍ଚ ଚାରି ଏକ ପାଞ୍ଚ ତିନି। ଆଉ କିପରି ସାହାଯ୍ୟ କରିବି?",
            )

        # Where to visit/apply with no named service — clarify fast (avoid RAG/off-topic).
        # If recent history already named a service, fall through so sticky expand can bind.
        if re.search(
            r"\bwhere\b.+\b(?:visit|apply|application|go|submit)\b|"
            r"\b(?:visit|go to)\b.+\b(?:centre|center|office|kendra|apply|application)\b|"
            r"\bwhere (?:should|do|can) i (?:visit|go|apply)\b",
            q,
        ) and not _service_entities(q):
            _hist_has_service = False
            if conversation_history:
                try:
                    from services.conversation.dialogue_state import detect_topics as _dt

                    for _m in reversed(list(conversation_history)[-6:]):
                        if getattr(_m, "role", None) != "user":
                            continue
                        if _dt(str(getattr(_m, "content", "") or "")) or _service_entities(
                            str(getattr(_m, "content", "") or "")
                        ):
                            _hist_has_service = True
                            break
                except Exception:
                    _hist_has_service = False
            if not _hist_has_service:
                return _meta(
                    "For most applications, visit a Jana Seva Kendra or C S C, or apply online on "
                    "eDistrict Odisha. Subhadra is on subhadra.odisha.gov.in. "
                    "Which service are you applying for — Subhadra, caste, income, residence, "
                    "bonafide, Aadhaar, PAN, or voter ID?",
                    "अधिकतर आवेदनों के लिए जन सेवा केंद्र या सी एस सी जाएँ, या ई-डिस्ट्रिक्ट ओडिशा पर "
                    "ऑनलाइन करें। सुभद्रा subhadra.odisha.gov.in पर है। आप किस सेवा के लिए आवेदन कर रहे हैं?",
                    "ଅଧିକାଂଶ ଆବେଦନ ପାଇଁ ଜନ ସେବା କେନ୍ଦ୍ର କିମ୍ବା C S C କୁ ଯାଆନ୍ତୁ, କିମ୍ବା eDistrict ଓଡ଼ିଶାରେ "
                    "ଅନଲାଇନ୍ କରନ୍ତୁ। ସୁଭଦ୍ରା subhadra.odisha.gov.in ରେ। ଆପଣ କେଉଁ ସେବା ପାଇଁ ଆବେଦନ କରୁଛନ୍ତି?",
                )

        # Video KYC (STT often hears KYD) — not a Jana Seva catalogue service.
        if re.search(r"\b(?:video\s*)?kyc\b|\bvideo\s*kyd\b|\bkyd\b", q):
            return _meta(
                "I don't handle Video K Y C on this line. I can help with Subhadra Scheme, "
                "certificates, Aadhaar, PAN, voter ID, or legal documents. Which of those do you need?",
                "इस लाइन पर वीडियो के वाई सी नहीं होता। मैं सुभद्रा, प्रमाण पत्र, आधार, पैन, "
                "मतदाता पहचान या कानूनी दस्तावेज़ में मदद कर सकती हूँ। आपको किसकी ज़रूरत है?",
                "ଏହି ଲାଇନରେ ଭିଡିଓ K Y C ନାହିଁ। ମୁଁ ସୁଭଦ୍ରା, ପ୍ରମାଣପତ୍ର, ଆଧାର, ପ୍ୟାନ, "
                "ଭୋଟର ଆଇଡି କିମ୍ବା ଆଇନଗତ ଦଲିଲରେ ସାହାଯ୍ୟ କରିପାରିବି। ଆପଣଙ୍କୁ କେଉଁଟି ଦରକାର?",
            )

        # How are you / small talk (do not match "where are you")
        if re.search(
            r"\b(how are you|how r you|how're you|kais[e]? ho|kaise ho|kemon acho|"
            r"sab theek|all good|how's it going)\b",
            q,
        ) or q in ("kaise ho", "kaisi ho", "kemiti achha", "କେମିତି ଅଛ"):
            return _meta(
                "I'm doing well, thank you for asking. How can I help you today?",
                "मैं ठीक हूँ, पूछने के लिए धन्यवाद। बताइए, आज मैं आपकी कैसे मदद करूँ?",
                "ମୁଁ ଭଲ ଅଛି, ପଚାରିଥିବାରୁ ଧନ୍ୟବାଦ। କୁହନ୍ତୁ, ଆଜି ମୁଁ କିପରି ସାହାଯ୍ୟ କରିବି?",
            )

        # Identity / Name (incl. STT / chat slang: hu r u, who r u, whoru)
        if re.search(
            r"\b(what(?:'s| is) your name|who are you|who r you|who r u|who ru|hu r u|"
            r"who're you|whoru|your name|introduce yourself|"
            r"aap kaun|tum kaun|aapka naam|keun aapa|ଆପଣ କିଏ|ଆପଣଙ୍କ ନାମ)\b",
            q,
        ) or q in (
            "who are you", "who r u", "who ru", "hu r u", "who r you", "whoru", "wru",
            "your name", "aap kaun ho", "tum kaun ho", "आप कौन हो", "ଆପଣ କିଏ",
        ):
            return _meta(
                f"You're speaking with the {hl} assistant. I help with government service information. "
                f"What would you like to know?",
                f"आप {hl} की सहायक से बात कर रहे हैं। मैं सरकारी सेवाओं की जानकारी में मदद करती हूँ। "
                f"आप क्या जानना चाहते हैं?",
                f"ଆପଣ {hl} ସହାୟକଙ୍କ ସହ କଥା ହେଉଛନ୍ତି। ମୁଁ ସରକାରୀ ସେବା ସୂଚନାରେ ସାହାଯ୍ୟ କରେ। "
                f"ଆପଣ କଣ ଜାଣିବାକୁ ଚାହାଁନ୍ତି?",
            )

        # Repeat last answer
        if re.search(
            r"\b(repeat|say (?:that |it )?again|once more|one more time|pardon|"
            r"come again|what did you say|didn't (?:hear|catch)|can'?t hear|"
            r"dobara|ek baar (?:aur|phir)|phir se|fir se|baar baar|"
            r"ପୁଣି|ଆଉଥରେ|ଦୋହରା)\b",
            q,
        ) or q in (
            "again", "repeat", "pardon", "sorry what", "what", "huh", "haan",
            "dobara bolo", "ek baar aur", "phir se bolo", "फिर से", "दोबारा", "ପୁଣି କୁହ",
        ):
            # Bare "haan"/"what" alone are too ambiguous for transfer flows — only treat
            # clear repeat phrases, or short "again"/"pardon".
            if q in ("haan", "what", "huh", "han", "ha"):
                return None
            # "repeat this/the menu" belongs to IVR spoken nav — do not steal as answer-repeat.
            if re.search(r"\b(?:menu|options|choices|services)\b", q):
                return None
            prev = _last_assistant()
            if prev:
                lead = {
                    "en": "Sure, I'll say that again. ",
                    "hi": "ज़रूर, मैं दोबारा बताती हूँ। ",
                    "or": "ନିଶ୍ଚୟ, ମୁଁ ପୁଣି କହୁଛି। ",
                }[lang]
                return SLMResponse(
                    text=_clean_spoken(lead + prev, max_chars=480),
                    confidence=1.0,
                    section="_meta",
                    source="slm_meta_repeat",
                )
            return _meta(
                "I'm sorry, I don't have a previous answer to repeat. Please ask your question again.",
                "माफ़ कीजिए, दोहराने के लिए पिछला जवाब मेरे पास नहीं है। अपना सवाल फिर से पूछिए।",
                "କ୍ଷମା କରନ୍ତୁ, ପୁଣି କହିବା ପାଇଁ ପୂର୍ବ ଉତ୍ତର ନାହିଁ। ଦୟାକରି ପ୍ରଶ୍ନ ପୁଣି ପଚାରନ୍ତୁ।",
            )

        # Thanks / acknowledgment
        if re.search(
            r"\b(thank(?:s| you)|thx|thanku|shukriya|dhanyavad|dhanyabaad|"
            r"thanks a lot|thank you so much|badiya|bahut accha|"
            r"ଧନ୍ୟବାଦ|धन्यवाद|शुक्रिया)\b",
            q,
        ) or q in ("ok thanks", "okay thanks", "thank you", "thanks", "thnx"):
            return _meta(
                "You're welcome. Is there anything else I can help you with?",
                "आपका स्वागत है। क्या और कुछ मदद चाहिए?",
                "ଆପଣଙ୍କୁ ସ୍ୱାଗତ। ଆଉ କିଛି ସାହାଯ୍ୟ ଦରକାର କି?",
            )

        # Affirmative meaning: "yes" after "anything else?" / ticket success → ask next need.
        # Prevents TF-IDF sticky retrieval (e.g. caste answer after a caste-related complaint).
        _affirm_bare = q in {
            "yes", "yeah", "yep", "yup", "sure", "sure please", "yes please", "yes pls",
            "haan", "han", "ha", "ji", "ji haan", "haaji", "ha ji", "sahi",
            "हाँ", "हां", "जी", "जी हाँ", "ହଁ", "ହଉ",
        } or bool(
            re.fullmatch(
                r"(?:yes|yeah|yep|yup|sure|haan|han|ha|ji)(?:\s+(?:please|pls|ji))?|"
                r"हाँ|हां|जी(?:\s*हाँ)?|ହଁ",
                q,
            )
        )
        if _affirm_bare:
            prev_l = _last_assistant().lower()
            offered_more = bool(
                re.search(
                    r"anything else|any other|is there anything|"
                    r"what(?:\s+else)?\s+(?:can|would|do)\s+you|"
                    r"would you also like|would you like to know|another question|"
                    r"successfully registered|ticket number|"
                    r"और कुछ|किसी अन्य|जानना चाहेंगे|ଆଉ କିଛି|ଅନ୍ୟ କୌଣସି|ଜାଣିବାକୁ",
                    prev_l,
                )
            )
            if offered_more:
                return _meta(
                    "Sure — what would you like help with next?",
                    "ज़रूर — आगे किसमें मदद चाहिए?",
                    "ନିଶ୍ଚୟ — ଆଗକୁ କେଉଁଥିରେ ସାହାଯ୍ୟ ଦରକାର?",
                )
            return _meta(
                "Could you tell me what you need help with? "
                "For example Subhadra, caste, income, residence, bonafide, Aadhaar, PAN, "
                "Voter ID, or say register complaint.",
                "कृपया बताइए किसमें मदद चाहिए? जैसे सुभद्रा, जाति, आय, निवास, बोनाफाइड, आधार, पैन, "
                "मतदाता पहचान, या शिकायत दर्ज कहें।",
                "ଦୟାକରି କୁହନ୍ତୁ କେଉଁଥିରେ ସାହାଯ୍ୟ ଦରକାର? ଯେପରି ସୁଭଦ୍ରା, ଜାତି, ଆୟ, ବାସସ୍ଥାନ, ବୋନାଫାଇଡ, ଆଧାର, ପ୍ୟାନ୍, "
                "ଭୋଟର୍ ଆଇଡି, କିମ୍ବା ଅଭିଯୋଗ ପଞ୍ଜୀକରଣ କହନ୍ତୁ।",
            )

        # Soft acknowledgments (not bare yes/no — those handled above / transfer confirm)
        if q in (
            "ok", "okay", "alright", "all right", "got it", "understood", "fine",
            "theek", "theek hai", "thik hai", "achha", "acha", "sahi hai",
            "okay ji", "ok ji", "hmm", "hm", "right",
            "ଠିକ୍", "ଠିକ ଅଛି", "ठीक है", "अच्छा",
        ):
            return _meta(
                "Alright. If you have another question, I'm right here.",
                "ठीक है। और कोई सवाल हो तो पूछ सकते हैं।",
                "ଠିକ୍ ଅଛି। ଆଉ କିଛି ପ୍ରଶ୍ନ ଥିଲେ ପଚାରନ୍ତୁ।",
            )

        # Goodbye / end call — phrasing must trigger telephony auto-drop
        if re.search(
            r"\b(bye+|goodbye|good bye|see you|talk later|that's all|that is all|"
            r"nothing else|no more questions|bas itna|bas|end (?:the )?call|"
            r"cut (?:the )?call|hang\s*up|hangup|drop (?:the )?call|"
            r"disconnect(?: (?:the |this )?call)?|please disconnect|"
            r"ok bye|okay bye|thank(?:s| you)? bye|alvida|phir milenge|"
            r"ବିଦାୟ|अलविदा)\b",
            q,
        ) or q in (
            "bye", "goodbye", "bye bye", "ok bye", "okay bye", "thank you bye", "bas",
            "disconnect", "disconnect the call", "please disconnect", "please disconnect the call",
        ):
            return _meta(
                "Okay, you can drop the call now. Have a wonderful day!",
                "ठीक है, अब आप कॉल काट सकते हैं। आपका दिन शुभ हो!",
                "ଠିକ୍ ଅଛି, ଆପଣ ଏବେ କଲ୍ କାଟିପାରିବେ। ଆପଣଙ୍କ ଦିନ ଶୁଭ ହେଉ!",
            )

        # Wait / hold on
        if re.search(
            r"\b(wait|hold on|one minute|one sec|ek minute|ek min|ruk jao|rukna|"
            r"hold please|just a moment|ଅପେକ୍ଷା|रुकना|एक मिनट)\b",
            q,
        ):
            return _meta(
                "Of course, take your time. I'm right here when you're ready.",
                "ज़रूर, आप अपना समय लीजिए। जब तैयार हों, मैं यहीं हूँ।",
                "ନିଶ୍ଚୟ, ଆପଣ ସମୟ ନିଅନ୍ତୁ। ପ୍ରସ୍ତୁତ ହେଲେ ମୁଁ ଏଠି ଅଛି।",
            )

        # Speak slower / clearer
        if re.search(
            r"\b(speak slow(?:ly)?|slowly please|too fast|bolo dheere|dheere bolo|"
            r"clearly|louder|volume|ଧୀରେ|धीरे)\b",
            q,
        ):
            return _meta(
                "Alright, I'll keep it short and clear. What would you like to know?",
                "ठीक है, मैं साफ़ और छोटा बताऊँगी। आप क्या जानना चाहते हैं?",
                "ଠିକ୍ ଅଛି, ମୁଁ ସଂକ୍ଷିପ୍ତ ଓ ସ୍ପଷ୍ଟ କହିବି। ଆପଣ କଣ ଜାଣିବାକୁ ଚାହାଁନ୍ତି?",
            )

        # Help / I don't understand
        if (
            re.search(
                r"\b(help me|i need help|don't understand|did not understand|"
                r"samajh nahi|samajh nhi|confused|kya karu|"
                r"ବୁଝିପାରିଲି ନାହିଁ|समझ नहीं)\b",
                q,
            )
            and not _service_entities(q)
        ) or q in ("help", "madad", "help please"):
            return _meta(
                "Of course — you can ask about Subhadra, caste certificate, income certificate, "
                "Aadhaar, PAN, residence, bonafide, or voter ID. What do you need help with?",
                "ज़रूर — आप सुभद्रा, कास्ट सर्टिफिकेट, इनकम सर्टिफिकेट, आधार, पैन, रेसिडेंस, "
                "बोनाफाइड या वोटर आईडी के बारे में पूछ सकते हैं। किसमें मदद चाहिए?",
                "ନିଶ୍ଚୟ — ଆପଣ ସୁଭଦ୍ରା, ଜାତି ପ୍ରମାଣପତ୍ର, ଆୟ ପ୍ରମାଣପତ୍ର, ଆଧାର, ପ୍ୟାନ, "
                "ବସତି, ବୋନାଫାଇଡ କିମ୍ବା ଭୋଟର ଆଇଡି ବିଷୟରେ ପଚାରିପାରିବେ। କେଉଁଥିରେ ସାହାଯ୍ୟ ଦରକାର?",
            )

        # "What are you doing?" / "what are you up to?" — chitchat, NOT a service follow-up
        if re.search(
            r"\b(what are you doing|what(?:'re| are) you up to|are you (?:still )?there|"
            r"kya kar rahi|kya kar rahe|କଣ କରୁଛ)\b",
            q,
        ):
            return _meta(
                f"I'm here to help you with Jana Seva services — Subhadra, certificates, "
                f"Aadhaar, PAN, voter I D, and complaints. What would you like help with?",
                f"मैं यहाँ जन सेवा सेवाओं में मदद के लिए हूँ — सुभद्रा, प्रमाणपत्र, आधार, पैन, "
                f"वोटर आईडी और शिकायत। किसमें मदद चाहिए?",
                f"ମୁଁ ଏଠାରେ ଜନ ସେବା ସେବାରେ ସାହାଯ୍ୟ ପାଇଁ ଅଛି — ସୁଭଦ୍ରା, ପ୍ରମାଣପତ୍ର, ଆଧାର, ପ୍ୟାନ, "
                f"ଭୋଟର ଆଇଡି ଓ ଅଭିଯୋଗ। କେଉଁଥିରେ ସାହାଯ୍ୟ ଦରକାର?",
            )

        # Bare "nothing" / "no" / "that's all" — soft close, NOT sticky caste/residence follow-up
        if q in (
            "nothing", "nothing else", "nothing more", "no", "nope", "nah", "no thanks",
            "no thank you", "thats all", "that's all", "that is all", "all good",
            "i am good", "im good", "no more", "no more questions",
            "kuch nahi", "kuch nhi", "aur nahi", "nahi", "nahin", "nhi",
            "कुछ नहीं", "नहीं", "କିଛି ନାହିଁ", "ଆଉ କିଛି ନାହିଁ", "ନାହିଁ",
        ) or re.fullmatch(r"(?:no|nothing)(?:\s+else|\s+more)?(?:\s+thanks?)?", q):
            return _meta(
                "Alright. If you need anything else on Jana Seva services, just ask — "
                "or say bye when you're done.",
                "ठीक है। जन सेवा सेवाओं पर और कुछ चाहिए तो पूछिए — "
                "या काम हो जाए तो बाय कह दीजिए।",
                "ଠିକ୍ ଅଛି। ଜନ ସେବା ସେବାରେ ଆଉ କିଛି ଦରକାର ହେଲେ ପଚାରନ୍ତୁ — "
                "କିମ୍ବା ଶେଷ ହେଲେ ବାଇ କୁହନ୍ତୁ।",
            )

        # Capabilities / Topics question (EN + Hinglish)
        try:
            from services.conversation.dialogue_state import is_service_overview_question as _is_overview
        except Exception:  # noqa: BLE001
            _is_overview = lambda _t: False  # type: ignore
        if _is_overview(q) or re.search(
            r"\b(what can you do|what do you do|what are you|how can you help|what topics|what services|"
            r"what information do you have|what can i ask|services do you provide|schemes available|"
            r"scheme'?s?\s+available|what\s+are\s+the\s+scheme|"
            r"kya\s+services|kaun\s+kaun\s+se\s+services|aap\s+kya\s+help|କଣ\s+ସେବା)\b",
            q,
        ):
            # Prefer curated spoken services answer when available
            for entry in self.qa_pairs:
                if entry.get("source") == "curated_guide" and re.search(
                    r"(?i)what services|services do you|what can you",
                    str(entry.get("question") or ""),
                ):
                    from services.conversation.multilang_ivr import localize_spoken_answer, pick_curated_answer

                    spoken = pick_curated_answer(entry, language=language)
                    spoken = localize_spoken_answer(
                        _polish_spoken_sentence(spoken, max_chars=420), language=language
                    )
                    return SLMResponse(
                        text=spoken,
                        confidence=1.0,
                        section=str(entry.get("section") or "_meta"),
                        source="slm_curated_guide",
                        matched_question=str(entry.get("question") or ""),
                    )
            # Fall back to cleaned topic titles (strip section numbering / em-dashes)
            clean_topics = []
            for t in self.topics:
                label = re.sub(r"^\d+\.\s*", "", t)
                label = re.split(r"\s+[—–-]\s+", label)[0].strip()
                if label and label.lower() not in ("cover / service directory", "general") and label not in clean_topics:
                    clean_topics.append(label)
                if len(clean_topics) >= 6:
                    break
            if clean_topics:
                msg = (
                    f"Of course — I can help with {', '.join(clean_topics[:5])} and more. "
                    f"Which one shall we talk about?"
                )
            else:
                msg = f"You're through to {hl}. Please ask your question and I'll help you."
            if lang == "hi":
                msg = (
                    "बिल्कुल — मैं सुभद्रा, कास्ट, इनकम, आधार, पैन, रेसिडेंस और वोटर आईडी में मदद कर सकती हूँ। "
                    "किसके बारे में बात करें?"
                )
            elif lang == "or":
                msg = (
                    "ନିଶ୍ଚୟ — ମୁଁ ସୁଭଦ୍ରା, ଜାତି, ଆୟ, ଆଧାର, ପ୍ୟାନ, ବସତି ଓ ଭୋଟର ଆଇଡିରେ ସାହାଯ୍ୟ କରିପାରିବି। "
                    "କେଉଁଟି ବିଷୟରେ କଥା ହେବ?"
                )
            return SLMResponse(text=msg, confidence=1.0, section="_meta", source="slm_meta")

        if language == "en":
            neural_hit = self._neural_match(query)
            if neural_hit is not None:
                return neural_hit
        return None

    def answer(
        self,
        query: str,
        conversation_history: Optional[Sequence[Any]] = None,
        language: str = "en",
        min_confidence: float = 0.22,
        preferred_category: Optional[str] = None,
    ) -> Optional[SLMResponse]:
        """Answer a caller query conversationally from the trained SLM mini-model."""
        # Normalize common Hindi/Odia STT spelling variants before lookup
        if query:
            query = (
                query.replace("पेन कार्ड", "पैन कार्ड")
                .replace("पेनकार्ड", "पैन कार्ड")
                .replace("ସାର୍ଟିଫିକେଟ୍", "ସର୍ଟିଫିକେଟ୍")
                .replace("ସାର୍ଟିଫିକେଟ", "ସର୍ଟିଫିକେଟ୍")
            )
        meta = self.answer_meta(query, language=language, conversation_history=conversation_history)
        if meta is not None:
            return meta
        _sub_qs = _split_multi_question(query)
        if _sub_qs:
            _parts_out: List[str] = []
            _sub_hist = list(conversation_history or [])
            _min_conf = 1.0
            _last_resp: Optional[SLMResponse] = None
            for _sq in _sub_qs:
                _r = self.answer(
                    _sq,
                    conversation_history=_sub_hist,
                    language=language,
                    min_confidence=min_confidence,
                    preferred_category=preferred_category,
                )
                if _r and _r.text and _r.source != "off_topic" and not _r.source.startswith("off_topic"):
                    if _r.text not in _parts_out:
                        _parts_out.append(_r.text.strip())
                    _sub_hist.append({"role": "user", "content": _sq})
                    _sub_hist.append({"role": "assistant", "content": _r.text})
                    _min_conf = min(_min_conf, _r.confidence)
                    _last_resp = _r
            if len(_parts_out) >= 2 and _last_resp is not None:
                return SLMResponse(
                    text=" ".join(_parts_out),
                    confidence=_min_conf,
                    section=_last_resp.section,
                    source=f"{_last_resp.source}_multi",
                    matched_question=_last_resp.matched_question,
                )
        if language != "en":
            if language in ("hi", "or"):
                en_q = _resolve_multilang_followup(query, conversation_history)
                if not en_q:
                    en_q = _slm_translate(query, src_lang=language, dst_lang="en")
                if en_q:
                    en_resp = self.answer(
                        en_q,
                        conversation_history=conversation_history,
                        language="en",
                        min_confidence=min_confidence,
                        preferred_category=preferred_category,
                    )
                    if en_resp and en_resp.text:
                        tr_text = _slm_translate(en_resp.text, src_lang="en", dst_lang=language)
                        if not tr_text:
                            # Fallback to direct multilingual_kb lookup using the resolved English question
                            kb_hit = self._neural_match(en_resp.matched_question or en_q, language=language, min_sim=0.78)
                            if kb_hit and kb_hit.text:
                                return kb_hit
                        if tr_text:
                            return SLMResponse(
                                text=tr_text,
                                confidence=en_resp.confidence,
                                section=en_resp.section,
                                source=f"{en_resp.source}_translated",
                                matched_question=en_resp.matched_question,
                            )
            return None

        try:
            from services.conversation.answer_cache import is_off_topic_question
        except Exception:  # noqa: BLE001
            is_off_topic_question = lambda _t: False  # type: ignore
        if is_off_topic_question(query or ""):
            from services.conversation.multilang_ivr import localize_spoken_answer

            refuse = (
                "I'm sorry, I don't have that information with me. "
                "If you'd like, I can transfer you to an agent who may be able to help — "
                "just say yes, or press 9."
            )
            return SLMResponse(
                text=localize_spoken_answer(refuse, language=language),
                confidence=1.0,
                section="_meta",
                source="off_topic",
                matched_question="",
            )

        # Exact normalized question match in curated qa_pairs
        _q_norm = re.sub(r"[^\w\s]", "", (query or "").lower()).strip()
        if _q_norm:
            _stop = {"what", "is", "the", "a", "an", "of", "for", "to", "in", "and", "or", "can", "i", "my", "how", "do", "does", "are", "be", "with", "on", "at", "by", "from", "this", "that", "it", "you", "your"}
            _q_toks = {w for w in _q_norm.split() if len(w) > 2 and w not in _stop}
            _best_overlap = 0.0
            _best_qa = None
            for _qa in reversed(getattr(self, "_qa_pairs", [])):
                _cand = re.sub(r"[^\w\s]", "", (_qa.get("question") or "").lower()).strip()
                if not _cand:
                    continue
                if _cand == _q_norm:
                    from services.conversation.multilang_ivr import localize_spoken_answer

                    return SLMResponse(
                        text=localize_spoken_answer(_qa["answer"], language=language),
                        confidence=1.0,
                        section=_qa.get("section", "curated_guide"),
                        source=_qa.get("source", "curated_guide"),
                        matched_question=_qa.get("question", ""),
                    )
                if _q_toks:
                    _c_toks = {w for w in _cand.split() if len(w) > 2 and w not in _stop}
                    if _c_toks:
                        _ov = len(_q_toks & _c_toks) / max(len(_q_toks), len(_c_toks))
                        if _ov >= 0.75 and _ov > _best_overlap:
                            _best_overlap = _ov
                            _best_qa = _qa
            if _best_qa is not None:
                from services.conversation.multilang_ivr import localize_spoken_answer

                return SLMResponse(
                    text=localize_spoken_answer(_best_qa["answer"], language=language),
                    confidence=round(_best_overlap, 3),
                    section=_best_qa.get("section", "curated_guide"),
                    source=_best_qa.get("source", "curated_guide"),
                    matched_question=_best_qa.get("question", ""),
                )

        if not self.qa_pairs and not self.section_summaries:
            return None

        raw_query = _normalize_stt_entities((query or "").strip())
        # Drop lead greeting so "hello I want to apply…" matches catalog intents.
        raw_query = re.sub(
            r"^(?:hi+|hello+|hey+|namaste|namaskar|good morning|good afternoon|good evening)\b[\s,!.]*",
            "",
            raw_query,
            flags=re.I,
        ).strip() or raw_query
        effective_query = raw_query
        # Intent from the caller's actual words — never from a polluted enrichment string
        # (appending "who can apply for Subhadra" onto "how can I apply" must not flip to eligibility).
        query_intent = _detect_intent(raw_query)
        preferred_entity = preferred_category_entity(preferred_category)

        # Instant exact match against trained WH permutations (sub-millisecond)
        exact_key = _norm_question_key(effective_query)
        exact_entry = self._exact_index.get(exact_key) if exact_key else None
        exact_entities = _service_entities(effective_query)
        if exact_entry is not None:
            exact_entry_entities = _service_entities(
                " ".join(
                    [
                        str(exact_entry.get("service") or ""),
                        str(exact_entry.get("section") or ""),
                        str(exact_entry.get("question") or ""),
                        " ".join(str(k) for k in (exact_entry.get("keywords") or [])),
                    ]
                )
            )
            topic_switched = bool(exact_entities and preferred_entity and preferred_entity not in exact_entities)
            if (
                (exact_entities and exact_entry_entities and exact_entities.isdisjoint(exact_entry_entities))
                or _answer_conflicts_with_topic(exact_entities, str(exact_entry.get("answer") or ""))
            ):
                exact_entry = None
            elif (
                preferred_entity
                and exact_entry_entities
                and preferred_entity not in exact_entry_entities
                and not topic_switched
            ):
                # Sticky IVR service: drop cross-service exact hits unless caller named another service
                exact_entry = None
        if exact_entry is not None:
            from services.conversation.multilang_ivr import localize_spoken_answer, pick_curated_answer

            spoken = pick_curated_answer(exact_entry, language=language)
            spoken = localize_spoken_answer(
                _polish_spoken_sentence(spoken, max_chars=420), language=language
            )
            return SLMResponse(
                text=spoken,
                confidence=1.0,
                section=str(exact_entry.get("section") or "Guide"),
                source="slm_curated_guide",
                matched_question=str(exact_entry.get("question") or ""),
            )

        q_tokens = _tokenize(effective_query)
        query_entities = _service_entities(effective_query)

        # Multi-turn: bind missing service name from history without copying prior WH phrasing.
        # Bad: "how can i apply for the" + "who can apply for Subhadra" → eligibility.
        # Good: "how can i apply for the" + "Subhadra" → apply.
        # Never sticky-bind chitchat / meta questions onto the previous service topic
        # ("what are you doing" must not become caste-rejection advice).
        try:
            from services.conversation.dialogue_state import is_service_overview_question as _ov_q
        except Exception:  # noqa: BLE001
            _ov_q = lambda _t: False  # type: ignore
        _meta_chitchat = bool(_ov_q(raw_query)) or bool(
            re.search(
                r"\b(?:what are you(?: doing)?|what(?:'re| are) you up to|who are you|"
                r"how are you|are you (?:still )?there|thank(?:s| you)|bye|goodbye|"
                r"ok(?:ay)?|hmm+|yes|no|yeah|yep|nope|nah|"
                r"nothing(?:\s+else|\s+more)?|thats all|that's all|that is all|"
                r"all good|no more(?:\s+questions)?|"
                r"kuch nahi|kuch nhi|aur nahi|nahi|nahin|nhi|"
                r"कुछ नहीं|नहीं|କିଛି ନାହିଁ|ଆଉ କିଛି ନାହିଁ|ନାହିଁ)\b",
                raw_query,
                re.I,
            )
        )
        # Only sticky-bind when the caller is clearly following up on a service topic.
        # Bare STT junk ("I'll let you", "Video KYC") must NOT become "… Subhadra".
        _followup_bind_ok = bool(
            re.search(
                r"\b(?:apply|application|eligib|document|documents|checklist|process|"
                r"procedure|steps|benefit|amount|fee|fees|status|helpline|phone|contact|"
                r"where|when)\b|"
                r"\b(?:how\s+(?:can|do|to)|who\s+(?:can|may)|what\s+(?:is|are))\b|"
                r"\b(?:this|that|the)\s+(?:scheme|yojana|benefit|one)\b|"
                r"\btell me more\b|\bcontinue\b",
                raw_query,
                re.I,
            )
        )
        # Prefer IVR selected service over history sticky when query has no entity
        if preferred_entity and not query_entities and not _meta_chitchat and _followup_bind_ok:
            effective_query = f"{raw_query} {preferred_entity}"
            q_tokens = _tokenize(effective_query)
            query_entities = _service_entities(effective_query)
        needs_topic_bind = (
            not query_entities
            and conversation_history
            and not _meta_chitchat
            and not preferred_entity
            and _followup_bind_ok
            and (
                len(q_tokens) <= 4
                or re.search(
                    r"\b(?:this|that|the)\s+(?:scheme|yojana|benefit|one)\b|"
                    r"\bhow\s+(?:can|do|to)\s+i\s+apply\s+for\s+(?:the|this|that)\b|"
                    r"\bhow\s+much\b.*\b(?:benefit|money|amount|rupees?|scheme|yojana)\b|"
                    r"\b(?:apply|eligib|document|benefit|amount)\b",
                    raw_query,
                    re.I,
                )
            )
        )
        if needs_topic_bind:
            topic_label = ""
            for m in reversed(list(conversation_history)[-8:]):
                role = getattr(m, "role", None)
                if role is None and isinstance(m, dict):
                    role = m.get("role")
                content = getattr(m, "content", None)
                if content is None and isinstance(m, dict):
                    content = m.get("content")
                content_s = str(content or "").strip()
                if not content_s:
                    continue
                ents = _service_entities(content_s)
                if ents:
                    # Prefer a short service token over the full prior question
                    topic_label = sorted(ents)[0]
                    break
            if topic_label:
                effective_query = f"{raw_query} {topic_label}"
                q_tokens = _tokenize(effective_query)
                query_entities = _service_entities(effective_query)
            elif len(q_tokens) <= 2:
                # Ultra-short "how?" / "when?" — keep legacy full prior turn bind
                prev_user = [
                    str(getattr(m, "content", "") or "").strip()
                    for m in list(conversation_history)[-6:]
                    if getattr(m, "role", None) == "user"
                    or (isinstance(m, dict) and m.get("role") == "user")
                ]
                if prev_user:
                    effective_query = f"{effective_query} {prev_user[-1][:120]}"
                    q_tokens = _tokenize(effective_query)
                    query_entities = _service_entities(effective_query)

        if not q_tokens:
            return None

        q_set = set(q_tokens)
        q_bi = _bigrams(q_tokens)
        q_weight_total = sum(self.idf.get(t, 1.5) for t in q_set) or 1.0
        # Re-detect only when original intent was vague and enrichment added topic cues
        if query_intent == "general":
            query_intent = _detect_intent(effective_query)

        best_score = -1.0
        best_entry: Optional[Dict[str, Any]] = None

        # Score curated first (fast spoken path), then extractive only if needed
        curated_pairs = [e for e in self.qa_pairs if str(e.get("source") or "") == "curated_guide"]
        other_pairs = [e for e in self.qa_pairs if str(e.get("source") or "") != "curated_guide"]

        # Caller named a different service than the IVR menu selection → allow switch
        topic_switched = bool(
            preferred_entity and query_entities and preferred_entity not in query_entities
        )

        def _score_pool(pool: List[Dict[str, Any]]) -> None:
            nonlocal best_score, best_entry
            for entry in pool:
                q_text = str(entry.get("question") or "")
                a_text = str(entry.get("answer") or "")
                sec = str(entry.get("section") or "")
                src = str(entry.get("source") or "")
                service = str(entry.get("service") or "")
                kws = " ".join(str(k) for k in (entry.get("keywords") or []))
                # Entity from question/keywords/section only — not answer text
                entry_entities = _service_entities(f"{service} {sec} {q_text} {kws}")

                # Gate curated/FAQ cards to the IVR-selected service unless topic switched
                if (
                    preferred_entity
                    and not topic_switched
                    and entry_entities
                    and preferred_entity not in entry_entities
                ):
                    continue

                if query_entities:
                    if _answer_conflicts_with_topic(query_entities, a_text):
                        continue
                    if entry_entities and query_entities.isdisjoint(entry_entities):
                        continue
                    if not entry_entities and query_intent not in {"fee", "processing", "general", "status", "complaint"}:
                        if src == "curated_guide" and query_intent in {
                            "definition", "documents", "eligibility", "apply", "location",
                            "purpose", "timing", "status", "complaint",
                        }:
                            continue

                if src == "curated_guide":
                    # Prefer entries tagged with matching intent when available
                    entry_intent_tag = str(entry.get("intent") or "").strip()
                    if (
                        query_intent not in {"general", ""}
                        and entry_intent_tag
                        and not _intents_compatible(query_intent, entry_intent_tag)
                        and query_intent in {
                            "fee",
                            "processing",
                            "documents",
                            "eligibility",
                            "apply",
                            "location",
                            "purpose",
                            "timing",
                            "definition",
                            "amount",
                            "status",
                            "complaint",
                        }
                    ):
                        continue
                    body_tokens = _tokenize(f"{q_text} {kws}")
                    cand_tokens = _tokenize(f"{sec} {q_text} {kws}")
                else:
                    body_tokens = _tokenize(f"{q_text} {a_text}")
                    cand_tokens = _tokenize(f"{sec} {q_text} {a_text}")
                if not cand_tokens:
                    continue
                body_set = set(body_tokens)
                overlap = q_set & set(cand_tokens)
                if not overlap:
                    continue

                # Out-of-domain asks (no service named) must not latch onto a random card
                # via shared WH / filler words alone ("explain", "what", "how", "tell").
                if src == "curated_guide" and not query_entities and entry_entities:
                    _filler = _INTENT_KEEP | {
                        "explain", "tell", "describe", "about", "mean", "meaning", "information",
                        "details", "detail", "brief", "please", "know", "want", "need", "help",
                        "certificate", "card", "scheme", "services", "service", "yojana", "today",
                        "name", "your", "you", "let", "ll", "ill", "video", "kyc", "kyd",
                        "weather", "kya", "hai", "hain", "ke", "liye", "batao",
                        "kaise", "kab", "kitna", "mujhe", "aap", "call",
                    }
                    content_overlap = {t for t in overlap if t not in _filler}
                    if not content_overlap:
                        continue
                # Reject sticky entity-only hits: raw caller words (before topic bind) must
                # still overlap the card — otherwise "I'll let you" + Subhadra → helpline.
                if src == "curated_guide" and query_intent == "general":
                    _raw_toks = set(_tokenize(raw_query))
                    _sticky_only = {
                        t
                        for t in (query_entities or set())
                        | {preferred_entity or ""}
                        | {
                            "scheme", "yojana", "certificate", "card", "service", "services",
                        }
                        if t
                    }
                    _raw_content = {
                        t
                        for t in _raw_toks
                        if t not in _INTENT_KEEP
                        and t not in _sticky_only
                        and t
                        not in {
                            "explain", "tell", "describe", "about", "mean", "meaning", "information",
                            "details", "detail", "brief", "please", "know", "want", "need", "help",
                            "today", "name", "your", "you", "let", "ll", "ill", "video", "kyc", "kyd",
                            "call", "kya", "hai", "hain", "ke", "liye", "batao", "kaise", "kab",
                            "kitna", "mujhe", "aap",
                        }
                    }
                    if _raw_content and not (_raw_content & set(cand_tokens)):
                        continue
                    if not _raw_content and not _followup_bind_ok:
                        continue
                # Reject when caller used distinctive content words absent from the candidate
                # (e.g. "quantum physics", "weather") so we fall back instead of a wrong card.
                if src == "curated_guide" and not query_entities:
                    q_content = {
                        t for t in q_set
                        if t not in _INTENT_KEEP
                        and t not in {
                            "explain", "tell", "describe", "about", "mean", "meaning", "information",
                            "details", "detail", "brief", "please", "know", "want", "need", "help",
                            "certificate", "card", "scheme", "services", "service", "today", "name",
                            "your", "you", "let", "ll", "ill", "video", "kyc", "kyd", "call",
                            "kya", "hai", "hain", "ke", "liye", "batao", "kaise", "kab", "kitna",
                            "mujhe", "aap",
                        }
                    }
                    if q_content and not (q_content & set(cand_tokens)):
                        continue

                weighted_hit = sum(
                    self.idf.get(t, 1.5) * (1.0 if t in body_set else 0.5)
                    for t in overlap
                )
                recall = weighted_hit / q_weight_total

                q_tok_set = set(_tokenize(q_text))
                q_only_overlap = q_set & q_tok_set
                q_bonus = 0.20 * (len(q_only_overlap) / max(1, len(q_set)))
                if src == "curated_guide":
                    q_bonus = 0.35 * (len(q_only_overlap) / max(1, len(q_set)))
                    if len(q_only_overlap) < 1:
                        continue

                bi_overlap = q_bi & _bigrams(cand_tokens)
                bi_bonus = 0.12 if bi_overlap else 0.0

                if src == "curated_guide":
                    src_bonus = 0.18
                elif src == "ollama_distilled":
                    src_bonus = 0.12
                else:
                    src_bonus = 0.0

                intent_bonus = 0.0
                entry_intent = str(entry.get("intent") or "").strip() or _detect_intent(f"{q_text} {kws}")
                # Stronger boost/penalty for intents that are easily confused (docs vs eligibility, etc.).
                _strict_intents = {
                    "fee", "processing", "location", "documents", "eligibility",
                    "status", "complaint", "amount", "apply",
                }
                if src == "curated_guide" and query_intent != "general":
                    if entry_intent == query_intent:
                        intent_bonus = 0.45 if query_intent in _strict_intents else 0.22
                    elif entry_intent != query_intent:
                        intent_bonus = -0.55 if query_intent in _strict_intents else -0.25

                entity_bonus = 0.0
                if query_entities:
                    shared = query_entities & entry_entities
                    if shared:
                        entity_bonus = 0.30 * (len(shared) / len(query_entities))
                    elif not entry_entities and query_intent in {"fee", "processing", "status", "documents"}:
                        entity_bonus = 0.35
                    else:
                        entity_bonus = -0.35

                if query_intent == "fee" and entry_intent == "fee":
                    if {"fee", "cost", "charge", "price"} & q_set:
                        intent_bonus += 0.10
                if query_intent == "documents" and entry_intent == "documents":
                    if {"document", "documents", "docs", "proof", "proofs", "checklist", "papers"} & q_set:
                        intent_bonus += 0.10
                if query_intent == "status" and entry_intent == "status":
                    intent_bonus += 0.08
                if query_intent == "complaint" and entry_intent == "complaint":
                    intent_bonus += 0.08

                score = recall * 0.68 + q_bonus + bi_bonus + src_bonus + intent_bonus + entity_bonus
                if score > best_score:
                    best_score = score
                    best_entry = entry

        _score_pool(curated_pairs)
        # Scan extractive/distilled when curated miss/weak. Skip extractive only for
        # out-of-domain content asks on a curated-heavy catalog (e.g. "quantum physics"
        # must not latch onto a random CRM/guide chunk). Domains with no curated catalog
        # (hospital/demo) must still answer from distilled/extractive pairs.
        _ood_content = {
            t for t in q_set
            if t not in _INTENT_KEEP
            and t not in {
                "explain", "tell", "describe", "about", "mean", "meaning", "information",
                "details", "detail", "brief", "please", "know", "want", "need", "help",
                "certificate", "card", "scheme", "services", "service", "today", "name",
                "kya", "hai", "hain", "ke", "liye", "batao", "kaise", "kab", "kitna",
                "mujhe", "aap",
            }
        }
        has_curated = bool(curated_pairs)
        allow_extractive = (
            bool(query_entities)
            or not _ood_content
            or not has_curated
        )
        if allow_extractive and (best_entry is None or best_score < max(min_confidence, 0.55)):
            _score_pool(other_pairs)

        if best_entry is not None and best_score >= min_confidence:
            src_tag = str(best_entry.get("source") or "")
            if src_tag == "curated_guide":
                src = "slm_curated_guide"
                from services.conversation.multilang_ivr import localize_spoken_answer, pick_curated_answer

                spoken = pick_curated_answer(best_entry, language=language)
                spoken = localize_spoken_answer(
                    _polish_spoken_sentence(spoken, max_chars=420), language=language
                )
            elif src_tag == "ollama_distilled":
                src = "slm_ollama_distilled"
                spoken = _polish_spoken_sentence(
                    str(best_entry.get("answer") or ""), max_chars=340
                )
            else:
                src = "slm_extractive_distilled"
                spoken = _polish_spoken_sentence(
                    str(best_entry.get("answer") or ""), max_chars=340
                )
            return SLMResponse(
                text=spoken,
                confidence=round(min(1.0, max(0.0, best_score)), 3),
                section=str(best_entry.get("section") or "General"),
                source=src,
                matched_question=str(best_entry.get("question") or ""),
            )

        # Fallback: check section summaries directly (skip for out-of-domain asks)
        if allow_extractive:
            best_sec_score = 0.0
            best_sec = ""
            best_sum = ""
            for sec, summary in self.section_summaries.items():
                cand_set = set(_tokenize(f"{sec} {summary}"))
                overlap = q_set & cand_set
                if not overlap:
                    continue
                score = sum(self.idf.get(t, 1.5) for t in overlap) / q_weight_total
                if score > best_sec_score:
                    best_sec_score = score
                    best_sec = sec
                    best_sum = summary

            if best_sum and best_sec_score >= min_confidence:
                return SLMResponse(
                    text=_clean_spoken(best_sum, max_chars=340),
                    confidence=round(best_sec_score, 3),
                    section=best_sec,
                    source="slm_summary",
                )

        return None

    def polite_no_coverage(self, *, language: str = "en") -> str:
        """Natural fallback when the ask is outside knowledge — no ‘guide’ wording."""
        from services.knowledge.answer_grounding import fallback_no_knowledge

        return fallback_no_knowledge(language=(language or "en").lower())


# Global live singleton hot-reloaded after every ingestion
slm_mini_ivr = SLMMiniIVRModel()


async def train_slm_mini_model_from_db(
    tenant_id: Optional[str] = None,
    *,
    use_ollama: bool = True,
    max_ollama_sections: int = 12,
) -> Dict[str, Any]:
    """Read all ingested documents/chunks from PostgreSQL, distill with Ollama
    (when available) + extractive fallback, persist `data/slm_mini_ivr_model.json`,
    and hot-reload `slm_mini_ivr` in memory."""
    from sqlalchemy import select

    from services.ivr.dynamic_config import derive_helpline_name
    from storage.database import async_session
    from storage.models.document import Document, DocumentChunk

    target_tenant = tenant_id or os.getenv("TENANT_ID", "879e9bda-8049-4824-9aa0-fc5e9f0012d9")

    async with async_session() as session:
        doc_rows = (
            await session.execute(
                select(Document)
                .where(Document.tenant_id == target_tenant)
                .order_by(Document.created_at.desc())
            )
        ).scalars().all()

        chunk_rows = (
            await session.execute(
                select(DocumentChunk)
                .where(DocumentChunk.tenant_id == target_tenant)
                .order_by(DocumentChunk.chunk_index.asc())
            )
        ).scalars().all()

    if not chunk_rows:
        logger.info("[SLM Trainer] No ingested chunks found for tenant %s; keeping empty SLM.", target_tenant[:8])
        return slm_mini_ivr.status()

    # Prefer uploaded guide/data documents over auto-learned voice-call episodes
    # so the SLM helpline identity and topics stay anchored to the real guide.
    from services.conversation.guide_context import NON_GUIDE_SOURCE_TYPES

    guide_docs = [
        d for d in doc_rows if getattr(d, "source_type", None) not in NON_GUIDE_SOURCE_TYPES
    ] or []
    guide_doc_ids = {d.id for d in guide_docs}
    doc_titles = [d.title for d in guide_docs if getattr(d, "title", None)]
    # Prefer the real Jana Seva PDF title over auxiliary Structured KB topic docs.
    preferred_title = ""
    for d in guide_docs:
        t = (getattr(d, "title", None) or "").strip()
        st = getattr(d, "source_type", None) or ""
        if st in ("pdf", "guide_pdf") and t:
            preferred_title = t
            break
    if not preferred_title:
        for t in doc_titles:
            if t and "structured kb" not in t.lower():
                preferred_title = t
                break
    if not preferred_title and doc_titles:
        preferred_title = doc_titles[0]
    helpline_name = derive_helpline_name(preferred_title) if preferred_title else "AI Helpline"

    # Group chunks by clean section title
    section_map: Dict[str, List[str]] = {}
    section_order: List[str] = []
    for ch in chunk_rows:
        # Primary isolation: only train on chunks belonging to guide documents.
        # If no guide documents exist, skip all chunks (do not fall back to voice_call).
        if getattr(ch, "document_id", None) not in guide_doc_ids:
            continue
        sec_title = "General"
        meta = {}
        if ch.meta_json:
            try:
                meta = json.loads(ch.meta_json) if isinstance(ch.meta_json, str) else ch.meta_json
            except Exception:
                meta = {}
        if isinstance(meta, dict) and meta.get("type") == "conversation_episode":
            continue
        content_low = (ch.content or "").lower()
        if "call conversation episode" in content_low or "caller:" in content_low or "assistant:" in content_low:
            continue
        if isinstance(meta, dict):
                    raw_sec = str(meta.get("section_title") or meta.get("section") or "").strip()
                    if raw_sec and "|" not in raw_sec and "research date" not in raw_sec.lower():
                        sec_title = raw_sec[:80]
                    elif meta.get("topic"):
                        sec_title = str(meta["topic"])[:80]
                    elif meta.get("category") and str(meta["category"]).lower() != "general":
                        sec_title = str(meta["category"]).replace("_", " ").title()[:80]
        if sec_title not in section_map:
            section_map[sec_title] = []
            section_order.append(sec_title)
        if ch.content:
            section_map[sec_title].append(ch.content)

    sections: List[Tuple[str, str]] = [
        (title, "\n\n".join(section_map[title])) for title in section_order
    ]

    # Try Ollama distillation on up to `max_ollama_sections` sections
    ollama_results: Dict[str, Dict[str, Any]] = {}
    if use_ollama and os.getenv("OLLAMA_BASE_URL", "").strip():
        consecutive_failures = 0
        for sec_title, sec_text in sections[:max_ollama_sections]:
            if consecutive_failures >= 2:
                logger.info("[SLM Trainer] Ollama unreachable — finishing remaining sections with extractive distillation.")
                break
            res = await _ollama_distill_section(sec_title, sec_text)
            if res is not None:
                ollama_results[sec_title] = res
                consecutive_failures = 0
            else:
                consecutive_failures += 1

    status = slm_mini_ivr.train_from_sections(
        helpline_name=helpline_name,
        tenant_id=target_tenant,
        document_titles=doc_titles,
        sections=sections,
        ollama_results=ollama_results,
    )
    # Warmup / auto-finetune must not wipe the spoken curated catalog.
    catalog = MODEL_PATH.parent / "jana_seva_spoken_catalog.json"
    if catalog.exists():
        try:
            status = slm_mini_ivr.merge_curated_catalog(catalog)
        except Exception as exc:  # noqa: BLE001
            logger.warning("[SLM Trainer] Curated catalog rematch skipped: %s", exc)
    return status


_SLM_FRUSTRATION_CUES = (
    "frustrated", "angry", "terrible", "worst", "fed up", "useless", "waste of time",
    "ridiculous", "stop repeating", "horrible", "hate this", "pathetic", "not helping",
    "annoying", "irritating", "pareshan", "gussa", "bekaar", "tension",
    "चिंता", "परेशान", "गुस्सा", "फंस गया", "तनाव", "बकवास", "बेकार", "फालतू",
    "दिमाग खराब", "टाइम खराब", "ରାଗ ଲାଗୁଛି", "ସମୟ ନଷ୍ଟ", "ବେକାର", "ବକବାସ", "ଅସୁବିଧା ହେଉଛି",
)
_SLM_CONCERN_CUES = (
    "concerned", "confused", "stuck", "unsure", "nervous", "worried", "worry", "urgent",
    "समझ नहीं", "ଅସୁବିଧା", "ଚିନ୍ତା",
)
_SLM_POSITIVE_CUES = (
    "thank you", "thanks", "great", "wonderful", "awesome", "helpful",
    "dhanyawad", "shukriya", "धन्यवाद", "ଧନ୍ୟବାଦ",
)
_SLM_AGENT_CUES = (
    "human agent", "live agent", "customer care", "representative", "speak to someone",
    "talk to human", "connect to agent", "officer", "manager",
    "एजेंट से बात", "कस्टमर केयर", "प्रतिनिधि", "ପ୍ରତିନିଧି", "ଏଜେଣ୍ଟ", "ମଣିଷ ସହ କଥା",
)


def understand_utterance(text: str, language: str = "en") -> Dict[str, Any]:
    """Unified fast SLM understanding: intent, sentiment, urgency, and agent-request cues."""
    raw = (text or "").strip()
    lower = raw.lower()
    intent = _detect_intent(raw)

    if any(c in lower for c in _SLM_FRUSTRATION_CUES):
        sentiment = "frustrated"
    elif any(c in lower for c in _SLM_CONCERN_CUES):
        sentiment = "concerned"
    elif any(c in lower for c in _SLM_POSITIVE_CUES):
        sentiment = "satisfied"
    else:
        sentiment = "neutral"

    wants_agent = any(c in lower for c in _SLM_AGENT_CUES)
    return {
        "intent": intent,
        "sentiment": sentiment,
        "wants_agent": wants_agent,
        "language": (language or "en").split("-")[0].lower(),
    }
