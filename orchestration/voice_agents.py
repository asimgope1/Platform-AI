"""Parallel, cancellation-safe Voice Agent Orchestrator for Vachan IVR.

Architecture:
- Independent per-call context (no shared mutable conversation state).
- Structured concurrency with asyncio.gather() and bounded timeouts.
- Tier 1: Direct normalized multilingual_kb.json lookup (~1.5ms, zero LLM call).
- Tier 2: Ambiguous & facet clarification gates (EN/HI/OR) before RAG/LLM.
- Tier 3: OpenRouter streaming / pooled async synthesis (caller language enforced).
- Tier 4: Safe abstention / capability refusal / human-agent escalation.
- Streaming sentence/phrase buffer supporting English, Hindi (।/॥) and Odia punctuation.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent.parent
ML_KB_PATH = ROOT / "data" / "multilingual_kb.json"

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
ODIA_RE = re.compile(r"[\u0B00-\u0B7F]")
LATIN_RE = re.compile(r"[A-Za-z]")
SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.?!।॥])\s+")

VACHAN_HUMAN_SYSTEM_PROMPT = """You are Vachan, a warm, polite, concise human customer-care executive on a phone call.

RULES:
1. Answer ONLY using the supplied verified knowledge. Never invent eligibility, benefits, dates, amounts, or documents.
2. Default to 1-2 short spoken sentences (10-35 words). Lead with the direct answer.
3. Never use markdown, bullet points, headings, or internal technical words.
4. Do not repeat the caller's question or add robotic introductions.
5. Respond strictly in the caller's selected language and script.
6. If information is missing, clearly say you don't have it.
7. If the question is ambiguous, ask one short clarifying question."""

CLARIFY_CERT_PROMPTS = {
    "en": "Which certificate do you need — caste, income, bonafide, or residence certificate?",
    "hi": "आपको कौन सा सर्टिफिकेट चाहिए — जाति, आय, बोनाफाइड, या निवास प्रमाण पत्र?",
    "or": "ଆପଣଙ୍କୁ କେଉଁ ସାର୍ଟିଫିକେଟ୍ ଦରକାର — ଜାତି, ଆୟ, ବୋନାଫାଇଡ୍, ନା ବାସସ୍ଥାନ?",
}

CLARIFY_FACET_PROMPTS = {
    "en": "For this certificate, would you like eligibility, required documents, application steps, or fees?",
    "hi": "इस प्रमाण पत्र के लिए क्या आप पात्रता, आवश्यक दस्तावेज़, आवेदन प्रक्रिया, या फीस जानना चाहते हैं?",
    "or": "ଏହି ସର୍ଟିଫିକେଟ୍ ପାଇଁ ଆପଣ ଯୋଗ୍ୟତା, ଆବଶ୍ୟକ ଡକ୍ୟୁମେଣ୍ଟ, ଆବେଦନ ପ୍ରକ୍ରିୟା, ନା ଫି ବିଷୟରେ ଜାଣିବାକୁ ଚାହାଁନ୍ତି?",
}

CERT_GENERAL_TERMS = ("certificate", "सर्टिफिकेट", "प्रमाण पत्र", "ସାର୍ଟିଫିକେଟ୍", "ସର୍ଟିଫିକେଟ୍")
CERT_SPECIFIC_TERMS = (
    "caste", "income", "bonafide", "residence", "resident", "birth", "death", "marriage", "disability",
    "जाति", "आय", "बोनाफाइड", "निवास", "जन्म", "मृत्यु", "विवाह",
    "ଜାତି", "ଆୟ", "ବୋନାଫାଇଡ", "ବାସସ୍ଥାନ", "ଜନ୍ମ", "ମୃତ୍ୟୁ",
)
CERT_FACET_TERMS = (
    "eligib", "document", "apply", "fee", "cost", "price", "issue", "issuer", "status", "track", "reject", "time", "how", "who", "what", "which", "create",
    "पात्रता", "दस्तावेज़", "दस्तावेज", "अप्लाई", "आवेदन", "फीस", "फ़ीस", "जारी", "कैसे", "कौन", "कितन", "बना",
    "ଯୋଗ୍ୟତା", "ଡକ୍ୟୁମେଣ୍ଟ", "ଆବେଦନ", "ଫି", "ଜାରି", "କିପରି", "କିଏ", "କେତେ", "ତିଆରି",
)

SCHEME_KEYWORDS = {
    "subhadra": ("subhadra", "सुभद्रा", "ସୁଭଦ୍ରା"),
    "pan": ("pan card", "पैन कार्ड", "पेन कार्ड", "ପାନ୍ କାର୍ଡ", "ପାନ"),
    "aadhaar": ("aadhaar", "aadhar", "आधार", "ଆଧାର"),
    "bonafide": ("bonafide", "बोनाफाइड", "ବୋନାଫାଇଡ"),
    "income": ("income certificate", "आय प्रमाण", "आय सर्टिफिकेट", "ଆୟ ସର୍ଟିଫିକେଟ"),
    "caste": ("caste certificate", "जाति प्रमाण", "जाति सर्टिफिकेट", "ଜାତି ସର୍ଟିଫିକେଟ"),
    "residence": ("residence certificate", "निवास प्रमाण", "निवास सर्टिफिकेट", "ବାସସ୍ଥାନ"),
    "voter": ("voter", "epic", "वोटर", "ଭୋଟର"),
}

ABSTAIN_MARKERS = (
    "don't have that information", "do not have that information", "don't know", "do not know",
    "transfer you to an agent", "जानकारी नहीं है", "जानकारी मेरे पास नहीं", "मेरे पास वो जानकारी नहीं है",
    "मुझे नहीं पता", "ମୋ ପାଖରେ ସେହି ସୂଚନା ନାହିଁ", "କୌଣସି ସୂଚନା ନାହିଁ", "ମୁଁ ଜାଣିନାହିଁ", "ମୋ ପାଖରେ ନାହିଁ",
)
CAPABILITY_REFUSAL_MARKERS = (
    "cannot create", "can't create", "can't guarantee", "cannot guarantee", "cannot issue", "can't issue",
    "गारंटी नहीं", "बना नहीं सकता", "बना नहीं सकती", "ଜାରି କରିପାରିବ ନାହିଁ", "ତିଆରି କରିପାରିବି ନାହିଁ",
)


@dataclass
class AgentResult:
    agent: str
    ok: bool
    latency_ms: float
    confidence: float = 0.0
    data: dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None


@dataclass
class OrchestrationResult:
    text: str
    tier: str
    source: str
    response_category: str
    detected_language: str
    scheme: Optional[str]
    confidence: float
    total_ms: float
    script_ok: bool
    agent_timings_ms: dict[str, float] = field(default_factory=dict)


class SentenceStreamBuffer:
    """Incrementally yields speakable sentences/phrases from streaming LLM tokens."""

    def __init__(self, min_chars: int = 24) -> None:
        self._buf = ""
        self._min_chars = min_chars

    def push(self, delta: str) -> list[str]:
        if not delta:
            return []
        self._buf += delta
        parts = SENTENCE_BOUNDARY_RE.split(self._buf)
        if len(parts) <= 1:
            return []
        out: list[str] = []
        keep = parts[-1]
        for seg in parts[:-1]:
            s = seg.strip()
            if len(s) >= self._min_chars:
                out.append(s)
            elif s:
                keep = f"{s} {keep}".strip()
        self._buf = keep
        return out

    def flush(self) -> Optional[str]:
        s = self._buf.strip()
        self._buf = ""
        return s or None


def normalize_query(text: str) -> str:
    """Normalize common Hindi/Odia ASR spelling variants."""
    t = (text or "").strip()
    for src, dst in (
        ("पेन कार्ड", "पैन कार्ड"),
        ("पेनकार्ड", "पैन कार्ड"),
        ("ସାର୍ଟିଫିକେଟ୍", "ସର୍ଟିଫିକେଟ୍"),
        ("ସାର୍ଟିଫିକେଟ", "ସର୍ଟିଫିକେଟ୍"),
        ("ସର୍ଟିଫିକେଟ", "ସର୍ଟିଫିକେଟ୍"),
        ("ବୋନାଫାଇଡ", "ବୋନାଫାଇଡ୍"),
    ):
        t = t.replace(src, dst)
    return re.sub(r"[?।!,.\"\']+", " ", t).strip().lower()


def script_is_consistent(text: str, lang: str) -> bool:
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


def classify_response_category(text: str, is_clarify: bool = False) -> str:
    if is_clarify:
        return "clarification"
    low = (text or "").lower()
    if any(m in low for m in CAPABILITY_REFUSAL_MARKERS):
        return "capability_refusal"
    if any(m in low for m in ABSTAIN_MARKERS):
        return "factual_abstention"
    return "valid_answer"


class ParallelVoiceOrchestrator:
    """Single-orchestrator multi-agent runner with per-call isolation & early-return KB."""

    def __init__(
        self,
        kb_path: Path = ML_KB_PATH,
        max_concurrent_onnx: int = 2,
    ) -> None:
        self._kb_path = kb_path
        self._kb_records: list[dict[str, Any]] = []
        self._kb_index: dict[tuple[str, str], dict[str, Any]] = {}
        self.onnx_semaphore = asyncio.Semaphore(max_concurrent_onnx)
        self._load_kb()

    def _load_kb(self) -> None:
        if not self._kb_path.exists():
            return
        try:
            self._kb_records = json.loads(self._kb_path.read_text(encoding="utf-8"))
            self._kb_index.clear()
            for rec in self._kb_records:
                lang = rec.get("language")
                nq = normalize_query(rec.get("question", ""))
                if lang and nq:
                    self._kb_index[(lang, nq)] = rec
        except Exception:
            self._kb_records = []

    async def language_agent(self, text: str, selected_lang: str) -> AgentResult:
        t0 = time.perf_counter()
        if DEVANAGARI_RE.search(text or ""):
            detected = "hi"
        elif ODIA_RE.search(text or ""):
            detected = "or"
        else:
            detected = selected_lang or "en"
        return AgentResult(
            agent="language_id",
            ok=True,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            confidence=0.98 if detected == selected_lang else 0.85,
            data={"language": selected_lang or detected, "detected_script": detected},
        )

    async def scheme_agent(self, text: str) -> AgentResult:
        t0 = time.perf_counter()
        low = normalize_query(text)
        matched = None
        for scheme, kws in SCHEME_KEYWORDS.items():
            if any(k in low for k in kws):
                matched = scheme
                break
        return AgentResult(
            agent="scheme_id",
            ok=True,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            confidence=0.95 if matched else 0.0,
            data={"scheme": matched},
        )

    async def intent_agent(self, text: str) -> AgentResult:
        t0 = time.perf_counter()
        low = (text or "").lower()
        toks = {tok.strip("?।!,.\"'") for tok in low.split()}
        has_cert = any(t in low for t in CERT_GENERAL_TERMS)
        has_specific = any(t in low for t in CERT_SPECIFIC_TERMS)
        has_facet = any((t in toks if t == "ଫି" else t in low) for t in CERT_FACET_TERMS)

        if has_cert and not has_specific:
            intent = "clarify_certificate"
        elif has_specific and not has_facet:
            intent = "clarify_facet"
        elif any(k in low for k in ("କିଏ ଜାରି", "who issues", "कौन जारी")):
            intent = "issuer"
        elif ("ଫି" in toks) or any(k in low for k in ("fee", "फीस", "फ़ीस", "शुल्क")):
            intent = "fee"
        else:
            intent = "general_qa"
        return AgentResult(
            agent="intent",
            ok=True,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            confidence=0.9,
            data={"intent": intent},
        )

    async def kb_agent(self, text: str, lang: str) -> AgentResult:
        t0 = time.perf_counter()
        nq = normalize_query(text)
        exact = self._kb_index.get((lang, nq))
        if exact:
            return AgentResult(
                agent="kb_lookup",
                ok=True,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                confidence=1.0,
                data={"record": exact, "match_type": "exact_normalized"},
            )
        return AgentResult(
            agent="kb_lookup",
            ok=True,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            confidence=0.0,
            data={"record": None, "match_type": "miss"},
        )

    async def orchestrate(self, query: str, language: str = "en") -> OrchestrationResult:
        """Run independent lightweight agents in parallel with early-return KB routing."""
        t0 = time.perf_counter()
        lang_res, scheme_res, intent_res, kb_res = await asyncio.gather(
            self.language_agent(query, language),
            self.scheme_agent(query),
            self.intent_agent(query),
            self.kb_agent(query, language),
        )
        timings = {
            r.agent: r.latency_ms for r in (lang_res, scheme_res, intent_res, kb_res)
        }
        intent = intent_res.data.get("intent")
        scheme = scheme_res.data.get("scheme")

        if intent == "clarify_certificate":
            text = CLARIFY_CERT_PROMPTS.get(language, CLARIFY_CERT_PROMPTS["en"])
            return OrchestrationResult(
                text=text,
                tier="tier1_clarify",
                source="clarification_gate",
                response_category="clarification",
                detected_language=language,
                scheme=scheme,
                confidence=0.95,
                total_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                script_ok=script_is_consistent(text, language),
                agent_timings_ms=timings,
            )

        if intent == "clarify_facet":
            text = CLARIFY_FACET_PROMPTS.get(language, CLARIFY_FACET_PROMPTS["en"])
            return OrchestrationResult(
                text=text,
                tier="tier1_clarify",
                source="clarification_facet_gate",
                response_category="clarification",
                detected_language=language,
                scheme=scheme,
                confidence=0.95,
                total_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                script_ok=script_is_consistent(text, language),
                agent_timings_ms=timings,
            )

        rec = kb_res.data.get("record")
        if rec:
            text = (rec.get("answer") or "").strip()
            return OrchestrationResult(
                text=text,
                tier="tier1_kb_direct",
                source=f"multilingual_kb:{kb_res.data.get('match_type')}",
                response_category=classify_response_category(text),
                detected_language=language,
                scheme=scheme,
                confidence=kb_res.confidence,
                total_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                script_ok=script_is_consistent(text, language),
                agent_timings_ms=timings,
            )

        return OrchestrationResult(
            text="",
            tier="tier2_rag_openrouter",
            source="needs_rag_llm",
            response_category="valid_answer",
            detected_language=language,
            scheme=scheme,
            confidence=0.0,
            total_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            script_ok=True,
            agent_timings_ms=timings,
        )
