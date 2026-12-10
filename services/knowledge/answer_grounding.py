"""Evidence-grounded answer generation and abstention (Task 21322).

Rule: the IVR may answer only what accepted guide evidence supports.

This module provides:
  - answerability classification (full / partial / insufficient / conflicting)
  - draft validation against evidence text (context-level + forbidden inventions)
  - voice-friendly abstention / partial responses
  - caveat preservation helpers

Claim-level attribution: each returned answer carries the evidence items used
(document/chunk/page/section/score/rank/outcome). We do **not** claim every
spoken sentence is independently claim-verified unless mapped below; validation
is evidence-bound (context + lexical support + forbidden-fact guards).
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple

from services.knowledge.evidence_acceptance import (
    EvidenceDecision,
    EvidenceItem,
    EvidenceOutcome,
    accept_evidence,
    chunk_content,
    chunk_document_id,
    chunk_id_of,
    chunk_pages,
    chunk_section,
    content_has_indicative_caveat,
    query_requests_unsupported_fact,
)


class Answerability(str, Enum):
    ANSWERABLE = "answerable"
    PARTIAL = "partial"
    INSUFFICIENT = "insufficient"
    CONFLICTING = "conflicting"
    REJECTED = "rejected"


# Surface forms that must never appear unless present in evidence.
_FORBIDDEN_INVENTION_PATTERNS = (
    re.compile(r"(?i)\b(?:rs\.?|inr|₹)\s*[\d,]+(?:\.\d+)?\b"),
    re.compile(r"(?i)\bexact\s+(?:fee|cost|charge|date|deadline)\b"),
    re.compile(r"(?i)\b(?:stamp\s+duty|government\s+fee)\s+(?:is|of)\s+"),
    re.compile(r"(?i)\bprocessing\s+time\s+is\b"),
    re.compile(r"(?i)\bguaranteed\s+(?:approval|payment|benefit)\b"),
    re.compile(r"(?i)\bmandatory\s+for\s+every\b"),
    re.compile(r"(?i)\blast\s+date\s+to\s+apply\s+is\b"),
)

_FEE_ASK = re.compile(
    r"(?i)\b(?:exact\s+)?(?:government\s+)?(?:fee|fees|cost|charge|stamp\s+duty|how\s+much)\b"
)
_DATE_ASK = re.compile(
    r"(?i)(?:"
    r"\b(?:exact\s+)?(?:instalment|installment|payment)?\s*"
    r"(?:date|deadline|last\s+date|when\s+(?:is|will)|(?:is|are|was|were)\s+released|release\s+date)\b"
    r"|\bwhen\b.+\b(?:released|paid|credited|disbursed)\b"
    r")"
)
_TIME_ASK = re.compile(r"(?i)\b(?:processing\s+time|how\s+long|within\s+\d+\s+days)\b")

_SECTION_LEAD_RE = re.compile(
    r"(?i)^\s*(?:"
    r"Income\s+Certificate|PAN\s+Card\s+Services?|Bonafide\s+Certificate|"
    r"Aadhaar\s+Card\s+Services?|Residence\s+Certificate|Caste\s+Certificate|"
    r"Subhadra\s+Scheme|Legal\s+Documents?|Voter\s+ID(?:\s*/\s*EPIC)?\s*Services?"
    r")\s+"
)
_WEBSITE_BLURB_RE = re.compile(
    r"(?i)\b(?:the\s+website\s+describes(?:\s+an?)?|the\s+services\s+page\s+advertises|"
    r"the\s+site\s+page'?s?\s+statement\s+of)\s+"
)

_CAVEAT_PHRASES = (
    "indicative",
    "may vary",
    "varies",
    "typical",
    "often required",
    "no single statewide",
    "not a guarantee",
    "does not establish",
    "issuing institution",
    "competent authority",
    "not identical",
    "confirm with",
)


@dataclass
class EvidenceAttribution:
    document_id: Optional[str]
    chunk_id: Optional[str]
    page_numbers: List[int]
    section_label: Optional[str]
    score: float
    rank: int
    outcome: str


@dataclass
class GroundedAnswerResult:
    text: str
    answerability: Answerability
    abstained: bool
    grounded: bool
    evidence_items: List[EvidenceItem] = field(default_factory=list)
    attributions: List[EvidenceAttribution] = field(default_factory=list)
    unsupported_claims: List[str] = field(default_factory=list)
    caveats_preserved: List[str] = field(default_factory=list)
    forbidden_claims_blocked: List[str] = field(default_factory=list)
    validation_mode: str = "context_level"  # not full per-sentence claim verification
    reason: str = ""
    source: str = "grounded"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["answerability"] = self.answerability.value
        d["evidence_items"] = [
            {
                "document_id": it.document_id,
                "chunk_id": it.chunk_id,
                "page_numbers": it.page_numbers,
                "section_label": it.section_label,
                "score": it.score,
                "rank": it.rank,
                "outcome": it.outcome.value if hasattr(it.outcome, "value") else str(it.outcome),
                "reason": it.reason,
            }
            for it in self.evidence_items
        ]
        return d


def evidence_blob(items: Sequence[EvidenceItem], scored_chunks: Sequence[Tuple[Any, float]]) -> str:
    """Concatenate accepted evidence text for validation."""
    allowed_ids = {
        it.chunk_id
        for it in items
        if it.outcome in (EvidenceOutcome.SUPPORTING, EvidenceOutcome.RELEVANT_NOT_SUPPORTING)
    }
    parts: List[str] = []
    for chunk, _score in scored_chunks:
        cid = chunk_id_of(chunk)
        if allowed_ids and cid not in allowed_ids:
            # Still allow content if no supporting labels yet (fresh decision)
            if items:
                continue
        parts.append(chunk_content(chunk))
    if not parts:
        parts = [chunk_content(c) for c, _ in scored_chunks]
    return "\n".join(parts)


def attributions_from_items(items: Sequence[EvidenceItem]) -> List[EvidenceAttribution]:
    return [
        EvidenceAttribution(
            document_id=it.document_id,
            chunk_id=it.chunk_id,
            page_numbers=list(it.page_numbers or []),
            section_label=it.section_label,
            score=float(it.score),
            rank=int(it.rank),
            outcome=it.outcome.value if hasattr(it.outcome, "value") else str(it.outcome),
        )
        for it in items
        if it.outcome in (EvidenceOutcome.SUPPORTING, EvidenceOutcome.RELEVANT_NOT_SUPPORTING)
    ]


def classify_answerability(
    query: str,
    decision: EvidenceDecision,
    *,
    required_topics: Optional[Sequence[str]] = None,
) -> Answerability:
    unsupported = list(decision.unsupported_claims or []) + [
        f"pattern:{p}" for p in query_requests_unsupported_fact(query)
    ]
    # Dedup
    seen = set()
    unsupported = [u for u in unsupported if not (u in seen or seen.add(u))]

    if decision.outcome == EvidenceOutcome.INSUFFICIENT and not decision.sufficient:
        if decision.covered_topics and (required_topics or unsupported):
            return Answerability.PARTIAL
        return Answerability.INSUFFICIENT

    if unsupported and decision.sufficient:
        return Answerability.PARTIAL
    if unsupported and decision.items:
        # Related hits but unsupported exact fact asked
        supporting = [i for i in decision.items if i.outcome == EvidenceOutcome.SUPPORTING]
        if supporting and (_FEE_ASK.search(query or "") or _DATE_ASK.search(query or "") or _TIME_ASK.search(query or "")):
            return Answerability.PARTIAL
        if not supporting:
            return Answerability.INSUFFICIENT

    if decision.sufficient and decision.outcome == EvidenceOutcome.SUPPORTING:
        return Answerability.ANSWERABLE
    if decision.items and any(i.outcome == EvidenceOutcome.SUPPORTING for i in decision.items):
        return Answerability.ANSWERABLE
    if decision.items and any(
        i.outcome == EvidenceOutcome.RELEVANT_NOT_SUPPORTING for i in decision.items
    ):
        return Answerability.PARTIAL
    return Answerability.INSUFFICIENT


def find_forbidden_inventions(answer: str, evidence_text: str) -> List[str]:
    """Detect answer spans that invent fees/dates/guarantees absent from evidence."""
    ans = answer or ""
    ev = (evidence_text or "").lower()
    found: List[str] = []
    for pat in _FORBIDDEN_INVENTION_PATTERNS:
        for m in pat.finditer(ans):
            span = m.group(0)
            # Allow if the same numeric/fee phrase exists in evidence
            if span.lower() in ev:
                continue
            # For currency amounts, require the digits in evidence
            digits = re.findall(r"\d[\d,]*", span)
            if digits and all(d.replace(",", "") in re.sub(r"[^\d]", " ", ev) for d in digits):
                # still require nearby fee context in evidence for fee patterns
                if "fee" in pat.pattern or "₹" in span or "rs" in span.lower():
                    if not any(k in ev for k in ("fee", "₹", "rs", "charge", "cost")):
                        found.append(span)
                        continue
                continue
            found.append(span)
    return found


def answer_supported_by_evidence(answer: str, evidence_text: str, *, min_overlap: float = 0.28) -> bool:
    """Lexical overlap gate: answer content words should largely appear in evidence."""
    a_tokens = {t for t in re.findall(r"[a-zA-Z\u0900-\u097f\u0b00-\u0b7f]{3,}", (answer or "").lower())}
    if not a_tokens:
        return False
    e_tokens = set(re.findall(r"[a-zA-Z\u0900-\u097f\u0b00-\u0b7f]{3,}", (evidence_text or "").lower()))
    if not e_tokens:
        return False
    # Stopwords-ish
    stop = {
        "the", "and", "for", "with", "that", "this", "from", "your", "you", "can", "are", "was",
        "please", "according", "guide", "about", "have", "will", "into", "they", "their",
    }
    a_tokens -= stop
    if not a_tokens:
        return True
    hit = sum(1 for t in a_tokens if t in e_tokens)
    return (hit / len(a_tokens)) >= min_overlap


def extract_caveats_from_evidence(evidence_text: str) -> List[str]:
    low = (evidence_text or "").lower()
    return [p for p in _CAVEAT_PHRASES if p in low]


def ensure_caveats(answer: str, evidence_text: str, query: str) -> Tuple[str, List[str]]:
    """Append critical caveats present in evidence but missing from the draft."""
    preserved: List[str] = []
    out = (answer or "").rstrip()
    low_ans = out.lower()
    low_q = (query or "").lower()
    low_ev = (evidence_text or "").lower()

    # Bonafide eligibility / statewide
    if ("bonafide" in low_q or "bona fide" in low_q) and ("eligib" in low_q or "statewide" in low_q or "rule" in low_q):
        if "no single statewide" in low_ev and "no single statewide" not in low_ans:
            out = f"{out} There is no single statewide eligibility rule; criteria depend on the issuing institution."
            preserved.append("no single statewide")
        elif "institution" in low_ev and "institution" not in low_ans and "eligib" in low_q:
            out = f"{out} Eligibility depends on the issuing institution or authority."
            preserved.append("institution-dependent")

    # Indicative checklist
    if "document" in low_q and "indicative" in low_ev and "indicative" not in low_ans:
        out = f"{out} Document lists are indicative general guidance and may vary."
        preserved.append("indicative")

    # Subhadra not a guarantee
    if "subhadra" in low_q and ("50,000" in low_ev or "50000" in low_ev or "not a guarantee" in low_ev):
        if "not a guarantee" in low_ev and "guarantee" not in low_ans:
            out = f"{out} Receiving the benefit is not a guarantee; approval rests with the concerned office."
            preserved.append("not a guarantee")

    # Aadhaar authorisation caveat
    if "aadhaar" in low_q or "aadhar" in low_q:
        if "does not establish" in low_ev and "does not establish" not in low_ans and (
            "authoris" in low_q or "center" in low_q or "centre" in low_q or "enrol" in low_q
        ):
            out = f"{out} I don't have confirmation that Jana Seva is an authorised Aadhaar enrolment centre."
            preserved.append("does not establish")

    return out, preserved


_AGENT_TRANSFER_OFFER = {
    "en": (
        "If you want, I can transfer your call to an agent for further information. "
        "Just say yes, or press 9."
    ),
    "hi": (
        "अगर आप चाहें, तो मैं आगे की जानकारी के लिए आपकी कॉल एजेंट को ट्रांसफर कर सकती हूँ। "
        "बस हाँ बोलिए, या 9 दबा दीजिए।"
    ),
    "or": (
        "ଆପଣ ଚାହିଁଲେ, ଅଧିକ ସୂଚନା ପାଇଁ ମୁଁ ଆପଣଙ୍କ କଲ୍ ଏଜେଣ୍ଟଙ୍କୁ ଟ୍ରାନ୍ସଫର କରିପାରିବି। "
        "କେବଳ ହଁ କୁହନ୍ତୁ, କିମ୍ବା 9 ଦବାନ୍ତୁ।"
    ),
}

_FALLBACK_NO_KNOWLEDGE = {
    "en": (
        "I'm sorry, I don't have that information with me. "
        "If you'd like, I can transfer you to an agent who may be able to help — "
        "just say yes, or press 9."
    ),
    "hi": (
        "माफ़ कीजिए, ये जानकारी मेरे पास नहीं है। "
        "चाहें तो मैं एजेंट से जोड़ सकती हूँ जो मदद कर सकें — "
        "हाँ बोलिए, या 9 दबा दीजिए।"
    ),
    "or": (
        "କ୍ଷମା କରନ୍ତୁ, ଏହି ସୂଚନା ମୋ ପାଖରେ ନାହିଁ। "
        "ଚାହିଁଲେ ମୁଁ ଏଜେଣ୍ଟଙ୍କ ସହ ଯୋଡ଼ିପାରିବି ଯେଉଁମାନେ ସାହାଯ୍ୟ କରିପାରନ୍ତି — "
        "ହଁ କୁହନ୍ତୁ, କିମ୍ବା 9 ଦବାନ୍ତୁ।"
    ),
}


def fallback_no_knowledge(*, language: str = "en") -> str:
    return _FALLBACK_NO_KNOWLEDGE.get(language) or _FALLBACK_NO_KNOWLEDGE["en"]


def agent_transfer_offer(*, language: str = "en") -> str:
    return _AGENT_TRANSFER_OFFER.get(language) or _AGENT_TRANSFER_OFFER["en"]


def with_agent_transfer_offer(text: str, *, language: str = "en") -> str:
    """Append a spoken agent-transfer option if the reply does not already offer one."""
    base = " ".join((text or "").split()).strip()
    if not base:
        return agent_transfer_offer(language=language)
    lower = base.lower()
    if any(
        m in lower
        for m in (
            "press 9",
            "connect you to an agent",
            "connect to an agent",
            "transfer your call",
            "speak with a representative",
            "talk to an agent",
            "एजेंट",
            "प्रतिनिधि",
            "ଏଜେଣ୍ଟ",
            "ପ୍ରତିନିଧି",
        )
    ):
        return base
    return f"{base} {agent_transfer_offer(language=language)}".strip()


def abstention_text(query: str, *, language: str = "en", missing: Optional[str] = None) -> str:
    offer = agent_transfer_offer(language=language)
    lang = language if language in ("en", "hi", "or") else "en"
    # Fee / date / time — natural, no “guide” wording
    if _FEE_ASK.search(query or ""):
        if lang == "hi":
            return (
                "माफ़ कीजिए, सटीक फीस की जानकारी मेरे पास नहीं है। "
                "कृपया संबंधित ऑफिस से पुष्टि कर लें। "
                f"{offer}"
            )
        if lang == "or":
            return (
                "କ୍ଷମା କରନ୍ତୁ, ସଠିକ୍ ଫିସ୍ ବିଷୟରେ ମୋ ପାଖରେ ସୂଚନା ନାହିଁ। "
                "ଦୟାକରି ସମ୍ପର୍କିତ କାର୍ଯ୍ୟାଳୟରୁ ନିଶ୍ଚିତ କରନ୍ତୁ। "
                f"{offer}"
            )
        return (
            "I don't have the exact fee amount with me right now. "
            "Please check with the office or official portal. "
            f"{offer}"
        )
    if _DATE_ASK.search(query or ""):
        if lang == "hi":
            return (
                "माफ़ कीजिए, सही तारीख की जानकारी मेरे पास नहीं है। "
                "कृपया संबंधित ऑफिस से पूछ लें। "
                f"{offer}"
            )
        if lang == "or":
            return (
                "କ୍ଷମା କରନ୍ତୁ, ସଠିକ୍ ତାରିଖ ବିଷୟରେ ମୋ ପାଖରେ ସୂଚନା ନାହିଁ। "
                "ଦୟାକରି ସମ୍ପର୍କିତ କାର୍ଯ୍ୟାଳୟରୁ ପଚାରନ୍ତୁ। "
                f"{offer}"
            )
        return (
            "Sorry, I don't have that exact date with me. "
            "Please check with the concerned office. "
            f"{offer}"
        )
    if _TIME_ASK.search(query or ""):
        if lang == "hi":
            return (
                "माफ़ कीजिए, प्रोसेसिंग का तय समय मेरे पास नहीं है। "
                "कृपया संबंधित ऑफिस से पूछ लें। "
                f"{offer}"
            )
        if lang == "or":
            return (
                "କ୍ଷମା କରନ୍ତୁ, ପ୍ରକ୍ରିୟାକରଣର ନିର୍ଦ୍ଧାରିତ ସମୟ ମୋ ପାଖରେ ନାହିଁ। "
                "ଦୟାକରି ସମ୍ପର୍କିତ କାର୍ଯ୍ୟାଳୟରୁ ପଚାରନ୍ତୁ। "
                f"{offer}"
            )
        return (
            "Sorry, I don't have a fixed processing time with me. "
            "Please check with the concerned office. "
            f"{offer}"
        )
    return fallback_no_knowledge(language=lang)


def partial_text(supported: str, missing_note: str, *, language: str = "en") -> str:
    supported = (supported or "").strip()
    missing_note = (missing_note or "").strip()
    if supported and missing_note:
        combined = f"{supported} {missing_note}".strip()
    else:
        combined = supported or missing_note
    # Partial answers that withhold a fact should still offer agent help
    if missing_note and any(
        k in missing_note.lower()
        for k in (
            "does not specify",
            "don't have",
            "do not have",
            "confirm with",
            "not promise",
            "not give an exact",
        )
    ):
        return with_agent_transfer_offer(combined, language=language)
    return combined


def to_voice_friendly(text: str, *, query: str = "", evidence_text: str = "") -> str:
    """Rewrite guide extract into short IVR speech without adding facts.

    Strips brochure leads ("The website describes…", section-title prefixes) and
    softens document-note phrasing. Does not invent fees, dates, or eligibility.
    If the rewrite would no longer be evidence-supported, returns a mild cleanup
    of the original instead.
    """
    original = " ".join((text or "").split()).strip()
    if not original:
        return original

    out = original
    out = _SECTION_LEAD_RE.sub("", out)
    # "an income certificate as an official record" after stripping website phrase
    out = re.sub(
        r"(?i)^(?:the\s+website\s+describes\s+(?:an?\s+)?)?",
        "",
        out,
    )
    out = re.sub(
        r"(?i)\bthe\s+website\s+describes\s+(?:an?\s+)?",
        "",
        out,
    )
    out = re.sub(
        r"(?i)\bthe\s+services\s+page\s+advertises\s+",
        "You can get help with ",
        out,
    )
    out = re.sub(
        r"(?i)\bit\s+does\s+not\s+publish\s+detailed\s+",
        "I don't have detailed ",
        out,
    )
    out = re.sub(
        r"(?i)\bit\s+does\s+not\s+provide\s+a\s+separate\s+detailed\s+",
        "I don't have a separate detailed ",
        out,
    )
    out = re.sub(r"(?i)\bimportant\s+notes?\s*[:.]?\s*", "Please note: ", out)
    out = re.sub(r"(?i)\bthe\s+site\s+page'?s?\s+statement\s+of\s+", "", out)
    # Never speak “guide” / brochure leads to the caller
    out = re.sub(r"(?i)\baccording\s+to\s+the\s+guide,?\s*", "", out)
    out = re.sub(r"(?i)\bthe\s+guide\s+(lists|says|mentions|notes)\s*:?\s*", "", out)
    out = re.sub(r"(?i)\bthe\s+guide\s+does\s+not\s+(specify|promise|establish|list|provide)\b", "I don't have", out)
    out = re.sub(r"(?i)\bin\s+our\s+guide\b", "", out)
    out = re.sub(r"(?i)\bfrom\s+our\s+guide\b", "", out)
    out = re.sub(r"(?i)\bthe\s+guide\b", "", out)
    out = re.sub(r"(?i)^\s*:?\s*", "", out)
    # Drop leftover control / bullet glyphs from episode dumps
    out = re.sub(r"[\u007f•]+", " ", out)
    out = re.sub(r"\s+", " ", out).strip(" ,;:-")

    # Never speak episode metadata / bare URLs / category tags to the caller
    if re.search(
        r"(?i)(service\s+category\s*:|call conversation episode|website\s*:\s*https?://|"
        r"https?://janasevaodisha\.com\b|key inquiries\s*:|i don't have a verified answer|"
        r"eligibility\s*/\s*who may apply)",
        out,
    ):
        return ""

    # Natural openers for common "what is X" service blurbs
    ql = (query or "").lower()
    if re.search(r"(?i)^\s*(?:an?\s+)?income\s+certificate\s+as\s+an\s+official", out):
        out = re.sub(
            r"(?i)^\s*(?:an?\s+)?income\s+certificate\s+as\s+",
            "An income certificate is ",
            out,
        )
    if "what is" in ql and out and not out[0].isupper():
        out = out[0].upper() + out[1:]

    # Prefer short sentences for TTS
    if len(out) > 380:
        parts = re.split(r"(?<=[.!?])\s+", out)
        kept: List[str] = []
        total = 0
        for p in parts:
            if total + len(p) > 380:
                break
            kept.append(p)
            total += len(p)
        if kept:
            out = " ".join(kept)

    out = " ".join(out.split()).strip()
    if not out:
        return original

    # Safety: rewritten text must still be supported by evidence when available
    blob = evidence_text or original
    if evidence_text and not answer_supported_by_evidence(out, blob):
        # Mild cleanup only — keep original lexical content
        mild = re.sub(r"[\u007f•]+", " ", original)
        mild = _SECTION_LEAD_RE.sub("", mild)
        mild = " ".join(mild.split()).strip()
        return mild or original
    return out


def _extractive_from_chunks(query: str, scored_chunks: Sequence[Tuple[Any, float]], *, max_chars: int = 420) -> str:
    """Deterministic extractive draft from top supporting chunk sentences."""
    q_tokens = set(re.findall(r"[a-zA-Z]{3,}", (query or "").lower()))
    best_sents: List[Tuple[int, str]] = []
    for chunk, score in scored_chunks[:5]:
        content = chunk_content(chunk)
        for sent in re.split(r"(?<=[.!?])\s+", content):
            s = " ".join(sent.split()).strip()
            if len(s) < 40:
                continue
            st = set(re.findall(r"[a-zA-Z]{3,}", s.lower()))
            overlap = len(q_tokens & st) if q_tokens else 0
            # Prefer caveat sentences when eligibility/documents asked
            bonus = 2 if content_has_indicative_caveat(s) and any(
                k in (query or "").lower() for k in ("eligib", "document", "checklist", "statewide")
            ) else 0
            best_sents.append((overlap + bonus, s))
    best_sents.sort(key=lambda x: x[0], reverse=True)
    parts: List[str] = []
    total = 0
    seen = set()
    for _sc, s in best_sents:
        key = s[:80].lower()
        if key in seen:
            continue
        seen.add(key)
        if total + len(s) > max_chars:
            break
        parts.append(s if s.endswith((".", "!", "?")) else s + ".")
        total += len(s)
        if len(parts) >= 2:
            break
    return " ".join(parts)


def ground_answer(
    query: str,
    scored_chunks: Sequence[Tuple[Any, float]],
    *,
    decision: Optional[EvidenceDecision] = None,
    draft: Optional[str] = None,
    language: str = "en",
    required_topics: Optional[Sequence[str]] = None,
    unsupported_topics: Optional[Sequence[str]] = None,
    guide_sufficient: Any = True,
) -> GroundedAnswerResult:
    """Produce an evidence-bound answer or abstention for one (sub)question."""
    if decision is None:
        # Infer unsupported exact facts from the query itself.
        unsup = list(unsupported_topics or [])
        if query_requests_unsupported_fact(query) or _FEE_ASK.search(query or "") or _DATE_ASK.search(query or ""):
            # Fees/dates: treat as insufficient unless evidence explicitly contains them.
            guide_sufficient = False if (_FEE_ASK.search(query or "") or _DATE_ASK.search(query or "")) else guide_sufficient
            if _FEE_ASK.search(query or ""):
                unsup.append("exact fee")
            if _DATE_ASK.search(query or ""):
                unsup.append("exact date")
        decision = accept_evidence(
            query,
            scored_chunks,
            required_topics=required_topics,
            unsupported_topics=unsup,
            guide_sufficient=guide_sufficient,
        )

    answerability = classify_answerability(query, decision, required_topics=required_topics)
    items = list(decision.items or [])
    attrs = attributions_from_items(items)
    blob = evidence_blob(items, scored_chunks)

    # Exact unsupported asks with no fee/date in evidence → abstain (possibly partial).
    asks_fee = bool(_FEE_ASK.search(query or ""))
    asks_date = bool(_DATE_ASK.search(query or ""))
    asks_time = bool(_TIME_ASK.search(query or ""))
    evidence_has_fee = bool(re.search(r"(?i)\b(?:fee|₹|rs\.?)\b.*\d|\d.*\b(?:fee|₹|rs\.?)\b", blob))
    evidence_has_date = bool(re.search(r"(?i)\b(?:\d{1,2}\s+[A-Za-z]+|\d{4}-\d{2}-\d{2}|instalment date)\b", blob))
    evidence_has_time = bool(
        re.search(r"(?i)\b(?:\d+\s*(?:day|days|hour|hours|week|weeks)|processing\s+time\s+is)\b", blob)
    )

    if asks_fee and not evidence_has_fee:
        decision.unsupported_claims = list(dict.fromkeys([*(decision.unsupported_claims or []), "exact fee"]))
    if asks_date and not evidence_has_date:
        decision.unsupported_claims = list(dict.fromkeys([*(decision.unsupported_claims or []), "exact date"]))
    if asks_time and not evidence_has_time:
        decision.unsupported_claims = list(dict.fromkeys([*(decision.unsupported_claims or []), "exact processing time"]))

    missing_exact = (
        (asks_fee and not evidence_has_fee)
        or (asks_date and not evidence_has_date)
        or (asks_time and not evidence_has_time)
    )
    # Reclassify after fee/date/time check
    if missing_exact:
        topical = any(
            i.outcome in (EvidenceOutcome.SUPPORTING, EvidenceOutcome.RELEVANT_NOT_SUPPORTING) for i in items
        )
        answerability = Answerability.PARTIAL if topical else Answerability.INSUFFICIENT

    if answerability == Answerability.INSUFFICIENT or not scored_chunks:
        miss = "exact fee" if asks_fee else ("exact date" if asks_date else "that detail")
        return GroundedAnswerResult(
            text=abstention_text(query, language=language, missing=miss),
            answerability=Answerability.INSUFFICIENT,
            abstained=True,
            grounded=False,
            evidence_items=items,
            attributions=attrs,
            unsupported_claims=list(decision.unsupported_claims or []),
            validation_mode="context_level",
            reason=decision.reason or "insufficient_evidence",
            source="abstention",
        )

    # Build or validate draft
    draft_text = (draft or "").strip()
    if not draft_text:
        draft_text = _extractive_from_chunks(query, scored_chunks)

    forbidden = find_forbidden_inventions(draft_text, blob) if draft_text else []
    if forbidden:
        # Strip invented spans by falling back to extractive
        draft_text = _extractive_from_chunks(query, scored_chunks)
        forbidden2 = find_forbidden_inventions(draft_text, blob)
        if forbidden2:
            draft_text = ""
            forbidden = forbidden2

    if draft_text and not answer_supported_by_evidence(draft_text, blob):
        # Reject unsupported model/SLM draft
        draft_text = _extractive_from_chunks(query, scored_chunks)
        if draft_text and not answer_supported_by_evidence(draft_text, blob):
            draft_text = ""

    caveats: List[str] = []
    if draft_text:
        draft_text, caveats = ensure_caveats(draft_text, blob, query)

    if answerability == Answerability.PARTIAL:
        missing_bits = []
        if asks_fee and not evidence_has_fee:
            missing_bits.append(
                "I don't have the exact fee details; please confirm with the concerned office."
            )
        if asks_date and not evidence_has_date:
            missing_bits.append(
                "I don't have that exact date; please confirm with the concerned office."
            )
        if asks_time and not evidence_has_time:
            missing_bits.append(
                "I don't have a fixed processing time; please confirm with the concerned office."
            )
        for u in decision.unsupported_claims or []:
            if "fee" in u and not any("fee" in m for m in missing_bits):
                missing_bits.append(
                    "I don't have the exact fee details; please confirm with the concerned office."
                )
        if not draft_text:
            # Only missing parts
            text = " ".join(missing_bits) or abstention_text(query, language=language)
            return GroundedAnswerResult(
                text=text,
                answerability=Answerability.PARTIAL,
                abstained=not bool(missing_bits and draft_text),
                grounded=False,
                evidence_items=items,
                attributions=attrs,
                unsupported_claims=list(decision.unsupported_claims or []),
                caveats_preserved=caveats,
                forbidden_claims_blocked=forbidden,
                reason="partial_unsupported_fact",
                source="partial_abstention",
            )
        spoken = to_voice_friendly(draft_text, query=query, evidence_text=blob)
        text = partial_text(spoken, " ".join(missing_bits), language=language)
        return GroundedAnswerResult(
            text=text,
            answerability=Answerability.PARTIAL,
            abstained=False,
            grounded=True,
            evidence_items=items,
            attributions=attrs,
            unsupported_claims=list(decision.unsupported_claims or []),
            caveats_preserved=caveats,
            forbidden_claims_blocked=forbidden,
            reason="partial_answer",
            source="partial_grounded",
        )

    if not draft_text:
        return GroundedAnswerResult(
            text=abstention_text(query, language=language),
            answerability=Answerability.INSUFFICIENT,
            abstained=True,
            grounded=False,
            evidence_items=items,
            attributions=attrs,
            unsupported_claims=list(decision.unsupported_claims or []),
            forbidden_claims_blocked=forbidden,
            reason="no_supported_draft",
            source="abstention",
        )

    spoken = to_voice_friendly(draft_text, query=query, evidence_text=blob)
    return GroundedAnswerResult(
        text=spoken,
        answerability=Answerability.ANSWERABLE,
        abstained=False,
        grounded=True,
        evidence_items=items,
        attributions=attrs,
        unsupported_claims=list(decision.unsupported_claims or []),
        caveats_preserved=caveats,
        forbidden_claims_blocked=forbidden,
        reason="evidence_supported",
        source="grounded",
    )


def ground_compound_answers(
    subquestions: Sequence[str],
    per_topic_scored: Dict[str, Sequence[Tuple[Any, float]]],
    *,
    language: str = "en",
) -> GroundedAnswerResult:
    """Independently ground each subquestion; concatenate voice-friendly result."""
    from services.knowledge.evidence_acceptance import detect_query_services

    parts: List[str] = []
    all_items: List[EvidenceItem] = []
    all_attrs: List[EvidenceAttribution] = []
    unsupported: List[str] = []
    any_grounded = False
    any_abstain = False
    statuses: List[Answerability] = []

    for sub in subquestions:
        topics = detect_query_services(sub)
        key = topics[0] if topics else "all"
        scored = list(per_topic_scored.get(key) or per_topic_scored.get("all") or [])
        # Fallback: merge all topic corpora if specific missing
        if not scored:
            for v in per_topic_scored.values():
                scored.extend(list(v))
        res = ground_answer(sub, scored, language=language)
        statuses.append(res.answerability)
        all_items.extend(res.evidence_items)
        all_attrs.extend(res.attributions)
        unsupported.extend(res.unsupported_claims)
        if res.grounded and res.text:
            parts.append(res.text)
            any_grounded = True
        elif res.abstained and res.text:
            parts.append(res.text)
            any_abstain = True

    if Answerability.PARTIAL in statuses or (any_grounded and any_abstain):
        ability = Answerability.PARTIAL
    elif any_grounded:
        ability = Answerability.ANSWERABLE
    else:
        ability = Answerability.INSUFFICIENT

    text = " ".join(p for p in parts if p).strip()
    if not text:
        text = abstention_text(subquestions[0] if subquestions else "", language=language)

    return GroundedAnswerResult(
        text=text,
        answerability=ability,
        abstained=ability == Answerability.INSUFFICIENT,
        grounded=any_grounded,
        evidence_items=all_items,
        attributions=all_attrs,
        unsupported_claims=list(dict.fromkeys(unsupported)),
        reason=f"compound:{','.join(s.value for s in statuses)}",
        source="compound_grounded",
    )


def decision_from_retrieved(query: str, retrieved: Any) -> EvidenceDecision:
    """Prefer RetrievedContext.evidence; else compute from scored_chunks."""
    existing = getattr(retrieved, "evidence", None)
    if isinstance(existing, EvidenceDecision):
        # Refresh unsupported flags from query
        extra = query_requests_unsupported_fact(query)
        if extra:
            existing.unsupported_claims = list(dict.fromkeys([*(existing.unsupported_claims or []), *extra]))
        return existing
    scored = list(getattr(retrieved, "scored_chunks", []) or [])
    guide_sufficient: Any = True
    if query_requests_unsupported_fact(query) or _FEE_ASK.search(query or "") or _DATE_ASK.search(query or ""):
        guide_sufficient = False
    return accept_evidence(query, scored, guide_sufficient=guide_sufficient)
