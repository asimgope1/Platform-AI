"""Contextual STT interpretation for Jana Seva IVR (Task 21321).

Separates:
  - original_transcript: exact STT / caller text (never overwritten)
  - normalized_transcript: justified corrections only
  - retrieval_query: text used for knowledge retrieval
  - detected_topics / subquestions: interpreted intent
  - normalization_reason: audit trail

Prefer clarification over aggressive guessing. No global substitutions.
"""
from __future__ import annotations

import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from services.conversation.dialogue_state import detect_topics


# Certificate / citizen-service context cues (English + common Indic loan forms).
_CERT_CONTEXT_RE = re.compile(
    r"(?i)\b(?:"
    r"certificate|certificat|apply|application|eligibility|eligible|document|documents|"
    r"odisha|jana\s*seva|bonafide|bona\s*fide|pan|aadhaar|aadhar|subhadra|"
    r"caste|income|residence|voter|affidavit|scheme|yojana|"
    r"प्रमाणपत्र|आधार|पैन|सुभद्रा|ପ୍ରମାଣପତ୍ର|ଆଧାର"
    r")\b"
)

_NEGATION_RE = re.compile(
    r"(?i)\b(?:not|never|no|without|except|only|don't|dont|nahi|नहीं|ନୁହେଁ)\b"
)

# High-confidence entity fixes (observed staging STT). Always scoped.
_HIGH_CONFIDENCE: List[Tuple[re.Pattern[str], str, str]] = [
    (re.compile(r"(?i)\bsubhadraya\s*,?\s*ujna\b"), "Subhadra Yojana", "subhadra_comma_split"),
    (re.compile(r"(?i)\b(?:suvadra|subadra|suvardha|subhadrak)\b"), "Subhadra", "subhadra_phonetic"),
    # Whisper often truncates Subhadra → Subhadr; "ice-cream" is a common garble for "scheme"
    (re.compile(r"(?i)\bsubhadr\s+ice[-\s]*creams?\b"), "Subhadra Scheme", "subhadr_icecream"),
    (re.compile(r"(?i)\bsubhadr\s+schemes?\b"), "Subhadra Scheme", "subhadr_scheme"),
    (re.compile(r"(?i)\bsubhadr\b"), "Subhadra", "subhadr_trunc"),
    (re.compile(r"(?i)\bsubhadras?\s+seem\b"), "Subhadra Scheme", "subhadra_seem"),
    # Whisper often glues Subhadra + benefit → Subhadravanifit / Subhadra vanifit
    (re.compile(r"(?i)\bsubhadra\s*vanifits?\b"), "Subhadra benefit", "subhadra_vanifit"),
    (re.compile(r"(?i)\bsubhadravanifits?\b"), "Subhadra benefit", "subhadravanifit"),
    (re.compile(r"(?i)\bbona\s+fide\b"), "bonafide", "bonafide_spacing"),
    (re.compile(r"(?i)\bbona\s+fives?\s+certificates?\b"), "bonafide certificate", "bona_fives_certificate"),
    # "one of our five certificate" / "one of five certificate" (common Whisper garble for bonafide)
    (
        re.compile(r"(?i)\bone\s+of\s+(?:our\s+|the\s+)?five\s+certificates?\b"),
        "bonafide certificate",
        "one_of_five_certificate",
    ),
    (re.compile(r"(?i)\bpans\s+card\b"), "PAN Card", "pans_card"),
    (re.compile(r"(?i)\bpan\s+cart\b"), "PAN Card", "pan_cart"),
    (re.compile(r"(?i)\b(?:aadhar|adhaar)\b"), "Aadhaar", "aadhaar_spelling"),
    # Common STT garble for residence / income / caste
    (re.compile(r"(?i)\bresiden(?:ce|tial|s)\s+certificates?\b"), "residence certificate", "residence_stt"),
    (re.compile(r"(?i)\bin\s*come\s+certificates?\b"), "income certificate", "income_spacing"),
    (re.compile(r"(?i)\bcast\s+certificates?\b"), "caste certificate", "cast_certificate"),
    (re.compile(r"(?i)\bsubhadra\s+yojna\b"), "Subhadra Yojana", "subhadra_yojna"),
    # Whisper: salary slips → "service leaves"; my college ID → "homemade college ID"
    (re.compile(r"(?i)\bservice\s+leaves?\b"), "salary slips", "service_leaves_salary"),
    (re.compile(r"(?i)\bhomemade\s+college\s+ids?\b"), "my college ID", "homemade_college_id"),
    (re.compile(r"(?i)\bformer\s+different\b"), "format different", "former_format"),
    # Whisper often hears "disconnect the call" as "different / differ the call"
    (
        re.compile(r"(?i)\b(?:different|differ|difference|defer)\s+(?:the\s+|this\s+)?call\b"),
        "disconnect the call",
        "disconnect_different_call",
    ),
    (
        re.compile(r"(?i)\b(?:let me|please)\s+(?:different|differ)\s+(?:the\s+)?call\b"),
        "disconnect the call",
        "disconnect_let_me_different",
    ),
]

# Contextual-only candidates (require certificate/service context or active topic).
_CONTEXTUAL: List[Tuple[re.Pattern[str], str, str, str]] = [
    # pattern, replacement, reason, required_topic_hint
    (
        re.compile(r"(?i)\bone\s+of\s+(?:our\s+|the\s+)?five\b"),
        "bonafide",
        "one_of_five_contextual",
        "Bonafide Certificate",
    ),
    (re.compile(r"(?i)\bbona\s+fives?\b"), "bonafide", "bona_fives_contextual", "Bonafide Certificate"),
    (re.compile(r"(?i)\bdark\s+card\b"), "Aadhaar card", "dark_card_contextual", "Aadhaar Card"),
]

_AMBIGUOUS_CERTIFICATE_RE = re.compile(
    r"(?i)^(?:tell\s+me\s+about\s+|what\s+about\s+|i\s+need\s+|about\s+)?(?:the\s+)?certificates?\s*[?.!]*$"
)

_QUESTION_TYPES = (
    ("documents", re.compile(r"(?i)\bdocuments?\b|\bchecklist\b|\bpapers?\b")),
    ("eligibility", re.compile(r"(?i)\beligib|\bwho\s+(?:can|may|is)\b|\bqualify")),
    ("correction", re.compile(r"(?i)\bcorrect(?:ion)?\b|\bduplicate\b|\breprint\b|\bupdate\b")),
    ("application", re.compile(r"(?i)\bapply\b|\bapplication\b|\bprocess\b|\bsteps?\b|\bhow\s+(?:can|do|to)\b")),
    ("overview", re.compile(r"(?i)\btell\s+me\b|\bexplain\b|\babout\b|\bwhat\s+is\b")),
)


@dataclass
class SubQuestion:
    text: str
    topic: Optional[str] = None
    question_type: str = "overview"


@dataclass
class PendingClarification:
    action_id: str
    call_uuid: str
    turn_id: int
    original_transcript: str
    candidates: List[str]
    prompt: str
    reason: str
    status: str = "pending"
    created_at: float = field(default_factory=time.time)
    expires_at: float = 0.0

    def __post_init__(self) -> None:
        if not self.expires_at:
            self.expires_at = self.created_at + 120.0

    def is_active(self, now: Optional[float] = None) -> bool:
        now = time.time() if now is None else now
        return self.status == "pending" and now <= self.expires_at

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> Optional["PendingClarification"]:
        if not data:
            return None
        try:
            return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
        except TypeError:
            return None


@dataclass
class SttInterpretation:
    original_transcript: str
    normalized_transcript: str
    retrieval_query: str
    detected_topics: List[str] = field(default_factory=list)
    subquestions: List[SubQuestion] = field(default_factory=list)
    normalization_reason: str = ""
    needs_clarification: bool = False
    clarification_prompt: Optional[str] = None
    clarification_candidates: List[str] = field(default_factory=list)
    language_hint: Optional[str] = None
    negations_preserved: bool = True
    false_normalization_risk: str = "low"  # low|medium|high

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d


def _has_cert_context(text: str, active_topic: Optional[str] = None) -> bool:
    if active_topic and any(
        k in active_topic.lower()
        for k in ("certificate", "aadhaar", "pan", "bonafide", "subhadra", "voter", "caste", "income", "residence")
    ):
        return True
    return bool(_CERT_CONTEXT_RE.search(text or ""))


def _question_type(text: str) -> str:
    for name, pat in _QUESTION_TYPES:
        if pat.search(text or ""):
            return name
    return "overview"


def _apply_high_confidence(text: str) -> Tuple[str, List[str]]:
    reasons: List[str] = []
    out = text
    for pat, repl, reason in _HIGH_CONFIDENCE:
        if pat.search(out):
            out = pat.sub(repl, out)
            reasons.append(reason)
    return out, reasons


def _apply_contextual(
    text: str,
    *,
    active_topic: Optional[str],
) -> Tuple[str, List[str], List[str], Optional[str]]:
    """Returns (text, reasons, clarify_candidates, clarify_prompt)."""
    reasons: List[str] = []
    clarify_candidates: List[str] = []
    clarify_prompt: Optional[str] = None
    out = text
    ctx = _has_cert_context(out, active_topic)

    for pat, repl, reason, topic_hint in _CONTEXTUAL:
        if not pat.search(out):
            continue
        # dark card: only with ID/certificate context or active Aadhaar topic
        if reason.startswith("dark_card"):
            aadhaar_ctx = ctx or (active_topic and "aadhaar" in (active_topic or "").lower())
            if aadhaar_ctx:
                out = pat.sub(repl, out)
                reasons.append(reason)
            else:
                # Unrelated context: leave unchanged (do not guess).
                reasons.append("dark_card_skipped_unrelated")
            continue
        # one of five / bona fives without "certificate"
        if ctx:
            out = pat.sub(repl, out)
            reasons.append(reason)
        else:
            # Ambiguous in non-certificate chat — do not substitute.
            reasons.append(f"{reason}_skipped_no_context")
    return out, reasons, clarify_candidates, clarify_prompt


def _check_ambiguous_certificate(text: str, topics: Sequence[str]) -> Optional[Tuple[str, List[str]]]:
    if topics:
        return None
    if _AMBIGUOUS_CERTIFICATE_RE.search((text or "").strip()):
        return (
            "Which certificate are you asking about — for example Bonafide, Caste, Income, or Residence?",
            ["Bonafide Certificate", "Caste Certificate", "Income Certificate", "Residence Certificate"],
        )
    return None


def build_subquestions(normalized: str, topics: Sequence[str]) -> List[SubQuestion]:
    from services.conversation.response_generator import split_subquestions

    parts = split_subquestions(normalized)
    if not parts:
        parts = [normalized]
    subs: List[SubQuestion] = []
    for part in parts:
        part_topics = detect_topics(part)
        topic = part_topics[0] if part_topics else (topics[0] if len(topics) == 1 else None)
        # If single part still has multiple topics, keep as one overview unless split already separated.
        if len(part_topics) > 1 and len(parts) == 1:
            for t in part_topics:
                qt = _question_type(part)
                # Prefer topic-specific retrieval query text.
                subs.append(SubQuestion(text=f"{part} ({t})", topic=t, question_type=qt))
            continue
        subs.append(SubQuestion(text=part, topic=topic, question_type=_question_type(part)))
    return subs


def interpret_utterance(
    original: str,
    *,
    active_topic: Optional[str] = None,
    language: Optional[str] = None,
    compound_topics: Optional[Dict[str, str]] = None,
    call_uuid: str = "unknown",
    turn_id: int = 0,
) -> SttInterpretation:
    """Deterministic contextual interpretation. Never mutates ``original``."""
    raw = (original or "").strip()
    if not raw:
        return SttInterpretation(
            original_transcript="",
            normalized_transcript="",
            retrieval_query="",
            needs_clarification=True,
            clarification_prompt="Sorry, I did not catch that. Could you please repeat?",
            clarification_candidates=[],
            normalization_reason="empty_transcript",
        )

    # Preserve negations inventory for audit
    negations_before = _NEGATION_RE.findall(raw)

    text, reasons = _apply_high_confidence(raw)
    text, ctx_reasons, _, _ = _apply_contextual(text, active_topic=active_topic)
    reasons.extend(ctx_reasons)

    # Follow-up: "And the other one?" → pending compound topic
    other = re.search(r"(?i)^(?:and\s+)?(?:the\s+)?other\s+one\??$", text.strip())
    if other and compound_topics:
        pending = [t for t, st in compound_topics.items() if st == "pending"]
        if pending:
            text = f"Tell me about {pending[0]}."
            reasons.append("other_one_compound_followup")
        elif len(compound_topics) >= 2:
            # pick a topic that is not the active one
            for t in compound_topics:
                if t != active_topic:
                    text = f"Tell me about {t}."
                    reasons.append("other_one_non_active_topic")
                    break

    topics = detect_topics(text)
    # Topic detect also on raw (before any retrieval rewrite) for mixed-language asks
    topics_raw = detect_topics(raw)
    for t in topics_raw:
        if t not in topics:
            topics.append(t)
    # Hindi/Odia script topic cues (preserve original script; add English topic labels for routing)
    if re.search(r"आधार|ଆଧାର", raw) and "Aadhaar Card" not in topics:
        topics.append("Aadhaar Card")
        reasons.append("indic_script_aadhaar")
    if re.search(r"पैन|ପ୍ୟାନ୍", raw) and "PAN Card" not in topics:
        topics.append("PAN Card")
        reasons.append("indic_script_pan")
    if re.search(r"सुभद्रा|ସୁଭଦ୍ରା", raw) and "Subhadra Scheme" not in topics:
        topics.append("Subhadra Scheme")
        reasons.append("indic_script_subhadra")
    if re.search(r"(?i)आय\s*प्रमाण|ଆୟ\s*ପ୍ରମାଣ|income\s+cert", raw) and "Income Certificate" not in topics:
        topics.append("Income Certificate")
        reasons.append("indic_income")
    if re.search(r"(?i)जाति\s*प्रमाण|ଜାତି\s*ପ୍ରମାଣ|caste\s+cert", raw) and "Caste Certificate" not in topics:
        topics.append("Caste Certificate")
        reasons.append("indic_caste")
    if re.search(r"(?i)निवास|ବସତି|residence\s+cert", raw) and "Residence Certificate" not in topics:
        topics.append("Residence Certificate")
        reasons.append("indic_residence")
    if re.search(r"(?i)बोनाफाइड|bonafide|bona\s*fide|ବୋନାଫାଇଡ", raw) and "Bonafide Certificate" not in topics:
        topics.append("Bonafide Certificate")
        reasons.append("indic_bonafide")
    if re.search(r"(?i)वोटर|मतदाता|ଭୋଟର|voter|epic", raw) and "Voter ID" not in topics:
        topics.append("Voter ID")
        reasons.append("indic_voter")

    clarify = _check_ambiguous_certificate(text, topics)
    needs_clarification = False
    clarification_prompt = None
    clarification_candidates: List[str] = []
    risk = "low"
    if clarify:
        needs_clarification = True
        clarification_prompt, clarification_candidates = clarify
        reasons.append("ambiguous_certificate")
        risk = "medium"

    # If two high-level interpretations remain for a short ambiguous phrase
    # OBC/SEBC/SC/ST alone already imply caste — do not ask "which certificate?".
    _caste_cat = bool(
        re.search(
            r"(?i)\b(?:obc|sebc|scbc|sc|st|s\s*c|s\s*t|o\s*b\s*c|s\s*e\s*b\s*c|"
            r"schedule[d]?\s+caste|schedule[d]?\s+tribe)\b",
            text or "",
        )
    )
    if (
        not needs_clarification
        and len(topics) == 0
        and not _caste_cat
        and re.search(r"(?i)\bcertificate\b", text)
        and len(text.split()) <= 6
    ):
        needs_clarification = True
        clarification_prompt = "Are you asking about a specific certificate, such as Bonafide, Caste, Income, or Residence?"
        clarification_candidates = [
            "Bonafide Certificate",
            "Caste Certificate",
            "Income Certificate",
            "Residence Certificate",
        ]
        reasons.append("short_certificate_ambiguity")
        risk = "medium"

    negations_after = _NEGATION_RE.findall(text)
    negations_preserved = len(negations_before) <= len(negations_after) or not negations_before

    subs = build_subquestions(text, topics) if not needs_clarification else []
    retrieval = text
    # Hindi / Hinglish / Odia → English retrieval key only (keep normalized script intact)
    try:
        from services.conversation.multilang_ivr import normalize_multilang_query

        rewritten, ml_reason = normalize_multilang_query(text)
        if not ml_reason:
            rewritten, ml_reason = normalize_multilang_query(raw)
        if ml_reason and rewritten and rewritten != text:
            retrieval = rewritten
            reasons.append(ml_reason)
    except Exception:
        pass
    # Bare PAN expansion is retrieval-only (Task 21320) — applied later via expand_retrieval_query.

    return SttInterpretation(
        original_transcript=raw,
        normalized_transcript=text,
        retrieval_query=retrieval,
        detected_topics=topics,
        subquestions=subs,
        normalization_reason=";".join(reasons) if reasons else "none",
        needs_clarification=needs_clarification,
        clarification_prompt=clarification_prompt,
        clarification_candidates=clarification_candidates,
        language_hint=language,
        negations_preserved=negations_preserved,
        false_normalization_risk=risk,
    )


def make_pending_clarification(
    interp: SttInterpretation,
    *,
    call_uuid: str,
    turn_id: int,
) -> Optional[PendingClarification]:
    if not interp.needs_clarification or not interp.clarification_prompt:
        return None
    return PendingClarification(
        action_id=str(uuid.uuid4()),
        call_uuid=call_uuid or "unknown",
        turn_id=turn_id,
        original_transcript=interp.original_transcript,
        candidates=list(interp.clarification_candidates or []),
        prompt=interp.clarification_prompt,
        reason=interp.normalization_reason,
    )


def resolve_clarification_reply(
    user_text: str,
    pending: PendingClarification,
) -> Tuple[str, Optional[str], str]:
    """
    Resolve a clarification turn.

    Returns (action, topic_or_none, detail) where action is:
      confirm | reject | correct | unclear
    """
    from services.conversation.dialogue_state import is_affirmative, is_negative

    q = (user_text or "").strip()
    # Explicit correction: "No, I meant Bonafide" / "I meant PAN"
    meant = re.search(r"(?i)(?:meant|mean|about|for)\s+(.+)$", q)
    if meant:
        topics = detect_topics(meant.group(1))
        if topics:
            return "correct", topics[0], "explicit_meant"
        # Direct candidate name match
        frag = meant.group(1).strip().lower()
        for cand in pending.candidates:
            if cand.lower().split()[0] in frag or frag in cand.lower():
                return "correct", cand, "candidate_match"

    topics = detect_topics(q)
    if topics:
        return "correct", topics[0], "topic_in_reply"

    if is_affirmative(q) and pending.candidates:
        return "confirm", pending.candidates[0], "affirm_first_candidate"

    if is_negative(q):
        return "reject", None, "negative_no_replacement"

    return "unclear", None, "no_resolution"


def clarification_resume_query(topic: str, original: str) -> str:
    base = (original or "").strip()
    if base and len(base.split()) >= 3 and "certificate" not in base.lower():
        return f"{base} regarding {topic}"
    return f"Tell me about {topic}."
