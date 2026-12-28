"""Deterministic conversation-state helpers for informational IVR turns.

Owns pending-info / confirmation resolution semantics used by
``RAGFirstResponseGenerator`` and ``IVRCallSession``. Factual evidence still
comes from the guide corpus — this module only decides *what* to do with
short affirmations, cancellations, and follow-ups.
"""
from __future__ import annotations

import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple


# Dialogue states (minimal set mapped onto existing IVR behaviour)
IDLE = "IDLE"
PROCESSING_QUERY = "PROCESSING_QUERY"
ANSWERING = "ANSWERING"
AWAITING_INFO_CONTINUE = "AWAITING_INFO_CONTINUE"
AWAITING_CLARIFICATION = "AWAITING_CLARIFICATION"
INTERRUPTED = "INTERRUPTED"
COMPLETED = "COMPLETED"
CANCELLED = "CANCELLED"

AFFIRM_TOKENS = frozenset(
    {
        "yes",
        "yeah",
        "yup",
        "yep",
        "sure",
        "ok",
        "okay",
        "continue",
        "proceed",
        "please",
        "goahead",
        "gostahead",
        "yesplease",
        "yescontinue",
        "okaycontinue",
        "okcontinue",
        "surecontinue",
        "pleasecontinue",
        "pleaseproceed",
        "yesproceed",
        "haan",
        "haanj",
        "ha",
        "ji",
    }
)
NEGATE_TOKENS = frozenset(
    {
        "no",
        "nope",
        "nah",
        "cancel",
        "stop",
        "dont",
        "don't",
        "no thanks",
        "nothanks",
        "nahi",
        "na",
    }
)

_OFFER_CONTINUE_RE = re.compile(
    r"(would you like(?:\s+me)?\s+to\s+(?:continue|proceed|explain|share|tell)|"
    r"shall i (?:continue|proceed|explain|share)|"
    r"want me to (?:continue|proceed|explain)|"
    r"do you want (?:me to )?(?:continue|hear more|know more)|"
    r"should i (?:continue|proceed|explain))",
    re.I,
)
_TOPIC_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    # Whisper: Subhadras / Subhadraya / Subhadrai / Suvadra … + Hindi / Odia
    ("Subhadra Scheme", re.compile(r"subhadr[a-z]{0,4}|suvadr[a-z]{0,3}|suvadha|सुभद्रा|ସୁଭଦ୍ରା", re.I)),
    ("Legal Documents", re.compile(r"legal document|affidavit|notar|लीगल|शपथ\s*पत्र|ଲିଗାଲ", re.I)),
    # Allow bare "caste" / "income" / "residence" in compounds: "caste and income certificate"
    (
        "Caste Certificate",
        re.compile(
            r"\bcaste(?:\s+certificate)?\b|"
            r"\bschedule[d]?\s+caste\b|"
            r"\bschedule[d]?\s+tribe\b|"
            r"\b(?:s\s*c|s\s*t|o\s*b\s*c|s\s*e\s*b\s*c|s\s*c\s*b\s*c)\s*certificate\b|"
            r"\b(?:sc|st|obc|sebc|scbc)\b|"
            r"जाति(?:\s*प्रमाण)?|कास्ट\s*सर्टिफिकेट|ଜାତି(?:\s*ପ୍ରମାଣ)?",
            re.I,
        ),
    ),
    ("Income Certificate", re.compile(r"\bincome(?:\s+certificate)?\b|आय(?:\s*प्रमाण)?|इनकम(?:\s+टैक्स)?(?:\s*सर्टिफिकेट)?|(?<!\S)आए[।.,!?]?(?!\S)|ଆୟ\s*ପ୍ରମାଣ|ଇନକମ", re.I)),
    ("Aadhaar Card", re.compile(r"aadhaar|aadhar|आधार|ଆଧାର", re.I)),
    ("PAN Card", re.compile(r"\bpan\b(?!\s*[-–]?\s*aadhaar)|पैन\s*कार्ड|पेन\s*कार्ड|ପ୍ୟାନ|ପାନ", re.I)),
    ("Bonafide Certificate", re.compile(r"bonafide|bona\s*fide|बोनाफाइड|ବୋନାଫାଇଡ", re.I)),
    ("Residence Certificate", re.compile(r"\bresidence(?:\s+certificate)?\b|\bdomicile\b|निवास\s*प्रमाण|रेसिडेंस|ବସତି|ରେସିଡେନ୍ସ", re.I)),
    ("Voter ID", re.compile(r"voter(?:\s+id)?|epic|वोटर|मतदाता|ଭୋଟର", re.I)),
    (
        "Madhu Babu Pension",
        re.compile(
            r"\bmadhu\s+babu\b|\bmbpy\b|\bssepd\b|"
            r"\b(?:pension)\s+(?:application|status|yojana|scheme)?\b|"
            r"\b(?:old\s+age|widow|disability)\s+pension\b",
            re.I,
        ),
    ),
]


@dataclass
class PendingInfoOffer:
    action_id: str
    call_uuid: str
    turn_id: int
    original_request: str
    topic: str
    offered_aspect: str  # more|eligibility|documents|application_steps
    status: str = "pending"  # pending|confirmed|cancelled|expired
    created_at: float = field(default_factory=time.time)
    expires_at: float = 0.0
    confirmation_required: bool = True

    def __post_init__(self) -> None:
        if not self.expires_at:
            self.expires_at = self.created_at + 120.0

    def is_active(self, now: Optional[float] = None) -> bool:
        now = time.time() if now is None else now
        return self.status == "pending" and now <= self.expires_at

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> Optional["PendingInfoOffer"]:
        if not data:
            return None
        try:
            return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
        except TypeError:
            return None


def normalize_confirm_token(text: str) -> str:
    """Strip to letters-only lowercase for short confirmation matching."""
    return re.sub(r"[^a-z]", "", (text or "").strip().lower())


def is_affirmative(text: str) -> bool:
    tok = normalize_confirm_token(text)
    if tok in AFFIRM_TOKENS:
        return True
    # Allow short phrases like "yes please continue"
    words = re.findall(r"[a-z]+", (text or "").lower())
    if not words or len(words) > 5:
        return False
    return words[0] in {"yes", "yeah", "yup", "yep", "ok", "okay", "sure", "continue", "proceed"} and not any(
        w in {"no", "not", "dont", "cancel", "stop"} for w in words
    )


def is_negative(text: str) -> bool:
    tok = normalize_confirm_token(text)
    if tok in NEGATE_TOKENS:
        return True
    words = re.findall(r"[a-z]+", (text or "").lower())
    if not words or len(words) > 5:
        return False
    return words[0] in {"no", "nope", "nah", "cancel", "stop"} or (
        "cancel" in words or ("dont" in words and "continue" in words)
    )


def detect_topics(text: str) -> List[str]:
    found: List[str] = []
    for name, pat in _TOPIC_PATTERNS:
        if pat.search(text or ""):
            found.append(name)
    return found


def infer_offered_aspect(assistant_text: str) -> str:
    low = (assistant_text or "").lower()
    if "document" in low or "checklist" in low:
        return "documents"
    if "eligib" in low or "who may apply" in low:
        return "eligibility"
    if "apply" in low or "step" in low or "procedure" in low or "process" in low:
        return "application_steps"
    return "more"


def reply_offers_continue(assistant_text: str) -> bool:
    return bool(_OFFER_CONTINUE_RE.search(assistant_text or ""))


def build_pending_from_reply(
    *,
    call_uuid: str,
    turn_id: int,
    user_request: str,
    assistant_text: str,
    active_topic: Optional[str] = None,
) -> Optional[PendingInfoOffer]:
    if not reply_offers_continue(assistant_text):
        return None
    topics = detect_topics(user_request) or detect_topics(assistant_text)
    topic = active_topic or (topics[0] if topics else "the service you asked about")
    return PendingInfoOffer(
        action_id=str(uuid.uuid4()),
        call_uuid=call_uuid or "unknown",
        turn_id=turn_id,
        original_request=(user_request or "").strip(),
        topic=topic,
        offered_aspect=infer_offered_aspect(assistant_text),
        status="pending",
    )


def resume_query_for_pending(pending: PendingInfoOffer) -> str:
    aspect = pending.offered_aspect
    topic = pending.topic
    base = pending.original_request or topic
    if aspect == "documents":
        return f"What documents are required for {topic}?"
    if aspect == "eligibility":
        return f"What is the eligibility for {topic}?"
    if aspect == "application_steps":
        return f"What are the typical application steps for {topic}?"
    # Generic continue: prefer original request + ask for steps/details
    if base and len(base.split()) >= 3 and not is_affirmative(base):
        return f"{base} Please explain the next details."
    return f"Please explain more about {topic}, including eligibility, documents, and application steps."


def answer_service_comparison(user_text: str) -> Optional[str]:
    """If the caller asks whether two helpline services are the same, answer directly."""
    q = (user_text or "").strip()
    if not q:
        return None
    lower = q.lower()
    same_ask = bool(
        re.search(
            r"\b(?:are|is)\b.{0,40}\b(?:the\s+)?same\b|"
            r"\bsame\s+(?:thing|card|document|service)\b|"
            r"\bdifferent\b|"
            r"\bdifference\b|"
            r"\bvs\.?\b|"
            r"\bversus\b",
            lower,
        )
    )
    if not same_ask:
        return None
    topics = detect_topics(q)
    if len(topics) < 2:
        return None
    a, b = topics[0], topics[1]
    pair = {a, b}
    if pair == {"Aadhaar Card", "PAN Card"}:
        return (
            "No — Aadhaar and PAN are different. Aadhaar is your unique identity number from U I D A I, "
            "while PAN is your permanent account number for tax. You may need both, but they are not the same card."
        )
    if pair == {"Residence Certificate", "Bonafide Certificate"}:
        return (
            "Residence certificate and bonafide certificate are different. "
            "A residence certificate is issued by the revenue or Tahasil authority to confirm you live in a place. "
            "A bonafide certificate is issued by your school, college, or workplace to confirm you belong there. "
            "Which one do you need — residence, or bonafide?"
        )
    return (
        f"No — {a} and {b} are different services. "
        f"Which one would you like help with — {a}, or {b}?"
    )


def is_service_overview_question(user_text: str) -> bool:
    """True for 'what schemes/services are available?' style asks — never sticky-bind."""
    q = " ".join((user_text or "").lower().split())
    # "scheme 's" / "scheme's" / curly apostrophes → schemes
    q = re.sub(r"[\u2019']", "'", q)
    q = re.sub(r"\bscheme\s*'?\s*s\b", "schemes", q)
    q = q.replace("'s", "s").replace("'", "")
    if not q:
        return False
    # Caller sometimes echoes the bot line: "how can I help you?"
    if re.search(r"\bhow can i help you\b", q):
        return True
    return bool(
        re.search(
            r"\b(?:what|which|list(?:\s+of)?)\s+"
            r"(?:(?:are|is)\s+(?:the\s+)?)?"
            r"(?:the\s+)?"
            r"(?:schemes?|services?|yojanas?)\b"
            r"|"
            r"\b(?:schemes?|services?)\s+(?:are\s+)?available\b"
            r"|"
            r"\bwhat\s+(?:can\s+you\s+(?:do|help)|services?\s+do\s+you|"
            r"information\s+do\s+you\s+have)\b"
            r"|"
            r"\bhow can you help(?:\s+me)?\b"
            r"|"
            r"\b(?:kaun\s+kaun\s+se\s+services|kya\s+services|aap\s+kya\s+help)\b",
            q,
        )
    )


def expand_short_followup(user_text: str, active_topic: Optional[str], last_user_query: Optional[str]) -> Optional[str]:
    """If the caller asks a short follow-up, bind it to the active topic."""
    q = (user_text or "").strip()
    if not q:
        return None
    lower = q.lower()
    words = lower.split()
    # Overview / capabilities asks must not become "schemes regarding Aadhaar".
    if is_service_overview_question(q):
        return None
    # Explicit pension/MBPY wording is its own topic — never rewrite onto voter/Aadhaar/etc.
    if re.search(r"\b(?:pension|madhu\s+babu|mbpy|ssepd)\b", lower):
        return None
    # After "where should I visit for application?" the caller names a service → where to apply.
    _prior_visit = bool(
        last_user_query
        and re.search(
            r"\bwhere\b.+\b(?:visit|apply|application|go|submit)\b|"
            r"\b(?:visit|go to)\b.+\b(?:centre|center|office|kendra|apply|application)\b|"
            r"\bwhere (?:should|do|can) i (?:visit|go|apply)\b|"
            r"\bwhich service are you applying for\b",
            (last_user_query or "").lower(),
        )
    )
    if _prior_visit:
        _svc = detect_topics(q)
        if _svc:
            return f"Where do I apply for {_svc[0]}?"
        if re.search(r"\b(?:i am |i'm |im )?apply(?:ing)?\s+for\b", lower):
            # "I am applying for Income Certificate" even if topic detect missed
            _rest = re.sub(r"^.*?\bapply(?:ing)?\s+for\s+", "", lower).strip(" ?.!")
            _svc2 = detect_topics(_rest) or detect_topics(q)
            if _svc2:
                return f"Where do I apply for {_svc2[0]}?"
    # Deictic / amount follow-ups are often longer: "how much benefit will I get from this scheme"
    deictic = bool(
        re.search(
            r"\b(?:this|that|the)\s+(?:scheme|yojana|benefit|one)\b|"
            r"\bin (?:this|that)\b|"
            r"\bhow\s+(?:can|do|to)\s+i\s+apply\s+for\s+(?:the|this|that)\b|"
            r"\bwho\s+(?:may|can)\s+apply\s+(?:in|for)\s+(?:this|that|the)\b|"
            r"\bhow\s+much\b.*\b(?:benefit|money|amount|rupees?|scheme|yojana)\b|"
            r"(?:इसके|इसमें|इसका|इसकी|इस\s+योजना\s+के|इस\s+योजना\s+में|इस\s+योजना\s+का|इस\s+योजना\s+की|इसके\s+लिए|इसमें\s+कौन|इसमें\s+कैसे)",
            lower,
        )
    )
    # "what are the scheme's available" contains "the scheme" but is overview, not deictic.
    if deictic and is_service_overview_question(q):
        return None
    if len(words) > (14 if deictic else 8):
        return None
    # Query already names a service and is not a bare "this/that" follow-up — do not
    # sticky-rewrite onto the previous topic ("legal documents" ≠ Subhadra checklist).
    mentioned = detect_topics(q)
    if mentioned and not deictic:
        return None
    follow_markers = (
        "document",
        "documents",
        "checklist",
        "eligibility",
        "eligible",
        "apply",
        "application",
        "process",
        "procedure",
        "steps",
        "continue",
        "more",
        "tell me more",
        "what about",
        "and for",
        "how much",
        "benefit",
        "this scheme",
        "that scheme",
        "the scheme",
        "what do you mean",
        "centre",
        "center",
        "kendra",
        "who may",
        "who can",
        "mobile",
        "phone number",
        "changing",
        "change",
        "update",
        "shifted",
        "shift",
        "moved",
        "rejected",
        "rejection",
        "admission",
        "already applied",
        "collect",
        "behalf",
        "status",
        "hard copy",
        "refund",
        "job",
        "use it",
        "बेनिफिट",
        "बेनिफिट्स",
        "लाभ",
        "फायदे",
        "फायदा",
        "आवेदन",
        "अप्लाई",
        "पात्र",
        "पात्रता",
        "दस्तावेज़",
        "दस्तावेज",
        "डॉक्यूमेंट",
        "शुल्क",
        "फीस",
        "प्रक्रिया",
        "फॉर्म",
    )
    # Standalone shift/move statements still need topic binding even without markers above.
    shift_ask = bool(re.search(r"\b(?:shifted|moved|shifting|moving)\b", lower))
    mobile_change = bool(
        re.search(r"\b(?:mobile|phone)\b", lower)
        and re.search(r"\b(?:chang|updat|need|only)\b", lower)
    )
    if not any(m in lower for m in follow_markers) and not shift_ask and not mobile_change:
        return None
    topic = mentioned[0] if mentioned else active_topic
    if not topic and last_user_query:
        topics = detect_topics(last_user_query)
        topic = topics[0] if topics else None
    if not topic:
        return None
    # Explicit "and for X" switches topic
    and_for = re.search(r"(?:and|what about)\s+(?:for\s+)?(.+)$", q, re.I)
    if and_for:
        maybe = detect_topics(and_for.group(1))
        if maybe:
            topic = maybe[0]
    # "And the other one?" / "the other one" — resolved via compound_topics by caller
    if re.search(r"(?i)^(?:and\s+)?(?:the\s+)?other\s+one\??$", q):
        return None
    topic_l = str(topic).lower()
    if mobile_change and "aadhaar" in topic_l:
        return "How can I change the mobile number linked to Aadhaar?"
    if shift_ask and "aadhaar" in topic_l:
        return "I shifted city — do I need to update Aadhaar address?"
    if shift_ask and "voter" in topic_l:
        return "How can I update my voter ID address after shifting?"
    if re.search(r"\b(?:reject(?:ed|ion)?|gets?\s+rejected)\b", lower):
        if "refund" in lower:
            return f"Is there any refund if my {topic} application is rejected?"
        return f"What should I do if my {topic} application is rejected?"
    if re.search(r"\bcollect\b", lower) and re.search(r"\b(?:behalf|someone|other|proxy)\b", lower):
        return f"Can someone else collect the {topic} on my behalf?"
    if re.search(r"\b(?:check|track)\b", lower) and "status" in lower:
        return f"How can I check my {topic} application status?"
    if re.search(r"\b(?:hard\s+copy|physical\s+copy)\b", lower):
        return f"Will I receive a hard copy of a {topic}?"
    if re.search(r"\b(?:job\s+application|use it for a job)\b", lower) or (
        "job" in lower and "use" in lower
    ):
        return f"Can I use a {topic} for a job application?"
    if re.search(r"\balready\s+applied\b", lower):
        return "I have already applied for my certificate — what next?"
    if "admission" in lower and re.search(r"\b(?:required|need|for)\b", lower):
        return "It is required for admission — which certificate do I need?"
    # Eligibility before generic apply ("who may apply in this" ≠ how-to-apply)
    if re.search(r"\bwho\s+(?:may|can)\s+(?:apply|get)\b", lower) or "eligib" in lower:
        return f"Who can apply for {topic}?"
    if re.search(r"\b(?:insufficient|missing|incorrect|wrong|incomplete)\b", lower) and re.search(
        r"\bdocuments?\b", lower
    ):
        return f"What happens if supporting documents are insufficient for {topic}?"
    if ("document" in lower or "checklist" in lower) and not re.search(
        r"\b(?:insufficient|missing|incorrect|wrong|incomplete|reject)\b", lower
    ):
        return f"What documents are required for {topic}?"
    if re.search(r"\bhow\s+much\b", lower) and re.search(
        r"\b(?:benefit|money|amount|rupees?|payment|instalment|scheme|yojana)\b", lower
    ):
        return f"How much benefit is given in {topic}?"
    if re.search(r"\b(?:what do you mean by|which|where is)\s+(?:the\s+)?(?:centr(?:e|er)|kendra)\b", lower):
        return f"Where do I apply for {topic}?"
    # "where I can apply" / "where should I visit for application" is location — not how-to-apply
    if re.search(r"\bwhere\b", lower) and re.search(
        r"\b(?:apply|get|submit|go|visit|application)\b", lower
    ):
        return f"Where do I apply for {topic}?"
    if re.search(
        r"\b(?:visit|go to)\b.{0,24}\b(?:centre|center|office|kendra|apply|application)\b",
        lower,
    ):
        return f"Where do I apply for {topic}?"
    if re.search(r"\bkahan\b", lower):
        return f"Where do I apply for {topic}?"
    if any(w in lower for w in ("apply", "application", "process", "procedure", "steps")):
        return f"How can I apply for {topic}?"
    if "continue" in lower or "more" in lower:
        return f"Tell me more about {topic}."
    if deictic:
        return f"{q} regarding {topic}"
    return f"{q} regarding {topic}"


def dialogue_context_from_state(state: Any) -> Dict[str, Any]:
    """Serialize dialogue fields from ConversationState into intelligence_context."""
    pending = getattr(state, "pending_info", None)
    pending_dict = pending.to_dict() if isinstance(pending, PendingInfoOffer) else (pending if isinstance(pending, dict) else None)
    pending_clar = getattr(state, "pending_clarification", None)
    if hasattr(pending_clar, "to_dict"):
        pending_clar = pending_clar.to_dict()
    return {
        "dialogue_state": getattr(state, "dialogue_state", IDLE),
        "turn_id": int(getattr(state, "turn_id", 0) or 0),
        "reply_seq": int(getattr(state, "reply_seq", 0) or 0),
        "active_topic": getattr(state, "active_topic", None),
        "last_user_query": getattr(state, "last_user_query", None),
        "compound_topics": dict(getattr(state, "compound_topics", {}) or {}),
        "pending_info": pending_dict,
        "pending_clarification": pending_clar if isinstance(pending_clar, dict) else None,
        "original_transcript": getattr(state, "original_transcript", None),
        "interrupted": getattr(state, "dialogue_state", "") == INTERRUPTED,
    }


_VAGUE_NO_TOPIC_RE = re.compile(
    r"^\s*(?:how much|what(?: is|'s)? the fee|fees?|documents?|what documents|"
    r"how long|timeline|who can apply|eligibility|how to apply)\s*\??\s*$",
    re.IGNORECASE,
)


def is_vague_without_topic(user_text: str, active_topic: Optional[str]) -> bool:
    """Return True when the caller asks a bare aspect question with no active service topic."""
    if active_topic:
        return False
    return bool(_VAGUE_NO_TOPIC_RE.match((user_text or "").strip()))
