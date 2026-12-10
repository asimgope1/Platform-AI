"""Spoken-answer extraction from retrieved guide chunks.

When no LLM is available (or it is too slow for a phone call) the reply must still be *the sentence
that answers the question*, not the first line of whichever chunk ranked first. This module:

1. splits retrieved chunks into bullets / sentences (keeping their section + sub-label context),
2. scores every candidate by sentence-level semantic similarity (E5 ``query:``/``passage:``) blended with
   IDF-weighted keyword coverage and light question-intent cues (amount, time, number, steps, ...),
3. **abstains** when nothing genuinely answers the question, so the caller is told so instead of
   hearing an unrelated paragraph,
4. returns one or two clean, TTS-friendly sentences.

Nothing here is specific to a tenant or document.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, List, Optional, Sequence, Tuple

from services.knowledge.text_utils import (
    clean_for_speech,
    content_tokens,
    split_sentences,
    stem,
    strip_bullet,
)

logger = logging.getLogger(__name__)

EmbedFn = Callable[[List[str]], Awaitable[List[List[float]]]]

# Generic verbs a caller uses where the guide uses a synonym ("give" vs "pays"). They never decide whether
# the guide covers a topic, so they are left out of the "unmatched words" check (still used for coverage).
_LIGHT_WORDS = frozenset(
    stem(w)
    for w in (
        "give", "get", "make", "take", "need", "want", "apply", "tell", "know", "work", "use", "go", "come",
        "help", "start", "find", "receive", "obtain", "happen", "mean",
        "money", "amount", "rate", "cost", "fee", "price", "pay",  # amount-intent synonyms (guide says "rupees")
    )
)
_NUM_RE = re.compile(r"\d")
_PHONE_RE = re.compile(r"\b\d[\d\- ]{6,}\d\b")
_TIME_RE = re.compile(
    r"\b(\d+\s*(?:hours?|days?|weeks?|months?|years?)|within \d+|before sowing|after harvest|season|morning|evening|"
    r"jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\b",
    re.IGNORECASE,
)
_AMOUNT_RE = re.compile(r"(rupees|\u25a0|\u20b9|%|per year|per acre|per month|\bRs\b)", re.IGNORECASE)

# Scoring knobs (module-level so they can be tuned offline from cached embeddings).
_PASSAGE_VEC_CACHE: dict[str, list[float]] = {}
_SEM_WINDOW = 0.16   # similarity gap (below the best candidate) at which a sentence is considered irrelevant
_W_SEM = 0.75         # weight of relative sentence-level semantic similarity
_W_COV = 0.25         # weight of IDF-weighted keyword coverage
_HEAD_CREDIT = 0.3   # credit for a query word found only in the section/sub-label heading, not in the sentence
_STEPS_BOOST = 0.20  # "how do I ..." -> prefer the guide's steps lists
_AMOUNT_BOOST = 0.20 # "how much / rate / subsidy" -> prefer sentences that actually state a figure
_TIME_BOOST = 0.16   # "when ..." -> prefer sentences that actually state a month / time window
_AUDIENCE_PENALTY = 0.22  # "who this applies to" / intro sentences echo the question's words but rarely answer it
_BROAD_AUDIENCE_BOOST = 0.10  # ...except for broad one-word topics ("tell me about crops"), where they summarise the section
_CHECKLIST_PENALTY = 0.08
_CONSEQUENCE_BOOST = 0.14  # "what happens if ..." -> prefer sentences stating a restriction / negation

_INTENT_CUES = {
    "amount": ("how much", "amount", "money", "rate", "price", "cost", "fee", "subsidy", "pay", "pays", "percent"),
    "time": ("when", "how long", "deadline", "last date", "time", "which month", "season"),
    "number": ("number", "phone", "helpline", "toll free", "contact", "call centre", "call center"),
    "steps": ("how do i", "how to", "how can i", "steps", "procedure", "process", "apply", "claim", "register"),
    "documents": ("document", "documents", "carry", "bring", "required", "checklist", "need to apply"),
    "why": ("why", "reason"),
    "eligibility": ("who ", "eligible", "eligibility", "can i get", "am i", "available", "qualify", "entitled", "who can"),
    "consequence": ("what happens", "what if", "if i miss", "if i report", "if i am late", "too late", "after the deadline", "penalty", "rejected"),
    "protection": ("control", "pest", "disease", "insect", "fungus", "blight", "spray", "neem", "ipm", "weed"),
}
# Extra push against audience/overview lines that carry no figure of the asked kind: they echo the
# question's words (high sem + coverage) but cannot answer "how much / when / number" questions.
_AUDIENCE_FIGURE_PENALTY = 0.30
_LIST_LEAD_BOOST = 0.20  # "For subsidy: ..." lead names the caller's topic; "For CHC hiring: ..." does not
_NEGATION_RE = re.compile(
    r"\b(not|never|no|cannot|can't|won't|don't|do not|ineligible|rejected|lose|lost|invalid|fails?|failure|void|denied)\b",
    re.IGNORECASE,
)
_AUDIENCE_SUB_RE = re.compile(r"who this applies|applies to|who should|why this matters|^overview$", re.IGNORECASE)
_HEADING_STUB_RE = re.compile(
    r"(?i)^("
    r"\d+\.\s+[^.]{0,80}"
    r"|eligibility\s*/\s*who may apply"
    r"|who may apply"
    r"|important notes?"
    r"|typical (?:application |field |sale )?steps?"
    r"|documents? (?:required|needed)?"
    r"|overview"
    r"|cover\s*/.+"
    r"|end of guide"
    r"|service directory"
    r")\.?$"
)
_SUBLABEL_LINE_RE = re.compile(
    r"(?i)^(who this applies to|important notes?|typical (?:application |field |sale )?steps?|"
    r"eligibility\s*/\s*who may apply|documents? (?:required|needed)?)\s*$"
)
_STEP_ACTION_RE = re.compile(
    r"(?i)\b(register|submit|visit|apply|fill|upload|download|login|complete the application|"
    r"carry originals|keep the mobile)\b"
)
_AUDIENCE_LEAD_RE = re.compile(r"(?i)^any (farmer|citizen|person|applicant|woman|resident)\b")


_JUNK_SPOKEN_RE = re.compile(
    r"(?i)("
    r"service\s+category\s*:"
    r"|language\s*:\s*en\b"
    r"|call conversation episode"
    r"|dialogue consultation flow"
    r"|website\s*:\s*https?://"
    r"|https?://janasevaodisha\.com"
    r"|the website describes"
    r"|the services page advertises"
    r"|key inquiries\s*:"
    r"|i don't have a verified answer"
    r"|recommend visiting the official website"
    r")"
)


def _is_heading_stub(text: str, section: str = "", sublabel: str = "") -> bool:
    """Drop section titles / band labels / episode junk that are not speakable answers."""
    t = (text or "").strip().rstrip(".")
    if not t:
        return True
    if _JUNK_SPOKEN_RE.search(t):
        return True
    if _HEADING_STUB_RE.match(t) or _SUBLABEL_LINE_RE.match(t):
        return True
    if len(t) < 28 and not (_NUM_RE.search(t) or _PHONE_RE.search(t) or _AMOUNT_RE.search(t)):
        return True
    tl = t.lower()
    if section and tl == section.strip().rstrip(".").lower():
        return True
    if sublabel and tl == sublabel.strip().rstrip(".").lower():
        return True
    # Numbered service titles / bare service names without a real clause
    if re.match(r"^\d+\.\s+\S+", t) and len(t.split()) <= 10:
        return True
    if re.match(
        r"(?i)^(subhadra|caste|income|residence|bonafide|aadhaar|pan|voter)(\s+(scheme|certificate|card|id))?$",
        t,
    ):
        return True
    return False


@dataclass
class Candidate:
    text: str  # raw sentence/bullet text
    section: str
    sublabel: str
    chunk_rank: int
    chunk_score: float
    item_idx: int  # position of the bullet/paragraph inside its chunk
    sent_idx: int  # position of the sentence inside its bullet/paragraph
    is_bullet: bool
    kind: str
    coverage: float = 0.0
    sem: Optional[float] = None
    score: float = 0.0
    chunk_pos: int = 0


@dataclass
class ExtractedAnswer:
    text: str
    confidence: float
    section: str
    sublabel: str
    coverage: float
    semantic: Optional[float]
    reason: str = "answered"
    sections_considered: List[str] = field(default_factory=list)


def _chunk_meta(chunk: Any) -> dict:
    raw = getattr(chunk, "meta_json", None)
    if isinstance(raw, dict):
        return raw
    if raw:
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}
    return {}


def is_structured_chunk(chunk: Any) -> bool:
    """True for guide chunks that carry heading / section metadata.

    Accepts both the structure-aware chunker (`sublabel` / `chunk_kind` / `section_no`)
    and Jana Seva PDF metas (`section_title` + `chunk_type`) so extractive answers
    do not abstain after successful 768-d retrieval.
    """
    m = _chunk_meta(chunk)
    if m.get("sublabel") is not None or m.get("chunk_kind") or m.get("section_no"):
        return True
    chunk_type = str(m.get("chunk_type") or "").strip().lower()
    if chunk_type in ("navigation", "nav"):
        return False
    # PDF / directory guide: section_title alone, or section + chunk_type
    if m.get("section_title") or (m.get("section") and chunk_type):
        return True
    return False


def _split_chunk(chunk: Any) -> Tuple[str, str, List[Tuple[str, str, bool]]]:
    """Return ``(section, default_sublabel, [(item_text, sublabel, is_bullet), ...])``."""
    meta = _chunk_meta(chunk)
    section = str(meta.get("section_title") or meta.get("section") or "").strip()
    sublabel = str(meta.get("sublabel") or "").strip()
    # PDF titles often encode sublabel after an em/en dash: "4. Caste Certificate — Eligibility"
    if not sublabel and " — " in section:
        section, _, sublabel = section.partition(" — ")
        section, sublabel = section.strip(), sublabel.strip()
    elif not sublabel and " - " in section and re.search(r"\b\d+\.\s", section):
        section, _, sublabel = section.partition(" - ")
        section, sublabel = section.strip(), sublabel.strip()
    lines = [ln.rstrip() for ln in (getattr(chunk, "content", "") or "").splitlines() if ln.strip()]
    if lines and not lines[0].lstrip().startswith("-") and section and lines[0].startswith(section):
        lines = lines[1:]  # first line is the injected "Section — Sub-label" heading
    items: List[Tuple[str, str, bool]] = []
    current_sub = sublabel
    for ln in lines:
        raw = ln.lstrip()
        if _SUBLABEL_LINE_RE.match(raw.strip()):
            current_sub = raw.strip()
            continue
        # PDF extractors often emit DEL (0x7f) or bullet glyphs instead of "- "
        if raw.startswith("- "):
            items.append((strip_bullet(ln), current_sub, True))
        elif raw[:1] in ("\u2022", "\u25cf", "\u00b7", "\x7f") and len(raw) > 2:
            items.append((raw[1:].strip(), current_sub, True))
        else:
            items.append((ln.strip(), current_sub, False))
    return section, sublabel, items


def _build_candidates(scored_chunks: Sequence[Tuple[Any, float]], max_chunks: int) -> List[Candidate]:
    out: List[Candidate] = []
    for rank, (chunk, score) in enumerate(list(scored_chunks)[:max_chunks]):
        meta = _chunk_meta(chunk)
        kind = str(meta.get("chunk_kind") or meta.get("chunk_type") or "content").strip().lower()
        if kind in ("navigation", "nav"):
            continue
        section, default_sub, items = _split_chunk(chunk)
        for item_idx, (text, item_sub, is_bullet) in enumerate(items):
            sublabel = item_sub or default_sub
            # " | " separates cells of a table row that could not be split into columns: treat each as its own fact
            sentences = [s for part in re.split(r"\s+\|\s+", text) for s in (split_sentences(part) or [part])]
            for s_idx, sent in enumerate(sentences):
                cleaned = sent.strip()
                if len(cleaned) < 12 or _is_heading_stub(cleaned, section, sublabel):
                    continue
                out.append(
                    Candidate(
                        text=cleaned,
                        section=section,
                        sublabel=sublabel,
                        chunk_rank=rank,
                        chunk_score=float(score),
                        item_idx=item_idx,
                        sent_idx=s_idx,
                        is_bullet=is_bullet,
                        kind=kind or "content",
                        chunk_pos=rank,
                    )
                )
    return out


def _query_intents(query: str) -> set[str]:
    q = (query or "").lower()
    # Single-word cues are matched stem-aware so plural/variant forms hit: "subsidy" must fire on
    # "What subsidies for the tractors?" (plain substring misses the -ies plural, which cost an amount
    # question its figure boost on a live call). Multi-word cues stay substring-only.
    stemmed = set(content_tokens(q))

    def _hit(cue: str) -> bool:
        if cue in q:
            return True
        return " " not in cue and stem(cue) in stemmed

    return {name for name, cues in _INTENT_CUES.items() if any(_hit(c) for c in cues)}


def _intent_boost(cand: Candidate, intents: set[str], heavy: Sequence[str] | None = None) -> float:
    t, boost = cand.text, 0.0
    sub = cand.sublabel.lower()
    if "amount" in intents and _AMOUNT_RE.search(t):
        boost += _AMOUNT_BOOST
    if "time" in intents and _TIME_RE.search(t):
        boost += _TIME_BOOST  # "when does season X start" -> prefer sentences that actually state a month
    if "number" in intents and _PHONE_RE.search(t):
        boost += 0.14
    if "steps" in intents:
        if "step" in sub or "apply" in sub or "application" in sub or _STEP_ACTION_RE.search(t):
            boost += _STEPS_BOOST  # "how do I ..." prefers actionable steps over audience blurbs
        if _AUDIENCE_LEAD_RE.search(t) or _AUDIENCE_SUB_RE.search(sub):
            boost -= _AUDIENCE_PENALTY
    if "documents" in intents and ("document" in sub or "checklist" in sub or "carry" in t.lower() or "aadhaar" in t.lower()):
        boost += 0.08
    if cand.is_bullet and "documents" in intents and heavy:
        # "For subsidy: quotation..." — the lead names the bullet's own topic. When it matches the
        # caller's heavy topic tokens, this is the checklist entry meant; otherwise the bullet is
        # from a sibling subtopic (e.g. "For CHC hiring: ..." next to "For subsidy: ...").
        # Documents-intent only: a step-phrase lead ("Prepare land ... before sowing:") can carry a
        # generic action word (e.g. "sow") far from the question's actual ask, so it must not vote.
        lead = cand.text.split(":", 1)[0] if ":" in cand.text else ""
        if 0 < len(lead) <= 40 and set(content_tokens(lead)) & set(heavy):
            boost += _LIST_LEAD_BOOST
    if "consequence" in intents:
        if _NEGATION_RE.search(t):
            boost += _CONSEQUENCE_BOOST
        if "note" in sub or "mistake" in sub:
            boost += 0.04
    if "protection" in intents:
        head = f"{cand.section} {cand.sublabel}".lower()
        body = t.lower()
        mentions_protection = any(
            w in body or w in head
            for w in ("pest", "disease", "insect", "fungus", "blight", "neem", "bio-pesticide", "bio pesticide", "ipm", "spray", "weed")
        )
        if mentions_protection:
            boost += 0.22
        elif any(w in head for w in ("irrigat", "water management", "waterlogging")):
            # The irrigation chunk shares crop words ("paddy") with a pest
            # question but cannot answer it: it must lose to the pest passage.
            boost -= 0.20
    if "documents" not in intents and ("checklist" in sub or "input" in sub):
        boost -= _CHECKLIST_PENALTY  # a materials list rarely answers a question that is not about what to bring
    if cand.kind == "overview" or _AUDIENCE_SUB_RE.search(sub):
        if "eligibility" in intents:
            boost += 0.06
        elif "broad" in intents:
            boost += _BROAD_AUDIENCE_BOOST
        else:
            boost -= _AUDIENCE_PENALTY
            # ...but a figure-less audience line never answers a "how much / when / number" question:
            # the real sentence carrying 40-50% / a month / a phone number must win instead.
            if (
                ("amount" in intents and not _AMOUNT_RE.search(t))
                or ("time" in intents and not _TIME_RE.search(t))
                or ("number" in intents and not _PHONE_RE.search(t))
            ):
                boost -= _AUDIENCE_FIGURE_PENALTY
    return boost


def _fuzzy_map(q_tokens: Sequence[str], all_tokens: set[str]) -> dict[str, str]:
    """Map a query token to the closest guide token when STT mis-heard it ("kharief" -> "kharif").

    Exact matches win; otherwise a token of length >=5 with a close match (difflib ratio >= 0.82)
    is treated as present at discounted weight. Short tokens (<5) are never fuzzied - too ambiguous.
    """
    import difflib

    out: dict[str, str] = {}
    for tok in set(q_tokens):
        if tok in all_tokens or len(tok) < 5:
            continue
        best_ratio, best = 0.0, None
        for cand in all_tokens:
            if abs(len(cand) - len(tok)) > 2 or len(cand) < 4:
                continue
            r = difflib.SequenceMatcher(None, tok, cand).ratio()
            if r > best_ratio:
                best_ratio, best = r, cand
        if best is not None and best_ratio >= 0.82:
            out[tok] = best
    return out


def _idf_weights(q_tokens: Sequence[str], cand_token_sets: Sequence[set[str]], fuzzy: Optional[dict[str, str]] = None) -> dict[str, float]:
    n = max(1, len(cand_token_sets))
    fuzzy = fuzzy or {}
    weights: dict[str, float] = {}
    for tok in set(q_tokens):
        df = sum(1 for s in cand_token_sets if tok in s)
        if df == 0 and tok in fuzzy:
            df = sum(1 for s in cand_token_sets if fuzzy[tok] in s)
            weights[tok] = 0.0 if df == 0 else 0.85 * math.log(1.0 + n / df)
        else:
            weights[tok] = 0.0 if df == 0 else math.log(1.0 + n / df)
    return weights


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    return float(sum(x * y for x, y in zip(a, b)))


def score_candidates(
    query: str,
    candidates: List[Candidate],
    *,
    sem_scores: Optional[Sequence[float]] = None,
) -> Tuple[List[Candidate], float, float]:
    """Fill ``coverage``/``sem``/``score``. Returns ``(candidates, unmatched_ratio, noise_free_token_count)``.

    Query words that appear nowhere in the retrieved text (speech-to-text noise such as "icon", or
    off-topic words such as "Delhi") are excluded from coverage but reported via ``unmatched_ratio``.
    """
    q_tokens = content_tokens(query)
    uniq = list(dict.fromkeys(q_tokens))
    cand_tokens = [set(content_tokens(f"{c.text} {c.section} {c.sublabel}")) for c in candidates]
    fuzzy = _fuzzy_map(uniq, set().union(*cand_tokens) if cand_tokens else set())
    weights = _idf_weights(uniq, cand_tokens, fuzzy)
    present = [t for t in uniq if weights.get(t, 0.0) > 0.0]
    heavy = [t for t in uniq if t not in _LIGHT_WORDS] or uniq
    unmatched_ratio = sum(1 for t in heavy if weights.get(t, 0.0) == 0.0) / len(heavy) if heavy else 1.0
    total_w = sum(weights[t] for t in present) or 1.0
    intents = _query_intents(query)
    if len(uniq) <= 2 and not intents:
        # A bare topic ("tell me about crops") vs a specific entity ("rabi crop"):
        # only treat as broad when every heavy query token is generic across the
        # candidate pool (a specific entity that names the topic should not get the
        # audience-summary boost).
        n_cand = max(1, len(cand_tokens))
        heavy_for_broad = [t for t in uniq if t not in _LIGHT_WORDS] or uniq
        if all((sum(1 for s in cand_tokens if t in s) / n_cand) >= 0.35 for t in heavy_for_broad):
            intents.add("broad")

    max_sem = max((float(s) for s in sem_scores), default=0.0) if sem_scores is not None else 0.0
    for i, c in enumerate(candidates):
        body_tokens = set(content_tokens(c.text))
        head_tokens = set(content_tokens(f"{c.section} {c.sublabel}"))
        def _tok_credit(t: str) -> float:
            if t in body_tokens:
                return 1.0
            if t in head_tokens:
                return _HEAD_CREDIT
            ft = fuzzy.get(t)
            if ft and ft in body_tokens:
                return 0.85
            if ft and ft in head_tokens:
                return 0.85 * _HEAD_CREDIT
            return 0.0

        matched_w = sum(weights[t] * _tok_credit(t) for t in present)
        c.coverage = matched_w / total_w if present else 0.0
        c.sem = float(sem_scores[i]) if sem_scores is not None else None
        if c.sem is None:
            blend = c.coverage
        else:
            # E5 similarities sit in a narrow band, so judge each sentence *relative to the best one for this
            # question*: a sentence 0.05 below the leader is clearly worse even though both look "high".
            sem_rel = max(0.0, min(1.0, 1.0 - (max_sem - c.sem) / _SEM_WINDOW))
            blend = _W_SEM * sem_rel + _W_COV * c.coverage
        # prior from the chunk ranker: nudge, never override
        prior = 0.06 * max(0.0, 1.0 - c.chunk_rank / 6.0)
        c.score = blend + prior + _intent_boost(c, intents, heavy)
    return candidates, unmatched_ratio, float(len(present))


def _speak(text: str, max_chars: int) -> str:
    s = clean_for_speech(text)
    s = re.sub(r"^[\-\*\u2022]+\s*", "", s).strip()
    if s and s[0].islower():
        s = s[0].upper() + s[1:]
    if len(s) > max_chars:
        cut = s.rfind(" ", 0, max_chars)
        s = s[: cut if cut > 40 else max_chars].rstrip(" ,;:-") + "."
    if s and s[-1] not in ".!?":
        s += "."
    return s


def _assemble(best: Candidate, candidates: List[Candidate], intents: set[str], q_len: int, max_chars: int) -> str:
    """Best sentence, plus one natural follow-on when it helps a phone listener."""
    same_item = sorted(
        (c for c in candidates if (c.chunk_rank, c.item_idx) == (best.chunk_rank, best.item_idx)),
        key=lambda c: c.sent_idx,
    )
    parts = [best.text]

    # Very short answer, or a broad question ("tell me about crops"): add the next sentence of the same item.
    follow = next((c for c in same_item if c.sent_idx == best.sent_idx + 1), None)
    if follow and (len(best.text) < 70 or q_len <= 2) and len(best.text) + len(follow.text) + 1 <= max_chars:
        parts.append(follow.text)

    # Procedural questions: add the next bullet from the same list when it fits.
    if len(parts) == 1 and ("steps" in intents or "documents" in intents) and best.is_bullet:
        nxt = next(
            (c for c in candidates if c.chunk_rank == best.chunk_rank and c.item_idx == best.item_idx + 1 and c.sent_idx == 0),
            None,
        )
        # only when the next step is itself relevant (a neighbouring bullet about something else is noise)
        relevant = bool(nxt) and nxt.score >= best.score - 0.30 and nxt.coverage >= 0.5 * max(best.coverage, 1e-6)
        if nxt and relevant and len(best.text) + len(nxt.text) + 2 <= max_chars:
            parts.append(nxt.text)
    return " ".join(p.rstrip(".") + "." if not p.rstrip().endswith((".", "!", "?")) else p for p in parts)


async def extract_spoken_answer(
    query: str,
    scored_chunks: Sequence[Tuple[Any, float]],
    *,
    embed_query_fn: Optional[Callable[[str], Awaitable[List[float]]]] = None,
    embed_passages_fn: Optional[EmbedFn] = None,
    max_chunks: int = 6,
    max_chars: int = 320,
    min_confidence: Optional[float] = None,
    max_unmatched_ratio: Optional[float] = None,
    exclude_texts: Optional[Sequence[str]] = None,
) -> Optional[ExtractedAnswer]:
    """Return the most relevant 1-2 spoken sentences, or ``None`` to abstain.

    Abstention rules (tunable via env; defaults calibrated on E5-base against real farmer questions):
      * more than ``IVR_EXTRACT_MAX_UNMATCHED`` (default 0.4) of the caller's content words appear
        nowhere in the retrieved text -> the question is about something the guide does not cover;
      * best sentence similarity below ``IVR_EXTRACT_MIN_SEM`` (default 0.75) -> semantically unrelated;
      * best blended score below ``IVR_EXTRACT_MIN_SCORE`` (default 0.40).
    The unmatched-words gate carries the out-of-scope protection (words absent from the guide); the
    similarity gate was lowered 0.81 -> 0.75 after two in-scope questions abstained at 0.803/0.764 while
    structured-only OOS probing showed every OOS decline was already enforced by the unmatched gate.
    """
    min_conf = min_confidence if min_confidence is not None else float(os.getenv("IVR_EXTRACT_MIN_SCORE", "0.40"))
    min_sem = float(os.getenv("IVR_EXTRACT_MIN_SEM", "0.75"))
    max_unmatched = (
        max_unmatched_ratio if max_unmatched_ratio is not None else float(os.getenv("IVR_EXTRACT_MAX_UNMATCHED", "0.4"))
    )

    scored = list(scored_chunks)
    structured = [(c, s) for c, s in scored if is_structured_chunk(c)]
    if structured:
        # Guide-aware extraction: never answer from unstructured chunks (CRM complaint summaries,
        # stored conversation fragments). Live-call regression: "Can I get weather alerts on my
        # phone?" was answered from a complaint-ticket chunk.
        scored = structured
    else:
        # No structured candidates at all: nothing guide-like was retrieved. Matches the
        # response generator's guide gate (it only calls extraction when structured chunks exist).
        return None
    candidates = _build_candidates(scored, max_chunks)
    if exclude_texts:
        # Compound answers must not repeat an "who this applies to" /
        # overview sentence (e.g. an audience line answering both a Kharif
        # and a Summer question, or an amount line answering "who is
        # eligible?" after "how much?"). Factual bullets (season calendar,
        # steps, figures) may legitimately be shared by two sub-questions,
        # so only overview/audience candidates are excluded.
        def _norm(s: str) -> str:
            return re.sub(r"[^a-z0-9\s]", "", clean_for_speech(s or "").lower()).strip()

        _excluded = {_norm(t) for t in exclude_texts if _norm(t)}
        candidates = [
            c
            for c in candidates
            if not (
                _AUDIENCE_SUB_RE.search(c.sublabel)
                and _norm(c.text) in _excluded
            )
        ]
    if not candidates or not content_tokens(query):
        return None

    sem_scores: Optional[List[float]] = None
    if embed_query_fn is not None and embed_passages_fn is not None:
        try:
            q_vec = await embed_query_fn(query)
            # Cache sentence embeddings by text: the same guide sentences recur every turn, and
            # re-encoding ~40 passages on CPU was ~0.5s of every reply. Cache hits skip encode entirely.
            keys = [f"{c.section}. {c.text}" for c in candidates]
            missing = [k for k in keys if _PASSAGE_VEC_CACHE.get(k) is None]
            if missing:
                for k, v in zip(missing, await embed_passages_fn([f"passage: {k}" for k in missing])):
                    if len(_PASSAGE_VEC_CACHE) >= 3000:
                        _PASSAGE_VEC_CACHE.clear()
                    _PASSAGE_VEC_CACHE[k] = v
            p_vecs = [_PASSAGE_VEC_CACHE[k] for k in keys]
            sem_scores = [_cosine(q_vec, v) for v in p_vecs]
        except Exception as exc:  # noqa: BLE001
            logger.debug(f"[Extract] sentence embedding unavailable, lexical-only scoring: {exc}")

    candidates, unmatched_ratio, n_present = score_candidates(query, candidates, sem_scores=sem_scores)
    sections = list(dict.fromkeys(c.section for c in candidates))

    if n_present == 0 or unmatched_ratio > max_unmatched:
        return ExtractedAnswer("", 0.0, "", "", 0.0, None, reason="query_terms_not_in_guide", sections_considered=sections)

    best = max(candidates, key=lambda c: c.score)
    top_sem = max((c.sem for c in candidates if c.sem is not None), default=None)
    if top_sem is not None and top_sem < min_sem:
        # Nothing in the guide is even semantically close: an out-of-scope question (PAN card, cricket, ...).
        return ExtractedAnswer("", best.score, best.section, best.sublabel, best.coverage, top_sem,
                               reason="semantically_unrelated", sections_considered=sections)
    if best.score < min_conf:
        return ExtractedAnswer("", best.score, best.section, best.sublabel, best.coverage, best.sem,
                               reason="low_confidence", sections_considered=sections)

    intents = _query_intents(query)
    spoken = _speak(_assemble(best, candidates, intents, int(n_present), max_chars), max_chars)
    try:
        from services.knowledge.answer_grounding import to_voice_friendly

        spoken = to_voice_friendly(spoken, query=query, evidence_text=spoken)
    except Exception:  # noqa: BLE001
        pass
    return ExtractedAnswer(
        text=spoken,
        confidence=round(best.score, 3),
        section=best.section,
        sublabel=best.sublabel,
        coverage=round(best.coverage, 3),
        semantic=None if best.sem is None else round(best.sem, 3),
        sections_considered=sections,
    )
