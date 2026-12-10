"""Auto-generated guide profile: what Com One learns from any uploaded guide.

Built after every ingestion from the tenant's guide sections, stored in ``guide_profiles`` and held
in memory. It replaces hand-written, guide-specific rules for new guides:

* vocabulary  proper names / heading phrases / acronyms; used for fuzzy speech correction and
              speech-recognition prompt hints
* anchors     per-section query expansions (title + top keywords)
* facts       phone, email, URL, timings, fees, ages/limits with their section and sentence
* guide map   helpline name + section list, the small stable prompt prefix for large guides
"""
from __future__ import annotations

import asyncio
import difflib
import json
import logging
import math
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

_STOPWORDS = frozenset(
    """a an and are as at be been but by can could do does for from had has have how i if in into is it its
    may me more must my no not of on or our please shall should so such than that the their them then there
    these they this those to under up us was we were what when where which who whom why will with would you
    your about above after again all also any because before being below between both during each few
    further here just most other over own same some very only out off once few nor too s t
    guide page section service services information details note notes source sources""".split()
)

_PHONE_RE = re.compile(r"(?<![\w/])(?:\+?\d{1,3}[\s-]?)?(?:\d[\s-]?){9,11}\d(?![\w/])")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_URL_RE = re.compile(r"\b(?:https?://|www\.)[^\s|,;)]+|\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:gov|nic|org|com|in|net)(?:\.in)?(?:/[^\s|,;)]*)?", re.IGNORECASE)
_TIME_RE = re.compile(
    r"\b(?:(?:mon|tue|wed|thu|fri|sat|sun)[a-z]*\s*(?:to|-|–)\s*(?:mon|tue|wed|thu|fri|sat|sun)[a-z]*[^.\n]{0,40}?)?"
    r"\d{1,2}(?::\d{2})?\s*(?:am|pm|a\.m\.|p\.m\.)\s*(?:to|-|–)\s*\d{1,2}(?::\d{2})?\s*(?:am|pm|a\.m\.|p\.m\.)",
    re.IGNORECASE,
)
# "■" is how many PDF extractors render the rupee sign.
_FEE_RE = re.compile(r"(?:rs\.?|inr|₹|■)\s?\d[\d,]*(?:\.\d+)?(?:\s?(?:lakh|crore))?|\bfree of cost\b|\bno fee\b|\bzero fee\b", re.IGNORECASE)
_LIMIT_RE = re.compile(r"\b\d{1,3}\s*(?:to|-|–)\s*\d{1,3}\s*years?\b|\bwithin\s+\d+\s+(?:working\s+)?days\b|\b\d+\s+(?:working\s+)?days\b", re.IGNORECASE)

FACT_TYPES = ("phone", "email", "url", "timing", "fee", "limit")


@dataclass
class GuideFact:
    type: str
    value: str
    section: str
    sentence: str


@dataclass
class GuideProfile:
    tenant_id: str
    version: str
    helpline_name: str
    document_titles: List[str]
    languages: List[str]
    guide_tokens: int
    sections: List[Dict[str, Any]]
    vocabulary: List[str]
    proper_terms: List[str]
    anchors: List[Dict[str, Any]]
    facts: List[GuideFact]
    guide_map: str
    built_at: float = field(default_factory=time.time)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, raw: str) -> "GuideProfile":
        data = json.loads(raw)
        data["facts"] = [GuideFact(**f) for f in data.get("facts") or []]
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})


_PROFILES: Dict[str, GuideProfile] = {}
_LOADING: set = set()


# ── Extraction ────────────────────────────────────────────────────────────────


def _words(text: str) -> List[str]:
    return re.findall(r"[A-Za-z][A-Za-z'-]+|[\u0900-\u097f\u0b00-\u0b7f]+", text or "")


# PDF extractors emit bullets as these characters (DEL included).
_BULLETS = "•■▪●\x7f"


def _sentences(text: str) -> List[str]:
    flat = re.sub(r"\s*\n\s*", " ", text or "")
    parts = re.split(rf"(?<=[.!?:])\s+|(?:^|\s)[{_BULLETS}]\s", flat)
    return [p.strip(f" -{_BULLETS}") for p in parts if p and p.strip(f" -{_BULLETS}")]


def extract_proper_terms(text: str, min_count: int = 2) -> List[str]:
    """Words written Title-Case mid-sentence and never lowercase: names of schemes, places, offices."""
    title_counts: Counter = Counter()
    lower_seen: set = set()
    units = [u for line in (text or "").splitlines() for u in _sentences(line)]
    for sent in units:
        toks = re.findall(r"[A-Za-z][A-Za-z'-]+", sent)
        for i, tok in enumerate(toks):
            low = tok.lower()
            if tok.islower():
                lower_seen.add(low)
            elif i > 0 and tok[0].isupper() and not tok.isupper() and len(tok) >= 4 and low not in _STOPWORDS:
                title_counts[tok] += 1
    return sorted(t for t, c in title_counts.items() if c >= min_count and t.lower() not in lower_seen)


def extract_acronyms(text: str, min_count: int = 2) -> List[str]:
    counts = Counter(re.findall(r"\b[A-Z]{2,6}\b", text or ""))
    return sorted(a for a, c in counts.items() if c >= min_count)


def extract_heading_phrases(section_titles: List[str]) -> List[str]:
    phrases: List[str] = []
    for title in section_titles:
        clean = re.sub(r"\(.*?\)", "", title).strip()
        words = [w for w in clean.split() if w.lower() not in _STOPWORDS]
        if 1 <= len(words) <= 5 and len(clean) <= 60:
            phrases.append(" ".join(words))
    return list(dict.fromkeys(phrases))


def section_keywords(sections: List[Tuple[str, str]], top_n: int = 8) -> Dict[str, List[str]]:
    """Top TF-IDF keywords per section."""
    docs = [(title, Counter(w.lower() for w in _words(body) if len(w) >= 4 and w.lower() not in _STOPWORDS)) for title, body in sections]
    df: Counter = Counter()
    for _t, c in docs:
        df.update(set(c))
    n = max(1, len(docs))
    out: Dict[str, List[str]] = {}
    for title, counts in docs:
        scored = sorted(counts.items(), key=lambda kv: kv[1] * math.log(1 + n / (1 + df[kv[0]])), reverse=True)
        out[title] = [w for w, _ in scored[:top_n]]
    return out


def extract_facts(sections: List[Tuple[str, str]]) -> List[GuideFact]:
    facts: List[GuideFact] = []
    seen: set = set()
    rules = (
        ("email", _EMAIL_RE),
        ("url", _URL_RE),
        ("phone", _PHONE_RE),
        ("timing", _TIME_RE),
        ("fee", _FEE_RE),
        ("limit", _LIMIT_RE),
    )
    for title, body in sections:
        for sent in _sentences(body):
            for ftype, rx in rules:
                for m in rx.finditer(sent):
                    value = m.group(0).strip(" .,;").replace("■", "Rs ")
                    if ftype == "url" and "@" in sent[max(0, m.start() - 1): m.start() + 1]:
                        continue
                    if ftype == "phone" and len(re.sub(r"\D", "", value)) < 10:
                        continue
                    key = (ftype, value.lower())
                    if key in seen:
                        continue
                    seen.add(key)
                    facts.append(GuideFact(type=ftype, value=value, section=title, sentence=sent[:300]))
    return facts


def build_profile_from_guide(guide: Any, helpline_name: str = "") -> GuideProfile:
    from services.knowledge.document_intelligence import detect_document_language

    sections = [(s.title, s.text) for s in guide.sections]
    titles = [t for t, _ in sections]
    keywords = section_keywords(sections)
    proper = extract_proper_terms(guide.text)
    acronyms = extract_acronyms(guide.text)
    headings = extract_heading_phrases([t for t in titles if t not in guide.document_titles])
    vocabulary = list(dict.fromkeys(headings + proper + acronyms))

    anchors: List[Dict[str, Any]] = []
    for title in titles:
        if title in guide.document_titles:
            continue
        triggers = [w.lower() for w in re.findall(r"[A-Za-z]{4,}", title) if w.lower() not in _STOPWORDS]
        if not triggers:
            continue
        anchors.append({"triggers": triggers, "expansion": f"{title} {' '.join(keywords.get(title, [])[:6])}".strip()})

    if not helpline_name:
        try:
            from services.ivr.dynamic_config import derive_helpline_name

            helpline_name = derive_helpline_name(guide.document_titles[0] if guide.document_titles else "")
        except Exception:  # noqa: BLE001
            helpline_name = "AI Helpline"
    lang = detect_document_language(guide.text)
    return GuideProfile(
        tenant_id=guide.tenant_id,
        version=guide.version,
        helpline_name=helpline_name,
        document_titles=list(guide.document_titles),
        languages=["en", "hi", "or"] if lang == "mixed" else [lang],
        guide_tokens=guide.tokens,
        sections=[{"title": s.title, "tokens": s.tokens, "document": s.document_title} for s in guide.sections],
        vocabulary=vocabulary,
        proper_terms=proper,
        anchors=anchors,
        facts=extract_facts(sections),
        guide_map=guide.guide_map(helpline_name),
    )


# ── Persistence and cache ─────────────────────────────────────────────────────


async def _save(profile: GuideProfile) -> None:
    from storage.database import async_session
    from storage.models.guide_profile import GuideProfileRecord

    async with async_session() as session:
        rec = await session.get(GuideProfileRecord, profile.tenant_id)
        if rec is None:
            session.add(GuideProfileRecord(tenant_id=profile.tenant_id, version=profile.version, profile_json=profile.to_json()))
        else:
            rec.version = profile.version
            rec.profile_json = profile.to_json()
        await session.commit()


async def load_profile(tenant_id: str) -> Optional[GuideProfile]:
    try:
        from storage.database import async_session
        from storage.models.guide_profile import GuideProfileRecord

        async with async_session() as session:
            rec = await session.get(GuideProfileRecord, tenant_id)
        if rec is None:
            return None
        profile = GuideProfile.from_json(rec.profile_json)
        _PROFILES[tenant_id] = profile
        return profile
    except Exception as exc:  # noqa: BLE001
        logger.debug(f"[GuideProfile] load failed for {tenant_id}: {exc}")
        return None


async def rebuild_guide_profile(tenant_id: str) -> Optional[GuideProfile]:
    from services.conversation.guide_context import get_guide
    from services.knowledge import domain_packs

    guide = await get_guide(tenant_id, force_reload=True)
    if guide is None:
        _PROFILES.pop(tenant_id, None)
        return None
    helpline = ""
    if tenant_id == _default_tenant():
        # The SLM's helpline name may be operator-configured, but it belongs to the IVR tenant only.
        try:
            from services.knowledge.slm_mini_ivr_model import slm_mini_ivr

            helpline = getattr(slm_mini_ivr, "helpline_name", "") or ""
        except Exception:  # noqa: BLE001
            pass
    profile = build_profile_from_guide(guide, helpline_name=helpline)
    _PROFILES[tenant_id] = profile
    try:
        await _save(profile)
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"[GuideProfile] save failed for {tenant_id}: {exc}")
    await domain_packs.refresh_active_packs(tenant_id)
    logger.info(
        f"[GuideProfile] tenant={tenant_id} version={profile.version} sections={len(profile.sections)} "
        f"vocabulary={len(profile.vocabulary)} facts={len(profile.facts)} tokens~{profile.guide_tokens}"
    )
    return profile


async def ensure_profile(tenant_id: str) -> Optional[GuideProfile]:
    """Cached profile, else stored profile, else build one from the current guide."""
    if tenant_id in _PROFILES:
        return _PROFILES[tenant_id]
    return await load_profile(tenant_id) or await rebuild_guide_profile(tenant_id)


def set_profile(profile: Optional[GuideProfile], tenant_id: Optional[str] = None) -> None:
    """Install a profile directly (tests, tooling)."""
    if profile is None:
        _PROFILES.pop(tenant_id or "", None)
    else:
        _PROFILES[profile.tenant_id] = profile


def _default_tenant() -> str:
    import os

    return os.getenv("IVR_TENANT_ID", "879e9bda-8049-4824-9aa0-fc5e9f0012d9")


def get_profile(tenant_id: Optional[str] = None) -> Optional[GuideProfile]:
    """Non-blocking accessor; schedules a background load the first time a tenant is seen."""
    tenant_id = tenant_id or _default_tenant()
    prof = _PROFILES.get(tenant_id)
    if prof is not None or tenant_id in _LOADING:
        return prof
    from services.knowledge.domain_packs import background_loads_enabled

    if not background_loads_enabled():
        return None
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return None
    _LOADING.add(tenant_id)

    async def _run() -> None:
        try:
            await ensure_profile(tenant_id)
        except Exception as exc:  # noqa: BLE001
            logger.debug(f"[GuideProfile] background load failed for {tenant_id}: {exc}")

    loop.create_task(_run())
    return None


# ── Runtime helpers ───────────────────────────────────────────────────────────


def _correction_terms(profile: GuideProfile) -> List[str]:
    multi = [v for v in profile.vocabulary if " " in v and len(v) >= 8]
    single = [p for p in profile.proper_terms if len(p) >= 6]
    return multi + single


def correct_with_vocabulary(text: str, tenant_id: Optional[str] = None, *, cutoff: float = 0.86) -> str:
    """Fuzzy-correct misheard guide terms (e.g. a misheard scheme name -> its guide spelling) from the profile."""
    if not text:
        return text or ""
    profile = get_profile(tenant_id)
    if profile is None:
        return text
    terms = _correction_terms(profile)
    if not terms:
        return text
    tokens = text.split()
    lowered_terms = {t.lower(): t for t in terms}
    by_len: Dict[int, List[str]] = {}
    for low in lowered_terms:
        by_len.setdefault(len(low.split()), []).append(low)
    out: List[str] = []
    i = 0
    while i < len(tokens):
        replaced = False
        for n in sorted(by_len, reverse=True):
            if i + n > len(tokens):
                continue
            window = " ".join(tokens[i:i + n])
            core = re.sub(r"[^\w\s'-]", "", window).lower()
            if not core or core in lowered_terms:
                continue
            # Plurals/inflections of a guide term ("patients") are not mishearings.
            if n == 1 and any(core.startswith(t) or t.startswith(core) for t in by_len[1]):
                continue
            # First letters must agree; keeps short common words from being rewritten.
            cands = [t for t in by_len[n] if t[:1] == core[:1] or n > 1]
            match = difflib.get_close_matches(core, cands, n=1, cutoff=cutoff)
            if match:
                trail = window[len(window.rstrip(".,?!;:")):]
                out.append(lowered_terms[match[0]] + trail)
                i += n
                replaced = True
                break
        if not replaced:
            out.append(tokens[i])
            i += 1
    return " ".join(out)


def profile_query_anchors(tenant_id: Optional[str] = None) -> List[Tuple[Tuple[str, ...], str]]:
    """Section anchors from the auto profile; used when no domain pack supplies anchors."""
    from services.knowledge import domain_packs

    if domain_packs.query_anchors(tenant_id):
        return []
    profile = get_profile(tenant_id)
    if profile is None:
        return []
    return [(tuple(a.get("triggers") or ()), str(a.get("expansion") or "")) for a in profile.anchors]


_FACT_INTENTS: Tuple[Tuple[str, "re.Pattern[str]"], ...] = (
    ("phone", re.compile(r"\b(?:phone|contact|helpline|mobile|telephone)\s*(?:number|no)?\b|\bnumber to call\b|\bcall (?:you|them)\b", re.I)),
    ("email", re.compile(r"\b(?:e-?mail|mail id)\b", re.I)),
    ("url", re.compile(r"\b(?:website|web site|portal|url)\b|\blink\b", re.I)),
    ("timing", re.compile(r"\b(?:timings?|working hours|office hours|opening (?:time|hours)|closing time|what time)\b", re.I)),
    ("fee", re.compile(r"\b(?:fee|fees|charge|charges|cost|price|how much|amount|benefit|income limit)\b", re.I)),
    ("limit", re.compile(r"\b(?:age|how old|how many days|how long|deadline|within)\b", re.I)),
)
# Contact-type facts are guide-wide; amount/limit facts are only safe when the topic is named.
_GLOBAL_FACT_TYPES = ("phone", "email", "url", "timing")


def _content_words(text: str) -> set:
    return {w.lower() for w in re.findall(r"[A-Za-z]{3,}", text or "") if w.lower() not in _STOPWORDS}


def lookup_fact(question: str, tenant_id: Optional[str] = None) -> Optional[GuideFact]:
    """Exact fact from the profile for direct questions (contact number, website, timings, amounts)."""
    profile = get_profile(tenant_id)
    if profile is None or not profile.facts or not question:
        return None
    ftype = next((t for t, rx in _FACT_INTENTS if rx.search(question)), None)
    if ftype is None:
        return None
    candidates = [f for f in profile.facts if f.type == ftype]
    if not candidates:
        return None
    q_words = _content_words(question)

    def score(f: GuideFact) -> Tuple[int, int]:
        section_hit = len(q_words & _content_words(f.section))
        sentence_hit = len(q_words & _content_words(f.sentence))
        return section_hit, sentence_hit

    best = max(candidates, key=score)
    section_hit, sentence_hit = score(best)
    if ftype in _GLOBAL_FACT_TYPES:
        # Short direct asks only ("what is the helpline number?"), not how-to questions mentioning a website.
        return best if len(question.split()) <= 9 and not re.search(r"\bhow (?:do|can|to)\b", question, re.I) else None
    # Amounts/limits: the topic must be named and the sentence must match beyond the topic name.
    topic_words = _content_words(best.section)
    if section_hit and len((q_words - topic_words) & _content_words(best.sentence)) >= 1:
        return best
    return None


def spoken_fact(fact: GuideFact) -> str:
    sentence = re.sub(r"\s+", " ", fact.sentence.replace("■", "Rs ")).strip(f" {_BULLETS}")
    sentence = re.sub(r"https?://", "", sentence)
    if fact.type in ("phone", "email", "url"):
        label = {"phone": "contact number", "email": "email address", "url": "website"}[fact.type]
        value = re.sub(r"https?://", "", fact.value)
        return f"The {label} listed in the guide is {value}."
    return sentence if sentence.endswith((".", "!", "?")) else f"{sentence}."


def stt_vocabulary(tenant_id: Optional[str] = None, limit: int = 20) -> List[str]:
    profile = get_profile(tenant_id)
    if profile is None:
        return []
    return list(dict.fromkeys(profile.proper_terms + profile.vocabulary))[:limit]
