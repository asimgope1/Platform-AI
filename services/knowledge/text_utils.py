"""Shared, language-light text helpers for retrieval ranking and spoken-answer extraction.

Kept dependency-free so it can be used from the chunker, the reranker and the
voice answer extractor without import cycles.
"""
from __future__ import annotations

import re
from typing import Iterable, List

_WORD_RE = re.compile(r"[a-zA-Z0-9\u0900-\u097f\u0b00-\u0b7f]+")

STOPWORDS = frozenset(
    """
    a an the and or but if then else of in on at to for from by with without about into over under
    is are was were be been being am do does did done doing have has had having can could should would
    will shall may might must i me my mine we our you your yours he she it its they them their this that
    these those there here what which who whom whose when where why how much many more most some any all
    each every other another such than too very just also only own same so not no nor yes tell told say
    said please give gives given get gets got want need needs like know let ask asked talk speak call
    calling hello hi ok okay thanks thank sir madam sure good one two three info information detail
    details kya hai ka ki ko se kaise aur mein main hum aap batao bataiye
    """.split()
)

# Suffix rules applied once, longest first. Intentionally conservative.
_SUFFIXES = (("ies", "y"), ("ing", ""), ("ion", ""), ("ed", ""), ("es", ""), ("s", ""))


def stem(word: str) -> str:
    """Very light English stemmer: enough to unify crop/crops, test/tested/testing, subsidy/subsidies."""
    w = word.lower()
    if len(w) <= 3 or w.isdigit():
        return w
    for suf, rep in _SUFFIXES:
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[: -len(suf)] + rep
            break
    if len(w) > 4 and w.endswith("e"):
        w = w[:-1]
    if len(w) > 3 and w.endswith("y"):
        w = w[:-1] + "i"  # apply/applies/applied -> appli, subsidy/subsidies -> subsidi
    return w


def content_tokens(text: str, *, keep_stopwords: bool = False) -> List[str]:
    """Lower-cased, stemmed content words (stopwords and 1-char tokens removed)."""
    out: List[str] = []
    for raw in _WORD_RE.findall((text or "").lower()):
        if not keep_stopwords and raw in STOPWORDS:
            continue
        if len(raw) < 2 and not raw.isdigit():
            continue
        out.append(stem(raw))
    return out


def token_set(text: str) -> set[str]:
    return set(content_tokens(text))


def overlap_ratio(query_tokens: Iterable[str], target_tokens: Iterable[str]) -> float:
    """Fraction of query tokens present in the target."""
    q = set(query_tokens)
    if not q:
        return 0.0
    return len(q & set(target_tokens)) / len(q)


_BULLET_LEAD_RE = re.compile(r"^[\s\x7f\u2022\u25cf\u25aa\u25e6\u2023\-\*\u2013]+(?=\S)")
_PAREN_SECTION_REF_RE = re.compile(r"\s*\((?:see\s+|refer\s+to\s+)?§\s*[\d,\s&]+\)", re.IGNORECASE)
_SECTION_REF_RE = re.compile(r"§\s*(\d+)")
_RUPEE_RE = re.compile(r"(?:\u25a0|\u20b9|₹|Rs\.?|INR)\s*(?=\d)")


def strip_bullet(line: str) -> str:
    return _BULLET_LEAD_RE.sub("", line or "").strip()


def clean_for_speech(text: str) -> str:
    """Make extracted document text natural for TTS.

    - ``■6,000`` / ``₹6,000`` (PDF glyph for the rupee sign) -> ``rupees 6,000``
    - ``(see §7)`` references are dropped, bare ``§7`` -> ``section 7``
    - arrows / comparison glyphs become words; bullets and control chars are removed
    """
    s = (text or "").replace("\x7f", " ")
    s = _PAREN_SECTION_REF_RE.sub("", s)
    s = _SECTION_REF_RE.sub(r"section \1", s)
    s = _RUPEE_RE.sub("rupees ", s)
    s = s.replace("\u2192", ", then ").replace("\u2260", " is not the same as ")
    s = re.sub(r"<\s*(?=\d)", "below ", s)
    s = re.sub(r">\s*(?=\d)", "above ", s)
    s = re.sub(r"\s*\|\s*", ", ", s)
    s = re.sub(r"[\u2018\u2019]", "'", s)
    s = re.sub(r"[\u201c\u201d]", '"', s)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\s+([,.;:!?])", r"\1", s)
    s = re.sub(r",\s*,", ",", s)
    return s


_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def split_sentences(text: str) -> List[str]:
    """Split a bullet/paragraph into sentences without breaking decimals or abbreviations like e.g."""
    protected = re.sub(r"\b(e\.g|i\.e|vs|etc|approx|no)\.", lambda m: m.group(0).replace(".", "\u2024"), text or "")
    parts = _SENT_SPLIT_RE.split(protected)
    return [p.replace("\u2024", ".").strip() for p in parts if p and p.strip()]
