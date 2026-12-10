"""Speech text normalization and pronunciation dictionary for IVR TTS."""

import re
from typing import Dict

# Domain & abbreviation pronunciation mappings per language
PRONUNCIATION_DICTIONARY: Dict[str, Dict[str, str]] = {
    "en": {
        "bonafide": "bona fide",
        "JSK": "Jana Seva Kendra",
        "OTP": "O T P",
        "KYC": "K Y C",
        "PAN": "P A N",
        "PDF": "P D F",
        "SMS": "S M S",
        "URL": "U R L",
        "ID": "I D",
        "POA": "Power of Attorney",
    },
    "hi": {
        "JSK": "जन सेवा केंद्र",
        "OTP": "ओ टी पी",
        "KYC": "के वाई सी",
        "ID": "आई डी",
    },
    "or": {
        "JSK": "ଜନ ସେବା କେନ୍ଦ୍ର",
        "OTP": "ଓ ଟି ପି",
        "KYC": "କେ ୱାଇ ସି",
        "ID": "ଆଇ ଡି",
    },
}

_PHONE_RE = re.compile(r"\b(\d{5})(\d{5})\b")
_REF_ID_RE = re.compile(r"\b([A-Za-z]{1,4})[-_]?(\d{3,8})\b")
_CURRENCY_RE = re.compile(r"(?:₹|Rs\.?\s*)(\d[\d,]*)", re.IGNORECASE)
_MARKDOWN_RE = re.compile(r"[*_`#>]+")


def _spell_alphanumeric_id(match: re.Match) -> str:
    prefix = " ".join(match.group(1).upper())
    digits = " ".join(match.group(2))
    return f"{prefix} {digits}"


def normalize_for_speech(text: str, language: str = "en") -> str:
    """Convert raw text (IDs, phone numbers, currency, abbreviations) into speech-friendly text."""
    if not text or not text.strip():
        return text

    lang = language if language in ("en", "hi", "or") else "en"
    out = _MARKDOWN_RE.sub("", text)

    # Currency: ₹5,000 / Rs. 5000 -> 5000 rupees
    out = _CURRENCY_RE.sub(lambda m: f"{m.group(1).replace(',', '')} rupees", out)

    # 10-digit phone numbers -> grouped spoken digits
    out = _PHONE_RE.sub(lambda m: f"{' '.join(m.group(1))}, {' '.join(m.group(2))}", out)

    # Alphanumeric reference/complaint IDs (e.g. JS10245 -> J S 1 0 2 4 5)
    out = _REF_ID_RE.sub(_spell_alphanumeric_id, out)

    # Pronunciation dictionary (whole-word replacement)
    vocab = PRONUNCIATION_DICTIONARY.get(lang, PRONUNCIATION_DICTIONARY["en"])
    for term, spoken in vocab.items():
        out = re.sub(rf"\b{re.escape(term)}\b", spoken, out)

    return re.sub(r"\s+", " ", out).strip()
