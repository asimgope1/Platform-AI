"""Fast OpenRouter STT phonetic/typo corrector using active IVR topic context.

Example:
    active_topic="Subhadra Scheme"
    raw="बात आपके बारे में बताइए।"  ->  "पात्रता के बारे में बताइए।"

Strict timeout and safe fallback: never blocks or breaks a live call.
"""
from __future__ import annotations

import logging
import os
from typing import Optional

import httpx

logger = logging.getLogger(__name__)

_CLIENT: Optional[httpx.AsyncClient] = None

_KNOWN_TOPICS = (
    "Subhadra Scheme (सुभद्रा योजना: पात्रता/eligibility, दस्तावेज़/documents, "
    "आवेदन/apply, लाभ/benefits, शुल्क/fee), "
    "PAN Card (पैन कार्ड), Aadhaar Card (आधार कार्ड), "
    "Income Certificate (आय प्रमाण पत्र), Caste Certificate (जाति प्रमाण पत्र), "
    "Residence Certificate (निवास प्रमाण पत्र), Bonafide Certificate (बोनाफाइड), "
    "Voter ID (वोटर आईडी), Legal Documents, Madhu Babu Pension."
)


def is_stt_topic_corrector_enabled() -> bool:
    return os.getenv("OPENROUTER_STT_CORRECT_ENABLED", "true").strip().lower() in ("1", "true", "yes")


def _get_client() -> httpx.AsyncClient:
    global _CLIENT
    if _CLIENT is None or _CLIENT.is_closed:
        _CLIENT = httpx.AsyncClient(
            timeout=2.5,
            limits=httpx.Limits(max_connections=30, max_keepalive_connections=15),
        )
    return _CLIENT


async def correct_transcript_with_topic(
    transcript: str,
    *,
    language: str = "hi",
    active_topic: Optional[str] = None,
    last_bot_reply: Optional[str] = None,
    model: str = "meta-llama/llama-3.1-8b-instruct",
) -> str:
    """Correct likely phonetic STT errors using active IVR topic context.

    Returns the corrected text if confident, otherwise returns the original transcript.
    """
    raw = (transcript or "").strip()
    if not raw or len(raw) < 6 or not active_topic or not is_stt_topic_corrector_enabled():
        return raw
    # Skip rewriting long, already-clear English questions (avoids hijacking topics like CMRF -> Subhadra).
    _ascii_ratio = sum(1 for ch in raw if ord(ch) < 128) / max(1, len(raw))
    if _ascii_ratio >= 0.95 and len(raw.split()) >= 6:
        return raw
    _low = raw.lower().strip("।.,!? ")
    if _low in {
        "thank you", "thanks", "thank you so much", "no thanks", "bye", "goodbye",
        "hello", "hi", "hey", "okay", "ok", "yes", "no", "right", "alright", "actually",
        "yes please", "yes tell me", "tell me", "go ahead", "please tell me", "sure",
        "धन्यवाद", "जी धन्यवाद", "जी नहीं धन्यवाद", "जी नहीं, धन्यवाद", "नहीं धन्यवाद",
        "ठीक है", "अच्छा ठीक है, धन्यवाद", "अच्छा ठीक है धन्यवाद", "अच्छा", "नमस्ते", "अलविदा",
        "हाँ", "हां", "जी हाँ", "हाँ हाँ", "हाँ बताओ", "हां बताओ", "हाँ हाँ बताओ", "हां हां बताओ",
        "हाँ बताइए", "जी बताओ", "जी बताइए", "बताओ", "बताइए",
        "ଧନ୍ୟବାଦ", "ନମସ୍କାର", "ଠିକ ଅଛି", "ହଁ କୁହନ୍ତୁ",
    }:
        return raw
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        return raw

    # Fast-path: skip LLM corrector (~250-300ms saved) when transcript is already clean with a known topic + intent.
    _known_topic_hits = (
        "subhadra", "सुभद्रा", "ସୁଭଦ୍ରା", "pan card", "पैन कार्ड", "aadhaar", "आधार",
        "income certificate", "आय प्रमाण", "इनकम सर्टिफिकेट", "caste certificate", "जाति प्रमाण",
        "residence certificate", "निवास प्रमाण", "bonafide", "बोनाफाइड", "voter id", "वोटर आईडी",
    )
    _known_intent_hits = (
        "apply", "अप्लाई", "आवेदन", "document", "दस्तावेज़", "दस्तावेज", "eligib", "पात्र",
        "benefit", "लाभ", "fee", "शुल्क", "status", "स्थिति", "address", "एड्रेस", "पता",
        "change", "चेंज", "update", "अपडेट", "lost", "खो", "उम्र", "साल", "age", "year",
    )
    if any(t in _low for t in _known_topic_hits) and any(i in _low for i in _known_intent_hits):
        return raw

    prompt = (
        "You are an STT error corrector for an Odisha Jana Seva phone helpline (EN/HI/OR).\n"
        f"Known services: {_KNOWN_TOPICS}\n"
        f"Active topic: {active_topic or 'none'}\n"
        f"Previous assistant line: {(last_bot_reply or '')[:180]}\n"
        f"Language: {language}\n\n"
        "Task: Fix ONLY obvious speech-to-text phonetic mishearings related to the active topic "
        "or known services (for example in Hindi: 'बात आपके बारे में' -> 'पात्रता के बारे में', "
        "'पेन कार्ड' -> 'पैन कार्ड', 'सुभद्र' -> 'सुभद्रा').\n"
        "If the utterance is already clear or unrelated (like weather/cricket), return it UNCHANGED.\n"
        "NEVER introduce unrelated words like 'cricket'/'क्रिकेट', 'weather'/'मौसम', or 'sports'.\n"
        "NEVER answer the question or add new facts, advice, or extra sentences.\n"
        "If the caller asked a question, the output MUST remain a question.\n"
        "Return ONLY the corrected single line in the same script/language. No explanation."
    )

    try:
        client = _get_client()
        resp = await client.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "temperature": 0.0,
                "max_tokens": 64,
                "messages": [
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": raw},
                ],
            },
        )
        resp.raise_for_status()
        corrected = (resp.json()["choices"][0]["message"]["content"] or "").strip()
        if not corrected or len(corrected) > max(60, int(len(raw) * 1.45) + 12):
            return raw
        if raw.endswith("?") and not corrected.endswith("?"):
            return raw
        if any(w in corrected.lower() and w not in raw.lower() for w in ("cricket", "क्रिकेट", "weather", "मौसम")):
            return raw
        if corrected != raw:
            logger.info("[STT-Correct] '%s' -> '%s' (topic=%s)", raw, corrected, active_topic)
        return corrected
    except Exception as exc:
        logger.debug("[STT-Correct] skipped: %s", exc)
        return raw
