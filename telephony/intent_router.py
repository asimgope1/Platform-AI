"""Fast, zero-LLM priority intent router for IVR global commands and service intents."""

import re
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class IntentResult:
    intent: str
    confidence: float
    is_global_command: bool = False


_QUESTION_PREFIX_RE = re.compile(
    r"^\s*(how|what|when|where|why|who|which|can i|could i|tell me|kaise|kya|kab)\b",
    re.IGNORECASE,
)

_PATTERNS = [
    ("human_agent", True, re.compile(r"\b(human|agent|representative|operator|person|customer care|कस्टमर केयर|प्रतिनिधि|एजेंट)\b", re.IGNORECASE)),
    ("goodbye", True, re.compile(r"\b(goodbye|bye|end call|disconnect|hang up|that'?s all|अलविदा|बाय)\b", re.IGNORECASE)),
    (
        "change_language",
        True,
        # Require explicit change/switch phrasing — bare "भाषा" alone must not fire mid-question.
        re.compile(
            r"\b("
            r"change\s+language|switch\s+language|change\s+(?:the\s+)?lang|"
            r"भाषा\s*बदल(?:ो|ें|ना)?|भाषा\s*परिवर्त|"
            r"ଭାଷା\s*ବଦଳ|ଭାଷା\s*ପରିବର୍ତ୍ତନ"
            r")\b",
            re.IGNORECASE,
        ),
    ),
    # Soft cancel — no bare "stop" (avoids "stop talking about X").
    ("cancel", True, re.compile(r"^\s*(cancel|abort|रद्द|रुको|बंद करो|ବାତିଲ)\b", re.IGNORECASE)),
    (
        "main_menu",
        True,
        re.compile(
            r"\b("
            r"(?:(?:please|can you|could you|kindly)\s+)?"
            r"(?:(?:take|bring|send|get)\s+me\s+)?"
            r"(?:(?:go|return|navigate)\s+)?"
            r"(?:back\s+)?(?:to\s+)?(?:the\s+)?"
            r"main\s+menu"
            r"|main\s+menu"
            r"|service\s+menu"
            r"|back\s+to\s+(?:the\s+)?(?:main\s+|service\s+)?menu"
            r"|return\s+to\s+(?:the\s+)?(?:main\s+|service\s+)?menu"
            r"|मुख्य\s*मेनू|मेनू\s*पर\s*वापस|ମୁଖ୍ୟ\s*ମେନୁ"
            r")\b",
            re.IGNORECASE,
        ),
    ),
    # No bare "previous" — that fires on "previous application / address".
    (
        "go_back",
        True,
        re.compile(
            r"(?:"
            r"\b(?:please\s+|can you\s+|could you\s+|kindly\s+)?"
            r"(?:(?:take|bring|send|get)\s+me\s+)?"
            r"(?:(?:go|return|navigate|come)\s+)?"
            r"(?:back\s+)?(?:to\s+)?(?:the\s+)?"
            r"(?:previous|prior|last)\s+menu\b"
            r"|\bgo\s+back(?:\s+to\s+(?:the\s+)?(?:previous\s+)?menu)?\b"
            r"|\b(?:back|return)\s+to\s+(?:the\s+)?previous(?:\s+menu)?\b"
            r"|\b(?:i\s+(?:want\s+to\s+|wanna\s+|need\s+to\s+|do\s+(?:the\s+)?)?)?"
            r"(?:go\s+)?(?:back\s+to\s+)?(?:the\s+)?previous\s+menu\b"
            r"|\btake\s+me\s+back\b"
            r"|\bprevious\s+one\b"
            r"|\bपीछे\s*(?:जाओ|जाएँ|जाइए|चलो|चलें)?\b"
            r"|\bवापस\s*(?:जाओ|जाएँ|जाइए|चलो)?\b"
            r"|\bपिछ(?:ला|ले)\s*मेनू\b"
            r"|\bପଛକୁ\b|\bପୂର୍ବ\s*ମେନୁ\b"
            r")",
            re.IGNORECASE,
        ),
    ),
    # Explicit menu-repeat / list-options (before generic "repeat that").
    (
        "repeat_menu",
        True,
        re.compile(
            r"(?:"
            # "repeat / say / play / read / hear / list … (the|this|that|your) menu/options"
            r"\b(?:(?:please|kindly|okay|ok|just)\s+|can you\s+|could you\s+|would you\s+)?"
            r"(?:please\s+|kindly\s+)?"
            r"(?:repeat|say|tell|read|list|explain|play|hear|go\s+over|go\s+through)\s+"
            r"(?:(?:it\s+|them\s+|me\s+)?)?"
            r"(?:(?:the|this|that|those|your|our)\s+)?"
            r"(?:full\s+|whole\s+|entire\s+|complete\s+)?"
            r"(?:menu|options|choices|services|service\s+menu|main\s+menu|"
            r"manual\s+list|menu\s+list|manu\s+list)"
            r"(?:\s+again|\s+once\s+more|\s+one\s+more\s+time)?\b"
            # menu-first: "menu again", "this menu again", "options once more"
            r"|\b(?:(?:the|this|that|those|your)\s+)?"
            r"(?:menu|options|choices|services|service\s+menu|manual\s+list|menu\s+list)"
            r"\s+(?:again|once\s+more|one\s+more\s+time)\b"
            # "again the menu" / "again this menu" / "again please the options"
            r"|\bagain\s+(?:(?:please|kindly)\s+)?(?:(?:the|this|that|your)\s+)?"
            r"(?:menu|options|choices|services)\b"
            # bare "repeat menu" / "replay menu" (STT often drops articles)
            r"|\b(?:repeat|replay|re\s*peat|reapeat)\s+(?:(?:the|this|that|your)\s+)?"
            r"(?:menu|options|choices|services)\b"
            # "what are / what's on the options/menu"
            r"|\bwhat(?:'s|\s+are|\s+is)\s+(?:(?:on\s+)?(?:the\s+|this\s+|those\s+)?)?"
            r"(?:menu|options|choices|services)\b"
            r"|\b(?:list|hear|read)\s+(?:out\s+)?(?:(?:the|this)\s+)?"
            r"(?:menu|options|services)\b"
            # Indic: avoid trailing \b (unreliable across Devanagari/Odia boundaries).
            r"|मेनू\s*(?:दोबारा|फिर\s*से|फिरसे)?\s*(?:बोलो|बोलिए|सुनाओ|सुनाइए|बताओ|पढ़ो)?"
            r"|(?:दोबारा|फिर\s*से)\s*(?:मेनू|विकल्प|ऑप्शन|सेवा(?:एँ|एं)?)"
            r"|विकल्प\s*(?:फिर\s*से|दोबारा)?\s*(?:बोलो|सुनाओ|बताओ)?"
            r"|ମେନୁ\s*(?:ପୁଣି|ଆଉ\s*ଥରେ)?\s*(?:କୁହନ୍ତୁ|କହ|ପଢନ୍ତୁ)?"
            r"|(?:ପୁଣି|ଆଉ\s*ଥରେ)\s*ମେନୁ"
            r")",
            re.IGNORECASE,
        ),
    ),
    (
        "help_menu",
        True,
        re.compile(
            r"(?:"
            r"\b(?:what\s+can\s+you\s+(?:do|help)|how\s+can\s+you\s+help|"
            r"what\s+(?:services|help)\s+(?:do\s+you\s+)?(?:have|offer|provide)|"
            r"help\s+me(?:\s+please)?|i\s+need\s+help|"
            r"what\s+all\s+(?:can\s+you|do\s+you)|tell\s+me\s+(?:your\s+)?services)\b"
            r"|\b(?:मदद\s*करो|क्या\s*कर\s*सकते|सेवाएँ?\s*क्या)\b"
            r"|\b(?:ସାହାଯ୍ୟ|କଣ\s*କରିପାରିବ)\b"
            r")",
            re.IGNORECASE,
        ),
    ),
    # Command-form repeat only — mid-sentence "फिर से कैसे apply" must not match.
    (
        "repeat",
        True,
        re.compile(
            r"(?:"
            r"^\s*(?:please\s+|can you\s+|could you\s+)?"
            r"(?:repeat(?:\s+that)?|say\s+again|pardon|one\s+more\s+time|"
            r"come\s+again|what\s+did\s+you\s+say|sorry\s+what|"
            r"i\s+didn'?t\s+(?:hear|catch|get)\s+that|"
            r"can\s+you\s+(?:repeat|say\s+that\s+again))\s*[.!?]*\s*$"
            r"|^\s*(?:दोबारा|फिर\s*से)\s*(?:बोलो|बोलिए|कहो|कहिए|सुनाओ|सुनाइए)?\s*[।.!?]*\s*$"
            r"|^\s*(?:ପୁଣି|ଆଉ\s*ଥରେ)\s*(?:କୁହନ୍ତୁ|କହ)?\s*[।.!?]*\s*$"
            r"|\b(?:repeat\s+that|say\s+(?:that\s+)?again|pardon\s+me|"
            r"what\s+did\s+you\s+(?:just\s+)?say)\b"
            r")",
            re.IGNORECASE,
        ),
    ),
    ("speak_slowly", True, re.compile(r"\b(speak slowly|slower|slow down|धीरे बोलें|धीरे)\b", re.IGNORECASE)),
    ("complaint_status", False, re.compile(r"\b(complaint status|check.*complaint|status of.*complaint|track.*complaint|शिकायत.*स्थिति)\b", re.IGNORECASE)),
    ("complaint_registration", False, re.compile(r"\b(register.*complaint|file.*complaint|make.*complaint|new complaint|शिकायत दर्ज)\b", re.IGNORECASE)),
]


def detect_intent(text: str, language: str = "en") -> IntentResult:
    """Detect global IVR commands and service intents in <1ms without LLM calls."""
    cleaned = (text or "").strip()
    if not cleaned:
        return IntentResult(intent="silence", confidence=1.0, is_global_command=False)

    is_info_question = bool(_QUESTION_PREFIX_RE.match(cleaned))
    for intent, is_global, pattern in _PATTERNS:
        if pattern.search(cleaned):
            # Don't treat info questions as global nav/cancel/language commands.
            # Menu/help asks often start with "what…" — still treat as global nav.
            if intent in ("repeat_menu", "help_menu"):
                return IntentResult(intent=intent, confidence=0.95, is_global_command=is_global)
            if intent in ("cancel", "main_menu", "go_back", "change_language", "repeat") and is_info_question:
                continue
            return IntentResult(intent=intent, confidence=0.95, is_global_command=is_global)

    return IntentResult(intent="general_support", confidence=0.8, is_global_command=False)
