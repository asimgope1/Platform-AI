"""Canonical Jana Seva Odisha IVR topics (DTMF + spoken capability list).

Digit 9 stays reserved for human transfer. Digits 1–8 cover the eight
primary services. Voter ID and complaint registration/status are spoken
paths (curated SLM + complaint cycle) and are announced in every menu.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

# (digit, service_key, display en/hi/or)
JANA_SEVA_DTMF_TOPICS: Tuple[Tuple[str, str, Dict[str, str]], ...] = (
    ("1", "subhadra", {
        "en": "Subhadra Scheme",
        "hi": "सुभद्रा योजना",
        "or": "ସୁଭଦ୍ରା ଯୋଜନା",
    }),
    ("2", "legal_documents", {
        "en": "Legal Documents",
        "hi": "कानूनी दस्तावेज़",
        "or": "ଆଇନଗତ ଦଲିଲ",
    }),
    ("3", "caste_certificate", {
        "en": "Caste Certificate",
        "hi": "जाति प्रमाण पत्र",
        "or": "ଜାତି ପ୍ରମାଣପତ୍ର",
    }),
    ("4", "income_certificate", {
        "en": "Income Certificate",
        "hi": "आय प्रमाण पत्र",
        "or": "ଆୟ ପ୍ରମାଣପତ୍ର",
    }),
    ("5", "residence_certificate", {
        "en": "Residence Certificate",
        "hi": "निवास प्रमाण पत्र",
        "or": "ବାସସ୍ଥାନ ପ୍ରମାଣପତ୍ର",
    }),
    ("6", "bonafide_certificate", {
        "en": "Bonafide Certificate",
        "hi": "बोनाफाइड प्रमाण पत्र",
        "or": "ବୋନାଫାଇଡ୍ ପ୍ରମାଣପତ୍ର",
    }),
    ("7", "aadhaar", {
        "en": "Aadhaar Card",
        "hi": "आधार कार्ड",
        "or": "ଆଧାର କାର୍ଡ",
    }),
    ("8", "pan", {
        "en": "PAN Card",
        "hi": "पैन कार्ड",
        "or": "ପ୍ୟାନ୍ କାର୍ଡ",
    }),
)

# Spoken-only (no free DTMF digit; 9 = agent).
JANA_SEVA_SPOKEN_EXTRA: Tuple[Dict[str, str], ...] = (
    {
        "en": "Voter ID",
        "hi": "मतदाता पहचान पत्र",
        "or": "ଭୋଟର୍ ଆଇଡି",
    },
)

JANA_SEVA_SERVICE_KEYS = frozenset(k for _, k, _ in JANA_SEVA_DTMF_TOPICS) | frozenset(
    {
        "voter",
        "voter_id",
        "general",
        "complaint",
        "complaint_status",
        "crm_complaint_status",
    }
)

JANA_SEVA_TOPIC_NAMES_EN = tuple(d["en"] for _, _, d in JANA_SEVA_DTMF_TOPICS) + tuple(
    d["en"] for d in JANA_SEVA_SPOKEN_EXTRA
) + ("Complaint",)


def is_jana_seva_helpline(title_or_name: str) -> bool:
    low = (title_or_name or "").lower()
    return any(
        t in low
        for t in (
            "jana seva",
            "janaseva",
            "odisha service",
            "subhadra",
            "citizen service",
        )
    )


def jana_seva_menu_lines(lang: str = "en") -> List[str]:
    lang = lang if lang in ("en", "hi", "or") else "en"
    lines: List[str] = []
    for digit, _key, names in JANA_SEVA_DTMF_TOPICS:
        name = names.get(lang) or names["en"]
        if lang == "hi":
            lines.append(f"{name} के लिए {digit} दबाएं।")
        elif lang == "or":
            lines.append(f"{name} ପାଇଁ {digit} ଦବାନ୍ତୁ।")
        else:
            lines.append(f"For {name}, press {digit}.")
    voter = JANA_SEVA_SPOKEN_EXTRA[0].get(lang) or JANA_SEVA_SPOKEN_EXTRA[0]["en"]
    if lang == "hi":
        lines.append(
            f"{voter} के लिए '{voter}' कहें। शिकायत दर्ज करने के लिए 'शिकायत दर्ज' कहें, "
            f"या स्थिति जानने के लिए 'शिकायत स्थिति' कहें। "
            f"पिछले मेनू के लिए 0, प्रतिनिधि के लिए 9 दबाएँ।"
        )
    elif lang == "or":
        lines.append(
            f"{voter} ପାଇଁ '{voter}' କୁହନ୍ତୁ। ଅଭିଯୋଗ ପଞ୍ଜୀକରଣ ପାଇଁ 'ଅଭିଯୋଗ ପଞ୍ଜୀକରଣ' କୁହନ୍ତୁ, "
            f"କିମ୍ବା ସ୍ଥିତି ପାଇଁ 'ଅଭିଯୋଗ ସ୍ଥିତି' କୁହନ୍ତୁ। "
            f"ପୂର୍ବ ମେନୁ ପାଇଁ 0, ପ୍ରତିନିଧି ପାଇଁ 9 ଦବାନ୍ତୁ।"
        )
    else:
        lines.append(
            f"For {voter}, say Voter ID. To register a complaint, say register complaint. "
            f"To check complaint status, say check complaint status. "
            f"Press 0 to go back to the previous menu, or 9 to speak to a representative."
        )
    return lines


def jana_seva_service_menus() -> Dict[str, str]:
    return {
        "en": " ".join(jana_seva_menu_lines("en")),
        "hi": " ".join(jana_seva_menu_lines("hi")),
        "or": " ".join(jana_seva_menu_lines("or")),
    }


def jana_seva_capability_blurb(lang: str = "en") -> str:
    lang = lang if lang in ("en", "hi", "or") else "en"
    if lang == "hi":
        return (
            "मैं सुभद्रा योजना, कानूनी दस्तावेज़, जाति, आय, निवास, बोनाफाइड प्रमाण पत्र, "
            "आधार, पैन, मतदाता पहचान, और शिकायत दर्ज करने या स्थिति जाँचने में मदद कर सकती हूँ। "
            "कृपया बताइए मैं कैसे मदद करूँ।"
        )
    if lang == "or":
        return (
            "ମୁଁ ସୁଭଦ୍ରା ଯୋଜନା, ଆଇନଗତ ଦଲିଲ, ଜାତି, ଆୟ, ବାସସ୍ଥାନ, ବୋନାଫାଇଡ୍ ପ୍ରମାଣପତ୍ର, "
            "ଆଧାର, ପ୍ୟାନ୍, ଭୋଟର୍ ଆଇଡି, ଏବଂ ଅଭିଯୋଗ ପଞ୍ଜୀକରଣ କିମ୍ବା ସ୍ଥିତି ଯାଞ୍ଚରେ ସାହାଯ୍ୟ କରିପାରିବି। "
            "ଦୟାକରି କୁହନ୍ତୁ ମୁଁ କିପରି ସାହାଯ୍ୟ କରିବି।"
        )
    return (
        "I can help with Subhadra Scheme, Legal Documents, Caste, Income, Residence, "
        "and Bonafide certificates, Aadhaar, PAN, Voter ID, and registering or checking a complaint. "
        "Please tell me how I can help."
    )


# Topic display name (detect_topics / active_topic) → short follow-up examples.
_TOPIC_FOLLOWUP_EXAMPLES: Dict[str, Dict[str, str]] = {
    "subhadra": {
        "en": "eligibility, documents, benefit amount, or how to apply",
        "hi": "पात्रता, दस्तावेज़, लाभ राशि, या आवेदन कैसे करें",
        "or": "ଯୋଗ୍ୟତା, ଦଲିଲ, ଲାଭ ରାଶି, କିମ୍ବା କିପରି ଆବେଦନ କରିବେ",
    },
    "caste": {
        "en": "required documents, how to apply, fees, or where to apply",
        "hi": "जरूरी दस्तावेज़, आवेदन कैसे करें, शुल्क, या कहाँ आवेदन करें",
        "or": "ଦରକାରୀ ଦଲିଲ, କିପରି ଆବେଦନ, ଶୁଳ୍କ, କିମ୍ବା କେଉଁଠି ଆବେଦନ",
    },
    "income": {
        "en": "documents, whose income is counted, how to apply, or student cases",
        "hi": "दस्तावेज़, किसकी आय गिनी जाती है, आवेदन, या छात्र मामले",
        "or": "ଦଲିଲ, କାହାର ଆୟ ଗଣାଯାଏ, ଆବେଦନ, କିମ୍ବା ଛାତ୍ର ମାମଲା",
    },
    "residence": {
        "en": "documents, how to apply, validity, or where to submit",
        "hi": "दस्तावेज़, आवेदन कैसे करें, वैधता, या कहाँ जमा करें",
        "or": "ଦଲିଲ, କିପରି ଆବେଦନ, ବୈଧତା, କିମ୍ବା କେଉଁଠି ଜମା",
    },
    "bonafide": {
        "en": "documents, how to apply, or college and school use",
        "hi": "दस्तावेज़, आवेदन कैसे करें, या कॉलेज और स्कूल उपयोग",
        "or": "ଦଲିଲ, କିପରି ଆବେଦନ, କିମ୍ବା କଲେଜ ଓ ବିଦ୍ୟାଳୟ ବ୍ୟବହାର",
    },
    "aadhaar": {
        "en": "new enrolment, update, download, or nearest centre",
        "hi": "नया नामांकन, अपडेट, डाउनलोड, या नज़दीकी केंद्र",
        "or": "ନୂଆ ନାମାଙ୍କନ, ଅପଡେଟ, ଡାଉନଲୋଡ, କିମ୍ବା ନିକଟସ୍ଥ କେନ୍ଦ୍ର",
    },
    "pan": {
        "en": "how to apply, correction, linking with Aadhaar, or status",
        "hi": "आवेदन कैसे करें, सुधार, आधार से लिंक, या स्थिति",
        "or": "କିପରି ଆବେଦନ, ସଂଶୋଧନ, ଆଧାର ଲିଙ୍କ, କିମ୍ବା ସ୍ଥିତି",
    },
    "voter": {
        "en": "new registration, address change, correction, or replacement",
        "hi": "नया पंजीकरण, पता बदलाव, सुधार, या डुप्लिकेट",
        "or": "ନୂଆ ପଞ୍ଜୀକରଣ, ଠିକଣା ପରିବର୍ତ୍ତନ, ସଂଶୋଧନ, କିମ୍ବା ପ୍ରତିସ୍ଥାପନ",
    },
    "legal": {
        "en": "which document you need, where to apply, or required papers",
        "hi": "कौन सा दस्तावेज़ चाहिए, कहाँ आवेदन, या जरूरी कागज़",
        "or": "କେଉଁ ଦଲିଲ ଦରକାର, କେଉଁଠି ଆବେଦନ, କିମ୍ବା ଦରକାରୀ କାଗଜ",
    },
    "complaint": {
        "en": "register a new complaint, check ticket status, or add more details",
        "hi": "नई शिकायत दर्ज, टिकट स्थिति, या और विवरण जोड़ें",
        "or": "ନୂଆ ଅଭିଯୋଗ, ଟିକେଟ ସ୍ଥିତି, କିମ୍ବା ଅଧିକ ବିବରଣୀ",
    },
    "pension": {
        "en": "Madhu Babu pension status, eligibility, or how to apply",
        "hi": "मधु बाबू पेंशन स्थिति, पात्रता, या आवेदन कैसे करें",
        "or": "ମଧୁ ବାବୁ ପେନସନ ସ୍ଥିତି, ଯୋଗ୍ୟତା, କିମ୍ବା କିପରି ଆବେଦନ",
    },
}


def _normalize_followup_topic(topic: Optional[str]) -> Optional[str]:
    low = (topic or "").strip().lower()
    if not low:
        return None
    if "subhadra" in low:
        return "subhadra"
    if "caste" in low:
        return "caste"
    if "income" in low:
        return "income"
    if "residence" in low or "domicile" in low:
        return "residence"
    if "bonafide" in low or "bona fide" in low:
        return "bonafide"
    if "aadhaar" in low or "aadhar" in low:
        return "aadhaar"
    if re.search(r"\bpan\b", low) and "aadhaar" not in low and "aadhar" not in low:
        return "pan"
    if "voter" in low or "epic" in low:
        return "voter"
    if "legal" in low or "affidavit" in low:
        return "legal"
    if "complaint" in low or "ticket" in low:
        return "complaint"
    if "pension" in low or "madhu babu" in low or "mbpy" in low or "ssepd" in low:
        return "pension"
    return None


def jana_seva_supports_blurb(lang: str = "en") -> str:
    """Compact list of what this IVR can help with."""
    lang = lang if lang in ("en", "hi", "or") else "en"
    if lang == "hi":
        return (
            "मैं सुभद्रा, जाति, आय, निवास, बोनाफाइड प्रमाण पत्र, "
            "आधार, पैन, मतदाता पहचान, और शिकायत में मदद करती हूँ।"
        )
    if lang == "or":
        return (
            "ମୁଁ ସୁଭଦ୍ରା, ଜାତି, ଆୟ, ବାସସ୍ଥାନ, ବୋନାଫାଇଡ୍ ପ୍ରମାଣପତ୍ର, "
            "ଆଧାର, ପ୍ୟାନ୍, ଭୋଟର୍ ଆଇଡି, ଏବଂ ଅଭିଯୋଗରେ ସାହାଯ୍ୟ କରେ।"
        )
    return (
        "I support Subhadra, caste, income, residence, and bonafide certificates, "
        "Aadhaar, PAN, Voter ID, and complaints."
    )


def jana_seva_topic_followup_examples(lang: str = "en", topic: Optional[str] = None) -> str:
    """Example follow-up asks for the active topic, or generic examples."""
    lang = lang if lang in ("en", "hi", "or") else "en"
    key = _normalize_followup_topic(topic)
    if key and key in _TOPIC_FOLLOWUP_EXAMPLES:
        return _TOPIC_FOLLOWUP_EXAMPLES[key][lang]
    if lang == "hi":
        return "पात्रता, दस्तावेज़, आवेदन कैसे करें, शुल्क, या स्थिति"
    if lang == "or":
        return "ଯୋଗ୍ୟତା, ଦଲିଲ, କିପରି ଆବେଦନ, ଶୁଳ୍କ, କିମ୍ବା ସ୍ଥିତି"
    return "eligibility, documents, how to apply, fees, or status"


def jana_seva_post_answer_followup(
    lang: str = "en",
    topic: Optional[str] = None,
    *,
    full: bool = False,
) -> str:
    """Spoken after a normal AI answer.

    Default is short: invite + topic-specific examples only.
    Set full=True for supports + complaint/nav hints (menus / cold continue).
    """
    lang = lang if lang in ("en", "hi", "or") else "en"
    examples = jana_seva_topic_followup_examples(lang, topic)
    if lang == "hi":
        short = (
            f"क्या आप {examples} के बारे में भी जानना चाहेंगे? "
            "या आपका कोई और प्रश्न है?"
        )
        if not full:
            return short
        return (
            f"{short} {jana_seva_supports_blurb(lang)} "
            "शिकायत दर्ज या शिकायत स्थिति कहें, पिछले मेनू के लिए 0, "
            "एजेंट के लिए 9 दबाएँ, या 'बाय' कहें।"
        )
    if lang == "or":
        short = (
            f"ଆପଣ {examples} ବିଷୟରେ ମଧ୍ୟ ଜାଣିବାକୁ ଚାହାନ୍ତି କି? "
            "କିମ୍ବା ଆପଣଙ୍କ ଅନ୍ୟ କୌଣସି ପ୍ରଶ୍ନ ଅଛି କି?"
        )
        if not full:
            return short
        return (
            f"{short} {jana_seva_supports_blurb(lang)} "
            "ଅଭିଯୋଗ ପଞ୍ଜୀକରଣ କିମ୍ବା ଅଭିଯୋଗ ସ୍ଥିତି କୁହନ୍ତୁ, ପୂର୍ବ ମେନୁ ପାଇଁ 0, "
            "ଏଜେଣ୍ଟ ପାଇଁ 9 ଦବାନ୍ତୁ, କିମ୍ବା bye କୁହନ୍ତୁ।"
        )
    short = (
        f"Would you also like to know about {examples}? "
        "Or do you have another question?"
    )
    if not full:
        return short
    return (
        f"{short} {jana_seva_supports_blurb(lang)} "
        "Say register complaint or check complaint status, press 0 for the previous menu, "
        "press 9 for an agent, or say bye to end."
    )


def reply_already_offers_more(text: str) -> bool:
    """True when the reply already invites another query / next step / clarification."""
    raw = (text or "").strip()
    if not raw:
        return False
    # Already a question — do not stack another ask.
    if raw.endswith("?") or raw.endswith("؟") or raw.endswith("।?"):
        return True
    low = raw.lower()
    markers = (
        "anything else",
        "any other quer",
        "any other question",
        "another question",
        "do you have another",
        "would you also like",
        "would you like to know",
        "what would you like help with next",
        "what would you like to know",
        "how can i help you",
        "जानना चाहेंगे",
        "ଜାଣିବାକୁ ଚାହାନ୍ତି",
        "which service would you like",
        "which one shall we",
        "which one shall we talk",
        "shall we talk about",
        "which one would you like",
        "tell me which",
        "tell us which",
        "just tell us which",
        "tell us if",
        "tell me if",
        "tell me which one",
        "which category you need",
        "which one your notice",
        "which one you need",
        "which paper you need",
        "how else can i help",
        "what can i help you with today",
        "listed address",
        "jana seva kendra",
        "kalabuda",
        "kendrapara",
        "please describe the issue",
        "please describe the problem",
        "issue or problem you are experiencing",
        "please tell me your complaint",
        "please tell me your complaint ticket",
        "which ticket would you like",
        "rate your experience",
        "drop the call",
        "क्या आपका कोई और",
        "किसी और चीज़",
        "और कोई प्रश्न",
        "आप कैसे मदद",
        "मैं कैसे मदद",
        "समस्या बताएँ",
        "समस्या बताएं",
        "ଅନ୍ୟ କୌଣସି ପ୍ରଶ୍ନ",
        "ଆଉ କିଛି ସାହାଯ୍ୟ",
        "ସମସ୍ୟା ବର୍ଣ୍ଣନା",
        "କିପରି ସାହାଯ୍ୟ",
    )
    return any(m in low for m in markers)


# Sources that must not get an extra "another question?" tail.
_FOLLOWUP_SKIP_SOURCES = frozenset(
    {
        "human_agent",
        "feedback_prompt",
        "feedback_rating",
        "farewell",
        "farewell_skip_rating",
        "main_menu",
        "cancel",
        "stt_clarification",
        "stt_clarification_rejected",
        "stt_clarification_repeat",
        "stt_service_clarification",
        "confirmation_clarification",
        "confirmation_declined",
        "evidence_abstention",
        "abstention",
        "validation",
        "slm_mini_ivr_meta",
        "slm_meta",
        "slm_meta_repeat",
        "slm_service_overview",
        "off_topic",
    }
)


def ensure_post_answer_followup(
    text: str,
    lang: str = "en",
    *,
    source: str = "",
    topic: Optional[str] = None,
) -> str:
    """Append the standard other-query invite when the reply does not already offer one."""
    raw = (text or "").strip()
    if not raw:
        return text or ""
    if raw.startswith("__HUMAN_AGENT__"):
        return raw
    src = (source or "").strip().lower()
    if src in _FOLLOWUP_SKIP_SOURCES or src.startswith("slm_meta"):
        return raw
    if reply_already_offers_more(raw):
        return raw
    follow = jana_seva_post_answer_followup(lang, topic=topic)
    if not follow:
        return raw
    return f"{raw} {follow}"


def build_jana_seva_service_categories() -> Dict[str, Dict[str, str]]:
    """DTMF digit → menu machine category dict."""
    out: Dict[str, Dict[str, str]] = {}
    for digit, key, names in JANA_SEVA_DTMF_TOPICS:
        out[digit] = {
            "key": key,
            "label": names["en"],
            "description": names["en"],
            "intent": key,
        }
    return out


def build_jana_seva_ivr_service_items(document_id: str | None = None):
    """IVRServiceItem list for dynamic_config snapshots."""
    from services.ivr.dynamic_config import IVRServiceItem

    items = []
    for digit, key, names in JANA_SEVA_DTMF_TOPICS:
        items.append(
            IVRServiceItem(
                digit=digit,
                service_key=key,
                display_name=dict(names),
                description={"en": names["en"], "hi": names.get("hi", names["en"]), "or": names.get("or", names["en"])},
                intent_mapping=key,
                source_document_id=document_id,
                source_version="1.0",
                enabled=True,
            )
        )
    return items
