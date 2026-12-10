"""
Generalized, Domain-Agnostic Voice Scripts & Prompt Templates.
All domain-specific greetings, helpline names, and service topics are derived
dynamically from ingested guides/data via `services.ivr.dynamic_config`.
"""
import logging
from typing import Dict, Optional

logger = logging.getLogger(__name__)

# ── 1. Generic Fallback Welcome (used ONLY when no guide/data is ingested) ───
WELCOME_AND_LANGUAGE = (
    "Namaste! Welcome to Jana Seva Odisha Service Helpline. "
    "For English, press one. For Hindi, press two. For Odia, press three. "
    "To hear this menu again, press 0."
)

# ── 2. Jana Seva topic menus (fallback when dynamic snapshot is empty) ────────
SERVICE_MENUS: Dict[str, str] = {
    "en": (
        "For Subhadra Scheme, press 1. For Legal Documents, press 2. "
        "For Caste Certificate, press 3. For Income Certificate, press 4. "
        "For Residence Certificate, press 5. For Bonafide Certificate, press 6. "
        "For Aadhaar Card, press 7. For PAN Card, press 8. "
        "For Voter ID, say Voter ID. To register a complaint, say register complaint. "
        "To check complaint status, say check complaint status. "
        "Press 0 to go back to the previous menu, or 9 to speak to a representative."
    ),
    "hi": (
        "सुभद्रा योजना के लिए 1, कानूनी दस्तावेज़ के लिए 2, जाति प्रमाण पत्र के लिए 3, "
        "आय प्रमाण पत्र के लिए 4, निवास प्रमाण पत्र के लिए 5, बोनाफाइड के लिए 6, "
        "आधार के लिए 7, पैन के लिए 8 दबाएं। मतदाता पहचान के लिए 'मतदाता पहचान' कहें। "
        "शिकायत दर्ज के लिए 'शिकायत दर्ज' कहें, स्थिति के लिए 'शिकायत स्थिति' कहें। "
        "पिछले मेनू के लिए 0, प्रतिनिधि के लिए 9 दबाएँ।"
    ),
    "or": (
        "ସୁଭଦ୍ରା ଯୋଜନା ପାଇଁ 1, ଆଇନଗତ ଦଲିଲ ପାଇଁ 2, ଜାତି ପ୍ରମାଣପତ୍ର ପାଇଁ 3, "
        "ଆୟ ପ୍ରମାଣପତ୍ର ପାଇଁ 4, ବାସସ୍ଥାନ ପାଇଁ 5, ବୋନାଫାଇଡ୍ ପାଇଁ 6, "
        "ଆଧାର ପାଇଁ 7, ପ୍ୟାନ୍ ପାଇଁ 8 ଦବାନ୍ତୁ। ଭୋଟର୍ ଆଇଡି ପାଇଁ 'ଭୋଟର୍ ଆଇଡି' କୁହନ୍ତୁ। "
        "ଅଭିଯୋଗ ପଞ୍ଜୀକରଣ ପାଇଁ 'ଅଭିଯୋଗ ପଞ୍ଜୀକରଣ' କୁହନ୍ତୁ, ସ୍ଥିତି ପାଇଁ 'ଅଭିଯୋଗ ସ୍ଥିତି' କୁହନ୍ତୁ। "
        "ପୂର୍ବ ମେନୁ ପାଇଁ 0, ପ୍ରତିନିଧି ପାଇଁ 9 ଦବାନ୍ତୁ।"
    ),
}

# ── 3. Generic Service Names & Acknowledgements ──────────────────────────────
SERVICE_NAMES: Dict[str, Dict[str, str]] = {
    "general": {
        "en": "General Assistance",
        "hi": "सामान्य सहायता",
        "or": "ସାଧାରଣ ସହାୟତା",
    },
    "subhadra": {"en": "Subhadra Scheme", "hi": "सुभद्रा योजना", "or": "ସୁଭଦ୍ରା ଯୋଜନା"},
    "legal_documents": {"en": "Legal Documents", "hi": "कानूनी दस्तावेज़", "or": "ଆଇନଗତ ଦଲିଲ"},
    "caste_certificate": {"en": "Caste Certificate", "hi": "जाति प्रमाण पत्र", "or": "ଜାତି ପ୍ରମାଣପତ୍ର"},
    "income_certificate": {"en": "Income Certificate", "hi": "आय प्रमाण पत्र", "or": "ଆୟ ପ୍ରମାଣପତ୍ର"},
    "residence_certificate": {"en": "Residence Certificate", "hi": "निवास प्रमाण पत्र", "or": "ବାସସ୍ଥାନ ପ୍ରମାଣପତ୍ର"},
    "bonafide_certificate": {"en": "Bonafide Certificate", "hi": "बोनाफाइड प्रमाण पत्र", "or": "ବୋନାଫାଇଡ୍ ପ୍ରମାଣପତ୍ର"},
    "aadhaar": {"en": "Aadhaar Card", "hi": "आधार कार्ड", "or": "ଆଧାର କାର୍ଡ"},
    "pan": {"en": "PAN Card", "hi": "पैन कार्ड", "or": "ପ୍ୟାନ୍ କାର୍ଡ"},
    "voter": {"en": "Voter ID", "hi": "मतदाता पहचान पत्र", "or": "ଭୋଟର୍ ଆଇଡି"},
    "voter_id": {"en": "Voter ID", "hi": "मतदाता पहचान पत्र", "or": "ଭୋଟର୍ ଆଇଡି"},
}

SERVICE_ACKS: Dict[str, str] = {
    "en": (
        "Sure, I can help you with {service_name}. "
        "You can ask about how to apply, required documents, fees or timeline, or status. "
        "For the previous menu, press 0 or say go back to previous menu. "
        "What do you need?"
    ),
    "hi": (
        "जी बिल्कुल, मैं आपकी {service_name} में मदद कर सकती हूँ। "
        "आप आवेदन कैसे करें, जरूरी दस्तावेज़, शुल्क या समय, या स्थिति के बारे में पूछ सकते हैं। "
        "आपको क्या चाहिए?"
    ),
    "or": (
        "ନିଶ୍ଚୟ, ମୁଁ ଆପଣଙ୍କୁ {service_name} ରେ ସାହାଯ୍ୟ କରିପାରିବି। "
        "ଆପଣ କିପରି ଆବେଦନ କରିବେ, ଆବଶ୍ୟକ ଦଲିଲ, ଫି କିମ୍ବା ସମୟ, କିମ୍ବା ସ୍ଥିତି ବିଷୟରେ ପଚାରିପାରିବେ। "
        "ଆପଣଙ୍କୁ କଣ ଦରକାର?"
    ),
}

# ── 4. Generic Error, Timeout & Transfer Prompts ─────────────────────────────
INVALID_INPUT: Dict[str, str] = {
    "en": "Sorry, that was an invalid choice. Please try again.",
    "hi": "क्षमा करें, यह गलत विकल्प है। कृपया फिर से प्रयास करें।",
    "or": "କ୍ଷମା କରିବେ, ଏହା ଭୁଲ ବିକଳ୍ପ ଅଟେ। ଦୟାକରି ପୁଣି ଚେଷ୍ଟା କରନ୍ତୁ।",
}

TIMEOUT_PROMPTS: Dict[str, str] = {
    "en": "I didn't hear your response. Please go ahead and ask your question.",
    "hi": "मुझे आपकी आवाज़ नहीं मिली। कृपया अपना प्रश्न पूछें।",
    "or": "ମୁଁ ଆପଣଙ୍କ ଉତ୍ତର ଶୁଣିପାରିଲି ନାହିଁ। ଦୟାକରି ଆପଣଙ୍କ ପ୍ରଶ୍ନ ପଚାରନ୍ତୁ।",
}

MAX_RETRIES_EXCEEDED: Dict[str, str] = {
    "en": "Connecting you directly to our support assistant. Please stay on the line.",
    "hi": "मैं आपको सीधे हमारे सहायक से जोड़ रही हूँ। कृपया लाइन पर बने रहें।",
    "or": "ମୁଁ ଆପଣଙ୍କୁ ସିଧା ସହାୟକ ଟିମ୍ ସହିତ ଯୋଡୁଛି। ଦୟାକରି ଲାଇନରେ ରୁହନ୍ତୁ।",
}

HUMAN_TRANSFER: Dict[str, str] = {
    "en": "Please wait. Connecting your call to a representative now. Please stay on the line.",
    "hi": "कृपया प्रतीक्षा करें। आपकी कॉल अभी प्रतिनिधि को ट्रांसफर की जा रही है। कृपया लाइन पर बने रहें।",
    "or": "ଦୟାକରି ଅପେକ୍ଷା କରନ୍ତୁ। ଆପଣଙ୍କ କଲ୍ ବର୍ତ୍ତମାନ ପ୍ରତିନିଧିଙ୍କୁ ଟ୍ରାନ୍ସଫର କରାଯାଉଛି। ଦୟାକରି ଲାଇନରେ ରୁହନ୍ତୁ।",
}

# ── 5. Language Selection ────────────────────────────────────────────────────
LANGUAGE_CONFIRMATION: Dict[str, str] = {
    "en": "You have selected English.",
    "hi": "आपने हिंदी चुनी है।",
    "or": "ଆପଣ ଓଡ଼ିଆ ଚୟନ କରିଛନ୍ତି।",
}

# Longer capability blurb kept for system prompt / spoken help (not played after language pick).
LANGUAGE_CAPABILITY_BLURB: Dict[str, str] = {
    "en": (
        "I can help with Subhadra Scheme, Legal Documents, Caste, Income, Residence, "
        "and Bonafide certificates, Aadhaar, PAN, Voter ID, and registering or checking a complaint. "
        "Please tell me how I can help."
    ),
    "hi": (
        "मैं सुभद्रा योजना, कानूनी दस्तावेज़, जाति, आय, निवास, बोनाफाइड प्रमाण पत्र, "
        "आधार, पैन, मतदाता पहचान, और शिकायत दर्ज करने या स्थिति जाँचने में मदद कर सकती हूँ। "
        "कृपया बताइए मैं कैसे मदद करूँ।"
    ),
    "or": (
        "ମୁଁ ସୁଭଦ୍ରା ଯୋଜନା, ଆଇନଗତ ଦଲିଲ, ଜାତି, ଆୟ, ବାସସ୍ଥାନ, ବୋନାଫାଇଡ୍ ପ୍ରମାଣପତ୍ର, "
        "ଆଧାର, ପ୍ୟାନ୍, ଭୋଟର୍ ଆଇଡି, ଏବଂ ଅଭିଯୋଗ ପଞ୍ଜୀକରଣ କିମ୍ବା ସ୍ଥିତି ଯାଞ୍ଚରେ ସାହାଯ୍ୟ କରିପାରିବି। "
        "ଦୟାକରି କୁହନ୍ତୁ ମୁଁ କିପରି ସାହାଯ୍ୟ କରିବି।"
    ),
}

SATISFACTION_PROMPT: Dict[str, str] = {
    "en": (
        "Before we end, please rate your experience from 1 to 5 on the keypad. "
        "To skip the rating, say skip. To go back to the previous menu, press 0."
    ),
    "hi": (
        "कॉल समाप्त करने से पहले कृपया कीपैड पर 1 से 5 तक अपना अनुभव रेट करें। "
        "रेटिंग छोड़ने के लिए 'स्किप' कहें। पिछले मेनू के लिए 0 दबाएँ।"
    ),
    "or": (
        "କଲ୍ ଶେଷ କରିବା ପୂର୍ବରୁ ଦୟାକରି କିପ୍ୟାଡ୍ ରେ ୧ ରୁ ୫ ମଧ୍ୟରେ ଆପଣଙ୍କ ଅଭିଜ୍ଞତା ରେଟ୍ କରନ୍ତୁ। "
        "ରେଟିଂ ଛାଡ଼ିବାକୁ 'skip' କୁହନ୍ତୁ। ପୂର୍ବ ମେନୁ ପାଇଁ 0 ଦବାନ୍ତୁ।"
    ),
}

LANGUAGE_INVALID: Dict[str, str] = {
    "en": "Invalid selection. Please press one for English, two for Hindi, or three for Odia.",
    "hi": "गलत विकल्प। कृपया अंग्रेज़ी के लिए 1, हिंदी के लिए 2 या ओड़िया के लिए 3 दबाएँ।",
    "or": "ଭୁଲ ବିକଳ୍ପ। ଇଂରାଜୀ ପାଇଁ ୧, ହିନ୍ଦୀ ପାଇଁ ୨ କିମ୍ବା ଓଡ଼ିଆ ପାଇଁ ୩ ଦବାନ୍ତୁ।",
}

# ── 6. Conversation Continuation ─────────────────────────────────────────────
CONTINUE_CONVERSATION: Dict[str, str] = {
    "en": "Is there anything else I can help you with?",
    "hi": "क्या मैं आपकी किसी और चीज़ में मदद कर सकती हूँ?",
    "or": "ମୁଁ ଆପଣଙ୍କୁ ଆଉ କିଛି ସାହାଯ୍ୟ କରିପାରିବି କି?",
}

RETURN_TO_MENU: Dict[str, str] = {
    "en": "Going back to the previous menu. Here are the options again.",
    "hi": "पिछले मेनू पर वापस जा रहे हैं। विकल्प फिर से सुनिए।",
    "or": "ପୂର୍ବ ମେନୁକୁ ଫେରୁଛି। ବିକଳ୍ପଗୁଡ଼ିକ ପୁଣି ଶୁଣନ୍ତୁ।",
}

RETURN_TO_LANGUAGE_MENU: Dict[str, str] = {
    "en": "Going back to the language menu. Here are the options again.",
    "hi": "भाषा मेनू पर वापस जा रहे हैं। विकल्प फिर से सुनिए।",
    "or": "ଭାଷା ମେନୁକୁ ଫେରୁଛି। ବିକଳ୍ପଗୁଡ଼ିକ ପୁଣି ଶୁଣନ୍ତୁ।",
}

NO_PREVIOUS_MENU: Dict[str, str] = {
    "en": (
        "There is no earlier menu from here — you are already at the first menu, "
        "the language menu. Here are the options again."
    ),
    "hi": (
        "यहाँ से कोई और पिछला मेनू नहीं है — आप पहले मेनू, यानी भाषा मेनू पर ही हैं। "
        "विकल्प फिर से सुनिए।"
    ),
    "or": (
        "ଏଠାରୁ ଆଉ କୌଣସି ପୂର୍ବ ମେନୁ ନାହିଁ — ଆପଣ ପ୍ରଥମ ମେନୁ, ଅର୍ଥାତ୍ ଭାଷା ମେନୁରେ ଅଛନ୍ତି। "
        "ବିକଳ୍ପଗୁଡ଼ିକ ପୁଣି ଶୁଣନ୍ତୁ।"
    ),
}

HELP_MENU_INTRO: Dict[str, str] = {
    "en": "Sure — here is what I can help with. Listen to the service menu.",
    "hi": "ज़रूर — मैं इनमें मदद कर सकती हूँ। सेवा मेनू सुनिए।",
    "or": "ନିଶ୍ଚୟ — ମୁଁ ଏହି ସେବାରେ ସାହାଯ୍ୟ କରିପାରିବି। ସେବା ମେନୁ ଶୁଣନ୍ତୁ।",
}


def _service_menu_text(language: str = "en") -> str:
    """Full spoken service menu for the selected language."""
    lang = (language or "en").strip().lower()
    if lang not in ("en", "hi", "or"):
        lang = "en"
    try:
        from services.ivr.jana_seva_topics import jana_seva_service_menus

        snap = (jana_seva_service_menus() or {}).get(lang, "")
        if len(str(snap).strip()) >= 10:
            return str(snap).strip()
    except Exception:
        pass
    return SERVICE_MENUS.get(lang, SERVICE_MENUS["en"])


def spoken_main_menu_reply(language: str = "en") -> str:
    """Voice/text reply when caller asks to return to the previous/main menu."""
    lang = (language or "en").strip().lower()
    if lang not in ("en", "hi", "or"):
        lang = "en"
    intro = RETURN_TO_MENU.get(lang, RETURN_TO_MENU["en"])
    return f"{intro} {_service_menu_text(lang)}".strip()


def spoken_repeat_menu_reply(language: str = "en") -> str:
    """Voice/text reply when caller asks to hear the menu/options again."""
    lang = (language or "en").strip().lower()
    if lang not in ("en", "hi", "or"):
        lang = "en"
    intro = REPEAT_PROMPT.get(lang, REPEAT_PROMPT["en"])
    return f"{intro} {_service_menu_text(lang)}".strip()


def spoken_help_menu_reply(language: str = "en") -> str:
    """Voice/text reply for 'what can you do' / help."""
    lang = (language or "en").strip().lower()
    if lang not in ("en", "hi", "or"):
        lang = "en"
    intro = HELP_MENU_INTRO.get(lang, HELP_MENU_INTRO["en"])
    return f"{intro} {_service_menu_text(lang)}".strip()


def spoken_no_previous_menu_reply(language: str = "en") -> str:
    """When caller asks to go back but is already at the root language menu."""
    lang = (language or "en").strip().lower()
    if lang not in ("en", "hi", "or"):
        lang = "en"
    intro = NO_PREVIOUS_MENU.get(lang, NO_PREVIOUS_MENU["en"])
    # Language menu copy from welcome (digit choices).
    lang_menu = {
        "en": "For English, press 1. For Hindi, press 2. For Odia, press 3. To hear this again, press 0.",
        "hi": "अंग्रेज़ी के लिए 1, हिंदी के लिए 2, ओड़िया के लिए 3 दबाएँ। दोबारा सुनने के लिए 0 दबाएँ।",
        "or": "ଇଂରାଜୀ ପାଇଁ 1, ହିନ୍ଦୀ ପାଇଁ 2, ଓଡ଼ିଆ ପାଇଁ 3 ଦବାନ୍ତୁ। ପୁଣି ଶୁଣିବା ପାଇଁ 0 ଦବାନ୍ତୁ।",
    }
    return f"{intro} {lang_menu.get(lang, lang_menu['en'])}".strip()


# ── 7. Global Navigation ─────────────────────────────────────────────────────
REPEAT_PROMPT: Dict[str, str] = {
    "en": "Certainly. Let me repeat that.",
    "hi": "ज़रूर, मैं इसे दोबारा बताती हूँ।",
    "or": "ନିଶ୍ଚୟ, ମୁଁ ପୁଣିଥରେ କହୁଛି।",
}

CLARIFICATION_PROMPT: Dict[str, str] = {
    "en": "I'm sorry, I didn't fully understand. Could you explain that another way?",
    "hi": "क्षमा करें, मैं पूरी तरह समझ नहीं पाई। क्या आप इसे दूसरे तरीके से बता सकते हैं?",
    "or": "କ୍ଷମା କରିବେ, ମୁଁ ଠିକ୍ ଭାବରେ ବୁଝିପାରିଲି ନାହିଁ। ଆପଣ ଆଉ ଥରେ ବୁଝାଇପାରିବେ କି?",
}

CANCEL_CONFIRMATION: Dict[str, str] = {
    "en": "Do you want to cancel the current operation?",
    "hi": "क्या आप वर्तमान प्रक्रिया रद्द करना चाहते हैं?",
    "or": "ଆପଣ ବର୍ତ୍ତମାନର ପ୍ରକ୍ରିୟା ବାତିଲ କରିବାକୁ ଚାହୁଁଛନ୍ତି କି?",
}

# ── 8. Complaint Workflows ───────────────────────────────────────────────────
COMPLAINT_START: Dict[str, str] = {
    "en": "I can help you register a complaint. Shall we proceed?",
    "hi": "मैं आपकी शिकायत दर्ज करने में मदद कर सकती हूँ। क्या हम आगे बढ़ें?",
    "or": "ମୁଁ ଆପଣଙ୍କ ଅଭିଯୋଗ ପଞ୍ଜୀକରଣରେ ସାହାଯ୍ୟ କରିପାରିବି। ଆମେ ଆଗକୁ ବଢ଼ିବା କି?",
}

COMPLAINT_CONFIRM: Dict[str, str] = {
    "en": "Please confirm that the information you provided is correct before submission.",
    "hi": "कृपया जमा करने से पहले पुष्टि करें कि आपके द्वारा दी गई जानकारी सही है।",
    "or": "ଦାଖଲ କରିବା ପୂର୍ବରୁ ଆପଣ ଦେଇଥିବା ସୂଚନା ଠିକ୍ ଅଛି ବୋଲି ନିଶ୍ଚିତ କରନ୍ତୁ।",
}


def get_voice_prompt(
    prompts: Dict[str, str],
    language: str,
    **kwargs,
) -> str:
    """Get a localized voice prompt with safe fallback and formatting-error logging."""
    lang = language if language in ("en", "hi", "or") else "en"
    template = prompts.get(lang, prompts["en"])
    if not kwargs:
        return template
    try:
        return template.format(**kwargs)
    except (KeyError, ValueError) as exc:
        logger.warning(f"[IVR Prompts] Formatting error for lang={lang!r}: {exc}")
        return template


def get_service_ack_prompt(
    language: str,
    service_key: str,
    display_name: Optional[str] = None,
) -> str:
    """Returns a natural, generalized acknowledgement prompt in the selected language."""
    lang = language if language in ("en", "hi", "or") else "en"
    if display_name and display_name.strip():
        service_name = display_name.strip()
    else:
        names = SERVICE_NAMES.get(service_key, {})
        fallback = (service_key or "General Assistance").replace("_", " ").strip().title()
        service_name = names.get(lang, names.get("en", fallback or "General Assistance"))
    template = SERVICE_ACKS.get(lang, SERVICE_ACKS["en"])
    return template.format(service_name=service_name)
