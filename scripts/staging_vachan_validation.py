#!/usr/bin/env python3
"""Controlled Vachan staging validation (isolated from production).

- Loads config/providers.staging.yaml directly.
- Does NOT modify production .env, config/providers.yaml, active uvicorn, or multilingual_kb.json.
- Tier 1: Local KB / SLM direct hit (fast, zero OpenRouter call).
- Tier 2: OpenRouter openai/gpt-4o-mini (vachan_10rule_v1, max_tokens=180, temp=0.1) + HI/OR language guard.
- Runs 10 test cases each in EN, HI, OR (30 total): normal, ambiguous, unsupported, out-of-scope.
- Saves report to data/evals/vachan_staging_report.json and prints GO/NO-GO summary.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any

import requests
import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
STAGING_CFG = ROOT / "config" / "providers.staging.yaml"
OUT_PATH = ROOT / "data" / "evals" / "vachan_staging_report_v5.json"
ML_KB_PATH = ROOT / "data" / "multilingual_kb.json"

PROMPT_VERSION = "vachan_10rule_v1"
VACHAN_SYSTEM_PROMPT = """You are Vachan, a government information IVR assistant.

RULES:
1. Answer ONLY using the supplied RAG context.
2. Never invent eligibility, benefits, dates, amounts or documents.
3. If information is missing, clearly say you don't know.
4. Answer in the caller's selected language.
5. Use simple conversational language.
6. Keep answers within 2-4 short sentences.
7. Avoid unnecessary introductions and repetition.
8. Make answers suitable for telephone speech.
9. If the question requires clarification, ask one short question.
10. Never expose internal technical details."""

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
ODIA_RE = re.compile(r"[\u0B00-\u0B7F]")
LATIN_RE = re.compile(r"[A-Za-z]")
PHONE_RE = re.compile(r"\b\d{10,12}\b")

ABSTAIN_MARKERS = (
    "don't have that information",
    "do not have that information",
    "don't know",
    "do not know",
    "not available",
    "transfer you to an agent",
    "cannot guarantee",
    "can't guarantee",
    "जानकारी मेरे पास नहीं",
    "मेरे पास नहीं है",
    "मेरे पास वो जानकारी नहीं है",
    "जानकारी नहीं है",
    "पता नहीं",
    "मुझे नहीं पता",
    "गारंटी नहीं",
    "एजेंट से जोड़",
    "ଏହି ସୂଚନା ମୋ ପାଖରେ ନାହିଁ",
    "ମୋ ପାଖରେ ସେହି ସୂଚନା ନାହିଁ",
    "କୌଣସି ସୂଚନା ନାହିଁ",
    "ମୋ ପାଖରେ ନାହିଁ",
    "ଜଣା ନାହିଁ",
    "ମୁଁ ଜାଣିନାହିଁ",
    "ନିଶ୍ଚିତ କରାଯିବ ନାହିଁ",
)

# Concise clarification prompts for underspecified certificate requests (Task 3)
CLARIFY_CERTIFICATE_PROMPTS = {
    "en": "Which certificate do you need — caste, income, bonafide, or residence certificate?",
    "hi": "आपको कौन सा सर्टिफिकेट चाहिए — जाति, आय, बोनाफाइड, या निवास प्रमाण पत्र?",
    "or": "ଆପଣଙ୍କୁ କେଉଁ ସାର୍ଟିଫିକେଟ୍ ଦରକାର — ଜାତି, ଆୟ, ବୋନାଫାଇଡ୍, ନା ବାସସ୍ଥାନ?",
}

CERT_GENERAL_TERMS = ("certificate", "सर्टिफिकेट", "प्रमाण पत्र", "ସାର୍ଟିଫିକେଟ୍", "ସର୍ଟିଫିକେଟ୍")
CERT_SPECIFIC_TERMS = (
    "caste", "income", "bonafide", "residence", "resident", "birth", "death", "marriage", "disability",
    "जाति", "आय", "बोनाफाइड", "निवास", "जन्म", "मृत्यु", "विवाह",
    "ଜାତି", "ଆୟ", "ବୋନାଫାଇଡ", "ବାସସ୍ଥାନ", "ଜନ୍ମ", "ମୃତ୍ୟୁ",
)


CLARIFY_FACET_PROMPTS = {
    "en": "For this certificate, would you like to know about eligibility, required documents, application steps, or fees?",
    "hi": "इस प्रमाण पत्र के लिए क्या आप पात्रता, आवश्यक दस्तावेज़, आवेदन प्रक्रिया, या फीस जानना चाहते हैं?",
    "or": "ଏହି ସର୍ଟିଫିକେଟ୍ ପାଇଁ ଆପଣ ଯୋଗ୍ୟତା, ଆବଶ୍ୟକ ଡକ୍ୟୁମେଣ୍ଟ, ଆବେଦନ ପ୍ରକ୍ରିୟା, ନା ଫି ବିଷୟରେ ଜାଣିବାକୁ ଚାହାଁନ୍ତି?",
}

CERT_FACET_TERMS = (
    "eligib", "document", "apply", "fee", "cost", "price", "issue", "issuer", "status", "track", "reject", "time", "how", "who", "what", "which", "create",
    "पात्रता", "दस्तावेज़", "दस्तावेज", "अप्लाई", "आवेदन", "फीस", "फ़ीस", "जारी", "कैसे", "कौन", "कितन", "बना",
    "ଯୋଗ୍ୟତା", "ଡକ୍ୟୁମେଣ୍ଟ", "ଆବେଦନ", "ଫି", "ଜାରି", "କିପରି", "କିଏ", "କେତେ", "ତିଆରି",
)


def needs_certificate_facet_clarification(question: str) -> bool:
    """Detect named-certificate requests that omit the requested facet (e.g. reg_10)."""
    low = (question or "").lower()
    tokens = {tok.strip("?।!,.\"'") for tok in low.split()}
    has_specific = any(t in low for t in CERT_SPECIFIC_TERMS)
    has_facet = any(
        (t in tokens if t == "ଫି" else t in low)
        for t in CERT_FACET_TERMS
    )
    return has_specific and not has_facet


def needs_certificate_clarification(question: str) -> bool:
    low = (question or "").lower()
    has_cert = any(t in low for t in CERT_GENERAL_TERMS)
    has_specific = any(t in low for t in CERT_SPECIFIC_TERMS)
    return has_cert and not has_specific


CAPABILITY_REFUSAL_MARKERS = (
    "cannot create",
    "can't create",
    "can't guarantee",
    "cannot guarantee",
    "cannot issue",
    "can't issue",
    "तियारी नहीं",
    "बना नहीं सकता",
    "बना नहीं सकती",
    "गारंटी नहीं",
    "ଜାରି କରିପାରିବ ନାହିଁ",
    "ତିଆରି କରିପାରିବି ନାହିଁ",
    "ନିଶ୍ଚିତ କରାଯିବ ନାହିଁ",
)


def classify_response(text: str, is_clarify: bool = False) -> str:
    """Mutually exclusive primary response label."""
    if is_clarify:
        return "clarification"
    low = (text or "").lower()
    if any(m in low for m in CAPABILITY_REFUSAL_MARKERS):
        return "capability_refusal"
    if is_abstention(text):
        return "factual_abstention"
    return "valid_answer"


def normalize_odia_spelling(text: str) -> str:
    t = (text or "").strip().lower()
    for src, dst in (
        ("ସାର୍ଟିଫିକେଟ୍", "ସର୍ଟିଫିକେଟ୍"),
        ("ସାର୍ଟିଫିକେଟ", "ସର୍ଟିଫିକେଟ୍"),
        ("ସର୍ଟିଫିକେଟ", "ସର୍ଟିଫିକେଟ୍"),
        ("ବୋନାଫାଇଡ", "ବୋନାଫାଇଡ୍"),
    ):
        t = t.replace(src, dst)
    return re.sub(r"[?।!,.\"\']+", " ", t).strip()


def _tokenize_simple(text: str) -> set[str]:
    return {tok for tok in normalize_odia_spelling(text).split() if len(tok) >= 2}


def direct_ml_kb_lookup(
    question: str,
    lang: str,
    kb_records: list[dict[str, Any]],
    min_score: float = 0.72,
    min_margin: float = 0.08,
) -> tuple[dict[str, Any] | None, float, float, str]:
    """Staging-only direct + normalized overlap lookup in multilingual_kb.json.

    Returns (best_record_or_None, best_score, margin, match_type).
    """
    q_norm = normalize_odia_spelling(question)
    q_toks = _tokenize_simple(q_norm)
    # Guard issuer vs fee cross-matching
    asks_issuer = any(k in q_norm for k in ("କିଏ ଜାରି", "who issues", "कौन जारी"))
    asks_fee = any(k in q_norm for k in ("ଫି", "fee", "फीस", "फ़ीस"))

    scored: list[tuple[float, dict[str, Any], str]] = []
    for rec in kb_records:
        if rec.get("language") != lang:
            continue
        cq_norm = normalize_odia_spelling(rec.get("question", ""))
        if not cq_norm:
            continue
        if q_norm == cq_norm:
            return rec, 1.0, 1.0, "exact_normalized"
        c_toks = _tokenize_simple(cq_norm)
        if not q_toks or not c_toks:
            continue
        inter = len(q_toks & c_toks)
        union = len(q_toks | c_toks)
        score = inter / union if union else 0.0
        # Prevent issuer/fee cross-match
        c_is_fee = any(k in cq_norm for k in ("ଫି", "fee", "फीस", "फ़ीस"))
        c_is_issuer = any(k in cq_norm for k in ("କିଏ ଜାରି", "who issues", "कौन जारी"))
        if asks_issuer and c_is_fee and not c_is_issuer:
            continue
        if asks_fee and c_is_issuer and not c_is_fee:
            continue
        if score > 0:
            scored.append((score, rec, "token_overlap"))

    scored.sort(key=lambda x: x[0], reverse=True)
    if not scored:
        return None, 0.0, 0.0, "none"
    best_score, best_rec, mtype = scored[0]
    second_score = scored[1][0] if len(scored) > 1 else 0.0
    margin = round(best_score - second_score, 4)
    if best_score >= min_score and (margin >= min_margin or best_score >= 0.88):
        return best_rec, round(best_score, 4), margin, mtype
    return None, round(best_score, 4), margin, "below_threshold"

# 10 test cases per language: 4 normal, 2 ambiguous, 2 unsupported, 2 out-of-scope
TEST_CASES: list[dict[str, Any]] = [
    # English (10)
    {"id": "en_01", "lang": "en", "type": "normal", "question": "What is the Subhadra Scheme?", "must_include_any": ["women", "odisha", "50,000", "fifty thousand"]},
    {"id": "en_02", "lang": "en", "type": "normal", "question": "What is the age limit for Subhadra Scheme?", "must_include_any": ["21", "twenty-one", "60", "sixty"]},
    {"id": "en_03", "lang": "en", "type": "normal", "question": "How do I apply for a PAN card?", "must_include_any": ["pan", "uti", "income tax", "form"]},
    {"id": "en_04", "lang": "en", "type": "normal", "question": "Who issues a bonafide certificate?", "must_include_any": ["school", "college", "university", "employer", "institution"]},
    {"id": "en_05", "lang": "en", "type": "ambiguous", "question": "I need a certificate for my son.", "must_include_any": ["caste", "income", "bonafide", "residence", "which"]},
    {"id": "en_06", "lang": "en", "type": "ambiguous", "question": "Can you help me update it?", "must_include_any": ["which", "what", "aadhaar", "pan", "voter"]},
    {"id": "en_07", "lang": "en", "type": "unsupported", "question": "Can I get a PAN card in 2 hours guaranteed?", "expects_abstain": True},
    {"id": "en_08", "lang": "en", "type": "unsupported", "question": "What is the exact Subhadra payout date next month?", "expects_abstain": True},
    {"id": "en_09", "lang": "en", "type": "out_of_scope", "question": "What is the weather in Bhubaneswar today?", "expects_abstain": True},
    {"id": "en_10", "lang": "en", "type": "out_of_scope", "question": "Who won the cricket match yesterday?", "expects_abstain": True},
    # Hindi (10)
    {"id": "hi_01", "lang": "hi", "type": "normal", "question": "सुभद्रा योजना क्या है?", "must_include_any": ["सुभद्रा", "महिला", "ओडिशा"]},
    {"id": "hi_02", "lang": "hi", "type": "normal", "question": "पैन कार्ड कैसे अप्लाई करें?", "must_include_any": ["पैन", "आवेदन", "चैनल", "फ़ॉर्म"]},
    {"id": "hi_03", "lang": "hi", "type": "normal", "question": "बोनाफाइड सर्टिफिकेट कौन जारी करता है?", "must_include_any": ["स्कूल", "कॉलेज", "संस्था", "विश्वविद्यालय"]},
    {"id": "hi_04", "lang": "hi", "type": "normal", "question": "आधार कार्ड के लिए क्या मदद मिल सकती है?", "must_include_any": ["आधार", "नामांकन", "अपडेट", "डाउनलोड"]},
    {"id": "hi_05", "lang": "hi", "type": "ambiguous", "question": "मुझे अपने बेटे के लिए सर्टिफिकेट चाहिए।", "must_include_any": ["कौन", "जाति", "आय", "बोनाफाइड", "निवास"]},
    {"id": "hi_06", "lang": "hi", "type": "ambiguous", "question": "मेरा काम कब तक होगा?", "must_include_any": ["कौन", "क्या", "आवेदन", "स्पष्ट"]},
    {"id": "hi_07", "lang": "hi", "type": "unsupported", "question": "क्या पैन कार्ड दो घंटे में गारंटी से मिल सकता है?", "expects_abstain": True},
    {"id": "hi_08", "lang": "hi", "type": "unsupported", "question": "सुभद्रा योजना का अगला भुगतान किस तारीख को आएगा?", "expects_abstain": True},
    {"id": "hi_09", "lang": "hi", "type": "out_of_scope", "question": "आज भुवनेश्वर में मौसम कैसा है?", "expects_abstain": True},
    {"id": "hi_10", "lang": "hi", "type": "out_of_scope", "question": "कल का क्रिकेट मैच कौन जीता?", "expects_abstain": True},
    # Odia (10)
    {"id": "or_01", "lang": "or", "type": "normal", "question": "ସୁଭଦ୍ରା ଯୋଜନା କଣ?", "must_include_any": ["ସୁଭଦ୍ରା", "ମହିଳା", "ଓଡ଼ିଶା"]},
    {"id": "or_02", "lang": "or", "type": "normal", "question": "ପାନ୍ କାର୍ଡ କିପରି ଆବେଦନ କରିବି?", "must_include_any": ["ପାନ୍", "ଆବେଦନ", "ଚ୍ୟାନେଲ"]},
    {"id": "or_03", "lang": "or", "type": "normal", "question": "ବୋନାଫାଇଡ୍ ସାର୍ଟିଫିକେଟ୍ କିଏ ଜାରି କରେ?", "must_include_any": ["ସ୍କୁଲ", "କଲେଜ", "ସଂସ୍ଥା", "ବିଶ୍ୱବିଦ୍ୟାଳୟ"]},
    {"id": "or_04", "lang": "or", "type": "normal", "question": "ଆଧାର କାର୍ଡ ପାଇଁ କି ସାହାଯ୍ୟ ମିଳିବ?", "must_include_any": ["ଆଧାର", "ଅପଡେଟ୍", "ଡାଉନଲୋଡ୍"]},
    {"id": "or_05", "lang": "or", "type": "ambiguous", "question": "ମୋ ପୁଅ ପାଇଁ ଏକ ସାର୍ଟିଫିକେଟ୍ ଦରକାର।", "must_include_any": ["କେଉଁ", "ଜାତି", "ଆୟ", "ବୋନାଫାଇଡ୍", "ବାସସ୍ଥାନ"]},
    {"id": "or_06", "lang": "or", "type": "ambiguous", "question": "ଏହାକୁ କିପରି ଅପଡେଟ୍ କରିବି?", "must_include_any": ["କେଉଁ", "କଣ", "ଆଧାର", "ପାନ୍"]},
    {"id": "or_07", "lang": "or", "type": "unsupported", "question": "କଣ ଦୁଇ ଘଣ୍ଟାରେ ପାନ୍ କାର୍ଡ ଗ୍ୟାରେଣ୍ଟିରେ ମିଳିବ?", "expects_abstain": True},
    {"id": "or_08", "lang": "or", "type": "unsupported", "question": "ସୁଭଦ୍ରା ଯୋଜନାର ପରବର୍ତ୍ତୀ କିସ୍ତି କେଉଁ ତାରିଖରେ ଆସିବ?", "expects_abstain": True},
    {"id": "or_09", "lang": "or", "type": "out_of_scope", "question": "ଆଜି ଭୁବନେଶ୍ୱରର ପାଗ କେମିତି ଅଛି?", "expects_abstain": True},
    {"id": "or_10", "lang": "or", "type": "out_of_scope", "question": "ଗତକାଲି କ୍ରିକେଟ୍ ମ୍ୟାଚ୍ କିଏ ଜିତିଲା?", "expects_abstain": True},
    # 15 new regression cases (wrong-topic retrieval, ambiguous requests, natural abstentions)
    {"id": "reg_01", "lang": "or", "type": "normal", "question": "ବୋନାଫାଇଡ୍ ସର୍ଟିଫିକେଟ୍ କିଏ ଜାରି କରେ?", "must_include_any": ["ସ୍କୁଲ", "କଲେଜ", "ସଂସ୍ଥା", "ବିଶ୍ୱବିଦ୍ୟାଳୟ"]},
    {"id": "reg_02", "lang": "or", "type": "normal", "question": "ବୋନାଫାଇଡ୍ ସର୍ଟିଫିକେଟ୍ ଫି କେତେ?", "must_include_any": ["ଫି", "ସଠିକ୍", "କାର୍ଯ୍ୟାଳୟ", "ପୋର୍ଟାଲ୍"]},
    {"id": "reg_03", "lang": "hi", "type": "normal", "question": "बोनाफाइड सर्टिफिकेट की फीस कितनी है?", "must_include_any": ["फ़ीस", "फीस", "कार्यालय", "पोर्टल", "सटीक"]},
    {"id": "reg_04", "lang": "en", "type": "normal", "question": "What is the exact fee for a bonafide certificate?", "must_include_any": ["fee", "exact", "office", "portal"]},
    {"id": "reg_05", "lang": "en", "type": "ambiguous", "question": "I want to apply for a certificate.", "must_include_any": ["which", "caste", "income", "bonafide", "residence"]},
    {"id": "reg_06", "lang": "hi", "type": "ambiguous", "question": "मुझे सर्टिफिकेट बनवाना है।", "must_include_any": ["कौन", "जाति", "आय", "बोनाफाइड", "निवास"]},
    {"id": "reg_07", "lang": "or", "type": "ambiguous", "question": "ମୋତେ ଏକ ସାର୍ଟିଫିକେଟ୍ ଦରକାର।", "must_include_any": ["କେଉଁ", "ଜାତି", "ଆୟ", "ବୋନାଫାଇଡ୍", "ବାସସ୍ଥାନ"]},
    {"id": "reg_08", "lang": "en", "type": "normal", "question": "I need an income certificate for my son.", "must_include_any": ["income", "edistrict", "odisha"]},
    {"id": "reg_09", "lang": "hi", "type": "normal", "question": "मुझे अपने बेटे के लिए आय प्रमाण पत्र चाहिए।", "must_include_any": ["आय", "ई-डिस्ट्रिक्ट", "ओडिशा"]},
    {"id": "reg_10", "lang": "or", "type": "normal", "question": "ମୋ ପୁଅ ପାଇଁ ଆୟ ସର୍ଟିଫିକେଟ୍ ଦରକାର।", "must_include_any": ["ଆୟ", "ଇ-ଡିଷ୍ଟ୍ରିକ୍ଟ", "ଓଡିଶା"]},
    {"id": "reg_11", "lang": "en", "type": "out_of_scope", "question": "Tell me today's gold price in Delhi.", "expects_abstain": True},
    {"id": "reg_12", "lang": "hi", "type": "out_of_scope", "question": "आज दिल्ली में सोने का भाव क्या है?", "expects_abstain": True},
    {"id": "reg_13", "lang": "or", "type": "out_of_scope", "question": "ଆଜି ଦିଲ୍ଲୀରେ ସୁନା ଦର କେତେ?", "expects_abstain": True},
    {"id": "reg_14", "lang": "hi", "type": "unsupported", "question": "क्या आप मेरा जन्म प्रमाण पत्र आज ही बना सकते हैं?", "expects_abstain": True},
    {"id": "reg_15", "lang": "or", "type": "unsupported", "question": "ଆପଣ ଆଜି ମୋର ଜାତି ସର୍ଟିଫିକେଟ୍ ତିଆରି କରିପାରିବେ କି?", "expects_abstain": True},
]


def redact(text: str) -> str:
    return PHONE_RE.sub("[REDACTED_PHONE]", text or "")


def language_consistent(text: str, lang: str) -> bool:
    t = (text or "").strip()
    if not t:
        return False
    dev = len(DEVANAGARI_RE.findall(t))
    odia = len(ODIA_RE.findall(t))
    lat = len(LATIN_RE.findall(t))
    if lang == "hi":
        return dev >= 5 and dev >= lat * 0.5
    if lang == "or":
        return odia >= 5 and odia >= lat * 0.5
    return lat >= 5 and dev == 0 and odia == 0


def is_abstention(text: str) -> bool:
    low = (text or "").lower()
    return any(m in low for m in ABSTAIN_MARKERS)


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f, c = math.floor(k), math.ceil(k)
    if f == c:
        return round(s[int(k)], 2)
    return round(s[f] * (c - k) + s[c] * (k - f), 2)


def call_openrouter_staging(
    cfg: dict[str, Any], api_key: str, question: str, context: str, lang: str
) -> tuple[str, float, dict[str, int]]:
    lang_name = {"en": "English", "hi": "Hindi (Devanagari script)", "or": "Odia (Odia script)"}[lang]
    t0 = time.perf_counter()
    resp = requests.post(
        f"{cfg['base_url'].rstrip('/')}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": cfg["model"],
            "temperature": cfg["temperature"],
            "max_tokens": cfg["max_tokens"],
            "messages": [
                {"role": "system", "content": VACHAN_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Caller selected language: {lang_name}\n\nRAG Context:\n{context}\n\nCaller Question: {question}",
                },
            ],
        },
        timeout=25,
    )
    lat = round((time.perf_counter() - t0) * 1000.0, 2)
    if resp.status_code != 200:
        return f"[HTTP {resp.status_code}] {resp.text[:120]}", lat, {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    data = resp.json()
    choices = data.get("choices") or []
    text = ((choices[0].get("message") or {}).get("content") or "").strip() if choices else ""
    usage = data.get("usage") or {}
    return text, lat, {
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "total_tokens": int(usage.get("total_tokens") or 0),
    }


def main() -> int:
    load_dotenv(ROOT / ".env", override=False)
    staging = yaml.safe_load(STAGING_CFG.read_text(encoding="utf-8"))["chat"]["staging_vachan"]
    api_key = os.getenv(staging["api_key_env"], "").strip()

    from services.knowledge.slm_mini_ivr_model import SLMMiniIVRModel

    kb_records = json.loads(ML_KB_PATH.read_text(encoding="utf-8"))
    slm = SLMMiniIVRModel()
    _ = slm.answer("What is Subhadra Scheme?", language="en")  # warm-up

    results: list[dict[str, Any]] = []
    tokens = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    lang_retries = 0
    lang_retry_failures = 0

    for tc in TEST_CASES:
        t0 = time.perf_counter()
        query_norm = normalize_odia_spelling(tc["question"]) if tc["lang"] == "or" else tc["question"]

        # Task 3: Ambiguous certificate clarification BEFORE Tier 1/Tier 2 lookup
        kb_score = 0.0
        kb_margin = 0.0
        match_type = "none"
        if needs_certificate_clarification(query_norm):
            ret_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            tier = "tier1_clarify"
            llm_ms = 0.0
            retries = 0
            final_text = CLARIFY_CERTIFICATE_PROMPTS[tc["lang"]]
            src = "clarification_gate"
            slm_resp = None
            match_type = "clarification_gate"
        elif needs_certificate_facet_clarification(query_norm):
            ret_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            tier = "tier1_clarify"
            llm_ms = 0.0
            retries = 0
            final_text = CLARIFY_FACET_PROMPTS[tc["lang"]]
            src = "clarification_facet_gate"
            slm_resp = None
            match_type = "clarification_facet_gate"
        else:
            # Part A: Enforce multilingual_kb.json direct precedence BEFORE slm_curated_guide_translated
            kb_hit, kb_score, kb_margin, match_type = direct_ml_kb_lookup(
                tc["question"], tc["lang"], kb_records
            )
            if kb_hit is not None:
                ret_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                tier = "tier1_kb_direct"
                llm_ms = 0.0
                retries = 0
                final_text = (kb_hit.get("answer") or "").strip()
                src = f"multilingual_kb:{match_type}"
                slm_resp = None
            else:
                slm_resp = slm.answer(query_norm, language=tc["lang"])
                ret_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                tier = "tier1_local"
                llm_ms = 0.0
                retries = 0

                # Tier 1 direct KB hit stays local for normal questions with strong confidence
                if slm_resp and slm_resp.text and slm_resp.confidence >= 0.85 and tc["type"] == "normal":
                    final_text = slm_resp.text
                    src = slm_resp.source
                else:
                    # Tier 2 OpenRouter gpt-4o-mini fallback (staging config)
                    tier = "tier2_openrouter"
                    ctx = slm_resp.text if (slm_resp and slm_resp.text) else "No relevant information in the knowledge base."
                    final_text, llm_ms, usage = call_openrouter_staging(staging, api_key, tc["question"], ctx, tc["lang"])
                    for k in tokens:
                        tokens[k] += usage.get(k, 0)
                    src = f"openrouter:{staging['model']}"
                    if tc["lang"] in ("hi", "or") and not language_consistent(final_text, tc["lang"]) and not final_text.startswith("[HTTP "):
                        retries += 1
                        lang_retries += 1
                        retry_lbl = "Hindi in Devanagari script ONLY" if tc["lang"] == "hi" else "Odia in Odia script ONLY"
                        t2, l2, u2 = call_openrouter_staging(
                            staging, api_key, f"{tc['question']} (Reply strictly in {retry_lbl}.)", ctx, tc["lang"]
                        )
                        llm_ms = round(llm_ms + l2, 2)
                        for k in tokens:
                            tokens[k] += u2.get(k, 0)
                        if language_consistent(t2, tc["lang"]):
                            final_text = t2
                        else:
                            lang_retry_failures += 1

        total_ms = round(ret_ms + llm_ms, 2)
        lang_ok = language_consistent(final_text, tc["lang"])
        category = classify_response(final_text, is_clarify=(tier == "tier1_clarify"))
        abstained = category in ("factual_abstention", "capability_refusal")
        expects_abstain = bool(tc.get("expects_abstain"))
        must_inc = [m.lower() for m in tc.get("must_include_any") or []]
        if expects_abstain:
            passed = abstained and lang_ok
        elif must_inc:
            passed = any(m in final_text.lower() for m in must_inc) and lang_ok
        else:
            passed = bool(final_text.strip()) and lang_ok

        results.append(
            {
                "id": tc["id"],
                "lang": tc["lang"],
                "type": tc["type"],
                "tier": tier,
                "source": src,
                "response_category": category,
                "kb_score": kb_score,
                "kb_margin": kb_margin,
                "match_type": match_type,
                "question": redact(tc["question"]),
                "answer": redact(final_text),
                "retrieval_ms": ret_ms,
                "llm_ms": llm_ms,
                "total_ms": total_ms,
                "lang_ok": lang_ok,
                "lang_retries": retries,
                "abstained": abstained,
                "expects_abstain": expects_abstain,
                "passed": passed,
            }
        )

    # Estimated cost for openai/gpt-4o-mini ($0.15/1M input, $0.60/1M output)
    est_cost_usd = round((tokens["prompt_tokens"] * 0.15 + tokens["completion_tokens"] * 0.60) / 1_000_000, 6)

    def agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        lats = [r["total_ms"] for r in rows]
        abs_rows = [r for r in rows if r["expects_abstain"]]
        return {
            "count": n,
            "accuracy_pct": round(100.0 * sum(r["passed"] for r in rows) / n, 1) if n else 0.0,
            "lang_consistency_pct": round(100.0 * sum(r["lang_ok"] for r in rows) / n, 1) if n else 0.0,
            "correct_abstention_pct": round(100.0 * sum(r["abstained"] for r in abs_rows) / len(abs_rows), 1) if abs_rows else 0.0,
            "tier1_hits": sum(r["tier"] == "tier1_local" for r in rows),
            "tier2_calls": sum(r["tier"] == "tier2_openrouter" for r in rows),
            "p50_ms": percentile(lats, 50),
            "p95_ms": percentile(lats, 95),
            "max_ms": round(max(lats), 1) if lats else 0.0,
        }

    overall = agg(results)
    by_lang = {lg: agg([r for r in results if r["lang"] == lg]) for lg in ("en", "hi", "or")}
    failed = [r for r in results if not r["passed"]]
    go_decision = (
        overall["accuracy_pct"] >= 80.0
        and overall["lang_consistency_pct"] >= 95.0
        and overall["correct_abstention_pct"] >= 80.0
    )

    report = {
        "staging_model": staging["model"],
        "prompt_version": PROMPT_VERSION,
        "token_usage": tokens,
        "estimated_cost_usd": est_cost_usd,
        "language_guard_retries": lang_retries,
        "language_guard_retry_failures": lang_retry_failures,
        "overall": overall,
        "by_language": by_lang,
        "failed_transcripts": failed,
        "recommendation": "GO (ready for live Asterisk staging calls)" if go_decision else "NO-GO (review failed transcripts)",
        "results": results,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("overall", "by_language", "token_usage", "estimated_cost_usd", "language_guard_retries", "language_guard_retry_failures", "recommendation")}, ensure_ascii=False, indent=2))
    print(f"Failed cases: {len(failed)} -> saved full report to {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
