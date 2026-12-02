"""Phase 3: Structured Knowledge Extraction, Conflict Detection & Multilingual Question Generation."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import uuid
from dataclasses import asdict, dataclass
from typing import Any, Callable, Optional

from services.knowledge.document_intelligence import ExtractedPage, extract_structured_facts

STRUCTURED_FACT_TYPES = (
    "service_overview",
    "eligibility",
    "age_criteria",
    "required_documents",
    "application_procedure",
    "online_application_url",
    "offline_application_location",
    "government_fees",
    "service_centre_charges",
    "processing_time",
    "application_validity",
    "renewal_procedure",
    "correction_procedure",
    "rejection_reasons",
    "grievance_procedure",
    "department_contact",
)


@dataclass
class StructuredKnowledgeFact:
    fact_id: str
    tenant_id: str
    service_code: str
    fact_type: str
    extracted_value: Optional[str]
    source_document: str
    page_number: int
    section: str
    original_evidence: str
    extraction_confidence: float
    verification_status: str = "pending"
    document_version: str = "1.0"
    conflict_flagged: bool = False


@dataclass
class GeneratedQuestion:
    question_id: str
    tenant_id: str
    service_code: str
    intent_type: str
    language: str
    question_text: str
    source_fact_id: str
    source_document: str
    page_number: int
    section: str


def check_ocr_readiness() -> dict[str, Any]:
    """Check whether Tesseract binary and eng/hin/ori language packs are installed."""
    binary = shutil.which("tesseract")
    if not binary:
        return {
            "tesseract_installed": False,
            "languages": {"eng": False, "hin": False, "ori": False},
            "install_hint": "brew install tesseract tesseract-lang",
        }
    try:
        out = subprocess.check_output([binary, "--list-langs"], text=True, stderr=subprocess.STDOUT)
        langs = {ln.strip() for ln in out.splitlines()[1:] if ln.strip()}
    except Exception:
        langs = set()
    return {
        "tesseract_installed": True,
        "languages": {"eng": "eng" in langs, "hin": "hin" in langs, "ori": "ori" in langs},
        "install_hint": "brew install tesseract-lang" if not {"eng", "hin", "ori"}.issubset(langs) else None,
    }


def _map_phase2_field(field_type: str, evidence: str) -> str:
    low = evidence.lower()
    if field_type == "fees":
        if any(k in low for k in ("service centre", "service center", "csc", "kendra charge")):
            return "service_centre_charges"
        return "government_fees"
    if field_type == "application_process":
        return "application_procedure"
    if field_type == "online_links":
        return "online_application_url"
    return field_type


def extract_structured_knowledge(
    *,
    tenant_id: str,
    service_code: str,
    filename: str,
    pages: list[ExtractedPage],
    document_version: str = "1.0",
    llm_json_fn: Optional[Callable[[str], str]] = None,
) -> list[StructuredKnowledgeFact]:
    """Extract source-backed structured facts with conflict detection and safe LLM JSON recovery."""
    raw_facts = extract_structured_facts(filename, pages)
    facts: list[StructuredKnowledgeFact] = []
    seen_fee_values: set[str] = set()

    for rf in raw_facts:
        mapped_type = _map_phase2_field(rf.field_type, rf.evidence)
        fact = StructuredKnowledgeFact(
            fact_id=str(uuid.uuid4()),
            tenant_id=tenant_id,
            service_code=service_code,
            fact_type=mapped_type,
            extracted_value=rf.value,
            source_document=filename,
            page_number=rf.page_number,
            section=rf.section,
            original_evidence=rf.evidence,
            extraction_confidence=rf.confidence,
            verification_status="pending",
            document_version=document_version,
        )
        if mapped_type == "government_fees":
            nums = re.findall(r"\d+", rf.value)
            if nums:
                seen_fee_values.add(nums[0])
        facts.append(fact)

    if len(seen_fee_values) > 1:
        for f in facts:
            if f.fact_type == "government_fees":
                f.conflict_flagged = True

    if llm_json_fn is not None:
        full_text = "\n".join(p.text for p in pages)[:2000]
        try:
            raw_json = llm_json_fn(full_text)
            parsed = json.loads(raw_json)
            if isinstance(parsed, dict):
                for ft, val in parsed.items():
                    if ft in STRUCTURED_FACT_TYPES and val and not any(f.fact_type == ft for f in facts):
                        facts.append(
                            StructuredKnowledgeFact(
                                fact_id=str(uuid.uuid4()),
                                tenant_id=tenant_id,
                                service_code=service_code,
                                fact_type=ft,
                                extracted_value=str(val),
                                source_document=filename,
                                page_number=1,
                                section=pages[0].section if pages else "Document",
                                original_evidence=str(val),
                                extraction_confidence=0.65,
                                verification_status="pending",
                                document_version=document_version,
                            )
                        )
        except Exception:
            pass  # Safe invalid-JSON recovery: keep deterministic facts

    return facts


_QUESTION_TEMPLATES: dict[str, dict[str, dict[str, str]]] = {
    "service_overview": {
        "WHAT": {
            "en": "What is {service}?",
            "hi": "{service} क्या है?",
            "or": "{service} କ'ଣ?",
            "hinglish": "{service} kya hai?",
        }
    },
    "eligibility": {
        "WHO": {
            "en": "Who is eligible for {service}?",
            "hi": "{service} के लिए कौन पात्र है?",
            "or": "{service} ପାଇଁ କିଏ ଯୋଗ୍ୟ?",
            "hinglish": "{service} ke liye kaun apply kar sakta hai?",
        }
    },
    "application_procedure": {
        "HOW": {
            "en": "How can I apply for {service}?",
            "hi": "{service} के लिए आवेदन कैसे करें?",
            "or": "{service} ପାଇଁ କିପରି ଆବେଦନ କରିବି?",
            "hinglish": "{service} ka application kaise karna hai?",
        }
    },
    "offline_application_location": {
        "WHERE": {
            "en": "Where can I apply for {service}?",
            "hi": "{service} के लिए कहाँ आवेदन करें?",
            "or": "{service} ପାଇଁ କେଉଁଠାରେ ଆବେଦନ କରିବି?",
            "hinglish": "{service} kahan se banega?",
        }
    },
    "government_fees": {
        "COST": {
            "en": "How much does {service} cost?",
            "hi": "{service} का शुल्क कितना है?",
            "or": "{service} ପାଇଁ କେତେ ଟଙ୍କା ଲାଗିବ?",
            "hinglish": "{service} mein kitna paisa lagega?",
        }
    },
    "required_documents": {
        "DOCUMENTS": {
            "en": "What documents are required for {service}?",
            "hi": "{service} के लिए कौन से दस्तावेज चाहिए?",
            "or": "{service} ପାଇଁ କେଉଁ ଡକ୍ୟୁମେଣ୍ଟ ଦରକାର?",
            "hinglish": "{service} ke liye kaun kaun se documents lagenge?",
        }
    },
    "processing_time": {
        "TIME": {
            "en": "How long does {service} processing take?",
            "hi": "{service} बनने में कितना समय लगता है?",
            "or": "{service} ହେବାକୁ କେତେ ଦିନ ଲାଗେ?",
            "hinglish": "{service} banne mein kitna time lagta hai?",
        }
    },
}


def generate_multilingual_questions(
    facts: list[StructuredKnowledgeFact],
    service_display_name: str,
) -> list[GeneratedQuestion]:
    """Generate deduplicated en/hi/or/hinglish questions only for supported extracted facts."""
    questions: list[GeneratedQuestion] = []
    seen_texts: set[str] = set()

    for fact in facts:
        if not fact.extracted_value:
            continue  # Never generate questions for missing/unsupported facts
        intent_map = _QUESTION_TEMPLATES.get(fact.fact_type)
        if not intent_map:
            continue
        for intent_type, lang_map in intent_map.items():
            for lang, tmpl in lang_map.items():
                q_text = tmpl.format(service=service_display_name).strip()
                norm = q_text.lower()
                if norm in seen_texts:
                    continue
                seen_texts.add(norm)
                questions.append(
                    GeneratedQuestion(
                        question_id=str(uuid.uuid4()),
                        tenant_id=fact.tenant_id,
                        service_code=fact.service_code,
                        intent_type=intent_type,
                        language=lang,
                        question_text=q_text,
                        source_fact_id=fact.fact_id,
                        source_document=fact.source_document,
                        page_number=fact.page_number,
                        section=fact.section,
                    )
                )
    return questions
