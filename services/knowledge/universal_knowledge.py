"""Universal Multi-Domain Knowledge Extraction & Question Generation Engine."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

from services.knowledge import domain_packs
from services.knowledge.document_intelligence import ExtractedPage, detect_document_language


@dataclass
class DomainSchema:
    category: str
    keywords: tuple[str, ...]
    field_rules: list[tuple[str, str]]
    default_subject: str = "service"


@dataclass
class UniversalStructuredFact:
    fact_id: str
    tenant_id: str
    category: str
    subcategory: Optional[str]
    subject_code: str
    fact_type: str
    extracted_value: Optional[str]
    source_document: str
    page_number: int
    section: str
    original_evidence: str
    extraction_confidence: float
    is_inferred: bool = False
    verification_status: str = "pending"
    document_version: str = "1.0"
    conflict_flagged: bool = False
    attributes_json: dict[str, Any] = field(default_factory=dict)


@dataclass
class UniversalQuestion:
    question_id: str
    tenant_id: str
    category: str
    subject_code: str
    intent_type: str
    language: str
    question_text: str
    source_fact_id: str
    source_document: str
    page_number: int
    section: str


_DOMAIN_REGISTRY: dict[str, DomainSchema] = {}


def register_domain_schema(schema: DomainSchema) -> None:
    """Register or override a domain extraction schema at runtime without code changes."""
    _DOMAIN_REGISTRY[schema.category.lower()] = schema


def get_domain_schema(category: str) -> DomainSchema:
    """Return registered schema or an auto-generated generic schema for custom categories."""
    key = (category or "general").strip().lower()
    if key in _DOMAIN_REGISTRY:
        return _DOMAIN_REGISTRY[key]
    return DomainSchema(
        category=key,
        keywords=(key,),
        field_rules=[
            ("overview", r"(overview|about|summary|introduction|what is)"),
            ("eligibility", r"(eligib|who can|qualif|criteria|पात्र|ଯୋଗ୍ୟ)"),
            ("pricing_or_fees", r"(price|cost|fee|charge|rs\.?|₹|inr|\$|शुल्क|ଟଙ୍କା)"),
            ("requirements", r"(require|document|needed|must have|दस्तावेज|ଡକ୍ୟୁମେଣ୍ଟ)"),
            ("procedure", r"(step\s*\d+|how to|process|procedure|apply|आवेदन|ଆବେଦନ)"),
            ("availability_or_time", r"(hours|timing|within \d+ days|delivery|sla|समय|ଦିନ)"),
            ("contact", r"(contact|support|helpline|email|phone|http)"),
        ],
        default_subject=key.replace("_", " "),
    )


# Pre-register core domain schemas (extensible at runtime via register_domain_schema)
for _schema in (
    DomainSchema(
        category="government",
        keywords=("government", "scheme", "certificate", "yojana", "caste", "income"),
        field_rules=[
            ("eligibility", r"(eligib|who can apply|resident of|age\s+\d+|पात्र|ଯୋଗ୍ୟ)"),
            ("required_documents", r"(required document|documents required|aadhaar|ror|patta|दस्तावेज|ଡକ୍ୟୁମେଣ୍ଟ)"),
            ("pricing_or_fees", r"(fee|fees|charge|rs\.?|₹|inr|शुल्क|ଟଙ୍କା)"),
            ("procedure", r"(step\s*\d+|how to apply|apply online|procedure|आवेदन|ଆବେଦନ)"),
            ("availability_or_time", r"(processing time|within \d+ days|working days|समय|ଦିନ)"),
        ],
    ),
    DomainSchema(
        category="banking",
        keywords=("bank", "loan", "interest rate", "account", "emi", "repayment", "kyc", "ifsc"),
        field_rules=[
            ("interest_rates", r"(interest rate|\d+(?:\.\d+)?%\s*(?:p\.a\.|per annum)?|apr)"),
            ("pricing_or_fees", r"(processing fee|charge|penalty|rs\.?|₹|inr)"),
            ("eligibility", r"(eligib|credit score|cibil|salaried|age\s+\d+)"),
            ("repayment", r"(repayment|tenure|emi|months|years)"),
            ("required_documents", r"(kyc|pan|aadhaar|bank statement|salary slip|document)"),
        ],
    ),
    DomainSchema(
        category="ecommerce",
        keywords=("product", "shipping", "delivery", "return policy", "refund", "warranty", "order"),
        field_rules=[
            ("pricing_or_fees", r"(price|mrp|shipping fee|rs\.?|₹|\$)"),
            ("returns_and_refunds", r"(return|refund|exchange|within \d+ days)"),
            ("warranty", r"(warranty|guarantee|\d+\s*year|\d+\s*month)"),
            ("availability_or_time", r"(delivery|dispatch|ships in|\d+\s*business days)"),
        ],
    ),
    DomainSchema(
        category="healthcare",
        keywords=("hospital", "clinic", "doctor", "appointment", "opd", "insurance", "consultation"),
        field_rules=[
            ("pricing_or_fees", r"(consultation fee|charge|rs\.?|₹)"),
            ("availability_or_time", r"(opd hours|timing|appointment|am|pm)"),
            ("insurance_coverage", r"(insurance|cashless|mediclaim|coverage)"),
            ("procedure", r"(appointment|book|walk-in|emergency)"),
        ],
    ),
):
    register_domain_schema(_schema)


def classify_universal_document(
    pages: list[ExtractedPage],
    explicit_category: Optional[str] = None,
) -> dict[str, Any]:
    """Dynamically classify document category, language, and confidence."""
    full_text = "\n".join(p.text for p in pages)
    lower = full_text.lower()
    lang = detect_document_language(full_text)

    if explicit_category:
        return {
            "category": explicit_category.strip().lower(),
            "language": lang,
            "confidence": 0.95,
            "requires_confirmation": False,
        }

    best_cat: Optional[str] = None
    best_hits = 0
    for cat, schema in _DOMAIN_REGISTRY.items():
        keywords = tuple(schema.keywords) + domain_packs.domain_schema_keywords(cat, all_packs=True)
        hits = sum(1 for kw in keywords if kw in lower)
        if hits > best_hits:
            best_hits = hits
            best_cat = cat

    if best_cat and best_hits >= 1:
        conf = min(0.95, 0.55 + 0.15 * best_hits)
        return {
            "category": best_cat,
            "language": lang,
            "confidence": conf,
            "requires_confirmation": conf < 0.5,
        }

    return {
        "category": "general",
        "language": lang,
        "confidence": 0.25,
        "requires_confirmation": True,
    }


def extract_universal_facts(
    *,
    tenant_id: str,
    category: str,
    subject_code: str,
    filename: str,
    pages: list[ExtractedPage],
    subcategory: Optional[str] = None,
    document_version: str = "1.0",
) -> list[UniversalStructuredFact]:
    """Extract structured facts using the configurable DomainSchema for any category."""
    schema = get_domain_schema(category)
    facts: list[UniversalStructuredFact] = []

    for page in pages:
        sentences = re.split(r"(?<=[.!?।])\s+|\n+", page.text)
        for sent in sentences:
            s = sent.strip()
            if len(s) < 10:
                continue
            for field_type, pattern in schema.field_rules:
                if re.search(pattern, s, re.I):
                    facts.append(
                        UniversalStructuredFact(
                            fact_id=str(uuid.uuid4()),
                            tenant_id=tenant_id,
                            category=schema.category,
                            subcategory=subcategory,
                            subject_code=subject_code,
                            fact_type=field_type,
                            extracted_value=s,
                            source_document=filename,
                            page_number=page.page_number,
                            section=page.section,
                            original_evidence=s,
                            extraction_confidence=0.85,
                            is_inferred=False,
                            verification_status="pending",
                            document_version=document_version,
                        )
                    )
                    break
    return facts


_UNIVERSAL_TEMPLATES: dict[str, dict[str, dict[str, str]]] = {
    "overview": {
        "WHAT": {
            "en": "What is {subject}?",
            "hi": "{subject} क्या है?",
            "or": "{subject} କ'ଣ?",
            "hinglish": "{subject} kya hai?",
        }
    },
    "eligibility": {
        "WHO": {
            "en": "Who is eligible for {subject}?",
            "hi": "{subject} के लिए कौन पात्र है?",
            "or": "{subject} ପାଇଁ କିଏ ଯୋଗ୍ୟ?",
            "hinglish": "{subject} ke liye kaun eligible hai?",
        }
    },
    "pricing_or_fees": {
        "COST": {
            "en": "How much does {subject} cost?",
            "hi": "{subject} का शुल्क कितना है?",
            "or": "{subject} ପାଇଁ କେତେ ଟଙ୍କା ଲାଗିବ?",
            "hinglish": "{subject} ka kitna paisa lagega?",
        }
    },
    "interest_rates": {
        "COST": {
            "en": "What is the interest rate for {subject}?",
            "hi": "{subject} की ब्याज दर क्या है?",
            "or": "{subject} ର ସୁଧ ହାର କେତେ?",
            "hinglish": "{subject} ka interest rate kya hai?",
        }
    },
    "returns_and_refunds": {
        "POLICY": {
            "en": "What is the return and refund policy for {subject}?",
            "hi": "{subject} की रिटर्न और रिफंड नीति क्या है?",
            "or": "{subject} ର ରିଟର୍ଣ୍ଣ ଏବଂ ରିଫଣ୍ଡ ନିୟମ କ'ଣ?",
            "hinglish": "{subject} ka return aur refund policy kya hai?",
        }
    },
    "procedure": {
        "HOW": {
            "en": "How does {subject} work?",
            "hi": "{subject} की प्रक्रिया क्या है?",
            "or": "{subject} ର ପ୍ରକ୍ରିୟା କ'ଣ?",
            "hinglish": "{subject} kaise kaam karta hai?",
        }
    },
    "required_documents": {
        "DOCUMENTS": {
            "en": "What documents are required for {subject}?",
            "hi": "{subject} के लिए कौन से दस्तावेज चाहिए?",
            "or": "{subject} ପାଇଁ କେଉଁ ଡକ୍ୟୁମେଣ୍ଟ ଦରକାର?",
            "hinglish": "{subject} ke liye kaun se documents lagenge?",
        }
    },
}


def generate_universal_questions(
    facts: list[UniversalStructuredFact],
    subject_display_name: str,
) -> list[UniversalQuestion]:
    """Generate deduplicated multilingual questions for any domain's extracted facts."""
    questions: list[UniversalQuestion] = []
    seen: set[str] = set()

    for fact in facts:
        if not fact.extracted_value:
            continue
        intent_map = _UNIVERSAL_TEMPLATES.get(fact.fact_type)
        if not intent_map:
            continue
        for intent_type, lang_map in intent_map.items():
            for lang, tmpl in lang_map.items():
                q_text = tmpl.format(subject=subject_display_name).strip()
                norm = q_text.lower()
                if norm in seen:
                    continue
                seen.add(norm)
                questions.append(
                    UniversalQuestion(
                        question_id=str(uuid.uuid4()),
                        tenant_id=fact.tenant_id,
                        category=fact.category,
                        subject_code=fact.subject_code,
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
