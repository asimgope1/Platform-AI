"""Universal LLM-Independent Deterministic Answer Engine for Jana Seva Odisha."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class ServiceKnowledge:
    service_id: str
    service_name: str
    officially_verified: bool
    sections: Dict[str, List[str]] = field(default_factory=dict)


SERVICE_CATALOG: Dict[str, ServiceKnowledge] = {
    "SUBHADRA": ServiceKnowledge(
        service_id="SUBHADRA",
        service_name="Subhadra Scheme",
        officially_verified=True,
        sections={
            "description": ["Subhadra Scheme provides financial assistance to eligible women residents of Odisha."],
            "eligibility": ["Eligible women residents of Odisha aged 21 to 60 with annual family income up to Rs 2,50,000."],
            "benefits": ["Eligible beneficiaries receive financial assistance up to Rs 50,000 over five years, subject to government approval."],
            "required_documents": ["Aadhaar card, bank passbook, income certificate, residence proof, and passport photo."],
            "application_process": ["Apply through a Jana Seva Kendra, Mo Seba Kendra, or the official Subhadra portal."],
            "important_notes": ["Receiving Rs 50,000 is not guaranteed; final approval rests with the Odisha Government."],
            "issuing_authority": ["Government of Odisha."],
        },
    ),
    "LEGAL_DOCUMENTS": ServiceKnowledge(
        service_id="LEGAL_DOCUMENTS",
        service_name="Legal Documents",
        officially_verified=True,
        sections={
            "description": ["Jana Seva assists in drafting affidavits, agreements, power of attorney, and wills."],
            "required_documents": ["Identity proof, address proof, and relevant supporting property or personal records."],
            "application_process": ["Visit a Jana Seva Kendra with all parties where required for drafting and notarisation."],
            "important_notes": ["Notarisation does not replace compulsory legal registration, and Jana Seva does not provide legal advice."],
        },
    ),
    "CASTE_CERTIFICATE": ServiceKnowledge(
        service_id="CASTE_CERTIFICATE",
        service_name="Caste Certificate",
        officially_verified=True,
        sections={
            "description": ["A Caste Certificate proves SC, ST, OBC, or SEBC category status for education, employment, and welfare benefits."],
            "eligibility": ["Residents of Odisha belonging to notified SC, ST, OBC, or SEBC categories."],
            "required_documents": ["RoR land record, father's or family caste certificate copy, Aadhaar or Voter ID, and photo."],
            "application_process": ["Apply at a Jana Seva Kendra or online via edistrict.odisha.gov.in."],
            "issuing_authority": ["Revenue Department / Tahasildar verifies and approves the certificate; Jana Seva cannot guarantee approval."],
        },
    ),
    "INCOME_CERTIFICATE": ServiceKnowledge(
        service_id="INCOME_CERTIFICATE",
        service_name="Income Certificate",
        officially_verified=True,
        sections={
            "description": ["An Income Certificate certifies annual family income for scholarships, fee waivers, and welfare schemes."],
            "eligibility": ["Residents of Odisha needing official income verification."],
            "required_documents": ["Salary slip or ITR, agricultural or land revenue records, Aadhaar card, and self-declaration."],
            "application_process": ["Apply at a Jana Seva Kendra or online via edistrict.odisha.gov.in."],
            "issuing_authority": ["Revenue Department / Tahasildar verifies income details and issues the certificate."],
        },
    ),
    "AADHAAR": ServiceKnowledge(
        service_id="AADHAAR",
        service_name="Aadhaar Card Services",
        officially_verified=False,
        sections={
            "description": ["Guidance for Aadhaar enrolment, demographic updates, biometric updates, and e-Aadhaar download."],
            "required_documents": ["Indicative documents include valid proof of identity and proof of address; check UIDAI for official lists."],
            "application_process": ["Visit an authorised Aadhaar Seva Kendra; physical presence is required for biometric updates."],
            "important_notes": ["Jana Seva is not an authorised Aadhaar enrolment centre for biometric capture."],
        },
    ),
    "PAN_CARD": ServiceKnowledge(
        service_id="PAN_CARD",
        service_name="PAN Card Services",
        officially_verified=False,
        sections={
            "description": ["Guidance for new PAN card applications, corrections, reprint, and e-PAN."],
            "required_documents": ["Indicative documents include Aadhaar card, identity proof, address proof, and date-of-birth proof."],
            "application_process": ["Apply via Form 49A through an authorised PAN service provider or official NSDL/UTIITSL channel."],
            "important_notes": ["Do not apply for a second PAN if you already hold one; for a lost PAN, use official reprint/correction channels."],
        },
    ),
    "BONAFIDE": ServiceKnowledge(
        service_id="BONAFIDE",
        service_name="Bonafide Certificate",
        officially_verified=False,
        sections={
            "description": ["A Bonafide Certificate confirms a student's current enrolment at an educational institution."],
            "eligibility": ["Currently enrolled students."],
            "required_documents": ["Indicative documents include institution ID card, fee receipt, and application letter."],
            "issuing_authority": ["Issued directly by the school, college, or university—not by Jana Seva."],
        },
    ),
    "RESIDENCE_CERTIFICATE": ServiceKnowledge(
        service_id="RESIDENCE_CERTIFICATE",
        service_name="Residence / Domicile Certificate",
        officially_verified=False,
        sections={
            "description": ["A Residence or Domicile Certificate certifies permanent or local residence in Odisha."],
            "eligibility": ["Residents of Odisha."],
            "required_documents": ["Indicative documents include Aadhaar card, Voter ID, electricity bill, or RoR land record."],
            "application_process": ["Apply at a Jana Seva Kendra or online via edistrict.odisha.gov.in; local verification may apply."],
            "issuing_authority": ["Approved by the Tahasildar / Revenue authority."],
        },
    ),
    "VOTER_ID": ServiceKnowledge(
        service_id="VOTER_ID",
        service_name="Voter ID / EPIC Services",
        officially_verified=False,
        sections={
            "description": ["Guidance for new voter registration, detail correction, address shifting, and EPIC replacement."],
            "eligibility": ["Indian citizens aged 18 years and above."],
            "required_documents": ["Indicative documents include age proof, address proof, and passport photograph."],
            "application_process": ["Apply using Form 6 via the Voter Helpline app, NVSP portal, or Jana Seva Kendra."],
            "issuing_authority": ["Election Commission of India / Electoral Registration Officer."],
        },
    ),
    "BANKING": ServiceKnowledge(
        service_id="BANKING",
        service_name="Banking Services",
        officially_verified=False,
        sections={
            "description": ["The available guide only references basic banking assistance and does not document specific transaction limits or account services."],
            "important_notes": ["Please contact your bank branch directly for specific banking services, balances, or transaction limits."],
        },
    ),
    "DOCUMENT_UTILITIES": ServiceKnowledge(
        service_id="DOCUMENT_UTILITIES",
        service_name="Document Utilities",
        officially_verified=True,
        sections={
            "description": ["Jana Seva Kendra provides document formatting utilities such as JPG to PDF, Word to PDF, and photo resizing for online forms."],
        },
    ),
    "CITIZEN_PREPARATION": ServiceKnowledge(
        service_id="CITIZEN_PREPARATION",
        service_name="Citizen Preparation & Safety",
        officially_verified=True,
        sections={
            "description": ["Keep original documents ready, save your application number and receipt, and never share OTPs, passwords, or bank PINs with anyone."],
            "important_notes": ["Jana Seva is an independent facilitation centre, not a government organisation, and never asks for your bank PIN or OTP."],
        },
    ),
}

ENTITY_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "SUBHADRA": ("subhadra", "50,000", "50000"),
    "LEGAL_DOCUMENTS": ("legal", "affidavit", "power of attorney", "poa", "will", "notaris", "agreement"),
    "CASTE_CERTIFICATE": ("caste", "sc/st", "obc", "sebc"),
    "INCOME_CERTIFICATE": ("income certificate", "income proof", "salary slip", "agricultural income"),
    "AADHAAR": ("aadhaar", "aadhar", "biometric", "uidai"),
    "PAN_CARD": ("pan ", "pan card", "form 49a", "e-pan", "epan"),
    "BONAFIDE": ("bonafide", "student"),
    "RESIDENCE_CERTIFICATE": ("residence", "domicile"),
    "VOTER_ID": ("voter", "epic", "form 6"),
    "BANKING": ("bank", "banking", "account", "transaction"),
    "DOCUMENT_UTILITIES": ("document utilities", "jpg to pdf", "word to pdf", "resize", "photo"),
    "CITIZEN_PREPARATION": ("citizen preparation", "safety", "otp", "pin", "password", "government organisation", "connected to the odisha government"),
}

INTENT_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "FEES": ("fee", "fees", "cost", "charge", "price", "how much"),
    "PROCESSING_TIME": ("how long", "days", "time", "duration", "when will i get"),
    "ELIGIBILITY": ("eligible", "eligibility", "who can apply", "age", "income limit"),
    "BENEFITS": ("benefit", "how much financial", "50,000", "amount"),
    "DOCUMENTS": ("document", "documents", "proof", "required", "checklist"),
    "ONLINE_PROCESS": ("online", "portal", "website"),
    "OFFLINE_PROCESS": ("where can i apply", "where to apply", "centre", "center", "kendra"),
    "APPLICATION": ("how do i apply", "how can i apply", "apply", "procedure", "form"),
    "CORRECTION": ("correct", "correction", "update", "change"),
    "DUPLICATE": ("lost", "lose", "duplicate", "reprint", "second"),
    "STATUS": ("status", "track", "check"),
    "AUTHORITY": ("who approves", "who verifies", "who issues", "authority", "government"),
    "REJECTION": ("rejected", "guarantee", "guaranteed"),
}


class DeterministicAnswerEngine:
    """Universal LLM-independent answer engine grounded in SERVICE_CATALOG."""

    def __init__(self) -> None:
        self._session_entity: Dict[str, str] = {}

    def detect_entity(self, query: str, call_uuid: str = "default") -> Optional[str]:
        q = f" {(query or '').lower()} "
        for service_id, kws in ENTITY_KEYWORDS.items():
            if any(k in q for k in kws):
                self._session_entity[call_uuid] = service_id
                return service_id
        # Follow-up resolution
        if call_uuid in self._session_entity and any(
            k in q for k in ("what about", "eligibility", "documents", "online", "apply", "that", "it", "this")
        ):
            return self._session_entity[call_uuid]
        return None

    def detect_intent(self, query: str) -> str:
        q = (query or "").lower()
        for intent, kws in INTENT_KEYWORDS.items():
            if any(k in q for k in kws):
                return intent
        return "SERVICE_OVERVIEW"

    def answer(self, query: str, call_uuid: str = "default", language: str = "en") -> Optional[str]:
        q = (query or "").lower()
        if any(k in q for k in ("otp", "bank pin", "password")):
            return "Never share your OTP, password, or bank PIN with anyone, including any intermediary."
        if "second pan" in q or ("another pan" in q and "already have" in q):
            return "You should not apply for a second PAN if you already hold one. Use official PAN correction or reprint channels."
        if "notaris" in q and "registration" in q:
            return "Notarisation does not replace compulsory legal registration where registration is required by law."
        if ("government organisation" in q or "connected to the odisha government" in q) and "jana seva" in q:
            return "Jana Seva is an independent facilitation centre, not a government organisation, and does not guarantee government approval."

        entity = self.detect_entity(query, call_uuid=call_uuid)
        if not entity or entity not in SERVICE_CATALOG:
            return None

        svc = SERVICE_CATALOG[entity]
        intent = self.detect_intent(query)

        if intent in ("FEES", "PROCESSING_TIME"):
            return (
                f"The available guide does not specify exact government {intent.lower().replace('_', ' ')} "
                f"for {svc.service_name}. Please check with the relevant issuing authority."
            )

        if intent == "ELIGIBILITY" and "eligibility" in svc.sections:
            return " ".join(svc.sections["eligibility"])
        if intent == "BENEFITS" and "benefits" in svc.sections:
            return " ".join(svc.sections["benefits"])
        if intent == "DOCUMENTS" and "required_documents" in svc.sections:
            return " ".join(svc.sections["required_documents"])
        if intent in ("APPLICATION", "ONLINE_PROCESS", "OFFLINE_PROCESS", "CORRECTION", "DUPLICATE"):
            parts = svc.sections.get("application_process", []) + svc.sections.get("important_notes", [])
            if parts:
                return " ".join(parts)
        if intent in ("AUTHORITY", "REJECTION"):
            parts = svc.sections.get("issuing_authority", []) + svc.sections.get("important_notes", [])
            if parts:
                return " ".join(parts)

        overview = svc.sections.get("description", []) + svc.sections.get("application_process", [])
        return " ".join(overview) if overview else None


deterministic_answer_engine = DeterministicAnswerEngine()
