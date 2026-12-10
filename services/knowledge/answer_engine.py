"""Universal LLM-independent deterministic answer engine.

The service catalog, entity keywords and special answers come from the tenant's active domain packs
(``config/domain_packs/*.yaml``). Tenants without a catalog get only the generic safety answers and
fall through to retrieval / the guide model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from services.knowledge import domain_packs


@dataclass
class ServiceKnowledge:
    service_id: str
    service_name: str
    officially_verified: bool
    sections: Dict[str, List[str]] = field(default_factory=dict)


DEFAULT_INTENT_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "FEES": ("fee", "fees", "cost", "charge", "price", "how much"),
    "PROCESSING_TIME": ("how long", "days", "time", "duration", "when will i get"),
    "ELIGIBILITY": ("eligible", "eligibility", "who can apply", "age", "income limit"),
    "BENEFITS": ("benefit", "how much financial", "amount"),
    "DOCUMENTS": ("document", "documents", "proof", "required", "checklist"),
    "ONLINE_PROCESS": ("online", "portal", "website"),
    "OFFLINE_PROCESS": ("where can i apply", "where to apply", "centre", "center"),
    "APPLICATION": ("how do i apply", "how can i apply", "apply", "procedure", "form"),
    "CORRECTION": ("correct", "correction", "update", "change"),
    "DUPLICATE": ("lost", "lose", "duplicate", "reprint", "second"),
    "STATUS": ("status", "track", "check"),
    "AUTHORITY": ("who approves", "who verifies", "who issues", "authority", "government"),
    "REJECTION": ("rejected", "guarantee", "guaranteed"),
}

_SAFETY_ANSWER = "Never share your OTP, password, or bank PIN with anyone, including any intermediary."


def service_catalog(tenant_id: Optional[str] = None) -> Dict[str, ServiceKnowledge]:
    cat = domain_packs.deterministic_catalog(tenant_id) or {}
    out: Dict[str, ServiceKnowledge] = {}
    for sid, raw in (cat.get("service_catalog") or {}).items():
        out[sid] = ServiceKnowledge(
            service_id=sid,
            service_name=str(raw.get("service_name") or sid.replace("_", " ").title()),
            officially_verified=bool(raw.get("officially_verified", False)),
            sections={k: list(v or []) for k, v in (raw.get("sections") or {}).items()},
        )
    return out


def _entity_keywords(tenant_id: Optional[str]) -> Dict[str, Tuple[str, ...]]:
    cat = domain_packs.deterministic_catalog(tenant_id) or {}
    return {k: tuple(str(x).lower() for x in v or ()) for k, v in (cat.get("entity_keywords") or {}).items()}


def _intent_keywords(tenant_id: Optional[str]) -> Dict[str, Tuple[str, ...]]:
    cat = domain_packs.deterministic_catalog(tenant_id) or {}
    merged: Dict[str, Tuple[str, ...]] = dict(DEFAULT_INTENT_KEYWORDS)
    for intent, kws in (cat.get("intent_keywords") or {}).items():
        merged[intent] = tuple(dict.fromkeys(list(merged.get(intent, ())) + [str(k).lower() for k in kws or ()]))
    return merged


def _special_answer(q: str, tenant_id: Optional[str]) -> Optional[str]:
    cat = domain_packs.deterministic_catalog(tenant_id) or {}
    for rule in cat.get("special_answers") or []:
        all_terms: List[Any] = rule.get("all") or []
        any_terms: List[Any] = rule.get("any") or []
        if all_terms and not all(str(t).lower() in q for t in all_terms):
            continue
        if any_terms and not any(str(t).lower() in q for t in any_terms):
            continue
        if all_terms or any_terms:
            return str(rule.get("answer") or "") or None
    return None


class DeterministicAnswerEngine:
    """Universal LLM-independent answer engine grounded in the active packs' service catalog."""

    def __init__(self) -> None:
        self._session_entity: Dict[str, str] = {}

    def detect_entity(self, query: str, call_uuid: str = "default", tenant_id: Optional[str] = None) -> Optional[str]:
        q = f" {(query or '').lower()} "
        for service_id, kws in _entity_keywords(tenant_id).items():
            if any(k in q for k in kws):
                self._session_entity[call_uuid] = service_id
                return service_id
        if call_uuid in self._session_entity and any(
            k in q for k in ("what about", "eligibility", "documents", "online", "apply", "that", "it", "this")
        ):
            return self._session_entity[call_uuid]
        return None

    def detect_intent(self, query: str, tenant_id: Optional[str] = None) -> str:
        q = (query or "").lower()
        for intent, kws in _intent_keywords(tenant_id).items():
            if any(k in q for k in kws):
                return intent
        return "SERVICE_OVERVIEW"

    def answer(
        self,
        query: str,
        call_uuid: str = "default",
        language: str = "en",
        tenant_id: Optional[str] = None,
    ) -> Optional[str]:
        q = (query or "").lower()
        if any(k in q for k in ("otp", "bank pin", "password")):
            return _SAFETY_ANSWER
        special = _special_answer(q, tenant_id)
        if special:
            return special

        catalog = service_catalog(tenant_id)
        if not catalog:
            return None
        entity = self.detect_entity(query, call_uuid=call_uuid, tenant_id=tenant_id)
        if not entity or entity not in catalog:
            return None

        svc = catalog[entity]
        intent = self.detect_intent(query, tenant_id=tenant_id)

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
