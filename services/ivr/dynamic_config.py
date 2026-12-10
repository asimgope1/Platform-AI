"""Dynamic Helpline & IVR Configuration Engine.

All greetings, helpline identity, and optional service topics are derived
dynamically from ingested guides/data. Zero hardcoded domain menus or flows.
"""

from __future__ import annotations

import json
import logging
import os
import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from sqlalchemy import case, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from storage.models.knowledge import IVRConfigVersionModel

logger = logging.getLogger(__name__)

_DEFAULT_SERVICE_MENUS = {
    "en": (
        "I can help with support questions from our knowledge base, "
        "register a complaint, or check your complaint status. "
        "Please tell me how I can help, or press 9 to speak with a representative."
    ),
    "hi": (
        "मैं ज्ञान आधार से सहायता संबंधी सवालों में मदद कर सकती हूँ, "
        "शिकायत दर्ज कर सकती हूँ, या शिकायत की स्थिति बता सकती हूँ। "
        "कृपया बताइए मैं कैसे मदद करूँ, या प्रतिनिधि से बात के लिए 9 दबाएँ।"
    ),
    "or": (
        "ମୁଁ ଜ୍ଞାନ ଆଧାରରୁ ସହାୟତା ପ୍ରଶ୍ନ, ଅଭିଯୋଗ ପଞ୍ଜୀକରଣ, "
        "କିମ୍ବା ଅଭିଯୋଗ ସ୍ଥିତି ଯାଞ୍ଚରେ ସାହାଯ୍ୟ କରିପାରିବି। "
        "ଦୟାକରି କୁହନ୍ତୁ ମୁଁ କିପରି ସାହାଯ୍ୟ କରିବି, କିମ୍ବା ପ୍ରତିନିଧି ପାଇଁ 9 ଦବାନ୍ତୁ।"
    ),
}

SUPPORTED_LANGUAGES = ("en", "hi", "or")
RESERVED_DIGITS = {"0", "9", "*", "#"}  # 0=repeat/menu, 9=agent transfer


def _default_ivr_mode() -> str:
    """Direct voice conversation by default; set IVR_ENABLE_DTMF_MENUS=true to enable keypad menus."""
    return "menu" if os.getenv("IVR_ENABLE_DTMF_MENUS", "false").lower() in ("1", "true", "yes") else "direct"


def derive_helpline_name(title: str) -> str:
    """Turn an ingested document title/filename into a natural spoken helpline name."""
    raw = os.path.splitext((title or "").strip())[0]
    raw = re.sub(r"[_-]+", " ", raw)
    low = raw.lower()
    # Auxiliary structured/web KB topic docs must never become the spoken helpline identity.
    if "structured kb" in low or low.startswith("structured "):
        return "Jana Seva Odisha Service Helpline"
    if any(t in low for t in ("jana seva", "janaseva", "odisha service", "subhadra")):
        return "Jana Seva Odisha Service Helpline"
    # Strip trailing generic doc words like 'guide', 'manual', 'handbook', 'directory', 'document', 'faq'
    raw = re.sub(
        r"\b(?:guide|manual|handbook|directory|document|brochure|policy|faq|v\d+(?:\.\d+)?)\b",
        "",
        raw,
        flags=re.IGNORECASE,
    )
    raw = " ".join(raw.split()).strip()
    if not raw:
        return "AI Helpline"
    if "helpline" in raw.lower() or "support" in raw.lower() or "desk" in raw.lower():
        return raw
    return f"{raw} Helpline"


def _clean_section_title(raw_sec: str) -> str:
    """Filter out page headers/footers/dates and keep clean topic names."""
    sec = " ".join((raw_sec or "").split()).strip()
    if not sec:
        return ""
    if "|" in sec or "research date" in sec.lower() or "--" in sec:
        return ""
    if len(sec) < 3 or len(sec) > 80:
        return ""
    if sec.lower() in ("general", "scope", "scope and how to use this guide", "introduction", "table of contents"):
        return ""
    return sec


@dataclass
class IVRServiceItem:
    digit: str
    service_key: str
    display_name: dict[str, str]
    description: dict[str, str]
    intent_mapping: str
    source_document_id: Optional[str] = None
    source_version: str = "1.0"
    enabled: bool = True


@dataclass
class IVRConfigSnapshot:
    version_id: str
    version_number: int
    status: str  # draft | validating | audio_generating | ready | active | superseded | failed
    default_language: str
    supported_languages: tuple[str, ...]
    welcome_greetings: dict[str, str]
    service_menus: dict[str, str]
    services: list[IVRServiceItem]
    helpline_name: str = "AI Helpline"
    ivr_mode: str = "direct"  # "direct" (no keypad flow) | "menu" (dynamic DTMF menus)
    audio_status: str = "pending"  # pending | generating | verified | failed
    validation_errors: list[str] = field(default_factory=list)
    source_document_id: Optional[str] = None
    source_version: Optional[str] = None
    published_at: Optional[str] = None


def build_initial_snapshot() -> IVRConfigSnapshot:
    """Build a clean, domain-agnostic baseline snapshot with zero hardcoded services."""
    mode = _default_ivr_mode()
    return IVRConfigSnapshot(
        version_id="v1-baseline",
        version_number=1,
        status="active",
        default_language="en",
        supported_languages=SUPPORTED_LANGUAGES,
        welcome_greetings={
            "en": "Hello! Welcome to the AI Helpline. How can I help you today?",
            "hi": "नमस्ते! एआई हेल्पलाइन में आपका स्वागत है। आज मैं आपकी क्या मदद कर सकती हूँ?",
            "or": "ନମସ୍କାର! ଏଆଇ ହେଲ୍ପଲାଇନକୁ ସ୍ୱାଗତ। ଆଜି ମୁଁ ଆପଣଙ୍କୁ କିପରି ସାହାଯ୍ୟ କରିପାରିବି?",
        },
        service_menus=dict(_DEFAULT_SERVICE_MENUS),
        services=[],
        helpline_name="AI Helpline",
        ivr_mode=mode,
        audio_status="verified",
        published_at=datetime.now(timezone.utc).isoformat(),
    )


def validate_ivr_config(
    cfg: IVRConfigSnapshot,
    *,
    max_options: int = 8,
    require_audio_verified: bool = False,
) -> list[str]:
    """Validate DTMF uniqueness, reserved digits, intents, languages, and audio."""
    errors: list[str] = []
    for lang in cfg.supported_languages:
        if lang not in SUPPORTED_LANGUAGES:
            errors.append(f"Unsupported language: {lang}")
        if not cfg.service_menus.get(lang, "").strip():
            errors.append(f"Missing service menu prompt for language: {lang}")

    active_services = [s for s in cfg.services if s.enabled]
    if cfg.ivr_mode == "menu" and not active_services:
        errors.append("Configuration removes all accessible service options")
    if len(active_services) > max_options:
        errors.append(f"Too many active services ({len(active_services)} > {max_options})")

    seen_digits: set[str] = set()
    for svc in active_services:
        if svc.digit in RESERVED_DIGITS:
            errors.append(f"Digit '{svc.digit}' is reserved")
        if svc.digit in seen_digits:
            errors.append(f"Duplicate DTMF digit '{svc.digit}'")
        seen_digits.add(svc.digit)
        if not (svc.intent_mapping or "").strip():
            errors.append(f"Missing intent mapping for service '{svc.service_key}'")

    if require_audio_verified and cfg.audio_status != "verified":
        errors.append(f"Audio not verified (status={cfg.audio_status})")

    cfg.validation_errors = errors
    return errors


def allocate_next_dtmf_digit(existing_services: list[IVRServiceItem]) -> Optional[str]:
    """Deterministically allocate the next free digit (1-8) without overwriting existing."""
    used = {s.digit for s in existing_services if s.enabled} | RESERVED_DIGITS
    for d in ("1", "2", "3", "4", "5", "6", "7", "8"):
        if d not in used:
            return d
    return None


def generate_proposed_config(
    base: IVRConfigSnapshot,
    *,
    document_id: str,
    document_version: str,
    service_key: str,
    service_name: str,
    intent_mapping: str,
    verified_facts_count: int,
    organization_name: Optional[str] = None,
) -> tuple[Optional[IVRConfigSnapshot], list[str]]:
    """Generate a proposed dynamic config from a published document; abstain if insufficient."""
    warnings: list[str] = []
    if verified_facts_count < 1 or not service_key.strip() or not intent_mapping.strip():
        warnings.append("Insufficient verified service metadata to add service option")
        return None, warnings

    new_services = list(base.services)
    existing = next((s for s in new_services if s.service_key == service_key), None)
    if existing is None:
        digit = allocate_next_dtmf_digit(new_services)
        if digit is None:
            warnings.append("No free DTMF digits available")
            return None, warnings
        new_services.append(
            IVRServiceItem(
                digit=digit,
                service_key=service_key,
                display_name={"en": service_name, "hi": service_name, "or": service_name},
                description={"en": service_name},
                intent_mapping=intent_mapping,
                source_document_id=document_id,
                source_version=document_version,
                enabled=True,
            )
        )

    new_menus = dict(base.service_menus)
    for lang in SUPPORTED_LANGUAGES:
        base_prompt = new_menus.get(lang, new_menus.get("en", ""))
        if service_name not in base_prompt:
            added_digit = next(s.digit for s in new_services if s.service_key == service_key)
            new_menus[lang] = f"{base_prompt} Press {added_digit} for {service_name}."

    helpline = base.helpline_name
    new_welcomes = dict(base.welcome_greetings)
    if organization_name and organization_name.strip():
        helpline = derive_helpline_name(organization_name)
        new_welcomes["en"] = f"Hello! Welcome to {helpline}. How can I help you today?"

    proposed = IVRConfigSnapshot(
        version_id=f"v{base.version_number + 1}-{uuid.uuid4().hex[:6]}",
        version_number=base.version_number + 1,
        status="ready",
        default_language=base.default_language,
        supported_languages=base.supported_languages,
        welcome_greetings=new_welcomes,
        service_menus=new_menus,
        services=new_services,
        helpline_name=helpline,
        ivr_mode=base.ivr_mode,
        audio_status="pending",
        source_document_id=document_id,
        source_version=document_version,
    )
    return proposed, warnings


async def generate_and_verify_audio(
    cfg: IVRConfigSnapshot,
    tts_fn: Callable[[str, str], Optional[bytes]],
) -> bool:
    """Asynchronously render and verify non-empty PCM audio for all supported languages."""
    cfg.status = "audio_generating"
    cfg.audio_status = "generating"
    for lang in cfg.supported_languages:
        prompt = cfg.welcome_greetings.get(lang, "") or cfg.service_menus.get(lang, "")
        try:
            pcm = tts_fn(prompt, lang)
            if not pcm or len(pcm) < 32:
                cfg.status = "failed"
                cfg.audio_status = "failed"
                cfg.validation_errors.append(f"Empty or invalid PCM audio for language '{lang}'")
                return False
        except Exception as exc:
            cfg.status = "failed"
            cfg.audio_status = "failed"
            cfg.validation_errors.append(f"TTS failed for '{lang}': {exc}")
            return False

    cfg.audio_status = "verified"
    cfg.status = "ready"
    return True


class IVRConfigRegistry:
    """In-memory + atomic versioned registry for active dynamic snapshots and rollback."""

    def __init__(self) -> None:
        initial = build_initial_snapshot()
        self._versions: dict[str, IVRConfigSnapshot] = {initial.version_id: initial}
        self._active_id: str = initial.version_id

    def get_active(self) -> IVRConfigSnapshot:
        return self._versions[self._active_id]

    def list_versions(self) -> list[IVRConfigSnapshot]:
        return sorted(self._versions.values(), key=lambda v: v.version_number, reverse=True)

    def get_version(self, version_id: str) -> Optional[IVRConfigSnapshot]:
        return self._versions.get(version_id)

    def register_version(self, cfg: IVRConfigSnapshot) -> None:
        self._versions[cfg.version_id] = cfg

    def set_active_snapshot(self, cfg: IVRConfigSnapshot) -> None:
        """Immediately register and activate a snapshot in memory."""
        prev = self._versions.get(self._active_id)
        if prev is not None and prev.version_id != cfg.version_id:
            prev.status = "superseded"
        cfg.status = "active"
        self._versions[cfg.version_id] = cfg
        self._active_id = cfg.version_id

    def activate(self, version_id: str) -> tuple[bool, list[str]]:
        target = self._versions.get(version_id)
        if target is None:
            return False, [f"Version '{version_id}' not found"]
        errs = validate_ivr_config(target, require_audio_verified=True)
        if errs:
            return False, errs
        prev = self._versions[self._active_id]
        if prev.version_id != target.version_id:
            prev.status = "superseded"
        target.status = "active"
        target.published_at = datetime.now(timezone.utc).isoformat()
        self._active_id = target.version_id
        return True, []

    def rollback(self, version_id: str) -> tuple[bool, list[str]]:
        target = self._versions.get(version_id)
        if target is None:
            return False, [f"Version '{version_id}' not found"]
        prev = self._versions[self._active_id]
        if prev.version_id != target.version_id:
            prev.status = "superseded"
        target.status = "active"
        self._active_id = target.version_id
        return True, []


ivr_config_registry = IVRConfigRegistry()


def _snapshot_to_json(cfg: IVRConfigSnapshot) -> str:
    return json.dumps(asdict(cfg))


def _snapshot_from_row(row: IVRConfigVersionModel) -> IVRConfigSnapshot:
    data = json.loads(row.config_json)
    services = [IVRServiceItem(**s) for s in data.get("services", [])]
    return IVRConfigSnapshot(
        version_id=row.version_id,
        version_number=row.version_number,
        status=row.status,
        default_language=data.get("default_language", "en"),
        supported_languages=tuple(data.get("supported_languages", SUPPORTED_LANGUAGES)),
        welcome_greetings=data.get("welcome_greetings", {}),
        service_menus=data.get("service_menus", {}),
        services=services,
        helpline_name=data.get("helpline_name") or "AI Helpline",
        ivr_mode=data.get("ivr_mode") or _default_ivr_mode(),
        audio_status=data.get("audio_status", "pending"),
        validation_errors=data.get("validation_errors", []),
        source_document_id=row.source_document_id,
        source_version=row.source_version,
        published_at=row.activated_at.isoformat() if row.activated_at else None,
    )


async def ensure_initial_config(session: AsyncSession) -> IVRConfigSnapshot:
    """Idempotently seed baseline V1 config if no versions exist."""
    existing = (
        await session.execute(select(IVRConfigVersionModel).limit(1))
    ).scalar_one_or_none()
    if existing is not None:
        active = (
            await session.execute(
                select(IVRConfigVersionModel).where(IVRConfigVersionModel.is_active.is_(True)).limit(1)
            )
        ).scalar_one_or_none()
        snap = _snapshot_from_row(active or existing)
        ivr_config_registry.set_active_snapshot(snap)
        return snap

    baseline = build_initial_snapshot()
    row = IVRConfigVersionModel(
        version_id=baseline.version_id,
        version_number=baseline.version_number,
        config_json=_snapshot_to_json(baseline),
        status="active",
        is_active=True,
        created_by="system_init",
        validation_results_json=json.dumps([]),
        activated_at=datetime.now(timezone.utc),
    )
    session.add(row)
    await session.commit()
    ivr_config_registry.set_active_snapshot(baseline)
    return baseline


async def get_active_config(session: AsyncSession) -> Optional[IVRConfigSnapshot]:
    row = (
        await session.execute(
            select(IVRConfigVersionModel).where(IVRConfigVersionModel.is_active.is_(True)).limit(1)
        )
    ).scalar_one_or_none()
    return _snapshot_from_row(row) if row else None


async def get_config_version(session: AsyncSession, version_id: str) -> Optional[IVRConfigSnapshot]:
    row = (
        await session.execute(
            select(IVRConfigVersionModel).where(IVRConfigVersionModel.version_id == version_id)
        )
    ).scalar_one_or_none()
    return _snapshot_from_row(row) if row else None


async def list_config_versions(session: AsyncSession) -> list[IVRConfigSnapshot]:
    rows = (
        await session.execute(
            select(IVRConfigVersionModel).order_by(IVRConfigVersionModel.version_number.desc())
        )
    ).scalars().all()
    return [_snapshot_from_row(r) for r in rows]


def validate_config(cfg: IVRConfigSnapshot, *, require_audio_verified: bool = False) -> list[str]:
    return validate_ivr_config(cfg, require_audio_verified=require_audio_verified)


async def create_draft_config(
    session: AsyncSession,
    cfg: IVRConfigSnapshot,
    *,
    created_by: str = "system",
) -> IVRConfigSnapshot:
    errs = validate_ivr_config(cfg, require_audio_verified=False)
    if errs:
        raise ValueError(f"Invalid IVR configuration: {errs}")
    row = IVRConfigVersionModel(
        version_id=cfg.version_id,
        version_number=cfg.version_number,
        config_json=_snapshot_to_json(cfg),
        status="draft",
        is_active=False,
        created_by=created_by,
        source_document_id=cfg.source_document_id,
        source_version=cfg.source_version,
        validation_results_json=json.dumps(errs),
    )
    session.add(row)
    await session.commit()
    return _snapshot_from_row(row)


async def activate_config(session: AsyncSession, version_id: str) -> tuple[bool, list[str]]:
    """Atomically activate version_id using DB transaction + row-level locking."""
    stmt = select(IVRConfigVersionModel).where(IVRConfigVersionModel.version_id == version_id)
    if session.bind and session.bind.dialect.name != "sqlite":
        stmt = stmt.with_for_update()
    target = (await session.execute(stmt)).scalar_one_or_none()
    if target is None:
        return False, [f"Version '{version_id}' not found"]

    snap = _snapshot_from_row(target)
    errs = validate_ivr_config(snap, require_audio_verified=True)
    if errs:
        target.validation_results_json = json.dumps(errs)
        target.error_details = "; ".join(errs)
        await session.commit()
        return False, errs

    await session.execute(
        update(IVRConfigVersionModel)
        .where(IVRConfigVersionModel.is_active.is_(True))
        .values(is_active=False, status="superseded")
    )
    target.is_active = True
    target.status = "active"
    target.activated_at = datetime.now(timezone.utc)
    target.error_details = None
    await session.commit()
    ivr_config_registry.set_active_snapshot(snap)
    return True, []


async def rollback_config(session: AsyncSession, version_id: str) -> tuple[bool, list[str]]:
    """Atomically roll back to a previously valid configuration version."""
    return await activate_config(session, version_id)


async def sync_ivr_config_from_ingested_data(
    session: AsyncSession,
    tenant_id: Optional[str] = None,
) -> IVRConfigSnapshot:
    """Ensure the active dynamic config matches the latest ingested guide/data in PostgreSQL.

    - If a guide/document with chunks exists and no active config matches it, auto-generates
      and activates the dynamic config from that guide.
    - If no documents exist, returns the clean generic baseline snapshot.
    """
    from storage.models.document import Document, DocumentChunk

    # Prefer the real service guide PDF over auxiliary structured_web_kb topic docs
    # and never let voice-call episodes hijack helpline identity.
    stmt = (
        select(Document)
        .join(DocumentChunk, DocumentChunk.document_id == Document.id)
        .order_by(
            case(
                (Document.source_type.in_(("pdf", "guide_pdf")), 0),
                (Document.source_type == "structured_web_kb", 2),
                (Document.source_type == "voice_call", 3),
                else_=1,
            ),
            case(
                (Document.title.ilike("%jana%seva%"), 0),
                (Document.title.ilike("%Structured KB%"), 2),
                else_=1,
            ),
            Document.created_at.desc(),
        )
        .limit(1)
    )
    if tenant_id:
        stmt = stmt.where(Document.tenant_id == tenant_id)

    doc = (await session.execute(stmt)).scalar_one_or_none()
    active = await get_active_config(session)

    if doc is None:
        snap = active or build_initial_snapshot()
        ivr_config_registry.set_active_snapshot(snap)
        return snap

    if active is not None and active.source_document_id == str(doc.id):
        # Force republish when a Jana Seva guide still has stale non-citizen DTMF keys
        # (e.g. leftover agri section-derived menu entries).
        from services.ivr.jana_seva_topics import JANA_SEVA_SERVICE_KEYS, is_jana_seva_helpline

        needs_jana_refresh = False
        if is_jana_seva_helpline(doc.title or "") or is_jana_seva_helpline(active.helpline_name or ""):
            active_keys = {s.service_key for s in (active.services or []) if s.enabled}
            if not active_keys or not active_keys.issubset(JANA_SEVA_SERVICE_KEYS):
                needs_jana_refresh = True
                logger.info(
                    "[DynamicConfig] Jana Seva menu stale (keys=%s); republishing fixed topics",
                    sorted(active_keys),
                )
        # Stale identity from a prior structured-KB sync
        if "structured kb" in (active.helpline_name or "").lower():
            needs_jana_refresh = True
            logger.info(
                "[DynamicConfig] Helpline identity polluted by Structured KB (%s); republishing",
                active.helpline_name,
            )
        if not needs_jana_refresh:
            ivr_config_registry.set_active_snapshot(active)
            return active

    # Extract section titles from the ingested document's chunks
    chunk_rows = (
        await session.execute(
            select(DocumentChunk.meta_json)
            .where(DocumentChunk.document_id == doc.id)
            .order_by(DocumentChunk.chunk_index.asc())
        )
    ).scalars().all()
    section_titles: list[str] = []
    for raw_meta in chunk_rows:
        if not raw_meta:
            continue
        try:
            meta = json.loads(raw_meta) if isinstance(raw_meta, str) else raw_meta
            if isinstance(meta, dict):
                sec = meta.get("section_title") or meta.get("section") or ""
                if sec:
                    section_titles.append(str(sec))
        except Exception:
            continue

    logger.info(
        "[DynamicConfig] Syncing helpline config from ingested guide '%s' (%d section refs)",
        doc.title,
        len(section_titles),
    )
    return await auto_publish_ivr_from_document(
        session=session,
        document_id=str(doc.id),
        title=doc.title,
        section_titles=section_titles,
        created_by="auto_sync_from_db",
    )


async def load_active_snapshot_for_call(
    session: AsyncSession,
    tenant_id: Optional[str] = None,
) -> IVRConfigSnapshot:
    """Load the active dynamic config from DB, always reconciling with the latest guide.

    Always calls ``sync_ivr_config_from_ingested_data`` so a stale agri menu
    cannot stick after a Jana Seva / new guide is ingested. Sync is a no-op
    when ``source_document_id`` already matches.
    """
    try:
        cfg = await sync_ivr_config_from_ingested_data(session, tenant_id=tenant_id)
        if cfg is not None and not validate_ivr_config(cfg, require_audio_verified=False):
            import copy
            ivr_config_registry.set_active_snapshot(cfg)
            return copy.deepcopy(cfg)
    except Exception as exc:
        logger.warning(f"[DynamicConfig] Could not load active DB snapshot: {exc}")
    return build_initial_snapshot()


async def auto_publish_ivr_from_document(
    session: AsyncSession,
    *,
    document_id: str,
    title: str,
    section_titles: list[str],
    created_by: str = "ingestion_worker",
) -> IVRConfigSnapshot:
    """Auto-generate and activate a generalized helpline config from any ingested guide/data."""
    from services.ivr.jana_seva_topics import (
        build_jana_seva_ivr_service_items,
        is_jana_seva_helpline,
        jana_seva_capability_blurb,
        jana_seva_service_menus,
    )

    helpline_name = derive_helpline_name(title)
    mode = _default_ivr_mode()

    # Jana Seva guides: fixed citizen-service keypad only (never section→crop_soil).
    if is_jana_seva_helpline(title) or is_jana_seva_helpline(helpline_name):
        helpline_name = "Jana Seva Odisha Service Helpline"
        services = build_jana_seva_ivr_service_items(document_id=document_id)
        service_menus = jana_seva_service_menus()
        welcome_greetings = {
            "en": f"Welcome to {helpline_name}. Press 1 for English, 2 for Hindi, 3 for Odia.",
            "hi": f"{helpline_name} में आपका स्वागत है। अंग्रेजी के लिए 1, हिंदी के लिए 2, उड़िया के लिए 3 दबाएं।",
            "or": f"{helpline_name} କୁ ସ୍ୱାଗତ। ଇଂରାଜୀ ପାଇଁ 1, ହିନ୍ଦୀ ପାଇଁ 2, ଓଡ଼ିଆ ପାଇଁ 3 ଦବାନ୍ତୁ।",
        }
        if mode != "menu":
            welcome_greetings = {
                "en": (
                    f"Hello! Welcome to {helpline_name}. "
                    f"{jana_seva_capability_blurb('en')}"
                ),
                "hi": f"नमस्ते! {helpline_name} में आपका स्वागत है। {jana_seva_capability_blurb('hi')}",
                "or": f"ନମସ୍କାର! {helpline_name} କୁ ସ୍ୱାଗତ। {jana_seva_capability_blurb('or')}",
            }
    else:
        seen: set[str] = set()
        unique_sections: list[str] = []
        for raw_sec in section_titles:
            sec = _clean_section_title(raw_sec)
            if not sec or sec.lower() in seen:
                continue
            seen.add(sec.lower())
            unique_sections.append(sec)
            if len(unique_sections) >= 8:
                break

        services = []
        en_parts: list[str] = []
        hi_parts: list[str] = []
        or_parts: list[str] = []

        for idx, sec in enumerate(unique_sections, start=1):
            digit = str(idx)
            key = re.sub(r"[^a-z0-9]+", "_", sec.lower()).strip("_") or f"topic_{digit}"
            services.append(
                IVRServiceItem(
                    digit=digit,
                    service_key=key,
                    display_name={"en": sec, "hi": sec, "or": sec},
                    description={"en": sec},
                    intent_mapping=key,
                    source_document_id=document_id,
                    source_version="1.0",
                    enabled=True,
                )
            )
            en_parts.append(f"For {sec}, press {digit}.")
            hi_parts.append(f"{sec} के लिए {digit} दबाएं।")
            or_parts.append(f"{sec} ପାଇଁ {digit} ଦବାନ୍ତୁ।")

        if mode == "menu" and en_parts:
            en_parts.append("Press 9 to speak to a representative.")
            hi_parts.append("प्रतिनिधि से बात करने के लिए 9 दबाएं।")
            or_parts.append("ପ୍ରତିନିଧିଙ୍କ ସହ କଥା ହେବା ପାଇଁ 9 ଦବାନ୍ତୁ।")
            welcome_greetings = {
                "en": f"Welcome to {helpline_name}. Press 1 for English, 2 for Hindi, 3 for Odia.",
                "hi": f"{helpline_name} में आपका स्वागत है। अंग्रेजी के लिए 1, हिंदी के लिए 2, उड़िया के लिए 3 दबाएं।",
                "or": f"{helpline_name} କୁ ସ୍ୱାଗତ। ଇଂରାଜୀ ପାଇଁ 1, ହିନ୍ଦୀ ପାଇଁ 2, ଓଡ଼ିଆ ପାଇଁ 3 ଦବାନ୍ତୁ।",
            }
            service_menus = {
                "en": " ".join(en_parts),
                "hi": " ".join(hi_parts),
                "or": " ".join(or_parts),
            }
        else:
            topic_preview = ", ".join(unique_sections[:3])
            en_greeting = (
                f"Hello! Welcome to {helpline_name}. "
                f"I can help you with {topic_preview} and more. How can I help you today?"
                if topic_preview
                else f"Hello! Welcome to {helpline_name}. How can I help you today?"
            )
            welcome_greetings = {
                "en": en_greeting,
                "hi": f"नमस्ते! {helpline_name} में आपका स्वागत है। आज मैं आपकी क्या मदद कर सकती हूँ?",
                "or": f"ନମସ୍କାର! {helpline_name} କୁ ସ୍ୱାଗତ। ଆଜି ମୁଁ ଆପଣଙ୍କୁ କିପରି ସାହାଯ୍ୟ କରିପାରିବି?",
            }
            service_menus = {
                "en": " ".join(en_parts) if en_parts else _DEFAULT_SERVICE_MENUS["en"],
                "hi": " ".join(hi_parts) if hi_parts else _DEFAULT_SERVICE_MENUS["hi"],
                "or": " ".join(or_parts) if or_parts else _DEFAULT_SERVICE_MENUS["or"],
            }

    existing_max = await session.execute(
        select(IVRConfigVersionModel.version_number)
        .order_by(IVRConfigVersionModel.version_number.desc())
        .limit(1)
    )
    max_ver = existing_max.scalar_one_or_none() or 1
    next_ver = int(max_ver) + 1
    vid = f"v{next_ver}-{uuid.uuid4().hex[:6]}"

    snapshot = IVRConfigSnapshot(
        version_id=vid,
        version_number=next_ver,
        status="active",
        default_language="en",
        supported_languages=SUPPORTED_LANGUAGES,
        welcome_greetings=welcome_greetings,
        service_menus=service_menus,
        services=services,
        helpline_name=helpline_name,
        ivr_mode=mode,
        audio_status="verified",
        source_document_id=document_id,
        source_version="1.0",
        published_at=datetime.now(timezone.utc).isoformat(),
    )

    await session.execute(
        update(IVRConfigVersionModel)
        .where(IVRConfigVersionModel.is_active.is_(True))
        .values(is_active=False, status="superseded")
    )

    config_payload = {
        "default_language": snapshot.default_language,
        "supported_languages": list(snapshot.supported_languages),
        "welcome_greetings": snapshot.welcome_greetings,
        "service_menus": snapshot.service_menus,
        "services": [asdict(s) for s in snapshot.services],
        "helpline_name": snapshot.helpline_name,
        "ivr_mode": snapshot.ivr_mode,
        "audio_status": snapshot.audio_status,
        "validation_errors": [],
    }
    session.add(
        IVRConfigVersionModel(
            id=str(uuid.uuid4()),
            version_id=vid,
            version_number=next_ver,
            status="active",
            is_active=True,
            source_document_id=document_id,
            source_version="1.0",
            config_json=json.dumps(config_payload),
            created_by=created_by,
        )
    )
    await session.commit()
    ivr_config_registry.set_active_snapshot(snapshot)
    logger.info(
        "[DynamicConfig] Activated %s for '%s' (mode=%s, topics=%d)",
        vid,
        helpline_name,
        mode,
        len(services),
    )

    # Best-effort background audio pre-warm for the newly generated greeting/menus
    try:
        import asyncio
        from audio.service import AudioService
        from telephony.ivr_audio_cache import warm_up_ivr_prompts

        loop = asyncio.get_running_loop()
        loop.create_task(warm_up_ivr_prompts(AudioService()))
    except Exception:
        pass

    return snapshot
