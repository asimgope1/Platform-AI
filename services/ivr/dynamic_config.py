"""Phase 13: Dynamic IVR Configuration & Auto-Update Engine."""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from storage.models.knowledge import IVRConfigVersionModel
from telephony.ivr_menu import SERVICE_CATEGORIES

_DEFAULT_SERVICE_MENUS = {
    "en": "Please select a service.",
    "hi": "कृपया सेवा चुनें।",
    "or": "ଦୟାକରି ସେବା ବାଛନ୍ତୁ।",
}

SUPPORTED_LANGUAGES = ("en", "hi", "or")
RESERVED_DIGITS = {"0", "9", "*", "#"}  # 0=agent transfer, 9=repeat menu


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
    audio_status: str = "pending"  # pending | generating | verified | failed
    validation_errors: list[str] = field(default_factory=list)
    source_document_id: Optional[str] = None
    source_version: Optional[str] = None
    published_at: Optional[str] = None


def build_initial_snapshot() -> IVRConfigSnapshot:
    """Build baseline snapshot from static SERVICE_CATEGORIES and SERVICE_MENUS."""
    items: list[IVRServiceItem] = []
    for digit, info in SERVICE_CATEGORIES.items():
        items.append(
            IVRServiceItem(
                digit=digit,
                service_key=info["key"],
                display_name={"en": info.get("label", info["key"])},
                description={"en": info.get("description", info.get("label", info["key"]))},
                intent_mapping=info["key"],
                enabled=True,
            )
        )
    return IVRConfigSnapshot(
        version_id="v1-baseline",
        version_number=1,
        status="active",
        default_language="en",
        supported_languages=SUPPORTED_LANGUAGES,
        welcome_greetings={"en": "Welcome to Jana Seva Citizen Helpline."},
        service_menus=dict(_DEFAULT_SERVICE_MENUS),
        services=items,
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
    if not active_services:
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
    """Generate a proposed IVR config from a published document; abstain if insufficient."""
    warnings: list[str] = []
    if verified_facts_count < 1 or not service_key.strip() or not intent_mapping.strip():
        warnings.append("Insufficient verified service metadata to add IVR menu option")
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

    new_welcomes = dict(base.welcome_greetings)
    if organization_name and organization_name.strip():
        org = organization_name.strip()
        new_welcomes["en"] = f"Welcome to {org}. Press 1 for English, 2 for Hindi, 3 for Odia."

    proposed = IVRConfigSnapshot(
        version_id=f"v{base.version_number + 1}-{uuid.uuid4().hex[:6]}",
        version_number=base.version_number + 1,
        status="ready",
        default_language=base.default_language,
        supported_languages=base.supported_languages,
        welcome_greetings=new_welcomes,
        service_menus=new_menus,
        services=new_services,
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
        prompt = cfg.service_menus.get(lang, "")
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
    """In-memory + atomic versioned registry for active IVR snapshots and rollback."""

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
        audio_status=data.get("audio_status", "pending"),
        validation_errors=data.get("validation_errors", []),
        source_document_id=row.source_document_id,
        source_version=row.source_version,
        published_at=row.activated_at.isoformat() if row.activated_at else None,
    )


async def ensure_initial_config(session: AsyncSession) -> IVRConfigSnapshot:
    """Idempotently seed baseline V1 config from static ivr_menu if no versions exist."""
    existing = (
        await session.execute(select(IVRConfigVersionModel).limit(1))
    ).scalar_one_or_none()
    if existing is not None:
        active = (
            await session.execute(
                select(IVRConfigVersionModel).where(IVRConfigVersionModel.is_active.is_(True)).limit(1)
            )
        ).scalar_one_or_none()
        return _snapshot_from_row(active or existing)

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
    return True, []


async def rollback_config(session: AsyncSession, version_id: str) -> tuple[bool, list[str]]:
    """Atomically roll back to a previously valid configuration version."""
    return await activate_config(session, version_id)


async def load_active_snapshot_for_call(session: AsyncSession) -> IVRConfigSnapshot:
    """Load and validate the active persistent config from DB, falling back safely to static V1."""
    try:
        cfg = await get_active_config(session)
        if cfg is not None and not validate_ivr_config(cfg, require_audio_verified=False):
            import copy
            return copy.deepcopy(cfg)
    except Exception:
        pass
    return build_initial_snapshot()


async def auto_publish_ivr_from_document(
    session: AsyncSession,
    *,
    document_id: str,
    title: str,
    section_titles: list[str],
    created_by: str = "ingestion_worker",
) -> IVRConfigSnapshot:
    """Auto-generate and activate an IVR config (greeting + DTMF menu) from an ingested document."""
    import os
    import re

    clean_title = os.path.splitext(title or "Helpline")[0]
    clean_title = re.sub(r"[_-]+", " ", clean_title).strip() or "Helpline"

    seen: set[str] = set()
    unique_sections: list[str] = []
    for raw_sec in section_titles:
        sec = (raw_sec or "").strip()
        if not sec or sec.lower() == "general" or sec.lower() in seen:
            continue
        seen.add(sec.lower())
        unique_sections.append(sec)
        if len(unique_sections) >= 8:
            break

    if not unique_sections:
        unique_sections = ["General Information"]

    services: list[IVRServiceItem] = []
    en_parts: list[str] = []
    hi_parts: list[str] = []
    or_parts: list[str] = []

    for idx, sec in enumerate(unique_sections, start=1):
        digit = str(idx)
        key = re.sub(r"[^a-z0-9]+", "_", sec.lower()).strip("_") or f"service_{digit}"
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
        en_parts.append(f"For {sec} press {digit}.")
        hi_parts.append(f"{sec} के लिए {digit} दबाएं।")
        or_parts.append(f"{sec} ପାଇଁ {digit} ଦବାନ୍ତୁ।")

    en_parts.append("Press 0 to speak to an agent.")
    hi_parts.append("एजेंट से बात करने के लिए 0 दबाएं।")
    or_parts.append("ଏଜେଣ୍ଟଙ୍କ ସହ କଥା ହେବା ପାଇଁ 0 ଦବାନ୍ତୁ।")

    welcome_greetings = {
        "en": f"Welcome to {clean_title} Helpline. Press 1 for English, 2 for Hindi, 3 for Odia.",
        "hi": f"{clean_title} हेल्पलाइन में आपका स्वागत है। अंग्रेजी के लिए 1, हिंदी के लिए 2, उड़िया के लिए 3 दबाएं।",
        "or": f"{clean_title} ହେଲ୍ପଲାଇନକୁ ସ୍ୱାଗତ। ଇଂରାଜୀ ପାଇଁ 1, ହିନ୍ଦୀ ପାଇଁ 2, ଓଡ଼ିଆ ପାଇଁ 3 ଦବାନ୍ତୁ।",
    }
    service_menus = {
        "en": " ".join(en_parts),
        "hi": " ".join(hi_parts),
        "or": " ".join(or_parts),
    }

    existing_max = await session.execute(
        select(IVRConfigVersionModel.version_number).order_by(IVRConfigVersionModel.version_number.desc()).limit(1)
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
    return snapshot
