"""Domain packs: guide-specific rules kept as data in ``config/domain_packs/*.yaml``.

Python code stays domain-neutral; anything that only makes sense for one kind of guide (speech
fixes for scheme names, query expansions, a deterministic answer catalog, assistant scope...) lives
in a pack. A pack is active for a tenant when its ``match.title_markers`` appear in the titles of
that tenant's ingested guide documents. ``always_active`` packs (e.g. locale data) apply
everywhere; ``fail_open`` packs apply while a tenant's corpus is still unknown, preserving the
historic behaviour until the first lookup completes.

Overrides:
  IVR_DOMAIN_PACKS=pack_a,pack_b   force exactly these packs (``none`` disables all)
  IVR_LEGACY_CITIZEN_KNOWLEDGE=on|off|auto   force the citizen-services pack on/off (legacy flag)
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

logger = logging.getLogger(__name__)

PACK_DIR = Path(__file__).resolve().parents[2] / "config" / "domain_packs"
LEGACY_FLAG_ENV = "IVR_LEGACY_CITIZEN_KNOWLEDGE"
_RESOLVE_TTL_SECONDS = 300.0


@dataclass
class DomainPack:
    id: str
    data: Dict[str, Any]
    title_markers: Tuple[str, ...] = ()
    fail_open: bool = False
    always_active: bool = False
    _compiled: Dict[str, List[Tuple[re.Pattern, str]]] = field(default_factory=dict, repr=False)

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    def rules(self, *path: str) -> List[Tuple[re.Pattern, str]]:
        """Compiled (pattern, replacement) rules at ``data[path...]``."""
        key = "/".join(path)
        if key not in self._compiled:
            node: Any = self.data
            for p in path:
                node = (node or {}).get(p) if isinstance(node, dict) else None
            compiled: List[Tuple[re.Pattern, str]] = []
            for rule in node or []:
                try:
                    flags = 0 if str(rule.get("pattern", "")).startswith("(?i)") else re.IGNORECASE
                    compiled.append((re.compile(rule["pattern"], flags), str(rule.get("replacement", ""))))
                except (re.error, KeyError, TypeError) as exc:
                    logger.warning(f"[DomainPacks] bad rule in {self.id}/{key}: {exc}")
            self._compiled[key] = compiled
        return self._compiled[key]


_PACKS: Optional[Dict[str, DomainPack]] = None
_TENANT_PACKS: Dict[str, Tuple[float, Tuple[str, ...]]] = {}
_PENDING: set = set()


def load_packs(force: bool = False) -> Dict[str, DomainPack]:
    global _PACKS
    if _PACKS is not None and not force:
        return _PACKS
    packs: Dict[str, DomainPack] = {}
    for path in sorted(PACK_DIR.glob("*.yaml")):
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"[DomainPacks] failed to load {path.name}: {exc}")
            continue
        pack_id = str(data.get("id") or path.stem)
        markers = tuple(str(m).lower() for m in ((data.get("match") or {}).get("title_markers") or []))
        packs[pack_id] = DomainPack(
            id=pack_id,
            data=data,
            title_markers=markers,
            fail_open=bool(data.get("fail_open", False)),
            always_active=bool(data.get("always_active", False)),
        )
    _PACKS = packs
    return packs


def reset_cache() -> None:
    _TENANT_PACKS.clear()


def set_active_packs(tenant_id: str, pack_ids: List[str]) -> None:
    """Pin the active packs for a tenant (used by tests and after a profile rebuild)."""
    _TENANT_PACKS[tenant_id or ""] = (time.monotonic(), tuple(pack_ids))


def _default_tenant() -> str:
    return os.getenv("IVR_TENANT_ID", "879e9bda-8049-4824-9aa0-fc5e9f0012d9")


def _forced_ids() -> Optional[List[str]]:
    raw = os.getenv("IVR_DOMAIN_PACKS", "").strip()
    if not raw or raw.lower() == "auto":
        return None
    if raw.lower() in ("none", "off", "0"):
        return []
    return [p.strip() for p in raw.split(",") if p.strip()]


def legacy_pack_ids() -> List[str]:
    """Packs that declare ``legacy_env_flag: IVR_LEGACY_CITIZEN_KNOWLEDGE`` in their YAML."""
    return [pid for pid, pack in load_packs().items() if pack.get("legacy_env_flag") == LEGACY_FLAG_ENV]


def _apply_legacy_flag(ids: List[str]) -> List[str]:
    mode = os.getenv(LEGACY_FLAG_ENV, "auto").strip().lower()
    legacy = legacy_pack_ids()
    if mode in ("on", "1", "true", "yes"):
        return ids + [p for p in legacy if p not in ids]
    if mode in ("off", "0", "false", "no"):
        return [i for i in ids if i not in legacy]
    return ids


def match_packs_for_titles(titles: List[str]) -> List[str]:
    lowered = [t.lower() for t in titles if t]
    ids: List[str] = []
    for pack in load_packs().values():
        if pack.always_active:
            continue
        if pack.title_markers and any(m in t for t in lowered for m in pack.title_markers):
            ids.append(pack.id)
    return ids


async def refresh_active_packs(tenant_id: Optional[str] = None, session_factory: Optional[Any] = None) -> List[str]:
    """Resolve which packs apply to a tenant from its ingested guide document titles."""
    tenant_id = tenant_id or _default_tenant()
    try:
        from sqlalchemy import select

        from services.conversation.guide_context import NON_GUIDE_SOURCE_TYPES
        from storage.database import async_session
        from storage.models.document import Document, DocumentChunk

        factory = session_factory or async_session
        async with factory() as session:
            rows = await session.execute(
                select(Document.title)
                .join(DocumentChunk, DocumentChunk.document_id == Document.id)
                .where(Document.tenant_id == tenant_id, Document.source_type.notin_(NON_GUIDE_SOURCE_TYPES))
                .distinct()
            )
            titles = [r[0] for r in rows.all()]
    except Exception as exc:  # noqa: BLE001
        logger.debug(f"[DomainPacks] pack resolution failed for {tenant_id}, keeping fail-open packs: {exc}")
        return [p.id for p in _active(tenant_id)]
    ids = match_packs_for_titles(titles)
    set_active_packs(tenant_id, ids)
    logger.info(f"[DomainPacks] tenant={tenant_id} active packs={ids or 'none'}")
    return ids


def background_loads_enabled() -> bool:
    """Lazy DB loads from hot paths; disabled in tests where each test owns a short-lived event loop."""
    return os.getenv("IVR_GUIDE_BACKGROUND_LOAD", "true").lower() in ("1", "true", "yes")


def _schedule_refresh(tenant_id: str) -> None:
    if tenant_id in _PENDING or not background_loads_enabled():
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    _PENDING.add(tenant_id)

    async def _run() -> None:
        try:
            await refresh_active_packs(tenant_id)
        finally:
            _PENDING.discard(tenant_id)

    loop.create_task(_run())


def _active(tenant_id: str) -> List[DomainPack]:
    packs = load_packs()
    forced = _forced_ids()
    if forced is not None:
        ids = forced
    else:
        hit = _TENANT_PACKS.get(tenant_id)
        if hit is not None:
            ids = list(hit[1])
            if time.monotonic() - hit[0] > _RESOLVE_TTL_SECONDS:
                _schedule_refresh(tenant_id)
        else:
            ids = [p.id for p in packs.values() if p.fail_open]
            _schedule_refresh(tenant_id)
        ids = _apply_legacy_flag(ids)
    out = [packs[i] for i in ids if i in packs]
    out.extend(p for p in packs.values() if p.always_active and p not in out)
    return out


def active_packs(tenant_id: Optional[str] = None) -> List[DomainPack]:
    return _active(tenant_id or _default_tenant())


def is_pack_active(pack_id: str, tenant_id: Optional[str] = None) -> bool:
    return any(p.id == pack_id for p in active_packs(tenant_id))


# ── Aggregated lookups over the active packs ──────────────────────────────────


def apply_phonetic_corrections(text: str, tenant_id: Optional[str] = None) -> str:
    if not text:
        return ""
    for pack in active_packs(tenant_id):
        for pattern, repl in pack.rules("phonetic_corrections"):
            text = pattern.sub(repl, text)
    return text


def apply_query_expansions(text: str, tenant_id: Optional[str] = None) -> str:
    lower = (text or "").lower()
    extras: List[str] = []
    for pack in active_packs(tenant_id):
        for rule in pack.get("query_expansions") or []:
            if str(rule.get("contains", "")).lower() in lower and rule.get("append"):
                extras.append(str(rule["append"]))
    return f"{text} {' '.join(extras)}".strip() if extras else text


def query_anchors(tenant_id: Optional[str] = None) -> List[Tuple[Tuple[str, ...], str]]:
    out: List[Tuple[Tuple[str, ...], str]] = []
    for pack in active_packs(tenant_id):
        for a in pack.get("query_anchors") or []:
            out.append((tuple(str(t).lower() for t in a.get("triggers") or []), str(a.get("expansion") or "")))
    return out


def term_list(key: str, tenant_id: Optional[str] = None) -> Tuple[str, ...]:
    terms: List[str] = []
    for pack in active_packs(tenant_id):
        terms.extend(str(t).lower() for t in pack.get(key) or [])
    return tuple(dict.fromkeys(terms))


def compound_topics(tenant_id: Optional[str] = None) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for pack in active_packs(tenant_id):
        out.extend(pack.get("compound_topics") or [])
    return out


def deterministic_catalog(tenant_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Merged deterministic answer catalog of the active packs, or None when no pack has one."""
    merged: Dict[str, Any] = {"service_catalog": {}, "entity_keywords": {}, "intent_keywords": {}, "special_answers": []}
    found = False
    for pack in active_packs(tenant_id):
        cat = pack.get("deterministic_answers")
        if not cat:
            continue
        found = True
        merged["service_catalog"].update(cat.get("service_catalog") or {})
        merged["entity_keywords"].update(cat.get("entity_keywords") or {})
        for k, v in (cat.get("intent_keywords") or {}).items():
            merged["intent_keywords"].setdefault(k, [])
            merged["intent_keywords"][k].extend(x for x in v if x not in merged["intent_keywords"][k])
        merged["special_answers"].extend(cat.get("special_answers") or [])
    return merged if found else None


def _packs(tenant_id: Optional[str], all_packs: bool) -> List[DomainPack]:
    return list(load_packs().values()) if all_packs else active_packs(tenant_id)


def service_patterns(tenant_id: Optional[str] = None, *, all_packs: bool = False) -> List[Tuple[str, str, Tuple[str, ...]]]:
    out: List[Tuple[str, str, Tuple[str, ...]]] = []
    for pack in _packs(tenant_id, all_packs):
        for sp in pack.get("service_patterns") or []:
            out.append((str(sp["code"]), str(sp["name"]), tuple(str(k).lower() for k in sp.get("keywords") or [])))
    return out


def fact_link_patterns(tenant_id: Optional[str] = None, *, all_packs: bool = False) -> List[str]:
    out: List[str] = []
    for pack in _packs(tenant_id, all_packs):
        out.extend(str(p) for p in pack.get("fact_link_patterns") or [])
    return out


def domain_schema_keywords(category: str, tenant_id: Optional[str] = None, *, all_packs: bool = False) -> Tuple[str, ...]:
    kws: List[str] = []
    for pack in _packs(tenant_id, all_packs):
        schema = pack.get("domain_schema") or {}
        if schema.get("category") == category:
            kws.extend(str(k).lower() for k in schema.get("keywords") or [])
    return tuple(kws)


def intent_departments(tenant_id: Optional[str] = None) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for pack in active_packs(tenant_id):
        out.update(pack.get("intent_departments") or {})
    return out


def stt_prompt_terms(language: str, tenant_id: Optional[str] = None) -> List[str]:
    lang = (language or "en").split("-")[0].lower()
    lang = {"hindi": "hi", "odia": "or", "ory": "or", "english": "en"}.get(lang, lang)
    terms: List[str] = []
    for pack in active_packs(tenant_id):
        terms.extend(str(t) for t in ((pack.get("stt") or {}).get("prompt_terms") or {}).get(lang, []))
    return list(dict.fromkeys(terms))


def stt_rules(kind: str, tenant_id: Optional[str] = None) -> List[Tuple[re.Pattern, str]]:
    """kind: ``corrections`` (all languages) or ``hindi_loanwords``."""
    out: List[Tuple[re.Pattern, str]] = []
    for pack in active_packs(tenant_id):
        out.extend(pack.rules("stt", kind))
    return out


def assistant_profile(tenant_id: Optional[str] = None) -> Optional[Dict[str, str]]:
    for pack in active_packs(tenant_id):
        prof = pack.get("assistant")
        if prof:
            return dict(prof)
    return None


def locations() -> Tuple[Dict[str, str], Dict[str, Tuple[str, str]]]:
    states: Dict[str, str] = {}
    cities: Dict[str, Tuple[str, str]] = {}
    for pack in load_packs().values():
        loc = pack.get("locations") or {}
        states.update({str(k): str(v) for k, v in (loc.get("states") or {}).items()})
        cities.update({str(k): (str(v[0]), str(v[1])) for k, v in (loc.get("cities") or {}).items()})
    return states, cities
