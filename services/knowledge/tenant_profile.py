"""Cheap, cached facts about what knowledge a tenant actually has loaded.

Guide-specific rules live in domain packs (``config/domain_packs``); a pack only influences
answers for tenants whose ingested guide matches it, so a farming helpline caller who asks about
PAN never gets the citizen-services PAN answer.

Override with ``IVR_DOMAIN_PACKS`` or the legacy ``IVR_LEGACY_CITIZEN_KNOWLEDGE=on|off|auto``.
"""
from __future__ import annotations

from typing import Any, List, Optional

from services.knowledge import domain_packs


def reset_cache() -> None:
    domain_packs.reset_cache()


async def active_packs_for_tenant(tenant_id: str, session_factory: Optional[Any] = None) -> List[str]:
    """Resolve (and cache) the domain packs that apply to a tenant's ingested guides."""
    await domain_packs.refresh_active_packs(tenant_id, session_factory=session_factory)
    return [p.id for p in domain_packs.active_packs(tenant_id) if not p.always_active]


async def tenant_has_legacy_citizen_corpus(tenant_id: str, session_factory: Optional[Any] = None) -> bool:
    """True when the citizen-services domain pack applies to this tenant."""
    ids = await active_packs_for_tenant(tenant_id, session_factory=session_factory)
    return any(p in ids for p in domain_packs.legacy_pack_ids())
