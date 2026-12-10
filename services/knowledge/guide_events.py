"""Single hook for "a tenant's guide changed" (upload, publish, archive, delete).

Clears every cache derived from the guide and rebuilds the guide profile in the background, so
the next call answers from the new content without a restart.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Optional

logger = logging.getLogger(__name__)


async def on_guide_changed(tenant_id: str, *, rebuild_profile: bool = True) -> None:
    tenant_id = (tenant_id or "").strip()
    if not tenant_id:
        return
    try:
        from services.conversation.guide_context import invalidate_guide

        invalidate_guide(tenant_id)
    except Exception as exc:  # noqa: BLE001
        logger.debug(f"[GuideEvents] guide cache invalidate skipped: {exc}")
    try:
        from services.conversation.answer_cache import answer_cache

        answer_cache.clear(tenant_id)
    except Exception as exc:  # noqa: BLE001
        logger.debug(f"[GuideEvents] answer cache clear skipped: {exc}")
    try:
        from services.knowledge import tenant_profile

        tenant_profile.reset_cache()
    except Exception as exc:  # noqa: BLE001
        logger.debug(f"[GuideEvents] tenant profile reset skipped: {exc}")
    if rebuild_profile:
        try:
            from services.knowledge.guide_profile import rebuild_guide_profile

            await rebuild_guide_profile(tenant_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"[GuideEvents] guide profile rebuild failed for tenant {tenant_id}: {exc}")
    logger.info(f"[GuideEvents] Guide caches refreshed for tenant {tenant_id}")


def schedule_guide_changed(tenant_id: Optional[str]) -> None:
    """Fire-and-forget variant for request handlers and workers."""
    if not tenant_id:
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    loop.create_task(on_guide_changed(str(tenant_id)))
