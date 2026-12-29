"""Feature-flagged router selecting 'pipeline' (default) vs. 'realtime' voice mode."""

from __future__ import annotations

import os
from typing import Optional


def _flag(name: str, default: str = "false") -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "on")


def select_voice_engine(
    *,
    domain_realtime_enabled: bool = False,
    extension: Optional[str] = None,
    test_extension: Optional[str] = None,
) -> str:
    """Return 'realtime' only when every global, domain, and routing gate is enabled."""
    if not _flag("VACHAN_REALTIME_ENABLED", "false"):
        return "pipeline"
    if not _flag("REALTIME_PROVIDER_ENABLED", "false"):
        return "pipeline"
    if not domain_realtime_enabled:
        return "pipeline"
    if _flag("REALTIME_TEST_EXTENSION_ENABLED", "false"):
        expected = test_extension or os.getenv("REALTIME_TEST_EXTENSION", "").strip()
        if not expected or extension != expected:
            return "pipeline"
    return "realtime"
