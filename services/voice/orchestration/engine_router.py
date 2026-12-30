"""Feature-flagged router selecting 'pipeline' (default) vs. 'realtime' voice mode."""

from __future__ import annotations

import os
import threading
from typing import Optional

_SLOT_LOCK = threading.Lock()
_ACTIVE_REALTIME_SESSIONS = 0


def _flag(name: str, default: str = "false") -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "on")


def max_realtime_sessions() -> int:
    try:
        return max(1, int(os.getenv("REALTIME_MAX_CONCURRENT_SESSIONS", "80")))
    except ValueError:
        return 80


def active_realtime_sessions() -> int:
    with _SLOT_LOCK:
        return _ACTIVE_REALTIME_SESSIONS


def try_acquire_realtime_slot() -> bool:
    """Atomically reserve a realtime slot; returns False when at capacity (fall back to pipeline)."""
    global _ACTIVE_REALTIME_SESSIONS
    cap = max_realtime_sessions()
    with _SLOT_LOCK:
        if _ACTIVE_REALTIME_SESSIONS >= cap:
            return False
        _ACTIVE_REALTIME_SESSIONS += 1
        return True


def release_realtime_slot() -> None:
    """Release a previously acquired realtime slot safely."""
    global _ACTIVE_REALTIME_SESSIONS
    with _SLOT_LOCK:
        if _ACTIVE_REALTIME_SESSIONS > 0:
            _ACTIVE_REALTIME_SESSIONS -= 1


def select_voice_engine(
    *,
    domain_realtime_enabled: bool = False,
    extension: Optional[str] = None,
    test_extension: Optional[str] = None,
) -> str:
    """Return 'realtime' only when every global, domain, routing, and capacity gate passes."""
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
    if active_realtime_sessions() >= max_realtime_sessions():
        return "pipeline"
    return "realtime"
