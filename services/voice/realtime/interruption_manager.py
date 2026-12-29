"""Thread-safe, response-ID scoped interruption manager for safe barge-in flushing."""

from __future__ import annotations

import threading
from typing import Optional, Set


class InterruptionManager:
    """Tracks active vs. cancelled response tokens so stale audio never plays."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active_response_id: int = 0
        self._cancelled_ids: Set[int] = set()

    def start_response(self) -> int:
        with self._lock:
            self._active_response_id += 1
            return self._active_response_id

    @property
    def active_response_id(self) -> int:
        with self._lock:
            return self._active_response_id

    def cancel_active(self) -> int:
        """Idempotently mark the current response as cancelled and return its ID."""
        with self._lock:
            if self._active_response_id > 0:
                self._cancelled_ids.add(self._active_response_id)
            return self._active_response_id

    def cancel_response(self, response_id: Optional[int]) -> bool:
        """Idempotently cancel a specific response ID. Returns True if newly cancelled."""
        if response_id is None or response_id <= 0:
            return False
        with self._lock:
            if response_id in self._cancelled_ids:
                return False
            self._cancelled_ids.add(response_id)
            return True

    def should_play(self, response_id: int) -> bool:
        """Return False if a chunk belongs to a cancelled or superseded response."""
        with self._lock:
            if response_id in self._cancelled_ids:
                return False
            return response_id == self._active_response_id

    def reset(self) -> None:
        with self._lock:
            self._active_response_id = 0
            self._cancelled_ids.clear()
