"""TRAI DNC/DND Suppression & Outbound Call-Attempt Throttling (Section 1.2)."""

from __future__ import annotations

import time
from collections import deque


class DNCAndThrottleManager:
    """Manages Do-Not-Call (DNC/DND) suppression and per-minute outbound throttling."""

    def __init__(self, *, max_calls_per_minute: int = 30) -> None:
        self._dnc_numbers: set[str] = set()
        self._max_calls_per_minute = max(1, max_calls_per_minute)
        self._attempt_timestamps: deque[float] = deque()

    @staticmethod
    def _normalize(phone: str) -> str:
        digits = "".join(ch for ch in (phone or "") if ch.isdigit())
        return digits[-10:] if len(digits) >= 10 else digits

    def add_dnc(self, phone: str) -> None:
        norm = self._normalize(phone)
        if norm:
            self._dnc_numbers.add(norm)

    def is_dnc(self, phone: str) -> bool:
        return self._normalize(phone) in self._dnc_numbers

    def can_dial(self, phone: str, *, now: float | None = None) -> tuple[bool, str]:
        if self.is_dnc(phone):
            return False, "dnc_suppressed"
        ts = now if now is not None else time.monotonic()
        cutoff = ts - 60.0
        while self._attempt_timestamps and self._attempt_timestamps[0] < cutoff:
            self._attempt_timestamps.popleft()
        if len(self._attempt_timestamps) >= self._max_calls_per_minute:
            return False, "throttled"
        self._attempt_timestamps.append(ts)
        return True, "allowed"
