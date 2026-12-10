"""Incremental / streaming partial STT tracker for live IVR audio."""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Optional

logger = logging.getLogger(__name__)


@dataclass
class PartialTranscriptTracker:
    """Runs non-blocking partial STT every ~1.0s of new audio while caller speaks."""

    min_new_bytes: int = 4000  # ~250ms of 8kHz 16-bit mono PCM for near word-by-word updates
    partial_text: str = ""
    predicted_intent: Optional[str] = None
    last_partial_bytes: int = 0
    last_partial_ts: Optional[float] = None
    _task: Optional[asyncio.Task] = field(default=None, init=False, repr=False)

    def reset(self) -> None:
        if self._task is not None and not self._task.done():
            self._task.cancel()
        self._task = None
        self.partial_text = ""
        self.predicted_intent = None
        self.last_partial_bytes = 0
        self.last_partial_ts = None

    def maybe_schedule(
        self,
        pcm_bytes: bytes,
        stt_fn: Callable[[bytes], Awaitable[str]],
    ) -> None:
        if len(pcm_bytes) - self.last_partial_bytes < self.min_new_bytes:
            return
        if self._task is not None and not self._task.done():
            return
        snapshot = bytes(pcm_bytes)
        self.last_partial_bytes = len(snapshot)

        async def _run() -> None:
            try:
                text = (await stt_fn(snapshot) or "").strip()
                if text:
                    self.partial_text = text
                    self.last_partial_ts = time.monotonic()
                    try:
                        from telephony.intent_router import detect_intent

                        self.predicted_intent = detect_intent(text).intent
                    except Exception:
                        pass
                    logger.info(f"[STT Partial] '{text}' (intent={self.predicted_intent})")
            except asyncio.CancelledError:
                pass
            except Exception as exc:  # noqa: BLE001
                logger.debug(f"[STT Partial] skipped: {exc}")

        self._task = asyncio.create_task(_run())
