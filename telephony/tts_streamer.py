"""Producer-Consumer Sentence-Level Streaming TTS for AI IVR.

Queue contract (per stream invocation — call-scoped, never shared):
  Producer: synthesizes sentences (cache hit or synthesize_fn → PCM)
  Consumer: sends PCM via send_pcm_fn in sentence order
  Maximum size: queue_maxsize (default 2) — backpressure via blocking put
  Overflow: not silent-drop; put() waits until consumer drains (bounded memory)
  Cancellation: consumer CancelledError cancels producer; remaining queue items
                are drained without send; metrics.cancelled=True
  Cleanup: producer always emits None sentinel; consumer exits; tasks joined
"""

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Optional

_ABBREV_RE = re.compile(r"\b(?:Rs|Dr|Mr|Mrs|Ms|No|St|etc)\.$", re.IGNORECASE)


def split_sentences(text: str) -> list[str]:
    """Split text into complete sentences (en/hi/or) without breaking abbreviations or numbers."""
    clean = (text or "").strip()
    if not clean:
        return []
    # Split on sentence-ending punctuation (. ! ? ।) followed by whitespace
    parts = re.split(r"(?<=[.!?।])\s+", clean)
    merged: list[str] = []
    for part in parts:
        p = part.strip()
        if not p:
            continue
        if merged and _ABBREV_RE.search(merged[-1]):
            merged[-1] = f"{merged[-1]} {p}"
        else:
            merged.append(p)
    return merged or [clean]


@dataclass
class TTSStreamMetrics:
    tts_request_ts: float = 0.0
    first_tts_audio_ts: float = 0.0
    pcm_conversion_done_ts: float = 0.0
    first_frame_ts: float = 0.0
    last_frame_ts: float = 0.0
    cancellation_ts: Optional[float] = None
    cancellation_completed_ts: Optional[float] = None
    sentences_total: int = 0
    sentences_streamed: int = 0
    cache_hits: int = 0
    cancelled: bool = False
    stale_rejected: bool = False
    queue_max_depth: int = 0
    queue_block_waits: int = 0
    segment_gaps_ms: list[float] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def time_to_first_audio_ms(self) -> float:
        if self.first_tts_audio_ts and self.tts_request_ts:
            return round((self.first_tts_audio_ts - self.tts_request_ts) * 1000.0, 2)
        return 0.0

    @property
    def time_to_first_frame_ms(self) -> float:
        if self.first_frame_ts and self.tts_request_ts:
            return round((self.first_frame_ts - self.tts_request_ts) * 1000.0, 2)
        return 0.0

    @property
    def interruption_to_last_frame_ms(self) -> float:
        if self.cancellation_ts and self.last_frame_ts:
            return round(max(0.0, (self.last_frame_ts - self.cancellation_ts) * 1000.0), 2)
        if self.cancellation_ts and self.first_frame_ts:
            # Cancelled before any further frames after start
            return 0.0
        return 0.0

    @property
    def cancellation_completion_ms(self) -> float:
        if self.cancellation_ts and self.cancellation_completed_ts:
            return round(max(0.0, (self.cancellation_completed_ts - self.cancellation_ts) * 1000.0), 2)
        return 0.0

    @property
    def total_completion_ms(self) -> float:
        end = self.last_frame_ts or self.cancellation_completed_ts or self.cancellation_ts or time.monotonic()
        if self.tts_request_ts:
            return round((end - self.tts_request_ts) * 1000.0, 2)
        return 0.0

    @property
    def max_inter_segment_gap_ms(self) -> float:
        return round(max(self.segment_gaps_ms), 2) if self.segment_gaps_ms else 0.0


async def stream_tts_sentences(
    *,
    text: str,
    synthesize_fn: Callable[[str], Awaitable[bytes]],
    to_pcm8k_fn: Callable[[bytes], bytes],
    send_pcm_fn: Callable[[bytes], Awaitable[None]],
    cache_get_fn: Optional[Callable[[str], Optional[bytes]]] = None,
    cache_put_fn: Optional[Callable[[str, bytes], None]] = None,
    timeout_seconds: float = 12.0,
    queue_maxsize: int = 2,
    is_active_fn: Optional[Callable[[], bool]] = None,
) -> TTSStreamMetrics:
    """Synthesize and stream sentences concurrently using a bounded producer-consumer queue.

    ``is_active_fn`` — when provided and returns False, the stream aborts as cancelled
    (used for reply_seq / turn ownership stale rejection). Does not silently drop;
    remaining queued audio is drained without playback.
    """
    metrics = TTSStreamMetrics(tts_request_ts=time.monotonic())
    sentences = split_sentences(text)
    metrics.sentences_total = len(sentences)
    if not sentences:
        return metrics

    queue: asyncio.Queue[Optional[tuple[int, bytes]]] = asyncio.Queue(maxsize=max(1, queue_maxsize))
    expected_next = 0

    def _still_active() -> bool:
        if is_active_fn is None:
            return True
        try:
            return bool(is_active_fn())
        except Exception:
            return False

    async def _producer() -> None:
        try:
            for idx, sent in enumerate(sentences):
                if not _still_active():
                    metrics.stale_rejected = True
                    metrics.cancelled = True
                    metrics.cancellation_ts = metrics.cancellation_ts or time.monotonic()
                    break
                pcm: Optional[bytes] = None
                if cache_get_fn is not None:
                    cached = cache_get_fn(sent)
                    if cached and len(cached) > 0:
                        pcm = cached
                        metrics.cache_hits += 1
                if pcm is None:
                    raw = await asyncio.wait_for(synthesize_fn(sent), timeout=timeout_seconds)
                    if not metrics.first_tts_audio_ts:
                        metrics.first_tts_audio_ts = time.monotonic()
                    pcm = await asyncio.to_thread(to_pcm8k_fn, raw)
                    if not metrics.pcm_conversion_done_ts:
                        metrics.pcm_conversion_done_ts = time.monotonic()
                    if pcm and cache_put_fn is not None:
                        cache_put_fn(sent, pcm)
                else:
                    if not metrics.first_tts_audio_ts:
                        metrics.first_tts_audio_ts = time.monotonic()
                    if not metrics.pcm_conversion_done_ts:
                        metrics.pcm_conversion_done_ts = metrics.first_tts_audio_ts
                if pcm:
                    if queue.full():
                        metrics.queue_block_waits += 1
                    await queue.put((idx, pcm))
                    metrics.queue_max_depth = max(metrics.queue_max_depth, queue.qsize())
        except asyncio.CancelledError:
            metrics.cancelled = True
            metrics.cancellation_ts = metrics.cancellation_ts or time.monotonic()
            raise
        except Exception as exc:
            metrics.errors.append(str(exc))
        finally:
            try:
                await queue.put(None)
            except Exception:
                pass

    producer_task = asyncio.create_task(_producer())
    try:
        while True:
            if not _still_active():
                metrics.stale_rejected = True
                metrics.cancelled = True
                metrics.cancellation_ts = metrics.cancellation_ts or time.monotonic()
                break
            item = await queue.get()
            if item is None:
                break
            idx, pcm = item
            if idx != expected_next:
                metrics.errors.append(f"out_of_order_segment expected={expected_next} got={idx}")
                # Do not play out-of-order audio
                continue
            expected_next = idx + 1
            if not metrics.first_frame_ts:
                metrics.first_frame_ts = time.monotonic()
            elif metrics.last_frame_ts:
                metrics.segment_gaps_ms.append(
                    round((time.monotonic() - metrics.last_frame_ts) * 1000.0, 2)
                )
            await send_pcm_fn(pcm)
            metrics.last_frame_ts = time.monotonic()
            metrics.sentences_streamed += 1
    except asyncio.CancelledError:
        metrics.cancelled = True
        metrics.cancellation_ts = metrics.cancellation_ts or time.monotonic()
        producer_task.cancel()
        raise
    finally:
        if not producer_task.done():
            producer_task.cancel()
            try:
                await producer_task
            except (asyncio.CancelledError, Exception):
                pass
        # Drain any leftover queued PCM without sending (prevents stale resume)
        drained = 0
        while not queue.empty():
            try:
                leftover = queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            if leftover is not None:
                drained += 1
        if drained and metrics.cancelled:
            # Explicit reason for non-playback of drained audio
            metrics.errors.append(f"drained_unplayed_segments={drained}")
        if metrics.cancelled and metrics.cancellation_completed_ts is None:
            metrics.cancellation_completed_ts = time.monotonic()
    return metrics
