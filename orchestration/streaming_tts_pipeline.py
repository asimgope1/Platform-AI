"""Sentence-level Streaming LLM -> TTS -> Playback Pipeline for Vachan IVR.

Producer-consumer design:
- Producer streams SSE tokens from OpenRouter via pooled httpx.AsyncClient,
  buffers into meaningful EN/HI/OR sentences via SentenceStreamBuffer, and
  pushes each complete sentence into a bounded asyncio.Queue.
- Consumer synthesizes each sentence immediately in order and forwards audio
  to playback without waiting for the complete LLM response.
- Full cancellation support: cancelling the pipeline stops both tasks and
  drains pending queued sentences immediately (barge-in / hangup safe).
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

from orchestration.voice_agents import SentenceStreamBuffer


@dataclass
class StreamingPipelineMetrics:
    llm_first_token_ms: Optional[float] = None
    first_sentence_ms: Optional[float] = None
    tts_first_audio_ms: Optional[float] = None
    first_playback_ms: Optional[float] = None
    total_ms: Optional[float] = None
    sentence_count: int = 0
    cancelled: bool = False
    sentences: list[str] = field(default_factory=list)


async def run_streaming_llm_to_tts(
    token_stream: Any,
    synthesize_fn: Callable[[str], Awaitable[bytes]],
    play_fn: Callable[[bytes], Awaitable[None]],
    *,
    max_queue_size: int = 4,
    min_sentence_chars: int = 12,
    cancel_event: Optional[asyncio.Event] = None,
) -> StreamingPipelineMetrics:
    """Overlap LLM token generation, sentence TTS synthesis, and ordered playback."""
    t0 = time.perf_counter()
    metrics = StreamingPipelineMetrics()
    buf = SentenceStreamBuffer(min_chars=min_sentence_chars)
    q: asyncio.Queue[Optional[str]] = asyncio.Queue(maxsize=max_queue_size)

    def _is_cancelled() -> bool:
        return cancel_event is not None and cancel_event.is_set()

    async def _producer() -> None:
        try:
            async for ch in token_stream:
                if _is_cancelled():
                    metrics.cancelled = True
                    return
                choices = getattr(ch, "choices", None) or []
                delta = choices[0].delta.content if choices and getattr(choices[0], "delta", None) else None
                if not delta:
                    continue
                if metrics.llm_first_token_ms is None:
                    metrics.llm_first_token_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                for sent in buf.push(delta):
                    if _is_cancelled():
                        metrics.cancelled = True
                        return
                    if metrics.first_sentence_ms is None:
                        metrics.first_sentence_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    metrics.sentences.append(sent)
                    await q.put(sent)
            tail = buf.flush()
            if tail and not _is_cancelled():
                if metrics.first_sentence_ms is None:
                    metrics.first_sentence_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                metrics.sentences.append(tail)
                await q.put(tail)
        finally:
            try:
                q.put_nowait(None)
            except asyncio.QueueFull:
                pass

    async def _consumer() -> None:
        while True:
            if _is_cancelled():
                metrics.cancelled = True
                while not q.empty():
                    try:
                        q.get_nowait()
                        q.task_done()
                    except asyncio.QueueEmpty:
                        break
                return
            item = await q.get()
            try:
                if item is None:
                    return
                audio = await synthesize_fn(item)
                if _is_cancelled():
                    metrics.cancelled = True
                    return
                if audio:
                    if metrics.tts_first_audio_ms is None:
                        metrics.tts_first_audio_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    await play_fn(audio)
                    if metrics.first_playback_ms is None:
                        metrics.first_playback_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    metrics.sentence_count += 1
            finally:
                q.task_done()

    prod_task = asyncio.create_task(_producer())
    cons_task = asyncio.create_task(_consumer())
    try:
        await asyncio.gather(prod_task, cons_task)
    except asyncio.CancelledError:
        metrics.cancelled = True
        for t in (prod_task, cons_task):
            if not t.done():
                t.cancel()
        await asyncio.gather(prod_task, cons_task, return_exceptions=True)
        raise
    finally:
        metrics.total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return metrics
