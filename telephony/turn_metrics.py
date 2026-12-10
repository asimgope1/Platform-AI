"""Per-turn monotonic latency observability for IVR calls."""

import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, Optional


def _diff_ms(start: Optional[float], end: Optional[float]) -> Optional[float]:
    if start is None or end is None:
        return None
    return round(max(0.0, (end - start) * 1000.0), 2)


@dataclass
class TurnMetrics:
    call_uuid: str
    turn_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    reply_seq: Optional[int] = None
    language: Optional[str] = None
    tts_provider: Optional[str] = None
    tts_voice: Optional[str] = None
    response_char_count: Optional[int] = None
    segment_count: Optional[int] = None
    status: str = "in_progress"

    caller_speech_start: Optional[float] = None
    caller_speech_end: Optional[float] = None
    stt_start: Optional[float] = None
    stt_final: Optional[float] = None
    intent_detection_start: Optional[float] = None
    intent_detection_end: Optional[float] = None
    rag_start: Optional[float] = None
    rag_end: Optional[float] = None
    llm_start: Optional[float] = None
    llm_first_token: Optional[float] = None
    first_sentence_ready: Optional[float] = None
    tts_start: Optional[float] = None
    tts_first_audio: Optional[float] = None
    audiosocket_first_frame: Optional[float] = None
    last_audio_frame: Optional[float] = None
    response_audio_complete: Optional[float] = None
    interruption_detected: Optional[float] = None
    cancellation_requested: Optional[float] = None
    cancellation_completed: Optional[float] = None
    queue_max_depth: Optional[int] = None
    queue_overflow_events: Optional[int] = None
    tts_error: Optional[str] = None
    transport_error: Optional[str] = None

    _emitted: bool = field(default=False, init=False, repr=False)

    def mark(self, event_name: str, ts: Optional[float] = None) -> None:
        if hasattr(self, event_name) and getattr(self, event_name) is None:
            setattr(self, event_name, ts if ts is not None else time.monotonic())

    def to_summary(self, status: Optional[str] = None) -> Dict[str, Any]:
        final_status = status or self.status
        return {
            "event": "ivr_turn_metrics",
            "call_uuid": self.call_uuid,
            "turn_id": self.turn_id,
            "reply_seq": self.reply_seq,
            "language": self.language,
            "tts_provider": self.tts_provider,
            "tts_voice": self.tts_voice,
            "response_char_count": self.response_char_count,
            "segment_count": self.segment_count,
            "status": final_status,
            "speech_duration_ms": _diff_ms(self.caller_speech_start, self.caller_speech_end),
            "endpointing_silence_wait_ms": _diff_ms(self.caller_speech_end, self.stt_start),
            "stt_processing_ms": _diff_ms(self.stt_start, self.stt_final),
            "intent_detection_ms": _diff_ms(self.intent_detection_start, self.intent_detection_end),
            "rag_retrieval_ms": _diff_ms(self.rag_start, self.rag_end),
            "llm_time_to_first_token_ms": _diff_ms(self.llm_start, self.llm_first_token),
            "first_sentence_generation_ms": _diff_ms(self.stt_final, self.first_sentence_ready),
            "tts_first_audio_ms": _diff_ms(self.tts_start, self.tts_first_audio),
            "first_frame_delivery_ms": _diff_ms(self.tts_start, self.audiosocket_first_frame),
            "audiosocket_first_frame_ms": _diff_ms(self.tts_first_audio, self.audiosocket_first_frame),
            "caller_speech_end_to_first_audio_ms": _diff_ms(self.caller_speech_end, self.audiosocket_first_frame),
            "total_speech_delivery_ms": _diff_ms(self.audiosocket_first_frame, self.last_audio_frame or self.response_audio_complete),
            "interruption_to_last_frame_ms": _diff_ms(self.interruption_detected, self.last_audio_frame),
            "cancellation_completion_ms": _diff_ms(self.cancellation_requested, self.cancellation_completed),
            "total_response_generation_ms": _diff_ms(self.stt_final, self.response_audio_complete),
            "queue_max_depth": self.queue_max_depth,
            "queue_overflow_events": self.queue_overflow_events,
            "tts_error": self.tts_error,
            "transport_error": self.transport_error,
        }

    def emit_summary(self, log: logging.Logger, status: Optional[str] = None) -> Optional[Dict[str, Any]]:
        if self._emitted:
            return None
        self._emitted = True
        if status:
            self.status = status
        summary = self.to_summary(status=self.status)
        log.info(json.dumps(summary))
        return summary
