"""Lightweight per-turn first-audio latency telemetry (observability only)."""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

DEFAULT_TELEMETRY_PATH = Path("logs/turn_latency.jsonl")
_WRITE_LOCK = threading.Lock()


def _ns_to_ms(start_ns: Optional[int], end_ns: Optional[int]) -> Optional[float]:
    if start_ns is None or end_ns is None or end_ns < start_ns:
        return None
    return round((end_ns - start_ns) / 1_000_000.0, 3)


@dataclass
class TurnLatencyTracker:
    call_id: str
    turn_id: str
    language: str = "en"
    output_path: Optional[Path] = None
    marks_ns: Dict[str, int] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    _finalized: bool = False

    def mark(self, stage: str, ts_ns: Optional[int] = None) -> None:
        """Record monotonic nanosecond timestamp for a stage (first mark wins)."""
        if stage not in self.marks_ns:
            self.marks_ns[stage] = ts_ns if ts_ns is not None else time.perf_counter_ns()

    def set_metadata(self, **kwargs: Any) -> None:
        for k, v in kwargs.items():
            if k not in ("caller", "caller_number", "phone", "transcript", "raw_transcript", "audio", "pcm"):
                self.metadata[k] = v

    def build_record(self, status: str = "complete") -> Dict[str, Any]:
        """Build structured latency record.

        Duration semantics:
        - end_of_speech_to_first_pcm_ms: vad_utterance_complete -> first_pcm_frame_sent
        - stt_duration_ms: audio_enhancement_complete -> whisper_stt_complete
        - intelligence_duration_ms: whisper_stt_complete -> conversation_intelligence_complete
        - normalization_duration_ms: stt_normalization_start -> stt_normalization_complete_or_bypass (substage of response_generation)
        - response_generation_duration_ms: response_generation_start -> response_generation_complete (includes normalization)
        - first_tts_sentence_duration_ms: response_generation_complete -> first_tts_sentence_complete
        - first_pcm_delivery_ms: first_tts_sentence_complete -> first_pcm_frame_sent
        """
        m = self.marks_ns
        vad = m.get("vad_utterance_complete")
        enh = m.get("audio_enhancement_complete")
        stt = m.get("whisper_stt_complete")
        intel = m.get("conversation_intelligence_complete")
        norm_start = m.get("stt_normalization_start")
        norm_end = m.get("stt_normalization_complete_or_bypass")
        resp_start = m.get("response_generation_start")
        resp_end = m.get("response_generation_complete") or m.get("ai_response_ready")
        tts1 = m.get("first_tts_sentence_complete")
        pcm1 = m.get("first_pcm_frame_sent")

        norm_ms = _ns_to_ms(norm_start, norm_end)
        if norm_ms is None and "normalization_latency_ms" in self.metadata:
            norm_ms = float(self.metadata.get("normalization_latency_ms") or 0.0)

        return {
            "call_id": self.call_id,
            "turn_id": self.turn_id,
            "language": self.language,
            "status": status,
            "response_path": self.metadata.get("response_path", ""),
            "tts_cache_hit": bool(self.metadata.get("tts_cache_hit", False)),
            "normalization_attempted": bool(self.metadata.get("normalization_attempted", False)),
            "normalization_skipped_reason": self.metadata.get("normalization_skipped_reason", ""),
            "normalization_latency_ms": self.metadata.get("normalization_latency_ms", 0.0),
            "multi_sentence": bool(self.metadata.get("multi_sentence", False)),
            "end_of_speech_to_first_pcm_ms": _ns_to_ms(vad, pcm1),
            "stt_duration_ms": _ns_to_ms(enh or vad, stt),
            "intelligence_duration_ms": _ns_to_ms(stt, intel),
            "normalization_duration_ms": norm_ms,
            "response_generation_duration_ms": _ns_to_ms(resp_start, resp_end),
            "first_tts_sentence_duration_ms": _ns_to_ms(resp_end, tts1),
            "first_pcm_delivery_ms": _ns_to_ms(tts1, pcm1),
        }

    def finalize(self, status: str = "complete") -> Dict[str, Any]:
        if self._finalized:
            return self.build_record(status=status)
        self._finalized = True
        record = self.build_record(status=status)
        path = self.output_path or Path(os.getenv("IVR_TURN_LATENCY_LOG", str(DEFAULT_TELEMETRY_PATH)))
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps(record, ensure_ascii=False) + "\n"
            with _WRITE_LOCK:
                with path.open("a", encoding="utf-8") as fh:
                    fh.write(line)
        except Exception:
            pass
        return record
