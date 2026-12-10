"""In-memory live call board: waveform, recordings, sentiment, summary, listen-in."""

from __future__ import annotations

import io
import os
import re
import threading
import time
import wave
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

from telephony.intelligence.call_quality import score_call_session

RECORDINGS_DIR = Path(os.getenv("CALL_RECORDINGS_DIR", "logs/recordings"))
WAVEFORM_BINS = 96
PCM_RATE = 8000


@dataclass
class TranscriptLine:
    role: str  # caller | agent | system
    text: str
    ts: float = field(default_factory=time.time)
    source: str = ""
    phase: str = "ai"  # ai | post_transfer


def _ai_ext() -> str:
    return os.getenv("PBX_AI_EXTENSION", "8000").strip() or "8000"


@dataclass
class LiveCall:
    call_uuid: str
    caller: str = "unknown"
    callee: str = "Jana Seva AI (Ext 8000)"
    status: str = "active"  # active | transferred | ended
    language: str = "en"
    started_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    topic: str = ""
    transferred_to: str = ""
    channel: str = "pbx"  # pbx | voice-test
    ai_extension: str = field(default_factory=_ai_ext)
    agent_extension: str = ""
    transcript: List[TranscriptLine] = field(default_factory=list)
    sentiment_label: str = "neutral"
    sentiment_score: float = 0.0
    emotion: str = "neutral"
    emotion_trend: str = "stable"
    emotion_confidence: float = 0.0
    summary: str = ""
    quality_score: float = 0.5
    listen_in: bool = False
    recording_path: str = ""
    has_recording: bool = False
    recording_bytes: int = 0
    # Rolling waveform peaks (0..1) + live RMS
    waveform: Deque[float] = field(default_factory=lambda: deque(maxlen=WAVEFORM_BINS))
    live_rms: float = 0.0
    # Raw PCM accumulator for WAV finalize (s16le mono 8k)
    _pcm: bytearray = field(default_factory=bytearray, repr=False)

    def to_dict(self, transcript_limit: int = 80) -> Dict[str, Any]:
        lines = self.transcript[-max(1, transcript_limit) :]
        caller_n = sum(1 for t in self.transcript if t.role == "caller")
        agent_n = sum(1 for t in self.transcript if t.role == "agent")
        peaks = list(self.waveform)
        if len(peaks) < WAVEFORM_BINS:
            peaks = ([0.0] * (WAVEFORM_BINS - len(peaks))) + peaks
        parties = {
            "caller": {
                "role": "caller",
                "number": self.caller,
                "label": f"Caller {self.caller}",
            },
            "ai": {
                "role": "ai",
                "number": self.ai_extension,
                "label": f"AI Ext {self.ai_extension}",
            },
            "agent": (
                {
                    "role": "agent",
                    "number": self.agent_extension or self.transferred_to,
                    "label": f"Agent Ext {self.agent_extension or self.transferred_to}",
                }
                if (self.agent_extension or self.transferred_to)
                else None
            ),
        }
        if self.status == "transferred" and parties["agent"]:
            pair_label = (
                f"{self.caller} → AI {self.ai_extension} → Agent {parties['agent']['number']}"
            )
        else:
            pair_label = f"{self.caller} → AI {self.ai_extension}"
        return {
            "call_uuid": self.call_uuid,
            "caller": self.caller,
            "callee": self.callee,
            "status": self.status,
            "language": self.language,
            "started_at": self.started_at,
            "updated_at": self.updated_at,
            "duration_sec": round(max(0.0, time.time() - self.started_at), 1),
            "topic": self.topic,
            "transferred_to": self.transferred_to,
            "ai_extension": self.ai_extension,
            "agent_extension": self.agent_extension or self.transferred_to or "",
            "parties": parties,
            "pair_label": pair_label,
            "channel": self.channel,
            "transcript": [asdict(t) for t in lines],
            "last_line": asdict(lines[-1]) if lines else None,
            "sentiment_label": self.sentiment_label,
            "sentiment_score": self.sentiment_score,
            "emotion": self.emotion,
            "emotion_trend": self.emotion_trend,
            "emotion_confidence": self.emotion_confidence,
            "summary": self.summary,
            "quality_score": self.quality_score,
            "listen_in": self.listen_in,
            "recording_path": self.recording_path,
            "has_recording": self.has_recording,
            "recording_bytes": self.recording_bytes,
            "can_listen": bool(self.transcript) or self.has_recording,
            "can_download": self.has_recording,
            "waveform": [round(float(p), 3) for p in peaks],
            "live_rms": round(float(self.live_rms), 1),
            "analysis": {
                "sentiment": self.sentiment_label,
                "sentiment_score": self.sentiment_score,
                "emotion": self.emotion,
                "trend": self.emotion_trend,
                "confidence": round(float(self.emotion_confidence or 0.0), 2),
                "quality": self.quality_score,
                "topic": self.topic or "general",
                "caller_turns": caller_n,
                "agent_turns": agent_n,
                "turns": caller_n + agent_n,
                "transferred": bool(self.transferred_to),
                "listen_in": self.listen_in,
                "channel": self.channel,
            },
        }


def _build_summary(call: LiveCall) -> str:
    caller_lines = [t.text for t in call.transcript if t.role == "caller"]
    agent_lines = [t.text for t in call.transcript if t.role == "agent"]
    post_n = sum(1 for t in call.transcript if t.phase == "post_transfer" and t.role == "caller")
    topic = (call.topic or "").strip()
    if not topic and caller_lines:
        first = caller_lines[0]
        for key in (
            "caste", "income", "subhadra", "aadhaar", "pan", "voter", "residence",
            "bonafide", "complaint", "certificate",
        ):
            if key in first.lower():
                topic = key
                break
    bits: List[str] = []
    if topic:
        bits.append(f"Topic: {topic}.")
    if caller_lines:
        bits.append(f"Caller raised: {caller_lines[0][:140]}.")
    if agent_lines:
        bits.append(f"AI handled with {len(agent_lines)} replies.")
    bits.append(
        f"Sentiment {call.sentiment_label} ({call.sentiment_score:+.2f}); "
        f"emotion {call.emotion}/{call.emotion_trend}."
    )
    if call.transferred_to:
        bits.append(f"Transferred to Ext {call.transferred_to}.")
        if call.listen_in:
            bits.append("Supervisor listen-in is on for the agent leg.")
        if post_n:
            bits.append(f"Captured {post_n} post-transfer caller utterance(s).")
    if call.has_recording:
        bits.append("Recording available.")
    if call.status == "ended":
        bits.append("Call ended.")
    return " ".join(bits) if bits else "Call in progress — waiting for speech."


def _rms_s16le(pcm: bytes) -> float:
    if not pcm or len(pcm) < 2:
        return 0.0
    try:
        samples = np.frombuffer(pcm[: len(pcm) - (len(pcm) % 2)], dtype="<i2").astype(np.float32)
        if samples.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(samples ** 2)))
    except Exception:
        return 0.0


def _pcm_to_wav_bytes(pcm: bytes, sample_rate: int = PCM_RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


class LiveCallMonitor:
    """Process-local registry of active/recent calls for supervisor UI."""

    def __init__(self, retain_ended_sec: float = 1800.0, max_lines: int = 160) -> None:
        self._lock = threading.RLock()
        self._calls: Dict[str, LiveCall] = {}
        self._retain_ended_sec = retain_ended_sec
        self._max_lines = max_lines
        self._revision = 0
        RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)

    @property
    def revision(self) -> int:
        with self._lock:
            return self._revision

    def _bump(self) -> None:
        self._revision += 1

    def _prune(self) -> None:
        now = time.time()
        dead = [
            uid
            for uid, c in self._calls.items()
            if c.status == "ended" and (now - c.updated_at) > self._retain_ended_sec
        ]
        for uid in dead:
            self._calls.pop(uid, None)

    def _default_recording_path(self, call_uuid: str) -> str:
        return str(RECORDINGS_DIR / f"{call_uuid}.wav")

    def _recompute_locked(self, call: LiveCall) -> None:
        caller_utts = [t.text for t in call.transcript if t.role == "caller"]
        report = score_call_session(
            caller_utts,
            resolved=call.status == "ended" and not call.transferred_to,
        )
        call.quality_score = report.quality_score
        if call.emotion and call.emotion != "neutral":
            emo = call.emotion.lower()
            if emo in ("frustration", "anger", "angry", "frustrated", "distressed", "sad", "concerned"):
                call.sentiment_label = "negative"
                call.sentiment_score = min(report.sentiment_score, -0.35)
            elif emo in ("happy", "satisfied", "positive", "grateful"):
                call.sentiment_label = "positive"
                call.sentiment_score = max(report.sentiment_score, 0.35)
            else:
                call.sentiment_label = report.sentiment_label
                call.sentiment_score = report.sentiment_score
        else:
            call.sentiment_label = report.sentiment_label
            call.sentiment_score = report.sentiment_score
        call.summary = _build_summary(call)

    def _push_peak_locked(self, call: LiveCall, rms: float) -> None:
        # Normalize rough 8k s16 RMS into 0..1 for bars
        peak = max(0.0, min(1.0, rms / 4500.0))
        call.live_rms = rms
        call.waveform.append(peak)

    def start_call(
        self,
        call_uuid: str,
        *,
        caller: str = "unknown",
        callee: str = "Jana Seva AI (Ext 8000)",
        language: str = "en",
        channel: str = "pbx",
        recording_path: str = "",
    ) -> LiveCall:
        with self._lock:
            path = str(recording_path or self._default_recording_path(call_uuid))
            ai_ext = _ai_ext()
            call = LiveCall(
                call_uuid=str(call_uuid),
                caller=str(caller or "unknown"),
                callee=str(callee or f"Jana Seva AI (Ext {ai_ext})"),
                language=str(language or "en"),
                channel=str(channel or "pbx"),
                recording_path=path,
                ai_extension=ai_ext,
                summary="Call connected — waiting for first speech.",
            )
            for _ in range(8):
                call.waveform.append(0.02)
            self._calls[call.call_uuid] = call
            self._bump()
            return call

    def ensure_call(
        self,
        call_uuid: str,
        *,
        caller: str = "unknown",
        callee: str = "Jana Seva AI (Ext 8000)",
        language: str = "en",
        channel: str = "pbx",
    ) -> LiveCall:
        with self._lock:
            existing = self._calls.get(str(call_uuid))
            if existing and existing.status != "ended":
                return existing
            return self.start_call(
                call_uuid,
                caller=caller,
                callee=callee,
                language=language,
                channel=channel,
            )

    def get_call(self, call_uuid: str) -> Optional[LiveCall]:
        with self._lock:
            return self._calls.get(str(call_uuid))

    def is_listen_in(self, call_uuid: str) -> bool:
        with self._lock:
            call = self._calls.get(str(call_uuid))
            return bool(call and call.listen_in and call.status == "transferred")

    def push_pcm(self, call_uuid: str, pcm: bytes) -> None:
        """Append caller PCM for waveform + eventual WAV download."""
        if not pcm:
            return
        with self._lock:
            call = self._calls.get(str(call_uuid))
            if call is None:
                return
            # Cap in-memory PCM (~3 minutes @ 8k s16le mono ≈ 2.88MB)
            max_bytes = PCM_RATE * 2 * 180
            if len(call._pcm) < max_bytes:
                remain = max_bytes - len(call._pcm)
                call._pcm.extend(pcm[:remain])
            rms = _rms_s16le(pcm)
            self._push_peak_locked(call, rms)
            call.updated_at = time.time()
            # Light revision bump for live waveform without flooding: every ~4 frames
            if int(time.time() * 10) % 2 == 0:
                self._bump()

    def push_activity(self, call_uuid: str, *, intensity: float = 0.4, role: str = "caller") -> None:
        """Synthetic waveform pulse for voice-test / text turns (no raw PCM)."""
        with self._lock:
            call = self._calls.get(str(call_uuid))
            if call is None:
                return
            base = 0.55 if role == "caller" else 0.35
            level = max(0.08, min(1.0, base * max(0.15, float(intensity))))
            # Draw a short burst into the ring
            for i in range(6):
                call.waveform.append(level * (0.55 + 0.45 * ((i % 3) / 2.0)))
            call.live_rms = level * 3000.0
            call.updated_at = time.time()
            self._bump()

    def finalize_recording(self, call_uuid: str) -> Optional[str]:
        """Write accumulated PCM (or keep existing file) and mark downloadable."""
        with self._lock:
            call = self._calls.get(str(call_uuid))
            if not call:
                return None
            path = Path(call.recording_path or self._default_recording_path(call.call_uuid))
            path.parent.mkdir(parents=True, exist_ok=True)
            if call._pcm:
                wav = _pcm_to_wav_bytes(bytes(call._pcm))
                path.write_bytes(wav)
                call.recording_bytes = len(wav)
                call.has_recording = True
                call.recording_path = str(path)
            elif path.exists() and path.stat().st_size > 44:
                call.has_recording = True
                call.recording_bytes = path.stat().st_size
                call.recording_path = str(path)
            self._recompute_locked(call)
            self._bump()
            return call.recording_path if call.has_recording else None

    def attach_recording_bytes(self, call_uuid: str, wav_bytes: bytes, *, filename_hint: str = "") -> Optional[str]:
        """Attach a generated WAV/MP3-as-file for voice-test downloads (stored as .wav/.mp3)."""
        if not wav_bytes:
            return None
        with self._lock:
            call = self._calls.get(str(call_uuid))
            if not call:
                return None
            ext = ".mp3" if (filename_hint.endswith(".mp3") or wav_bytes[:3] == b"ID3" or wav_bytes[:2] == b"\xff\xfb") else ".wav"
            path = RECORDINGS_DIR / f"{call.call_uuid}{ext}"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(wav_bytes)
            call.recording_path = str(path)
            call.recording_bytes = len(wav_bytes)
            call.has_recording = True
            # Derive waveform from PCM if WAV
            if ext == ".wav":
                try:
                    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
                        pcm = wf.readframes(wf.getnframes())
                    # Downsample peaks across file
                    step = max(2, (len(pcm) // 2) // WAVEFORM_BINS)
                    samples = np.frombuffer(pcm[: len(pcm) - (len(pcm) % 2)], dtype="<i2")
                    call.waveform.clear()
                    for i in range(0, len(samples), step):
                        chunk = samples[i : i + step]
                        if chunk.size:
                            rms = float(np.sqrt(np.mean(chunk.astype(np.float32) ** 2)))
                            call.waveform.append(max(0.0, min(1.0, rms / 4500.0)))
                except Exception:
                    pass
            self._recompute_locked(call)
            self._bump()
            return call.recording_path

    def recording_file(self, call_uuid: str) -> Optional[Tuple[Path, str]]:
        with self._lock:
            call = self._calls.get(str(call_uuid))
            if not call or not call.has_recording or not call.recording_path:
                # Try finalize first if PCM exists
                pass
            if call and call._pcm and not call.has_recording:
                pass
        # Outside lock finalize may write
        self.finalize_recording(call_uuid)
        with self._lock:
            call = self._calls.get(str(call_uuid))
            if not call or not call.recording_path:
                return None
            path = Path(call.recording_path)
            if not path.exists():
                return None
            media = "audio/mpeg" if path.suffix.lower() == ".mp3" else "audio/wav"
            return path, media

    def add_line(
        self,
        call_uuid: str,
        role: str,
        text: str,
        *,
        source: str = "",
        language: Optional[str] = None,
        topic: Optional[str] = None,
        phase: str = "ai",
        emotion: Optional[Dict[str, Any]] = None,
    ) -> None:
        text = (text or "").strip()
        if not text:
            return
        with self._lock:
            call = self._calls.get(str(call_uuid))
            if call is None:
                call = LiveCall(
                    call_uuid=str(call_uuid),
                    channel="pbx",
                    recording_path=self._default_recording_path(call_uuid),
                )
                self._calls[call.call_uuid] = call
            if language:
                call.language = language
            if topic:
                call.topic = topic
            if emotion:
                call.emotion = str(emotion.get("fused") or emotion.get("emotion") or call.emotion or "neutral")
                call.emotion_trend = str(emotion.get("trend") or call.emotion_trend or "stable")
                try:
                    call.emotion_confidence = float(emotion.get("confidence") or 0.0)
                except Exception:
                    pass
            call.transcript.append(
                TranscriptLine(
                    role=role,
                    text=text,
                    source=source or "",
                    phase=phase if phase in ("ai", "post_transfer") else "ai",
                )
            )
            if len(call.transcript) > self._max_lines:
                call.transcript = call.transcript[-self._max_lines :]
            # Activity pulse for waveform when no PCM
            if role in ("caller", "agent"):
                intensity = min(1.0, 0.25 + len(text) / 180.0)
                base = 0.6 if role == "caller" else 0.38
                for i in range(5):
                    call.waveform.append(max(0.05, min(1.0, base * intensity * (0.5 + 0.5 * ((i % 3) / 2)))))
                call.live_rms = base * intensity * 3200.0
            call.updated_at = time.time()
            if call.status == "ended":
                call.status = "active"
            self._recompute_locked(call)
            self._bump()

    def update_sentiment(
        self,
        call_uuid: str,
        *,
        emotion: Optional[Dict[str, Any]] = None,
        topic: Optional[str] = None,
    ) -> None:
        with self._lock:
            call = self._calls.get(str(call_uuid))
            if not call:
                return
            if emotion:
                call.emotion = str(emotion.get("fused") or emotion.get("emotion") or call.emotion or "neutral")
                call.emotion_trend = str(emotion.get("trend") or call.emotion_trend or "stable")
                try:
                    call.emotion_confidence = float(emotion.get("confidence") or 0.0)
                except Exception:
                    pass
            if topic:
                call.topic = topic
            self._recompute_locked(call)
            call.updated_at = time.time()
            self._bump()

    def mark_transferred(self, call_uuid: str, extension: str, *, listen_in: bool = True) -> None:
        with self._lock:
            call = self._calls.get(str(call_uuid))
            if not call:
                return
            call.status = "transferred"
            call.transferred_to = str(extension)
            call.agent_extension = str(extension)
            call.callee = f"Live Agent Ext {extension}"
            call.listen_in = bool(listen_in)
            call.updated_at = time.time()
            call.transcript.append(
                TranscriptLine(
                    role="system",
                    text=(
                        f"Call transferred to extension {extension}. "
                        + (
                            "Supervisor listen-in enabled — continuing to capture caller audio."
                            if listen_in
                            else "Listen-in off."
                        )
                    ),
                    source="transfer",
                    phase="post_transfer",
                )
            )
            self._recompute_locked(call)
            self._bump()

    def end_call(self, call_uuid: str, reason: str = "") -> None:
        path = None
        with self._lock:
            call = self._calls.get(str(call_uuid))
            if not call:
                return
            call.status = "ended"
            call.listen_in = False
            call.updated_at = time.time()
            if reason:
                call.transcript.append(
                    TranscriptLine(role="system", text=f"Call ended ({reason})", source="hangup")
                )
            pcm_snapshot = bytes(call._pcm) if call._pcm else b""
            rec_path = call.recording_path or self._default_recording_path(call.call_uuid)
        if pcm_snapshot:
            try:
                p = Path(rec_path)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(_pcm_to_wav_bytes(pcm_snapshot))
                path = str(p)
            except Exception:
                path = None
        with self._lock:
            call = self._calls.get(str(call_uuid))
            if call:
                if path:
                    call.recording_path = path
                    call.has_recording = True
                    try:
                        call.recording_bytes = Path(path).stat().st_size
                    except Exception:
                        pass
                self._recompute_locked(call)
                self._bump()
                self._prune()

    def listen_script(self, call_uuid: str, max_chars: int = 1200) -> Optional[str]:
        with self._lock:
            call = self._calls.get(str(call_uuid))
            if not call:
                return None
            parts = [
                f"Call from {call.caller} to {call.callee}.",
                call.summary or "",
                f"Overall sentiment: {call.sentiment_label}.",
            ]
            for t in call.transcript[-12:]:
                if t.role == "system":
                    parts.append(t.text)
                elif t.role == "caller":
                    tag = "After transfer, caller said" if t.phase == "post_transfer" else "Caller said"
                    parts.append(f"{tag}: {t.text}")
                else:
                    parts.append(f"Agent said: {t.text}")
            text = " ".join(p for p in parts if p)
            text = re.sub(r"\s+", " ", text).strip()
            if len(text) > max_chars:
                text = text[: max_chars - 1].rsplit(" ", 1)[0] + "…"
            return text or None

    def snapshot(
        self,
        include_ended: bool = True,
        channels: Optional[Tuple[str, ...]] = ("pbx",),
        refresh_ari: bool = True,
    ) -> Dict[str, Any]:
        ari_state: Dict[str, Any] = {}
        if refresh_ari:
            try:
                from telephony.pbx_ari_sync import apply_ari_to_dispatcher_and_monitor

                ari_state = apply_ari_to_dispatcher_and_monitor() or {}
            except Exception as exc:
                ari_state = {"ok": False, "error": str(exc)}

        with self._lock:
            self._prune()
            calls = list(self._calls.values())
            if channels is not None:
                allowed = set(channels)
                calls = [c for c in calls if c.channel in allowed]
            if not include_ended:
                calls = [c for c in calls if c.status != "ended"]
            calls.sort(key=lambda c: (0 if c.status != "ended" else 1, -c.updated_at))
            active = sum(1 for c in calls if c.status != "ended")
            try:
                from telephony.agent_dispatcher import agent_dispatcher

                extensions_board = agent_dispatcher.snapshot()
            except Exception:
                extensions_board = {
                    "ai_extension": _ai_ext(),
                    "available_count": 0,
                    "total_agents": 0,
                    "extensions": [],
                    "active_pairs": [],
                }
            # Prefer ARI active_pairs (real channels) over transfer-only local pairs
            if ari_state.get("ok") and isinstance(ari_state.get("active_pairs"), list):
                extensions_board = dict(extensions_board)
                extensions_board["active_pairs"] = ari_state.get("active_pairs") or []
                extensions_board["extensions"] = ari_state.get("extensions") or extensions_board.get("extensions")
                extensions_board["available_count"] = ari_state.get("available_count", extensions_board.get("available_count"))
                extensions_board["total_agents"] = ari_state.get("total_agents", extensions_board.get("total_agents"))
                extensions_board["source"] = "ari"
                extensions_board["synced_at"] = ari_state.get("synced_at")
            return {
                "revision": self._revision,
                "active_count": active,
                "total_shown": len(calls),
                "server_ts": time.time(),
                "ai_extension": extensions_board.get("ai_extension") or _ai_ext(),
                "extensions": extensions_board,
                "ari_ok": bool(ari_state.get("ok")) if refresh_ari else None,
                "calls": [c.to_dict() for c in calls],
            }


live_call_monitor = LiveCallMonitor()
