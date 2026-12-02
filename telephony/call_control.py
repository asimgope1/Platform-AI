"""Com-One Phase 2: Skill-based Queues, Hold/Resume/Forward, Call Recording & CDR."""

from __future__ import annotations

import json
import os
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Deque, Dict, List, Optional


class CallMediaState(str, Enum):
    ACTIVE = "active"
    ON_HOLD = "on_hold"
    FORWARDED = "forwarded"
    ENDED = "ended"


@dataclass
class CDRRecord:
    call_uuid: str
    caller: str = "unknown"
    queue: str = "general"
    agent_ext: Optional[str] = None
    start_ts: float = field(default_factory=time.time)
    end_ts: Optional[float] = None
    duration_sec: float = 0.0
    disposition: str = "ANSWERED"
    hold_count: int = 0
    forwarded_to: Optional[str] = None
    recording_path: Optional[str] = None


class CallQueueManager:
    """Manages skill/department queues and multi-extension agent assignment."""

    def __init__(self, skill_extensions: Optional[Dict[str, List[str]]] = None) -> None:
        self._skill_extensions: Dict[str, List[str]] = skill_extensions or {
            "citizen_services": ["200", "100"],
            "general": ["200", "100", "400"],
        }
        self._queues: Dict[str, Deque[str]] = {}
        self._busy_extensions: Dict[str, str] = {}

    def register_skill(self, skill: str, extensions: List[str]) -> None:
        self._skill_extensions[skill] = list(extensions)

    def enqueue(self, call_uuid: str, skill: str = "general") -> int:
        q = self._queues.setdefault(skill, deque())
        if call_uuid not in q:
            q.append(call_uuid)
        return len(q)

    def assign_agent(self, call_uuid: str, skill: str = "general") -> Optional[str]:
        candidates = self._skill_extensions.get(skill) or self._skill_extensions.get("general", [])
        for ext in candidates:
            if ext not in self._busy_extensions:
                self._busy_extensions[ext] = call_uuid
                q = self._queues.get(skill)
                if q and call_uuid in q:
                    q.remove(call_uuid)
                return ext
        return None

    def release_agent(self, call_uuid: str) -> Optional[str]:
        for ext, active_uuid in list(self._busy_extensions.items()):
            if active_uuid == call_uuid:
                del self._busy_extensions[ext]
                return ext
        return None

    def queue_depth(self, skill: str = "general") -> int:
        return len(self._queues.get(skill, ()))


class CallControlManager:
    """Manages Hold/Resume/Forward state, Recording paths, and CDR persistence."""

    def __init__(self, cdr_path: Optional[str] = None, recordings_dir: Optional[str] = None) -> None:
        self._calls: Dict[str, CallMediaState] = {}
        self._cdrs: Dict[str, CDRRecord] = {}
        self._cdr_path = Path(cdr_path or os.getenv("CDR_LOG_PATH", "logs/cdr.jsonl"))
        self._recordings_dir = Path(recordings_dir or os.getenv("CALL_RECORDINGS_DIR", "logs/recordings"))

    def start_call(
        self,
        call_uuid: str,
        caller: str = "unknown",
        queue: str = "general",
        agent_ext: Optional[str] = None,
        enable_recording: bool = True,
    ) -> CDRRecord:
        self._calls[call_uuid] = CallMediaState.ACTIVE
        rec_path = str(self._recordings_dir / f"{call_uuid}.wav") if enable_recording else None
        cdr = CDRRecord(
            call_uuid=call_uuid,
            caller=caller,
            queue=queue,
            agent_ext=agent_ext,
            recording_path=rec_path,
        )
        self._cdrs[call_uuid] = cdr
        return cdr

    def hold_call(self, call_uuid: str) -> bool:
        if self._calls.get(call_uuid) != CallMediaState.ACTIVE:
            return False
        self._calls[call_uuid] = CallMediaState.ON_HOLD
        if call_uuid in self._cdrs:
            self._cdrs[call_uuid].hold_count += 1
        return True

    def resume_call(self, call_uuid: str) -> bool:
        if self._calls.get(call_uuid) != CallMediaState.ON_HOLD:
            return False
        self._calls[call_uuid] = CallMediaState.ACTIVE
        return True

    def forward_call(self, call_uuid: str, target_ext: str) -> bool:
        if call_uuid not in self._calls or self._calls[call_uuid] == CallMediaState.ENDED:
            return False
        self._calls[call_uuid] = CallMediaState.FORWARDED
        if call_uuid in self._cdrs:
            self._cdrs[call_uuid].forwarded_to = target_ext
            self._cdrs[call_uuid].disposition = "FORWARDED"
        return True

    def end_call(self, call_uuid: str, disposition: Optional[str] = None) -> Optional[CDRRecord]:
        cdr = self._cdrs.get(call_uuid)
        if not cdr:
            return None
        if self._calls.get(call_uuid) == CallMediaState.ENDED:
            return cdr
        self._calls[call_uuid] = CallMediaState.ENDED
        cdr.end_ts = time.time()
        cdr.duration_sec = round(max(0.0, cdr.end_ts - cdr.start_ts), 3)
        if disposition:
            cdr.disposition = disposition
        self._cdr_path.parent.mkdir(parents=True, exist_ok=True)
        with self._cdr_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(cdr)) + "\n")
        return cdr

    def get_state(self, call_uuid: str) -> Optional[CallMediaState]:
        return self._calls.get(call_uuid)

    def record_survey(self, call_uuid: str, rating: int, comment: str = "") -> Dict[str, object]:
        """Record a 1-5 post-call quality survey rating."""
        if not (1 <= int(rating) <= 5):
            raise ValueError("Survey rating must be between 1 and 5")
        entry = {
            "call_uuid": call_uuid,
            "rating": int(rating),
            "comment": comment,
            "timestamp": time.time(),
        }
        survey_path = self._cdr_path.parent / "surveys.jsonl"
        survey_path.parent.mkdir(parents=True, exist_ok=True)
        with survey_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        return entry


call_control_manager = CallControlManager()
