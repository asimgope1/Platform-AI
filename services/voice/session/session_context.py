"""Shared session context and lifecycle state for Pipeline and Hybrid Realtime voice."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional


class SessionState(str, Enum):
    CREATED = "CREATED"
    CONNECTING = "CONNECTING"
    READY = "READY"
    LISTENING = "LISTENING"
    THINKING = "THINKING"
    SPEAKING = "SPEAKING"
    INTERRUPTED = "INTERRUPTED"
    CLOSING = "CLOSING"
    CLOSED = "CLOSED"


@dataclass
class VoiceSessionContext:
    """Trusted, server-derived session identity passed through voice, RAG, and tools."""

    tenant_id: str
    domain_id: Optional[str] = None
    category_id: Optional[str] = None
    language: str = "en"
    mode: str = "pipeline"  # "pipeline" | "realtime"
    session_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    call_uuid: Optional[str] = None
    extension: Optional[str] = None
    state: SessionState = SessionState.CREATED
    active_response_id: int = 0
    permissions: List[str] = field(default_factory=lambda: ["knowledge:read"])
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def next_response_id(self) -> int:
        self.active_response_id += 1
        return self.active_response_id

    def transition(self, new_state: SessionState) -> None:
        self.state = new_state
