"""AI Conversation Intelligence & Orchestration: Memory, Summarisation, Department Routing, and Event Tracking."""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from telephony.call_control import CallQueueManager


@dataclass
class ConversationTurn:
    role: str
    text: str
    intent: str = "general"
    sentiment: str = "neutral"
    language: str = "en"
    timestamp: float = field(default_factory=time.time)


@dataclass
class AIEvent:
    event_type: str
    call_uuid: str
    payload: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


class ConversationMemory:
    """Maintains multi-turn conversation history and generates structured call summaries."""

    def __init__(self, max_turns: int = 20) -> None:
        self._max_turns = max_turns
        self._turns: Dict[str, List[ConversationTurn]] = {}

    def add_turn(
        self,
        call_uuid: str,
        role: str,
        text: str,
        intent: str = "general",
        sentiment: str = "neutral",
        language: str = "en",
    ) -> ConversationTurn:
        turn = ConversationTurn(
            role=role,
            text=text,
            intent=intent,
            sentiment=sentiment,
            language=language,
        )
        history = self._turns.setdefault(call_uuid, [])
        history.append(turn)
        if len(history) > self._max_turns:
            self._turns[call_uuid] = history[-self._max_turns :]
        return turn

    def get_history(self, call_uuid: str) -> List[ConversationTurn]:
        return list(self._turns.get(call_uuid, []))

    def summarize_call(self, call_uuid: str) -> Dict[str, Any]:
        history = self._turns.get(call_uuid, [])
        caller_turns = [t for t in history if t.role == "caller"]
        intents = list(dict.fromkeys(t.intent for t in caller_turns if t.intent != "general"))
        languages = list(dict.fromkeys(t.language for t in history))
        last_sentiment = caller_turns[-1].sentiment if caller_turns else "neutral"
        return {
            "call_uuid": call_uuid,
            "turn_count": len(history),
            "caller_inquiries": [t.text for t in caller_turns],
            "detected_intents": intents or ["general"],
            "languages": languages or ["en"],
            "last_sentiment": last_sentiment,
        }


class DepartmentRouter:
    """Maps detected intents/topics to departments and assigns an available agent."""

    DEFAULT_INTENT_DEPARTMENT: Dict[str, str] = {
        "subhadra": "welfare_schemes",
        "caste_certificate": "revenue_certificates",
        "income_certificate": "revenue_certificates",
        "residence_certificate": "revenue_certificates",
        "pan_card": "identity_services",
        "aadhaar": "identity_services",
        "voter_id": "identity_services",
        "complaint": "grievance_desk",
        "human_agent": "general",
    }

    def __init__(self, queue_manager: Optional[CallQueueManager] = None) -> None:
        self.queue_manager = queue_manager or CallQueueManager(
            {
                "welfare_schemes": ["200", "100"],
                "revenue_certificates": ["100", "200"],
                "identity_services": ["400", "200"],
                "grievance_desk": ["200", "400"],
                "general": ["200", "100", "400"],
            }
        )

    def resolve_department(self, intent: str) -> str:
        return self.DEFAULT_INTENT_DEPARTMENT.get((intent or "").lower(), "general")

    def route_call(self, call_uuid: str, intent: str) -> Dict[str, Optional[str]]:
        department = self.resolve_department(intent)
        ext = self.queue_manager.assign_agent(call_uuid, skill=department)
        if ext is None:
            self.queue_manager.enqueue(call_uuid, skill=department)
        return {"department": department, "assigned_extension": ext}


class AIEventTracker:
    """Records structured AI orchestration events for external API/webhook consumption."""

    def __init__(self, log_path: Optional[str] = None) -> None:
        self._log_path = Path(log_path or os.getenv("AI_EVENTS_LOG_PATH", "logs/ai_events.jsonl"))
        self._events: Dict[str, List[AIEvent]] = {}

    def emit(self, event_type: str, call_uuid: str, payload: Optional[Dict[str, Any]] = None) -> AIEvent:
        ev = AIEvent(event_type=event_type, call_uuid=call_uuid, payload=payload or {})
        self._events.setdefault(call_uuid, []).append(ev)
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        with self._log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(ev)) + "\n")
        return ev

    def get_events(self, call_uuid: str) -> List[AIEvent]:
        return list(self._events.get(call_uuid, []))
