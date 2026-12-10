"""
Agent Dispatcher & Extension State Manager for Asterisk PBX.
Tracks live agent extension availability from real ARI/PBX events — no dummy pool.
"""
from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger(__name__)

DEFAULT_AI_EXTENSION = os.getenv("PBX_AI_EXTENSION", "8000").strip() or "8000"


class AgentDispatcher:
    """
    Tracks extension occupancy and selects the next available non-busy agent extension
    for live Asterisk transfers.
    """

    def __init__(self, extensions: Optional[List[str]] = None) -> None:
        raw_env = os.getenv("PBX_AGENT_EXTENSIONS", "")
        # Only real configured extensions — never invent 100/200/300/400 defaults.
        if extensions is not None:
            self.configured_extensions = [e.strip() for e in extensions if str(e).strip()]
        elif raw_env.strip():
            self.configured_extensions = [e.strip() for e in raw_env.split(",") if e.strip()]
        else:
            self.configured_extensions = []

        self.ai_extension = DEFAULT_AI_EXTENSION
        # unknown until ARI/PBX reports — do not fake "idle"
        self._extension_states: Dict[str, str] = {
            ext: "unknown" for ext in self.configured_extensions
        }
        self._extension_source: Dict[str, str] = {
            ext: "config" for ext in self.configured_extensions
        }
        self._active_calls: Dict[str, str] = {}  # call_uuid -> extension
        self._call_callers: Dict[str, str] = {}  # call_uuid -> caller number
        self._last_assigned_index: int = 0
        self._last_ari_sync: float = 0.0

    def get_configured_extensions(self) -> List[str]:
        return list(self.configured_extensions)

    def get_ai_extension(self) -> str:
        return self.ai_extension

    def remember_caller(self, call_uuid: str, caller: str) -> None:
        if call_uuid:
            self._call_callers[str(call_uuid)] = str(caller or "unknown")

    def forget_caller(self, call_uuid: str) -> None:
        self._call_callers.pop(str(call_uuid or ""), None)

    def apply_ari_snapshot(self, state: Dict[str, Any]) -> None:
        """Replace board with live Asterisk ARI endpoints/pairs (source of truth)."""
        if not state or not state.get("ok"):
            return
        self.ai_extension = str(state.get("ai_extension") or self.ai_extension)
        seen: List[str] = []
        new_states: Dict[str, str] = {}
        new_source: Dict[str, str] = {}
        for row in state.get("extensions") or []:
            ext = str(row.get("extension") or "").strip()
            if not ext or ext == self.ai_extension:
                continue
            seen.append(ext)
            new_states[ext] = str(row.get("status") or "unknown")
            new_source[ext] = "ari"
        # Keep env-configured extensions even if briefly missing from ARI
        for ext in self.configured_extensions:
            if ext not in new_states:
                seen.append(ext)
                new_states[ext] = self._extension_states.get(ext, "unknown")
                new_source[ext] = self._extension_source.get(ext, "config")
        # Preserve order: ARI order then any config-only
        ordered: List[str] = []
        for ext in seen:
            if ext not in ordered:
                ordered.append(ext)
        self.configured_extensions = ordered
        self._extension_states = new_states
        self._extension_source = new_source

        # Rebuild active agent pairs from ARI (only when an agent leg exists)
        self._active_calls = {}
        for pair in state.get("active_pairs") or []:
            uid = str(pair.get("call_uuid") or "").strip()
            caller = str(pair.get("caller") or "").strip()
            agent = str(pair.get("agent") or "").strip()
            if uid and caller:
                self._call_callers[uid] = caller
            if uid and agent:
                self._active_calls[uid] = agent
                self._extension_states[agent] = "in_use"
        self._last_ari_sync = time.time()

    def snapshot(self) -> Dict[str, Any]:
        """Supervisor board from last known real state (prefer ARI-applied)."""
        reverse: Dict[str, str] = {ext: uid for uid, ext in self._active_calls.items()}
        agents: List[Dict[str, Any]] = []
        available = 0
        for ext in self.configured_extensions:
            state = self._extension_states.get(ext, "unknown")
            call_uuid = reverse.get(ext)
            caller = self._call_callers.get(call_uuid or "", "") if call_uuid else ""
            is_avail = state == "idle"
            if is_avail:
                available += 1
            agents.append(
                {
                    "extension": ext,
                    "role": "agent",
                    "status": state,
                    "available": is_avail,
                    "call_uuid": call_uuid,
                    "paired_with": caller or None,
                    "pair": (
                        {"caller": caller, "ai": self.ai_extension, "agent": ext}
                        if call_uuid
                        else None
                    ),
                    "source": self._extension_source.get(ext, "unknown"),
                }
            )
        return {
            "ai_extension": self.ai_extension,
            "available_count": available,
            "total_agents": len(self.configured_extensions),
            "extensions": agents,
            "active_pairs": [
                {
                    "call_uuid": uid,
                    "caller": self._call_callers.get(uid, "unknown"),
                    "ai": self.ai_extension,
                    "agent": ext,
                    "label": f"{self._call_callers.get(uid, 'unknown')} → AI {self.ai_extension} → Agent {ext}",
                }
                for uid, ext in self._active_calls.items()
            ],
            "last_ari_sync": self._last_ari_sync or None,
            "source": "ari" if self._last_ari_sync else "local",
        }

    def mark_extension_busy(self, extension: str, call_uuid: Optional[str] = None) -> None:
        ext = str(extension).strip()
        if not ext:
            return
        if ext not in self._extension_states:
            self._extension_states[ext] = "in_use"
            if ext not in self.configured_extensions:
                self.configured_extensions.append(ext)
            self._extension_source[ext] = "transfer"
        self._extension_states[ext] = "in_use"
        if call_uuid:
            self._active_calls[str(call_uuid)] = ext
        logger.info(f"[AgentDispatcher] Extension '{ext}' marked BUSY (call={call_uuid}).")

    def mark_extension_idle(self, extension: str) -> None:
        ext = str(extension).strip()
        self._extension_states[ext] = "idle"
        uuids_to_del = [u for u, e in self._active_calls.items() if e == ext]
        for u in uuids_to_del:
            self._active_calls.pop(u, None)
            self._call_callers.pop(u, None)
        logger.info(f"[AgentDispatcher] Extension '{ext}' marked IDLE.")

    def release_call(self, call_uuid: str) -> None:
        uid = str(call_uuid or "")
        if uid in self._active_calls:
            ext = self._active_calls.pop(uid)
            self._extension_states[ext] = "idle"
            self._call_callers.pop(uid, None)
            logger.info(f"[AgentDispatcher] Call {uid} ended. Released extension '{ext}' to IDLE.")
        else:
            self._call_callers.pop(uid, None)

    def update_from_pbx_event(self, event: Dict[str, Any]) -> None:
        """Process Asterisk PBX status / device_state / extension_status notifications."""
        etype = str(event.get("event", "")).lower()
        ext = str(event.get("extension") or event.get("exten") or event.get("target") or "").strip()
        status = str(event.get("status") or event.get("state") or "").lower()

        if not ext or ext == self.ai_extension:
            return
        if ext not in self._extension_states:
            self._extension_states[ext] = "unknown"
            if ext not in self.configured_extensions:
                self.configured_extensions.append(ext)
            self._extension_source[ext] = "pbx_event"

        if etype in ("extension_status", "device_state", "peer_status", "agent_status"):
            if any(s in status for s in ("idle", "not_inuse", "available")):
                self._extension_states[ext] = "idle"
            elif "ringing" in status:
                self._extension_states[ext] = "ringing"
            elif any(s in status for s in ("busy", "inuse", "hold")):
                self._extension_states[ext] = "busy"
            elif any(s in status for s in ("unavailable", "unregistered", "offline")):
                self._extension_states[ext] = "unavailable"
            logger.info(
                f"[AgentDispatcher] PBX event: Extension {ext} is now {self._extension_states[ext]} ({status})."
            )

    def get_available_extension(self, exclude: Optional[Set[str]] = None) -> str:
        """
        Prefer ARI-idle extensions. Never invent a dummy like 1001 when pool is empty.
        """
        excluded = exclude or set()

        idle_exts = [
            ext
            for ext in self.configured_extensions
            if ext not in excluded and self._extension_states.get(ext) == "idle"
        ]
        if idle_exts:
            chosen = idle_exts[0]
            logger.info(f"[AgentDispatcher] Found idle extension: '{chosen}' from pool {idle_exts}.")
            return chosen

        # Online-but-unknown: still try configured list round-robin only if we have real config
        candidates = [e for e in self.configured_extensions if e not in excluded]
        if candidates:
            self._last_assigned_index = (self._last_assigned_index + 1) % len(candidates)
            chosen = candidates[self._last_assigned_index]
            logger.warning(
                f"[AgentDispatcher] No confirmed-idle agents ({self._extension_states}); "
                f"hunting configured extension '{chosen}'."
            )
            return chosen

        raise RuntimeError("No agent extensions configured or discovered from Asterisk ARI")

    def build_transfer_payload(
        self,
        call_uuid: str,
        target_extension: str,
        reason: str,
        language: str = "en",
        caller_number: Optional[str] = None,
        summary: str = "",
    ) -> Dict[str, Any]:
        fallbacks = [ext for ext in self.configured_extensions if ext != target_extension]
        return {
            "event": "transfer",
            "action": "transfer",
            "uuid": call_uuid,
            "target_extension": target_extension,
            "target": target_extension,
            "extension": target_extension,
            "channel": f"PJSIP/{target_extension}",
            "fallback_extensions": fallbacks,
            "strategy": "hunt_available",
            "reason": reason,
            "caller": caller_number or "unknown",
            "language": language,
            "summary": summary,
            "timestamp": time.time(),
        }


agent_dispatcher = AgentDispatcher()
