"""Pull live extension + channel state from Asterisk ARI (no dummy data)."""

from __future__ import annotations

import base64
import json
import logging
import os
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

_CACHE: Dict[str, Any] = {"ts": 0.0, "payload": None}
_CACHE_TTL_SEC = float(os.getenv("PBX_ARI_SYNC_TTL_SEC", "2.0"))


def _ari_base() -> str:
    return (
        os.getenv("PBX_ARI_BASE_URL")
        or os.getenv("ARI_BASE_URL")
        or "http://192.168.1.133:8088"
    ).rstrip("/")


def _ari_auth_header() -> str:
    user = os.getenv("PBX_ARI_USER") or os.getenv("ARI_USER") or "pbxai"
    password = os.getenv("PBX_ARI_PASSWORD") or os.getenv("ARI_PASSWORD") or "pbxai_stt_local"
    return "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode()


def _ari_get(path: str, timeout: float = 4.0) -> Any:
    url = f"{_ari_base()}/ari{path}"
    req = urllib.request.Request(url)
    req.add_header("Authorization", _ari_auth_header())
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode() or "null"
        return json.loads(body)


def _map_endpoint_state(state: str, channel_ids: List[str]) -> str:
    st = (state or "").lower()
    if channel_ids:
        return "in_use"
    if st in ("online",):
        return "idle"
    if st in ("offline", "unknown"):
        return "unavailable"
    return st or "unknown"


def _parse_audiosocket_uuid(app_data: str) -> str:
    # "uuid,127.0.0.1:9092"
    raw = (app_data or "").strip()
    if not raw:
        return ""
    return raw.split(",", 1)[0].strip()


def fetch_pbx_live_state(force: bool = False) -> Dict[str, Any]:
    """Return real Asterisk endpoints + AI-bound channels from ARI."""
    now = time.time()
    if (
        not force
        and _CACHE["payload"] is not None
        and (now - float(_CACHE["ts"])) < _CACHE_TTL_SEC
    ):
        return dict(_CACHE["payload"])

    ai_ext = (os.getenv("PBX_AI_EXTENSION", "8000").strip() or "8000")
    try:
        endpoints = _ari_get("/endpoints")
        channels = _ari_get("/channels")
    except Exception as exc:
        logger.warning("[PBX ARI] sync failed: %s", exc)
        payload = {
            "ok": False,
            "error": str(exc),
            "ai_extension": ai_ext,
            "extensions": [],
            "active_pairs": [],
            "channels": [],
            "synced_at": now,
            "source": "ari_error",
        }
        _CACHE["ts"] = now
        _CACHE["payload"] = payload
        return dict(payload)

    ext_rows: List[Dict[str, Any]] = []
    for ep in endpoints or []:
        if str(ep.get("technology") or "").upper() != "PJSIP":
            continue
        resource = str(ep.get("resource") or "").strip()
        if not resource or resource == ai_ext:
            continue
        channel_ids = list(ep.get("channel_ids") or [])
        status = _map_endpoint_state(str(ep.get("state") or ""), channel_ids)
        ext_rows.append(
            {
                "extension": resource,
                "role": "agent",
                "status": status,
                "available": status == "idle",
                "online": str(ep.get("state") or "").lower() == "online" or bool(channel_ids),
                "channel_ids": channel_ids,
                "call_uuid": None,
                "paired_with": None,
                "pair": None,
                "source": "ari",
            }
        )

    pairs: List[Dict[str, Any]] = []
    chan_rows: List[Dict[str, Any]] = []
    for ch in channels or []:
        dialplan = ch.get("dialplan") or {}
        exten = str(dialplan.get("exten") or "").strip()
        caller = (ch.get("caller") or {}) if isinstance(ch.get("caller"), dict) else {}
        connected = (ch.get("connected") or {}) if isinstance(ch.get("connected"), dict) else {}
        caller_num = str(caller.get("number") or caller.get("name") or "").strip() or "unknown"
        connected_num = str(connected.get("number") or connected.get("name") or "").strip()
        app_name = str(dialplan.get("app_name") or "")
        app_data = str(dialplan.get("app_data") or "")
        # Only AudioSocket app_data carries the real IVR uuid — never treat
        # Playback/custom dialplan data (e.g. "custom/ai-welcome") as a call id.
        is_audiosocket = "AudioSocket" in app_name
        call_uuid = _parse_audiosocket_uuid(app_data) if is_audiosocket else ""
        if not call_uuid and is_audiosocket:
            call_uuid = str(ch.get("id") or "")
        name = str(ch.get("name") or "")
        # Endpoint from channel name PJSIP/200-...
        endpoint = ""
        if name.startswith("PJSIP/"):
            endpoint = name.split("/", 1)[1].split("-", 1)[0]

        row = {
            "channel_id": ch.get("id"),
            "name": name,
            "state": ch.get("state"),
            "caller": caller_num,
            "endpoint": endpoint,
            "dialed_exten": exten,
            "connected": connected_num,
            "call_uuid": call_uuid or None,
            "app_name": dialplan.get("app_name"),
        }
        chan_rows.append(row)

        # Live desk pairs = real AudioSocket legs on the AI extension only.
        if is_audiosocket and call_uuid and (exten == ai_ext or bool(endpoint)):
            agent = connected_num if connected_num and connected_num != ai_ext else ""
            who = caller_num if caller_num != "unknown" else (endpoint or caller_num)
            label = f"{who} → AI {ai_ext}"
            if agent:
                label = f"{who} → AI {ai_ext} → Agent {agent}"
            pairs.append(
                {
                    "call_uuid": call_uuid,
                    "caller": who,
                    "ai": ai_ext,
                    "agent": agent or None,
                    "channel_id": ch.get("id"),
                    "endpoint": endpoint,
                    "label": label,
                    "state": ch.get("state"),
                    "source": "ari",
                }
            )

    # Attach pair info onto extension cards when that endpoint is the caller or agent
    by_ext = {e["extension"]: e for e in ext_rows}
    for pair in pairs:
        ep = str(pair.get("endpoint") or "")
        if ep and ep in by_ext:
            by_ext[ep]["call_uuid"] = pair["call_uuid"]
            by_ext[ep]["paired_with"] = pair["caller"]
            by_ext[ep]["pair"] = {
                "caller": pair["caller"],
                "ai": pair["ai"],
                "agent": pair.get("agent"),
            }
            if by_ext[ep]["status"] == "idle":
                by_ext[ep]["status"] = "in_use"
                by_ext[ep]["available"] = False
        agent = pair.get("agent")
        if agent and agent in by_ext:
            by_ext[agent]["call_uuid"] = pair["call_uuid"]
            by_ext[agent]["paired_with"] = pair["caller"]
            by_ext[agent]["pair"] = {
                "caller": pair["caller"],
                "ai": pair["ai"],
                "agent": agent,
            }
            by_ext[agent]["status"] = "in_use"
            by_ext[agent]["available"] = False

    available = sum(1 for e in ext_rows if e.get("available"))
    payload = {
        "ok": True,
        "error": None,
        "ai_extension": ai_ext,
        "available_count": available,
        "total_agents": len(ext_rows),
        "extensions": sorted(ext_rows, key=lambda x: x["extension"]),
        "active_pairs": pairs,
        "channels": chan_rows,
        "synced_at": now,
        "source": "ari",
    }
    _CACHE["ts"] = now
    _CACHE["payload"] = payload
    return dict(payload)


def apply_ari_to_dispatcher_and_monitor() -> Dict[str, Any]:
    """Refresh agent_dispatcher + live_call_monitor from real ARI state."""
    from telephony.agent_dispatcher import agent_dispatcher
    from telephony.live_call_monitor import live_call_monitor

    state = fetch_pbx_live_state()
    if not state.get("ok"):
        return state

    agent_dispatcher.apply_ari_snapshot(state)

    ai_ext = str(state.get("ai_extension") or "8000")
    live_uuids = set()
    for pair in state.get("active_pairs") or []:
        uid = str(pair.get("call_uuid") or "").strip()
        if not uid:
            continue
        live_uuids.add(uid)
        caller = str(pair.get("caller") or "unknown")
        agent = str(pair.get("agent") or "") or ""
        live_call_monitor.ensure_call(
            uid,
            caller=caller,
            callee=(
                f"Live Agent Ext {agent}"
                if agent
                else f"Jana Seva AI (Ext {ai_ext})"
            ),
            language="en",
            channel="pbx",
        )
        # Ensure party fields reflect ARI
        call = live_call_monitor.get_call(uid)
        if call:
            call.ai_extension = ai_ext
            call.caller = caller
            if agent:
                call.agent_extension = agent
                call.transferred_to = agent
                call.status = "transferred" if call.status != "ended" else call.status
                call.callee = f"Live Agent Ext {agent}"
            elif call.status not in ("ended", "transferred"):
                call.status = "active"
                call.callee = f"Jana Seva AI (Ext {ai_ext})"
            call.updated_at = time.time()

    # Drop dialplan leftovers (e.g. custom/ai-welcome) and end hung PBX UUID
    # mirrors that Asterisk no longer lists. voice-test stays filtered at snapshot.
    try:
        with live_call_monitor._lock:  # noqa: SLF001 — intentional sync cleanup
            for uid, call in list(live_call_monitor._calls.items()):  # noqa: SLF001
                if call.channel != "pbx":
                    continue
                looks_like_junk = "/" in uid or uid.startswith("custom")
                if looks_like_junk:
                    del live_call_monitor._calls[uid]  # noqa: SLF001
                    continue
                if call.status == "ended" or uid in live_uuids:
                    continue
                if len(uid) >= 30 and "-" in uid:
                    call.status = "ended"
                    call.listen_in = False
                    call.updated_at = time.time()
    except Exception:
        pass

    return state
