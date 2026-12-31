"""Feature-flagged AudioSocket/WebSocket handler for the dedicated realtime test extension.

Existing Jana Seva production extensions are NEVER routed through this module.
All flags default to false via `services.voice.orchestration.engine_router`.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Optional

from services.voice.orchestration.engine_router import select_voice_engine
from services.voice.orchestration.knowledge_gateway import KnowledgeGateway
from services.voice.providers.realtime.openrouter_adapter import OpenRouterRealtimeAdapter
from services.voice.realtime.realtime_session import RealtimeVoiceSession
from services.voice.session.session_context import VoiceSessionContext

logger = logging.getLogger(__name__)


def should_use_realtime_test_extension(
    extension: Optional[str],
    *,
    domain_realtime_enabled: bool = True,
) -> bool:
    """Return True only when every realtime flag is on and extension matches REALTIME_TEST_EXTENSION."""
    return (
        select_voice_engine(
            domain_realtime_enabled=domain_realtime_enabled,
            extension=extension,
        )
        == "realtime"
    )


async def run_realtime_audiosocket_session(
    ws: Any,
    context: VoiceSessionContext,
    *,
    instructions: str = (
        "You are Com-One, a warm Odisha Jana Seva voice assistant. "
        "Speak in a natural Indian accent matching the caller's language (English, Hindi, or Odia). "
        "Call search_domain_knowledge before answering factual questions. Keep replies concise."
    ),
    knowledge_gateway: Optional[KnowledgeGateway] = None,
    provider: Optional[OpenRouterRealtimeAdapter] = None,
) -> RealtimeVoiceSession:
    """Bridge an 8 kHz mono PCM16 WebSocket/AudioSocket stream to Gemini Live."""
    loop = asyncio.get_running_loop()

    def _send_outbound(pcm_8k: bytes) -> None:
        if not pcm_8k:
            return
        loop.create_task(ws.send_bytes(pcm_8k))

    adapter = provider or OpenRouterRealtimeAdapter()
    gw = knowledge_gateway or KnowledgeGateway()
    session = RealtimeVoiceSession(
        context=context,
        provider=adapter,
        knowledge_gateway=gw,
        on_outbound_audio=_send_outbound,
        telephony_rate=8000,
        provider_rate=24000,
        max_queue_frames=20,
    )

    await session.start(instructions=instructions)
    event_task = asyncio.create_task(session.run_event_loop())
    try:
        while True:
            msg = await ws.receive()
            mtype = msg.get("type")
            if mtype == "websocket.disconnect":
                break
            data = msg.get("bytes")
            if data:
                await session.push_telephony_audio(data)
    except Exception as exc:
        logger.info("[RealtimeTestExt] stream ended session=%s: %s", context.session_id, exc)
    finally:
        await session.close()
        event_task.cancel()
        try:
            await event_task
        except asyncio.CancelledError:
            pass
    return session


class RealtimePBXSession:
    """Drop-in IVRCallSession-compatible wrapper for local Gemini Live testing.

    Used ONLY when VACHAN_REALTIME_ENABLED, REALTIME_PROVIDER_ENABLED, and
    REALTIME_TEST_EXTENSION_ENABLED are all explicitly set to true.
    """

    def __init__(
        self,
        *,
        ws: Any,
        tenant_id: str,
        domain_id: Optional[str] = None,
        language: str = "en",
        instructions: str = (
            "You are Com-One, strictly for Odisha Jana Seva ONLY (Subhadra Yojana, Caste/Income/Residence/Bonafide "
            "certificates, Voter ID, PAN, Aadhaar). "
            "ALWAYS call search_domain_knowledge before answering ANY question. "
            "If a question is outside Odisha Jana Seva or search_domain_knowledge returns not_found, DO NOT answer it—"
            "politely refuse in 1 short sentence saying you only help with Odisha Jana Seva services. "
            "Speak in a natural Indian accent matching the caller's language (EN/HI/OR)."
        ),
    ) -> None:
        self.ws = ws
        self.context = VoiceSessionContext(
            tenant_id=tenant_id,
            domain_id=domain_id,
            language=language,
            mode="realtime",
        )
        self.instructions = instructions
        self._rt_session: Optional[RealtimeVoiceSession] = None
        self._event_task: Optional[asyncio.Task[Any]] = None
        self._start_task: Optional[asyncio.Task[Any]] = None
        self._play_task: Optional[asyncio.Task[Any]] = None
        self._play_queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=400)
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._ready = False
        self._booting = False
        self._closed = False
        self._pending_pcm_byte = b""
        self._logged_first_in = False
        self._recording_file: Optional[str] = None
        self._last_activity_at: float = 0.0
        self._idle_task: Optional[asyncio.Task[Any]] = None

    def on_call_start(self, event: dict) -> None:
        if self._booting or self._ready or self._closed:
            return
        uid = event.get("uuid")
        if uid:
            self.context.call_uuid = str(uid)
        caller_num = (
            event.get("caller")
            or event.get("caller_id")
            or event.get("caller_num")
            or event.get("caller_number")
            or event.get("from")
            or ""
        )
        caller_str = str(caller_num).strip()
        if caller_str and caller_str.lower() != "unknown":
            self._caller_number = caller_str
        else:
            self._caller_number = ""
        if event.get("recording_file"):
            self._recording_file = str(event.get("recording_file"))
        try:
            self._loop = asyncio.get_running_loop()
            self._booting = True
            self._start_task = self._loop.create_task(self._boot())
        except RuntimeError:
            pass

    async def _boot(self) -> None:
        loop = asyncio.get_running_loop()

        async def _playback_loop() -> None:
            buf = bytearray()
            frame_bytes = 320  # 20 ms @ 8 kHz mono PCM16
            prebuffer_bytes = frame_bytes * 10  # 200 ms jitter pre-buffer on talkspurt start
            frame_s = 0.02
            next_ts = 0.0
            playing = False
            while not self._closed:
                # Drain any queued chunks eagerly so pre-buffering never adds extra wakeups
                while not self._play_queue.empty():
                    try:
                        chunk = self._play_queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                    if chunk:
                        buf.extend(chunk)
                if len(buf) < (frame_bytes if playing else prebuffer_bytes):
                    try:
                        pcm_8k = await asyncio.wait_for(self._play_queue.get(), timeout=0.18 if playing else 5.0)
                    except asyncio.TimeoutError:
                        # Short silence gap ended the talkspurt → re-prime jitter buffer next turn
                        if not playing:
                            continue
                        if len(buf) >= frame_bytes:
                            pass
                        else:
                            buf.clear()
                            playing = False
                            next_ts = 0.0
                            continue
                    else:
                        if self._closed:
                            break
                        if pcm_8k:
                            buf.extend(pcm_8k)
                        continue
                if not playing:
                    playing = True
                    next_ts = loop.time()
                frame = bytes(buf[:frame_bytes])
                del buf[:frame_bytes]
                now = loop.time()
                if next_ts < now - 0.04:
                    next_ts = now
                try:
                    await self.ws.send_bytes(frame)
                except Exception:
                    break
                next_ts += frame_s
                delay = next_ts - loop.time()
                if delay > 0:
                    await asyncio.sleep(delay)

        def _send_outbound(pcm_8k: bytes) -> None:
            if not pcm_8k or self._closed:
                return
            if self._play_queue.full():
                try:
                    self._play_queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                self._play_queue.put_nowait(pcm_8k)
            except asyncio.QueueFull:
                pass

        def _flush_play_queue() -> None:
            while not self._play_queue.empty():
                try:
                    self._play_queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
            logger.info("[RealtimePBX] ✋ Voice barge-in: flushed outbound playback queue uuid=%s", self.context.call_uuid)

        self._play_task = loop.create_task(_playback_loop())

        async def _idle_watchdog() -> None:
            import os
            timeout_s = float(os.getenv("REALTIME_IDLE_TIMEOUT_SECONDS", "45"))
            self._last_activity_at = loop.time()
            while not self._closed:
                await asyncio.sleep(5.0)
                if self._closed:
                    break
                if (loop.time() - self._last_activity_at) >= timeout_s:
                    logger.info("[RealtimePBX] ⏱ Idle timeout (%.0fs) — closing call uuid=%s to save cost", timeout_s, self.context.call_uuid)
                    await self.on_hangup()
                    break

        self._idle_task = loop.create_task(_idle_watchdog())

        import os as _os
        barge_in_enabled = _os.getenv("REALTIME_BARGE_IN_ENABLED", "false").strip().lower() in ("1", "true", "yes", "on")
        self._rt_session = RealtimeVoiceSession(
            context=self.context,
            provider=OpenRouterRealtimeAdapter(),
            knowledge_gateway=KnowledgeGateway(),
            on_outbound_audio=_send_outbound,
            on_interrupt=_flush_play_queue if barge_in_enabled else None,
            require_response_gate=_os.getenv("REALTIME_RESPONSE_GATE_ENABLED", "true").strip().lower() in ("1", "true", "yes", "on"),
            telephony_rate=8000,
            provider_rate=24000,
            max_queue_frames=250,
        )

        # Register controlled human-agent transfer tool reusing existing Asterisk agent_dispatcher
        import json as _json
        from services.voice.orchestration.tool_gateway import ToolDefinition

        async def _transfer_handler(ctx: VoiceSessionContext, args: dict) -> dict:
            reason = str(args.get("reason", "caller_request"))[:120]
            try:
                from telephony.agent_dispatcher import agent_dispatcher

                ext = agent_dispatcher.get_available_extension()
                if not ext:
                    return {
                        "status": "unavailable",
                        "message": "All agents are currently busy or offline. Please wait briefly or try calling back in a few minutes.",
                        "reason": "no_asterisk_agent_available",
                    }
                agent_dispatcher.mark_extension_busy(ext, ctx.call_uuid)
                payload = agent_dispatcher.build_transfer_payload(
                    call_uuid=ctx.call_uuid or "",
                    target_extension=ext,
                    reason=reason,
                )
                await self.ws.send_text(_json.dumps(payload))
                logger.info("[RealtimePBX] 🤝 Dispatched Asterisk transfer uuid=%s -> ext=%s reason=%r", ctx.call_uuid, ext, reason)
                return {
                    "status": "transferring",
                    "extension": ext,
                    "message": f"Connecting you to an available agent (extension {ext}). Please hold for up to 15 seconds.",
                }
            except Exception as exc:
                logger.warning("[RealtimePBX] Asterisk transfer dispatch failed: %s", exc)
                return {
                    "status": "unavailable",
                    "message": "All agents are busy right now. Please try calling back shortly.",
                    "reason": "transfer_failed",
                }

        self.context.permissions.append("call:transfer")
        self._rt_session._tool_gateway.register(
            ToolDefinition(
                name="request_human_agent",
                description="Connect a frustrated caller or explicit transfer request to an available human agent extension.",
                input_schema={
                    "type": "object",
                    "properties": {"reason": {"type": "string"}},
                },
                permission="call:transfer",
                handler=_transfer_handler,
                timeout_seconds=16.0,
            )
        )

        # Register live complaint status lookup tool against epsum_crm /api/ComplainStatus
        async def _complaint_status_handler(ctx: VoiceSessionContext, args: dict) -> dict:
            import urllib.error
            import urllib.parse
            import urllib.request

            raw_id = str(args.get("complaint_id") or "").strip()
            if not raw_id:
                return {"status": "error", "message": "Please share your complaint ID (for example, CMP/0047/26-27)."}
            cid = raw_id if "/" in raw_id else (f"CMP/{int(raw_id):04d}/26-27" if raw_id.isdigit() else raw_id)
            api_base = _os.getenv("COMPLAIN_STATUS_API_BASE", "http://127.0.0.1:8002").rstrip("/")
            url = f"{api_base}/api/ComplainStatus?complain_id={urllib.parse.quote(cid, safe='')}"

            def _fetch() -> dict:
                req = urllib.request.Request(url, method="GET")
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                try:
                    with opener.open(req, timeout=5.0) as resp:
                        return _json.loads(resp.read().decode("utf-8"))
                except urllib.error.HTTPError as he:
                    return _json.loads(he.read().decode("utf-8"))

            try:
                payload = await asyncio.to_thread(_fetch)
                ai_msg = ((payload.get("data") or {}).get("ai_message") or "").strip()
                if ai_msg:
                    logger.info("[RealtimePBX] 📋 Complaint status lookup cid=%s -> ok", cid)
                    return {"status": "ok", "complaint_id": cid, "message": ai_msg}
                return {"status": "not_found", "complaint_id": cid, "message": f"No details found for complaint ID {cid}."}
            except Exception as exc:
                logger.warning("[RealtimePBX] Complaint status lookup failed cid=%s: %s", cid, exc)
                return {"status": "error", "complaint_id": cid, "message": "Complaint status service is temporarily unavailable."}

        self.context.permissions.append("complaint:read")
        self._rt_session._tool_gateway.register(
            ToolDefinition(
                name="check_complaint_status",
                description="Check the live status of a caller's complaint using its complaint ID (e.g., CMP/0047/26-27 or numeric ID).",
                input_schema={
                    "type": "object",
                    "properties": {"complaint_id": {"type": "string"}},
                    "required": ["complaint_id"],
                },
                permission="complaint:read",
                handler=_complaint_status_handler,
                timeout_seconds=8.0,
            )
        )

        # Register live complaint creation tool directly against CRM PostgreSQL (CRM_DB_*)
        async def _register_complaint_handler(ctx: VoiceSessionContext, args: dict) -> dict:
            import uuid as _uuid
            from datetime import datetime as _dt, timezone as _tz

            import asyncpg

            phone = str(args.get("phone_number") or getattr(self, "_caller_number", "") or "").strip()
            name = str(args.get("customer_name") or "Unknown").strip()
            description = str(args.get("description") or "").strip()
            if not phone:
                return {"status": "error", "message": "Please share your phone number so I can register the complaint."}
            if not description:
                return {"status": "error", "message": "Please briefly describe the issue you want to report."}

            db_host = _os.getenv("CRM_DB_HOST", "127.0.0.1").strip()
            db_port = int(_os.getenv("CRM_DB_PORT", "5433").strip() or "5433")
            db_name = _os.getenv("CRM_DB_NAME", "crm_backend_db").strip()
            db_user = _os.getenv("CRM_DB_USERNAME", "postgres").strip()
            db_pass = _os.getenv("CRM_DB_PASSWORD", "").strip()

            conn = None
            try:
                conn = await asyncpg.connect(
                    host=db_host, port=db_port, database=db_name, user=db_user, password=db_pass, timeout=5.0
                )
                now = _dt.now(_tz.utc)
                cust_row = await conn.fetchrow(
                    'SELECT customers_id, name FROM "Customers" WHERE phonenumber = $1 LIMIT 1', phone
                )
                if cust_row:
                    customers_id = cust_row["customers_id"]
                    name = cust_row["name"] or name
                else:
                    customers_id = _uuid.uuid4()
                    await conn.execute(
                        'INSERT INTO "Customers" (customers_id, name, phonenumber, password_hash, created_by, created_date) '
                        "VALUES ($1, $2, $3, $4, $5, $6)",
                        customers_id,
                        name,
                        phone,
                        "!",
                        _uuid.uuid4(),
                        now,
                    )

                phase_row = await conn.fetchrow(
                    'SELECT complain_phase_sl FROM "ComplainPhaseMaster" WHERE initial = TRUE LIMIT 1'
                )
                phase_sl = phase_row["complain_phase_sl"] if phase_row else None

                seq_row = await conn.fetchrow(
                    'SELECT COUNT(*)::int AS cnt FROM "ComplainBookings"'
                )
                next_num = int((seq_row["cnt"] if seq_row else 0) + 1)
                complain_id = f"CMP/{next_num:04d}/26-27"
                booking_sl = _uuid.uuid4()

                await conn.execute(
                    'INSERT INTO "ComplainBookings" '
                    "(complainsl, complainid, customers_id, phonenumber, customername, complain_phase_sl, "
                    "othernotes, complaindatetime, reopened, createdby, createdate) "
                    "VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)",
                    booking_sl,
                    complain_id,
                    customers_id,
                    phone,
                    name,
                    phase_sl,
                    description,
                    now,
                    False,
                    _uuid.uuid4(),
                    now,
                )
                logger.info("[RealtimePBX] 📝 Complaint registered (DB) cid=%s phone=%s name=%s", complain_id, phone, name)
                return {
                    "status": "ok",
                    "complaint_id": complain_id,
                    "message": f"Your complaint has been registered successfully. Your complaint ID is {complain_id}.",
                }
            except Exception as exc:
                logger.warning("[RealtimePBX] Direct DB complaint create failed: %s", exc)
                return {"status": "error", "message": "Complaint registration service is temporarily unavailable."}
            finally:
                if conn is not None:
                    try:
                        await conn.close()
                    except Exception:
                        pass

        self.context.permissions.append("complaint:create")
        self._rt_session._tool_gateway.register(
            ToolDefinition(
                name="register_complaint",
                description="Register a new complaint in the CRM. Requires caller's phone_number and issue description (customer_name optional).",
                input_schema={
                    "type": "object",
                    "properties": {
                        "phone_number": {"type": "string"},
                        "customer_name": {"type": "string"},
                        "description": {"type": "string"},
                    },
                    "required": ["phone_number", "description"],
                },
                permission="complaint:create",
                handler=_register_complaint_handler,
                timeout_seconds=10.0,
            )
        )
        try:
            dynamic_topics = await self._load_ingested_topics()
            active_instructions = self.instructions
            if dynamic_topics:
                topic_str = ", ".join(dynamic_topics)
                active_instructions = (
                    f"You are Com-One, a warm female Odisha Jana Seva helpline assistant. Topics ONLY: {topic_str}. "
                    "Call search_domain_knowledge before any factual answer; refuse off-topic questions in 1 short sentence. "
                    "Call check_complaint_status when the caller asks to check a complaint status and provides a complaint ID. "
                    "Call register_complaint when the caller wants to file a complaint (collect phone_number and issue description first; customer_name optional). "
                    "Greet ONCE by name if known, and ask the caller to choose English, Hindi, or Odia. "
                    "Once chosen, LOCK replies to that language for the whole call (understand other languages, but only switch if explicitly asked). "
                    "Right after language selection, briefly mention the available services and ask if they need service info, want to check a complaint status, or want to register a new complaint. "
                    "Use a natural Indian accent (polite 'aap/ji', female Hindi grammar: 'सकती हूँ/रही हूँ/समझ गई'). Keep replies short and clear. "
                    "Call request_human_agent immediately if the caller asks for an agent/executive; "
                    "if frustrated or unresolved, offer a human agent and transfer once they agree."
                )
            caller_num = getattr(self, "_caller_number", "")
            if caller_num:
                caller_ctx = await self._load_caller_context(caller_num)
                if caller_ctx:
                    active_instructions = f"{active_instructions} {caller_ctx}"
            await self._rt_session.start(instructions=active_instructions)
            self._ready = True
            logger.info(
                "[RealtimePBX] ✓ Gemini Live session READY uuid=%s session=%s",
                self.context.call_uuid,
                self.context.session_id,
            )
            self._event_task = asyncio.create_task(self._rt_session.run_event_loop())
            # Wait briefly for session.updated before sending auto-greeting
            await asyncio.sleep(0.6)
            try:
                from services.voice.realtime.realtime_session import ResponseState
                # Allow the one-time Hindi welcome greeting; do NOT inject it into permanent user history.
                self._rt_session.response_state = ResponseState.APPROVED
                await self._rt_session.provider._send_json({
                    "type": "response.create",
                    "response": {
                        "instructions": (
                            "Say this welcome greeting once in warm Hindi and then wait for the caller: "
                            "नमस्ते, ओडिशा जन सेवा में आपका स्वागत है। आप अंग्रेज़ी, हिंदी या उड़िया में कैसे मदद चाहते हैं?"
                        ),
                    },
                })
            except Exception as greet_exc:
                logger.warning("[RealtimePBX] auto-greeting skipped: %s", greet_exc)
        except Exception as exc:
            logger.error("[RealtimePBX] failed to start Gemini Live session: %s", exc)
            await self.on_hangup()

    async def on_pcm_frame(self, pcm_bytes: bytes) -> None:
        await self.on_audio_chunk(pcm_bytes)

    async def on_audio_chunk(self, pcm_bytes: bytes) -> None:
        if self._closed or not pcm_bytes or not self._ready or self._rt_session is None:
            return
        if self._pending_pcm_byte:
            pcm_bytes = self._pending_pcm_byte + pcm_bytes
            self._pending_pcm_byte = b""
        if len(pcm_bytes) % 2:
            self._pending_pcm_byte = pcm_bytes[-1:]
            pcm_bytes = pcm_bytes[:-1]
        if pcm_bytes:
            if self._loop is not None:
                self._last_activity_at = self._loop.time()
            if not self._logged_first_in:
                self._logged_first_in = True
                logger.info("[RealtimePBX] 🎤 Caller audio streaming to Gemini Live (%d bytes)", len(pcm_bytes))
            await self._rt_session.push_telephony_audio(pcm_bytes)

    async def on_transcript(self, event: dict) -> None:
        return  # Gemini Live handles speech-to-speech directly

    async def on_dtmf(self, digit: str) -> None:
        logger.info("[RealtimePBX] 🔢 DTMF '%s' received (flushing playback queue)", digit)
        while not self._play_queue.empty():
            try:
                self._play_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        if self._rt_session is not None and not self._closed:
            lang_map = {
                "1": (
                    "Switch to English. Briefly tell the caller in one short sentence that you can help "
                    "with Odisha Jana Seva topics like Subhadra Yojana, Caste, Income, Residence, and Bonafide "
                    "certificates, Voter ID, PAN, and Aadhaar, then ask how you can help."
                ),
                "2": (
                    "अब से केवल हिंदी में बात करें। एक छोटे वाक्य में बताएं कि आप ओडिशा जन सेवा के विषयों "
                    "जैसे सुभद्रा योजना, जाति, आय, निवास, बोनाफाइड प्रमाण पत्र, वोटर आईडी, पैन और आधार में "
                    "मदद कर सकते हैं, फिर पूछें कि कैसे मदद करें।"
                ),
                "3": (
                    "ବର୍ତ୍ତମାନଠାରୁ କେବଳ ଓଡ଼ିଆରେ କଥା ହୁଅନ୍ତୁ। ଗୋଟିଏ ଛୋଟ ବାକ୍ୟରେ କୁହନ୍ତୁ ଯେ ଆପଣ ଓଡ଼ିଶା ଜନ ସେବା "
                    "ବିଷୟ ଯଥା ସୁଭଦ୍ରା ଯୋଜନା, ଜାତି, ଆୟ, ବାସସ୍ଥାନ, ବୋନାଫାଇଡ୍ ପ୍ରମାଣପତ୍ର, ଭୋଟର ଆଇଡି, ପ୍ୟାନ୍ "
                    "ଏବଂ ଆଧାର ବିଷୟରେ ସାହାଯ୍ୟ କରିପାରିବେ, ତାପରେ ପଚାରନ୍ତୁ କିପରି ସାହାଯ୍ୟ କରିବେ।"
                ),
            }
            prompt = lang_map.get(str(digit).strip())
            if prompt:
                try:
                    from services.voice.realtime.realtime_session import ResponseState
                    # Allow the language-selection confirmation reply through the playback gate
                    self._rt_session.response_state = ResponseState.APPROVED
                    await self._rt_session.provider._send_json({
                        "type": "conversation.item.create",
                        "item": {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": prompt}],
                        },
                    })
                    await self._rt_session.provider._send_json({"type": "response.create"})
                except Exception:
                    pass

    async def _persist_cdr_summary(self) -> None:
        if not self.context.call_uuid or self._rt_session is None:
            return
        try:
            from storage.database import async_session
            from storage.models.call_intelligence import CallIntelligence

            m = self._rt_session.metrics
            record = CallIntelligence(
                tenant_id=self.context.tenant_id,
                call_uuid=self.context.call_uuid,
                turn_number=1,
                intent="realtime_rag_inquiry" if m.tool_calls > 0 else "realtime_general",
                text_emotion="neutral",
                emotion_trend="stable",
                resolution_status="resolved" if m.outbound_frames > 0 else "incomplete",
                analysis={
                    "mode": "realtime",
                    "session_id": self.context.session_id,
                    "domain_id": self.context.domain_id,
                    "language": self.context.language,
                    "recording_file": self._recording_file,
                    "inbound_frames": m.inbound_frames,
                    "outbound_frames": m.outbound_frames,
                    "dropped_outbound_frames": m.dropped_outbound_frames,
                    "interruptions": m.interruptions,
                    "tool_calls": m.tool_calls,
                    "tool_latency_ms": [round(x, 1) for x in m.tool_latency_ms],
                    "first_audio_ms": round(m.first_audio_ms, 1) if m.first_audio_ms else None,
                },
            )
            async with async_session() as db:
                db.add(record)
                await db.commit()
            logger.info("[RealtimePBX] ✓ CDR intelligence saved uuid=%s recording=%s", self.context.call_uuid, self._recording_file)
        except Exception as exc:
            logger.warning("[RealtimePBX] CDR intelligence save skipped: %s", exc)

    async def _load_caller_context(self, phone: str) -> str:
        """Fetch caller profile & recent complaints directly from CRM PostgreSQL (zero API token)."""
        import os as _os

        import asyncpg

        db_host = _os.getenv("CRM_DB_HOST", "127.0.0.1").strip()
        db_port = int(_os.getenv("CRM_DB_PORT", "5433").strip() or "5433")
        db_name = _os.getenv("CRM_DB_NAME", "crm_backend_db").strip()
        db_user = _os.getenv("CRM_DB_USERNAME", "postgres").strip()
        db_pass = _os.getenv("CRM_DB_PASSWORD", "").strip()

        conn = None
        try:
            conn = await asyncpg.connect(
                host=db_host, port=db_port, database=db_name, user=db_user, password=db_pass, timeout=2.5
            )
            cust = await conn.fetchrow(
                'SELECT customers_id, name, city, state FROM "Customers" WHERE phonenumber = $1 LIMIT 1',
                phone,
            )
            if not cust:
                return f"CALLER PHONE: {phone} (use this automatically if they register a complaint)."

            name = str(cust["name"] or "").strip()
            city = str(cust["city"] or "").strip()
            state = str(cust["state"] or "").strip()
            rows = await conn.fetch(
                'SELECT b.complainid, COALESCE(p.complain_phase_name, \'Open\') AS phase '
                'FROM "ComplainBookings" b '
                'LEFT JOIN "ComplainPhaseMaster" p ON p.complain_phase_sl = b.complain_phase_sl '
                'WHERE b.customers_id = $1 '
                'ORDER BY b.createdate DESC LIMIT 3',
                cust["customers_id"],
            )
            recent = [f"{r['complainid']} ({r['phase']})" for r in rows if r["complainid"]]
            loc = ", ".join(x for x in (city, state) if x)
            comp_str = f" Recent complaints: {', '.join(recent)}." if recent else " No earlier complaints."
            ctx = (
                f"CALLER PROFILE (auto-loaded from CRM DB): phone={phone}, name={name}"
                f"{f', location={loc}' if loc else ''}.{comp_str} "
                f"Greet them warmly by name ('{name} ji') and use phone={phone} and customer_name='{name}' automatically if they register a complaint."
            )
            logger.info("[RealtimePBX] 👤 Caller context loaded (DB) phone=%s name=%s complaints=%d", phone, name, len(recent))
            return ctx
        except Exception as exc:
            logger.warning("[RealtimePBX] Caller context DB lookup skipped phone=%s: %s", phone, exc)
            return f"CALLER PHONE: {phone} (use this automatically if they register a complaint)."
        finally:
            if conn is not None:
                try:
                    await conn.close()
                except Exception:
                    pass

    async def _load_ingested_topics(self, limit: int = 15) -> list[str]:
        """Load distinct ingested document titles for this tenant/domain from PostgreSQL."""
        try:
            from sqlalchemy import select
            from storage.database import async_session
            from storage.models.document import Document

            stmt = (
                select(Document.title)
                .where(
                    Document.tenant_id == self.context.tenant_id,
                    Document.source_type.in_(("structured_web_kb", "guide_pdf", "pdf", "guide")),
                )
            )
            if self.context.domain_id is not None:
                stmt = stmt.where(Document.domain_id == self.context.domain_id)
            stmt = stmt.distinct().limit(limit)
            async with async_session() as db:
                rows = (await db.execute(stmt)).scalars().all()
            topics = [str(r).strip() for r in rows if r and str(r).strip()]
            if topics:
                logger.info("[RealtimePBX] Loaded %d dynamic ingested topics for tenant=%s", len(topics), self.context.tenant_id)
            return topics
        except Exception as exc:
            logger.debug("[RealtimePBX] dynamic topic load skipped: %s", exc)
            return []

    def on_call_end(self, *args: Any, **kwargs: Any) -> None:
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(self.on_hangup(*args, **kwargs))
        except RuntimeError:
            pass

    async def on_hangup(self, *args: Any, **kwargs: Any) -> None:
        if self._closed:
            return
        self._closed = True
        self._ready = False
        self._booting = False
        self._pending_pcm_byte = b""
        await self._persist_cdr_summary()
        if self._rt_session is not None:
            await self._rt_session.close()
        for t in (self._start_task, self._event_task, self._play_task, self._idle_task):
            if t is not None and not t.done():
                t.cancel()
        logger.info("[RealtimePBX] 📵 Session closed uuid=%s", self.context.call_uuid)
