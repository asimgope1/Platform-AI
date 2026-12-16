import os
from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv(usecwd=True))

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from platform_core.errors.exceptions import PlatformError
from platform_core.errors.api_errors import platform_error_handler, create_error_response
from api.middleware.request_id import RequestIdMiddleware
from api.middleware.rate_limit import RateLimitMiddleware
from api.routes import health, models, chat_completions, embeddings, documents, audio_transcriptions, audio_speech
from api.routes import ivr_websocket, tenant_databases, sync, complaints, knowledge_management, ivr_config_api
from services.api.routes import telephony_api
from services.api.lifespan import lifespan


def create_app() -> FastAPI:
    app = FastAPI(
        title="Standalone AI Platform API",
        description="Provider-agnostic AI platform with OpenAI-compatible endpoints, RAG, and safe tool calling.",
        version="0.1.0",
        lifespan=lifespan,
    )

    # Middleware setup (LIFO order in Starlette)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(RateLimitMiddleware, max_requests_per_minute=300)
    app.add_middleware(RequestIdMiddleware)

    # Global Exception Handlers
    @app.exception_handler(PlatformError)
    async def custom_platform_error_handler(request: Request, exc: PlatformError):
        return await platform_error_handler(request, exc)

    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        return create_error_response(
            message=f"Internal server error: {str(exc)}",
            code="internal_server_error",
            status_code=500,
        )

    # Mount Routes
    app.include_router(health.router)
    app.include_router(models.router)
    app.include_router(chat_completions.router)
    app.include_router(embeddings.router)
    app.include_router(documents.router)
    app.include_router(audio_transcriptions.router)
    app.include_router(audio_speech.router)
    app.include_router(ivr_websocket.router)
    app.include_router(tenant_databases.router)
    app.include_router(sync.router)
    app.include_router(telephony_api.router)
    app.include_router(complaints.router)
    app.include_router(knowledge_management.router)
    app.include_router(ivr_config_api.router)

    # Mount Interactive Test UI Console
    static_file = os.path.join(os.path.dirname(__file__), "static", "index.html")
    knowledge_ui = os.path.join(os.path.dirname(__file__), "static", "knowledge.html")
    if os.path.exists(static_file):
        @app.get("/", response_class=FileResponse, include_in_schema=False)
        @app.get("/ui", response_class=FileResponse, include_in_schema=False)
        async def serve_ui():
            return FileResponse(static_file)
    if os.path.exists(knowledge_ui):
        @app.get("/knowledge", response_class=FileResponse, include_in_schema=False)
        async def serve_knowledge_ui():
            return FileResponse(knowledge_ui)

    voice_test_ui = os.path.join(os.path.dirname(__file__), "static", "voice_test.html")
    if os.path.exists(voice_test_ui):
        @app.get("/voice-test", response_class=FileResponse, include_in_schema=False)
        async def serve_voice_test_ui():
            return FileResponse(voice_test_ui)

    live_calls_ui = os.path.join(os.path.dirname(__file__), "static", "live_calls.html")
    if os.path.exists(live_calls_ui):
        @app.get("/live-calls", response_class=FileResponse, include_in_schema=False)
        async def serve_live_calls_ui():
            return FileResponse(live_calls_ui)

    @app.get("/api/v1/live-calls", include_in_schema=False)
    async def live_calls_snapshot():
        from telephony.live_call_monitor import live_call_monitor

        # PBX only — never mix voice-test / synthetic rows into the live desk.
        return live_call_monitor.snapshot(include_ended=True, channels=("pbx",), refresh_ari=True)

    @app.get("/api/v1/extensions", include_in_schema=False)
    async def extensions_board():
        from telephony.pbx_ari_sync import apply_ari_to_dispatcher_and_monitor
        from telephony.agent_dispatcher import agent_dispatcher

        ari = apply_ari_to_dispatcher_and_monitor()
        board = agent_dispatcher.snapshot()
        if ari.get("ok"):
            board = {
                **board,
                "extensions": ari.get("extensions") or board.get("extensions"),
                "active_pairs": ari.get("active_pairs") or [],
                "available_count": ari.get("available_count", board.get("available_count")),
                "total_agents": ari.get("total_agents", board.get("total_agents")),
                "ai_extension": ari.get("ai_extension") or board.get("ai_extension"),
                "source": "ari",
                "synced_at": ari.get("synced_at"),
                "ari_ok": True,
            }
        else:
            board = {**board, "ari_ok": False, "error": ari.get("error"), "source": board.get("source") or "local"}
        return board

    @app.get("/api/v1/live-calls/{call_uuid}/listen", include_in_schema=False)
    async def live_call_listen(call_uuid: str):
        """Spoken supervisor replay of the call (summary + recent transcript)."""
        import io

        import edge_tts
        from fastapi.responses import StreamingResponse

        from telephony.live_call_monitor import live_call_monitor

        script = live_call_monitor.listen_script(call_uuid)
        if not script:
            return {"error": "call_not_found", "call_uuid": call_uuid}
        call = live_call_monitor.get_call(call_uuid)
        lang = (call.language if call else "en") or "en"
        voice = {
            "hi": "hi-IN-SwaraNeural",
            "or": "en-IN-NeerjaNeural",
            "en": "en-IN-NeerjaNeural",
        }.get(lang, "en-IN-NeerjaNeural")
        communicate = edge_tts.Communicate(script, voice)
        buf = io.BytesIO()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                buf.write(chunk["data"])
        audio = buf.getvalue()
        # Persist as downloadable recording for voice-test / summary replay
        try:
            live_call_monitor.attach_recording_bytes(call_uuid, audio, filename_hint=".mp3")
        except Exception:
            pass
        buf = io.BytesIO(audio)
        return StreamingResponse(
            buf,
            media_type="audio/mpeg",
            headers={"X-Call-UUID": call_uuid, "X-Listen-Chars": str(len(script))},
        )

    @app.get("/api/v1/live-calls/{call_uuid}/recording", include_in_schema=False)
    async def live_call_recording(call_uuid: str):
        """Download call recording (WAV from PBX PCM, or generated MP3 replay)."""
        from fastapi.responses import FileResponse

        from telephony.live_call_monitor import live_call_monitor

        # Prefer real PCM WAV; otherwise generate TTS replay once.
        info = live_call_monitor.recording_file(call_uuid)
        if not info:
            script = live_call_monitor.listen_script(call_uuid)
            if not script:
                return {"error": "recording_unavailable", "call_uuid": call_uuid}
            import io

            import edge_tts

            call = live_call_monitor.get_call(call_uuid)
            lang = (call.language if call else "en") or "en"
            voice = {
                "hi": "hi-IN-SwaraNeural",
                "or": "en-IN-NeerjaNeural",
                "en": "en-IN-NeerjaNeural",
            }.get(lang, "en-IN-NeerjaNeural")
            communicate = edge_tts.Communicate(script, voice)
            buf = io.BytesIO()
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    buf.write(chunk["data"])
            live_call_monitor.attach_recording_bytes(call_uuid, buf.getvalue(), filename_hint=".mp3")
            info = live_call_monitor.recording_file(call_uuid)
        if not info:
            return {"error": "recording_unavailable", "call_uuid": call_uuid}
        path, media = info
        filename = f"call-{call_uuid[:8]}{path.suffix}"
        return FileResponse(path, media_type=media, filename=filename)

    # In-memory multi-turn history for the browser voice tester (complaint cycle, follow-ups).
    _voice_test_sessions: dict[str, list] = {}
    _voice_test_meta: dict[str, dict] = {}
    _voice_test_log_path = os.path.join(
        os.path.dirname(__file__), "..", "..", "data", "voice_test_turns.jsonl"
    )

    def _voice_test_mirror(session_id: str, language: str, user_text: str, agent_text: str, topic: str = "") -> None:
        # Intentionally no-op for Live Call Desk: never inject synthetic voice-test
        # rows into the PBX supervisor board.
        return

    def _voice_test_persist_turn(
        session_id: str,
        language: str,
        user_text: str,
        agent_text: str,
        *,
        source: str = "",
        grounded: bool = False,
        topic: str = "",
        latency_ms=None,
    ) -> None:
        """Append voice-test Q&A for later validation/training (not shown on live desk)."""
        import json
        from datetime import datetime, timezone

        try:
            path = os.path.abspath(_voice_test_log_path)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            row = {
                "ts": datetime.now(timezone.utc).isoformat(),
                "session_id": session_id,
                "language": language,
                "question": user_text,
                "answer": agent_text,
                "source": source,
                "grounded": grounded,
                "topic": topic or None,
                "latency_ms": latency_ms,
            }
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        except Exception:
            pass

    @app.post("/api/v1/voice-test/turn", include_in_schema=False)
    async def voice_test_turn(payload: dict):
        from orchestration.chat_orchestrator import ChatOrchestrator
        from platform_core.contracts.requests import ChatMessage
        from services.conversation.dialogue_state import detect_topics
        from services.conversation.response_generator import RAGFirstResponseGenerator
        from storage.database import async_session

        message = str(payload.get("message") or "").strip()
        language = str(payload.get("language") or "en").strip() or "en"
        session_id = str(payload.get("session_id") or "voice-test-default").strip() or "voice-test-default"
        use_gemma = bool(payload.get("use_gemma", False))
        use_ollama = bool(payload.get("use_ollama", False))
        if not message:
            return {"text": "Please say or type your question.", "source": "validation", "grounded": False}

        history = _voice_test_sessions.setdefault(session_id, [])
        meta = _voice_test_meta.setdefault(
            session_id,
            {
                "active_topic": None,
                "last_user_query": None,
                "awaiting_complaint_slots": False,
                "awaiting_feedback": False,
                "feedback_received": False,
            },
        )

        # Global nav + farewell — match live IVR so complaint stickiness never swallows bye.
        from telephony.intent_router import detect_intent
        from telephony.ivr_prompts import (
            REPEAT_PROMPT,
            SATISFACTION_PROMPT,
            spoken_help_menu_reply,
            spoken_main_menu_reply,
            spoken_no_previous_menu_reply,
            spoken_repeat_menu_reply,
        )
        from telephony.ivr_session import is_hard_farewell, is_skip_rating

        def _voice_test_reply(reply: str, source: str) -> dict:
            history.append(ChatMessage(role="user", content=message))
            history.append(ChatMessage(role="assistant", content=reply))
            meta["last_user_query"] = message
            if len(history) > 40:
                del history[:-40]
            _voice_test_mirror(session_id, language, message, reply)
            _voice_test_persist_turn(
                session_id, language, message, reply, source=source, grounded=True
            )
            return {
                "text": reply,
                "source": source,
                "grounded": True,
                "latency_ms": 1,
            }

        final_bye = {
            "en": "Okay, you can drop the call now. Have a wonderful day!",
            "hi": "ठीक है, अब आप कॉल काट सकते हैं। आपका दिन शुभ हो!",
            "or": "ଠିକ୍ ଅଛି, ଆପଣ ଏବେ କଲ୍ କାଟିପାରିବେ। ଆପଣଙ୍କ ଦିନ ଶୁଭ ହେଉ!",
        }
        lang = language if language in ("en", "hi", "or") else "en"
        msg_low = message.lower()
        awaiting_feedback = bool(meta.get("awaiting_feedback"))
        has_rating = bool(meta.get("feedback_received"))

        # Skip rating while survey is open.
        if awaiting_feedback and is_skip_rating(msg_low):
            meta["awaiting_feedback"] = False
            meta["awaiting_complaint_slots"] = False
            meta["active_topic"] = None
            return _voice_test_reply(final_bye.get(lang, final_bye["en"]), "farewell_skip_rating")

        # Keypad-style 1–5 rating during voice-test feedback.
        if awaiting_feedback and msg_low.strip() in {"1", "2", "3", "4", "5"}:
            meta["awaiting_feedback"] = False
            meta["feedback_received"] = True
            meta["awaiting_complaint_slots"] = False
            thanks = {
                "en": f"Thank you for rating us {msg_low.strip()}/5. Have a wonderful day!",
                "hi": f"हमें {msg_low.strip()}/5 रेट करने के लिए धन्यवाद। आपका दिन शुभ हो!",
                "or": f"{msg_low.strip()}/5 ରେଟ୍ କରିଥିବାରୁ ଧନ୍ୟବାଦ। ଆପଣଙ୍କ ଦିନ ଶୁଭ ହେଉ!",
            }
            return _voice_test_reply(thanks.get(lang, thanks["en"]), "feedback_rating")

        # Bye / nothing else / hang up — never stay in complaint cycle.
        if is_hard_farewell(msg_low):
            meta["awaiting_complaint_slots"] = False
            meta["active_topic"] = None
            if awaiting_feedback or has_rating:
                meta["awaiting_feedback"] = False
                return _voice_test_reply(final_bye.get(lang, final_bye["en"]), "farewell")
            meta["awaiting_feedback"] = True
            return _voice_test_reply(
                SATISFACTION_PROMPT.get(lang, SATISFACTION_PROMPT["en"]),
                "feedback_prompt",
            )

        nav = detect_intent(message, language)
        # menu_level: language | service | ai — tracks previous-menu depth for voice-test.
        menu_level = str(meta.get("menu_level") or "ai")
        if nav.is_global_command and nav.intent in ("main_menu", "go_back"):
            meta["awaiting_complaint_slots"] = False
            meta["awaiting_feedback"] = False
            meta["active_topic"] = None
            if nav.intent == "go_back" and menu_level == "language":
                meta["menu_level"] = "language"
                return _voice_test_reply(spoken_no_previous_menu_reply(language), "no_previous_menu")
            if nav.intent == "go_back" and menu_level == "service":
                from telephony.ivr_prompts import RETURN_TO_LANGUAGE_MENU

                meta["menu_level"] = "language"
                lang_intro = RETURN_TO_LANGUAGE_MENU.get(lang, RETURN_TO_LANGUAGE_MENU["en"])
                lang_opts = {
                    "en": "For English, press 1. For Hindi, press 2. For Odia, press 3. To hear this again, press 0.",
                    "hi": "अंग्रेज़ी के लिए 1, हिंदी के लिए 2, ओड़िया के लिए 3 दबाएँ। दोबारा सुनने के लिए 0 दबाएँ।",
                    "or": "ଇଂରାଜୀ ପାଇଁ 1, ହିନ୍ଦୀ ପାଇଁ 2, ଓଡ଼ିଆ ପାଇଁ 3 ଦବାନ୍ତୁ। ପୁଣି ଶୁଣିବା ପାଇଁ 0 ଦବାନ୍ତୁ।",
                }
                return _voice_test_reply(
                    f"{lang_intro} {lang_opts.get(lang, lang_opts['en'])}",
                    "language_menu",
                )
            meta["menu_level"] = "service"
            return _voice_test_reply(spoken_main_menu_reply(language), "main_menu")

        if nav.is_global_command and nav.intent in ("repeat_menu", "help_menu"):
            meta["awaiting_complaint_slots"] = False
            meta["awaiting_feedback"] = False
            meta["menu_level"] = "service"
            reply = (
                spoken_help_menu_reply(language)
                if nav.intent == "help_menu"
                else spoken_repeat_menu_reply(language)
            )
            return _voice_test_reply(reply, nav.intent)

        if nav.is_global_command and nav.intent == "repeat":
            meta["awaiting_complaint_slots"] = False
            last_assistant = ""
            for msg in reversed(history):
                role = getattr(msg, "role", None)
                content = getattr(msg, "content", None)
                if role == "assistant" and isinstance(content, str) and content.strip():
                    last_assistant = content.strip()
                    break
            intro = REPEAT_PROMPT.get(lang, REPEAT_PROMPT["en"])
            if last_assistant:
                return _voice_test_reply(f"{intro} {last_assistant}", "repeat")
            meta["menu_level"] = "service"
            return _voice_test_reply(spoken_repeat_menu_reply(language), "repeat_menu")

        if nav.is_global_command and nav.intent == "cancel":
            meta["awaiting_complaint_slots"] = False
            meta["awaiting_feedback"] = False
            cancel_reply = {
                "en": "OK, cancelled. How else can I help?",
                "hi": "ठीक है, रद्द कर दिया। मैं और कैसे मदद कर सकती हूँ?",
                "or": "ଠିକ୍ ଅଛି, ବାତିଲ କରାଗଲା। ମୁଁ ଆଉ କିପରି ସାହାଯ୍ୟ କରିପାରିବି?",
            }
            return _voice_test_reply(cancel_reply.get(lang, cancel_reply["en"]), "cancel")

        in_complaint = bool(
            meta.get("awaiting_complaint_slots")
            or "complaint" in msg_low
            or "complain" in msg_low
            or "शिकायत" in message
            or "ଅଭିଯୋଗ" in message
        )
        gen = RAGFirstResponseGenerator()
        orch = ChatOrchestrator()
        resp = await gen.generate_response(
            message,
            list(history),
            "879e9bda-8049-4824-9aa0-fc5e9f0012d9",
            language,
            orch,
            session_factory=async_session,
            call_uuid=session_id,
            service_category="complaint" if in_complaint else None,
            intelligence_context={
                "active_topic": meta.get("active_topic"),
                "last_user_query": meta.get("last_user_query"),
                "awaiting_complaint_slots": bool(meta.get("awaiting_complaint_slots")),
            },
        )
        final_text = resp.text or ""
        final_source = str(getattr(resp, "source", "") or "")
        if (use_gemma or use_ollama) and final_text:
            try:
                import httpx
                gemma_base = os.getenv("LOCAL_GEMMA_BASE_URL", "http://127.0.0.1:8081/v1").rstrip("/")
                ollama_base = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1").replace("/v1", "").rstrip("/")
                ollama_model = os.getenv("OLLAMA_GEMMA_MODEL", "qwen3:1.7b")
                lang_name = {"hi": "Hindi", "or": "Odia"}.get(lang, "English")
                sys_prompt = (
                    f"You are a helpful Jana Seva Odisha helpline voice assistant. Answer in {lang_name}. "
                    "Use ONLY the grounded RAG/SLM facts provided below; do not invent policies, fees, or URLs. "
                    "Keep the answer clear, natural, and concise for voice."
                )
                user_prompt = f"User question: {message}\n\nGrounded RAG/SLM facts:\n{final_text}"
                used_llm = False
                async with httpx.AsyncClient(timeout=120.0) as client:
                    if use_gemma:
                        try:
                            rg = await client.post(
                                f"{gemma_base}/chat/completions",
                                json={
                                    "model": "gemma-4-E2B-it",
                                    "max_tokens": 120,
                                    "temperature": 0.2,
                                    "chat_template_kwargs": {"enable_thinking": False},
                                    "messages": [
                                        {"role": "system", "content": sys_prompt},
                                        {"role": "user", "content": user_prompt},
                                    ],
                                },
                            )
                            if rg.status_code == 200:
                                msg_obj = (rg.json().get("choices") or [{}])[0].get("message") or {}
                                g_reply = (msg_obj.get("content") or "").strip()
                                if g_reply:
                                    final_text = g_reply
                                    final_source = f"{final_source}+gemma(gemma-4-E2B-it)"
                                    used_llm = True
                        except Exception:
                            pass
                    if not used_llm and use_ollama:
                        r = await client.post(
                            f"{ollama_base}/api/chat",
                            json={
                                "model": ollama_model,
                                "stream": False,
                                "think": False,
                                "options": {"temperature": 0.2},
                                "messages": [
                                    {"role": "system", "content": sys_prompt},
                                    {"role": "user", "content": user_prompt},
                                ],
                            },
                        )
                        if r.status_code == 200:
                            llm_reply = ((r.json().get("message") or {}).get("content") or "").strip()
                            if llm_reply:
                                final_text = llm_reply
                                final_source = f"{final_source}+ollama({ollama_model})"
            except Exception:
                pass

        history.append(ChatMessage(role="user", content=message))
        history.append(ChatMessage(role="assistant", content=final_text))
        reply_low = final_text.lower()
        if any(m in reply_low for m in ("describe the issue", "describe the problem", "issue or problem", "समस्या", "ସମସ୍ୟା")):
            meta["awaiting_complaint_slots"] = True
        if any(m in reply_low for m in ("successfully registered", "ticket number", "टिकट नंबर", "ଟିକେଟ୍ ନମ୍ବର")):
            meta["awaiting_complaint_slots"] = False
        topics = detect_topics(message)
        if topics:
            meta["active_topic"] = topics[0]
        meta["last_user_query"] = message
        if len(history) > 40:
            del history[:-40]
        _voice_test_mirror(
            session_id,
            language,
            message,
            final_text,
            topic=str(meta.get("active_topic") or ""),
        )
        _voice_test_persist_turn(
            session_id,
            language,
            message,
            final_text,
            source=final_source,
            grounded=bool(getattr(resp, "grounded", False)),
            topic=str(meta.get("active_topic") or ""),
            latency_ms=getattr(resp, "latency_ms", None),
        )
        reply_text = (resp.text or "").strip()
        if resp.grounded and reply_text and not reply_text.endswith("?"):
            _follow = {
                "en": "Do you have another question?",
                "hi": "क्या आपका कोई और सवाल है?",
                "or": "ଆପଣଙ୍କର ଆଉ କିଛି ପ୍ରଶ୍ନ ଅଛି କି?",
            }.get(language.lower().split("-")[0], "Do you have another question?")
            reply_text = f"{reply_text} {_follow}"

        return {
            "text": final_text,
            "source": final_source,
            "grounded": resp.grounded,
            "latency_ms": getattr(resp, "latency_ms", None),
        }

    _voice_test_tts_cache: dict[str, bytes] = {}

    @app.get("/api/v1/voice-test/ollama-status", include_in_schema=False)
    async def voice_test_ollama_status():
        import httpx
        gemma_base = os.getenv("LOCAL_GEMMA_BASE_URL", "http://127.0.0.1:8081/v1").rstrip("/")
        ollama_base = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1").replace("/v1", "").rstrip("/")
        ollama_model = os.getenv("OLLAMA_GEMMA_MODEL", "qwen3:1.7b")
        gemma_info = {"available": False, "model": "gemma-4-E2B-it (D:\\Gemma)"}
        ollama_info = {"available": False, "model": ollama_model, "models": []}
        try:
            async with httpx.AsyncClient(timeout=1.5) as client:
                rg = await client.get(f"{gemma_base}/models")
                if rg.status_code == 200:
                    gemma_info["available"] = True
        except Exception:
            pass
        try:
            async with httpx.AsyncClient(timeout=1.5) as client:
                r = await client.get(f"{ollama_base}/api/tags")
                if r.status_code == 200:
                    models = [m.get("name") for m in (r.json().get("models") or []) if m.get("name")]
                    ollama_info["available"] = len(models) > 0
                    ollama_info["models"] = models
        except Exception:
            pass
        return {
            "available": gemma_info["available"] or ollama_info["available"],
            "model": gemma_info["model"] if gemma_info["available"] else ollama_info["model"],
            "models": ollama_info["models"],
            "gemma": gemma_info,
            "ollama": ollama_info,
        }

    @app.post("/api/v1/voice-test/retrain", include_in_schema=False)
    async def voice_test_retrain(payload: dict = None):
        from fastapi.responses import JSONResponse
        body = payload or {}
        total = int(body.get("total_answers") or 0)
        verified = int(body.get("verified_answers") or 0)
        if total <= 0 or verified != total:
            return JSONResponse(
                status_code=400,
                content={"error": f"All answers must be verified before retraining ({verified}/{total} verified)."},
            )
        from pathlib import Path
        from services.knowledge.slm_mini_ivr_model import MODEL_PATH, slm_mini_ivr, train_slm_mini_model_from_db
        tenant_id = os.getenv("TENANT_ID", "879e9bda-8049-4824-9aa0-fc5e9f0012d9")
        st = await train_slm_mini_model_from_db(tenant_id=tenant_id, use_ollama=True)
        catalog = Path(MODEL_PATH).parent / "jana_seva_spoken_catalog.json"
        if catalog.exists():
            st = slm_mini_ivr.merge_curated_catalog(catalog)
        return st

    @app.post("/api/v1/voice-test/tts", include_in_schema=False)
    async def voice_test_tts(payload: dict):
        import io
        import edge_tts
        from fastapi.responses import StreamingResponse

        text = str(payload.get("text") or "").strip()
        if not text:
            return StreamingResponse(io.BytesIO(b""), media_type="audio/mpeg")

        if text in _voice_test_tts_cache:
            return StreamingResponse(io.BytesIO(_voice_test_tts_cache[text]), media_type="audio/mpeg")

        voice = "en-IN-NeerjaNeural"
        communicate = edge_tts.Communicate(text, voice)
        buf = io.BytesIO()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                buf.write(chunk["data"])
        audio_bytes = buf.getvalue()
        if audio_bytes and len(_voice_test_tts_cache) < 200:
            _voice_test_tts_cache[text] = audio_bytes
        return StreamingResponse(io.BytesIO(audio_bytes), media_type="audio/mpeg")

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("services.api.main:app", host="0.0.0.0", port=8000, reload=True)
