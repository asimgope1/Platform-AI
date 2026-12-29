"""
IVR call session — one instance per active WebSocket connection.

Manages:
  • Structured Multilingual IVR Keypad Menu (English, Hindi, Odia)
  • Dynamic DTMF event processing & barge-in interruption
  • accumulation of incoming PCM frames (VAD-gated only during AI_CONVERSATION)
  • Speech-to-Text (Whisper local with language locking)
  • LLM turn via ChatOrchestrator with pgvector RAG & Gemma 4 fallback
  • Text-to-Speech → raw s16le 8 kHz PCM
  • chunked binary sending back on the WebSocket
  • conversation history (system prompt + rolling turns)
"""
from __future__ import annotations

import os
import re
import asyncio
import json
import logging
import time
from collections import deque
from typing import Any, Optional

import numpy as np
from fastapi import WebSocket

from providers.chat.ivr_mini_model import ivr_mini_brain
from audio.service import AudioService
from orchestration.chat_orchestrator import ChatOrchestrator
from platform_core.contracts.requests import ChatMessage, NormalizedChatRequest
from platform_core.security.tenant_context import TenantContext
from services.conversation.response_generator import RAGFirstResponseGenerator
from services.knowledge.knowledge_learning_service import KnowledgeLearningService
from storage.database import async_session
from telephony.pcm_utils import (
    PBX_CHUNK_BYTES,
    PBX_SAMPLE_RATE,
    audio_bytes_to_pcm8k,
    chunk_pcm,
    generate_processing_pulse_pcm,
    is_silence,
    pcm_bytes_to_float32,
    wav_bytes_to_pcm8k,
)
from telephony.voice_learning import learn_from_call_summary, learn_from_voice_turn
from telephony.ivr_menu import (
    IVRState,
    IVRMenuStateMachine,
    SUPPORTED_LANGUAGES,
    SERVICE_CATEGORIES,
    SERVICE_BY_KEY,
    MENU_TIMEOUT_SECONDS,
)
from telephony.ivr_prompts import (
    WELCOME_AND_LANGUAGE,
    SERVICE_MENUS,
    SERVICE_NAMES,
    SERVICE_ACKS,
    INVALID_INPUT,
    TIMEOUT_PROMPTS,
    MAX_RETRIES_EXCEEDED,
    HUMAN_TRANSFER,
    get_service_ack_prompt,
)
from telephony.ivr_audio_cache import get_cached_prompt_pcm, store_cached_prompt_pcm
from audio_intelligence import AudioIntelligencePipeline, AudioQualityReport, EnhancedAudioResult
from conversation_intelligence.transcript_confidence import mask_sensitive_text
from decision_engine.decision_manager import Action
from telephony.intelligence import ConversationState, TelephonyIntelligencePipeline
from telephony.turn_latency_telemetry import TurnLatencyTracker

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Tuning constants
# ──────────────────────────────────────────────────────────────────────────────

# How much PCM to accumulate before running STT (avoid dropping crisp short words like 'yes'/'no')
MIN_SPEECH_BYTES = int(PBX_SAMPLE_RATE * 2 * 0.45)    # 0.45 second minimum (7,200 bytes) for conversational phrases
MIN_SHORT_REPLY_BYTES = int(PBX_SAMPLE_RATE * 2 * 0.12)  # 0.12 second minimum for crisp 1–5 digits / yes-no
MAX_SPEECH_SECONDS = float(os.getenv("IVR_MAX_SPEECH_SECONDS", "30"))
MAX_SPEECH_BYTES = int(PBX_SAMPLE_RATE * 2 * MAX_SPEECH_SECONDS)

# Adaptive silence gap before closing an utterance for STT:
# Keep listening a little longer so callers can finish complete sentences;
# short replies use a smaller gap.
SILENCE_GAP_CONVERSATION = float(os.getenv("IVR_SILENCE_GAP_CONVERSATION", "1.20"))
SILENCE_GAP_SHORT_REPLY = float(os.getenv("IVR_SILENCE_GAP_SHORT_REPLY", "0.80"))
SILENCE_GAP_SECONDS = SILENCE_GAP_CONVERSATION

# Keep the call open when the caller pauses: after this idle period, reassure the
# caller that the line is still listening instead of letting the call feel dead.
KEEP_LISTENING_IDLE_SECONDS = float(os.getenv("IVR_KEEP_LISTENING_IDLE_SECONDS", "12"))
KEEP_LISTENING_PROMPT_SECONDS = float(os.getenv("IVR_KEEP_LISTENING_PROMPT_SECONDS", "20"))
KEEP_LISTENING_PROMPTS = {
    "en": "I’m still listening. Please tell me your question when you’re ready.",
    "hi": "मैं अभी भी सुन रही हूँ। जब आप तैयार हों, अपना सवाल बोलिए।",
    "or": "ମୁଁ ଏବେ ବି ଶୁଣୁଛି। ଆପଣ ପ୍ରସ୍ତୁତ ହେଲେ ଆପଣଙ୍କ ପ୍ରଶ୍ନ କୁହନ୍ତୁ।",
}
KEEP_LISTENING_PROMPT = KEEP_LISTENING_PROMPTS["en"]

# Delay between sending 20 ms PCM reply frames (throttles playback to real-time)
FRAME_INTERVAL_SECONDS = 0.020   # 20 ms

from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv(usecwd=True))

# Barge-in speech protection:
# In telephony over Asterisk/SIP without hardware acoustic echo cancellation (AEC), voice barge-in
# can pick up speaker/mic bleed and cut off bot voice. Default to false so bot speech is NEVER cut off!
# DTMF keypad barge-in (pressing 1, 2, 3...) is ALWAYS enabled and 100% reliable.
VOICE_BARGE_IN_ENABLED = os.getenv("IVR_VOICE_BARGE_IN_ENABLED", "false").lower() in ("1", "true", "yes")
BARGE_IN_COOLDOWN_SECONDS = float(os.getenv("IVR_BARGE_IN_COOLDOWN_SECONDS", "0.25"))
BARGE_IN_DUCK_RMS_THRESHOLD = float(os.getenv("IVR_BARGE_IN_DUCK_RMS_THRESHOLD", "520.0"))
BARGE_IN_RMS_THRESHOLD = float(os.getenv("IVR_BARGE_IN_RMS_THRESHOLD", "900.0"))
BARGE_IN_MIN_CONSECUTIVE_FRAMES = int(os.getenv("IVR_BARGE_IN_MIN_CONSECUTIVE_FRAMES", "3"))  # ~60 ms real speech
BARGE_IN_DUCK_GAIN = float(os.getenv("IVR_BARGE_IN_DUCK_GAIN", "0.22"))
# Soft barge-in while playing follow-up / keep-listening so "connect me to an agent" is not ignored.
SOFT_LISTEN_DUCK_RMS = float(os.getenv("IVR_SOFT_LISTEN_DUCK_RMS", "380.0"))
SOFT_LISTEN_VOICE_RMS = float(os.getenv("IVR_SOFT_LISTEN_VOICE_RMS", "620.0"))
# Require real speech energy to commit barge-in — ambient noise must not cancel TTS into silence.
BARGE_IN_REQUIRE_VOICE_FRAMES = os.getenv("IVR_BARGE_IN_REQUIRE_VOICE_FRAMES", "true").lower() in (
    "1",
    "true",
    "yes",
)
FOLLOWUP_LISTEN_GAP_SECONDS = float(os.getenv("IVR_FOLLOWUP_LISTEN_GAP_SECONDS", "0.65"))

# Soothing waiting melody while STT / RAG / LLM / TTS runs (starts ASAP after a brief settle)
PROCESSING_SOUND_ENABLED = os.getenv("IVR_PROCESSING_SOUND_ENABLED", "true").lower() in ("1", "true", "yes")
# ~0.35s: skip tune on instant replies; still start before typical Whisper/AI latency (~1–3s)
PROCESSING_SOUND_INITIAL_DELAY_SECONDS = float(os.getenv("IVR_PROCESSING_SOUND_DELAY_SECONDS", "0.08"))
# Near-continuous soft loop (phrase is ~1.8s; tiny gap only)
PROCESSING_SOUND_INTERVAL_SECONDS = float(os.getenv("IVR_PROCESSING_SOUND_INTERVAL_SECONDS", "0.12"))
TRANSFER_HOLD_TUNE_SECONDS = float(os.getenv("IVR_TRANSFER_HOLD_TUNE_SECONDS", "8.0"))

# Model used for chat; override via env / config
DEFAULT_CHAT_MODEL = os.getenv("IVR_CHAT_MODEL", "ivr-rag-mini")
GEMMA_MODEL_ALIAS = os.getenv("GEMMA_MODEL_ALIAS", "gemma4")

_LEGACY_LOCAL_TOOLS_REPLACED_BY_REMOTE = frozenset(
    {"count_open_purchase_requests", "get_customer_info"}
)
_CORE_IVR_TOOLS = frozenset(
    {
        "search_customer",
        "get_customer_details",
        "get_order_status",
        "get_customer_orders",
        "search_existing_complaints",
        "create_complaint",
        "register_complaint",
        "get_complaint_status",
        "get_customer_complaints",
    }
)
_CONDITIONAL_IVR_TOOL_KEYWORDS = (
    ("get_order_tracking", ("track", "tracking", "awb", "courier", "shipment", "shipped", "delivery", "dispatch", "ট্র্যাক", "ट्रैक")),
    ("get_payment_status", ("payment", "paid", "refund", "upi", "card", "transaction", "money", "charge", "पेमेंट", "रिफंड")),
    ("get_invoice_details", ("invoice", "bill", "receipt", "gst", "tax", "बिल", "इनवॉइस")),
    ("get_customer_order_summary", ("summary", "all orders", "history", "total spend", "recent orders")),
    ("escalate_complaint", ("escalate", "escalation", "supervisor", "manager", "urgent", "unresolved", "no callback", "delay")),
    ("add_complaint_note", ("note", "comment", "remark", "follow up", "followup", "add info")),
    ("update_complaint", ("update", "modify", "change", "edit", "resolution", "close complaint")),
    ("call_external_api", ("api", "webhook", "external", "sync", "crm", "trigger")),
    ("search_knowledge_documents", ("policy", "rule", "faq", "how to", "warranty", "return window", "document", "नियम")),
    ("search_database_records", ("search database", "find record", "lookup table", "product sku", "catalog")),
)


def _supports_tool_calling_safe(alias: str) -> Optional[bool]:
    """Return True/False if provider_registry knows the alias, or None if uninitialized/unknown."""
    try:
        from platform_core.contracts.capabilities import ModelCapability
        from providers.registry import provider_registry

        if not provider_registry.models:
            return None
        meta = provider_registry.get_model_metadata(alias)
        if meta.provider_id == "windows_ollama" and "gemma2" in (meta.underlying_model or "").lower():
            return False
        return meta.supports(ModelCapability.TOOL_CALLING)
    except Exception:
        return None


def _resolve_ivr_tool_model_alias(
    preferred_alias: str,
    has_tools: bool,
    settings_alias: Optional[str] = None,
) -> str:
    """Resolve an IVR model alias that is guaranteed tool-capable when tools are attached."""
    if not has_tools:
        return preferred_alias

    candidates: list[str] = []
    for cand in (preferred_alias, settings_alias, "gemma4", "gemma", "general-chat"):
        if cand and cand not in candidates:
            candidates.append(cand)

    # First respect explicit non-gemma2 preferred alias if tool-capable
    pref_ok = _supports_tool_calling_safe(preferred_alias)
    if pref_ok is True:
        return preferred_alias
    if pref_ok is None:
        if preferred_alias and preferred_alias != "ivr-rag-mini" and "gemma2" not in preferred_alias.lower():
            return preferred_alias
        fallback = settings_alias or "gemma4"
        return "gemma4" if (fallback == "ivr-rag-mini" or "gemma2" in fallback.lower()) else fallback

    # Registry initialized and preferred_alias does not support tools -> pick first tool-capable alias
    for cand in candidates[1:]:
        if _supports_tool_calling_safe(cand) is True:
            logger.info(
                f"[IVR] Switching model alias from '{preferred_alias}' to tool-capable '{cand}'."
            )
            return cand

    return settings_alias or "gemma4"


def _select_ivr_session_tools(
    all_tool_schemas: list[dict[str, Any]],
    user_text: str,
    history: list[ChatMessage],
    service_category: Optional[str],
    remote_tools_active: bool,
) -> Optional[list[dict[str, Any]]]:
    """Keep live call tool schemas focused so local Gemma keeps high accuracy and low latency."""
    if not all_tool_schemas:
        return None

    filtered = all_tool_schemas
    if remote_tools_active:
        filtered = [
            s
            for s in all_tool_schemas
            if (s.get("function") or {}).get("name") not in _LEGACY_LOCAL_TOOLS_REPLACED_BY_REMOTE
        ]

    if len(filtered) <= 10:
        return filtered

    recent_text = " ".join(
        [user_text or "", service_category or "", *((m.content or "") for m in history[-4:])]
    ).lower()

    selected_names = set(_CORE_IVR_TOOLS)
    for tool_name, keywords in _CONDITIONAL_IVR_TOOL_KEYWORDS:
        if any(kw in recent_text for kw in keywords):
            selected_names.add(tool_name)

    focused = [s for s in filtered if (s.get("function") or {}).get("name") in selected_names]
    return focused or filtered

# Ignore PBX transcript events by default; rely on local high-accuracy Whisper STT
PBX_IGNORE_TRANSCRIPT = os.getenv("PBX_IGNORE_TRANSCRIPT", "true").lower() in ("true", "1", "yes")

BASE_SYSTEM_PROMPT = (
    "You are a friendly, polite, and empathetic helpline specialist on a live phone call. "
    "Guidelines for natural phone conversation:\n"
    "1. Speak naturally like a real human helpline representative — never say you are an AI, bot, virtual assistant, or language model.\n"
    "2. Always respond in conversational {language_name}.\n"
    "3. Keep all responses brief and natural (1 to 2 spoken sentences maximum, under 35 words).\n"
    "4. Be polite, warm, direct, and empathetic.\n"
    "5. Do NOT use markdown, bullet points, asterisks, numbered lists, or URLs. Speak plain conversational sentences.\n"
    "6. If the caller asks to talk to a person or representative, warmly inform them that you can transfer them.\n"
    "7. Female Speaker Grammatical Gender: You are speaking with a female voice. In Hindi and any gendered language, ALWAYS use feminine first-person grammatical forms for yourself (e.g. 'कर सकती हूँ', 'सुन रही हूँ', 'मदद करूँगी', 'समझ रही हूँ', 'चेक कर रही हूँ' — NEVER use masculine forms like 'सकता हूँ' or 'रहा हूँ').\n"
    "8. Native Script Pronunciation: When speaking in Hindi or Odia, ALWAYS write technical terms and acronyms in the native script itself. NEVER write English/Latin letters or parenthetical translations in Hindi or Odia responses."
)


# ──────────────────────────────────────────────────────────────────────────────
# IVR session
# ──────────────────────────────────────────────────────────────────────────────

class IVRCallSession:
    """
    Handles one phone call end-to-end with structured keypad IVR navigation
    and seamless transition into RAG-powered AI conversation.
    """

    def __init__(
        self,
        ws: WebSocket,
        orchestrator: ChatOrchestrator,
        audio_service: AudioService,
        chat_model: str = DEFAULT_CHAT_MODEL,
        language: str = "en",
    ):
        self._ws = ws
        self._orchestrator = orchestrator
        self._audio_service = audio_service
        self._chat_model = chat_model
        self._language = language
        self.ignore_pbx_transcript: bool = PBX_IGNORE_TRANSCRIPT
        self.tenant_id = os.getenv("IVR_TENANT_ID", "879e9bda-8049-4824-9aa0-fc5e9f0012d9")

        # IVR Keypad Menu State Machine + Per-Call Immutable Config Snapshot
        self.menu_machine = IVRMenuStateMachine()
        try:
            import copy
            from services.ivr.dynamic_config import ivr_config_registry
            self.ivr_config_snapshot = copy.deepcopy(ivr_config_registry.get_active())
        except Exception:
            from services.ivr.dynamic_config import build_initial_snapshot
            self.ivr_config_snapshot = build_initial_snapshot()
        self.ivr_config_version_id: str = self.ivr_config_snapshot.version_id
        from services.ivr.jana_seva_topics import (
            JANA_SEVA_SERVICE_KEYS,
            build_jana_seva_service_categories,
            is_jana_seva_helpline,
        )

        if is_jana_seva_helpline(self.ivr_config_snapshot.helpline_name or ""):
            snapshot_categories = build_jana_seva_service_categories()
        else:
            snapshot_categories = {
                s.digit: {
                    "key": s.service_key,
                    "label": s.display_name.get("en", s.service_key),
                    "description": s.description.get("en", s.service_key),
                    "intent": s.intent_mapping,
                }
                for s in self.ivr_config_snapshot.services
                if s.enabled and (s.service_key or "") in JANA_SEVA_SERVICE_KEYS
            }
            if not snapshot_categories:
                snapshot_categories = build_jana_seva_service_categories()
        self.menu_machine = IVRMenuStateMachine(
            service_categories=snapshot_categories or None,
            direct_mode=False,
        )
        self.selected_language: str = "en"
        self.selected_service: Optional[str] = None
        self._menu_timeout_task: Optional[asyncio.Task] = None

        # Call metadata & conversation history
        self.call_uuid: Optional[str] = None
        self.caller_number: Optional[str] = None
        self._history: list[ChatMessage] = []
        self._current_turn_metrics = None

        # PCM accumulator (active only in AI_CONVERSATION)
        self._pcm_buffer: bytearray = bytearray()
        self._preroll_buffer: deque[bytes] = deque(maxlen=10)   # 200ms speech-onset preservation buffer
        self._last_voice_ts: float = 0.0
        self._last_keep_listening_prompt_ts: float = 0.0
        self._silence_task: Optional[asyncio.Task] = None
        self._flush_task: Optional[asyncio.Task] = None
        # Post-transfer supervisor listen-in (STT only; no AI replies)
        self._post_transfer_pcm: bytearray = bytearray()
        self._post_transfer_last_voice_ts: float = 0.0
        self._post_transfer_flush_task: Optional[asyncio.Task] = None
        self._post_transfer_busy: bool = False

        # Concurrency & Playback controls (call-scoped — never shared across callers)
        self._pipeline_lock = asyncio.Lock()
        self._playback_lock = asyncio.Lock()
        self._playback_task: Optional[asyncio.Task] = None
        self._processing_task: Optional[asyncio.Task] = None
        self._is_playing: bool = False
        self._is_synthesizing: bool = False
        self._playback_started_ts: float = 0.0
        self._active_playback_reply_seq: int = -1
        self._cleanup_done: bool = False
        self._barge_in_voice_frames: int = 0
        self._barge_in_duck_frames: int = 0
        self._barge_in_preroll: list[bytes] = []
        self._is_ducking: bool = False
        self._duck_gain: float = 1.0
        self._cancelled_by_barge_in: bool = False
        self._barge_in_captured: bool = False
        self.voice_barge_in_enabled: bool = VOICE_BARGE_IN_ENABLED
        # True while follow-up / keep-listening prompts play — softer barge-in so agent requests aren't lost.
        self._soft_listen_playback: bool = False
        self._last_playback_end_ts: float = 0.0
        self._latest_pbx_transcript: str = ""
        self._order_dtmf_buffer: str = ""

        # Milestone 1: Audio Intelligence pipeline & latest diagnostics
        self.audio_pipeline = AudioIntelligencePipeline(sample_rate=PBX_SAMPLE_RATE)
        self.last_audio_quality: Optional[AudioQualityReport] = None
        self.last_enhanced_audio: Optional[EnhancedAudioResult] = None

        # Milestones 2–5: Hybrid Voice Intelligence coordinator & session state
        self.intel_pipeline = TelephonyIntelligencePipeline()
        self.conv_state = ConversationState(
            call_uuid="unknown",
            tenant_id=self.tenant_id,
            language=self.selected_language,
        )
        self._last_stt_result: Optional[dict[str, Any]] = None
        self._last_turn_pcm: bytes = b""
        self._last_turn_intel_ctx: Optional[dict[str, Any]] = None

        # RAG-First Conversational AI Engine & Continuous Knowledge Learning
        self.response_generator = RAGFirstResponseGenerator()
        self.knowledge_learner = KnowledgeLearningService()
        self._last_retrieval_tier: str = "strong"
        self._assistant_name: str | None = os.environ.get("IVR_ASSISTANT_NAME", "").strip() or None

    # ── call lifecycle handlers ───────────────────────────────────────────────

    def on_call_start(self, event: dict[str, Any]) -> None:
        """Invoked when PBX notifies of incoming call connection."""
        self.call_uuid = event.get("uuid") or event.get("call_uuid") or "unknown"
        self._assistant_name = os.environ.get("IVR_ASSISTANT_NAME", "").strip() or None
        if event.get("authorized_customer_id") or event.get("customer_reference"):
            self.authorized_customer_id = str(
                event.get("authorized_customer_id") or event.get("customer_reference")
            ).strip()
        self.caller_number = (
            event.get("caller")
            or event.get("caller_id")
            or event.get("caller_num")
            or event.get("caller_number")
            or event.get("from")
            or event.get("channel")
            or "unknown"
        )
        self.selected_language = "en"
        self.selected_service = None
        self._language = "en"
        self._history = [
            ChatMessage(role="system", content=BASE_SYSTEM_PROMPT.format(language_name="English"))
        ]
        self._pcm_buffer.clear()
        self._last_voice_ts = time.monotonic()
        self._last_keep_listening_prompt_ts = 0.0

        self.conv_state = ConversationState(
            call_uuid=self.call_uuid,
            tenant_id=self.tenant_id,
            language=self.selected_language,
        )
        self._last_stt_result = None
        self._last_turn_pcm = b""
        self._last_turn_intel_ctx = None
        self._order_dtmf_buffer = ""

        # Start menu state machine in LANGUAGE_SELECTION
        self.menu_machine.start_call()
        logger.info(
            f"[IVR] 📞 Call started: uuid={self.call_uuid} | Caller: {self.caller_number} | State: {self.menu_machine.state}"
        )
        try:
            from telephony.call_control import call_control_manager
            call_control_manager.start_call(
                self.call_uuid,
                caller=self.caller_number,
                queue=getattr(self, "service_category", "general") or "general",
            )
        except Exception:
            pass
        try:
            from telephony.live_call_monitor import live_call_monitor
            from telephony.call_control import call_control_manager as _ccm

            rec = ""
            try:
                cdr = getattr(_ccm, "_cdrs", {}).get(self.call_uuid)
                rec = str(getattr(cdr, "recording_path", "") or "")
            except Exception:
                rec = ""
            from telephony.agent_dispatcher import agent_dispatcher

            ai_ext = agent_dispatcher.get_ai_extension()
            agent_dispatcher.remember_caller(self.call_uuid or "", self.caller_number or "unknown")
            live_call_monitor.start_call(
                self.call_uuid,
                caller=self.caller_number or "unknown",
                callee=f"{self._get_helpline_name()} (Ext {ai_ext})",
                language=self.selected_language or "en",
                channel="pbx",
                recording_path=rec,
            )
        except Exception:
            pass

        # Launch the dynamic call flow (direct voice conversation by default,
        # automatically configured from whatever guide/data is ingested).
        asyncio.create_task(self._start_dynamic_call_flow())

    def on_call_end(self, event: dict[str, Any]) -> None:
        """Invoked when PBX or caller hangs up, or upon automated closing.

        Cleanup is idempotent: a second call_end for the same session is a no-op
        and must never clear another caller's state.
        """
        if self.menu_machine.state == IVRState.CALL_END or self._cleanup_done:
            return  # Already concluded
        logger.info(f"[IVR] 📵 Call ended: uuid={self.call_uuid}")
        try:
            from telephony.call_control import call_control_manager
            call_control_manager.end_call(self.call_uuid)
        except Exception:
            pass
        try:
            from telephony.live_call_monitor import live_call_monitor

            live_call_monitor.end_call(
                self.call_uuid or "unknown",
                reason=str(event.get("reason") or "hangup"),
            )
        except Exception:
            pass
        self.menu_machine.state = IVRState.CALL_END
        self._is_playing = False
        self._is_synthesizing = False
        # Invalidate any in-flight TTS ownership for this call only.
        self._active_playback_reply_seq = -1
        self._cancel_menu_timeout()

        if self._playback_task and not self._playback_task.done():
            self._playback_task.cancel()
        self._cancel_processing_sound()
        if self._silence_task and not self._silence_task.done():
            self._silence_task.cancel()
        if self._flush_task and not self._flush_task.done():
            self._flush_task.cancel()
        self._pcm_buffer.clear()
        self._barge_in_preroll.clear()
        self._preroll_buffer.clear()
        self._cleanup_done = True

        # Release any assigned agent extension back to available pool
        try:
            from telephony.agent_dispatcher import agent_dispatcher
            agent_dispatcher.release_call(self.call_uuid)
        except Exception:
            pass

        # Record end-of-call resolution telemetry before clearing session state
        try:
            self.intel_pipeline.record_call_end(self.conv_state)
        except Exception as exc:
            logger.debug(f"[IVR] Non-fatal call end telemetry error: {exc}")

        # Continuous Learning: summarize and store call dialogue in pgvector
        if self._history and len(self._history) > 1:
            asyncio.create_task(
                learn_from_call_summary(
                    tenant_id=self.tenant_id,
                    call_uuid=self.call_uuid,
                    history=list(self._history),
                    service_category=self.selected_service,
                    language=self.selected_language,
                )
            )

        # Clear call-scoped dialogue state so it cannot leak into a later call.
        try:
            from services.conversation.dialogue_state import CANCELLED, IDLE

            self.conv_state.pending_info = None
            self.conv_state.pending_clarification = None
            self.conv_state.original_transcript = ""
            self.conv_state.dialogue_state = CANCELLED
            self.conv_state.reply_seq = int(self.conv_state.reply_seq or 0) + 1
            self.conv_state.compound_topics = {}
            # Keep terminal state distinct briefly then idle semantics for telemetry.
            self.conv_state.dialogue_state = IDLE
        except Exception:
            pass

        self._history.clear()

    # ── DTMF & Menu Navigation ───────────────────────────────────────────────

    def _stop_playback(self, reason: str = "barge_in") -> None:
        """Immediately interrupts active audio playback to Asterisk.

        Bumps reply_seq so in-flight sentence streaming / late TTS callbacks
        lose ownership and cannot resume stale audio for this call.
        """
        if self._current_turn_metrics is not None:
            self._current_turn_metrics.mark("interruption_detected")
            self._current_turn_metrics.mark("cancellation_requested")
        if self._playback_task and not self._playback_task.done():
            logger.info(f"[IVR] ⚡ Barge-in: cancelling playback task ({reason})")
            self._cancelled_by_barge_in = reason in (
                "voice_barge_in",
                "dtmf_keypad",
                "transcript_barge_in",
                "barge_in",
            )
            self._playback_task.cancel()
        _stream_ev = getattr(self, "_stream_cancel_event", None)
        if _stream_ev is not None:
            _stream_ev.set()
        _stream_task = getattr(self, "_stream_pipeline_task", None)
        if _stream_task is not None and not _stream_task.done():
            _stream_task.cancel()
        self._cancel_processing_sound()
        self._is_playing = False
        self._is_ducking = False
        self._duck_gain = 1.0
        self._barge_in_voice_frames = 0
        self._barge_in_duck_frames = 0
        self._barge_in_preroll.clear()
        # Invalidate playback ownership before bumping reply_seq.
        self._active_playback_reply_seq = -1
        # Version the reply so a stale TTS completion cannot overwrite newer state.
        try:
            from services.conversation.dialogue_state import INTERRUPTED, PendingInfoOffer
            from services.conversation.stt_interpretation import PendingClarification

            self.conv_state.reply_seq = int(getattr(self.conv_state, "reply_seq", 0) or 0) + 1
            self.conv_state.dialogue_state = INTERRUPTED
            # Drop a pending offer created by the interrupted turn — it was not fully delivered.
            pending = PendingInfoOffer.from_dict(self.conv_state.pending_info)
            if pending is not None and int(pending.turn_id) == int(getattr(self.conv_state, "turn_id", -1) or -1):
                self.conv_state.pending_info = None
                logger.info(
                    f"[IVR] Cleared undelivered pending_info after interrupt "
                    f"(uuid={self.call_uuid}, turn_id={self.conv_state.turn_id})"
                )
            pclar = PendingClarification.from_dict(getattr(self.conv_state, "pending_clarification", None))
            if pclar is not None and int(pclar.turn_id) == int(getattr(self.conv_state, "turn_id", -1) or -1):
                self.conv_state.pending_clarification = None
                logger.info(
                    f"[IVR] Cleared undelivered pending_clarification after interrupt "
                    f"(uuid={self.call_uuid}, turn_id={self.conv_state.turn_id})"
                )
        except Exception:
            pass
        if self._current_turn_metrics is not None:
            self._current_turn_metrics.mark("cancellation_completed")

    @staticmethod
    def speech_listening_states() -> tuple:
        """States where caller microphone audio is accepted for STT."""
        return (IVRState.LANGUAGE_SELECTION, IVRState.AI_CONVERSATION, IVRState.FEEDBACK, IVRState.SERVICE_SELECTION)

    def _accepts_caller_speech(self) -> bool:
        return self.menu_machine.state in self.speech_listening_states()

    def _clear_feedback_pending(self, *, next_state: Optional[IVRState] = None) -> None:
        """Clear sticky rating collection so menu digits are not eaten as 1–5 scores."""
        was_feedback = (
            self.menu_machine.state == IVRState.FEEDBACK or self.conv_state.awaiting_feedback
        )
        self.conv_state.awaiting_feedback = False
        if self.menu_machine.state == IVRState.FEEDBACK:
            self.menu_machine.state = next_state or IVRState.AI_CONVERSATION
        elif next_state is not None and was_feedback:
            self.menu_machine.state = next_state

    def _promote_service_menu_to_ai_if_needed(self) -> None:
        """Caller spoke on the topic menu — open AI so Voter ID / complaint speech works."""
        if self.menu_machine.state != IVRState.SERVICE_SELECTION:
            return
        self._cancel_menu_timeout()
        self.menu_machine.state = IVRState.AI_CONVERSATION
        self.menu_machine.retries = 0
        if not self.menu_machine.service_key:
            self.menu_machine.service_key = "general"
            self.menu_machine.service_info = {
                "key": "general",
                "label": "General Assistance",
            }
        self.selected_service = self.selected_service or "general"
        self.conv_state.service_category = self.selected_service
        self._language = self.selected_language or self._language or "en"
        if not self._history:
            self._history = [
                ChatMessage(role="system", content=self._build_dynamic_system_prompt())
            ]
        logger.info(
            f"[IVR] 🎤 Service-menu speech → AI_CONVERSATION "
            f"(service={self.selected_service!r}, uuid={self.call_uuid})"
        )

    def _start_processing_sound(self) -> None:
        """Start soothing waiting melody ASAP when a turn may take a couple of seconds."""
        if not PROCESSING_SOUND_ENABLED:
            return
        if self.menu_machine.state not in (
            IVRState.AI_CONVERSATION,
            IVRState.FEEDBACK,
            IVRState.ESCALATED,
            IVRState.SERVICE_SELECTION,
        ):
            return
        if self._processing_task and not self._processing_task.done():
            return
        self._processing_task = asyncio.create_task(self._processing_sound_loop())

    def _cancel_processing_sound(self) -> None:
        """Synchronously request cancellation of any waiting/processing sound task."""
        task = self._processing_task
        self._processing_task = None
        if task and not task.done():
            task.cancel()

    async def _stop_processing_sound(self) -> None:
        """Cancel waiting/processing sound and wait until playback lock is released."""
        task = self._processing_task
        self._processing_task = None
        if task and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    def _claim_processing_playback(self) -> int:
        """Own reply_seq so waiting/hold chimes are not rejected as stale PCM."""
        seq = int(getattr(self.conv_state, "reply_seq", 0) or 0)
        if seq < 0:
            seq = 0
            self.conv_state.reply_seq = seq
        self._active_playback_reply_seq = seq
        return seq

    _WAIT_FILLERS = {
        "en": [
            "Sure, one moment.",
            "Let me check that for you.",
            "Okay, just a second.",
            "Hmm, checking that now.",
        ],
        "hi": [
            "जी, एक सेकंड।",
            "अच्छा, देख रही हूँ।",
            "जी, अभी बता रही हूँ।",
            "बस एक पल।",
        ],
        "or": [
            "ହଁ, ଗୋଟିଏ ସେକେଣ୍ଡ।",
            "ମୁଁ ଏବେ ଦେଖୁଛି।",
            "ଠିକ୍ ଅଛି, ଟିକେ ଅପେକ୍ଷା କରନ୍ତୁ।",
        ],
    }

    async def _get_wait_filler_pcm(self, lang: str) -> Optional[bytes]:
        lang_key = (lang or "en").lower().split("-")[0]
        if lang_key not in self._WAIT_FILLERS:
            lang_key = "en"
        phrases = self._WAIT_FILLERS[lang_key]
        idx = getattr(self, "_wait_filler_idx", 0)
        self._wait_filler_idx = idx + 1
        phrase = phrases[idx % len(phrases)]
        cached = get_cached_prompt_pcm(phrase)
        if cached:
            return cached
        try:
            from providers.text_to_speech.sarvam_tts import SarvamTTSAdapter, is_sarvam_tts_enabled
            if is_sarvam_tts_enabled():
                if not hasattr(self, "_sarvam_tts_adapter") or self._sarvam_tts_adapter is None:
                    self._sarvam_tts_adapter = SarvamTTSAdapter()
                res = await self._sarvam_tts_adapter.synthesize(phrase, language=lang_key)
                pcm = res["pcm16"]
                if pcm and len(pcm) > 500:
                    store_cached_prompt_pcm(phrase, pcm)
                return pcm
        except Exception as _fexc:
            logger.debug(f"[IVR] Wait filler Sarvam TTS skipped: {_fexc}")
        try:
            tts_bytes = await self._audio_service.synthesize(
                text=phrase,
                model="tts-1",
                voice="alloy",
                response_format="wav",
            )
            pcm = await asyncio.to_thread(_tts_output_to_pcm8k, tts_bytes)
            if pcm and len(pcm) > 500:
                store_cached_prompt_pcm(phrase, pcm)
            return pcm
        except Exception as _fexc2:
            logger.debug(f"[IVR] Wait filler Edge-TTS skipped: {_fexc2}")
        return None

    async def _processing_sound_loop(self) -> None:
        """Speak a natural human filler ('One moment, checking...') instead of an old-school hold tune."""
        owned_seq = -1
        try:
            await asyncio.sleep(max(0.0, PROCESSING_SOUND_INITIAL_DELAY_SECONDS))
            if (
                self.menu_machine.state not in (IVRState.AI_CONVERSATION, IVRState.FEEDBACK, IVRState.ESCALATED)
                or self._is_playing
            ):
                return
            lang = getattr(self, "_language", "en") or "en"
            filler_pcm = await self._get_wait_filler_pcm(lang)
            if filler_pcm:
                owned_seq = self._claim_processing_playback()
                logger.info(f"[IVR] 💬 Speaking natural wait filler (lang={lang}, uuid={self.call_uuid})...")
                await self._stream_pcm_frames(filler_pcm, verbose_logs=False)
                return
            # Fallback to soft pulse only if filler TTS unavailable
            pulse_pcm = generate_processing_pulse_pcm(peak_amplitude=3600.0)
            owned_seq = self._claim_processing_playback()
            await self._stream_pcm_frames(pulse_pcm, verbose_logs=False)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug(f"[IVR] Processing filler loop ended: {exc}")
        finally:
            if owned_seq >= 0 and self._active_playback_reply_seq == owned_seq:
                self._active_playback_reply_seq = -1

    async def _play_transfer_hold_tune(self, seconds: Optional[float] = None) -> None:
        """Soothing hold melody after transfer announcement so the line is not silent."""
        if not PROCESSING_SOUND_ENABLED:
            return
        duration = float(TRANSFER_HOLD_TUNE_SECONDS if seconds is None else seconds)
        if duration <= 0:
            return
        pulse_pcm = generate_processing_pulse_pcm(peak_amplitude=4800.0)
        deadline = time.monotonic() + duration
        owned_seq = -1
        logger.info(f"[IVR] 🎵 Transfer hold tune for {duration:.1f}s (uuid={self.call_uuid})")
        try:
            while time.monotonic() < deadline and self.menu_machine.state == IVRState.ESCALATED:
                if self._is_playing:
                    await asyncio.sleep(0.15)
                    continue
                owned_seq = self._claim_processing_playback()
                await self._stream_pcm_frames(pulse_pcm, verbose_logs=False)
                await asyncio.sleep(max(0.05, PROCESSING_SOUND_INTERVAL_SECONDS))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug(f"[IVR] Transfer hold tune ended: {exc}")
        finally:
            if owned_seq >= 0 and self._active_playback_reply_seq == owned_seq:
                self._active_playback_reply_seq = -1

    def _min_speech_bytes(self) -> int:
        """Allow shorter utterances (e.g. '5', 'yes', 'no') during confirmation, feedback, or digit collection."""
        if (
            self.menu_machine.state == IVRState.FEEDBACK
            or self.conv_state.awaiting_feedback
            or self.conv_state.awaiting_resolution_confirmation
            or self.conv_state.awaiting_order_id_digits
        ):
            return MIN_SHORT_REPLY_BYTES
        return MIN_SPEECH_BYTES

    def _silence_gap_seconds(self) -> float:
        """Adaptive silence gap: 0.80s for crisp single-digit/rating replies, 1.20s for conversational speech."""
        if (
            self.menu_machine.state == IVRState.FEEDBACK
            or self.conv_state.awaiting_feedback
            or self.conv_state.awaiting_resolution_confirmation
            or self.conv_state.awaiting_order_id_digits
        ):
            return SILENCE_GAP_SHORT_REPLY
        return SILENCE_GAP_CONVERSATION

    async def _maybe_send_keep_listening_prompt(self) -> None:
        """Keep the call alive during pauses by reassuring the caller we are listening.

        This intentionally never hangs up: it only plays a short listening prompt
        when the caller has been silent for the configured idle period.
        """
        now = time.monotonic()
        if self.menu_machine.state != IVRState.AI_CONVERSATION:
            return
        if self._is_playing or self._is_synthesizing or self._pipeline_lock.locked():
            return
        if len(self._pcm_buffer) >= self._min_speech_bytes():
            return
        if (now - self._last_voice_ts) < KEEP_LISTENING_IDLE_SECONDS:
            return
        if (now - self._last_keep_listening_prompt_ts) < KEEP_LISTENING_PROMPT_SECONDS:
            return

        self._last_keep_listening_prompt_ts = now
        self._last_voice_ts = now
        lang = self.selected_language or self._language or "en"
        if getattr(self.conv_state, "awaiting_transfer_confirmation", False):
            prompt = {
                "en": "I’m still here. Say yes or press 9 to talk to an agent, or ask another question.",
                "hi": "मैं अभी भी यहाँ हूँ। एजेंट से बात के लिए हाँ बोलिए या 9 दबाएँ, या कोई और सवाल पूछिए।",
                "or": "ମୁଁ ଏବେ ବି ଏଠି ଅଛି। ଏଜେଣ୍ଟ ସହ କଥା ପାଇଁ ହଁ କୁହନ୍ତୁ କିମ୍ବା 9 ଦବାନ୍ତୁ, କିମ୍ବା ଅନ୍ୟ ପ୍ରଶ୍ନ ପଚାରନ୍ତୁ।",
            }.get(lang, KEEP_LISTENING_PROMPTS["en"])
        else:
            prompt = KEEP_LISTENING_PROMPTS.get(lang, KEEP_LISTENING_PROMPTS["en"])
        logger.info(f"[IVR] 🎧 Keep-listening prompt (uuid={self.call_uuid}); line remains open.")
        self._soft_listen_playback = True
        try:
            await self._play_prompt(prompt)
        finally:
            self._soft_listen_playback = False

    async def on_dtmf(self, digit: str, event: Optional[dict[str, Any]] = None) -> None:
        """
        Processes a keypad digit pressed by the caller.
        Supports instant barge-in interruption of active menu prompts.
        """
        digit = digit.strip()
        logger.info(
            f"[IVR] 🔢 on_dtmf digit='{digit}' | Current State={self.menu_machine.state} | Retries={self.menu_machine.retries}"
        )

        # Stop pending menu timeout timer
        self._cancel_menu_timeout()

        # Interrupt active audio prompt playback immediately (barge-in)
        self._stop_playback(reason="dtmf_keypad")

        # Press 9 → live agent always wins (even during feedback / sticky awaiting flags).
        if digit == "9" and not self.conv_state.awaiting_order_id_digits:
            if self._silence_task and not self._silence_task.done():
                self._silence_task.cancel()
            self._pcm_buffer.clear()
            self._preroll_buffer.clear()
            self.conv_state.awaiting_feedback = False
            self.conv_state.awaiting_complaint_slots = False
            self.conv_state.awaiting_transfer_confirmation = False
            self.conv_state.awaiting_resolution_confirmation = False
            self.conv_state.explicit_agent_request = True
            self.conv_state.transfer_accepted = True
            logger.info("[IVR] Caller requested human assistance (DTMF 9).")
            asyncio.create_task(self._initiate_live_transfer(reason="dtmf_keypad_human_transfer"))
            return

        # Collect 1-5 satisfaction rating via keypad when awaiting feedback
        if (
            (self.menu_machine.state == IVRState.FEEDBACK or self.conv_state.awaiting_feedback)
            and digit in {"1", "2", "3", "4", "5"}
        ):
            if self._silence_task and not self._silence_task.done():
                self._silence_task.cancel()
            self._pcm_buffer.clear()
            self._preroll_buffer.clear()
            logger.info(f"[IVR] ⭐ Received DTMF satisfaction rating '{digit}/5'")
            asyncio.create_task(self._process_dtmf_order_digits(digit))
            return

        # Collect 4-digit Order ID via keypad when awaiting order digits in AI conversation
        # (checked before menu_machine so digits containing '9' do not trigger human transfer mid-entry)
        if (
            self.menu_machine.state == IVRState.AI_CONVERSATION
            and self.conv_state.awaiting_order_id_digits
            and len(digit) == 1
            and digit.isdigit()
        ):
            # Cancel any buffered voice flush so spoken noise doesn't race with keypad digits
            if self._silence_task and not self._silence_task.done():
                self._silence_task.cancel()
            self._pcm_buffer.clear()
            self._preroll_buffer.clear()

            self._order_dtmf_buffer += digit
            logger.info(
                f"[IVR] 🔢 Collected Order ID DTMF digit '{digit}' "
                f"(buffer='{self._order_dtmf_buffer}')"
            )
            if len(self._order_dtmf_buffer) >= 4:
                digits4 = self._order_dtmf_buffer[-4:]
                self._order_dtmf_buffer = ""
                asyncio.create_task(self._process_dtmf_order_digits(digits4))
            return

        new_state, action = self.menu_machine.process_dtmf(digit)
        logger.info(f"[IVR] Menu Transition -> State={new_state}, Action={action}")

        if action == "LANGUAGE_SELECTED":
            self.selected_language = self.menu_machine.language
            self._language = self.selected_language
            self.conv_state.language = self.selected_language
            logger.info(f"[IVR] Language set to: '{self.selected_language}'")
            # Language confirm + capabilities, then open AI so caller can speak freely
            asyncio.create_task(self._play_language_confirm_and_open_ai())

        elif action == "SERVICE_SELECTED":
            from services.ivr.jana_seva_topics import JANA_SEVA_SERVICE_KEYS

            raw_key = (self.menu_machine.service_key or "").strip()
            if raw_key and raw_key not in JANA_SEVA_SERVICE_KEYS:
                logger.warning(
                    f"[IVR] Remapping non-Jana-Seva service key {raw_key!r} → 'general'"
                )
                raw_key = "general"
                self.menu_machine.service_key = raw_key
                if self.menu_machine.service_info is not None:
                    self.menu_machine.service_info = {
                        **self.menu_machine.service_info,
                        "key": raw_key,
                        "label": "General Assistance",
                    }
            self.selected_service = raw_key or "general"
            self.conv_state.service_category = self.selected_service
            logger.info(f"[IVR] Service category set to: '{self.selected_service}'")
            asyncio.create_task(self._play_service_ack_and_start_ai())

        elif action == "HUMAN_TRANSFER":
            logger.info("[IVR] Caller requested human assistance.")
            asyncio.create_task(self._play_transfer_notice())

        elif action == "MAIN_MENU":
            # From AI conversation: press 0 → previous (topic) menu + full re-explain.
            logger.info("[IVR] Caller pressed 0 — returning to previous (service) menu.")
            self._clear_feedback_pending(next_state=IVRState.SERVICE_SELECTION)
            self.selected_service = None
            self.conv_state.service_category = None
            self.conv_state.awaiting_complaint_slots = False
            self.conv_state.active_topic = None
            asyncio.create_task(self._play_return_to_main_menu())

        elif action == "BACK_TO_LANGUAGE":
            # From topic menu: press 0 → previous (language) menu + full re-explain.
            logger.info("[IVR] Caller pressed 0 — returning to previous (language) menu.")
            self._clear_feedback_pending(next_state=IVRState.LANGUAGE_SELECTION)
            self.selected_service = None
            self.conv_state.service_category = None
            self.conv_state.active_topic = None
            asyncio.create_task(self._play_return_to_language_menu())

        elif action == "REPEAT_MENU":
            # On language menu: press 0 re-explains the same (previous/current) menu.
            logger.info("[IVR] Caller pressed 0 — re-explaining current language menu.")
            if self.menu_machine.direct_mode or self.menu_machine.state == IVRState.LANGUAGE_SELECTION:
                asyncio.create_task(self._play_repeat_language_menu())
            else:
                asyncio.create_task(self._play_service_menu())

        elif action == "INVALID_INPUT":
            logger.warning(f"[IVR] Invalid digit '{digit}' for state {self.menu_machine.state}.")
            asyncio.create_task(self._play_invalid_input_and_repeat())

        elif action == "MAX_RETRIES_EXCEEDED":
            logger.warning("[IVR] Max invalid retries exceeded; applying default route.")
            if self.menu_machine.state == IVRState.SERVICE_SELECTION:
                self.selected_language = self.menu_machine.language or "en"
                self._language = self.selected_language
                asyncio.create_task(self._play_language_confirm_and_open_ai())
            elif self.menu_machine.state == IVRState.AI_CONVERSATION:
                self.selected_service = self.menu_machine.service_key
                asyncio.create_task(self._play_service_ack_and_start_ai())

        elif action == "IGNORED":
            logger.debug(f"[IVR] Digit '{digit}' ignored in state {self.menu_machine.state}.")

    def _schedule_menu_timeout(self, seconds: float = MENU_TIMEOUT_SECONDS) -> None:
        """Schedules a timeout callback if caller does not press a key."""
        self._cancel_menu_timeout()
        self._menu_timeout_task = asyncio.create_task(self._on_menu_timeout(seconds))

    def _cancel_menu_timeout(self) -> None:
        """Cancels any active menu timeout task."""
        if self._menu_timeout_task and not self._menu_timeout_task.done():
            self._menu_timeout_task.cancel()
            self._menu_timeout_task = None

    async def _on_menu_timeout(self, seconds: float) -> None:
        """Fires when no keypad input is received within timeout window."""
        try:
            await asyncio.sleep(seconds)
            if self.menu_machine.state in (IVRState.LANGUAGE_SELECTION, IVRState.SERVICE_SELECTION):
                state, action = self.menu_machine.handle_timeout()
                logger.info(f"[IVR] ⏱️ Menu Timeout (retries={self.menu_machine.retries}) -> Action={action}")

                if action == "MAX_RETRIES_EXCEEDED":
                    if state == IVRState.SERVICE_SELECTION:
                        self.selected_language = self.menu_machine.language or "en"
                        self._language = self.selected_language
                        asyncio.create_task(self._play_language_confirm_and_open_ai())
                    else:
                        self.selected_service = self.menu_machine.service_key
                        asyncio.create_task(self._play_service_ack_and_start_ai())
                else:
                    asyncio.create_task(self._play_timeout_and_repeat())
        except asyncio.CancelledError:
            pass

    # ── Dynamic Call Flow (No Hardcoded IVR Menus) ──────────────────────────

    def _get_helpline_name(self) -> str:
        """Returns the dynamic helpline name derived from the active ingested guide."""
        name = (getattr(self.ivr_config_snapshot, "helpline_name", None) or "").strip()
        if "structured kb" in name.lower():
            return "Jana Seva Odisha Service Helpline"
        return name or "AI Helpline"

    def _build_dynamic_system_prompt(self, service_name: Optional[str] = None) -> str:
        """Builds a domain-agnostic system prompt dynamically from the active ingested snapshot."""
        helpline_name = self._get_helpline_name()
        lang_name = {"en": "English", "hi": "Hindi", "or": "Odia"}.get(self.selected_language, "English")
        assistant_name = self._assistant_name
        name_clause = (
            f" If the caller asks your name, say exactly: My name is {assistant_name}, and I am the helpline assistant from {helpline_name}."
            if assistant_name
            else f" If the caller asks your name, what you are, or introduces you, say exactly: I am the helpline assistant from {helpline_name}."
        )
        topic_names = [
            s.display_name.get(self.selected_language, s.display_name.get("en", s.service_key))
            for s in (self.ivr_config_snapshot.services or [])
            if s.enabled
        ]
        scope_line = (
            f"specializing in {service_name}"
            if service_name
            else (
                f"covering {', '.join(topic_names[:6])}"
                if topic_names
                else "ready to help with any questions from the ingested knowledge base"
            )
        )
        return (
            f"You are a friendly, polite, and empathetic helpline specialist for {helpline_name} on a live phone call, {scope_line}. "
            f"Guidelines for natural telephone conversation:\n"
            f"0. Identity: You are the official helpline desk for {helpline_name}. NEVER invent a personal name for yourself (no Sarah, Karen, Lauren, Emma, etc.) and NEVER claim a human identity.{name_clause}\n"
            f"1. Speak naturally like a real human helpline representative — never say you are an AI, bot, virtual assistant, or language model.\n"
            f"2. Use conversational openings when appropriate (e.g. 'Sure, I can check that for you', 'Don't worry', 'Ji bilkul', 'Aap chinta mat kijiye').\n"
            f"3. Always respond in conversational {lang_name}.\n"
            f"4. Keep responses brief: 1 to 2 spoken sentences (under 35 words) so it sounds natural over the phone.\n"
            f"5. Never use markdown, bullet points, asterisks, numbered steps, or URLs. Speak in plain spoken sentences.\n"
            f"6. If the caller asks to speak to an agent or representative, warmly say you are connecting them.\n"
            f"7. Female Speaker Grammatical Gender: You are a female support specialist speaking with a female voice. In Hindi and any gendered language, ALWAYS use feminine first-person grammatical forms for yourself.\n"
            f"8. Native Script Pronunciation: When speaking in Hindi or Odia, write technical terms and acronyms in the native script itself."
        )

    async def _refresh_dynamic_snapshot(self) -> None:
        """Refresh the per-call snapshot from DB (auto-syncing from ingested guide/data)."""
        try:
            from storage.database import async_session
            from services.ivr.dynamic_config import load_active_snapshot_for_call

            async with async_session() as db_session:
                db_snap = await load_active_snapshot_for_call(db_session, tenant_id=self.tenant_id)
                if db_snap:
                    self.ivr_config_snapshot = db_snap
                    self.ivr_config_version_id = db_snap.version_id
                    from services.ivr.jana_seva_topics import (
                        JANA_SEVA_SERVICE_KEYS,
                        build_jana_seva_service_categories,
                        is_jana_seva_helpline,
                        jana_seva_service_menus,
                    )

                    polluted = "structured kb" in (db_snap.helpline_name or "").lower()
                    if (
                        is_jana_seva_helpline(db_snap.helpline_name or "")
                        or polluted
                        or is_jana_seva_helpline(getattr(db_snap, "source_document_id", "") or "")
                    ):
                        snapshot_categories = build_jana_seva_service_categories()
                        self.ivr_config_snapshot.service_menus = jana_seva_service_menus()
                        self.ivr_config_snapshot.helpline_name = "Jana Seva Odisha Service Helpline"
                        # Rewrite greetings — name alone is not enough if welcome text was baked wrong.
                        hl = "Jana Seva Odisha Service Helpline"
                        self.ivr_config_snapshot.welcome_greetings = {
                            "en": f"Welcome to {hl}. Press 1 for English, 2 for Hindi, 3 for Odia.",
                            "hi": f"{hl} में आपका स्वागत है। अंग्रेजी के लिए 1, हिंदी के लिए 2, उड़िया के लिए 3 दबाएं।",
                            "or": f"{hl} କୁ ସ୍ୱାଗତ। ଇଂରାଜୀ ପାଇଁ 1, ହିନ୍ଦୀ ପାଇଁ 2, ଓଡ଼ିଆ ପାଇଁ 3 ଦବାନ୍ତୁ।",
                        }
                    else:
                        snapshot_categories = {
                            s.digit: {
                                "key": s.service_key,
                                "label": s.display_name.get("en", s.service_key),
                                "description": s.description.get("en", s.service_key),
                                "intent": s.intent_mapping,
                            }
                            for s in db_snap.services
                            if s.enabled and (s.service_key or "") in JANA_SEVA_SERVICE_KEYS
                        }
                        if not snapshot_categories:
                            snapshot_categories = build_jana_seva_service_categories()
                            self.ivr_config_snapshot.service_menus = jana_seva_service_menus()
                            self.ivr_config_snapshot.helpline_name = "Jana Seva Odisha Service Helpline"
                            hl = "Jana Seva Odisha Service Helpline"
                            self.ivr_config_snapshot.welcome_greetings = {
                                "en": f"Welcome to {hl}. Press 1 for English, 2 for Hindi, 3 for Odia.",
                                "hi": f"{hl} में आपका स्वागत है। अंग्रेजी के लिए 1, हिंदी के लिए 2, उड़िया के लिए 3 दबाएं।",
                                "or": f"{hl} କୁ ସ୍ୱାଗତ। ଇଂରାଜୀ ପାଇଁ 1, ହିନ୍ଦୀ ପାଇଁ 2, ଓଡ଼ିଆ ପାଇଁ 3 ଦବାନ୍ତୁ।",
                            }
                    self.menu_machine._service_categories = snapshot_categories
                    self.menu_machine.direct_mode = False
        except Exception as snap_exc:
            logger.warning(f"[IVR] Could not refresh DB dynamic snapshot: {snap_exc}")

    async def _start_dynamic_call_flow(self) -> None:
        """Starts the call with language selection (Jana Seva Ext 8000).

        Direct AI-only mode is intentionally unused for this helpline — callers
        always get language digits first, then the service menu.
        """
        try:
            await self._refresh_dynamic_snapshot()
            self.menu_machine.direct_mode = False
            self.menu_machine.state = IVRState.LANGUAGE_SELECTION
            await self._play_welcome_and_language_menu()
        except asyncio.CancelledError:
            pass
        finally:
            self._pcm_buffer.clear()
            self._barge_in_captured = False
            self._last_voice_ts = time.monotonic()
            self._last_playback_end_ts = self._last_voice_ts

    def _language_menu_prompt(self) -> str:
        """Full language-selection script, always including digit choices + press 0 to repeat."""
        snap_welcome = (
            self.ivr_config_snapshot.welcome_greetings.get(self.selected_language, "")
            or self.ivr_config_snapshot.welcome_greetings.get("en", "")
        ).strip()
        digit_hint = (
            "For English, press one. For Hindi, press two. For Odia, press three. "
            "To hear this menu again, press 0."
        )
        if len(snap_welcome) >= 10 and (
            "press 1" in snap_welcome.lower()
            or "press one" in snap_welcome.lower()
            or "दबा" in snap_welcome
        ):
            prompt = snap_welcome
            low = prompt.lower()
            if "press 0" not in low and "press zero" not in low:
                prompt = f"{prompt.rstrip('. ')}. To hear this menu again, press 0."
            return prompt
        if len(snap_welcome) >= 10:
            return f"{snap_welcome} {digit_hint}"
        return WELCOME_AND_LANGUAGE

    async def _play_welcome_and_language_menu(self) -> None:
        """Plays the dynamic welcome prompt (used in optional menu mode or on repeat)."""
        try:
            await self._refresh_dynamic_snapshot()
            self.menu_machine.state = IVRState.LANGUAGE_SELECTION
            self.menu_machine.retries = 0
            await self._play_prompt(self._language_menu_prompt())
            self._schedule_menu_timeout(MENU_TIMEOUT_SECONDS)
        except asyncio.CancelledError:
            pass

    async def _play_repeat_language_menu(self) -> None:
        """Press 0 on language menu: briefly acknowledge, then fully re-explain options."""
        try:
            from telephony.ivr_prompts import REPEAT_PROMPT

            await self._refresh_dynamic_snapshot()
            lang = self.selected_language or "en"
            intro = REPEAT_PROMPT.get(lang, REPEAT_PROMPT["en"])
            self.menu_machine.state = IVRState.LANGUAGE_SELECTION
            self.menu_machine.retries = 0
            await self._play_prompt(f"{intro} {self._language_menu_prompt()}")
            self._schedule_menu_timeout(MENU_TIMEOUT_SECONDS)
            logger.info("[IVR] 🔁 Language menu re-explained after press-0.")
        except asyncio.CancelledError:
            pass

    async def _play_return_to_language_menu(self) -> None:
        """Press 0 from service menu: go to previous (language) menu and re-explain it."""
        try:
            from telephony.ivr_prompts import RETURN_TO_LANGUAGE_MENU

            await self._refresh_dynamic_snapshot()
            lang = self.selected_language or "en"
            intro = RETURN_TO_LANGUAGE_MENU.get(lang, RETURN_TO_LANGUAGE_MENU["en"])
            self.menu_machine.state = IVRState.LANGUAGE_SELECTION
            self.menu_machine.direct_mode = False
            self.menu_machine.retries = 0
            self.menu_machine.service_key = None
            self.menu_machine.service_info = None
            await self._play_prompt(f"{intro} {self._language_menu_prompt()}")
            self._schedule_menu_timeout(MENU_TIMEOUT_SECONDS)
            logger.info("[IVR] 🔁 Previous language menu re-explained after press-0.")
        except asyncio.CancelledError:
            pass

    async def _play_service_menu(self) -> None:
        """Plays the Jana Seva topic menu in the chosen language."""
        try:
            from services.ivr.jana_seva_topics import (
                build_jana_seva_service_categories,
                jana_seva_service_menus,
            )

            self.menu_machine._service_categories = build_jana_seva_service_categories()
            self.ivr_config_snapshot.service_menus = jana_seva_service_menus()
            snap_prompt = self.ivr_config_snapshot.service_menus.get(self.selected_language, "")
            default_prompt = SERVICE_MENUS.get(self.selected_language, SERVICE_MENUS["en"])
            prompt = snap_prompt if len(snap_prompt.strip()) >= 10 else default_prompt
            await self._play_prompt(prompt)
            if self.menu_machine.state in (IVRState.LANGUAGE_SELECTION, IVRState.SERVICE_SELECTION):
                self._schedule_menu_timeout(MENU_TIMEOUT_SECONDS)
        except asyncio.CancelledError:
            pass

    async def _play_return_to_main_menu(self) -> None:
        """Press 0 from AI: go to previous (service) menu and fully re-explain options."""
        try:
            from telephony.ivr_prompts import RETURN_TO_MENU

            lang = self.selected_language or "en"
            intro = RETURN_TO_MENU.get(lang, RETURN_TO_MENU["en"])
            self.menu_machine.state = IVRState.SERVICE_SELECTION
            self.menu_machine.direct_mode = False
            self.menu_machine.retries = 0
            self.menu_machine.service_key = None
            self.menu_machine.service_info = None
            await self._play_prompt(intro)
            await self._play_service_menu()
            logger.info("[IVR] 🔁 Previous service menu re-explained after press-0.")
        except asyncio.CancelledError:
            pass

    async def _handle_spoken_previous_menu(self, *, force_main: bool = False) -> None:
        """Spoken go-back / main-menu — walk one level up (or jump to service menu).

        AI/FEEDBACK → service menu (with full option list).
        SERVICE_SELECTION → language menu.
        LANGUAGE_SELECTION → no previous menu; say so and re-read language options.
        """
        state = self.menu_machine.state
        # "main menu" from conversation jumps to service menu (not language).
        if force_main and state in (IVRState.AI_CONVERSATION, IVRState.FEEDBACK, IVRState.SERVICE_SELECTION):
            state = IVRState.AI_CONVERSATION
        if state == IVRState.AI_CONVERSATION or state == IVRState.FEEDBACK:
            self._clear_feedback_pending(next_state=IVRState.SERVICE_SELECTION)
            self.selected_service = None
            self.conv_state.service_category = None
            self.conv_state.awaiting_complaint_slots = False
            self.conv_state.active_topic = None
            if not self.menu_machine.direct_mode:
                self.menu_machine.state = IVRState.SERVICE_SELECTION
                self.menu_machine.service_key = None
                self.menu_machine.service_info = None
            await self._play_return_to_main_menu()
        elif state == IVRState.SERVICE_SELECTION:
            self._clear_feedback_pending(next_state=IVRState.LANGUAGE_SELECTION)
            self.selected_service = None
            self.conv_state.service_category = None
            self.conv_state.active_topic = None
            self.menu_machine.state = IVRState.LANGUAGE_SELECTION
            self.menu_machine.retries = 0
            await self._play_return_to_language_menu()
        else:
            # Already at root — no earlier menu to return to.
            from telephony.ivr_prompts import NO_PREVIOUS_MENU

            self._clear_feedback_pending(next_state=IVRState.LANGUAGE_SELECTION)
            lang = self.selected_language or "en"
            intro = NO_PREVIOUS_MENU.get(lang, NO_PREVIOUS_MENU["en"])
            await self._play_prompt(f"{intro} {self._language_menu_prompt()}")
            self.menu_machine.state = IVRState.LANGUAGE_SELECTION
            self.menu_machine.retries = 0
            self._schedule_menu_timeout(MENU_TIMEOUT_SECONDS)

    async def _handle_spoken_change_language(self) -> None:
        """Spoken 'change language' — clear sticky topic and reopen language menu."""
        self._clear_feedback_pending(next_state=IVRState.LANGUAGE_SELECTION)
        self.selected_service = None
        self.conv_state.service_category = None
        self.conv_state.awaiting_complaint_slots = False
        self.conv_state.awaiting_order_id_digits = False
        self.conv_state.active_topic = None
        self._order_dtmf_buffer = ""
        self.menu_machine.service_key = None
        self.menu_machine.service_info = None
        self.menu_machine.state = IVRState.LANGUAGE_SELECTION
        self.menu_machine.retries = 0
        await self._play_return_to_language_menu()

    def _last_assistant_utterance(self) -> Optional[str]:
        """Most recent assistant reply from call history (for spoken repeat)."""
        for msg in reversed(self._history or []):
            role = getattr(msg, "role", None) or (msg.get("role") if isinstance(msg, dict) else None)
            content = getattr(msg, "content", None) or (msg.get("content") if isinstance(msg, dict) else None)
            if role == "assistant" and isinstance(content, str) and content.strip():
                return content.strip()
        return None

    @staticmethod
    def _truncate_for_repeat(text: str, *, max_chars: int = 420) -> str:
        """Keep spoken repeat short — prefer last 1–2 sentences within max_chars."""
        cleaned = " ".join((text or "").split()).strip()
        if not cleaned or len(cleaned) <= max_chars:
            return cleaned
        # Split on sentence boundaries; keep trailing sentences that fit.
        parts = re.split(r"(?<=[.!?।])\s+", cleaned)
        parts = [p.strip() for p in parts if p.strip()]
        if not parts:
            return cleaned[: max_chars - 1].rstrip() + "…"
        chosen: list[str] = []
        total = 0
        for part in reversed(parts):
            extra = len(part) + (1 if chosen else 0)
            if chosen and total + extra > max_chars:
                break
            if not chosen and len(part) > max_chars:
                return part[: max_chars - 1].rstrip() + "…"
            chosen.insert(0, part)
            total += extra
            if len(chosen) >= 2:
                break
        out = " ".join(chosen).strip()
        return out if out else cleaned[: max_chars - 1].rstrip() + "…"

    async def _handle_spoken_repeat(self, *, force_menu: bool = False) -> None:
        """Spoken 'repeat' — re-play current menu or last AI reply (truncated if long)."""
        from telephony.ivr_prompts import REPEAT_PROMPT
        from services.ivr.jana_seva_topics import jana_seva_post_answer_followup

        state = self.menu_machine.state
        lang = self.selected_language or "en"
        intro = REPEAT_PROMPT.get(lang, REPEAT_PROMPT["en"])

        # Explicit "repeat the menu/options" — always re-read the service menu.
        # Clear sticky service/topic so the next ask is a fresh menu choice (not prior PAN/etc.).
        if force_menu:
            if state == IVRState.LANGUAGE_SELECTION:
                await self._play_repeat_language_menu()
                return
            self._clear_feedback_pending(next_state=IVRState.SERVICE_SELECTION)
            self.selected_service = None
            self.conv_state.service_category = None
            self.conv_state.active_topic = None
            self.conv_state.awaiting_complaint_slots = False
            self.menu_machine.state = IVRState.SERVICE_SELECTION
            self.menu_machine.direct_mode = False
            self.menu_machine.retries = 0
            self.menu_machine.service_key = None
            self.menu_machine.service_info = None
            await self._play_prompt(intro)
            await self._play_service_menu()
            return

        if state == IVRState.LANGUAGE_SELECTION:
            await self._play_repeat_language_menu()
            return
        if state == IVRState.SERVICE_SELECTION:
            await self._play_prompt(intro)
            await self._play_service_menu()
            return
        last = self._last_assistant_utterance()
        if last:
            await self._play_prompt(f"{intro} {self._truncate_for_repeat(last)}")
        else:
            await self._play_prompt(f"{intro} {jana_seva_post_answer_followup(lang)}")

    async def _handle_spoken_help_menu(self) -> None:
        """Spoken 'what can you do' — open service menu with a short help intro."""
        from telephony.ivr_prompts import HELP_MENU_INTRO

        lang = self.selected_language or "en"
        intro = HELP_MENU_INTRO.get(lang, HELP_MENU_INTRO["en"])
        self._clear_feedback_pending(next_state=IVRState.SERVICE_SELECTION)
        self.selected_service = None
        self.conv_state.service_category = None
        self.conv_state.awaiting_complaint_slots = False
        self.conv_state.active_topic = None
        self.menu_machine.state = IVRState.SERVICE_SELECTION
        self.menu_machine.direct_mode = False
        self.menu_machine.retries = 0
        self.menu_machine.service_key = None
        self.menu_machine.service_info = None
        await self._play_prompt(intro)
        await self._play_service_menu()

    async def _handle_spoken_cancel(self) -> None:
        """Soft cancel of slot/digit collection — stay on the call."""
        self._clear_feedback_pending(next_state=IVRState.AI_CONVERSATION)
        self.conv_state.awaiting_complaint_slots = False
        self.conv_state.awaiting_order_id_digits = False
        self.conv_state.awaiting_resolution_confirmation = False
        self.conv_state.awaiting_transfer_confirmation = False
        self._order_dtmf_buffer = ""
        cancel_reply = {
            "en": "OK, cancelled. How else can I help?",
            "hi": "ठीक है, रद्द कर दिया। मैं और कैसे मदद कर सकती हूँ?",
            "or": "ଠିକ୍ ଅଛି, ବାତିଲ କରାଗଲା। ମୁଁ ଆଉ କିପରି ସାହାଯ୍ୟ କରିପାରିବି?",
        }
        lang = self.selected_language or "en"
        reply = cancel_reply.get(lang, cancel_reply["en"])
        self._history.append(ChatMessage(role="assistant", content=reply))
        await self._play_prompt(reply)

    async def _play_language_confirm_and_open_ai(self) -> None:
        """After language pick: short confirm, then digit service menu (no long capability blurb)."""
        try:
            from telephony.ivr_prompts import LANGUAGE_CONFIRMATION, LANGUAGE_CAPABILITY_BLURB

            lang = self.selected_language or "en"
            confirm = LANGUAGE_CONFIRMATION.get(lang, LANGUAGE_CONFIRMATION["en"])
            from services.ivr.jana_seva_topics import (
                build_jana_seva_service_categories,
                jana_seva_service_menus,
            )

            # Always offer Jana Seva topic digits after language selection.
            self.menu_machine._service_categories = build_jana_seva_service_categories()
            self.ivr_config_snapshot.service_menus = jana_seva_service_menus()
            snap_prompt = (self.ivr_config_snapshot.service_menus.get(lang) or "").strip()
            has_digit_menu = bool(self.menu_machine._service_categories)
            if has_digit_menu and len(snap_prompt) >= 10:
                # Short confirm + full digit menu only (capability blurb stays in system prompt).
                prompt = f"{confirm} {snap_prompt}"
                await self._play_prompt(prompt)
                self.menu_machine.state = IVRState.SERVICE_SELECTION
                self._schedule_menu_timeout(MENU_TIMEOUT_SECONDS)
            else:
                # No keypad services — short confirm + capability blurb, then open AI.
                blurb = LANGUAGE_CAPABILITY_BLURB.get(lang, LANGUAGE_CAPABILITY_BLURB["en"])
                spoken = f"{confirm} {blurb}"
                await self._play_prompt(spoken)
                self.menu_machine.state = IVRState.AI_CONVERSATION
                self.menu_machine.service_key = self.menu_machine.service_key or "general"
                self.selected_service = self.menu_machine.service_key
                self.conv_state.service_category = self.selected_service
                self._history = [
                    ChatMessage(role="system", content=self._build_dynamic_system_prompt())
                ]
                self._history.append(ChatMessage(role="assistant", content=spoken))
                self._pcm_buffer.clear()
                self._last_voice_ts = time.monotonic()
                logger.info(
                    f"[IVR] 🚀 Language confirmed ({lang}); AI open for support/complaint queries "
                    f"({self._get_helpline_name()})."
                )
        except asyncio.CancelledError:
            pass

    async def _play_service_ack_and_start_ai(self) -> None:
        """
        Acknowledges dynamic topic selection, sets dynamic system prompt & RAG context,
        and transitions call into AI_CONVERSATION.
        """
        self._cancel_menu_timeout()
        snap_service = next(
            (s for s in self.ivr_config_snapshot.services if s.enabled and s.service_key == self.selected_service),
            None,
        )
        if snap_service is not None:
            service_name = snap_service.display_name.get(
                self.selected_language,
                snap_service.display_name.get("en", self.selected_service or "General Assistance"),
            )
        else:
            service_name = (self.selected_service or "General Assistance").replace("_", " ").strip().title()

        self._history = [
            ChatMessage(role="system", content=self._build_dynamic_system_prompt(service_name=service_name))
        ]
        self._language = self.selected_language

        ack_text = get_service_ack_prompt(
            self.selected_language,
            self.selected_service or "general",
            display_name=service_name,
        )
        self._history.append(ChatMessage(role="assistant", content=ack_text))
        try:
            await self._play_prompt(ack_text)
            logger.info(f"[IVR] 🚀 Handoff to AI_CONVERSATION complete ({self._get_helpline_name()}). Listening...")
        except asyncio.CancelledError:
            pass
        finally:
            self._pcm_buffer.clear()
            self._barge_in_captured = False
            self._last_voice_ts = time.monotonic()
            self._last_playback_end_ts = self._last_voice_ts

    async def _play_transfer_notice(self) -> None:
        """Announces call transfer and dispatches Asterisk transfer event to available non-busy extension."""
        await self._initiate_live_transfer(reason="dtmf_keypad_human_transfer")

    async def _initiate_live_transfer(
        self,
        *,
        reason: str,
        summary: str = "",
        announcement: Optional[str] = None,
    ) -> None:
        """
        Speak "please wait / connecting…" first, then emit PBX transfer + hold tune.
        Clears sticky flags and stops waiting-chime so announcement audio is not rejected.
        """
        self._cancel_menu_timeout()
        from telephony.agent_dispatcher import agent_dispatcher

        self.conv_state.awaiting_order_id_digits = False
        self.conv_state.awaiting_complaint_slots = False
        self.conv_state.awaiting_feedback = False
        self.conv_state.awaiting_transfer_confirmation = False
        self.conv_state.awaiting_resolution_confirmation = False
        self.conv_state.explicit_agent_request = True
        self.conv_state.transfer_accepted = True
        if not self.conv_state.transfer_reason:
            self.conv_state.transfer_reason = reason
        self._order_dtmf_buffer = ""

        # Stop waiting tune / any prior playback so transfer TTS owns the media path.
        await self._stop_processing_sound()
        self._stop_playback(reason="live_transfer_announce")
        self._soft_listen_playback = False
        self.conv_state.reply_seq = int(getattr(self.conv_state, "reply_seq", 0) or 0) + 1
        self._active_playback_reply_seq = int(self.conv_state.reply_seq)

        try:
            target_ext = agent_dispatcher.get_available_extension()
        except RuntimeError as no_agent:
            logger.error(f"[IVR] Transfer aborted — no real agent extensions: {no_agent}")
            _no_agent_msg = {
                "en": "I'm sorry, no live agent extension is available right now. Please try again shortly.",
                "hi": "माफ़ कीजिए, इस समय कोई लाइव एजेंट उपलब्ध नहीं है। कृपया थोड़ी देर बाद कोशिश करें।",
                "or": "କ୍ଷମା କରିବେ, ବର୍ତ୍ତମାନ କୌଣସି ଲାଇଭ୍ ଏଜେଣ୍ଟ ଉପଲବ୍ଧ ନାହିଁ। ଦୟାକରି କିଛି ସମୟ ପରେ ଚେଷ୍ଟା କରନ୍ତୁ।",
            }.get(self.selected_language or "en", "I'm sorry, no live agent extension is available right now.")
            await self._play_prompt(_no_agent_msg)
            return
        agent_dispatcher.remember_caller(self.call_uuid or "", self.caller_number or "unknown")
        agent_dispatcher.mark_extension_busy(target_ext, call_uuid=self.call_uuid)

        prompt = announcement or HUMAN_TRANSFER.get(self.selected_language, HUMAN_TRANSFER["en"])
        # Keep state conversational until the please-wait prompt is spoken (media still on AI leg).
        self.menu_machine.state = IVRState.HUMAN_TRANSFER
        try:
            logger.info(
                f"[IVR] 🔀 Speaking transfer feedback then routing → Ext {target_ext} "
                f"(reason={reason}, uuid={self.call_uuid})."
            )
            await self._play_prompt(prompt)
            logger.info(
                f"[IVR] Transfer announcement played for call uuid={self.call_uuid} -> Ext {target_ext}."
            )
        except asyncio.CancelledError:
            logger.info(f"[IVR] Transfer announcement interrupted (uuid={self.call_uuid}).")
        except Exception as ann_err:
            logger.warning(f"[IVR] Transfer announcement failed: {ann_err}")

        payload = agent_dispatcher.build_transfer_payload(
            call_uuid=self.call_uuid,
            target_extension=target_ext,
            reason=reason,
            language=self.selected_language,
            caller_number=self.caller_number,
            summary=summary or f"Caller routed to extension {target_ext} ({reason})",
        )
        self.menu_machine.state = IVRState.ESCALATED
        await self._emit_transfer_event(payload)
        try:
            from telephony.live_call_monitor import live_call_monitor

            live_call_monitor.mark_transferred(
                self.call_uuid or "unknown",
                str(target_ext),
                listen_in=True,
            )
            live_call_monitor.update_sentiment(
                self.call_uuid or "unknown",
                emotion=dict(getattr(self.conv_state, "emotion", None) or {}),
                topic=getattr(self.conv_state, "active_topic", None) or "",
            )
        except Exception:
            pass
        # Keep a light STT listen-in buffer after transfer while media still arrives.
        self._post_transfer_pcm = bytearray()
        self._post_transfer_last_voice_ts = time.monotonic()
        logger.info(
            f"[IVR] 🔀 Live transfer started → Ext {target_ext} "
            f"(reason={reason}, uuid={self.call_uuid}). Supervisor listen-in ON."
        )
        try:
            await self._play_transfer_hold_tune()
        except asyncio.CancelledError:
            pass

    async def _play_invalid_input_and_repeat(self) -> None:
        """Informs caller of invalid selection and replays current menu."""
        prompt = INVALID_INPUT.get(self.selected_language, INVALID_INPUT["en"])
        try:
            await self._play_prompt(prompt)
            if self.menu_machine.state == IVRState.LANGUAGE_SELECTION:
                await self._play_welcome_and_language_menu()
            else:
                await self._play_service_menu()
        except asyncio.CancelledError:
            pass

    async def _play_timeout_and_repeat(self) -> None:
        """Informs caller of timeout and replays current menu."""
        prompt = TIMEOUT_PROMPTS.get(self.selected_language, TIMEOUT_PROMPTS["en"])
        try:
            await self._play_prompt(prompt)
            if self.menu_machine.state == IVRState.LANGUAGE_SELECTION:
                await self._play_welcome_and_language_menu()
            else:
                await self._play_service_menu()
        except asyncio.CancelledError:
            pass

    async def _play_prompt(self, text: str) -> None:
        """
        Synthesizes text prompt into PCM 8kHz and streams to PBX.
        Checks in-memory/disk PCM cache first for instant 0ms playback!
        Managed as a playback task so it can be cleanly cancelled on DTMF barge-in.
        """
        self._playback_task = asyncio.current_task()
        self._is_playing = True
        self._playback_started_ts = time.monotonic()
        self._barge_in_voice_frames = 0
        prompt_reply_seq = int(getattr(self.conv_state, "reply_seq", 0) or 0)
        self._active_playback_reply_seq = prompt_reply_seq
        try:
            pcm_reply = get_cached_prompt_pcm(text)
            min_expected_pcm = max(4000, len(text) * 600)
            if pcm_reply and len(pcm_reply) >= min_expected_pcm:
                logger.info(f"[IVR] ⚡ Instant prompt from cache ({len(pcm_reply)} bytes PCM, 0ms latency)")
            else:
                logger.info(f"[IVR] 🔊 Cache miss, synthesizing prompt ({len(text)} chars): '{text[:60]}...'")
                from providers.text_to_speech.sarvam_tts import SarvamTTSAdapter, is_sarvam_tts_enabled
                tts_bytes = None
                if is_sarvam_tts_enabled():
                    try:
                        if not hasattr(self, "_sarvam_tts_adapter") or self._sarvam_tts_adapter is None:
                            self._sarvam_tts_adapter = SarvamTTSAdapter()
                        _lang_p = getattr(self, "selected_language", None) or getattr(self, "_language", "en") or "en"
                        _st = await self._sarvam_tts_adapter.synthesize(text, language=_lang_p)
                        tts_bytes = _st["wav_bytes"]
                        logger.info(f"[IVR] ⚡ Sarvam prompt TTS ({_st['language']}, {self._sarvam_tts_adapter.speaker}) {_st['latency_ms']}ms")
                    except Exception as _pe:
                        logger.warning(f"[IVR] Sarvam prompt TTS fallback to local: {_pe}")
                        tts_bytes = None
                if tts_bytes is None:
                    tts_bytes = await self._audio_service.synthesize(
                        text=text,
                        model="tts-1",
                        voice="alloy",
                        response_format="wav",
                    )
                pcm_reply = await asyncio.to_thread(_tts_output_to_pcm8k, tts_bytes)
                if pcm_reply:
                    store_cached_prompt_pcm(text, pcm_reply)

            await self._send_pcm_reply(pcm_reply)
        except asyncio.CancelledError:
            logger.info("[IVR] Audio playback cancelled by barge-in or hangup.")
            raise
        except Exception as exc:
            logger.error(f"[IVR] Error during prompt playback: {exc}")
        finally:
            self._is_playing = False
            if self._active_playback_reply_seq == prompt_reply_seq:
                self._active_playback_reply_seq = -1

    # ── Audio Frame Processing (AI_CONVERSATION Only) ─────────────────────────

    async def _on_post_transfer_pcm(self, data: bytes) -> None:
        """Supervisor listen-in: STT caller audio after live-agent transfer (no AI replies)."""
        try:
            from telephony.live_call_monitor import live_call_monitor

            if not live_call_monitor.is_listen_in(self.call_uuid or ""):
                return
        except Exception:
            return
        if not data or len(data) < 4:
            return
        try:
            samples = np.frombuffer(data[: len(data) - (len(data) % 2)], dtype="<i2").astype(np.float32)
            rms = float(np.sqrt(np.mean(samples ** 2))) if len(samples) else 0.0
        except Exception:
            rms = 0.0
        # Rough speech gate (8k PCM)
        if rms >= 280.0:
            self._post_transfer_pcm.extend(data)
            self._post_transfer_last_voice_ts = time.monotonic()
        elif self._post_transfer_pcm and (time.monotonic() - self._post_transfer_last_voice_ts) >= 0.85:
            if self._post_transfer_flush_task is None or self._post_transfer_flush_task.done():
                self._post_transfer_flush_task = asyncio.create_task(self._flush_post_transfer_listen())

    async def _flush_post_transfer_listen(self) -> None:
        if self._post_transfer_busy:
            return
        pcm = bytes(self._post_transfer_pcm)
        self._post_transfer_pcm.clear()
        if len(pcm) < 3200:  # ~0.2s @ 8k
            return
        self._post_transfer_busy = True
        try:
            stt_result = await self._audio_service.transcribe(
                pcm,
                language=self.selected_language or "en",
            )
            text = ""
            if isinstance(stt_result, dict):
                text = str(stt_result.get("text") or "").strip()
            else:
                text = str(getattr(stt_result, "text", "") or "").strip()
            if text and re.search(r"\w", text):
                from telephony.live_call_monitor import live_call_monitor

                live_call_monitor.add_line(
                    self.call_uuid or "unknown",
                    "caller",
                    text,
                    source="post_transfer_stt",
                    language=self.selected_language,
                    phase="post_transfer",
                    emotion=dict(getattr(self.conv_state, "emotion", None) or {}),
                )
                logger.info(
                    f"[IVR] 🎧 Post-transfer listen-in: '{mask_sensitive_text(text)[:120]}' "
                    f"(uuid={self.call_uuid})"
                )
        except Exception as exc:
            logger.debug(f"[IVR] Post-transfer listen STT skipped: {exc}")
        finally:
            self._post_transfer_busy = False

    async def on_pcm_frame(self, data: bytes) -> None:
        """
        Receive one binary WebSocket frame (raw PCM from Asterisk).
        IMPORTANT: Speech is gated to AI_CONVERSATION, FEEDBACK, and SERVICE_SELECTION
        (so callers can say Voter ID / register complaint on the topic menu).
        LANGUAGE_SELECTION stays DTMF-only. After live-agent transfer, supervisor
        listen-in may still capture caller PCM.
        """
        if self.menu_machine.state in (IVRState.HUMAN_TRANSFER, IVRState.ESCALATED):
            try:
                from telephony.live_call_monitor import live_call_monitor

                live_call_monitor.push_pcm(self.call_uuid or "", data)
            except Exception:
                pass
            await self._on_post_transfer_pcm(data)
            return
        if not self._accepts_caller_speech():
            return
        try:
            from telephony.live_call_monitor import live_call_monitor

            live_call_monitor.push_pcm(self.call_uuid or "", data)
        except Exception:
            pass

        # Ignore microphone frames while synthesizing TTS or while an active STT/LLM/TTS turn is running
        # (unless barge-in playback is active OR we just captured a barge-in and are actively listening)
        if (self._is_synthesizing or (self._pipeline_lock.locked() and not self._barge_in_captured)) and not self._is_playing:
            return

        # When bot is actively speaking back to user:
        # Follow-up / keep-listening always allow soft barge-in so "connect me to an agent" is heard.
        # Otherwise require voice_barge_in_enabled (echo-safe default for long AI answers).
        if self._is_playing:
            allow_barge = self.voice_barge_in_enabled or self._soft_listen_playback
            if not allow_barge:
                return

            duck_rms = SOFT_LISTEN_DUCK_RMS if self._soft_listen_playback else BARGE_IN_DUCK_RMS_THRESHOLD
            voice_rms = SOFT_LISTEN_VOICE_RMS if self._soft_listen_playback else BARGE_IN_RMS_THRESHOLD
            if (
                len(data) >= 4
                and (time.monotonic() - self._playback_started_ts) >= BARGE_IN_COOLDOWN_SECONDS
            ):
                samples = np.frombuffer(data[: len(data) - (len(data) % 2)], dtype="<i2").astype(np.float32)
                rms = float(np.sqrt(np.mean(samples ** 2)))
                if rms > duck_rms:
                    self._barge_in_duck_frames += 1
                    self._barge_in_preroll.append(data)
                    if not self._is_ducking:
                        self._is_ducking = True
                        logger.debug(f"[IVR] 🔉 Caller speech onset (RMS={rms:.1f}): ducking/slowing AI voice.")

                    if rms > voice_rms:
                        self._barge_in_voice_frames += 1
                    else:
                        self._barge_in_voice_frames = 0

                    # Ducking alone must NOT cancel TTS — outside noise was aborting
                    # replies into dead silence when STT then found no speech.
                    voice_needed = max(
                        BARGE_IN_MIN_CONSECUTIVE_FRAMES,
                        3 if self._soft_listen_playback else BARGE_IN_MIN_CONSECUTIVE_FRAMES,
                    )
                    commit_barge = self._barge_in_voice_frames >= voice_needed
                    if not BARGE_IN_REQUIRE_VOICE_FRAMES:
                        soft_trigger_frames = max(
                            4 if self._soft_listen_playback else 6,
                            BARGE_IN_MIN_CONSECUTIVE_FRAMES * 2,
                        )
                        commit_barge = commit_barge or (
                            self._barge_in_duck_frames >= soft_trigger_frames
                        )
                    if commit_barge:
                        logger.info(
                            f"[IVR] ⚡ Voice Barge-in detected (RMS={rms:.1f}"
                            f"{', soft_listen' if self._soft_listen_playback else ''}): "
                            f"interrupting playback & listening!"
                        )
                        barge_frames = list(self._barge_in_preroll)
                        self._stop_playback(reason="voice_barge_in")
                        self._soft_listen_playback = False
                        self._barge_in_captured = True
                        self._pcm_buffer.clear()
                        for frame in self._preroll_buffer:
                            self._pcm_buffer.extend(frame)
                        self._preroll_buffer.clear()
                        for frame in barge_frames:
                            self._pcm_buffer.extend(frame)
                        self._last_voice_ts = time.monotonic()
                    else:
                        self._barge_in_voice_frames = 0
                        self._barge_in_duck_frames = 0
                        self._is_ducking = False
                        self._barge_in_preroll.clear()
            return

        silent = is_silence(data)

        if not silent:
            # If starting a new utterance, prepend pre-roll frames to preserve leading consonants (/p/, /t/, /k/, /s/)
            if len(self._pcm_buffer) == 0 and self._preroll_buffer:
                for frame in self._preroll_buffer:
                    self._pcm_buffer.extend(frame)
                self._preroll_buffer.clear()

            self._pcm_buffer.extend(data)
            self._last_voice_ts = time.monotonic()

            # Cancel any pending silence-triggered flush
            if self._silence_task and not self._silence_task.done():
                self._silence_task.cancel()

            # Hard cap — spawn flush without blocking the WebSocket receive loop
            if len(self._pcm_buffer) >= MAX_SPEECH_BYTES:
                self._spawn_flush_utterance()
        else:
            # Maintain rolling 80ms pre-roll buffer when caller is paused/idle
            if len(self._pcm_buffer) == 0:
                self._preroll_buffer.append(data)

            # Keep the line open during long pauses (never hangs up)
            await self._maybe_send_keep_listening_prompt()

            # Schedule a flush after adaptive quiet gap (1.20s for conversation, 0.80s for short replies)
            if (
                len(self._pcm_buffer) >= self._min_speech_bytes()
                and (self._silence_task is None or self._silence_task.done())
            ):
                self._silence_task = asyncio.create_task(
                    self._delayed_flush(self._silence_gap_seconds())
                )

    async def on_transcript(self, event: dict[str, Any]) -> None:
        """
        Handle external transcript from Asterisk PBX.
        If local PCM buffer has speech, local Whisper STT takes precedence.
        If local PCM buffer is empty or short, use PBX transcript directly
        so caller query is never dropped!
        """
        if not self._accepts_caller_speech():
            return

        # If PBX transcripts are configured to be ignored, drop immediately to protect local Whisper STT
        if self.ignore_pbx_transcript:
            logger.debug(f"[IVR] 🔕 Ignoring PBX transcript event (PBX_IGNORE_TRANSCRIPT=True): {event.get('text')}")
            return

        text = (event.get("text") or event.get("transcript") or "").strip()
        if not text or not re.search(r'\w', text):
            logger.debug(f"[IVR] Ignoring empty or noise/punctuation PBX transcript: '{text}'")
            return

        # For non-English calls (Hindi, Odia), Asterisk PBX transcripts are English-only and must be ignored
        if self.selected_language in ("hi", "or"):
            logger.info(f"[IVR] 🛑 Discarding external English PBX transcript for {self.selected_language} session: '{text}' (relying on local Whisper)")
            return

        # Filter out stray stopwords/filler noise from PBX (e.g. 'the', 'a', 'a ago', 'we're not not')
        clean_words = [
            w for w in re.findall(r"\b[a-zA-Z]+\b", text.lower())
            if w not in {"the", "a", "an", "and", "or", "to", "of", "in", "it", "is", "by", "he", "we", "not", "i", "you", "ago"}
        ]
        if not clean_words or (len(clean_words) == 1 and len(clean_words[0]) < 3):
            logger.info(f"[IVR] 🛑 Filtering out stray PBX stopword/noise transcript: '{text}'")
            return

        # If local PCM buffer has speech accumulated, preserve caller's audio for local Whisper STT
        if len(self._pcm_buffer) > 0:
            logger.info(f"[IVR] 🎙️ Preserving local PCM speech ({len(self._pcm_buffer)} bytes) over PBX transcript '{text}'")
            self._latest_pbx_transcript = text
            return

        if self._is_playing:
            logger.info("[IVR] ⚡ Barge-in by PBX transcript while playing: interrupting audio!")
            self._stop_playback(reason="transcript_barge_in")

        # Clear PCM buffer and cancel silence timer since PBX already gave us the full transcript
        self._pcm_buffer.clear()
        self._preroll_buffer.clear()
        if self._silence_task and not self._silence_task.done():
            self._silence_task.cancel()

        logger.info(f"[IVR] 🎙️ Processing PBX transcript directly: '{text}'")
        async with self._pipeline_lock:
            await self._run_ai_and_reply(text)

    # ── Conversational AI Pipeline ───────────────────────────────────────────

    async def _delayed_flush(self, delay: float) -> None:
        await asyncio.sleep(delay)
        # Detach timer handle before running STT/AI/TTS so subsequent speech cannot cancel this turn
        self._silence_task = None
        self._spawn_flush_utterance()

    async def _process_dtmf_order_digits(self, digits4: str) -> None:
        """Serialized handler for 4-digit DTMF Order ID entry to prevent concurrent STT/TTS collisions."""
        async with self._pipeline_lock:
            await self._run_ai_and_reply(digits4)

    def _spawn_flush_utterance(self) -> Optional[asyncio.Task]:
        """Snapshot accumulated speech synchronously and schedule serialized STT -> AI -> TTS task."""
        if len(self._pcm_buffer) < self._min_speech_bytes():
            was_barge = self._barge_in_captured
            self._pcm_buffer.clear()
            self._barge_in_captured = False
            if was_barge:
                self._flush_task = asyncio.create_task(
                    self._recover_after_false_barge("short_buffer")
                )
                return self._flush_task
            return None

        pcm_snapshot = bytes(self._pcm_buffer)
        captured_at = time.monotonic()
        from_barge_in = self._barge_in_captured
        self._pcm_buffer.clear()
        self._preroll_buffer.clear()
        self._barge_in_captured = False
        self._flush_task = asyncio.create_task(
            self._run_flush_with_lock(pcm_snapshot, captured_at=captured_at, from_barge_in=from_barge_in)
        )
        return self._flush_task

    async def _run_flush_with_lock(
        self,
        pcm_snapshot: bytes,
        *,
        captured_at: float = 0.0,
        from_barge_in: bool = False,
    ) -> None:
        async with self._pipeline_lock:
            if not from_barge_in and captured_at > 0 and captured_at < self._last_playback_end_ts:
                logger.info("[IVR] 🔇 Discarding stale pre-playback audio snapshot queued behind active turn.")
                return
            await self._run_stt_ai_tts(pcm_snapshot, from_barge_in=from_barge_in)

    async def _recover_after_false_barge(self, reason: str) -> None:
        """Outside noise can cancel TTS; never leave the line dead — reassure and keep listening."""
        if self.menu_machine.state != IVRState.AI_CONVERSATION:
            return
        if self._is_playing or self._is_synthesizing:
            return
        lang = self.selected_language or self._language or "en"
        prompt = KEEP_LISTENING_PROMPTS.get(lang, KEEP_LISTENING_PROMPTS["en"])
        self._last_keep_listening_prompt_ts = time.monotonic()
        self._last_voice_ts = time.monotonic()
        logger.info(
            f"[IVR] 🎧 False barge-in recovery ({reason}; uuid={self.call_uuid}): "
            "playing keep-listening instead of silence."
        )
        self._soft_listen_playback = True
        try:
            await self._play_prompt(prompt)
        finally:
            self._soft_listen_playback = False

    async def _flush_utterance(self) -> None:
        """Run STT → AI → TTS for whatever is in the buffer."""
        if len(self._pcm_buffer) < self._min_speech_bytes():
            was_barge = self._barge_in_captured
            self._pcm_buffer.clear()
            self._barge_in_captured = False
            if was_barge:
                await self._recover_after_false_barge("short_buffer")
            return

        pcm_snapshot = bytes(self._pcm_buffer)
        captured_at = time.monotonic()
        from_barge_in = self._barge_in_captured
        self._pcm_buffer.clear()
        self._preroll_buffer.clear()
        self._barge_in_captured = False
        await self._run_flush_with_lock(pcm_snapshot, captured_at=captured_at, from_barge_in=from_barge_in)

    async def _run_stt_ai_tts(self, pcm: bytes, *, from_barge_in: bool = False) -> None:
        # 1. Audio Intelligence (Milestone 1): analyze & enhance while preserving original PCM
        self._turn_seq = getattr(self, "_turn_seq", 0) + 1
        _turn_tracker = TurnLatencyTracker(
            call_id=str(getattr(self, "call_uuid", "") or ""),
            turn_id=f"{getattr(self, 'call_uuid', '')}:{self._turn_seq}",
            language=str(getattr(self, "selected_language", "en") or "en"),
        )
        self._turn_latency = _turn_tracker
        _turn_tracker.mark("vad_utterance_complete")
        quality = await self.audio_pipeline.analyze(pcm)
        self.last_audio_quality = quality
        logger.info(
            f"[IVR] 🎧 Audio Quality: label={quality.quality_label} score={quality.audio_quality_score:.2f} "
            f"snr={quality.snr_db:.1f}dB rms={quality.rms:.1f} vad={quality.vad_probability:.2f} "
            f"speech={quality.speech_duration_ms:.0f}ms clip={quality.clipping_pct:.2f}%"
        )

        # Reject weak or sub-syllabic non-speech noise bursts before running Whisper
        expecting_short_reply = bool(
            self.menu_machine.state == IVRState.FEEDBACK
            or self.conv_state.awaiting_feedback
            or self.conv_state.awaiting_resolution_confirmation
            or self.conv_state.awaiting_order_id_digits
        )
        rms_floor = 60.0 if expecting_short_reply else 90.0
        min_speech_ms = 80.0 if expecting_short_reply else 220.0
        if (not quality.is_speech_present and quality.rms < rms_floor) or (
            quality.speech_duration_ms < min_speech_ms and quality.rms < 250.0
        ):
            logger.info("[IVR] 🔇 Audio Intelligence rejected non-speech noise burst; skipping STT.")
            if from_barge_in:
                await self._recover_after_false_barge("noise_reject")
            return

        # Spoken path on topic menu → open AI before STT/pipeline.
        self._promote_service_menu_to_ai_if_needed()

        # Start soothing wait tune ASAP (covers Whisper + AI latency; stopped before spoken reply)
        self._start_processing_sound()
        try:
            enhanced_result = await self.audio_pipeline.enhance(pcm, quality=quality)
            if getattr(self, "_turn_latency", None):
                self._turn_latency.mark("audio_enhancement_complete")
            self.last_enhanced_audio = enhanced_result
            stt_pcm = enhanced_result.segmented_pcm or enhanced_result.enhanced_pcm or pcm

            # 2. STT — wrap PCM as minimal WAV so AudioService can read it
            self._last_stt_result = None
            self._last_turn_pcm = stt_pcm
            wav_bytes = _raw_pcm_to_wav(stt_pcm, sample_rate=PBX_SAMPLE_RATE)
            try:
                stt_lang = None if os.getenv("IVR_AUTO_LANG_SWITCH", "false").lower() in ("1", "true", "yes") else self._language
                from providers.speech_to_text.sarvam_stt import SarvamSTTAdapter, is_sarvam_stt_enabled
                stt_result = None
                if is_sarvam_stt_enabled():
                    try:
                        if not hasattr(self, "_sarvam_stt_adapter") or self._sarvam_stt_adapter is None:
                            self._sarvam_stt_adapter = SarvamSTTAdapter()
                        stt_result = await self._sarvam_stt_adapter.transcribe_wav_bytes(
                            wav_bytes,
                            language=stt_lang or self._language or "hi",
                            filename="call_audio.wav",
                        )
                        logger.info(
                            f"[IVR] ⚡ Sarvam STT ({stt_result.get('language')}) "
                            f"{stt_result.get('latency_ms')}ms: '{stt_result.get('text')}'"
                        )
                    except Exception as _s_exc:
                        logger.warning(f"[IVR] Sarvam STT failed, falling back to local: {_s_exc}")
                        stt_result = None
                if stt_result is None and stt_lang in ("hi", "or"):
                    from providers.speech_to_text.indic_conformer_onnx import IndicConformerONNXSpeechToTextAdapter
                    if not hasattr(self, "_indic_stt_adapter") or self._indic_stt_adapter is None:
                        self._indic_stt_adapter = IndicConformerONNXSpeechToTextAdapter()
                    stt_result = await self._indic_stt_adapter.transcribe(
                        audio_bytes=wav_bytes,
                        filename="call_audio.wav",
                        language=stt_lang,
                    )
                elif stt_result is None:
                    stt_result = await self._audio_service.transcribe(
                        audio_bytes=wav_bytes,
                        filename="call_audio.wav",
                        language=stt_lang,
                    )
                self._last_stt_result = stt_result if isinstance(stt_result, dict) else {"text": str(stt_result or "")}
                if getattr(self, "_turn_latency", None):
                    self._turn_latency.mark("whisper_stt_complete")
                user_text = (self._last_stt_result.get("text") or "").strip()
                detected_lang = str(self._last_stt_result.get("language") or "").lower()
                # If Whisper auto-detected Urdu/Arabic script for spoken Hindi, re-transcribe forced to Hindi (Devanagari)
                if detected_lang == "ur" or any("\u0600" <= ch <= "\u06ff" for ch in user_text):
                    hi_res = await self._audio_service.transcribe(
                        audio_bytes=wav_bytes,
                        filename="call_audio.wav",
                        language="hi",
                    )
                    self._last_stt_result = hi_res if isinstance(hi_res, dict) else {"text": str(hi_res or "")}
                    user_text = (self._last_stt_result.get("text") or "").strip()
                    detected_lang = "hi"
                elif detected_lang and detected_lang not in ("en", "hi", "or"):
                    # Guard against Whisper hallucinating unrelated languages (e.g. Polish) on noisy audio
                    fb_res = await self._audio_service.transcribe(
                        audio_bytes=wav_bytes,
                        filename="call_audio.wav",
                        language=self.selected_language,
                    )
                    self._last_stt_result = fb_res if isinstance(fb_res, dict) else {"text": str(fb_res or "")}
                    user_text = (self._last_stt_result.get("text") or "").strip()
                    detected_lang = self.selected_language
                if detected_lang in ("en", "hi", "or") and detected_lang != self.selected_language:
                    logger.info(f"[IVR] 🌐 Auto-switched call language: '{self.selected_language}' -> '{detected_lang}'")
                    self.selected_language = detected_lang
                    self._language = detected_lang
                    self.conv_state.language = detected_lang
            except Exception as exc:
                logger.error(f"[IVR] STT error: {exc}")
                if from_barge_in:
                    await self._recover_after_false_barge("stt_error")
                return

            # Text-based language detect (Hinglish / Devanagari / Odia) even when Whisper says "en"
            if user_text:
                try:
                    from services.conversation.multilang_ivr import detect_ivr_language

                    text_lang = detect_ivr_language(user_text, fallback=self.selected_language)
                    if text_lang in ("hi", "or") and text_lang != self.selected_language:
                        logger.info(
                            f"[IVR] 🌐 Text-lang switch: '{self.selected_language}' -> '{text_lang}' "
                            f"(hinglish/script cues)"
                        )
                        self.selected_language = text_lang
                        self._language = text_lang
                        self.conv_state.language = text_lang
                except Exception:
                    pass

            # Topic-aware OpenRouter phonetic STT correction (only when direct curated lookup misses)
            if user_text and not expecting_short_reply:
                try:
                    from services.conversation.multilang_ivr import curated_i18n_for_query
                    from services.conversation.stt_topic_corrector import (
                        correct_transcript_with_topic,
                        is_stt_topic_corrector_enabled,
                    )
                    _lang_c = (self.selected_language or self._language or "hi").lower().split("-")[0]
                    if is_stt_topic_corrector_enabled() and curated_i18n_for_query(user_text, language=_lang_c) is None:
                        _active_t = getattr(getattr(self, "conv_state", None), "active_topic", None)
                        _prev_bot = ""
                        for _m in reversed(getattr(self, "_conversation_history", []) or []):
                            if isinstance(_m, dict) and _m.get("role") == "assistant":
                                _prev_bot = str(_m.get("content") or "")
                                break
                        _fixed_text = await correct_transcript_with_topic(
                            user_text,
                            language=_lang_c,
                            active_topic=_active_t,
                            last_bot_reply=_prev_bot,
                        )
                        if _fixed_text and _fixed_text != user_text:
                            user_text = _fixed_text
                except Exception as _cexc:
                    logger.debug(f"[IVR] STT topic corrector skipped: {_cexc}")

            if user_text and not expecting_short_reply:
                norm_utt = re.sub(r"[^a-z0-9\s]", "", user_text.lower()).strip()
                if norm_utt in {"hmm", "hm", "mm", "mhm", "uh", "um", "ah", "oh", "huh", "er"}:
                    logger.info(f"[IVR] 🔇 Ignoring non-lexical filler utterance '{user_text}'.")
                    if from_barge_in:
                        await self._recover_after_false_barge("filler")
                    return
                # Do NOT drop short "bye"/"goodbye" — those must auto-end the call.
                if (
                    norm_utt in {"thank you", "thanks", "thanks for watching", "thank you very much", "you", "okay"}
                    and (quality.speech_duration_ms < 600.0 or quality.rms < 160.0)
                ):
                    logger.info(
                        f"[IVR] 🔇 Ignoring low-energy/short Whisper hallucination '{user_text}' "
                        f"(speech={quality.speech_duration_ms:.0f}ms, rms={quality.rms:.1f})."
                    )
                    if from_barge_in:
                        await self._recover_after_false_barge("hallucination")
                    return

            if not user_text or not re.search(r'\w', user_text):
                if (
                    not self.ignore_pbx_transcript
                    and self.selected_language not in ("hi", "or")
                    and self._latest_pbx_transcript
                    and re.search(r'\w', self._latest_pbx_transcript)
                ):
                    user_text = self._latest_pbx_transcript
                    self._latest_pbx_transcript = ""
                    self._last_stt_result = {"text": user_text, "language": self._language}
                    logger.info(f"[IVR] 🎙️ Local STT returned empty/noise; fell back to PBX transcript: '{user_text}'")
                elif quality.is_speech_present and quality.speech_duration_ms >= 350:
                    clarify_prompts = {
                        "hi": "माफ़ कीजिए, आपकी आवाज़ साफ़ समझ नहीं आई। कृपया दोबारा बोलें।",
                        "or": "କ୍ଷମା କରିବେ, ଆପଣଙ୍କ କଥା ସ୍ପଷ୍ଟ ଭାବରେ ଶୁଣାଗଲା ନାହିଁ। ଦୟାକରି ପୁଣି କୁହନ୍ତୁ।",
                        "en": "Sorry, I could not hear that clearly. Could you please repeat?",
                    }
                    clarify_reply = clarify_prompts.get(
                        self.selected_language or self._language,
                        clarify_prompts["en"],
                    )
                    logger.info(
                        f"[IVR] STT returned empty despite speech ({quality.speech_duration_ms:.0f}ms); "
                        f"prompting caller to repeat ({self.selected_language or self._language})."
                    )
                    await self._finalize_and_speak(user_text="", reply_text=clarify_reply)
                    return
                else:
                    logger.debug(f"[IVR] STT returned noise/silence ('{user_text}'), skipping turn.")
                    if from_barge_in:
                        await self._recover_after_false_barge("empty_stt")
                    return

            logger.info(
                f"[IVR] 🎙️ Caller Voice Transcribed (Whisper lang={self._language}): "
                f"'{mask_sensitive_text(user_text)}'"
            )

            # Spoken language selection over audio during LANGUAGE_SELECTION
            if self.menu_machine.state == IVRState.LANGUAGE_SELECTION:
                _lang_t = (user_text or "").strip().lower()
                _lang_digit = None
                if any(k in _lang_t for k in ("english", "angrezi", "अंग्रेजी", "अंग्रेज़ी", "ଇଂରାଜୀ", "one", "1")):
                    _lang_digit = "1"
                elif any(k in _lang_t for k in ("hindi", "हिंदी", "हिन्दी", "ହିନ୍ଦୀ", "two", "2")):
                    _lang_digit = "2"
                elif any(k in _lang_t for k in ("odia", "oriya", "ओड़िया", "ओडिया", "उड़िया", "ଓଡ଼ିଆ", "ଓଡିଆ", "three", "3")):
                    _lang_digit = "3"
                if _lang_digit:
                    logger.info(f"[IVR] 🗣️ Spoken language selection '{user_text}' -> DTMF '{_lang_digit}'")
                    await self.on_dtmf(_lang_digit)
                    return

            # Normalize STT mangling early (Aadhaswara→Aadhaar, manual list→menu list)
            # so junk-gate + spoken-nav see the corrected phrase.
            try:
                from services.knowledge.slm_mini_ivr_model import _normalize_stt_entities

                norm_user_text = _normalize_stt_entities(user_text) or user_text
            except Exception:
                norm_user_text = user_text
            # Junk / non-informative Whisper: clarify instead of wrong-service answers.
            # Never block global IVR nav (go back / repeat menu / help / bye) here —
            # those are handled inside _run_ai_and_reply_inner.
            try:
                from telephony.voice_learning import is_non_informative_transcript
                from telephony.intent_router import detect_intent as _pre_nav

                _pre = _pre_nav(norm_user_text, self.selected_language or "en")
                _is_global_nav = bool(
                    _pre.is_global_command
                    and _pre.intent
                    in {
                        "main_menu",
                        "go_back",
                        "change_language",
                        "repeat",
                        "repeat_menu",
                        "help_menu",
                        "cancel",
                        "goodbye",
                        "human_agent",
                    }
                )
                if (
                    is_non_informative_transcript(norm_user_text)
                    and not expecting_short_reply
                    and not _is_global_nav
                    and not is_hard_farewell(norm_user_text.lower())
                    and not any(p in norm_user_text.lower() for p in ("previous menu", "main menu", "man menu", "go back", "back to menu"))
                ):
                    _out_of_scope = any(
                        w in norm_user_text.lower()
                        for w in ("मौसम", "बारिश", "क्रिकेट", "गाना", "जोक", "ପାଗ", "weather", "cricket", "movie", "joke")
                    )
                    if _out_of_scope:
                        clarify = {
                            "hi": "माफ़ कीजिए, मैं मौसम या बाहरी जानकारी नहीं दे सकती — मैं सिर्फ़ सरकारी योजनाओं और सर्टिफ़िकेट में मदद कर सकती हूँ। कोई योजना पूछना चाहेंगे?",
                            "or": "କ୍ଷମା କରିବେ, ମୁଁ ପାଗ ବା ବାହ୍ୟ ସୂଚନା ଦେଇପାରିବି ନାହିଁ — ମୁଁ କେବଳ ସରକାରୀ ଯୋଜନା ଓ ସାର୍ଟିଫିକେଟ୍ ବିଷୟରେ ସାହାଯ୍ୟ କରିପାରିବି।",
                            "en": "I'm sorry, I can only help with government schemes and certificates — not weather or general topics. Would you like to ask about a scheme?",
                        }.get(self.selected_language or self._language or "en")
                    else:
                        clarify = {
                            "hi": "माफ़ कीजिए, मैं साफ़ सुन नहीं पाई। कृपया थोड़ा धीरे दोबारा बोलिए।",
                            "or": "କ୍ଷମା କରିବେ, ମୁଁ ସ୍ପଷ୍ଟ ଶୁଣିପାରିଲି ନାହିଁ। ଦୟାକରି ପୁଣିଥରେ କୁହନ୍ତୁ।",
                            "en": "Sorry, I didn't catch that clearly. Could you please say it once more?",
                        }.get(self.selected_language or self._language or "en")
                    logger.info(
                        f"[IVR] 🔇 Non-informative transcript '{mask_sensitive_text(norm_user_text)}' "
                        f"— prompting clarify (uuid={self.call_uuid})."
                    )
                    # Log caller line even on junk path so Live Call Desk shows both sides.
                    try:
                        from telephony.live_call_monitor import live_call_monitor

                        live_call_monitor.add_line(
                            self.call_uuid or "unknown",
                            "caller",
                            norm_user_text,
                            language=self.selected_language,
                            topic=getattr(self.conv_state, "active_topic", None) or "",
                        )
                    except Exception:
                        pass
                    await self._finalize_and_speak(user_text=norm_user_text, reply_text=clarify)
                    return
            except Exception as _junk_exc:
                logger.debug(f"[IVR] Junk-STT gate skipped: {_junk_exc}")
            await self._run_ai_and_reply(norm_user_text)
        finally:
            await self._stop_processing_sound()
            _status = "complete" if "first_pcm_frame_sent" in _turn_tracker.marks_ns else "interrupted"
            _turn_tracker.finalize(status=_status)
            if getattr(self, "_turn_latency", None) is _turn_tracker:
                self._turn_latency = None

    async def _run_ai_and_reply(self, user_text: str) -> None:
        """
        Conversational Phone Agent Core:
        1. Fast Telephony Protocols: handles pure greetings, closing farewells, hearing checks,
           and agent transfers instantly (<1ms).
        2. Dynamic Conversational Brain (Gemma 2B): conducts warm, empathetic, multi-turn
           conversation with full dialogue history and injected RAG banking knowledge.
        3. Resilient Fallback: if remote GPU/gateway is unavailable, falls back gracefully to
           the local IVR mini-model so the caller never experiences silence.
        """
        # PBX transcript / digit paths can arrive while still on the topic menu.
        self._promote_service_menu_to_ai_if_needed()
        clean_user = (user_text or "").strip()
        if not clean_user or not re.search(r'\w', clean_user):
            # Only prompt when caller actually spoke; pure silence stays quiet (keep-listening handles idle)
            quality = getattr(self, "last_audio_quality", None)
            spoke = bool(getattr(quality, "is_speech_present", False)) and float(
                getattr(quality, "speech_duration_ms", 0) or 0
            ) >= 250
            if spoke:
                clarify = {
                    "hi": "माफ़ कीजिए, आपकी आवाज़ साफ़ समझ नहीं आई। कृपया दोबारा बोलें।",
                    "or": "କ୍ଷମା କରିବେ, ଆପଣଙ୍କ କଥା ସ୍ପଷ୍ଟ ଭାବରେ ଶୁଣାଗଲା ନାହିଁ। ଦୟାକରି ପୁଣି କୁହନ୍ତୁ।",
                    "en": "Sorry, I could not hear that clearly. Could you please repeat?",
                }.get(self.selected_language or self._language or "en")
                logger.info(f"[IVR] Empty transcript after speech — prompting repeat (uuid={self.call_uuid}).")
                await self._finalize_and_speak(user_text="", reply_text=clarify)
            else:
                logger.debug(f"[IVR] Ignoring empty/noise transcript: '{clean_user}'")
            return

        started_here = not (self._processing_task and not self._processing_task.done())
        if started_here:
            self._start_processing_sound()
        try:
            await self._run_ai_and_reply_inner(clean_user)
        finally:
            if started_here:
                await self._stop_processing_sound()

    async def _run_ai_and_reply_inner(self, clean_user: str) -> None:

        lower_user = clean_user.lower()
        self._history.append(ChatMessage(role="user", content=clean_user))
        try:
            from telephony.live_call_monitor import live_call_monitor

            live_call_monitor.add_line(
                self.call_uuid or "unknown",
                "caller",
                clean_user,
                language=self.selected_language,
                topic=getattr(self.conv_state, "active_topic", None) or "",
            )
        except Exception:
            pass

        # ── 0. Hybrid Voice Intelligence Pipeline (Milestones 2–5) ────────────
        stt_input = self._last_stt_result or {"text": clean_user, "language": self.selected_language}
        if not stt_input.get("text"):
            stt_input = dict(stt_input, text=clean_user)
        self._last_stt_result = None
        turn_pcm = self._last_turn_pcm
        self._last_turn_pcm = b""

        self.conv_state.language = self.selected_language
        self.conv_state.service_category = self.selected_service
        if self.call_uuid and self.conv_state.call_uuid in ("unknown", "", None):
            self.conv_state.call_uuid = self.call_uuid

        # Dialogue lifecycle bookkeeping before intent planning / generation.
        from services.conversation.dialogue_state import (
            PROCESSING_QUERY,
            detect_topics,
        )

        self.conv_state.turn_id = int(getattr(self.conv_state, "turn_id", 0) or 0) + 1
        self.conv_state.dialogue_state = PROCESSING_QUERY
        self.conv_state.last_user_query = clean_user

        # Instant agent handoff — before VoiceIntel / RAG so "connect me to an agent" is never delayed or dropped.
        if is_explicit_agent_request(clean_user.lower()):
            from providers.chat.ivr_mini_model import AUTONOMOUS_KNOWLEDGE as _AK

            announcement = _AK["human_agent"].get(
                self.selected_language, _AK["human_agent"]["en"]
            )
            logger.info(
                f"[IVR] 🔀 Instant agent request (pre-pipeline): '{mask_sensitive_text(clean_user)}'"
            )
            await self._initiate_live_transfer(
                reason="caller_requested_agent",
                summary=f"Explicit agent request: {clean_user[:80]}",
                announcement=announcement,
            )
            return

        # Spoken global nav — previous menu / change language / repeat / soft cancel.
        try:
            from telephony.intent_router import detect_intent as _detect_nav_intent

            _nav = _detect_nav_intent(clean_user, self.selected_language or "en")
            if _nav.is_global_command and _nav.intent in (
                "main_menu",
                "go_back",
                "change_language",
                "repeat",
                "repeat_menu",
                "help_menu",
                "cancel",
            ):
                logger.info(
                    f"[IVR] 🔁 Spoken nav ({_nav.intent}): "
                    f"'{mask_sensitive_text(clean_user)}'"
                )
                if _nav.intent == "main_menu":
                    await self._handle_spoken_previous_menu(force_main=True)
                elif _nav.intent == "go_back":
                    await self._handle_spoken_previous_menu(force_main=False)
                elif _nav.intent == "change_language":
                    await self._handle_spoken_change_language()
                elif _nav.intent == "repeat_menu":
                    await self._handle_spoken_repeat(force_menu=True)
                elif _nav.intent == "help_menu":
                    await self._handle_spoken_help_menu()
                elif _nav.intent == "repeat":
                    await self._handle_spoken_repeat(force_menu=False)
                else:
                    await self._handle_spoken_cancel()
                return
        except Exception as _nav_exc:
            logger.warning(f"[IVR] spoken nav detect failed (non-fatal): {_nav_exc}")

        # Skip rating early (before RAG) when the satisfaction survey is open.
        if (
            self.menu_machine.state == IVRState.FEEDBACK or self.conv_state.awaiting_feedback
        ) and is_skip_rating(clean_user.lower()):
            final_bye_early = {
                "en": "Okay, you can drop the call now. Have a wonderful day!",
                "hi": "ठीक है, अब आप कॉल काट सकते हैं। आपका दिन शुभ हो!",
                "or": "ଠିକ୍ ଅଛି, ଆପଣ ଏବେ କଲ୍ କାଟିପାରିବେ। ଆପଣଙ୍କ ଦିନ ଶୁଭ ହେଉ!",
            }
            self._clear_feedback_pending(next_state=IVRState.AI_CONVERSATION)
            reply_text = final_bye_early.get(self.selected_language, final_bye_early["en"])
            logger.info(
                f"[IVR] 📞 Skip rating (pre-pipeline): '{mask_sensitive_text(clean_user)}'"
            )
            await self._finalize_and_speak(clean_user, reply_text)
            return

        _topics = detect_topics(clean_user)
        for _topic in _topics:
            self.conv_state.compound_topics.setdefault(_topic, "pending")
        if len(_topics) == 1:
            self.conv_state.active_topic = _topics[0]
        elif _topics and not self.conv_state.active_topic:
            self.conv_state.active_topic = _topics[0]

        pkg, plan = await self.intel_pipeline.process_and_plan(
            stt_result=stt_input,
            state=self.conv_state,
            audio=turn_pcm,
            audio_quality=self.last_audio_quality,
            acoustic_features=(
                self.last_enhanced_audio.acoustic_features
                if self.last_enhanced_audio is not None
                else None
            ),
        )
        try:
            from telephony.live_call_monitor import live_call_monitor

            live_call_monitor.update_sentiment(
                self.call_uuid or "unknown",
                emotion=dict(getattr(self.conv_state, "emotion", None) or {}),
                topic=getattr(self.conv_state, "active_topic", None) or "",
            )
        except Exception:
            pass
        from services.conversation.dialogue_state import dialogue_context_from_state

        intel_ctx = dict(plan.intelligence_context or {})
        if getattr(self, "_turn_latency", None):
            self._turn_latency.mark("conversation_intelligence_complete")
        intel_ctx.update(dialogue_context_from_state(self.conv_state))
        plan.intelligence_context = intel_ctx
        self._last_turn_intel_ctx = intel_ctx
        effective_user = pkg.transcript.normalized_text or clean_user
        lower_user = effective_user.lower()

        from providers.chat.ivr_mini_model import (
            AUTONOMOUS_KNOWLEDGE,
            extract_order_last4_digits,
            ivr_mini_brain,
        )

        # Check if conversation is actively engaged in complaint flow (problem description or ticket lookup).
        # Do NOT keep the flow sticky after a complaint was already registered/resolved — otherwise
        # history phrases like "ticket number" block bye/hangup for the rest of the call.
        _complaint_resolved = (
            self.conv_state.resolution_status == "resolved"
            or bool(self.conv_state.feedback_received)
            or self.conv_state.explicit_rating is not None
        )
        is_in_complaint_flow = (not _complaint_resolved) and (
            ivr_mini_brain._was_asked_for_complaint_description(self._history)
            or ivr_mini_brain._was_asked_for_complaint_id(self._history)
            or ivr_mini_brain._is_complaint_register_intent(lower_user)
            or ivr_mini_brain._is_complaint_status_intent(lower_user)
            or getattr(self.conv_state, "awaiting_complaint_slots", False)
        )
        if is_in_complaint_flow:
            self.conv_state.awaiting_complaint_slots = True
            self.conv_state.failed_attempts = 0
        elif _complaint_resolved:
            self.conv_state.awaiting_complaint_slots = False

        # ── 1. Fast Telephony Protocol Signals (instant response) ─────────────
        final_bye = {
            "en": "Okay, you can drop the call now. Have a wonderful day!",
            "hi": "ठीक है, अब आप कॉल काट सकते हैं। आपका दिन शुभ हो!",
            "or": "ଠିକ୍ ଅଛି, ଆପଣ ଏବେ କଲ୍ କାଟିପାରିବେ। ଆପଣଙ୍କ ଦିନ ଶୁଭ ହେଉ!",
        }

        already_in_feedback = (
            self.menu_machine.state == IVRState.FEEDBACK or self.conv_state.awaiting_feedback
        )

        # A0-skip. During rating: "skip" / "no rating" → farewell + hang up (no score).
        if already_in_feedback and is_skip_rating(lower_user):
            self.conv_state.awaiting_order_id_digits = False
            self.conv_state.awaiting_complaint_slots = False
            self.conv_state.awaiting_resolution_confirmation = False
            self.conv_state.awaiting_transfer_confirmation = False
            self._order_dtmf_buffer = ""
            self._clear_feedback_pending(next_state=IVRState.AI_CONVERSATION)
            reply_text = final_bye.get(self.selected_language, final_bye["en"])
            logger.info(
                f"[IVR] 📞 Skip rating — auto-drop after speak: "
                f"'{mask_sensitive_text(clean_user)}' -> '{reply_text}'"
            )
            return await self._finalize_and_speak(effective_user, reply_text)

        # A0. Explicit bye / hang-up / "nothing else" → feedback first (if not yet rated), else farewell.
        if is_hard_farewell(lower_user):
            self.conv_state.awaiting_order_id_digits = False
            self.conv_state.awaiting_complaint_slots = False
            self.conv_state.awaiting_resolution_confirmation = False
            self.conv_state.awaiting_transfer_confirmation = False
            self._order_dtmf_buffer = ""
            has_rating = (
                self.conv_state.feedback_received or self.conv_state.explicit_rating is not None
            )
            if already_in_feedback or has_rating:
                # Second bye while awaiting rating, or rating already collected → farewell + hang up.
                self.conv_state.awaiting_feedback = False
                if self.menu_machine.state == IVRState.FEEDBACK:
                    self.menu_machine.state = IVRState.AI_CONVERSATION
                reply_text = final_bye.get(self.selected_language, final_bye["en"])
                logger.info(
                    f"[IVR] 📞 Hard farewell — auto-drop after speak: "
                    f"'{mask_sensitive_text(clean_user)}' -> '{reply_text}'"
                )
            else:
                from telephony.ivr_prompts import SATISFACTION_PROMPT

                reply_text = SATISFACTION_PROMPT.get(
                    self.selected_language, SATISFACTION_PROMPT["en"]
                )
                self.conv_state.awaiting_feedback = True
                self.menu_machine.state = IVRState.FEEDBACK
                logger.info(
                    f"[IVR] 📞 Hard farewell — collect rating before hangup: "
                    f"'{mask_sensitive_text(clean_user)}' -> '{reply_text}'"
                )
            return await self._finalize_and_speak(effective_user, reply_text)

        # A0b. Explicit live-agent request — before closing/complaint soft paths.
        if is_explicit_agent_request(lower_user):
            announcement = AUTONOMOUS_KNOWLEDGE["human_agent"].get(
                self.selected_language, AUTONOMOUS_KNOWLEDGE["human_agent"]["en"]
            )
            logger.info(
                f"[IVR] 🔀 Hard agent request — transfer now: '{mask_sensitive_text(clean_user)}'"
            )
            await self._initiate_live_transfer(
                reason="caller_requested_agent",
                summary=f"Explicit agent request: {clean_user[:80]}",
                announcement=announcement,
            )
            return

        # A. Appreciation / Closing turn
        # Must execute only if caller is NOT in the middle of active complaint data collection
        if ivr_mini_brain._is_closing_intent(lower_user) and not is_in_complaint_flow:
            self.conv_state.awaiting_order_id_digits = False
            self.conv_state.awaiting_complaint_slots = False
            self._order_dtmf_buffer = ""

            is_final_no_query = any(
                kw in lower_user
                for kw in (
                    "no", "nothing", "nope", "nah", "don't have", "dont have",
                    "no query", "no more", "नहीं", "कुछ नहीं", "ନାହିଁ", "କିଛି ନାହିଁ",
                )
            )
            if is_final_no_query:
                from telephony.ivr_prompts import SATISFACTION_PROMPT

                already_in_feedback = (
                    self.menu_machine.state == IVRState.FEEDBACK or self.conv_state.awaiting_feedback
                )
                has_rating = (
                    self.conv_state.feedback_received
                    or self.conv_state.explicit_rating is not None
                )
                if already_in_feedback or has_rating:
                    self.conv_state.awaiting_feedback = False
                    if self.menu_machine.state == IVRState.FEEDBACK:
                        self.menu_machine.state = IVRState.AI_CONVERSATION
                    reply_text = final_bye.get(self.selected_language, final_bye["en"])
                else:
                    reply_text = SATISFACTION_PROMPT.get(
                        self.selected_language, SATISFACTION_PROMPT["en"]
                    )
                    self.conv_state.awaiting_feedback = True
                    self.menu_machine.state = IVRState.FEEDBACK
            else:
                ask_other = {
                    "en": "You're welcome! Can I help you with any other queries?",
                    "hi": "आपका स्वागत है! क्या मैं आपकी किसी अन्य जानकारी में सहायता कर सकती हूँ?",
                    "or": "ଆପଣଙ୍କୁ ସ୍ୱାଗତ! ମୁଁ ଆପଣଙ୍କୁ ଅନ୍ୟ କୌଣସି ପ୍ରଶ୍ନରେ ସାହାଯ୍ୟ କରିପାରିବି କି?",
                }
                reply_text = ask_other.get(self.selected_language, ask_other["en"])
            logger.info(f"[IVR] 📞 Closing/follow-up turn: '{mask_sensitive_text(clean_user)}' -> '{reply_text}'")
            return await self._finalize_and_speak(effective_user, reply_text)

        # If decision manager offered transfer but caller is actively engaged in registering or checking a complaint:
        if (plan.action in (Action.OFFER_TRANSFER, Action.TRANSFER) or plan.trigger_transfer_event) and (is_in_complaint_flow or pkg.conversation.intent.intent == "unrelated_general") and not self.conv_state.explicit_agent_request:
            logger.info(f"[IVR] 🛡️ Suppressing unwanted transfer offer during active complaint registration/inquiry flow.")
            plan.action = Action.CONTINUE
            plan.use_llm = True
            plan.text = None
            plan.trigger_transfer_event = None

        if plan.trigger_transfer_event:
            # Prefer shared handoff (PBX event first). Keep plan payload fields when present.
            await self._initiate_live_transfer(
                reason=str(plan.trigger_transfer_event.get("reason") or "decision_transfer"),
                summary=str(plan.trigger_transfer_event.get("summary") or "Decision-engine transfer"),
                announcement=plan.text
                or AUTONOMOUS_KNOWLEDGE["human_agent"].get(
                    self.selected_language, AUTONOMOUS_KNOWLEDGE["human_agent"]["en"]
                ),
            )
            return

        if not plan.use_llm and plan.text:
            if plan.action == Action.FEEDBACK:
                if self.conv_state.feedback_received or self.conv_state.explicit_rating is not None:
                    self.conv_state.awaiting_feedback = False
                    self.menu_machine.state = IVRState.AI_CONVERSATION
                elif self.conv_state.awaiting_feedback:
                    self.menu_machine.state = IVRState.FEEDBACK
            await self._finalize_and_speak(effective_user, plan.text)
            return

        # B. Voice clarity / Hearing check
        if any(w in lower_user for w in ["hear me", "loud and clear", "awaaz", "awaz", "sound", "आवाज़", "slow down", "dheere", "धीरे", "ଶୁଣା"]):
            reply_text = AUTONOMOUS_KNOWLEDGE["voice_clarification"].get(self.selected_language, AUTONOMOUS_KNOWLEDGE["voice_clarification"]["en"])
            logger.info(f"[IVR] 🔊 Voice clarity check: '{mask_sensitive_text(clean_user)}' -> '{reply_text}'")
            return await self._finalize_and_speak(effective_user, reply_text)

        # C. Representative / Live Human Agent Transfer (Explicit Request or High Frustration)
        fused_emo = str(self.conv_state.emotion.get("fused") or "").lower()
        frustration_keywords = (
            "fed up", "useless", "waste of time", "ridiculous", "frustrated", "stop repeating",
            "terrible", "horrible", "screw", "angry", "hate this", "damn", "worst", "pathetic",
            "not helping", "annoying", "irritating", "has been pending", "pending for",
            "still haven't received", "still not received", "for two months", "for months",
            "sick of", "no one helps", "nobody helps", "disappointed", "unacceptable",
            "nothing is working", "you don't understand", "running around", "so stressed",
            "bahut pareshan", "thak gaya", "koi sun nahi raha", "bakwas", "dimag kharab",
            "बकवास", "बेकार", "परेशान हो गया", "परेशान", "दिमाग खराब", "पागल बना रहे हो", "गुस्सा", "फालतू",
            "टाइम खराब", "मज़ाक बना रखा है", "चुप करो",
            "थक गया", "थक गई", "तंग आ गया", "कोई मदद नहीं", "कोई नहीं सुनता", "बहुत दिक्कत", "चक्कर काट", "समझ नहीं रही",
            "पिछले दो महीने से", "दो महीने से", "अभी तक नहीं मिल", "अभी तक नहीं आया", "कब से कोशिश",
            "ବେକାର", "ବକବାସ", "ରାଗ ଲାଗୁଛି", "ସମୟ ନଷ୍ଟ", "କିଛି ବୁଝୁନ", "ଅସୁବିଧା ହେଉଛି", "କଣ ମଜାକ କରୁଛ",
            "ବହୁତ ହଇରାଣ", "କେହି ଶୁଣୁନାହାନ୍ତି", "ଥକି ଗଲି", "କିଛି କାମ କରୁନି",
        )
        is_explicit_agent = is_explicit_agent_request(lower_user)
        # Soft confirmations after we offered transfer on a fallback/abstention turn
        _yes_tokens = {
            "yes", "yeah", "yep", "ok", "okay", "sure", "please", "haan", "ha", "ji",
            "हाँ", "हां", "जी", "ठीक है", "ହଁ", "ହଁ ଆଜ୍ଞା", "ଠିକ୍ ଅଛି",
            "transfer", "agent", "9", "nine",
        }
        _clean_yes_words = re.sub(r"[^\w\s]", " ", lower_user).split()
        _has_no = any(w in ("no", "nope", "nahi", "nahin", "ना", "नहीं", "ନା", "ନାହିଁ") for w in _clean_yes_words)
        _last_ai_text = ""
        for _m in reversed(list(getattr(self.conv_state, "history", []) or [])):
            if str(getattr(_m, "role", "") or (_m.get("role") if isinstance(_m, dict) else "")) == "assistant":
                _last_ai_text = str(getattr(_m, "content", "") or (_m.get("content") if isinstance(_m, dict) else "")).lower()
                break
        _implicit_offer = any(
            tok in _last_ai_text
            for tok in ("say yes", "press 9", "transfer you to an agent", "हाँ बोलिए", "9 दबा", "एजेंट से जोड़", "ଏଜେଣ୍ଟ")
        )
        accepted_transfer_offer = bool(
            getattr(self.conv_state, "transfer_accepted", False)
            or (
                (getattr(self.conv_state, "awaiting_transfer_confirmation", False) or _implicit_offer)
                and not _has_no
                and (
                    lower_user.strip() in _yes_tokens
                    or any(w in _yes_tokens for w in _clean_yes_words)
                    or any(t in lower_user for t in ("transfer", "agent", "press 9", "representative"))
                )
            )
        )
        if accepted_transfer_offer:
            self.conv_state.transfer_accepted = True
            self.conv_state.awaiting_transfer_confirmation = False
            self.conv_state.explicit_agent_request = True
            if not self.conv_state.transfer_reason:
                self.conv_state.transfer_reason = "caller_accepted_transfer_offer"

        has_explicit_frust_kw = any(kw in lower_user for kw in frustration_keywords)
        is_appreciation_turn = str(getattr(self.conv_state, "intent", "") or "").lower() == "appreciation"
        _emo_trend = str(getattr(self.conv_state, "emotion_trend", "") or "").lower()
        is_high_frustration = (
            not (is_appreciation_turn and not has_explicit_frust_kw)
            and (
                fused_emo in ("frustration", "anger", "angry", "frustrated", "distressed")
                or (fused_emo in ("concerned", "worried", "confused") and (_emo_trend == "worsening" or self.conv_state.failed_attempts >= 1))
                or has_explicit_frust_kw
                or (not is_in_complaint_flow and self.conv_state.failed_attempts >= 2 and fused_emo != "neutral")
            )
        )

        if is_explicit_agent or accepted_transfer_offer:
            if fused_emo in ("frustration", "anger", "angry", "frustrated", "distressed") or self.conv_state.transfer_reason == "sentiment_high_frustration":
                announcement = {
                    "en": "I am sorry for the inconvenience. I am connecting you to an available representative right now. Please hold the line.",
                    "hi": "असुविधा के लिए मुझे खेद है। मैं आपको तुरंत उपलब्ध प्रतिनिधि से जोड़ रही हूँ। कृपया लाइन पर बने रहें।",
                    "or": "ଅସୁବିଧା ପାଇଁ ମୁଁ ଦୁଃଖିତ। ମୁଁ ଆପଣଙ୍କୁ ତୁରନ୍ତ ଉପଲବ୍ଧ ପ୍ରତିନିଧିଙ୍କ ସହିତ ସଂଯୋଗ କରୁଛି। ଦୟାକରି ଲାଇନରେ ରୁହନ୍ତୁ।",
                }.get(self.selected_language, "I am sorry for the inconvenience. I am connecting you to an available representative right now. Please hold the line.")
            else:
                announcement = AUTONOMOUS_KNOWLEDGE["human_agent"].get(
                    self.selected_language, AUTONOMOUS_KNOWLEDGE["human_agent"]["en"]
                )
            await self._initiate_live_transfer(
                reason="caller_requested_agent" if is_explicit_agent else "caller_accepted_transfer_offer",
                summary=f"Voice handoff (caller_requested_agent, emotion={fused_emo})",
                announcement=announcement,
            )
            return

        if is_high_frustration and not getattr(self.conv_state, "awaiting_transfer_confirmation", False):
            self.conv_state.awaiting_transfer_confirmation = True
            self.conv_state.transfer_reason = "sentiment_high_frustration"
            offer_prompt = {
                "en": "I hear you — I'm sorry this has been frustrating. Would you like me to connect you to one of our agents? Just say yes or press 9.",
                "hi": "मैं आपकी परेशानी समझ रही हूँ। चाहें तो मैं अभी आपको हमारे एजेंट से जोड़ देती हूँ — बस हाँ बोलिए या 9 दबा दीजिए।",
                "or": "ମୁଁ ଆପଣଙ୍କ ଅସୁବିଧା ବୁଝିପାରୁଛି। ଚାହିଁଲେ ମୁଁ ଏବେ ଆପଣଙ୍କୁ ଆମ ଏଜେଣ୍ଟଙ୍କ ସହ ଯୋଡ଼ିଦେବି — ହଁ କୁହନ୍ତୁ କିମ୍ବା 9 ଦବାନ୍ତୁ।",
            }.get(
                self.selected_language,
                "I hear you — I'm sorry this has been frustrating. Would you like me to connect you to one of our agents? Just say yes or press 9.",
            )
            logger.info(
                f"[IVR] 🤝 Offering agent transfer due to voice/text frustration (emotion={fused_emo}): '{offer_prompt}'"
            )
            return await self._finalize_and_speak(effective_user, offer_prompt)

        # D. Opening greeting on very first turn
        user_turn_count = len([m for m in self._history if m.role == "user"])
        if ivr_mini_brain._is_greeting_intent(lower_user) and user_turn_count <= 1:
            reply_text = AUTONOMOUS_KNOWLEDGE["greeting"].get(self.selected_language, AUTONOMOUS_KNOWLEDGE["greeting"]["en"])
            logger.info(f"[IVR] 👋 Opening greeting turn: '{mask_sensitive_text(clean_user)}' -> '{reply_text}'")
            return await self._finalize_and_speak(effective_user, reply_text)

        # E. Order ID Status Verification (ask last 4 digits -> reply complete status)
        non_order_intents = {
            "video_kyc", "upi_refund", "upi_payment_failed", "card_block", "card_pin",
            "account_balance", "loans_emi", "human_agent", "fraud_escalation", "unrelated_general",
            "complaint", "complaint_status", "api_action",
        }
        inferred_order_check = ivr_mini_brain._infer_intent_with_history(lower_user, self._history)
        if pkg.conversation.intent.intent in non_order_intents:
            self.conv_state.awaiting_order_id_digits = False
            self._order_dtmf_buffer = ""

        matched_order_reply = ""
        matched_order_digits4: Optional[str] = None

        from tools.registry import tool_registry as _tool_registry

        remote_tools_active = any(
            src == "remote_django" for src in _tool_registry.list_tools_with_sources().values()
        )
        ivr_tools_enabled = os.getenv("IVR_ENABLE_TOOLS", "true").lower() in ("1", "true", "yes")
        all_tool_schemas = _tool_registry.get_all_tool_schemas()
        session_tools = (
            _select_ivr_session_tools(
                all_tool_schemas=all_tool_schemas,
                user_text=effective_user,
                history=self._history,
                service_category=self.selected_service,
                remote_tools_active=remote_tools_active,
            )
            if (ivr_tools_enabled and all_tool_schemas)
            else None
        )

        is_complaint_turn = (
            self.selected_service == "complaint"
            or pkg.conversation.intent.intent == "complaint"
            or any(k in lower_user for k in ("complaint", "complain", "ticket", "शिकायत", "ଅଭିଯୋଗ"))
        )

        if (
            not remote_tools_active
            and not is_complaint_turn
            and (
                self.conv_state.awaiting_order_id_digits
                or self.conv_state.intent == "order_status"
                or inferred_order_check == "order_status"
            )
        ):
            digits4 = extract_order_last4_digits(
                effective_user,
                allow_bare_digits=(self.conv_state.awaiting_order_id_digits or self.conv_state.intent == "order_status"),
            )
            if digits4:
                self.conv_state.awaiting_order_id_digits = False
                self._order_dtmf_buffer = ""
                self.conv_state.order_id_last4 = digits4
                matched_order_digits4 = digits4
                matched_order_reply = ivr_mini_brain.lookup_order_status(digits4, lang=self.selected_language)
                logger.info(f"[IVR] 📦 Resolved Order ID ending '{digits4}' -> providing complete status.")
            else:
                self.conv_state.awaiting_order_id_digits = True
                self._order_dtmf_buffer = ""
                ask_digits_reply = AUTONOMOUS_KNOWLEDGE["order_status_ask_digits"].get(
                    self.selected_language,
                    AUTONOMOUS_KNOWLEDGE["order_status_ask_digits"]["en"],
                )
                active_emotion = str(self.conv_state.emotion.get("fused") or "neutral").lower()
                ask_digits_reply = ivr_mini_brain.apply_sentiment_tone(
                    ask_digits_reply,
                    active_emotion,
                    lang=self.selected_language,
                    previous_attempts=self.conv_state.failed_attempts,
                )
                logger.info(f"[IVR] 📦 Prompting caller for last 4 digits of Order ID ({self.selected_language}).")
                return await self._finalize_and_speak(effective_user, ask_digits_reply)

        # ── 2. RAG-First Conversational AI (Hybrid Retrieval + Gemma + Validator) ───
        ivr_tenant = self.tenant_id or os.getenv("IVR_TENANT_ID", "879e9bda-8049-4824-9aa0-fc5e9f0012d9")
        snap_service = next(
            (s for s in (self.ivr_config_snapshot.services or []) if s.enabled and s.service_key == self.selected_service),
            None,
        )
        service_name = (
            snap_service.display_name.get("en", self.selected_service)
            if snap_service is not None
            else self._get_helpline_name()
        )
        active_emotion = str(self.conv_state.emotion.get("fused") or "neutral").lower()

        enable_gemma = os.getenv("ENABLE_GEMMA_OPEN_DOMAIN", "true").lower() in ("1", "true", "yes")
        if enable_gemma:
            from platform_core.config.settings import settings as _ivr_settings

            ivr_model_alias = _resolve_ivr_tool_model_alias(
                preferred_alias=GEMMA_MODEL_ALIAS,
                has_tools=bool(session_tools),
                settings_alias=_ivr_settings.GEMMA_MODEL_ALIAS,
            )

            ivr_context = TenantContext(
                tenant_id=ivr_tenant,
                tenant_name=service_name or "IVR Voice Tenant",
                api_key_id="ivr_session",
                scopes={"*"},
            )
            from telephony.turn_metrics import TurnMetrics

            self._current_turn_metrics = TurnMetrics(call_uuid=self.call_uuid or "unknown")
            self._current_turn_metrics.mark("stt_final")
            self._current_turn_metrics.mark("rag_start")
            if getattr(self, "_turn_latency", None):
                self._turn_latency.mark("response_generation_start")
            gen_res = await self.response_generator.generate_response(
                user_message=effective_user,
                conversation_history=self._history,
                tenant_id=ivr_tenant,
                language=self.selected_language,
                orchestrator=self._orchestrator,
                model_alias=ivr_model_alias,
                service_category=self.selected_service,
                service_name=service_name,
                intelligence_context=intel_ctx,
                tool_output=matched_order_reply,
                required_token=matched_order_digits4,
                active_emotion=active_emotion,
                previous_attempts=self.conv_state.failed_attempts,
                timeout_seconds=(
                    float(os.getenv("IVR_TOOL_TURN_TIMEOUT_SECONDS", str(getattr(_ivr_settings, "IVR_TOOL_TURN_TIMEOUT_SECONDS", 95.0))))
                    if session_tools
                    else 3.5
                ),
                session_factory=async_session,
                context=ivr_context if session_tools else None,
                tools=session_tools,
                authorized_customer_id=getattr(self, "authorized_customer_id", None),
                call_uuid=self.call_uuid,
                caller_number=self.caller_number,
                tools_require_remote=remote_tools_active,
            )
            if getattr(self, "_turn_latency", None):
                self._turn_latency.mark("response_generation_complete")
                self._turn_latency.set_metadata(
                    response_path=str(getattr(gen_res, "source", "") or ""),
                    normalization_attempted=bool(getattr(gen_res, "normalization_attempted", False)),
                    normalization_skipped_reason=str(getattr(gen_res, "normalization_skipped_reason", "") or ""),
                    normalization_latency_ms=float(getattr(gen_res, "normalization_latency_ms", 0.0) or 0.0),
                )
            reply_text = gen_res.text
            # Hard handoff from generator — actually transfer (don't only speak "Connecting…")
            if gen_res.source == "human_agent":
                await self._initiate_live_transfer(
                    reason="generator_human_agent",
                    summary="Generator requested live agent handoff",
                    announcement=reply_text
                    or AUTONOMOUS_KNOWLEDGE["human_agent"].get(
                        self.selected_language, AUTONOMOUS_KNOWLEDGE["human_agent"]["en"]
                    ),
                )
                return
            # Skip second Ollama polish when reply is already curated / conversationalized / web-phrased
            _skip_polish = {
                "slm_curated_guide",
                "slm_mini_ivr_meta",
                "ollama_conversational",
                "web_ollama",
                "abstention",
                "evidence_abstention",
                "fallback",
                "human_agent",
            }
            if (
                gen_res.source in ("instant_rag_collab", "instant_mini_brain", "compound")
                and reply_text
                and gen_res.source not in _skip_polish
            ):
                from services.conversation.response_generator import conversationalize_with_ollama

                reply_text = await conversationalize_with_ollama(
                    effective_user, reply_text, language=self.selected_language
                )
            # Fallback / abstention: arm transfer confirmation so "yes" / press 9 transfers
            if (
                getattr(gen_res, "offer_transfer", False)
                or getattr(gen_res, "abstained", False)
                or gen_res.source in ("abstention", "fallback", "evidence_abstention", "capability_fallback", "fallback_mini_brain")
            ):
                self.conv_state.transfer_offered = True
                self.conv_state.awaiting_transfer_confirmation = True
                if not self.conv_state.transfer_reason:
                    self.conv_state.transfer_reason = "fallback_offered_agent"
                logger.info(
                    f"[IVR] ☎️ Transfer offer armed after {gen_res.source} "
                    f"(abstained={getattr(gen_res, 'abstained', False)}) uuid={self.call_uuid}"
                )
            # Task 21321 — keep original STT + pending clarification on call state.
            if getattr(gen_res, "original_transcript", None):
                self.conv_state.original_transcript = gen_res.original_transcript
            if getattr(gen_res, "pending_clarification", None):
                self.conv_state.pending_clarification = gen_res.pending_clarification
                from services.conversation.dialogue_state import AWAITING_CLARIFICATION

                self.conv_state.dialogue_state = AWAITING_CLARIFICATION
            else:
                # Generator advanced without re-arming a clarification.
                if gen_res.source not in ("stt_clarification_repeat", "stt_service_clarification"):
                    self.conv_state.pending_clarification = None
                if getattr(gen_res, "detected_topics", None):
                    for t in gen_res.detected_topics or []:
                        self.conv_state.compound_topics.setdefault(t, "pending")
                        if not self.conv_state.active_topic:
                            self.conv_state.active_topic = t
            if self._current_turn_metrics is not None:
                self._current_turn_metrics.mark("rag_end")
                self._current_turn_metrics.mark("first_sentence_ready")
            self._last_retrieval_tier = gen_res.retrieval_eval.tier.value
            if gen_res.resolved_customer_id and not getattr(self, "authorized_customer_id", None):
                self.authorized_customer_id = gen_res.resolved_customer_id
        else:
            retrieved = await self.response_generator.retrieval_service.search(
                query=effective_user,
                tenant_id=ivr_tenant,
                top_k=4,
                preferred_category=self.selected_service,
                session_factory=async_session,
            )
            self._last_retrieval_tier = retrieved.evaluation.tier.value
            if matched_order_reply:
                reply_text = ivr_mini_brain.apply_sentiment_tone(
                    matched_order_reply,
                    active_emotion,
                    lang=self.selected_language,
                    previous_attempts=self.conv_state.failed_attempts,
                )
            else:
                if self.selected_service and "complaint" in self.selected_service.lower():
                    await ivr_mini_brain.sync_live_crm_cache()
                reply_text = ivr_mini_brain.synthesize(
                    user_query=effective_user,
                    messages=self._history,
                    rag_context="\n\n".join(retrieved.chunk_texts),
                    language=self.selected_language,
                    service_category=self.selected_service,
                    intelligence_context=intel_ctx,
                    caller_phone=self.caller_number,
                    call_uuid=self.call_uuid,
                )

        if reply_text:
            if any(m in reply_text for m in ("successfully registered under ticket number", "सफलतापूर्वक टिकट नंबर", "ସଫଳତାର ସହ ଟିକେଟ୍ ନମ୍ବର")):
                self.conv_state.resolution_status = "resolved"
                self.conv_state.customer_confirmed = True
                self.conv_state.awaiting_feedback = True
                self.conv_state.awaiting_complaint_slots = False
                logger.info(f"[IVR] 🎫 Complaint registered successfully on call. Setting awaiting_feedback=True (uuid={self.call_uuid}).")
            elif any(m in reply_text for m in ("valuable feedback", "बहुमूल्य प्रतिक्रिया", "ମୂଲ୍ୟବାନ ମତାମତ", "feedback and rating")):
                self.conv_state.awaiting_feedback = False
                self.conv_state.feedback_received = True
                logger.info(f"[IVR] ⭐ Customer feedback collected. Finalizing turn (uuid={self.call_uuid}).")
            else:
                _rl = (reply_text or "").lower()
                _status_delivered = any(
                    m in _rl
                    for m in (
                        "status of complaint",
                        "current ticket status",
                        "ticket status is",
                        "no active complaint found",
                        "की स्थिति",
                        "ର ସ୍ଥିତି",
                    )
                )
                _still_asking_id = any(
                    m in _rl
                    for m in (
                        "complaint ticket number",
                        "registered phone number",
                        "शिकायत टिकट",
                        "ଅଭିଯୋଗ ଟିକେଟ୍",
                        "describe the issue",
                        "describe the problem",
                    )
                )
                if _status_delivered and not _still_asking_id:
                    self.conv_state.awaiting_complaint_slots = False
                    logger.info(
                        f"[IVR] 📋 Complaint status delivered — cleared awaiting_complaint_slots "
                        f"(uuid={self.call_uuid})."
                    )

        # Live Tier 2 streaming TTS hook (feature-flagged OFF by default).
        # Bypasses direct KB, SLM, clarification, and abstention responses.
        _gen_src = str(getattr(gen_res, "source", "") or "") if "gen_res" in locals() and gen_res is not None else ""
        if (
            os.getenv("ENABLE_STREAMING_TTS_PIPELINE", "false").lower() in ("1", "true", "yes")
            and _gen_src in ("ollama_conversational", "openrouter", "llm")
            and reply_text
        ):
            async def _reply_token_stream():
                from types import SimpleNamespace as _SNS
                for _tok in re.findall(r"\S+\s*", reply_text):
                    yield _SNS(choices=[_SNS(delta=_SNS(content=_tok))])

            async def _synth_sentence(sent: str) -> bytes:
                return await self._audio_service.synthesize(
                    text=sent,
                    voice="hi-IN-SwaraNeural" if self.selected_language == "hi" else "en-IN-NeerjaNeural",
                )

            _stream_metrics = await self._try_streaming_llm_to_tts(_reply_token_stream(), _synth_sentence)
            if _stream_metrics is not None and _stream_metrics.sentence_count >= 1:
                self._history.append({"role": "user", "content": effective_user})
                self._history.append({"role": "assistant", "content": reply_text})
                return

        await self._finalize_and_speak(effective_user, reply_text)

    async def _emit_transfer_event(self, payload: dict[str, Any]) -> None:
        """Emit a structured JSON transfer control event to Asterisk safely."""
        try:
            await self._ws.send_text(json.dumps(payload))
            logger.info(
                f"[IVR] 🔀 Emitted transfer event to PBX (uuid={payload.get('uuid')}, "
                f"reason={payload.get('reason')})."
            )
        except Exception as exc:
            logger.warning(f"[IVR] Failed to emit Asterisk transfer event (non-fatal): {exc}")

    async def _try_streaming_llm_to_tts(
        self,
        token_stream: Any,
        synthesize_fn: Any,
    ) -> Optional[Any]:
        """Feature-flagged sentence-level LLM->TTS->AudioSocket streaming (`ENABLE_STREAMING_TTS_PIPELINE=false`)."""
        if os.getenv("ENABLE_STREAMING_TTS_PIPELINE", "false").lower() not in ("1", "true", "yes"):
            return None
        from orchestration.streaming_tts_pipeline import run_streaming_llm_to_tts

        ev = asyncio.Event()
        self._stream_cancel_event = ev
        self._stream_pipeline_task = asyncio.current_task()
        try:
            metrics = await run_streaming_llm_to_tts(
                token_stream=token_stream,
                synthesize_fn=synthesize_fn,
                play_fn=lambda pcm: self._stream_pcm_frames(pcm, verbose_logs=False),
                cancel_event=ev,
            )
            logger.info(
                "[IVR] ⚡ StreamTTS uuid=%s sents=%d fallback_allowed=%s ttft=%sms first_sent=%sms tts1=%sms play1=%sms total=%sms cancelled=%s",
                self.call_uuid,
                metrics.sentence_count,
                metrics.sentence_count == 0,
                metrics.llm_first_token_ms,
                metrics.first_sentence_ms,
                metrics.tts_first_audio_ms,
                metrics.first_playback_ms,
                metrics.total_ms,
                metrics.cancelled,
            )
            return metrics
        except asyncio.CancelledError:
            logger.info("[IVR] ⚡ StreamTTS cancelled immediately (uuid=%s)", self.call_uuid)
            return None
        except Exception as exc:
            logger.warning("[IVR] StreamTTS fallback to non-streaming path: %s", exc)
            return None
        finally:
            if getattr(self, "_stream_cancel_event", None) is ev:
                self._stream_cancel_event = None
            if getattr(self, "_stream_pipeline_task", None) is asyncio.current_task():
                self._stream_pipeline_task = None

    async def _finalize_and_speak(self, user_text: str, reply_text: str) -> None:
        """Sanitizes text, updates history, triggers learning, and streams PCM audio."""
        reply_text = (reply_text or "").strip()
        # Strict Language Guard: If session is Hindi, force Devanagari Hindi text
        if self.selected_language == "hi" and not any('\u0900' <= ch <= '\u097f' for ch in reply_text):
            logger.warning(f"[IVR] Enforcing Hindi language on reply text: '{reply_text}'")
            reply_text = ivr_mini_brain.synthesize(
                user_query=user_text,
                messages=self._history,
                language="hi",
                service_category=self.selected_service,
                caller_phone=self.caller_number,
                call_uuid=self.call_uuid,
            )

        if not reply_text or "mock response" in reply_text.lower():
            # Prefer honest no-knowledge + transfer when we had a real question; else ask to repeat
            had_query = bool((user_text or "").strip()) and bool(re.search(r"\w", user_text or ""))
            if had_query:
                try:
                    from services.knowledge.answer_grounding import fallback_no_knowledge

                    reply_text = fallback_no_knowledge(language=self.selected_language or "en")
                    self.conv_state.transfer_offered = True
                    self.conv_state.awaiting_transfer_confirmation = True
                except Exception:
                    had_query = False
            if not had_query or not reply_text:
                if self.selected_language == "hi":
                    reply_text = "माफ़ कीजिए, आपकी आवाज़ साफ़ नहीं आई। कृपया अपनी बात दोबारा कहें।"
                elif self.selected_language == "or":
                    reply_text = "କ୍ଷମା କରିବେ, ଆପଣଙ୍କ କଥା ସ୍ପଷ୍ଟ ଶୁଣାଗଲା ନାହିଁ। ଦୟାକରି ଆପଣଙ୍କ ଅନୁରୋଧ ପୁଣିଥରେ କୁହନ୍ତୁ।"
                else:
                    reply_text = "I'm sorry, I couldn't clearly hear that. Could you please repeat your request?"

        from providers.text_to_speech.base import MockTextToSpeechAdapter

        active_emotion = str(self.conv_state.emotion.get("fused") or "neutral").lower()
        active_trend = str(self.conv_state.emotion.get("trend") or "stable").lower()
        sat_val = self.conv_state.satisfaction_score
        sat_str = f"{sat_val:.2f}" if isinstance(sat_val, (int, float)) else "n/a"
        tts_rate, tts_pitch = MockTextToSpeechAdapter.prosody_for_emotion(active_emotion)
        reply_text = reply_text.strip()
        logger.info(
            f"[IVR] 💬 Reply Sentiment: sentiment={active_emotion} trend={active_trend} "
            f"satisfaction={sat_str} tts_rate={tts_rate} tts_pitch={tts_pitch}"
        )
        if reply_text:
            reply_text = re.sub(r"\*+|`+|#+\s*", "", reply_text)
            # Strip any leaked internal prompt/draft markers before logging or speaking.
            reply_text = re.sub(
                r"(?is)\b(?:caller|customer spoken inquiry(?:\s+about)?|mini-model draft|draft answer|reference facts|verified resolution)\s*[:\-]?\s*.*?(?=(?:[\u0900-\u097F\u0B00-\u0B7F]|$))",
                "",
                reply_text,
            )
            reply_text = re.sub(r"\s{2,}", " ", reply_text).strip()
            if not reply_text:
                _fb_lang = (self._language or "hi").lower().split("-")[0]
                reply_text = (
                    "माफ़ कीजिए, कृपया अपना सवाल थोड़ा साफ़ तरीके से दोबारा बोलिए।"
                    if _fb_lang == "hi"
                    else (
                        "କ୍ଷମା କରିବେ, ଦୟାକରି ଆପଣଙ୍କ ପ୍ରଶ୍ନ ପୁଣିଥରେ କୁହନ୍ତୁ।"
                        if _fb_lang == "or"
                        else "Sorry, could you please repeat your question clearly?"
                    )
                )
        logger.info(f"[IVR] AI reply (emotion={active_emotion}, trend={active_trend}): '{reply_text}'")

        # Keep rolling history
        self._history.append(ChatMessage(role="assistant", content=reply_text))
        try:
            from telephony.live_call_monitor import live_call_monitor

            live_call_monitor.add_line(
                self.call_uuid or "unknown",
                "agent",
                reply_text,
                language=self.selected_language,
                topic=getattr(self.conv_state, "active_topic", None) or "",
                emotion=dict(getattr(self.conv_state, "emotion", None) or {}),
            )
        except Exception:
            pass

        # Update informational dialogue state only if this reply was not interrupted.
        try:
            from services.conversation.dialogue_state import (
                AWAITING_INFO_CONTINUE,
                IDLE,
                PendingInfoOffer,
                build_pending_from_reply,
                detect_topics,
                is_affirmative,
                is_negative,
            )

            reply_seq_at_start = int(getattr(self.conv_state, "reply_seq", 0) or 0)
            if self._cancelled_by_barge_in:
                logger.info(
                    f"[IVR] ⏭ Skipping pending-state update after barge-in "
                    f"(uuid={self.call_uuid}, turn_id={self.conv_state.turn_id})"
                )
            else:
                prior_pending = PendingInfoOffer.from_dict(self.conv_state.pending_info)
                if is_affirmative(user_text) and prior_pending and prior_pending.is_active():
                    self.conv_state.pending_info = None
                    self.conv_state.dialogue_state = IDLE
                    self.conv_state.active_topic = prior_pending.topic or self.conv_state.active_topic
                elif is_negative(user_text):
                    self.conv_state.pending_info = None
                    if self.conv_state.pending_clarification is None:
                        self.conv_state.dialogue_state = IDLE
                else:
                    new_pending = build_pending_from_reply(
                        call_uuid=self.call_uuid or "unknown",
                        turn_id=int(self.conv_state.turn_id or 0),
                        user_request=user_text,
                        assistant_text=reply_text,
                        active_topic=self.conv_state.active_topic,
                    )
                    if new_pending is not None:
                        self.conv_state.pending_info = new_pending.to_dict()
                        self.conv_state.dialogue_state = AWAITING_INFO_CONTINUE
                        self.conv_state.active_topic = new_pending.topic
                    else:
                        self.conv_state.dialogue_state = IDLE
                    for t in detect_topics(user_text):
                        self.conv_state.active_topic = self.conv_state.active_topic or t
                        if t.lower() in (reply_text or "").lower():
                            self.conv_state.compound_topics[t] = "done"
                        else:
                            self.conv_state.compound_topics.setdefault(t, "pending")
                # Stale-event guard: if barge-in bumped reply_seq during speak setup, do not keep pending.
                if int(getattr(self.conv_state, "reply_seq", 0) or 0) != reply_seq_at_start:
                    self.conv_state.pending_info = None
        except Exception as _dlg_exc:
            logger.debug(f"[IVR] Dialogue state update skipped: {_dlg_exc}")

        # Trim history to avoid context explosion
        if len(self._history) > 21:
            self._history = self._history[:1] + self._history[-20:]

        # 3. TTS → raw PCM 8 kHz (clean spoken text of markdown/bullets/emojis)
        # Defense-in-depth: scrub invented self-names before speaking. The prompt
        # rule stops most cases, but small Gemma models still invent ("My name
        # is Sarah"). If an invented name slipped through, correct it to the
        # helpline identity rather than speaking a wrong name.
        spoken_reply = _clean_spoken_text(reply_text)
        _configured_name = self._assistant_name
        for _pat in (
            r"\b(?:I|I'm|I am|This is|You can call me|You may call me)\s+(?P<name>[A-Z][a-z]{2,15})\s*[,]",  # "I am Karen,"
            r"\b(?:I|I'm|I am|This is|My name is)\s+(?P<name2>[A-Z][a-z]{2,15})\b",  # "My name is Sarah"
            r"\b(?P<name3>[A-Z][a-z]{2,15})\s+here\b",  # "Sarah here"
        ):
            _m = re.search(_pat, spoken_reply)
            if _m:
                _n = (_m.groupdict().get("name") or _m.groupdict().get("name2") or _m.groupdict().get("name3") or "").strip()
                if _n and (not _configured_name or _n.lower() != _configured_name.lower()):
                    logger.warning(f"[IVR] ⚠️ Invented self-name detected '{_n}' — replacing with helpline identity")
                    spoken_reply = re.sub(
                        r"\s*[—–-]\s*",
                        " ",
                        re.sub(r"((?i:my name is|i am|i'm|this is|you can call me|you may call me)\s+)" + re.escape(_n) + r"\b", r"\1 helpline assistant", spoken_reply),
                    )
                    spoken_reply = re.sub(re.escape(_n) + r"\s+here\b", "the helpline assistant here", spoken_reply)
                    _hl_name = self._get_helpline_name()
                    spoken_reply = re.sub(r"\bi (am|'m) helpline assistant\b", f"I am the helpline assistant from {_hl_name}", spoken_reply)
                    spoken_reply = re.sub(r"My name is helpline assistant\b", f"I am the helpline assistant from {_hl_name}", spoken_reply)
        self._is_synthesizing = True
        pcm_reply = b""
        was_barge_in_interrupted = False
        streamed_via_sentences = False
        reply_seq_for_playback = int(getattr(self.conv_state, "reply_seq", 0) or 0)
        if self._current_turn_metrics is not None:
            self._current_turn_metrics.reply_seq = reply_seq_for_playback
            self._current_turn_metrics.language = self.selected_language
            self._current_turn_metrics.tts_provider = "audio_service"
            self._current_turn_metrics.tts_voice = "alloy"
            self._current_turn_metrics.response_char_count = len(spoken_reply)

        def _playback_still_owned() -> bool:
            return (
                not self._cleanup_done
                and self.menu_machine.state != IVRState.CALL_END
                and int(getattr(self.conv_state, "reply_seq", 0) or 0) == reply_seq_for_playback
                and self._active_playback_reply_seq == reply_seq_for_playback
            )

        try:
            cached_pcm = get_cached_prompt_pcm(spoken_reply)
            min_expected_pcm = max(4000, len(spoken_reply) * 80)
            if cached_pcm and len(cached_pcm) >= min_expected_pcm:
                pcm_reply = cached_pcm
                logger.info(f"[IVR] ⚡ Instant TTS Cache Hit ({len(spoken_reply)} chars): {len(pcm_reply)} bytes PCM ({len(pcm_reply)/16000:.1f}s)")
            else:
                from telephony.tts_streamer import split_sentences, stream_tts_sentences

                sentences = split_sentences(spoken_reply)
                if self._current_turn_metrics is not None:
                    self._current_turn_metrics.segment_count = len(sentences)
                if len(sentences) > 1:
                    await self._stop_processing_sound()
                    self._is_synthesizing = False
                    # Own the playback task so barge-in / hangup can cancel mid-stream.
                    if self._playback_task and not self._playback_task.done() and self._playback_task is not asyncio.current_task():
                        self._stop_playback(reason="superseded_by_new_reply")
                        await asyncio.sleep(0)
                    self._active_playback_reply_seq = reply_seq_for_playback
                    self._is_playing = True
                    self._cancelled_by_barge_in = False
                    self._playback_started_ts = time.monotonic()
                    self._barge_in_voice_frames = 0
                    _cur_task = asyncio.current_task()
                    self._playback_task = (
                        None
                        if (_cur_task is not None and _cur_task.get_name() == "pbx-connector")
                        else _cur_task
                    )
                    if self._current_turn_metrics is not None:
                        self._current_turn_metrics.mark("tts_start")

                    async def _gated_send(pcm: bytes) -> None:
                        if not _playback_still_owned():
                            raise asyncio.CancelledError()
                        await self._stream_pcm_frames(pcm)

                    async def _synth_sent(s: str) -> bytes:
                        from providers.text_to_speech.sarvam_tts import SarvamTTSAdapter, is_sarvam_tts_enabled
                        if is_sarvam_tts_enabled():
                            try:
                                if not hasattr(self, "_sarvam_tts_adapter") or self._sarvam_tts_adapter is None:
                                    self._sarvam_tts_adapter = SarvamTTSAdapter()
                                _r = await self._sarvam_tts_adapter.synthesize(
                                    s,
                                    language=self._language or "hi",
                                )
                                if self._current_turn_metrics is not None:
                                    self._current_turn_metrics.tts_provider = "sarvam_tts"
                                logger.info(
                                    f"[IVR] ⚡ Sarvam TTS seg ({_r['language']}) {_r['latency_ms']}ms "
                                    f"({len(_r['pcm16'])}B pcm16 @ 8kHz)"
                                )
                                return _r["wav_bytes"]
                            except Exception as _se:
                                logger.warning(f"[IVR] Sarvam TTS seg fallback to local: {_se}")
                        return await self._audio_service.synthesize(
                            text=s,
                            model="tts-1",
                            voice="alloy",
                            response_format="wav",
                            emotion=active_emotion,
                        )

                    try:
                        metrics = await stream_tts_sentences(
                            text=spoken_reply,
                            synthesize_fn=_synth_sent,
                            to_pcm8k_fn=_tts_output_to_pcm8k,
                            send_pcm_fn=_gated_send,
                            cache_get_fn=get_cached_prompt_pcm,
                            cache_put_fn=store_cached_prompt_pcm,
                            is_active_fn=_playback_still_owned,
                        )
                        if self._current_turn_metrics is not None:
                            if metrics.first_tts_audio_ts:
                                self._current_turn_metrics.mark("tts_first_audio", metrics.first_tts_audio_ts)
                            if metrics.first_frame_ts:
                                self._current_turn_metrics.mark("audiosocket_first_frame", metrics.first_frame_ts)
                            if metrics.last_frame_ts:
                                self._current_turn_metrics.mark("last_audio_frame", metrics.last_frame_ts)
                            self._current_turn_metrics.queue_max_depth = metrics.queue_max_depth
                            self._current_turn_metrics.queue_overflow_events = metrics.queue_block_waits
                            if metrics.errors:
                                self._current_turn_metrics.tts_error = ";".join(metrics.errors[:3])
                        if metrics.sentences_streamed > 0 and not metrics.cancelled:
                            streamed_via_sentences = True
                            logger.info(
                                f"[IVR] Streamed {metrics.sentences_streamed}/{metrics.sentences_total} sentences "
                                f"(first_audio={metrics.time_to_first_audio_ms}ms, "
                                f"first_frame={metrics.time_to_first_frame_ms}ms, "
                                f"max_gap={metrics.max_inter_segment_gap_ms}ms)"
                            )
                        elif metrics.cancelled or metrics.stale_rejected:
                            was_barge_in_interrupted = True
                            logger.info(
                                f"[IVR] ⚡ Sentence stream cancelled "
                                f"(streamed={metrics.sentences_streamed}/{metrics.sentences_total}, "
                                f"cancel_ms={metrics.cancellation_completion_ms})"
                            )
                    except asyncio.CancelledError:
                        was_barge_in_interrupted = True
                        logger.info(
                            f"[IVR] ⚡ AI sentence stream interrupted by barge-in "
                            f"(uuid={self.call_uuid})."
                        )
                    finally:
                        self._is_playing = False
                        if self._playback_task is asyncio.current_task():
                            self._playback_task = None
                        if self._active_playback_reply_seq == reply_seq_for_playback:
                            self._active_playback_reply_seq = -1
                        if not self._cancelled_by_barge_in and not was_barge_in_interrupted:
                            self._pcm_buffer.clear()
                            self._barge_in_captured = False
                        self._last_voice_ts = time.monotonic()
                        self._last_playback_end_ts = self._last_voice_ts
                        if self._current_turn_metrics is not None and streamed_via_sentences:
                            self._current_turn_metrics.mark("response_audio_complete")
                            self._current_turn_metrics.emit_summary(logger, status="completed")
                        elif self._current_turn_metrics is not None and was_barge_in_interrupted:
                            self._current_turn_metrics.emit_summary(logger, status="interrupted")

                if not streamed_via_sentences and not was_barge_in_interrupted:
                    logger.info(
                        f"[IVR] Synthesizing speech for reply ({len(spoken_reply)} chars, emotion={active_emotion})..."
                    )
                    if self._current_turn_metrics is not None:
                        self._current_turn_metrics.mark("tts_start")
                    from providers.text_to_speech.sarvam_tts import SarvamTTSAdapter, is_sarvam_tts_enabled
                    tts_bytes = None
                    if is_sarvam_tts_enabled():
                        try:
                            if not hasattr(self, "_sarvam_tts_adapter") or self._sarvam_tts_adapter is None:
                                self._sarvam_tts_adapter = SarvamTTSAdapter()
                            _stts = await self._sarvam_tts_adapter.synthesize(
                                spoken_reply,
                                language=self._language or "hi",
                            )
                            tts_bytes = _stts["wav_bytes"]
                            if self._current_turn_metrics is not None:
                                self._current_turn_metrics.tts_provider = "sarvam_tts"
                            logger.info(
                                f"[IVR] ⚡ Sarvam TTS ({_stts['language']}) {_stts['latency_ms']}ms "
                                f"({len(_stts['pcm16'])}B pcm16 @ 8kHz)"
                            )
                        except Exception as _st_exc:
                            logger.warning(f"[IVR] Sarvam TTS failed, falling back to local: {_st_exc}")
                            tts_bytes = None
                    if tts_bytes is None:
                        tts_bytes = await self._audio_service.synthesize(
                            text=spoken_reply,
                            model="tts-1",
                            voice="alloy",
                            response_format="wav",
                            emotion=active_emotion,
                        )
                    if self._current_turn_metrics is not None:
                        self._current_turn_metrics.mark("tts_first_audio")
                    pcm_reply = await asyncio.to_thread(_tts_output_to_pcm8k, tts_bytes)
                    logger.info(f"[IVR] TTS ready: {len(pcm_reply)} bytes PCM ({len(pcm_reply)/16000:.1f}s)")
                    if pcm_reply and len(pcm_reply) > 500:
                        store_cached_prompt_pcm(spoken_reply, pcm_reply)
        except asyncio.CancelledError:
            was_barge_in_interrupted = True
            logger.info(f"[IVR] TTS cancelled (uuid={self.call_uuid})")
        except Exception as exc:
            logger.error(f"[IVR] TTS error: {exc}")
            if self._current_turn_metrics is not None:
                self._current_turn_metrics.tts_error = str(exc)[:200]
            return
        finally:
            self._is_synthesizing = False

        # Trigger Level 1 / Level 2 knowledge learning after TTS synthesis so embedding never delays audio
        quality_ok = (self.conv_state.transcript_confidence >= 0.55) if self.conv_state.turn_number > 0 else True
        is_grounded = bool(self._last_retrieval_tier in ("strong", "partial"))
        resolved_flag = True if is_grounded else (self.conv_state.resolution_status == "resolved" if self.conv_state.turn_number > 0 else None)
        if self._last_retrieval_tier == "none" and quality_ok:
            asyncio.create_task(
                self.knowledge_learner.record_unanswered_query(
                    tenant_id=self.tenant_id,
                    call_uuid=self.call_uuid,
                    user_text=user_text,
                    provisional_reply=reply_text,
                )
            )
        else:
            asyncio.create_task(
                learn_from_voice_turn(
                    tenant_id=self.tenant_id,
                    call_uuid=self.call_uuid,
                    user_text=user_text,
                    reply_text=reply_text,
                    quality_ok=quality_ok,
                    resolved=resolved_flag,
                    service_category=self.selected_service,
                    language=self.selected_language,
                    grounded=is_grounded,
                )
            )

        # Sentence-stream path already delivered audio (or was interrupted).
        if streamed_via_sentences or was_barge_in_interrupted:
            self._cancelled_by_barge_in = False
        else:
            # Stop any active waiting/processing chime before streaming the final spoken reply
            await self._stop_processing_sound()

            # Cancel any prior playback before streaming the new reply so frames never interleave
            if self._playback_task and not self._playback_task.done() and self._playback_task is not asyncio.current_task():
                self._stop_playback(reason="superseded_by_new_reply")
                await asyncio.sleep(0)

            # 4. Send reply over WebSocket as cancellable playback task (supports voice barge-in)
            self._active_playback_reply_seq = reply_seq_for_playback
            self._is_playing = True
            self._cancelled_by_barge_in = False
            self._playback_started_ts = time.monotonic()
            self._barge_in_voice_frames = 0
            self._playback_task = asyncio.create_task(self._send_pcm_reply(pcm_reply))
            try:
                await self._playback_task
            except asyncio.CancelledError:
                was_barge_in_interrupted = self._cancelled_by_barge_in or (
                    int(getattr(self.conv_state, "reply_seq", 0) or 0) != reply_seq_for_playback
                )
                logger.info(f"[IVR] ⚡ AI reply playback interrupted by caller barge-in (uuid={self.call_uuid}).")
            finally:
                self._is_playing = False
                self._playback_task = None
                if self._active_playback_reply_seq == reply_seq_for_playback:
                    self._active_playback_reply_seq = -1
                # Preserve buffered caller speech frames when cancelled by voice barge-in
                if not self._cancelled_by_barge_in:
                    self._pcm_buffer.clear()
                    self._barge_in_captured = False
                self._cancelled_by_barge_in = False
                self._last_voice_ts = time.monotonic()
                self._last_playback_end_ts = self._last_voice_ts

        # 4b. Follow-up prompt after a NORMAL answer so the call never goes
        # silent ("after answering, the AI gets silent"). Crisp, clear, and
        # interruptible. Skipped for handoffs, closings, reprompts/clarify,
        # pending CRM/digit collection, feedback state, and barge-ins.
        if os.getenv("IVR_CLOSE_FOLLOWUP", "true").lower() not in ("0", "false", "no"):
            _pending = any(
                getattr(self.conv_state, flag, False)
                for flag in (
                    "awaiting_resolution_confirmation",
                    "awaiting_transfer_confirmation",
                    "awaiting_feedback",
                    "awaiting_order_id_digits",
                    "awaiting_complaint_slots",
                )
            )
            _clarify = any(
                marker in (reply_text or "").lower()
                for marker in ("trouble hearing", "please repeat", "repeat your question", "दोबारा", "दोहराएं", "ସ୍ପଷ୍ଟ ଶୁଣାଗଲା ନାହିଁ")
            )
            _closing = is_closing_turn(user_text, reply_text)
            _human = (
                reply_text.startswith("__HUMAN_AGENT__")
                or is_transfer_handoff_reply(reply_text)
                or self.menu_machine.state in (IVRState.ESCALATED, IVRState.HUMAN_TRANSFER)
            )
            _feedback_reply = self.menu_machine.state == IVRState.FEEDBACK or (
                "rating" in (reply_text or "").lower()
            )
            # Don't interrupt mid complaint slot-fill with a menu follow-up.
            _complaint_mid = bool(getattr(self.conv_state, "awaiting_complaint_slots", False))
            # Status / registration / curated replies that already invite another question.
            from services.ivr.jana_seva_topics import reply_already_offers_more

            _already_offers_more = reply_already_offers_more(reply_text or "")
            if (
                not was_barge_in_interrupted
                and not _pending
                and not _clarify
                and not _closing
                and not _human
                and not _feedback_reply
                and not _complaint_mid
                and not _already_offers_more
                and self.menu_machine.state == IVRState.AI_CONVERSATION
            ):
                from services.ivr.jana_seva_topics import jana_seva_post_answer_followup

                _topic = getattr(self.conv_state, "active_topic", None) or user_text
                _follow = jana_seva_post_answer_followup(
                    self.selected_language or "en",
                    topic=str(_topic) if _topic else None,
                )
                if _follow:
                    # Brief listen window so "connect me to an agent" right after the answer is captured.
                    if FOLLOWUP_LISTEN_GAP_SECONDS > 0:
                        await asyncio.sleep(FOLLOWUP_LISTEN_GAP_SECONDS)
                    if len(self._pcm_buffer) >= self._min_speech_bytes():
                        logger.info(
                            f"[IVR] 🎧 Caller already speaking after answer — skipping follow-up "
                            f"(uuid={self.call_uuid})."
                        )
                    else:
                        logger.info(f"[IVR] 🔊 Follow-up prompt: '{_follow[:60]}...'")
                        self._soft_listen_playback = True
                        try:
                            await self._play_prompt(_follow)
                        finally:
                            self._soft_listen_playback = False

        # 5. Auto Cut after Thank You / Closing turn (do NOT auto-cut when awaiting caller reply)
        if any(marker in reply_text.lower() for marker in ("rating us", "valuable feedback", "honest feedback", "बहुमूल्य प्रतिक्रिया", "ମୂଲ୍ୟବାନ ମତାମତ")):
            self.conv_state.awaiting_feedback = False
            self.conv_state.feedback_received = True
            if self.menu_machine.state == IVRState.FEEDBACK:
                self.menu_machine.state = IVRState.AI_CONVERSATION

        # Never auto-cut while handing off to a live agent.
        if (
            is_transfer_handoff_reply(reply_text)
            or self.menu_machine.state in (IVRState.ESCALATED, IVRState.HUMAN_TRANSFER)
        ):
            return

        hard_bye = is_hard_farewell(user_text)
        farewell_spoken = any(
            m in (reply_text or "").lower()
            for m in (
                "you can drop the call",
                "have a wonderful day",
                "have a great day",
                "कॉल काट सकते",
                "दिन शुभ हो",
                "କଲ୍ କାଟିପାରିବେ",
                "ଦିନ ଶୁଭ",
            )
        )
        rating_prompt_spoken = any(
            m in (reply_text or "").lower()
            for m in (
                "rate your experience",
                "from 1 to 5",
                "1 to 5 on the keypad",
                "1 से 5",
                "अनुभव रेट",
                "୧ ରୁ ୫",
            )
        )
        # Collecting a rating — do not clear FEEDBACK or hang up yet.
        collecting_rating = (
            rating_prompt_spoken
            or (
                self.menu_machine.state == IVRState.FEEDBACK
                and self.conv_state.awaiting_feedback
            )
        )
        # Explicit hang-up / farewell reply always cuts — clear sticky survey flags first.
        # Exception: first bye that just prompted for a 1–5 rating.
        if (hard_bye or farewell_spoken) and not collecting_rating:
            self.conv_state.awaiting_feedback = False
            self.conv_state.awaiting_complaint_slots = False
            self.conv_state.awaiting_resolution_confirmation = False
            self.conv_state.awaiting_transfer_confirmation = False
            self.conv_state.awaiting_order_id_digits = False
            if self.menu_machine.state == IVRState.FEEDBACK:
                self.menu_machine.state = IVRState.AI_CONVERSATION

        is_pending_reply = any(
            getattr(self.conv_state, flag, False)
            for flag in (
                "awaiting_resolution_confirmation",
                "awaiting_transfer_confirmation",
                "awaiting_feedback",
                "awaiting_order_id_digits",
            )
        )
        is_clarify_reply = any(
            marker in reply_text.lower()
            for marker in ("trouble hearing", "please repeat", "repeat your question", "दोबारा", "दोहराएं", "ସ୍ପଷ୍ଟ ଶୁଣାଗଲା ନାହିଁ")
        )
        is_asking_other_query = any(
            m in (reply_text or "").lower()
            for m in ("any other queries", "किसी अन्य जानकारी", "ଅନ୍ୟ କୌଣସି ପ୍ରଶ୍ନ")
        )
        if (
            not collecting_rating
            and not is_asking_other_query
            and not was_barge_in_interrupted
            and (hard_bye or farewell_spoken or not is_pending_reply)
            and not is_clarify_reply
            and (
                hard_bye
                or farewell_spoken
                or not (self.menu_machine.state == IVRState.FEEDBACK and self.conv_state.awaiting_feedback)
            )
            and (hard_bye or farewell_spoken or is_closing_turn(user_text, reply_text))
        ):
            logger.info(
                f"[IVR] 📞 Final farewell turn ('{user_text}' → '{reply_text[:50]}...'). "
                f"Waiting 5s before auto-dropping call (uuid={self.call_uuid})..."
            )
            await asyncio.sleep(5.0)
            try:
                if self.call_uuid:
                    await self._ws.send_text(json.dumps({"event": "hangup", "uuid": self.call_uuid}))
                    await self._ws.send_text(json.dumps({"command": "hangup", "uuid": self.call_uuid}))
                    await self._ws.send_text(json.dumps({"action": "hangup", "uuid": self.call_uuid}))
                else:
                    await self._ws.send_text(json.dumps({"event": "hangup"}))
            except Exception as hangup_err:
                logger.warning(f"[IVR] Failed to send hangup signal to PBX: {hangup_err}")

            self.on_call_end({"uuid": self.call_uuid, "reason": "auto_cut_after_closing"})

    async def _send_pcm_reply(self, pcm: bytes) -> None:
        """Stream a spoken AI reply or menu prompt to PBX over WebSocket."""
        await self._stream_pcm_frames(pcm, verbose_logs=True)

    def _playback_ownership_valid(self) -> bool:
        """True only while this call still owns the active playback reply_seq."""
        if self._cleanup_done or self.menu_machine.state == IVRState.CALL_END:
            return False
        if self._active_playback_reply_seq < 0:
            return False
        return int(getattr(self.conv_state, "reply_seq", 0) or 0) == self._active_playback_reply_seq

    async def _stream_pcm_frames(self, pcm: bytes, verbose_logs: bool = True) -> None:
        """
        Stream raw PCM frames to PBX over WebSocket with jitter-buffer pre-filling
        and high-precision drift compensation to eliminate glitches and network stutter.

        Rejects stale frames when reply_seq / call ownership has moved on.
        """
        async with self._playback_lock:
            frames_sent_any = False
            try:
                if not self._playback_ownership_valid():
                    logger.info(
                        f"[IVR] Rejecting stale PCM stream "
                        f"(uuid={self.call_uuid}, reply_seq={getattr(self.conv_state, 'reply_seq', None)}, "
                        f"owned={self._active_playback_reply_seq})"
                    )
                    raise asyncio.CancelledError()

                if verbose_logs:
                    logger.info(f"[IVR] Sending audio reply to Asterisk (uuid={self.call_uuid})...")
                if self.call_uuid:
                    header = json.dumps({"event": "play", "uuid": self.call_uuid})
                    await self._ws.send_text(header)

                chunks = list(chunk_pcm(pcm, PBX_CHUNK_BYTES))
                total_chunks = len(chunks)
                if total_chunks == 0:
                    return

                # PREBUFFERING: Send initial burst of 3 frames (60 ms) immediately to fill
                # Asterisk/MizoDroid jitter buffer smoothly without packet drop or glitchy startup.
                PREBUFFER_FRAMES = min(int(os.getenv("IVR_AUDIO_PREBUFFER_FRAMES", "10")), total_chunks)
                _pb_id = getattr(self.conv_state, "reply_seq", 0)
                _send_durations_ms: list[float] = []
                _send_intervals_ms: list[float] = []
                _deadline_lags_ms: list[float] = []
                _resync_count = 0
                _last_send_ts = time.monotonic()

                _is_wait_tune = bool(getattr(self, "_processing_sound_task", None) and not self._processing_sound_task.done())
                if not _is_wait_tune and getattr(self, "_turn_latency", None):
                    self._turn_latency.mark("first_tts_sentence_complete")
                for i in range(PREBUFFER_FRAMES):
                    if not self._playback_ownership_valid():
                        raise asyncio.CancelledError()
                    _t_s0 = time.monotonic()
                    await self._ws.send_bytes(chunks[i])
                    _send_durations_ms.append((time.monotonic() - _t_s0) * 1000.0)
                    frames_sent_any = True
                    if i == 0 and self._current_turn_metrics is not None:
                        self._current_turn_metrics.mark("audiosocket_first_frame")
                    if i == 0 and not _is_wait_tune and getattr(self, "_turn_latency", None):
                        self._turn_latency.mark("first_pcm_frame_sent")

                chunks_sent = PREBUFFER_FRAMES
                start_time = time.monotonic()
                target_time = start_time

                for i in range(PREBUFFER_FRAMES, total_chunks):
                    if not self._playback_ownership_valid():
                        raise asyncio.CancelledError()
                    frame = chunks[i]
                    if self._is_ducking:
                        self._duck_gain = max(BARGE_IN_DUCK_GAIN, self._duck_gain * 0.65)
                    else:
                        if self._duck_gain < 0.999:
                            self._duck_gain = min(1.0, self._duck_gain + 0.15)

                    if self._duck_gain < 0.999:
                        frame = _scale_pcm_frame(frame, self._duck_gain)

                    _t_now = time.monotonic()
                    _send_intervals_ms.append((_t_now - _last_send_ts) * 1000.0)
                    _last_send_ts = _t_now
                    _deadline_lags_ms.append((_t_now - target_time) * 1000.0)

                    _t_s0 = time.monotonic()
                    await self._ws.send_bytes(frame)
                    _send_durations_ms.append((time.monotonic() - _t_s0) * 1000.0)
                    frames_sent_any = True
                    chunks_sent += 1
                    if self._current_turn_metrics is not None:
                        self._current_turn_metrics.mark("last_audio_frame")

                    # Calculate target wall-clock time for subsequent frames (strict 20ms real-time pacing)
                    target_time += FRAME_INTERVAL_SECONDS
                    now = time.monotonic()
                    sleep_duration = target_time - now

                    # If behind by more than 80ms due to system freeze, resync smoothly
                    if sleep_duration < -0.080:
                        _resync_count += 1
                        target_time = now
                        sleep_duration = 0

                    if sleep_duration > 0.002:
                        await asyncio.sleep(sleep_duration)

                # Comfort trailing silence padding (40ms) to prevent abrupt tail click/cutoff
                silence_frame = b"\x00" * PBX_CHUNK_BYTES
                for _ in range(2):
                    if not self._playback_ownership_valid():
                        raise asyncio.CancelledError()
                    await asyncio.sleep(FRAME_INTERVAL_SECONDS)
                    await self._ws.send_bytes(silence_frame)
                    frames_sent_any = True
                    chunks_sent += 1

                if verbose_logs:
                    _max_int = round(max(_send_intervals_ms), 2) if _send_intervals_ms else 0.0
                    _max_dur = round(max(_send_durations_ms), 2) if _send_durations_ms else 0.0
                    _max_lag = round(max(_deadline_lags_ms), 2) if _deadline_lags_ms else 0.0
                    logger.info(
                        f"[IVR] Finished sending audio: {chunks_sent} frames sent "
                        f"(pb_id={_pb_id}, prebuf={PREBUFFER_FRAMES}, max_interval_ms={_max_int}, "
                        f"max_ws_ms={_max_dur}, max_lag_ms={_max_lag}, resyncs={_resync_count})."
                    )
                if self._current_turn_metrics is not None:
                    self._current_turn_metrics.mark("response_audio_complete")
                    self._current_turn_metrics.emit_summary(logger, status="completed")

            except asyncio.CancelledError:
                if self._current_turn_metrics is not None:
                    self._current_turn_metrics.mark("cancellation_completed")
                    self._current_turn_metrics.emit_summary(logger, status="interrupted")
                if verbose_logs:
                    logger.info(f"[IVR] PCM stream cancelled (uuid={self.call_uuid}).")
                # Soft fade-out only if we already delivered audio on this stream.
                if frames_sent_any:
                    try:
                        silence_frame = b"\x00" * PBX_CHUNK_BYTES
                        await self._ws.send_bytes(silence_frame)
                        await self._ws.send_bytes(silence_frame)
                    except Exception:
                        pass
                raise
            except Exception as exc:
                if self._current_turn_metrics is not None:
                    self._current_turn_metrics.transport_error = str(exc)[:200]
                logger.warning(f"[IVR] Send error (call may have ended): {exc}")


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _scale_pcm_frame(frame: bytes, gain: float) -> bytes:
    """Scale 16-bit signed little-endian PCM frame amplitude cleanly without overflow."""
    if not frame or len(frame) < 2 or gain >= 0.999:
        return frame
    samples = np.frombuffer(frame[: len(frame) - (len(frame) % 2)], dtype="<i2").astype(np.float32) * max(0.0, gain)
    return np.clip(samples, -32768.0, 32767.0).astype("<i2").tobytes()


def is_explicit_agent_request(user_text: str) -> bool:
    """True when the caller clearly asks to speak with a live agent / representative."""
    u = " ".join((user_text or "").lower().split()).strip(" ?!.,")
    if not u:
        return False
    # Whisper variants: "connect me to an agent" / "connect meat an agent" / "please connect…"
    if re.search(
        r"\b(connect(?:\s+(?:me|meat|need))?(?:\s+to)?(?:\s+an?\s+)?(?:agent|representative|executive|operator|person|human)|"
        r"(?:want\s+to\s+|please\s+)?(?:talk|speak)\s+to\s+(?:an?\s+)?(?:agent|representative|executive|operator|human|person)|"
        r"transfer(?:\s+me|\s+my\s+call|\s+the\s+call|\s+call)?|"
        r"live\s+agent|customer\s+care|press\s+nine|press\s+9|"
        r"एजेंट|प्रतिनिधि|बात\s*कराओ|बात\s*करवाओ|ट्रांसफर|"
        r"ପ୍ରତିନିଧି|ଏଜେଣ୍ଟ|କଥା\s*କରାଅ|ଟ୍ରାନ୍ସଫର)\b",
        u,
    ):
        return True
    if u in {"agent", "representative", "executive", "operator", "human agent"}:
        return True
    return any(
        w in u
        for w in (
            "connect me", "connect to", "to an agent", "to agent",
            "please connect", "call agent", "human agent",
        )
    )


def is_transfer_handoff_reply(reply_text: str) -> bool:
    """True when the assistant is connecting / transferring the caller to a live agent."""
    r = (reply_text or "").lower()
    if not r:
        return False
    return any(
        m in r
        for m in (
            "connecting you",
            "connecting your call",
            "connect you to",
            "transfer",
            "please hold the line",
            "please stay on the line",
            "live customer care",
            "available representative",
            "कनेक्ट कर रही",
            "ट्रांसफर",
            "लाइन पर बने रहें",
            "ସଂଯୋଗ କରୁଛି",
            "ଟ୍ରାନ୍ସଫର",
            "ଲାଇନରେ ରୁହନ୍ତୁ",
        )
    )


def is_skip_rating(user_text: str) -> bool:
    """True when caller wants to skip the 1–5 satisfaction survey."""
    u = " ".join((user_text or "").lower().split()).strip(" ?!.,")
    if not u:
        return False
    if re.search(
        r"\b("
        r"skip(?:\s+(?:the\s+)?rating)?|no\s+rating|don'?t\s+(?:want\s+to\s+)?rate|"
        r"without\s+rating|not\s+now|"
        r"स्किप|रेटिंग\s*नहीं|रेट\s*नहीं|"
        r"ରେଟିଂ\s*ନାହିଁ"
        r")\b",
        u,
    ):
        return True
    return u in {"skip", "skip rating", "no rating", "स्किप"}


def is_hard_farewell(user_text: str) -> bool:
    """True when the caller clearly wants the call to end (bye / hang up / cut the call)."""
    u = " ".join((user_text or "").lower().split()).strip(" ?!.,")
    if not u:
        return False
    # Whisper often hears "disconnect" as "different" / "differ the call".
    u = re.sub(
        r"\b(?:different|differ|difference|defer)\s+(?:the\s+|this\s+)?call\b",
        "disconnect the call",
        u,
    )
    u = re.sub(r"\b(?:let me|please)\s+(?:different|differ)\s+(?:the\s+)?call\b", "disconnect the call", u)
    if re.search(
        r"\b(bye+|goodbye|good\s*bye|ok\s*bye|okay\s*bye|thank(?:s| you)?\s*bye|"
        r"bye\s*bye|see you|talk later|hang\s*up|hangup|cut (?:the )?call|"
        r"end (?:the )?call|drop (?:the )?call|"
        r"disconnect(?: (?:the |this )?call)?|please disconnect|"
        r"alvida|phir milenge|ବିଦାୟ|अलविदा)\b",
        u,
    ):
        return True
    return u in {
        "bye", "goodbye", "good bye", "ok bye", "okay bye", "bye bye",
        "thank you bye", "thanks bye", "bas", "bas itna", "that's all",
        "thats all", "that is all", "nothing else", "no more questions",
        "disconnect", "disconnect the call", "please disconnect", "please disconnect the call",
    }


def is_closing_turn(user_text: str, reply_text: str) -> bool:
    """
    Detects if this conversational turn is a closing/farewell turn
    (e.g. caller saying 'thank you', 'thanks', 'dhanyawad', 'bye', or AI delivering closing greeting),
    unless the AI reply asks a question or requests confirmation/feedback/digits.
    """
    u = (user_text or "").lower().strip()
    r = (reply_text or "").lower().strip()

    # Never end the call when the assistant asks a question or waits for caller confirmation/rating.
    question_or_prompt_markers = (
        "?",
        "confirm whether your issue",
        "anything else i can assist",
        "any other queries",
        "scale of 1 to 5",
        "from 1 to 5",
        "rate your experience",
        "how satisfied are you",
        "last 4 digits",
        "trouble hearing",
        "please repeat",
        "क्या आपकी समस्या",
        "किसी अन्य जानकारी",
        "पुष्टि कर सकते",
        "1 से 5",
        "अनुभव रेट",
        "ଆପଣଙ୍କ ସମସ୍ୟାର ସମାଧାନ",
        "ଅନ୍ୟ କୌଣସି ପ୍ରଶ୍ନ",
        "୧ ରୁ ୫",
    )
    if any(marker in r for marker in question_or_prompt_markers):
        return False

    # Explicit hang-up / bye always ends the call once the farewell is spoken
    if is_hard_farewell(u):
        return True

    closing_user_keywords = [
        "thank", "thanks", "thx", "dhanyawad", "dhanyavad", "shukriya", "dhanyabad",
        "धन्यवाद", "शुक्रिया", "bye", "goodbye", "alvida", "अलविदा", "ଧନ୍ୟବାଦ",
        "nothing else", "no more", "that is all", "thats all", "that's all",
        "kuch nahi", "kuch nhi", "aur nahi", "bas itna", "bas thank", "aur kuch nahi",
        "ଆଉ କିଛି ନାହିଁ", "କିଛି ନାହିଁ", "कुछ नहीं", "बस इतना ही", "नो थैंक", "थैंक यू",
        "hang up", "hangup", "cut the call", "end the call", "drop the call",
    ]
    if any(k in u for k in closing_user_keywords):
        return True

    closing_reply_keywords = [
        "have a wonderful day", "have a great day",
        "you can drop the call", "call again anytime",
        "दिन शुभ हो", "शुभ दिन", "कॉल काट सकते",
        "ଦିନଟି ଶୁଭମୟ", "କଲ୍ କାଟିପାରିବେ", "ଦିନ ଶୁଭ",
        "हमारी ग्राहक सेवा में संपर्क करने के लिए आभार",
        "thank you for contacting",
        "thank you for calling",
        "ଆମ ଗ୍ରାହକ ସେବା ସହିତ ଯୋଗାଯୋଗ କରିଥିବାରୁ କୃତଜ୍ଞତା",
        "you are most welcome",
        "rating us",
        "take care",
    ]
    if any(k.lower() in r for k in closing_reply_keywords):
        return True

    return False


def _clean_spoken_text(text: str) -> str:
    """
    Cleans text of markdown markers, asterisks, bullet points, brackets, URLs,
    and parenthetical English translations in Indian language sentences
    so that TTS speaks smoothly, naturally, and with flawless native pronunciation.
    """
    import re
    # Remove markdown bold/italic
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    text = re.sub(r"__([^_]+)__", r"\1", text)
    text = re.sub(r"_([^_]+)_", r"\1", text)
    # Remove bullet markers, numbered paren lists, and header hashes without deleting spoken numbers
    text = re.sub(r"^\s*(?:[-*#•]+|\d+\))\s+", "", text, flags=re.MULTILINE)
    # Remove robotic bracket tags like [Source 1], (Note: ...)
    text = re.sub(r"\[.*?\]", "", text)
    text = re.sub(r"\(Note:.*?\)", "", text, flags=re.IGNORECASE)
    # Remove parenthetical English translations like (Video KYC), (Physical PAN Card)
    text = re.sub(r"\([A-Za-z0-9\s/\-_\.]+\)", "", text)
    # Remove URLs
    text = re.sub(r"https?://\S+", "", text)

    # Remove emojis and miscellaneous symbols so TTS speaks cleanly
    text = re.sub(r'[\U00010000-\U0010ffff]', '', text)

    # Remove technical metadata headers from spoken speech
    text = re.sub(r"(?i)Audio\s*Prompt\s*ID\s*:\s*[A-Z0-9\-_]+", "", text)
    text = re.sub(r"(?i)(?:English|Hindi|Odia)\s*Voice\s*Transcript\s*:\s*", "", text)
    text = re.sub(r"(?i)(?:Document\s*ID|Category|Source|Title)\s*:\s*[^\n\.,]+", "", text)

    # Strip quotes while preserving spoken numbers and decimals
    text = text.replace('"', '').replace("'", '').strip()

    # Deduplicate consecutive identical sentences (e.g. "Sentence A. Sentence A." -> "Sentence A.")
    pattern = r'([^.!?।\n]+[.!?।])\s*(?:\1\s*)+'
    text = re.sub(pattern, r'\1 ', text).strip()

    # Phonetic normalization: detect Odia first so shared Devanagari danda punctuation ('।', U+0964)
    # in Odia sentences never triggers Hindi Devanagari replacements.
    has_odia = any('\u0b00' <= ch <= '\u0b7f' for ch in text)
    has_hindi = (not has_odia) and any(
        '\u0900' <= ch <= '\u0963' or '\u0966' <= ch <= '\u097f' for ch in text
    )
    if has_hindi:
        hindi_loanwords = [
            (r"\bvideo\s*kyc\b", "वीडियो केवाईसी"),
            (r"\bkyc\b", "केवाईसी"),
            (r"\bupi\b", "यूपीआई"),
            (r"\botp\b", "ओटीपी"),
            (r"\bpan\s*card\b", "पैन कार्ड"),
            (r"\bpan\b", "पैन"),
            (r"\baadha+r\b", "आधार"),
            (r"\batm\b", "एटीएम"),
            (r"\bpin\b", "पिन"),
            (r"\bsms\b", "एसएमएस"),
            (r"\butr\b", "यूटीआर"),
            (r"\bemi\b", "ईएमआई"),
            (r"\bnet\s*banking\b", "नेटबैंकिंग"),
            (r"\bdebit\s*card\b", "डेबिट कार्ड"),
            (r"\bcredit\s*card\b", "क्रेडिट कार्ड"),
            (r"\bcustomer\s*support\b", "ग्राहक सेवा"),
            (r"\bdocuments?\b", "डॉक्यूमेंट्स"),
            (r"\boriginal\b", "ओरिजिनल"),
            (r"\bphysical\b", "फिजिकल"),
            (r"\bverification\b", "वेरिफिकेशन"),
            (r"\bverify\b", "वेरिफाई"),
            (r"\bmobile\b", "मोबाइल"),
            (r"\bnumber\b", "नंबर"),
            (r"\baccount\b", "अकाउंट"),
            (r"\bbalance\b", "बैलेंस"),
            (r"\bstatus\b", "स्टेटस"),
            (r"\bbank\b", "बैंक"),
            (r"\bfailed\b", "फेल्ड"),
            (r"\btransfer\b", "ट्रांसफर"),
            (r"\b(?:agent|representative)\b", "प्रतिनिधि"),
            (r"\bapp\b", "ऐप"),
            (r"\bpassword\b", "पासवर्ड"),
            (r"\brefund\b", "रिफंड"),
            (r"\bpayment\b", "पेमेंट"),
            (r"\border\s*id\b", "ऑर्डर आईडी"),
            (r"\border\b", "ऑर्डर"),
            (r"\bdelivery\b", "डिलीवरी"),
            (r"\bcourier\b", "कूरियर"),
            (r"\btracking\b", "ट्रैकिंग"),
        ]
        for pat, rep in hindi_loanwords:
            text = re.sub(pat, rep, text, flags=re.IGNORECASE)

    # Phonetic normalization for Odia speech so native Odia VITS receives pure Odia script
    if has_odia:
        odia_loanwords = [
            (r"\bvideo\s*kyc\b", "ଭିଡିଓ କେୱାଇସି"),
            (r"\bkyc\b", "କେୱାଇସି"),
            (r"\bupi\b", "ୟୁପିଆଇ"),
            (r"\botp\b", "ଓଟିପି"),
            (r"\bpan\s*card\b", "ପ୍ୟାନ୍ କାର୍ଡ"),
            (r"\bpan\b", "ପ୍ୟାନ୍"),
            (r"\baadha+r\b", "ଆଧାର"),
            (r"\batm\b", "ଏଟିଏମ୍"),
            (r"\bpin\b", "ପିନ୍"),
            (r"\bsms\b", "ଏସ୍ଏମ୍ଏସ୍"),
            (r"\butr\b", "ୟୁଟିଆର୍"),
            (r"\bemi\b", "ଇଏମ୍ଆଇ"),
            (r"\bnet\s*banking\b", "ନେଟ୍ ବ୍ୟାଙ୍କିଂ"),
            (r"\bdebit\s*card\b", "ଡେବିଟ୍ କାର୍ଡ"),
            (r"\bcredit\s*card\b", "କ୍ରେଡିଟ୍ କାର୍ଡ"),
            (r"\bcustomer\s*support\b", "ଗ୍ରାହକ ସେବା"),
            (r"\bdocuments?\b", "ଡକ୍ୟୁମେଣ୍ଟ୍"),
            (r"\boriginal\b", "ଅରିଜିନାଲ୍"),
            (r"\bphysical\b", "ଫିଜିକାଲ୍"),
            (r"\bverification\b", "ଭେରିଫିକେସନ୍"),
            (r"\bverify\b", "ଭେରିଫାଇ"),
            (r"\bmobile\b", "ମୋବାଇଲ୍"),
            (r"\bnumber\b", "ନମ୍ବର"),
            (r"\baccount\b", "ଆକାଉଣ୍ଟ"),
            (r"\bbalance\b", "ବାଲାନ୍ସ"),
            (r"\bstatus\b", "ଷ୍ଟାଟସ୍"),
            (r"\bbank\b", "ବ୍ୟାଙ୍କ"),
            (r"\bfailed\b", "ଫେଲ୍ଡ"),
            (r"\btransfer\b", "ଟ୍ରାନ୍ସଫର୍"),
            (r"\b(?:agent|representative)\b", "ପ୍ରତିନିଧି"),
            (r"\bapp\b", "ଆପ୍"),
            (r"\bpassword\b", "ପାସୱାର୍ଡ"),
            (r"\brefund\b", "ରିଫଣ୍ଡ"),
            (r"\bpayment\b", "ପେମେଣ୍ଟ"),
            (r"\border\s*id\b", "ଅର୍ଡର ଆଇଡି"),
            (r"\border\b", "ଅର୍ଡର"),
            (r"\bdelivery\b", "ଡେଲିଭରି"),
            (r"\bcourier\b", "କୁରିଅର"),
            (r"\btracking\b", "ଟ୍ରାକିଂ"),
        ]
        for pat, rep in odia_loanwords:
            text = re.sub(pat, rep, text, flags=re.IGNORECASE)

    # Collapse multiple spaces and newlines into natural sentence flow
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _raw_pcm_to_wav(pcm: bytes, sample_rate: int = PBX_SAMPLE_RATE) -> bytes:
    """Wrap raw s16le mono PCM bytes in a minimal RIFF WAV container."""
    import struct
    import io
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


def _tts_output_to_pcm8k(tts_bytes: bytes) -> bytes:
    """
    Convert whatever the TTS provider returns (WAV / MP3 / raw) to
    raw s16le mono 8 kHz PCM.
    """
    if not tts_bytes:
        return b""

    # WAV magic: "RIFF"
    if tts_bytes[:4] == b"RIFF":
        return wav_bytes_to_pcm8k(tts_bytes)

    # MP3 magic: 0xFF 0xFB or ID3
    if tts_bytes[:3] == b"ID3" or tts_bytes[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"):
        return audio_bytes_to_pcm8k(tts_bytes, ext=".mp3")

    # M4A / AAC
    if tts_bytes[4:8] == b"ftyp":
        return audio_bytes_to_pcm8k(tts_bytes, ext=".m4a")

    # Assume WAV as default
    return wav_bytes_to_pcm8k(tts_bytes)
