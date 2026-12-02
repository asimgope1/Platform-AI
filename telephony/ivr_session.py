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

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Tuning constants
# ──────────────────────────────────────────────────────────────────────────────

# How much PCM to accumulate before running STT (avoid dropping crisp short words like 'yes'/'no')
MIN_SPEECH_BYTES = int(PBX_SAMPLE_RATE * 2 * 0.45)    # 0.45 second minimum (7,200 bytes) for conversational phrases
MIN_SHORT_REPLY_BYTES = int(PBX_SAMPLE_RATE * 2 * 0.12)  # 0.12 second minimum for crisp 1–5 digits / yes-no
MAX_SPEECH_BYTES = PBX_SAMPLE_RATE * 2 * 10          # 10 seconds hard cap

# Adaptive silence gap before closing an utterance for STT:
# Conversational speech needs ~1.05s so callers can speak natural phrases without cutoff; short replies need 0.70s.
SILENCE_GAP_CONVERSATION = float(os.getenv("IVR_SILENCE_GAP_CONVERSATION", "0.65"))
SILENCE_GAP_SHORT_REPLY = float(os.getenv("IVR_SILENCE_GAP_SHORT_REPLY", "0.45"))
SILENCE_GAP_SECONDS = SILENCE_GAP_CONVERSATION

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
BARGE_IN_DUCK_RMS_THRESHOLD = float(os.getenv("IVR_BARGE_IN_DUCK_RMS_THRESHOLD", "420.0"))
BARGE_IN_RMS_THRESHOLD = float(os.getenv("IVR_BARGE_IN_RMS_THRESHOLD", "650.0"))
BARGE_IN_MIN_CONSECUTIVE_FRAMES = int(os.getenv("IVR_BARGE_IN_MIN_CONSECUTIVE_FRAMES", "2"))  # ~40 ms strong speech
BARGE_IN_DUCK_GAIN = float(os.getenv("IVR_BARGE_IN_DUCK_GAIN", "0.22"))

# Gentle waiting / processing chime played while RAG/LLM -> TTS is running (delay 1.5s so fast replies don't chime)
PROCESSING_SOUND_ENABLED = os.getenv("IVR_PROCESSING_SOUND_ENABLED", "true").lower() in ("1", "true", "yes")
PROCESSING_SOUND_INITIAL_DELAY_SECONDS = float(os.getenv("IVR_PROCESSING_SOUND_DELAY_SECONDS", "1.5"))
PROCESSING_SOUND_INTERVAL_SECONDS = float(os.getenv("IVR_PROCESSING_SOUND_INTERVAL_SECONDS", "1.4"))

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
    "You are a friendly, polite, and warm citizen service specialist for Jana Seva Kendra on a live phone call. "
    "Guidelines for natural phone conversation:\n"
    "1. Speak naturally like a real human citizen helpline representative — never say you are an AI, bot, virtual assistant, or language model.\n"
    "2. Always respond in conversational {language_name}.\n"
    "3. Keep all responses brief and natural (1 to 2 spoken sentences maximum, under 35 words).\n"
    "4. Be polite, warm, direct, and empathetic.\n"
    "5. Do NOT use markdown, bullet points, asterisks, numbered lists, or URLs. Speak plain conversational sentences.\n"
    "6. If the caller asks to talk to a person or representative, warmly inform them that you can transfer them.\n"
    "7. Female Speaker Grammatical Gender: You are speaking with a female voice. In Hindi and any gendered language, ALWAYS use feminine first-person grammatical forms for yourself (e.g. 'कर सकती हूँ', 'सुन रही हूँ', 'मदद करूँगी', 'समझ रही हूँ', 'चेक कर रही हूँ' — NEVER use masculine forms like 'सकता हूँ' or 'रहा हूँ').\n"
    "8. Native Script Pronunciation: When speaking in Hindi or Odia, ALWAYS write technical terms, banking acronyms, and loan words in the native script itself (e.g. in Hindi: 'केवाईसी', 'यूपीआई', 'ओटीपी', 'पैन कार्ड', 'आधार'; in Odia: 'କେୱାଇସି', 'ୟୁପିଆଇ', 'ଓଟିପି', 'ପ୍ୟାନ୍ କାର୍ଡ', 'ଆଧାର'). NEVER write English/Latin letters or parenthetical translations like '(Video KYC)' in Hindi or Odia responses."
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
        snapshot_categories = {
            s.digit: {
                "key": s.service_key,
                "label": s.display_name.get("en", s.service_key),
                "description": s.description.get("en", s.service_key),
                "intent": s.intent_mapping,
            }
            for s in self.ivr_config_snapshot.services
            if s.enabled
        }
        self.menu_machine = IVRMenuStateMachine(service_categories=snapshot_categories or None)
        self.selected_language: str = "en"
        self.selected_service: Optional[str] = None
        self._menu_timeout_task: Optional[asyncio.Task] = None

        # Call metadata & conversation history
        self.call_uuid: Optional[str] = None
        self.caller_number: Optional[str] = None
        self._history: list[ChatMessage] = []

        # PCM accumulator (active only in AI_CONVERSATION)
        self._pcm_buffer: bytearray = bytearray()
        self._preroll_buffer: deque[bytes] = deque(maxlen=10)   # 200ms speech-onset preservation buffer
        self._last_voice_ts: float = 0.0
        self._silence_task: Optional[asyncio.Task] = None
        self._flush_task: Optional[asyncio.Task] = None

        # Concurrency & Playback controls
        self._pipeline_lock = asyncio.Lock()
        self._playback_lock = asyncio.Lock()
        self._playback_task: Optional[asyncio.Task] = None
        self._processing_task: Optional[asyncio.Task] = None
        self._is_playing: bool = False
        self._is_synthesizing: bool = False
        self._playback_started_ts: float = 0.0
        self._barge_in_voice_frames: int = 0
        self._barge_in_duck_frames: int = 0
        self._barge_in_preroll: list[bytes] = []
        self._is_ducking: bool = False
        self._duck_gain: float = 1.0
        self._cancelled_by_barge_in: bool = False
        self._barge_in_captured: bool = False
        self.voice_barge_in_enabled: bool = VOICE_BARGE_IN_ENABLED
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

    # ── call lifecycle handlers ───────────────────────────────────────────────

    def on_call_start(self, event: dict[str, Any]) -> None:
        """Invoked when PBX notifies of incoming call connection."""
        self.call_uuid = event.get("uuid") or event.get("call_uuid") or "unknown"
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

        # Launch the initial Welcome & Language Selection menu flow
        asyncio.create_task(self._play_welcome_and_language_menu())

    def on_call_end(self, event: dict[str, Any]) -> None:
        """Invoked when PBX or caller hangs up, or upon automated closing."""
        if self.menu_machine.state == IVRState.CALL_END:
            return  # Already concluded
        logger.info(f"[IVR] 📵 Call ended: uuid={self.call_uuid}")
        try:
            from telephony.call_control import call_control_manager
            call_control_manager.end_call(self.call_uuid)
        except Exception:
            pass
        self.menu_machine.state = IVRState.CALL_END
        self._is_playing = False
        self._cancel_menu_timeout()

        if self._playback_task and not self._playback_task.done():
            self._playback_task.cancel()
        self._cancel_processing_sound()
        if self._silence_task and not self._silence_task.done():
            self._silence_task.cancel()
        if self._flush_task and not self._flush_task.done():
            self._flush_task.cancel()
        self._pcm_buffer.clear()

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

        self._history.clear()

    # ── DTMF & Menu Navigation ───────────────────────────────────────────────

    def _stop_playback(self, reason: str = "barge_in") -> None:
        """Immediately interrupts active audio playback to Asterisk."""
        if self._playback_task and not self._playback_task.done():
            logger.info(f"[IVR] ⚡ Barge-in: cancelling playback task ({reason})")
            self._cancelled_by_barge_in = reason == "voice_barge_in"
            self._playback_task.cancel()
        self._cancel_processing_sound()
        self._is_playing = False
        self._is_ducking = False
        self._duck_gain = 1.0
        self._barge_in_voice_frames = 0
        self._barge_in_duck_frames = 0
        self._barge_in_preroll.clear()

    def _start_processing_sound(self) -> None:
        """Start gentle background waiting chimes if a turn takes noticeably long."""
        if not PROCESSING_SOUND_ENABLED:
            return
        if self.menu_machine.state not in (IVRState.AI_CONVERSATION, IVRState.FEEDBACK):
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

    async def _processing_sound_loop(self) -> None:
        """Play a soft, non-intrusive dual-tone pulse while STT -> AI -> TTS is in flight."""
        try:
            await asyncio.sleep(max(0.0, PROCESSING_SOUND_INITIAL_DELAY_SECONDS))
            pulse_pcm = generate_processing_pulse_pcm()
            first_pulse = True
            while (
                self.menu_machine.state in (IVRState.AI_CONVERSATION, IVRState.FEEDBACK)
                and not self._is_playing
            ):
                if first_pulse:
                    logger.info(f"[IVR] 🎵 Playing waiting/processing sound (uuid={self.call_uuid})...")
                    first_pulse = False
                await self._stream_pcm_frames(pulse_pcm, verbose_logs=False)
                await asyncio.sleep(max(0.1, PROCESSING_SOUND_INTERVAL_SECONDS))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug(f"[IVR] Processing sound loop ended: {exc}")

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
        """Adaptive silence gap: 0.70s for crisp single-digit/rating replies, 1.05s for conversational speech."""
        if (
            self.menu_machine.state == IVRState.FEEDBACK
            or self.conv_state.awaiting_feedback
            or self.conv_state.awaiting_resolution_confirmation
            or self.conv_state.awaiting_order_id_digits
        ):
            return SILENCE_GAP_SHORT_REPLY
        return SILENCE_GAP_CONVERSATION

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
            asyncio.create_task(self._play_service_menu())

        elif action == "SERVICE_SELECTED":
            self.selected_service = self.menu_machine.service_key
            self.conv_state.service_category = self.selected_service
            logger.info(f"[IVR] Service category set to: '{self.selected_service}'")
            asyncio.create_task(self._play_service_ack_and_start_ai())

        elif action == "HUMAN_TRANSFER":
            logger.info("[IVR] Caller requested human assistance.")
            asyncio.create_task(self._play_transfer_notice())

        elif action == "REPEAT_MENU":
            logger.info("[IVR] Caller requested menu repeat (key 0).")
            if self.menu_machine.state == IVRState.LANGUAGE_SELECTION:
                asyncio.create_task(self._play_welcome_and_language_menu())
            else:
                asyncio.create_task(self._play_service_menu())

        elif action == "INVALID_INPUT":
            logger.warning(f"[IVR] Invalid digit '{digit}' for state {self.menu_machine.state}.")
            asyncio.create_task(self._play_invalid_input_and_repeat())

        elif action == "MAX_RETRIES_EXCEEDED":
            logger.warning("[IVR] Max invalid retries exceeded; applying default route.")
            if self.menu_machine.state == IVRState.SERVICE_SELECTION:
                # Defaulted to English, now present service menu
                asyncio.create_task(self._play_service_menu())
            elif self.menu_machine.state == IVRState.AI_CONVERSATION:
                # Defaulted to Customer Support, enter AI conversation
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
                        asyncio.create_task(self._play_service_menu())
                    else:
                        self.selected_service = self.menu_machine.service_key
                        asyncio.create_task(self._play_service_ack_and_start_ai())
                else:
                    asyncio.create_task(self._play_timeout_and_repeat())
        except asyncio.CancelledError:
            pass

    # ── Menu Playback Flows ──────────────────────────────────────────────────

    async def _play_welcome_and_language_menu(self) -> None:
        """Plays the initial multilingual greeting and language selection prompt."""
        try:
            try:
                from storage.database import async_session
                from services.ivr.dynamic_config import load_active_snapshot_for_call

                async with async_session() as db_session:
                    db_snap = await load_active_snapshot_for_call(db_session)
                    if db_snap and db_snap.version_id != self.ivr_config_version_id:
                        self.ivr_config_snapshot = db_snap
                        self.ivr_config_version_id = db_snap.version_id
                        snapshot_categories = {
                            s.digit: {
                                "key": s.service_key,
                                "label": s.display_name.get("en", s.service_key),
                                "description": s.description.get("en", s.service_key),
                                "intent": s.intent_mapping,
                            }
                            for s in db_snap.services
                            if s.enabled
                        }
                        if snapshot_categories:
                            self.menu_machine._service_categories = snapshot_categories
            except Exception as snap_exc:
                logger.warning(f"[IVR] Could not refresh DB IVR snapshot: {snap_exc}")

            snap_welcome = (
                self.ivr_config_snapshot.welcome_greetings.get(self.selected_language, "")
                or self.ivr_config_snapshot.welcome_greetings.get("en", "")
            )
            prompt = snap_welcome.strip() if len(snap_welcome.strip()) >= 15 else WELCOME_AND_LANGUAGE
            await self._play_prompt(prompt)
            self._schedule_menu_timeout(MENU_TIMEOUT_SECONDS)
        except asyncio.CancelledError:
            pass

    async def _play_service_menu(self) -> None:
        """Plays the service category menu in the chosen language."""
        try:
            snap_prompt = self.ivr_config_snapshot.service_menus.get(self.selected_language, "")
            default_prompt = SERVICE_MENUS.get(self.selected_language, SERVICE_MENUS["en"])
            prompt = snap_prompt if len(snap_prompt.strip()) >= 15 else default_prompt
            await self._play_prompt(prompt)
            self._schedule_menu_timeout(MENU_TIMEOUT_SECONDS)
        except asyncio.CancelledError:
            pass

    async def _play_service_ack_and_start_ai(self) -> None:
        """
        Acknowledges service selection, sets specialized system prompt & RAG context,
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
                snap_service.display_name.get("en", self.selected_service or "Customer Support"),
            )
        else:
            service_info = SERVICE_BY_KEY.get(self.selected_service or "citizen_services", SERVICE_CATEGORIES["1"])
            service_name = service_info.get(f"name_{self.selected_language}", service_info.get("name_en", "Customer Support"))

        # Configure specialized system prompt for natural human customer conversation
        lang_name = {"en": "English", "hi": "Hindi", "or": "Odia"}.get(self.selected_language, "English")
        service_system_prompt = (
            f"You are a friendly, polite, and empathetic helpline specialist on a live phone call specializing in {service_name}. "
            f"Guidelines for natural telephone conversation:\n"
            f"1. Speak naturally like a real human citizen helpline representative — never say you are an AI, bot, virtual assistant, or language model.\n"
            f"2. Use conversational openings when appropriate (e.g. 'Sure, I can check that for you', 'Don't worry', 'Ji bilkul', 'Aap chinta mat kijiye', 'Samajh gaya', 'Aagnya').\n"
            f"3. Always respond in conversational {lang_name}.\n"
            f"4. Keep responses brief: exactly 1 to 2 spoken sentences (under 35 words) so it sounds natural over the phone.\n"
            f"5. Never use markdown, bullet points, asterisks, numbered steps, or URLs. Speak in plain spoken sentences.\n"
            f"6. If the caller asks to speak to an agent or representative, warmly say you are connecting them.\n"
            f"7. Female Speaker Grammatical Gender: You are a female support specialist speaking with a female voice. In Hindi and any gendered language, ALWAYS use feminine first-person grammatical forms for yourself (e.g. 'कर सकती हूँ', 'सुन रही हूँ', 'मदद करूँगी', 'समझ रही हूँ', 'चेक कर रही हूँ' — NEVER use masculine forms like 'सकता हूँ' or 'रहा हूँ').\n"
            f"8. Native Script Pronunciation: When speaking in Hindi or Odia, write all technical terms and acronyms in the native script itself (e.g. in Hindi: 'केवाईसी', 'यूपीआई', 'ओटीपी', 'पैन कार्ड', 'आधार'; in Odia: 'କେୱାଇସି', 'ୟୁପିଆଇ', 'ଓଟିପି', 'ପ୍ୟାନ୍ କାର୍ଡ', 'ଆଧାର'). NEVER write Latin/English characters or parenthetical translations like '(Video KYC)' in Hindi or Odia responses."
        )
        self._history = [ChatMessage(role="system", content=service_system_prompt)]
        self._language = self.selected_language

        ack_text = get_service_ack_prompt(self.selected_language, self.selected_service or "citizen_services")
        self._history.append(ChatMessage(role="assistant", content=ack_text))
        if self.selected_service and "complaint" in self.selected_service.lower():
            asyncio.create_task(ivr_mini_brain.sync_live_crm_cache(force=True))
        try:
            await self._play_prompt(ack_text)
            logger.info(f"[IVR] 🚀 Handoff to AI_CONVERSATION complete. Listening for caller voice...")
        except asyncio.CancelledError:
            pass
        finally:
            self._pcm_buffer.clear()
            self._barge_in_captured = False
            self._last_voice_ts = time.monotonic()
            self._last_playback_end_ts = self._last_voice_ts

    async def _play_transfer_notice(self) -> None:
        """Announces call transfer and dispatches Asterisk transfer event to available non-busy extension."""
        self._cancel_menu_timeout()
        from telephony.agent_dispatcher import agent_dispatcher

        target_ext = agent_dispatcher.get_available_extension()
        agent_dispatcher.mark_extension_busy(target_ext, call_uuid=self.call_uuid)

        prompt = HUMAN_TRANSFER.get(self.selected_language, HUMAN_TRANSFER["en"])
        try:
            await self._play_prompt(prompt)
            logger.info(f"[IVR] Transfer announcement played for call uuid={self.call_uuid} -> Ext {target_ext}.")
        except asyncio.CancelledError:
            pass

        # Dispatch WebSocket transfer control event to Asterisk
        payload = agent_dispatcher.build_transfer_payload(
            call_uuid=self.call_uuid,
            target_extension=target_ext,
            reason="dtmf_keypad_human_transfer",
            language=self.selected_language,
            caller_number=self.caller_number,
            summary=f"DTMF human agent request -> routed to available extension {target_ext}",
        )
        self.menu_machine.state = IVRState.ESCALATED
        await self._emit_transfer_event(payload)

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
        try:
            pcm_reply = get_cached_prompt_pcm(text)
            min_expected_pcm = max(4000, len(text) * 600)
            if pcm_reply and len(pcm_reply) >= min_expected_pcm:
                logger.info(f"[IVR] ⚡ Instant prompt from cache ({len(pcm_reply)} bytes PCM, 0ms latency)")
            else:
                logger.info(f"[IVR] 🔊 Cache miss, synthesizing prompt ({len(text)} chars): '{text[:60]}...'")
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

    # ── Audio Frame Processing (AI_CONVERSATION Only) ─────────────────────────

    async def on_pcm_frame(self, data: bytes) -> None:
        """
        Receive one binary WebSocket frame (raw PCM from Asterisk).
        IMPORTANT: Speech is gated and accumulated ONLY when caller is in AI_CONVERSATION.
        During menu navigation (WELCOME, LANGUAGE_SELECTION, SERVICE_SELECTION),
        caller microphone audio is ignored to prevent false STT triggers.
        """
        if self.menu_machine.state not in (IVRState.AI_CONVERSATION, IVRState.FEEDBACK):
            return

        # Ignore microphone frames while synthesizing TTS or while an active STT/LLM/TTS turn is running
        # (unless barge-in playback is active OR we just captured a barge-in and are actively listening)
        if (self._is_synthesizing or (self._pipeline_lock.locked() and not self._barge_in_captured)) and not self._is_playing:
            return

        # When bot is actively speaking back to user:
        # If voice barge-in is disabled, ignore microphone frames to guarantee 100% uncut, clean playback.
        # Keypad DTMF barge-in (digits 1, 2, 3...) remains fully active via on_dtmf().
        if self._is_playing:
            if not self.voice_barge_in_enabled:
                return

            if (
                len(data) >= 4
                and (time.monotonic() - self._playback_started_ts) >= BARGE_IN_COOLDOWN_SECONDS
            ):
                samples = np.frombuffer(data, dtype="<i2").astype(np.float32)
                rms = float(np.sqrt(np.mean(samples ** 2)))
                if rms > BARGE_IN_DUCK_RMS_THRESHOLD:
                    self._barge_in_duck_frames += 1
                    self._barge_in_preroll.append(data)
                    if not self._is_ducking:
                        self._is_ducking = True
                        logger.debug(f"[IVR] 🔉 Caller speech onset (RMS={rms:.1f}): ducking/slowing AI voice.")

                    if rms > BARGE_IN_RMS_THRESHOLD:
                        self._barge_in_voice_frames += 1
                    else:
                        self._barge_in_voice_frames = 0

                    soft_trigger_frames = max(4, BARGE_IN_MIN_CONSECUTIVE_FRAMES * 2)
                    if (
                        self._barge_in_voice_frames >= BARGE_IN_MIN_CONSECUTIVE_FRAMES
                        or self._barge_in_duck_frames >= soft_trigger_frames
                    ):
                        logger.info(f"[IVR] ⚡ Voice Barge-in detected (RMS={rms:.1f}): interrupting playback & listening!")
                        barge_frames = list(self._barge_in_preroll)
                        self._stop_playback(reason="voice_barge_in")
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

            # Schedule a flush after adaptive quiet gap (1.05s for conversation, 0.70s for short replies)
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
        if self.menu_machine.state not in (IVRState.AI_CONVERSATION, IVRState.FEEDBACK):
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
            self._pcm_buffer.clear()
            self._barge_in_captured = False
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
            await self._run_stt_ai_tts(pcm_snapshot)

    async def _flush_utterance(self) -> None:
        """Run STT → AI → TTS for whatever is in the buffer."""
        if len(self._pcm_buffer) < self._min_speech_bytes():
            self._pcm_buffer.clear()
            self._barge_in_captured = False
            return

        pcm_snapshot = bytes(self._pcm_buffer)
        captured_at = time.monotonic()
        from_barge_in = self._barge_in_captured
        self._pcm_buffer.clear()
        self._preroll_buffer.clear()
        self._barge_in_captured = False
        await self._run_flush_with_lock(pcm_snapshot, captured_at=captured_at, from_barge_in=from_barge_in)

    async def _run_stt_ai_tts(self, pcm: bytes) -> None:
        # 1. Audio Intelligence (Milestone 1): analyze & enhance while preserving original PCM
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
            return

        try:
            enhanced_result = await self.audio_pipeline.enhance(pcm, quality=quality)
            self.last_enhanced_audio = enhanced_result
            stt_pcm = enhanced_result.segmented_pcm or enhanced_result.enhanced_pcm or pcm

            # 2. STT — wrap PCM as minimal WAV so AudioService can read it
            self._last_stt_result = None
            self._last_turn_pcm = stt_pcm
            wav_bytes = _raw_pcm_to_wav(stt_pcm, sample_rate=PBX_SAMPLE_RATE)
            try:
                stt_lang = None if os.getenv("IVR_AUTO_LANG_SWITCH", "false").lower() in ("1", "true", "yes") else self._language
                stt_result = await self._audio_service.transcribe(
                    audio_bytes=wav_bytes,
                    filename="call_audio.wav",
                    language=stt_lang,
                )
                self._last_stt_result = stt_result if isinstance(stt_result, dict) else {"text": str(stt_result or "")}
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
                return

            if user_text and not expecting_short_reply:
                norm_utt = re.sub(r"[^a-z0-9\s]", "", user_text.lower()).strip()
                if norm_utt in {"hmm", "hm", "mm", "mhm", "uh", "um", "ah", "oh", "huh", "er"}:
                    logger.info(f"[IVR] 🔇 Ignoring non-lexical filler utterance '{user_text}'.")
                    return
                if (
                    norm_utt in {"thank you", "thanks", "thanks for watching", "thank you very much", "bye", "you", "okay"}
                    and (quality.speech_duration_ms < 600.0 or quality.rms < 160.0)
                ):
                    logger.info(
                        f"[IVR] 🔇 Ignoring low-energy/short Whisper hallucination '{user_text}' "
                        f"(speech={quality.speech_duration_ms:.0f}ms, rms={quality.rms:.1f})."
                    )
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
                    return

            logger.info(
                f"[IVR] 🎙️ Caller Voice Transcribed (Whisper lang={self._language}): "
                f"'{mask_sensitive_text(user_text)}'"
            )

            # Acoustic phonetic normalization for telephony mishearings before RAG search & reasoning
            from providers.chat.ivr_mini_model import ivr_mini_brain
            norm_user_text = user_text
            norm_user_text = re.sub(r'(?i)\b(?:madurai|to\s+badraheel|badraheel|subadra|suvadra|suvardha)\s*(?:scheme|team|stream|screen|scene)?\b', 'Subhadra Scheme', norm_user_text)
            norm_user_text = re.sub(r'(?i)\bsubhadra\s+(?:team|stream|screen|scene)\b', 'Subhadra Scheme', norm_user_text)
            norm_user_text = re.sub(r'(?i)\b(?:cur|car|cor|kas|kos|cas)[\w]*s?atificat\w*\b', 'caste certificate', norm_user_text)
            norm_user_text = re.sub(r'(?i)\b(?:cost|cast|coast|cars)\s+certificates?\b', 'caste certificate', norm_user_text)
            norm_user_text = re.sub(r'(?i)\bcertificat\w*\b', 'certificate', norm_user_text)
            norm_user_text = re.sub(r'(?i)\bpan\s+cart\b', 'PAN card', norm_user_text)
            norm_user_text = re.sub(r'(?i)\b(?:water|voter)\s+(?:id|cart|card)\b', 'voter ID card', norm_user_text)
            norm_user_text = re.sub(r'(?i)\bbonafide\s+cart\b', 'bonafide certificate', norm_user_text)

            # Start subtle background waiting chime only for valid utterances entering LLM/RAG
            self._start_processing_sound()
            await self._run_ai_and_reply(norm_user_text)
        finally:
            await self._stop_processing_sound()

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
        clean_user = (user_text or "").strip()
        if not clean_user or not re.search(r'\w', clean_user):
            logger.debug(f"[IVR] Ignoring empty or noise/punctuation transcript: '{clean_user}'")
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
        self._last_turn_intel_ctx = plan.intelligence_context
        effective_user = pkg.transcript.normalized_text or clean_user
        lower_user = effective_user.lower()

        from providers.chat.ivr_mini_model import (
            AUTONOMOUS_KNOWLEDGE,
            extract_order_last4_digits,
            ivr_mini_brain,
        )

        # Check if conversation is actively engaged in complaint flow (problem description or ticket lookup)
        is_in_complaint_flow = (
            ivr_mini_brain._was_asked_for_complaint_description(self._history)
            or ivr_mini_brain._was_asked_for_complaint_id(self._history)
            or ivr_mini_brain._is_complaint_register_intent(lower_user)
            or ivr_mini_brain._is_complaint_status_intent(lower_user)
            or getattr(self.conv_state, "awaiting_complaint_slots", False)
        )
        if is_in_complaint_flow:
            self.conv_state.awaiting_complaint_slots = True
            self.conv_state.failed_attempts = 0

        # ── 1. Fast Telephony Protocol Signals (instant response) ─────────────
        # A. Appreciation / Closing turn (auto-hangup trigger)
        # Must execute only if caller is NOT in the middle of active complaint data collection
        if ivr_mini_brain._is_closing_intent(lower_user) and not is_in_complaint_flow:
            self.conv_state.awaiting_order_id_digits = False
            self.conv_state.awaiting_complaint_slots = False
            self.conv_state.awaiting_feedback = False
            self._order_dtmf_buffer = ""
            is_final_no_query = any(
                kw in lower_user
                for kw in ("no", "nothing", "nope", "nah", "bye", "goodbye", "don't have", "dont have", "no query", "no more", "नहीं", "कुछ नहीं", "ନାହିଁ", "କିଛି ନାହିଁ")
            )
            if is_final_no_query:
                final_bye = {
                    "en": "Okay, you can drop the call now. Have a wonderful day!",
                    "hi": "ठीक है, अब आप कॉल काट सकते हैं। आपका दिन शुभ हो!",
                    "or": "ଠିକ୍ ଅଛି, ଆପଣ ଏବେ କଲ୍ କାଟିପାରିବେ। ଆପଣଙ୍କ ଦିନ ଶୁଭ ହେଉ!",
                }
                reply_text = final_bye.get(self.selected_language, final_bye["en"])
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
            self.menu_machine.state = IVRState.ESCALATED
            await self._finalize_and_speak(effective_user, plan.text)
            await self._emit_transfer_event(plan.trigger_transfer_event)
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
        from telephony.agent_dispatcher import agent_dispatcher

        fused_emo = str(self.conv_state.emotion.get("fused") or "").lower()
        frustration_keywords = (
            "fed up", "useless", "waste of time", "ridiculous", "frustrated", "stop repeating",
            "terrible", "horrible", "screw", "angry", "hate this", "damn", "manager", "connect human",
            "talk to human", "speak to someone", "representative", "agent", "executive", "person", "operator",
            "बकवास", "बेकार", "परेशान हो गया", "दिमाग खराब", "पागल बना रहे हो", "गुस्सा", "फालतू",
            "टाइम खराब", "मज़ाक बना रखा है", "चुप करो", "एजेंट से बात", "कस्टमर केयर", "प्रतिनिधि",
            "ବେକାର", "ବକବାସ", "ରାଗ ଲାଗୁଛି", "ସମୟ ନଷ୍ଟ", "କିଛି ବୁଝୁନ", "ଅସୁବିଧା ହେଉଛି", "କଣ ମଜାକ କରୁଛ",
            "ପ୍ରତିନିଧି", "ଏଜେଣ୍ଟ", "ମଣିଷ ସହ କଥା"
        )
        is_explicit_agent = any(
            w in lower_user for w in [
                "representative", "agent", "executive", "human", "person", "operator",
                "talk to", "speak to", "connect me", "connect to", "transfer me",
                "एजेंट", "प्रतिनिधि", "बात कराओ", "बात करवाओ", "ପ୍ରତିନିଧି", "ଏଜେଣ୍ଟ", "କଥା କରାଅ"
            ]
        )
        has_explicit_frust_kw = any(kw in lower_user for kw in frustration_keywords)
        is_appreciation_turn = str(getattr(self.conv_state, "intent", "") or "").lower() == "appreciation"
        is_high_frustration = (
            not (is_appreciation_turn and not has_explicit_frust_kw)
            and (
                fused_emo in ("frustration", "anger", "angry", "frustrated", "distressed")
                or has_explicit_frust_kw
                or (self.conv_state.failed_attempts >= 2 and fused_emo != "neutral")
            )
        )

        if is_explicit_agent or is_high_frustration:
            self.conv_state.awaiting_order_id_digits = False
            self.conv_state.awaiting_complaint_slots = False
            self._order_dtmf_buffer = ""

            target_ext = agent_dispatcher.get_available_extension()
            agent_dispatcher.mark_extension_busy(target_ext, call_uuid=self.call_uuid)

            reason_str = "sentiment_high_frustration" if is_high_frustration else "caller_requested_agent"

            if is_high_frustration:
                frust_prompts = {
                    "en": f"I understand your frustration and I am connecting you to an available representative right now at extension {target_ext}. Please hold the line.",
                    "hi": f"मैं आपकी परेशानी बिल्कुल समझती हूँ। मैं आपको तुरंत उपलब्ध प्रतिनिधि से जोड़ रही हूँ। कृपया लाइन पर बने रहें।",
                    "or": f"ମୁଁ ଆପଣଙ୍କ ଅସୁବିଧା ଭଲ ଭାବରେ ବୁଝିପାରୁଛି। ମୁଁ ଆପଣଙ୍କୁ ତୁରନ୍ତ ଉପଲବ୍ଧ ପ୍ରତିନିଧିଙ୍କ ସହିତ ସଂଯୋଗ କରୁଛି। ଦୟାକରି ଲାଇନରେ ରୁହନ୍ତୁ।",
                }
                reply_text = frust_prompts.get(self.selected_language, frust_prompts["en"])
            else:
                reply_text = AUTONOMOUS_KNOWLEDGE["human_agent"].get(
                    self.selected_language, AUTONOMOUS_KNOWLEDGE["human_agent"]["en"]
                )

            logger.info(
                f"[IVR] 🔀 Initiating live agent transfer to extension '{target_ext}' "
                f"(reason={reason_str}, emotion={fused_emo}) for call uuid={self.call_uuid}."
            )

            # First play the empathetic transfer voice announcement to caller
            await self._finalize_and_speak(effective_user, reply_text)

            # Construct and dispatch Asterisk WebSocket transfer event
            payload = agent_dispatcher.build_transfer_payload(
                call_uuid=self.call_uuid,
                target_extension=target_ext,
                reason=reason_str,
                language=self.selected_language,
                caller_number=self.caller_number,
                summary=f"Caller routed to non-busy extension {target_ext} due to {reason_str}",
            )
            self.menu_machine.state = IVRState.ESCALATED
            await self._emit_transfer_event(payload)
            return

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
        service_info = SERVICE_BY_KEY.get(self.selected_service or "citizen_services", SERVICE_CATEGORIES.get("1", {}))
        service_name = service_info.get("name_en", "Customer Support")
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
            gen_res = await self.response_generator.generate_response(
                user_message=effective_user,
                conversation_history=self._history,
                tenant_id=ivr_tenant,
                language=self.selected_language,
                orchestrator=self._orchestrator,
                model_alias=ivr_model_alias,
                service_category=self.selected_service,
                service_name=service_name,
                intelligence_context=plan.intelligence_context,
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
            reply_text = gen_res.text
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
                    intelligence_context=plan.intelligence_context,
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
        logger.info(f"[IVR] AI reply (emotion={active_emotion}, trend={active_trend}): '{reply_text}'")

        # Keep rolling history
        self._history.append(ChatMessage(role="assistant", content=reply_text))

        # Trim history to avoid context explosion
        if len(self._history) > 21:
            self._history = self._history[:1] + self._history[-20:]

        # 3. TTS → raw PCM 8 kHz (clean spoken text of markdown/bullets/emojis)
        spoken_reply = _clean_spoken_text(reply_text)
        self._is_synthesizing = True
        pcm_reply = b""
        try:
            cached_pcm = get_cached_prompt_pcm(spoken_reply)
            min_expected_pcm = max(4000, len(spoken_reply) * 80)
            if cached_pcm and len(cached_pcm) >= min_expected_pcm:
                pcm_reply = cached_pcm
                logger.info(f"[IVR] ⚡ Instant TTS Cache Hit ({len(spoken_reply)} chars): {len(pcm_reply)} bytes PCM ({len(pcm_reply)/16000:.1f}s)")
            else:
                logger.info(
                    f"[IVR] Synthesizing speech for reply ({len(spoken_reply)} chars, emotion={active_emotion})..."
                )
                tts_bytes = await self._audio_service.synthesize(
                    text=spoken_reply,
                    model="tts-1",
                    voice="alloy",
                    response_format="wav",
                    emotion=active_emotion,
                )
                pcm_reply = await asyncio.to_thread(_tts_output_to_pcm8k, tts_bytes)
                logger.info(f"[IVR] TTS ready: {len(pcm_reply)} bytes PCM ({len(pcm_reply)/16000:.1f}s)")
                if pcm_reply and len(pcm_reply) > 500:
                    store_cached_prompt_pcm(spoken_reply, pcm_reply)
        except Exception as exc:
            logger.error(f"[IVR] TTS error: {exc}")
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

        # Stop any active waiting/processing chime before streaming the final spoken reply
        await self._stop_processing_sound()

        # Cancel any prior playback before streaming the new reply so frames never interleave
        if self._playback_task and not self._playback_task.done():
            self._stop_playback(reason="superseded_by_new_reply")
            await asyncio.sleep(0)

        # 4. Send reply over WebSocket as cancellable playback task (supports voice barge-in)
        self._is_playing = True
        self._cancelled_by_barge_in = False
        self._playback_started_ts = time.monotonic()
        self._barge_in_voice_frames = 0
        self._playback_task = asyncio.create_task(self._send_pcm_reply(pcm_reply))
        was_barge_in_interrupted = False
        try:
            await self._playback_task
        except asyncio.CancelledError:
            was_barge_in_interrupted = self._cancelled_by_barge_in
            logger.info(f"[IVR] ⚡ AI reply playback interrupted by caller barge-in (uuid={self.call_uuid}).")
        finally:
            self._is_playing = False
            self._playback_task = None
            # Preserve buffered caller speech frames when cancelled by voice barge-in
            if not self._cancelled_by_barge_in:
                self._pcm_buffer.clear()
                self._barge_in_captured = False
            self._cancelled_by_barge_in = False
            self._last_voice_ts = time.monotonic()
            self._last_playback_end_ts = self._last_voice_ts

        # 5. Auto Cut after Thank You / Closing turn (do NOT auto-cut when awaiting caller reply)
        if any(marker in reply_text.lower() for marker in ("rating us", "valuable feedback", "honest feedback", "बहुमूल्य प्रतिक्रिया", "ମୂଲ୍ୟବାନ ମତାମତ")):
            self.conv_state.awaiting_feedback = False
            self.conv_state.feedback_received = True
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
            not is_asking_other_query
            and not was_barge_in_interrupted
            and not is_pending_reply
            and not is_clarify_reply
            and not (self.menu_machine.state == IVRState.FEEDBACK and self.conv_state.awaiting_feedback)
            and is_closing_turn(user_text, reply_text)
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

    async def _stream_pcm_frames(self, pcm: bytes, verbose_logs: bool = True) -> None:
        """
        Stream raw PCM frames to PBX over WebSocket with jitter-buffer pre-filling
        and high-precision drift compensation to eliminate glitches and network stutter.
        """
        async with self._playback_lock:
            try:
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
                PREBUFFER_FRAMES = min(3, total_chunks)
                for i in range(PREBUFFER_FRAMES):
                    await self._ws.send_bytes(chunks[i])

                chunks_sent = PREBUFFER_FRAMES
                start_time = time.monotonic()
                target_time = start_time

                for i in range(PREBUFFER_FRAMES, total_chunks):
                    frame = chunks[i]
                    if self._is_ducking:
                        self._duck_gain = max(BARGE_IN_DUCK_GAIN, self._duck_gain * 0.65)
                    else:
                        if self._duck_gain < 0.999:
                            self._duck_gain = min(1.0, self._duck_gain + 0.15)

                    if self._duck_gain < 0.999:
                        frame = _scale_pcm_frame(frame, self._duck_gain)

                    await self._ws.send_bytes(frame)
                    chunks_sent += 1

                    # Calculate target wall-clock time for subsequent frames (strict 20ms real-time pacing)
                    target_time += FRAME_INTERVAL_SECONDS
                    now = time.monotonic()
                    sleep_duration = target_time - now

                    # If behind by more than 80ms due to system freeze, resync smoothly
                    if sleep_duration < -0.080:
                        target_time = now
                        sleep_duration = 0

                    if sleep_duration > 0.002:
                        await asyncio.sleep(sleep_duration)

                # Comfort trailing silence padding (40ms) to prevent abrupt tail click/cutoff
                silence_frame = b"\x00" * PBX_CHUNK_BYTES
                for _ in range(2):
                    await asyncio.sleep(FRAME_INTERVAL_SECONDS)
                    await self._ws.send_bytes(silence_frame)
                    chunks_sent += 1

                if verbose_logs:
                    logger.info(f"[IVR] Finished sending audio: {chunks_sent} frames sent.")

            except asyncio.CancelledError:
                if verbose_logs:
                    logger.info(f"[IVR] PCM stream cancelled (uuid={self.call_uuid}). Sending soft fade-out.")
                # Send 2 frames (40ms) of comfort silence to Asterisk so speaker DAC ramps down cleanly
                try:
                    silence_frame = b"\x00" * PBX_CHUNK_BYTES
                    await self._ws.send_bytes(silence_frame)
                    await self._ws.send_bytes(silence_frame)
                except Exception:
                    pass
                raise
            except Exception as exc:
                logger.warning(f"[IVR] Send error (call may have ended): {exc}")


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _scale_pcm_frame(frame: bytes, gain: float) -> bytes:
    """Scale 16-bit signed little-endian PCM frame amplitude cleanly without overflow."""
    if not frame or len(frame) < 2 or gain >= 0.999:
        return frame
    samples = np.frombuffer(frame, dtype="<i2").astype(np.float32) * max(0.0, gain)
    return np.clip(samples, -32768.0, 32767.0).astype("<i2").tobytes()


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
        "scale of 1 to 5",
        "how satisfied are you",
        "last 4 digits",
        "trouble hearing",
        "please repeat",
        "क्या आपकी समस्या",
        "पुष्टि कर सकते",
        "ଆପଣଙ୍କ ସମସ୍ୟାର ସମାଧାନ",
    )
    if any(marker in r for marker in question_or_prompt_markers):
        return False

    closing_user_keywords = [
        "thank", "thanks", "thx", "dhanyawad", "dhanyavad", "shukriya", "dhanyabad",
        "धन्यवाद", "शुक्रिया", "bye", "goodbye", "alvida", "अलविदा", "ଧନ୍ୟବାଦ",
        "nothing else", "no more", "that is all", "thats all", "that's all",
        "kuch nahi", "kuch nhi", "aur nahi", "bas itna", "bas thank", "aur kuch nahi",
        "ଆଉ କିଛି ନାହିଁ", "କିଛି ନାହିଁ", "कुछ नहीं", "बस इतना ही", "नो थैंक", "थैंक यू"
    ]
    if any(k in u for k in closing_user_keywords):
        return True

    closing_reply_keywords = [
        "have a wonderful day", "have a great day",
        "दिन शुभ हो", "शुभ दिन",
        "ଦିନଟି ଶୁଭମୟ",
        "हमारी ग्राहक सेवा में संपर्क करने के लिए आभार",
        "thank you for contacting Jana Seva citizen helpline",
        "thank you for contacting customer support",
        "ଆମ ଗ୍ରାହକ ସେବା ସହିତ ଯୋଗାଯୋଗ କରିଥିବାରୁ କୃତଜ୍ଞତା",
        "you are most welcome",
        "rating us"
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
