"""
High-Performance Audio Cache for Dynamic Voice Prompts.
Eliminates dead-air delays by serving pre-rendered PCM audio from memory/disk in <1ms.
All prompts are pulled dynamically from the active ingested-guide snapshot.
"""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Dict, Optional

logger = logging.getLogger(__name__)

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "ivr_audio_cache"
_PROMPT_PCM_CACHE: Dict[str, bytes] = {}


def _cache_prefix() -> str:
    import os
    if os.getenv("SARVAM_TTS_ENABLED", "false").strip().lower() in ("1", "true", "yes"):
        sp = os.getenv("SARVAM_TTS_SPEAKER", "priya").strip().lower()
        return f"sarvam_{sp}_"
    return "prompt_"


def _get_cache_path(text: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    pfx = _cache_prefix()
    h = hashlib.sha256(f"{pfx}{text}".encode("utf-8")).hexdigest()[:16]
    return CACHE_DIR / f"{pfx}{h}.pcm"


def get_cached_prompt_pcm(text: str) -> Optional[bytes]:
    """Retrieves 8kHz PCM bytes for a prompt with 0ms latency."""
    clean = text.strip()
    if not clean:
        return None

    # 1. RAM Cache
    if clean in _PROMPT_PCM_CACHE:
        cached = _PROMPT_PCM_CACHE[clean]
        if len(cached) > 100:
            return cached
        _PROMPT_PCM_CACHE.pop(clean, None)

    # 2. Disk Cache
    disk_path = _get_cache_path(clean)
    if disk_path.exists():
        try:
            pcm = disk_path.read_bytes()
            if pcm and len(pcm) > 100:
                _PROMPT_PCM_CACHE[clean] = pcm
                return pcm
        except Exception as e:
            logger.warning(f"[Audio Cache] Failed reading disk cache: {e}")

    return None


def store_cached_prompt_pcm(text: str, pcm: bytes) -> None:
    """Stores rendered 8kHz PCM bytes in RAM and disk."""
    if not pcm or len(pcm) < 100:
        return
    clean = text.strip()
    if not clean:
        return
    _PROMPT_PCM_CACHE[clean] = pcm
    try:
        disk_path = _get_cache_path(clean)
        disk_path.write_bytes(pcm)
    except Exception as e:
        logger.warning(f"[Audio Cache] Failed writing disk cache: {e}")


def _extract_snapshot_prompts(snap) -> list[str]:
    """Extract all spoken texts from an IVRConfigSnapshot."""
    if snap is None:
        return []
    texts: list[str] = []
    try:
        for _g in (snap.welcome_greetings or {}).values():
            if _g and str(_g).strip():
                texts.append(str(_g).strip())
        if getattr(snap, "ivr_mode", "direct") == "menu":
            for _m in (snap.service_menus or {}).values():
                if _m and str(_m).strip():
                    texts.append(str(_m).strip())
    except Exception:
        pass
    seen: list[str] = []
    for _t in texts:
        if _t not in seen:
            seen.append(_t)
    return seen


def persisted_snapshot_prompts() -> list[str]:
    """Spoken texts of the currently active in-memory snapshot."""
    try:
        from services.ivr.dynamic_config import ivr_config_registry
        return _extract_snapshot_prompts(ivr_config_registry.get_active())
    except Exception:
        return []


async def warm_up_ivr_prompts(audio_service) -> None:
    """
    Background worker that pre-renders the active dynamic snapshot's greetings
    plus generic system prompts so callers never experience dead air.
    """
    from telephony.ivr_prompts import (
        HUMAN_TRANSFER,
        INVALID_INPUT,
        MAX_RETRIES_EXCEEDED,
        TIMEOUT_PROMPTS,
    )
    from telephony.ivr_session import _tts_output_to_pcm8k

    # Load active dynamic snapshot from DB (auto-syncing from ingested data if present)
    snapshot_prompts: list[str] = []
    try:
        from services.ivr.dynamic_config import load_active_snapshot_for_call
        from storage.database import async_session

        async with async_session() as db_session:
            snap = await load_active_snapshot_for_call(db_session)
            snapshot_prompts = _extract_snapshot_prompts(snap)
    except Exception as exc:
        logger.warning(f"[Audio Cache] Could not load DB snapshot for warmup, using active registry: {exc}")
        snapshot_prompts = persisted_snapshot_prompts()

    prompts_to_warm: list[str] = list(snapshot_prompts)
    prompts_to_warm.extend([
        HUMAN_TRANSFER["en"],
        HUMAN_TRANSFER["hi"],
        HUMAN_TRANSFER["or"],
        INVALID_INPUT["en"],
        TIMEOUT_PROMPTS["en"],
        MAX_RETRIES_EXCEEDED["en"],
        "Do you have another question? You can ask right away, or press 9 to talk to an agent.",
        "Sorry, I could not hear that clearly. Could you please repeat?",
        "You're welcome! Have a wonderful day!",
    ])

    # Deduplicate preserving order
    unique_prompts: list[str] = []
    for p in prompts_to_warm:
        p_clean = (p or "").strip()
        if p_clean and p_clean not in unique_prompts:
            unique_prompts.append(p_clean)

    cached_count = 0
    generated_count = 0

    for prompt in unique_prompts:
        if get_cached_prompt_pcm(prompt) is not None:
            cached_count += 1
            continue

        try:
            logger.info(f"[Audio Cache] Pre-rendering prompt ({len(prompt)} chars): '{prompt[:55]}...'")
            tts_bytes = await audio_service.synthesize(
                text=prompt,
                model="tts-1",
                voice="alloy",
                response_format="wav",
            )
            pcm = _tts_output_to_pcm8k(tts_bytes)
            if pcm:
                store_cached_prompt_pcm(prompt, pcm)
                generated_count += 1
        except Exception as e:
            logger.warning(f"[Audio Cache] Could not pre-render prompt: {e}")

    logger.info(
        f"[Audio Cache] Pre-warming complete: {cached_count} already cached, {generated_count} newly rendered."
    )
