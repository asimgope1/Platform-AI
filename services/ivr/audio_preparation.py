"""Phase 13 Step 3: Asynchronous Multilingual IVR Audio Preparation & Validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

from services.ivr.dynamic_config import IVRConfigSnapshot, SUPPORTED_LANGUAGES
from telephony.ivr_audio_cache import get_cached_prompt_pcm, store_cached_prompt_pcm


def is_valid_pcm_s16le(pcm: Optional[bytes]) -> bool:
    """Verify non-empty 16-bit signed little-endian PCM (even byte length, >= 32 bytes)."""
    return bool(pcm) and len(pcm) >= 32 and (len(pcm) % 2 == 0)


@dataclass
class AudioPrepResult:
    version_id: str
    ready: bool
    per_language_status: dict[str, str] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


async def prepare_ivr_config_audio(
    cfg: IVRConfigSnapshot,
    tts_fn: Callable[[str, str], Optional[bytes]],
) -> AudioPrepResult:
    """Asynchronously generate, validate, and cache en/hi/or prompts for a draft config."""
    per_lang: dict[str, str] = {}
    errors: list[str] = []

    for lang in SUPPORTED_LANGUAGES:
        prompt = (cfg.service_menus.get(lang) or "").strip()
        if not prompt:
            per_lang[lang] = "failed"
            errors.append(f"Missing prompt text for '{lang}'")
            continue

        cached = get_cached_prompt_pcm(prompt)
        if is_valid_pcm_s16le(cached):
            per_lang[lang] = "cached"
            continue

        try:
            pcm = tts_fn(prompt, lang)
        except Exception as exc:
            per_lang[lang] = "failed"
            errors.append(f"TTS error for '{lang}': {exc}")
            continue

        if not is_valid_pcm_s16le(pcm):
            per_lang[lang] = "failed"
            errors.append(f"Invalid or empty PCM for '{lang}'")
            continue

        try:
            store_cached_prompt_pcm(prompt, pcm)
            per_lang[lang] = "verified"
        except Exception as exc:
            per_lang[lang] = "failed"
            errors.append(f"Cache write failed for '{lang}': {exc}")

    ready = len(errors) == 0 and all(
        per_lang.get(l) in ("verified", "cached") for l in SUPPORTED_LANGUAGES
    )
    cfg.audio_status = "verified" if ready else "failed"
    if ready:
        cfg.status = "ready"
    else:
        cfg.status = "failed"
        cfg.validation_errors.extend(errors)

    return AudioPrepResult(
        version_id=cfg.version_id,
        ready=ready,
        per_language_status=per_lang,
        errors=errors,
    )
