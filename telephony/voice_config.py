"""Centralized language-specific voice configuration for IVR TTS."""

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class VoiceConfig:
    language: str
    provider: str
    voice: str
    rate: str = "+0%"
    pitch: str = "+0Hz"
    fallback_voice: str = "Tara"


VOICE_CONFIGS: Dict[str, VoiceConfig] = {
    "en": VoiceConfig(
        language="en",
        provider="edge_tts",
        voice="en-IN-NeerjaNeural",
        rate="-4%",
        pitch="+0Hz",
        fallback_voice="Tara",
    ),
    "hi": VoiceConfig(
        language="hi",
        provider="edge_tts",
        voice="en-IN-NeerjaNeural",
        rate="-4%",
        pitch="+0Hz",
        fallback_voice="Lekha",
    ),
    "or": VoiceConfig(
        language="or",
        provider="mms_tts",
        voice="facebook/mms-tts-ory",
        rate="+0%",
        pitch="+0Hz",
        fallback_voice="hi-IN-SwaraNeural",
    ),
}


def get_voice_config(language: str, slow: bool = False) -> VoiceConfig:
    """Return the VoiceConfig for a language, optionally slowed down for clarity."""
    lang = language if language in VOICE_CONFIGS else "en"
    cfg = VOICE_CONFIGS[lang]
    if not slow:
        return cfg
    return VoiceConfig(
        language=cfg.language,
        provider=cfg.provider,
        voice=cfg.voice,
        rate="-18%",
        pitch=cfg.pitch,
        fallback_voice=cfg.fallback_voice,
    )
