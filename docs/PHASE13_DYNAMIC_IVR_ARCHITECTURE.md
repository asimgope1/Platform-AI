# Phase 13 — Dynamic IVR Configuration Architecture

## 1. Overview
The IVR menu logic lives in FastAPI (`services/ivr/dynamic_config.py`), not in Asterisk dialplans. Each `IVRSession` snapshots `ivr_config_registry.get_active()` at `call_start` so active calls never switch menus mid-call, while new calls pick up newly activated versions.

## 2. Lifecycle
`draft → validating → audio_generating → ready → active → superseded` (or `failed` on TTS/validation error, leaving the active version untouched).

## 3. DTMF & Audio Safety
- Reserved digits: `0` (agent transfer), `9` (repeat menu), `*`, `#`.
- Deterministic allocation assigns free digits `1`–`8` without overwriting existing services.
- Audio must be non-empty PCM for all supported languages (`en`, `hi`, `or`) before activation is permitted.
