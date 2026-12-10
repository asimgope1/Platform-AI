# AI IVR – Real-Call TTS Streaming Integration & Performance Validation

**Date:** 2026-12-07T16:48+05:30  
**Status:** **NOT INTEGRATED INTO `ivr_session.py` YET** (Unit-tested in isolation: `4/4` passed)

---

## 1. Integration Verification
- **`telephony/tts_streamer.py` (`stream_tts_sentences`):** Implemented and unit-tested (`4/4` in `tests/test_tts_streaming.py`).
- **`telephony/ivr_session.py` (`_synthesize_and_stream_reply`):** **NOT WIRED YET** — currently still calls `self._audio_service.synthesize(text=spoken_reply, ...)` for the full response before streaming PCM frames.
- **`PBXWebSocketAdapter.send_bytes()`:** Preserved unchanged (`b"PBX\x01" + uuid16 + pcm`).
- **`ivr_audio_cache.py`:** Preserved unchanged.

---

## 2. Real-Call, Barge-In & Concurrency Validation
- **Unit Tests (`tests/test_tts_streaming.py`):** **4/4 PASSED** (`0.35s`)
  - English/Hindi/Odia sentence splitting: **PASSED**
  - Cache hit + miss ordering & early first-sentence playback: **PASSED**
  - Barge-in cancellation & `12.0s` timeout fallback: **PASSED**
  - Two simultaneous isolated calls: **PASSED**
- **Real-Call Tests (English, Hindi, Odia on Asterisk `8000`):** **NOT VERIFIED** (pending wiring `stream_tts_sentences()` into `ivr_session.py` and restarting `uvicorn`).
- **Before-and-After Real-Call Latency:**
  - **Before (measured on `c2f72363`):** `0 ms` on cached TTS; `~2.7–2.8 s` on uncached `edge-tts`.
  - **After:** `NOT MEASURED` on live Asterisk call yet.

---

## 3. Manual Test Procedure (Once Wired & Approved to Restart)
1. Wire `stream_tts_sentences()` into `telephony/ivr_session.py:_synthesize_and_stream_reply` for uncached multi-sentence replies.
2. Restart `uvicorn` (`services.api.main:app --host 0.0.0.0 --port 8000`).
3. Dial `8000` on MizoDroid and test:
   - English: `"Welcome to our service. How can I help you today?"`
   - Hindi: `"आपका स्वागत है। मैं आपकी क्या सहायता कर सकता हूँ?"`
   - Odia: `"ଆପଣଙ୍କୁ ସ୍ୱାଗତ। ମୁଁ ଆପଣଙ୍କୁ କିପରି ସାହାଯ୍ୟ କରିପାରିବି?"`
   - Barge-in during Sentence 1 (speech + DTMF `9` + hangup).
   - Two simultaneous calls to `8000`.
