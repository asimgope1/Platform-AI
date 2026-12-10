# AI IVR – Complete System Performance & Runtime Audit

**Audit Timestamp:** 2026-12-07T16:40+05:30  
**Target Workspace:** `/Users/asimgope/.gemini/antigravity-ide/scratch/ai-platform`  
**Note:** No code or database records were modified during this audit. All values below are directly observed from live runtime, logs, and benchmarks; unmeasured items are marked `NOT MEASURED`.

---

## A. Current Architecture

```
Caller (SIP / MizoDroid ext 8000)
  │
  ▼
Asterisk / FreePBX (192.168.1.133)
  │  ├─ AudioSocket (127.0.0.1:9092, 8kHz pcm_s16le, multi-call framed)
  │  └─ ARI (http://127.0.0.1:8088)
  ▼
audio_ws_bridge.py (192.168.1.133:9093, WebSocket)
  │  PBX\x01 + uuid16 + pcm (binary) & JSON events (call_start, dtmf, call_end)
  ▼
FastAPI + Uvicorn (192.168.1.111 / 0.0.0.0:8000)
  ├─ telephony/pbx_connector.py + pbx_ws_adapter.py (per-call UUID map)
  ├─ telephony/ivr_session.py (VAD, barge-in, DTMF state machine)
  ├─ providers/speech_to_text/whisper_local.py (openai/whisper-base on CPU)
  ├─ services/conversation/response_generator.py (CAG + pgvector RAG + compound)
  ├─ providers/embeddings/ (intfloat/multilingual-e5-base, 768-dim)
  ├─ PostgreSQL + pgvector (localhost:5432, ai_platform_test)
  ├─ Ollama LLM (192.168.1.110:11434, v0.40.18, qwen3:1.7b)
  └─ TTS (edge-tts / mms-tts-ory + data/tts_cache/ PCM cache)
```

---

## B. Component Status

| Component | Status | File / Module | Endpoint / Model | Notes |
|---|---|---|---|---|
| **Asterisk / FreePBX** | **WORKING** | `192.168.1.133` | PJSIP `100`, `200`, `300` | `0` active calls, `24` processed |
| **AudioSocket + WS Bridge** | **WORKING** | `/opt/pbx-ai/audio_ws_bridge.py` | `ws://192.168.1.133:9093` | Multi-call `PBX\x01 + uuid16 + pcm` |
| **FastAPI / Uvicorn** | **WORKING** | `services/api/main.py` | `0.0.0.0:8000` | `GET /` `0.6–2.4 ms` (`HTTP 403`) |
| **PBX Connector (Multi-call)** | **WORKING** | `telephony/pbx_connector.py` | `ws://192.168.1.133:9093` | Per-call `PBXWebSocketAdapter` |
| **VAD & Barge-in** | **WORKING** | `telephony/ivr_session.py` | `SILENCE_GAP=0.70s` | `BARGE_IN_RMS=1400.0` |
| **Whisper STT** | **WORKING** | `providers/speech_to_text/whisper_local.py` | `openai/whisper-base` | Non-streaming, CPU |
| **PostgreSQL + pgvector** | **WORKING** | `storage/database.py` | `localhost:5432` | `ai_platform_test`, `768`-dim |
| **Ollama LLM** | **WORKING** | `config/providers.yaml` | `192.168.1.110:11434` | `v0.40.18`, requires `NO_PROXY` |
| **TTS Engine** | **WORKING** | `telephony/ivr_session.py` | `edge-tts` / `mms-tts-ory` | `0 ms` on cached prompts |
| **Call Transfer (DTMF 9)** | **PARTIALLY WORKING** | `audio_ws_bridge.py` + `ivr_session.py` | ARI `8088` | Bridge patched on disk; old process needs restart |

---

## C. Hardware & Resource Utilization

- **Local AI Host (Mac):** Apple M1, `8` cores, `8.0 GB` Total RAM, Disk `/` `228 Gi` (`6.2 Gi` free, `65%` used), `Python 3.13.7`.
- **Inference Mode:** CPU-based for local Whisper STT (`openai/whisper-base`) and `SentenceTransformer` (`intfloat/multilingual-e5-base`); remote HTTP inference for Ollama (`192.168.1.110:11434`, `v0.40.18`).
- **Top Local Processes:** Cursor Renderer (`268.8%` CPU, `5.6%` RAM), Antigravity IDE (`63.5%` CPU, `3.7%` RAM), Extension Host (`45.8%` CPU, `2.7%` RAM).
- **Memory Pressure:** With `8.0 GB` RAM on the Mac and model swapping on `192.168.1.110`, pinning a single Ollama model (`keep_alive: -1`) is required to avoid 4–5s load penalties and timeouts.

---

## D. Model Performance Benchmarking (5 Runs Each, Warmed, `think: false`)

| Model | Median Total | p95 Total | Median Load | Prompt tok/s | Gen tok/s | JSON OK |
|---|---:|---:|---:|---:|---:|---|
| **`qwen3:1.7b`** | **`2.510 s`** | **`2.675 s`** | `0.012 s` | `675.6` | **`18.1`** | `True` |
| `gemma2:2b` | `2.819 s` | `3.224 s` | `0.014 s` | `222.9` | `15.9` | `True` |
| `qwen3.5:0.8b` | `3.030 s` | `3.321 s` | `0.010 s` | `450.5` | `17.7` | `True` |
| `qwen3.5:2b` | `4.471 s` | `4.716 s` | `0.011 s` | `256.5` | `12.2` | `True` |
| `gemma4:latest` | `> 45 s` (timed out) | — | — | — | — | — |

- **Time to First Token (TTFT):** `NOT MEASURED` separately (non-streaming `/api/generate` used for 5-run median/p95).

---

## E. Whisper STT, RAG & TTS Performance

- **Whisper STT (`openai/whisper-base`, CPU, non-streaming):**
  - Observed live call (`9,920 ms` audio): **`0.71 s`** (`RTF = 0.072`, well below `1.0`).
  - Previous `openai/whisper-small` (`~9,740 ms` audio): **`9.86–13.13 s`** (`RTF = 1.01–1.35`).
- **RAG (`intfloat/multilingual-e5-base`, `768`-dim + `pgvector`):**
  - Embedder cold load: `9.04 s` (pre-warmed at startup).
  - Embedding generation: `2,235.7 ms` (uncached cold call) / `~46 ms` warm.
  - `pgvector` top-4 search: `350.6 ms`.
- **TTS (`edge-tts` / `mms-tts-ory` + `data/tts_cache/`):**
  - Cached prompt: **`0 ms`** (`Instant TTS Cache Hit`).
  - Uncached synthesis: **`~1.8–3.3 s`** (complete audio generated before streaming).
- **End-to-End Caller-Perceived Latency (Observed Live Call `c2f72363`):**
  - `VAD (0.70s)` + `Whisper base (0.71s)` + `RAG/Reply (7–46 ms)` + `Cached TTS (0 ms)` = **`~1.5–2.0 s`** after speech ends (uncached TTS adds `~2–3 s`).

---

## F. Bottleneck Analysis (Ranked by Impact)

1. **Uncached TTS Synthesis (`1.8–3.3 s`):** Complete audio is generated before playback starts.
2. **Ollama `192.168.1.110` Generation Speed (`2.5–4.5 s`):** CPU/limited-VRAM inference at `12–18 tok/s`, plus `4–5 s` swap penalty if multiple models are loaded.
3. **Whisper STT Accuracy vs. Speed Trade-off:** `whisper-base` (`0.71 s`) occasionally mishears Indian proper nouns (e.g., `"Subhadra"` → `"subadrice"`).
4. **Embedding Generation on Unwarmed Calls (`2.2 s`):** `multilingual-e5-base` on CPU.
5. **Sequential Pipeline Execution:** STT → RAG/LLM → TTS run sequentially rather than streaming TTS sentence-by-sentence.

---

## G. Model Comparison & Prioritized Action Plan

- **Fastest & Best Balance:** **`qwen3:1.7b`** (`think: false`, `2.510 s` median, `18.1 tok/s`, `675.6` prompt tok/s, `json_ok=True`).
- **Baseline:** `gemma2:2b` (`2.819 s` median, `15.9 tok/s`).
- **Avoid for Real-Time IVR:** `gemma4:latest` (too slow / timed out on current hardware).

### Action Plan
- **P0 (Critical):** Restart `audio_ws_bridge.py` on `192.168.1.133` so the patched ARI `transfer` handler (`PJSIP/` channel lookup) is active in memory.
- **P1 (High Impact):** Keep `qwen3:1.7b` pinned (`keep_alive: -1`, `think: false`) and pre-warm top FAQ TTS audio into `data/tts_cache/`.
- **P2 (Optimization):** Add sentence-level TTS streaming and normalize common Whisper proper-noun variants.
- **P3 (Future):** Move Whisper STT + Ollama to a dedicated GPU host for `< 500 ms` LLM + STT and `100+` concurrent sessions.
