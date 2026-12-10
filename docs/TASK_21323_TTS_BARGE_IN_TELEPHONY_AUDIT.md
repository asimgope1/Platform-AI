# Task 21323 — TTS Streaming, Barge-in & Telephony Reliability Audit

**Date:** 2026-12-08  
**Database:** `ai_platform_test` (working/test DB — not an independently verified production-isolated staging host)  
**Scope:** Speech delivery and telephony reliability only. No changes to retrieval, evidence acceptance, answer grounding, chunking, embeddings, or SLM behaviour.

---

## 1. Existing architecture and speech-path findings

### Call path (traced)

```
Caller SIP → Asterisk/FreePBX
  → AudioSocket (host-side, outside repo; typically :9092)
  → audio_ws_bridge.py (host-side; WS :9093)
  → telephony/pbx_connector.py  (per-UUID IVRCallSession map)
       or api/routes/ivr_websocket.py (/ws/ivr)
  → IVRCallSession
       PCM in → VAD / STT → response_generator (21322 grounding) → TTS
  → sentence stream (telephony/tts_streamer.py) or whole-utterance TTS
  → _stream_pcm_frames → WebSocket binary (s16le mono 8 kHz, 320 B / 20 ms)
  → bridge → Asterisk → caller
```

### Pre-change findings (root causes)

| ID | Finding | Impact |
|---|---|---|
| R1 | Multi-sentence `stream_tts_sentences` path in `_finalize_and_speak` did **not** set `_is_playing` / `_playback_task` | Voice/DTMF barge-in could **not** cancel mid-stream TTS; stale segments could continue |
| R2 | Streaming path `return`ed early after success | Skipped follow-up prompt / closing hangup lifecycle inconsistently vs single-shot path |
| R3 | `_stream_pcm_frames` had no `reply_seq` ownership gate | Late TTS / superseded turns could still emit frames after interrupt |
| R4 | PBX WebSocket disconnect did not systematically `on_call_end` all mapped sessions | Risk of orphaned playback tasks after bridge drop |
| R5 | Turn metrics lacked reply_seq / interruption / first-frame delivery fields required by this task | Incomplete observability |
| R6 | Sentence queue drained leftovers were not explicitly logged on cancel | Silent non-playback of queued segments |

### What already worked (preserved)

- Sentence splitter for EN / HI / Odia (`।`) with abbreviation merge (`Rs.`, `Dr.`, …)
- Bounded producer-consumer queue (`maxsize=2`) with backpressure via blocking `put`
- Per-call `IVRCallSession` + per-UUID `PBXWebSocketAdapter` map
- Task 21319 `reply_seq` bump on barge-in / hangup
- Single-shot playback cancellable via `_playback_task`
- PCM format: s16le mono 8 kHz, 320-byte frames

---

## 2. Root causes identified before changes

Primary defect for this milestone: **streaming TTS was not wired into the barge-in ownership model**. First-frame delivery to the telephony WebSocket *did* occur during streaming (via `send_pcm_fn=_stream_pcm_frames`), but interruption could not stop it. Secondary: missing stale-frame rejection and incomplete disconnect cleanup.

---

## 3. Changed files and exact changes

| File | Change |
|---|---|
| `telephony/tts_streamer.py` | `is_active_fn` stale abort; queue drain on cancel with logged reason; segment gap / cancel latency metrics; out-of-order reject |
| `telephony/ivr_session.py` | Streaming path sets `_playback_task` / `_is_playing` / `_active_playback_reply_seq`; gated send; ownership check in `_stream_pcm_frames`; idempotent `on_call_end`; unified post-stream follow-up path |
| `telephony/turn_metrics.py` | reply_seq, language, TTS provider/voice, segment counts, interruption/cancel timestamps, queue depth, first-frame delivery latency |
| `telephony/pbx_connector.py` | On WS disconnect, call `on_call_end` for every mapped session (idempotent cleanup) |
| `tests/telephony/test_tts_barge_in_telephony_21323.py` | **New** dedicated suite |
| `tests/test_tts_streaming.py` | Added stale `is_active_fn` case |
| `tests/unit/test_ivr_voice_barge_in.py` | Ownership setup for ducking stream; soft-duck amplitude aligned to env thresholds |

**Not changed:** retrieval, evidence acceptance, answer grounding, embeddings, chunking, SLM, corpus.

### Backups / rollback

```text
data/backups/task21323_tts_streamer.py.bak
data/backups/task21323_ivr_session.py.bak
data/backups/task21323_turn_metrics.py.bak
data/backups/task21323_pbx_connector.py.bak
```

Rollback: restore those four files over the current paths. No DB migration; no corpus change.

---

## 4. Streaming implementation and first-frame behaviour

1. Response text → `split_sentences`
2. If ≥2 sentences and no full-utterance cache hit: start TTS on sentence 1 immediately
3. Producer fills bounded queue while consumer calls `_stream_pcm_frames` (actual WS binary frames)
4. Ownership: `_active_playback_reply_seq == conv_state.reply_seq`
5. Metrics: `time_to_first_audio_ms` (provider) vs `time_to_first_frame_ms` (first `send_pcm` / WS path)

**Automated-test verified:** first segment is played before later synthesis completes (`test_first_segment_before_later_synth_completes`).

**Not verified:** warm P95 first playable frame &lt; 2.5 s on live Asterisk + real TTS provider under production-like load.

---

## 5. Barge-in cancellation lifecycle

On interrupt (`voice_barge_in` / `dtmf_keypad` / transcript barge-in):

1. Mark interruption / cancellation metrics  
2. Cancel `_playback_task` (now includes sentence-stream owner)  
3. Clear ducking / preroll  
4. Set `_active_playback_reply_seq = -1`  
5. Bump `reply_seq` (Task 21319)  
6. Clear undelivered pending_info / pending_clarification for current turn  
7. Subsequent `is_active_fn` / ownership checks abort producer and drain unplayed queue segments without send  
8. Mid-stream cancel may emit 40 ms comfort silence **only if** frames were already sent  

Stale late TTS cannot resume after a newer turn owns `reply_seq`.

---

## 6. AudioSocket / WebSocket reliability changes

| Queue | Producer | Consumer | Max | Overflow | Cancel | Cleanup |
|---|---|---|---|---|---|---|
| TTS sentence queue | `_producer` in `stream_tts_sentences` | consumer loop → `send_pcm_fn` | 2 | Block on `put` (backpressure; `queue_block_waits++`) | Cancel producer; drain without send; log `drained_unplayed_segments=N` | End of stream / cancel |
| Session PCM buffer | `on_pcm_frame` | STT flush | Cap `MAX_SPEECH_BYTES` | Flush utterance | Cleared on hangup / non-barge end | `on_call_end` |
| Per-call WS send | `_stream_pcm_frames` | PBX bridge | Real-time paced | N/A (paced 20 ms) | Ownership fail → CancelledError | Session end |

PBX disconnect now ends all mapped sessions. Partial WS JSON is ignored (existing). Binary `PBX\x01+uuid16+pcm` routing unchanged.

---

## 7. Call cleanup and concurrency behaviour

- `on_call_end` is **idempotent** (`_cleanup_done` / `CALL_END` guard)  
- Cancels playback, processing sound, silence/flush tasks; clears buffers; bumps reply_seq; clears dialogue pending state  
- Concurrent isolation: two `IVRCallSession` instances — interrupt/end on A does not stop B (**Automated-test verified**)  
- Shared `ChatOrchestrator` / `AudioService` singletons remain process-scoped; playback state is call-scoped  

**Concurrent-call verified:** simulated two-session unit tests only.  
**Live dual-call on Asterisk:** **Not verified**.

---

## 8. Latency measurements

| Metric | Source | Result |
|---|---|---|
| Streaming first-segment-before-later-synth | Automated mock TTS | Pass (ordering) |
| Warm first-frame P95 &lt; 2.5 s | Live Asterisk + real TTS | **Not measured** (PBX unreachable from this agent environment) |
| Interruption-to-last-stale-frame &lt; 500 ms | Live | **Not measured** |
| Turn metrics schema | Unit | Implemented + automated |

No before/after latency improvement claim is made — measurement conditions for live telephony were unavailable.

---

## 9. Automated tests added and results

### New / updated telephony suite

```text
pytest tests/telephony/test_tts_barge_in_telephony_21323.py \
       tests/test_tts_streaming.py \
       tests/telephony/test_turn_metrics.py \
       tests/unit/test_ivr_voice_barge_in.py -q
→ 28 passed
```

Dedicated 21323 file alone: **14 passed**.

Coverage includes: streaming order, early first segment, failure without deadlock, empty/short text, stale `is_active_fn`, barge-in reply_seq bump, stale PCM reject, late-TTS reject, idempotent cleanup, two-call isolation, simultaneous streams, metrics fields, synthetic PCM frame format.

All of the above are **Automated-test verified** (mocked WS / mock TTS). They are **not** live-call verified.

---

## 10. Regression results for Tasks 21317–21322

| Suite | Result |
|---|---|
| Source isolation / SLM exclusion (`test_slm_source_isolation` + baseline exclude) | Pass (in combined 47) |
| Retrieval evidence 21320 unit tests | Pass |
| **21320 retrieval benchmark** | **73/73** |
| STT compound 21321 | Pass |
| Conversation state 21319 | Pass (in combined 45) |
| Answer abstention 21322 | **28 passed** |

Protected behaviours unchanged: evidence acceptance, abstention policy, ranking, embeddings, chunks.

---

## 11. Audio-level validation results

| Check | Status |
|---|---|
| Synthetic PCM: 8 kHz mono s16le, 320-byte framing, int16 bounds | **Audio-level verified** (synthetic only) |
| Real edge-tts / MMS Odia waveform inspection on wire | **Not verified** |
| Audible gap / clipping / multilingual intelligibility on handset | **Not verified** |

---

## 12. Live-call validation results

PBX WebSocket `192.168.1.133:9093` and AudioSocket `:9092` were **not reachable** from this execution environment (`Operation not permitted` / no route). Local app port `8000` was not listening.

| Scenario | Status |
|---|---|
| EN / HI / Odia live question-response | **Not verified** |
| Long streaming response | **Not verified** |
| Caller interruption during speech | **Not verified** |
| Follow-up after interruption | **Not verified** |
| Hang-up during TTS | **Not verified** |
| TTS provider failure on live call | **Not verified** |
| Two simultaneous live calls | **Not verified** |

Do **not** treat mocked AudioSocket traffic as live-call validation.

---

## 13. Known limitations and unresolved defects

1. Live Asterisk / softphone / real TTS provider validation still outstanding.  
2. Warm first-frame P95 and interrupt-to-last-frame latency targets not measured under real network conditions.  
3. Voice barge-in remains env-gated (`IVR_VOICE_BARGE_IN_ENABLED`, default often false due to AEC/echo); DTMF barge-in remains the reliable interrupt path.  
4. Claim-level answer validation remains **context-level** (Task 21322) — unchanged and must stay visible in release reporting.  
5. External `audio_ws_bridge.py` on the PBX host is outside this repository; framing assumptions are verified only against the adapter contract.  
6. `ai_platform_test` is the working DB, not a separately proven production-isolated staging host.

---

## 14. Backup and rollback instructions

1. Stop the IVR process if running.  
2. Restore:
   - `cp data/backups/task21323_tts_streamer.py.bak telephony/tts_streamer.py`
   - `cp data/backups/task21323_ivr_session.py.bak telephony/ivr_session.py`
   - `cp data/backups/task21323_turn_metrics.py.bak telephony/turn_metrics.py`
   - `cp data/backups/task21323_pbx_connector.py.bak telephony/pbx_connector.py`
3. Re-run `pytest tests/telephony/test_tts_barge_in_telephony_21323.py tests/unit/test_ivr_voice_barge_in.py -q`  
4. No database rollback required.

---

## 15. Verification classification

| Label | Status |
|---|---|
| Implemented | **Yes** |
| Automated-test verified | **Yes** (28 telephony-related; 21322=28; 21320 benchmark 73/73) |
| Audio-level verified | **Partial** — synthetic PCM only |
| Live-call verified | **Not verified** |
| Concurrent-call verified | **Partial** — simulated dual session only |
| Performance measured | **Partial** — ordering/instrumentation only; no live P95 |
| Corpus isolation | **Verified** — 24 guide chunks, 31 voice excluded, pages 1–13 |
| Production readiness | **Not claimed** |

---

## Corpus / source-isolation verification (pre/post)

| Check | Result |
|---|---|
| Guide PDF chunks | **24** (`a360feef-…`) |
| Voice-call records | **31** (`07d6f8d5-…`) excluded from factual retrieval |
| Distinct guide pages | **13** (1–13) |
| Unintended corpus mutation | **None** |

---

## Recommendation for Task 21324

**GO for Task 21324 — offline / integration end-to-end regression milestone.**

Rationale: sentence-level delivery, stale-audio rejection, turn sequencing via `reply_seq`, call cleanup, simulated concurrency isolation, and full 21317–21322 regressions (including **73/73**) are in place.

**Not a GO for production release.** Remaining live-call gates before any production claim:

1. Live EN / HI / Odia calls with recorded UUIDs and logs  
2. Interrupt during multi-sentence TTS with measured interrupt→last-frame latency  
3. Hang-up during TTS cleanup confirmation  
4. Dual concurrent live calls with no cross-talk  
5. Real TTS first-frame latency under warm conditions  
6. Independently verified production-isolated staging host (separate from `ai_platform_test` naming alone)

---

## Honesty note (carry forward from 21322)

Answer grounding remains **context-level**, not independent verification of every spoken sentence. Offline/automated telephony tests are not evidence of successful live calls.
