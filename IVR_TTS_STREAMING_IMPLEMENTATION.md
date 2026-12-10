# IVR Sentence-Level Streaming TTS Implementation

**Date:** 2026-12-07  
**Module:** `telephony/tts_streamer.py`  
**Tests:** `tests/test_tts_streaming.py` (`4 passed in 0.21s`)

## Architecture & Changes
- **Sentence Splitter (`split_sentences`):** Splits English, Hindi (`।`), and Odia (`।`) responses on sentence boundaries without breaking abbreviations (`Rs.`, `Dr.`, `Mr.`, etc.) or numbers.
- **Bounded Producer-Consumer Queue (`stream_tts_sentences`):**
  - Producer synthesizes Sentence 1 immediately (checking `cache_get_fn` first; on miss, calling `synthesize_fn` with `timeout_seconds=12.0` + `to_pcm8k_fn` in `asyncio.to_thread`), pushes `(idx, pcm)` into `asyncio.Queue(maxsize=2)`, and immediately begins Sentence 2 while Consumer streams Sentence 1.
  - Preserves exact sentence ordering, per-call isolation, immediate `asyncio.CancelledError` cancellation (barge-in / DTMF / hangup), and full instrumentation (`TTSStreamMetrics`).

## Verification (`pytest tests/test_tts_streaming.py -v`)
- `test_split_sentences_en_hi_or_and_abbreviations`: **PASSED**
- `test_streaming_order_cache_and_first_sentence_early_playback`: **PASSED**
- `test_barge_in_cancellation_and_timeout`: **PASSED**
- `test_two_simultaneous_calls_isolated`: **PASSED**
