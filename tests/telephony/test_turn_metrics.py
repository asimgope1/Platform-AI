import logging
import time
from telephony.turn_metrics import TurnMetrics


def test_turn_metrics_completed():
    tm = TurnMetrics(call_uuid="call-1")
    t0 = time.monotonic()
    tm.mark("caller_speech_start", t0)
    tm.mark("caller_speech_end", t0 + 1.2)
    tm.mark("stt_start", t0 + 1.9)
    tm.mark("stt_final", t0 + 2.02)
    tm.mark("intent_detection_start", t0 + 2.02)
    tm.mark("intent_detection_end", t0 + 2.022)
    tm.mark("rag_start", t0 + 2.022)
    tm.mark("rag_end", t0 + 2.057)
    tm.mark("first_sentence_ready", t0 + 2.06)
    tm.mark("tts_start", t0 + 2.06)
    tm.mark("tts_first_audio", t0 + 2.38)
    tm.mark("audiosocket_first_frame", t0 + 2.47)
    tm.mark("response_audio_complete", t0 + 3.5)

    summary = tm.emit_summary(logging.getLogger("test"), status="completed")
    assert summary is not None
    assert summary["event"] == "ivr_turn_metrics"
    assert summary["status"] == "completed"
    assert summary["speech_duration_ms"] == 1200.0
    assert summary["endpointing_silence_wait_ms"] == 700.0
    assert summary["stt_processing_ms"] == 120.0
    assert summary["rag_retrieval_ms"] == 35.0
    assert summary["caller_speech_end_to_first_audio_ms"] == 1270.0
    # Duplicate emission is prevented
    assert tm.emit_summary(logging.getLogger("test")) is None


def test_turn_metrics_interrupted_and_missing_timestamps():
    tm = TurnMetrics(call_uuid="call-2")
    tm.mark("caller_speech_start", 10.0)
    tm.mark("caller_speech_end", 11.0)
    summary = tm.emit_summary(logging.getLogger("test"), status="interrupted")
    assert summary is not None
    assert summary["status"] == "interrupted"
    assert summary["stt_processing_ms"] is None
    assert summary["caller_speech_end_to_first_audio_ms"] is None
