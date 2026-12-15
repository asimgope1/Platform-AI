import json
import threading
from telephony.turn_latency_telemetry import TurnLatencyTracker


def test_stage_duration_calculations(tmp_path):
    out = tmp_path / "turn_latency.jsonl"
    t = TurnLatencyTracker(call_id="c1", turn_id="c1:1", language="en", output_path=out)
    base = 1_000_000_000
    t.mark("vad_utterance_complete", base)
    t.mark("audio_enhancement_complete", base + 10_000_000)          # +10ms
    t.mark("whisper_stt_complete", base + 110_000_000)               # +100ms
    t.mark("conversation_intelligence_complete", base + 130_000_000) # +20ms
    t.mark("response_generation_start", base + 130_000_000)
    t.mark("stt_normalization_start", base + 130_000_000)
    t.mark("stt_normalization_complete_or_bypass", base + 135_000_000) # +5ms
    t.mark("response_generation_complete", base + 185_000_000)       # +55ms
    t.mark("first_tts_sentence_complete", base + 285_000_000)        # +100ms
    t.mark("first_pcm_frame_sent", base + 290_000_000)               # +5ms
    t.set_metadata(
        response_path="slm_mini_ivr",
        tts_cache_hit=False,
        normalization_attempted=False,
        normalization_skipped_reason="clean_high_confidence",
        normalization_latency_ms=0.0,
        multi_sentence=True,
    )
    rec = t.finalize(status="complete")
    assert rec["end_of_speech_to_first_pcm_ms"] == 290.0
    assert rec["stt_duration_ms"] == 100.0
    assert rec["intelligence_duration_ms"] == 20.0
    assert rec["normalization_duration_ms"] == 5.0
    assert rec["response_generation_duration_ms"] == 55.0
    assert rec["first_tts_sentence_duration_ms"] == 100.0
    assert rec["first_pcm_delivery_ms"] == 5.0
    assert rec["multi_sentence"] is True
    assert out.exists()


def test_interrupted_turn_handles_missing_stages(tmp_path):
    out = tmp_path / "turn_latency.jsonl"
    t = TurnLatencyTracker(call_id="c2", turn_id="c2:1", language="hi", output_path=out)
    t.mark("vad_utterance_complete", 1_000_000_000)
    t.mark("whisper_stt_complete", 1_050_000_000)
    rec = t.finalize(status="interrupted")
    assert rec["status"] == "interrupted"
    assert rec["end_of_speech_to_first_pcm_ms"] is None
    assert rec["stt_duration_ms"] == 50.0


def test_cached_tts_and_first_pcm_before_full_tts(tmp_path):
    out = tmp_path / "turn_latency.jsonl"
    t = TurnLatencyTracker(call_id="c3", turn_id="c3:1", language="or", output_path=out)
    t.mark("vad_utterance_complete", 1_000_000_000)
    t.mark("response_generation_complete", 1_010_000_000)
    t.mark("first_tts_sentence_complete", 1_012_000_000)
    t.mark("first_pcm_frame_sent", 1_013_000_000)
    t.set_metadata(tts_cache_hit=True, response_path="answer_cache")
    rec = t.finalize()
    assert rec["tts_cache_hit"] is True
    assert rec["first_tts_sentence_duration_ms"] == 2.0
    assert rec["first_pcm_delivery_ms"] == 1.0


def test_concurrent_calls_and_turns_write_valid_jsonl(tmp_path):
    out = tmp_path / "turn_latency.jsonl"

    def worker(i: int):
        t = TurnLatencyTracker(call_id=f"call-{i}", turn_id=f"call-{i}:1", language="en", output_path=out)
        t.mark("vad_utterance_complete", 1_000_000_000)
        t.mark("first_pcm_frame_sent", 1_020_000_000)
        t.finalize()

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(10)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 10
    parsed = [json.loads(line) for line in lines]
    assert len({p["call_id"] for p in parsed}) == 10


def test_idempotent_finalize_writes_exactly_one_record(tmp_path):
    out = tmp_path / "turn_latency.jsonl"
    t = TurnLatencyTracker(call_id="c4", turn_id="c4:1", language="en", output_path=out)
    t.mark("vad_utterance_complete", 1_000_000_000)
    t.mark("first_pcm_frame_sent", 1_050_000_000)
    t.finalize(status="complete")
    t.finalize(status="interrupted")
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["status"] == "complete"


def test_old_turn_tracker_isolated_from_new_turn(tmp_path):
    out = tmp_path / "turn_latency.jsonl"
    t1 = TurnLatencyTracker(call_id="c5", turn_id="c5:1", language="en", output_path=out)
    t2 = TurnLatencyTracker(call_id="c5", turn_id="c5:2", language="en", output_path=out)
    t1.mark("vad_utterance_complete", 1_000_000_000)
    t2.mark("vad_utterance_complete", 2_000_000_000)
    t1.finalize(status="interrupted")
    t2.mark("first_pcm_frame_sent", 2_040_000_000)
    t2.finalize(status="complete")
    lines = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    assert lines[0]["turn_id"] == "c5:1" and lines[0]["status"] == "interrupted"
    assert lines[1]["turn_id"] == "c5:2" and lines[1]["status"] == "complete"
    assert lines[1]["end_of_speech_to_first_pcm_ms"] == 40.0


def test_direct_menu_response_uses_ai_response_ready(tmp_path):
    out = tmp_path / "turn_latency.jsonl"
    t = TurnLatencyTracker(call_id="c6", turn_id="c6:1", language="en", output_path=out)
    t.mark("vad_utterance_complete", 1_000_000_000)
    t.mark("ai_response_ready", 1_015_000_000)
    t.mark("first_tts_sentence_complete", 1_045_000_000)
    t.mark("first_pcm_frame_sent", 1_046_000_000)
    rec = t.finalize(status="complete")
    assert rec["response_generation_duration_ms"] is None
    assert rec["first_tts_sentence_duration_ms"] == 30.0
    assert rec["first_pcm_delivery_ms"] == 1.0
    assert rec["end_of_speech_to_first_pcm_ms"] == 46.0
