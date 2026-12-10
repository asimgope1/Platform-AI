import asyncio
import pytest
from telephony.streaming_stt import PartialTranscriptTracker


@pytest.mark.asyncio
async def test_partial_transcript_tracker_schedules_and_resets():
    tracker = PartialTranscriptTracker(min_new_bytes=100)

    async def fake_stt(pcm: bytes) -> str:
        return f"partial-{len(pcm)}"

    # Too small -> not scheduled
    tracker.maybe_schedule(b"x" * 50, fake_stt)
    await asyncio.sleep(0.01)
    assert tracker.partial_text == ""

    # Large enough -> scheduled
    tracker.maybe_schedule(b"x" * 120, fake_stt)
    await asyncio.sleep(0.02)
    assert tracker.partial_text == "partial-120"
    assert tracker.last_partial_ts is not None

    tracker.reset()
    assert tracker.partial_text == ""
    assert tracker.last_partial_bytes == 0
