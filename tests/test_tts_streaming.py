"""Tests for Sentence-Level Streaming TTS (producer-consumer, cache, barge-in, concurrency)."""

import asyncio

import pytest

from telephony.tts_streamer import split_sentences, stream_tts_sentences


def test_split_sentences_en_hi_or_and_abbreviations():
    en = split_sentences("Rs. 2,50,000 is the limit. Apply at Jana Seva Kendra.")
    assert en == ["Rs. 2,50,000 is the limit.", "Apply at Jana Seva Kendra."]

    hi = split_sentences("सुभद्रा योजना ओडिशा की महिलाओं के लिए है। आप ऑनलाइन आवेदन कर सकते हैं।")
    assert len(hi) == 2

    od = split_sentences("ସୁଭଦ୍ରା ଯୋଜନା ଓଡ଼ିଶାର ମହିଳାଙ୍କ ପାଇଁ। ଆପଣ ଅନଲାଇନରେ ଆବେଦନ କରିପାରିବେ।")
    assert len(od) == 2


@pytest.mark.asyncio
async def test_streaming_order_cache_and_first_sentence_early_playback():
    played: list[bytes] = []
    cache: dict[str, bytes] = {"Sentence one.": b"\x00\x01" * 320}

    async def fake_synth(s: str) -> bytes:
        await asyncio.sleep(0.05)
        return s.encode()

    def fake_pcm(raw: bytes) -> bytes:
        return b"\x02\x03" * 320

    async def fake_send(pcm: bytes) -> None:
        played.append(pcm)

    metrics = await stream_tts_sentences(
        text="Sentence one. Sentence two.",
        synthesize_fn=fake_synth,
        to_pcm8k_fn=fake_pcm,
        send_pcm_fn=fake_send,
        cache_get_fn=cache.get,
        cache_put_fn=cache.__setitem__,
    )
    assert metrics.sentences_total == 2
    assert metrics.sentences_streamed == 2
    assert metrics.cache_hits == 1
    assert len(played) == 2
    assert "Sentence two." in cache


@pytest.mark.asyncio
async def test_barge_in_cancellation_and_timeout():
    async def slow_synth(s: str) -> bytes:
        await asyncio.sleep(2.0)
        return b"wav"

    async def fake_send(pcm: bytes) -> None:
        pass

    # Timeout fallback
    m_timeout = await stream_tts_sentences(
        text="First sentence.",
        synthesize_fn=slow_synth,
        to_pcm8k_fn=lambda b: b,
        send_pcm_fn=fake_send,
        timeout_seconds=0.05,
    )
    assert len(m_timeout.errors) == 1
    assert m_timeout.sentences_streamed == 0

    # Immediate cancellation (barge-in)
    task = asyncio.create_task(
        stream_tts_sentences(
            text="First sentence. Second sentence.",
            synthesize_fn=slow_synth,
            to_pcm8k_fn=lambda b: b,
            send_pcm_fn=fake_send,
        )
    )
    await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_is_active_fn_stale_rejection():
    active = True
    played = []

    async def synth(s: str) -> bytes:
        await asyncio.sleep(0.03)
        return s.encode()

    async def send(pcm: bytes) -> None:
        nonlocal active
        played.append(pcm)
        active = False

    m = await stream_tts_sentences(
        text="Keep this. Drop this.",
        synthesize_fn=synth,
        to_pcm8k_fn=lambda b: b,
        send_pcm_fn=send,
        is_active_fn=lambda: active,
    )
    assert m.cancelled or m.stale_rejected
    assert len(played) <= 1


@pytest.mark.asyncio
async def test_two_simultaneous_calls_isolated():
    out_a, out_b = [], []

    async def synth(s: str) -> bytes:
        await asyncio.sleep(0.01)
        return s.encode()

    m_a, m_b = await asyncio.gather(
        stream_tts_sentences(
            text="Call A one. Call A two.",
            synthesize_fn=synth,
            to_pcm8k_fn=lambda b: b,
            send_pcm_fn=lambda p: asyncio.sleep(0, result=out_a.append(p)),
        ),
        stream_tts_sentences(
            text="Call B one. Call B two.",
            synthesize_fn=synth,
            to_pcm8k_fn=lambda b: b,
            send_pcm_fn=lambda p: asyncio.sleep(0, result=out_b.append(p)),
        ),
    )
    assert m_a.sentences_streamed == 2 and m_b.sentences_streamed == 2
    assert out_a == [b"Call A one.", b"Call A two."]
    assert out_b == [b"Call B one.", b"Call B two."]
