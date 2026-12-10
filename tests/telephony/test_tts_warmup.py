import pytest
from telephony import tts_warmup


def test_collect_static_prompts_has_all_languages():
    prompts = tts_warmup._collect_static_prompts()
    langs = {lang for lang, _ in prompts}
    assert langs == {"en", "hi", "or"}
    assert 12 <= len(prompts) <= 20


@pytest.mark.asyncio
async def test_prewarm_idempotency(monkeypatch):
    monkeypatch.setattr(tts_warmup, "_PREWARM_STARTED", True)
    res = await tts_warmup.prewarm_static_ivr_prompts()
    assert res == {"skipped": True, "reason": "already_started"}
