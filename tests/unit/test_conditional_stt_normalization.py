import pytest
from unittest.mock import AsyncMock, patch

import services.conversation.response_generator as rg


@pytest.fixture(autouse=True)
def _reset_ollama_backoff(monkeypatch):
    monkeypatch.setattr(rg, "_OLLAMA_UNREACHABLE_UNTIL", 0.0)
    monkeypatch.setenv("IVR_OLLAMA_NORMALIZE_ENABLED", "true")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text,lang",
    [
        ("How can I apply for a residence certificate?", "en"),
        ("निवास प्रमाण पत्र के लिए कैसे आवेदन करें?", "hi"),
        ("ରେସିଡେନ୍ସ ସାର୍ଟିଫିକେଟ୍ ପାଇଁ କିପରି ଆବେଦନ କରିବି?", "or"),
    ],
)
async def test_clean_high_confidence_bypasses_ollama(text, lang):
    telemetry = {}
    with patch("providers.chat.ollama_native.ollama_chat", new=AsyncMock()) as mock_chat:
        out = await rg.normalize_stt_with_ollama(
            text, language=lang, transcript_confidence=0.85, telemetry=telemetry
        )
    assert out == text
    mock_chat.assert_not_called()
    assert telemetry["normalization_attempted"] is False
    assert telemetry["normalization_skipped_reason"] == "clean_high_confidence"


@pytest.mark.asyncio
async def test_missing_confidence_invokes_ollama():
    telemetry = {}
    with patch(
        "providers.chat.ollama_native.ollama_chat",
        new=AsyncMock(return_value="How to apply for Subhadra Yojana?"),
    ) as mock_chat:
        out = await rg.normalize_stt_with_ollama(
            "How to apply for Suvadra Ujna?",
            language="en",
            transcript_confidence=None,
            telemetry=telemetry,
        )
    mock_chat.assert_called_once()
    assert out == "How to apply for Subhadra Yojana?"
    assert telemetry["normalization_attempted"] is True
    assert telemetry["normalization_changed"] is True
    assert telemetry["normalization_validation_failed"] is False


@pytest.mark.asyncio
async def test_garbled_stt_invokes_ollama_even_with_high_confidence():
    telemetry = {}
    with patch(
        "providers.chat.ollama_native.ollama_chat",
        new=AsyncMock(return_value="What is the fee?"),
    ) as mock_chat:
        out = await rg.normalize_stt_with_ollama(
            "???", language="en", transcript_confidence=0.95, telemetry=telemetry
        )
    mock_chat.assert_called_once()
    assert out == "What is the fee?"
    assert telemetry["normalization_attempted"] is True


@pytest.mark.asyncio
async def test_validation_preserves_original_on_empty_or_truncated():
    telemetry = {}
    with patch("providers.chat.ollama_native.ollama_chat", new=AsyncMock(return_value="ok")):
        out = await rg.normalize_stt_with_ollama(
            "How do I apply for a Bonafide certificate?",
            language="en",
            transcript_confidence=0.5,
            telemetry=telemetry,
        )
    assert out == "How do I apply for a Bonafide certificate?"
    assert telemetry["normalization_validation_failed"] is True


@pytest.mark.asyncio
async def test_validation_preserves_protected_entities():
    telemetry = {}
    orig = "Check status for PAN ABCDE1234F and Bonafide certificate"
    with patch(
        "providers.chat.ollama_native.ollama_chat",
        new=AsyncMock(return_value="Check status for card and certificate"),
    ):
        out = await rg.normalize_stt_with_ollama(
            orig, language="en", transcript_confidence=0.6, telemetry=telemetry
        )
    assert out == orig
    assert telemetry["normalization_validation_failed"] is True
    assert telemetry["normalization_skipped_reason"].startswith(("protected_entity_changed", "protected_number_changed"))


@pytest.mark.asyncio
async def test_ollama_error_sets_backoff_and_returns_original():
    telemetry = {}
    with patch(
        "providers.chat.ollama_native.ollama_chat",
        new=AsyncMock(side_effect=TimeoutError("timed out")),
    ):
        out = await rg.normalize_stt_with_ollama(
            "Where to apply?", language="en", transcript_confidence=0.5, telemetry=telemetry
        )
    assert out == "Where to apply?"
    assert telemetry["normalization_attempted"] is True
    assert telemetry["normalization_skipped_reason"] == "ollama_error"
    assert rg._OLLAMA_UNREACHABLE_UNTIL > 0.0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "orig,bad_norm,expected_reason",
    [
        ("Fee is 50 rupees", "Fee is 500 rupees", "protected_number_changed"),
        ("Applied on 10 Dec", "Applied on 12 Dec", "protected_number_changed"),
        ("Valid till 2026", "Valid till 2027", "protected_number_changed"),
        ("I am eligible for pension", "I am not eligible for pension", "negation_changed"),
        ("मुझे पेंशन नहीं मिली", "मुझे पेंशन हाँ मिली", "negation_changed"),
        ("ମୋତେ ପେନସନ ମିଳି ନାହିଁ", "ମୋତେ ପେନସନ ମିଳି ଅଛି", "negation_changed"),
    ],
)
async def test_numbers_dates_and_negation_protected(orig, bad_norm, expected_reason):
    telemetry = {}
    with patch("providers.chat.ollama_native.ollama_chat", new=AsyncMock(return_value=bad_norm)):
        out = await rg.normalize_stt_with_ollama(
            orig, language="en", transcript_confidence=0.5, telemetry=telemetry
        )
    assert out == orig
    assert telemetry["normalization_validation_failed"] is True
    assert telemetry["normalization_skipped_reason"] == expected_reason


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "orig,good_norm",
    [
        ("Fee is 50 rupees", "Fee is ₹50"),
        ("Applied on 10 December", "Applied on 10 Dec"),
    ],
)
async def test_harmless_formatting_changes_allowed(orig, good_norm):
    telemetry = {}
    with patch("providers.chat.ollama_native.ollama_chat", new=AsyncMock(return_value=good_norm)):
        out = await rg.normalize_stt_with_ollama(
            orig, language="en", transcript_confidence=0.5, telemetry=telemetry
        )
    assert out == good_norm
    assert telemetry["normalization_validation_failed"] is False
    assert telemetry["normalization_changed"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("short_text", ["yes", "no", "हाँ", "नहीं", "ना", "ହଁ", "ନା", "1234"])
async def test_short_utterances_bypass_even_with_missing_confidence(short_text):
    telemetry = {}
    with patch("providers.chat.ollama_native.ollama_chat", new=AsyncMock()) as mock_chat:
        out = await rg.normalize_stt_with_ollama(
            short_text, language="en", transcript_confidence=None, telemetry=telemetry
        )
    assert out == short_text
    mock_chat.assert_not_called()
    assert telemetry["normalization_attempted"] is False
    assert telemetry["normalization_skipped_reason"] == "short_utterance_bypass"


@pytest.mark.asyncio
async def test_longer_sentence_with_yes_does_not_bypass_missing_confidence():
    telemetry = {}
    text = "Yes I want to apply for Subhadra"
    with patch(
        "providers.chat.ollama_native.ollama_chat",
        new=AsyncMock(return_value="Yes, I want to apply for Subhadra."),
    ) as mock_chat:
        out = await rg.normalize_stt_with_ollama(
            text, language="en", transcript_confidence=None, telemetry=telemetry
        )
    mock_chat.assert_called_once()
    assert telemetry["normalization_attempted"] is True
    assert out == "Yes, I want to apply for Subhadra."


@pytest.mark.asyncio
async def test_indian_grouped_amount_equivalence():
    telemetry = {}
    with patch(
        "providers.chat.ollama_native.ollama_chat",
        new=AsyncMock(return_value="Income limit is 150000"),
    ):
        out = await rg.normalize_stt_with_ollama(
            "Income limit is 1,50,000",
            language="en",
            transcript_confidence=0.5,
            telemetry=telemetry,
        )
    assert out == "Income limit is 150000"
    assert telemetry["normalization_validation_failed"] is False
    assert telemetry["normalization_changed"] is True


@pytest.mark.asyncio
async def test_decimal_amount_preserved_and_change_rejected():
    t_ok = {}
    with patch("providers.chat.ollama_native.ollama_chat", new=AsyncMock(return_value="Fee is ₹12.50")):
        out_ok = await rg.normalize_stt_with_ollama(
            "Fee is 12.50 rupees", language="en", transcript_confidence=0.5, telemetry=t_ok
        )
    assert out_ok == "Fee is ₹12.50"
    assert t_ok["normalization_validation_failed"] is False

    t_bad = {}
    with patch("providers.chat.ollama_native.ollama_chat", new=AsyncMock(return_value="Fee is ₹12.55")):
        out_bad = await rg.normalize_stt_with_ollama(
            "Fee is 12.50 rupees", language="en", transcript_confidence=0.5, telemetry=t_bad
        )
    assert out_bad == "Fee is 12.50 rupees"
    assert t_bad["normalization_validation_failed"] is True
    assert t_bad["normalization_skipped_reason"] == "protected_number_changed"


@pytest.mark.asyncio
async def test_concurrent_requests_isolated_telemetry_on_same_generator():
    import asyncio
    from types import SimpleNamespace

    gen = rg.RAGFirstResponseGenerator()

    async def fake_uncached(user_message, *args, norm_telemetry=None, **kwargs):
        if "clean" in user_message:
            await rg.normalize_stt_with_ollama(
                "How to apply?", language="en", transcript_confidence=0.95, telemetry=norm_telemetry
            )
            await asyncio.sleep(0.02)
        else:
            with patch(
                "providers.chat.ollama_native.ollama_chat",
                new=AsyncMock(return_value="How to apply for Subhadra?"),
            ):
                await rg.normalize_stt_with_ollama(
                    "How to apply Suvadra?", language="en", transcript_confidence=0.4, telemetry=norm_telemetry
                )
        return rg.GeneratedResponse(
            text="ok",
            source="test",
            retrieval_eval=SimpleNamespace(tier=SimpleNamespace(value="strong")),
            grounded=True,
            used_fallback=False,
            latency_ms=1.0,
        )

    with patch.object(gen, "_generate_uncached", side_effect=fake_uncached):
        r1, r2 = await asyncio.gather(
            gen._generate_response_impl("clean query", [], "default", "en", None),
            gen._generate_response_impl("noisy query", [], "default", "en", None),
        )

    assert r1.normalization_attempted is False
    assert r1.normalization_skipped_reason == "clean_high_confidence"
    assert r2.normalization_attempted is True
    assert r2.normalization_changed is True
