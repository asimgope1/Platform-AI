"""Background static IVR TTS cache pre-warming (non-blocking, idempotent, bounded concurrency)."""

import asyncio
import logging
import time
from typing import List, Tuple

logger = logging.getLogger(__name__)

_PREWARM_STARTED: bool = False


def _collect_static_prompts() -> List[Tuple[str, str]]:
    from telephony.ivr_prompts import (
        CLARIFICATION_PROMPT,
        CONTINUE_CONVERSATION,
        HUMAN_TRANSFER,
        LANGUAGE_CONFIRMATION,
        RETURN_TO_LANGUAGE_MENU,
        RETURN_TO_MENU,
        WELCOME_AND_LANGUAGE,
    )

    items: List[Tuple[str, str]] = [("en", WELCOME_AND_LANGUAGE)]
    for prompt_dict in (
        LANGUAGE_CONFIRMATION,
        CONTINUE_CONVERSATION,
        RETURN_TO_MENU,
        RETURN_TO_LANGUAGE_MENU,
        CLARIFICATION_PROMPT,
        HUMAN_TRANSFER,
    ):
        for lang in ("en", "hi", "or"):
            text = prompt_dict.get(lang, "").strip()
            if text:
                items.append((lang, text))

    # Reuse actual wait fillers (no duplicated strings)
    try:
        from telephony.ivr_session import IVRCallSession

        for lang in ("en", "hi", "or"):
            for text in IVRCallSession._WAIT_FILLERS.get(lang, ()):
                t = (text or "").strip()
                if t:
                    items.append((lang, t))
    except Exception:
        pass

    # Reuse actual curated i18n response definitions (Subhadra, caste/income, fee, processing, nocov)
    try:
        from services.conversation.multilang_ivr import _ANSWER_I18N

        for _key, lang_map in _ANSWER_I18N.items():
            for lang in ("en", "hi", "or"):
                t = (lang_map.get(lang) or "").strip()
                if t:
                    items.append((lang, t))
    except Exception:
        pass

    # Deduplicate while preserving order
    seen: set[Tuple[str, str]] = set()
    deduped: List[Tuple[str, str]] = []
    for lang, text in items:
        k = (lang, text)
        if k not in seen:
            seen.add(k)
            deduped.append(k)
    return deduped


async def prewarm_static_ivr_prompts() -> dict:
    """Pre-warm static IVR prompts into _TTS_CACHE with concurrency=2."""
    global _PREWARM_STARTED
    if _PREWARM_STARTED:
        return {"skipped": True, "reason": "already_started"}
    _PREWARM_STARTED = True

    from providers.text_to_speech.base import MockTextToSpeechAdapter, _TTS_CACHE

    tts = MockTextToSpeechAdapter("mock", {})
    prompts = _collect_static_prompts()
    sem = asyncio.Semaphore(2)
    ok_count = 0
    fail_count = 0
    t_all = time.perf_counter()

    async def _warm_one(lang: str, text: str) -> None:
        nonlocal ok_count, fail_count
        async with sem:
            t0 = time.perf_counter()
            try:
                audio = await tts.synthesize(text=text, model="tts-1", voice="alloy", response_format="pcm")
                ms = round((time.perf_counter() - t0) * 1000.0, 1)
                if audio:
                    ok_count += 1
                    logger.info(f"[TTS Warmup] lang={lang} ok ({len(audio)}B in {ms}ms)")
                else:
                    fail_count += 1
                    logger.warning(f"[TTS Warmup] lang={lang} empty audio ({ms}ms)")
            except Exception as exc:  # noqa: BLE001
                fail_count += 1
                logger.warning(f"[TTS Warmup] lang={lang} failed: {exc}")

    await asyncio.gather(*(_warm_one(lang, text) for lang, text in prompts))
    cache_kb = round(sum(len(v) for v in _TTS_CACHE.values()) / 1024.0, 1)
    total_ms = round((time.perf_counter() - t_all) * 1000.0, 1)
    logger.info(
        f"[TTS Warmup] Done: ok={ok_count} failed={fail_count} "
        f"cache_entries={len(_TTS_CACHE)} cache_kb={cache_kb}KB total_ms={total_ms}ms"
    )
    return {
        "ok": ok_count,
        "failed": fail_count,
        "cache_entries": len(_TTS_CACHE),
        "cache_kb": cache_kb,
        "total_ms": total_ms,
    }
