"""Offline warmer: renders complaint-status reply audio into the PCM cache.

Run OUTSIDE the server process (e.g. in a terminal, or as a scheduled job) so the
churn cannot OOM-kill the live server. Safe to re-run: already-cached texts are
skipped. Produces data/ivr_audio_cache/prompt_*.pcm used by the IVR's instant
playback cache.

    ./.venv/bin/python scripts/warm_status_audio.py
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


async def main() -> None:
    from telephony.ivr_audio_cache import warm_up_crm_status_audio

    await warm_up_crm_status_audio()


if __name__ == "__main__":
    asyncio.run(main())
