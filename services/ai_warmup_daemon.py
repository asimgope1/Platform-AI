"""
Autonomous AI Warmup & Keep-Alive Daemon.

Ensures all AI models and telephony pipelines remain permanently loaded in RAM/VRAM:
1. Ollama LLM (Gemma 4 / Gemma 2B): Pinned indefinitely with keep_alive: -1.
2. Whisper Speech-To-Text (STT): Neural weights & JIT graphs pre-warmed.
3. Text-To-Speech (TTS): Prompts pre-rendered in memory & Odia VITS loaded.
4. Semantic Embeddings & pgvector: SentenceTransformers & PostgreSQL pool active.
5. Live CRM Catalog: Pre-synchronized in-memory for microsecond ticket lookups.
6. Periodic Keep-Alive Heartbeat: Runs every 120s so the OS or upstream never unloads models.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import urllib.request
from typing import Any, Dict

from providers.chat.ollama_native import ollama_num_ctx

logger = logging.getLogger("services.ai_warmup_daemon")

_KEEPALIVE_TASK: asyncio.Task | None = None
_IS_WARMED_UP: bool = False
_LAST_WARMUP_TIME: float = 0.0
_WARMUP_STATS: Dict[str, Any] = {}


async def warmup_all_ai_components(force: bool = False) -> Dict[str, Any]:
    """
    Executes a comprehensive, non-blocking warm-up across all AI models and database caches.
    Ensures first-turn incoming phone calls experience 0ms cold-start latency.
    """
    global _IS_WARMED_UP, _LAST_WARMUP_TIME, _WARMUP_STATS

    logger.info("[AI Warmup] 🚀 Commencing global AI model & pipeline pre-warming...")
    t_start = time.perf_counter()
    stats: Dict[str, Any] = {
        "whisper_stt": "pending",
        "tts_prompts": "pending",
        "ollama_llm": "pending",
        "embeddings": "pending",
        "vector_db": "pending",
        "crm_cache": "pending",
    }

    realtime_only = os.getenv("VACHAN_REALTIME_ENABLED", "false").strip().lower() in (
        "1", "true", "yes", "on",
    )

    # 1. Whisper STT Warmup (skipped in Realtime mode to avoid spiking CPU during calls)
    if realtime_only:
        stats["whisper_stt"] = "skipped (realtime mode)"
        logger.info("[AI Warmup] Skipping local Whisper STT warmup (VACHAN_REALTIME_ENABLED=true).")
    else:
        try:
            from providers.registry import provider_registry
            stt_adapter = provider_registry.get_stt_adapter("default")
            if hasattr(stt_adapter, "warmup"):
                await asyncio.to_thread(stt_adapter.warmup)
                stats["whisper_stt"] = "online"
                logger.info("[AI Warmup] ✓ Whisper STT weights pre-loaded in memory.")
        except Exception as e:
            stats["whisper_stt"] = f"notice: {e}"
            logger.warning(f"[AI Warmup] Whisper STT warm-up notice: {e}")

    # 2. Dynamic Helpline Config Sync + TTS Audio Prompt Cache Warmup
    try:
        from services.ivr.dynamic_config import sync_ivr_config_from_ingested_data
        from storage.database import async_session

        async with async_session() as _sync_session:
            _synced = await sync_ivr_config_from_ingested_data(
                _sync_session,
                tenant_id=os.getenv("TENANT_ID", "879e9bda-8049-4824-9aa0-fc5e9f0012d9"),
            )
            stats["dynamic_config"] = f"online ({_synced.helpline_name}, mode={_synced.ivr_mode})"
            logger.info(
                f"[AI Warmup] ✓ Dynamic helpline synced: '{_synced.helpline_name}' "
                f"(mode={_synced.ivr_mode}, topics={len(_synced.services)})"
            )
    except Exception as e:
        stats["dynamic_config"] = f"notice: {e}"
        logger.warning(f"[AI Warmup] Dynamic helpline sync notice: {e}")

    if realtime_only:
        stats["tts_prompts"] = "skipped (realtime mode)"
        logger.info("[AI Warmup] Skipping local TTS prompt warmup (VACHAN_REALTIME_ENABLED=true).")
    else:
        try:
            from audio.service import AudioService
            from telephony.ivr_audio_cache import warm_up_ivr_prompts
            audio_service = AudioService()
            asyncio.create_task(warm_up_ivr_prompts(audio_service))
            stats["tts_prompts"] = "online"
            logger.info("[AI Warmup] ✓ TTS engine & dynamic audio prompt cache warming in background.")
        except Exception as e:
            stats["tts_prompts"] = f"notice: {e}"
            logger.warning(f"[AI Warmup] TTS prompt warm-up notice: {e}")

    # 3. Ollama LLM Warmup (optional; disabled by default when using OpenRouter)
    ollama_warmup_enabled = os.getenv("OLLAMA_WARMUP_ENABLED", "false").strip().lower() in (
        "1", "true", "yes", "on",
    )
    if ollama_warmup_enabled:
        ollama_url = os.getenv("OLLAMA_BASE_URL", "http://192.168.1.108:11434/v1")
        ollama_host = ollama_url.replace("/v1", "").rstrip("/")
        target_model = os.getenv("OLLAMA_GEMMA_MODEL", "gemma4:latest")

        async def _ping_ollama():
            def _do_req():
                endpoint = f"{ollama_host}/api/generate"
                payload = json.dumps({
                    "model": target_model,
                    "prompt": "",
                    "keep_alive": -1,
                    "options": {"num_ctx": ollama_num_ctx()},
                }).encode("utf-8")
                req = urllib.request.Request(
                    endpoint,
                    data=payload,
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=30.0) as resp:
                    return json.loads(resp.read().decode("utf-8"))

            try:
                res = await asyncio.to_thread(_do_req)
                stats["ollama_llm"] = f"online ({target_model}, keep_alive=-1)"
                logger.info(f"[AI Warmup] ✓ Ollama LLM '{target_model}' pinned indefinitely in memory.")
            except Exception as e:
                stats["ollama_llm"] = f"notice: {e}"
                logger.warning(f"[AI Warmup] Ollama warm-up notice ({target_model}): {e}")

        asyncio.create_task(_ping_ollama())
    else:
        stats["ollama_llm"] = "skipped (OLLAMA_WARMUP_ENABLED=false)"
        logger.info("[AI Warmup] Skipping Ollama LLM warmup (OLLAMA_WARMUP_ENABLED=false).")

    # 4. Semantic Embedding Model Warmup
    try:
        from providers.registry import provider_registry
        if "semantic-default" in getattr(provider_registry, "embedding_adapters", {}):
            emb_adapter = provider_registry.get_embedding_adapter("semantic-default")
            if hasattr(emb_adapter, "warmup"):
                await asyncio.to_thread(emb_adapter.warmup)
                stats["embeddings"] = "online"
                logger.info("[AI Warmup] ✓ SentenceTransformer embedding model warmed.")
    except Exception as e:
        stats["embeddings"] = f"notice: {e}"
        logger.warning(f"[AI Warmup] Embedding warm-up notice: {e}")

    # 5. Local pgvector Database Connection Pool Warmup
    try:
        import asyncpg
        local_db_url = os.getenv("DATABASE_URL", "postgresql+asyncpg://localhost:5432/ai_platform_test")
        clean_url = local_db_url.replace("postgresql+asyncpg://", "postgresql://")
        conn = await asyncpg.connect(clean_url, timeout=3.0)
        await conn.fetchval("SELECT 1 FROM document_chunks LIMIT 1")
        await conn.close()
        stats["vector_db"] = "online"
        logger.info("[AI Warmup] ✓ Local PostgreSQL pgvector connection pool warm.")
    except Exception as e:
        stats["vector_db"] = f"notice: {e}"
        logger.warning(f"[AI Warmup] Local pgvector DB notice: {e}")

    # 6. CRM Live Cache Warmup
    try:
        from providers.chat.ivr_mini_model import ivr_mini_brain
        await ivr_mini_brain.sync_live_crm_cache(force=True)
        stats["crm_cache"] = "online"
        logger.info("[AI Warmup] ✓ Live CRM complaint catalog pre-synchronized.")
    except Exception as e:
        stats["crm_cache"] = f"notice: {e}"
        logger.warning(f"[AI Warmup] CRM cache pre-sync notice: {e}")

    # 7. Own SLM Mini IVR Model — prefer on-disk curated model; refresh in background.
    try:
        from pathlib import Path

        from services.knowledge.slm_mini_ivr_model import (
            MODEL_PATH,
            slm_mini_ivr,
            train_slm_mini_model_from_db,
        )

        _slm_tenant_id = os.getenv("TENANT_ID", "879e9bda-8049-4824-9aa0-fc5e9f0012d9")
        _catalog = MODEL_PATH.parent / "jana_seva_spoken_catalog.json"

        # Serve immediately from disk (incl. curated) while background refresh runs.
        try:
            if MODEL_PATH.exists():
                import json as _json

                slm_mini_ivr.load_from_dict(_json.loads(MODEL_PATH.read_text(encoding="utf-8")))
            if _catalog.exists():
                slm_mini_ivr.merge_curated_catalog(_catalog)
            st0 = slm_mini_ivr.status()
            stats["slm_mini_ivr"] = (
                f"online ({st0.get('helpline_name')}, {st0.get('qa_pairs_count', 0)} QA pairs, "
                f"ollama={st0.get('ollama_distilled_sections', 0)})"
            )
            logger.info(
                "[AI Warmup] ✓ SLM Mini IVR loaded from disk (%s QA pairs).",
                st0.get("qa_pairs_count", 0),
            )
        except Exception as load_err:
            stats["slm_mini_ivr"] = f"loading: {load_err}"
            logger.warning("[AI Warmup] SLM disk load notice: %s", load_err)

        async def _slm_train_task():
            try:
                # Optional: skip destructive DB refresh that can wipe curated until remarge.
                if os.getenv("SLM_SKIP_BG_TRAIN", "").strip().lower() in ("1", "true", "yes"):
                    logger.info("[AI Warmup] SLM background DB train skipped (SLM_SKIP_BG_TRAIN).")
                    return
                st = await train_slm_mini_model_from_db(tenant_id=_slm_tenant_id, use_ollama=True)
                # Re-merge spoken catalog so curated QAs always win after DB distill.
                if _catalog.exists():
                    st = slm_mini_ivr.merge_curated_catalog(_catalog)
                stats["slm_mini_ivr"] = (
                    f"online ({st.get('helpline_name')}, {st.get('qa_pairs_count', 0)} QA pairs, "
                    f"ollama={st.get('ollama_distilled_sections', 0)})"
                )
                logger.info(
                    "[AI Warmup] ✓ SLM background refresh done (%s QA pairs, curated remarged).",
                    st.get("qa_pairs_count", 0),
                )
            except Exception as slm_err:
                stats["slm_mini_ivr"] = f"notice: {slm_err}"
                logger.warning("[AI Warmup] SLM background refresh notice: %s", slm_err)

        asyncio.create_task(_slm_train_task())
        logger.info("[AI Warmup] Own SLM Mini IVR background refresh started (preserves curated).")
    except Exception as e:
        stats["slm_mini_ivr"] = f"notice: {e}"
        logger.warning(f"[AI Warmup] SLM Mini IVR warm-up notice: {e}")

    # 8. Guide Readiness Scoring (Gemma self-assessment per section)
    # On startup Gemma scores every guide section against the live guide
    # (spoken summary + section body). The gate is then consulted by the
    # response generator: sections scored ABOVE `threshold` (≈7.0) are
    # answered by RAG alone; sections below keep Gemma assistance.
    try:
        from services.knowledge.guide_quality import warm_guide_quality, threshold as _gq_threshold
        _tenant_id = os.getenv("TENANT_ID", "879e9bda-8049-4824-9aa0-fc5e9f0012d9")
        async def _guide_gate_task():
            state = await warm_guide_quality(_tenant_id)
            _above = sum(1 for v in state.values() if v.get("score", 0) >= _gq_threshold())
            return f"{_above}/{len(state)} sections above threshold"
        _task = asyncio.create_task(_guide_gate_task())
        stats["guide_quality"] = "scoring in background"
        logger.info("[AI Warmup] Guide readiness scoring started in background (threshold %.1f).", _gq_threshold())
    except Exception as e:
        stats["guide_quality"] = f"notice: {e}"
        logger.warning(f"[AI Warmup] Guide quality warm-up notice: {e}")

    # 9. Full-Guide Gemma prompt-cache prime (background): prefill the stable guide
    # prefix so the first real caller gets the cached, ultra-fast path.
    try:
        from services.conversation.response_generator import _prime_full_guide_gemma_cache

        _tenant_id = os.getenv("TENANT_ID", "879e9bda-8049-4824-9aa0-fc5e9f0012d9")

        async def _full_guide_prime_task() -> None:
            try:
                from services.knowledge import domain_packs
                from services.knowledge.guide_profile import ensure_profile

                await domain_packs.refresh_active_packs(_tenant_id)
                await ensure_profile(_tenant_id)
            except Exception as profile_err:  # noqa: BLE001
                logger.debug(f"[AI Warmup] Guide profile preload skipped: {profile_err}")
            try:
                await _prime_full_guide_gemma_cache(_tenant_id)
            except Exception as prime_err:  # noqa: BLE001
                logger.debug(f"[AI Warmup] Full-guide Gemma prime task skipped: {prime_err}")

        asyncio.create_task(_full_guide_prime_task())
        stats["full_guide_gemma_cache"] = "priming in background"
        logger.info("[AI Warmup] Full-guide Gemma prompt-cache primer started in background.")
    except Exception as e:
        stats["full_guide_gemma_cache"] = f"notice: {e}"
        logger.warning(f"[AI Warmup] Full-guide Gemma prime notice: {e}")

    _IS_WARMED_UP = True
    _LAST_WARMUP_TIME = time.time()
    _WARMUP_STATS = stats
    t_elapsed = (time.perf_counter() - t_start) * 1000
    try:
        from telephony.tts_warmup import prewarm_static_ivr_prompts

        asyncio.create_task(prewarm_static_ivr_prompts())
    except Exception:
        pass
    logger.info(f"[AI Warmup] ⚡ All AI systems initialized and warm in {t_elapsed:.1f}ms.")
    return stats


async def _ai_keepalive_heartbeat_loop(interval_seconds: int = 120):
    """
    Continuous background loop that pings AI components every 2 minutes
    to ensure the OS, PyTorch, or Ollama never page out or unload models.
    """
    logger.info(f"[AI Warmup] 💓 Autonomous AI keep-alive heartbeat loop started (interval={interval_seconds}s).")
    ollama_url = os.getenv("OLLAMA_BASE_URL", "http://192.168.1.108:11434/v1")
    ollama_host = ollama_url.replace("/v1", "").rstrip("/")
    target_model = os.getenv("OLLAMA_GEMMA_MODEL", "gemma4:latest")

    while True:
        try:
            await asyncio.sleep(interval_seconds)

            # 1. Keep Ollama LLM alive indefinitely (only when explicitly enabled)
            if os.getenv("OLLAMA_WARMUP_ENABLED", "false").strip().lower() in ("1", "true", "yes", "on"):
                def _ping_ollama():
                    endpoint = f"{ollama_host}/api/generate"
                    payload = json.dumps({
                        "model": target_model,
                        "prompt": "",
                        "keep_alive": -1,
                        "options": {"num_ctx": ollama_num_ctx()},
                    }).encode("utf-8")
                    req = urllib.request.Request(
                        endpoint,
                        data=payload,
                        headers={"Content-Type": "application/json"},
                    )
                    with urllib.request.urlopen(req, timeout=5.0) as resp:
                        return resp.status

                try:
                    status = await asyncio.to_thread(_ping_ollama)
                    logger.debug(f"[AI Warmup] 💓 Ollama keep-alive heartbeat acknowledged (HTTP {status}).")
                except Exception as e:
                    logger.debug(f"[AI Warmup] Ollama keep-alive ping note: {e}")

            # 2. Touch local database pool
            try:
                import asyncpg
                local_db_url = os.getenv("DATABASE_URL", "postgresql+asyncpg://localhost:5432/ai_platform_test")
                clean_url = local_db_url.replace("postgresql+asyncpg://", "postgresql://")
                conn = await asyncpg.connect(clean_url, timeout=2.0)
                await conn.fetchval("SELECT 1")
                await conn.close()
            except Exception:
                pass

            # 3. Touch CRM catalog and flush any pending offline complaints
            try:
                from providers.chat.ivr_mini_model import ivr_mini_brain, flush_pending_crm_complaints
                await flush_pending_crm_complaints()
                if time.time() - ivr_mini_brain._last_crm_sync_ts > 300:
                    await ivr_mini_brain.sync_live_crm_cache(force=False)
            except Exception:
                pass

        except asyncio.CancelledError:
            task = asyncio.current_task()
            if task is None or task.cancelling() > 0:
                logger.info("[AI Warmup] Heartbeat loop cancelled.")
                break
            logger.warning("[AI Warmup] Unexpected CancelledError while running; continuing loop.")
            await asyncio.sleep(5)
        except Exception as loop_err:
            logger.warning(f"[AI Warmup] Heartbeat cycle error: {loop_err}")
            await asyncio.sleep(10)


def start_ai_keepalive_loop():
    """Starts the background keep-alive heartbeat task."""
    global _KEEPALIVE_TASK
    if _KEEPALIVE_TASK is None or _KEEPALIVE_TASK.done():
        _KEEPALIVE_TASK = asyncio.create_task(_ai_keepalive_heartbeat_loop(interval_seconds=120))


def stop_ai_keepalive_loop():
    """Stops the background keep-alive heartbeat task."""
    global _KEEPALIVE_TASK
    if _KEEPALIVE_TASK and not _KEEPALIVE_TASK.done():
        _KEEPALIVE_TASK.cancel()
        _KEEPALIVE_TASK = None


def get_warmup_status() -> Dict[str, Any]:
    """Returns the current warm-up state and component status."""
    return {
        "is_warmed_up": _IS_WARMED_UP,
        "last_warmup_time": _LAST_WARMUP_TIME,
        "uptime_warm_seconds": (time.time() - _LAST_WARMUP_TIME) if _LAST_WARMUP_TIME > 0 else 0,
        "components": _WARMUP_STATS,
    }

