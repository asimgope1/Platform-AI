# Deployment Runbook (Single-Organization)

1. Set environment variables in `.env`: `ORG_NAME`, `APP_NAME`, `DATABASE_URL`, `OLLAMA_BASE_URL`, `OLLAMA_GEMMA_MODEL=gemma2:2b`, `EMBEDDING_MODEL=intfloat/multilingual-e5-base`, `EMBEDDING_DIMENSION=768`.
2. Start PostgreSQL + `pgvector` and verify `document_chunks` (`vector(768)`).
3. Start Ollama (`gemma2:2b` pinned `keep_alive=-1`) with the server settings below.
4. Start FastAPI: `PYTHONPATH=. .venv/bin/uvicorn services.api.main:app --host 0.0.0.0 --port 8000`.
5. Verify `GET /health` returns `200 OK` and `is_warmed_up: true`.

## Ollama server settings

Set these on the machine running Ollama (Windows: System environment variables, then restart Ollama; Linux: `systemctl edit ollama` and add `Environment=` lines):

| Variable | Value | Why |
|---|---|---|
| `OLLAMA_CONTEXT_LENGTH` | `8192` | Default window for any client that does not send `num_ctx`; matches the platform. |
| `OLLAMA_NUM_PARALLEL` | `2` | Two request slots, so short Gemma calls do not evict the cached guide prompt. |
| `OLLAMA_KEEP_ALIVE` | `-1` | Keep Gemma loaded permanently. |

The platform sends `num_ctx` on every native Ollama request (`OLLAMA_NUM_CTX`, default `8192`, also `num_ctx` in `config/providers.yaml`). All requests to one Ollama server must use the same value, otherwise Ollama reloads the model.

## Guide-context answers

| Variable | Default | Meaning |
|---|---|---|
| `IVR_GUIDE_OLLAMA_BASE_URL` | unset (uses `OLLAMA_BASE_URL`) | Optional dedicated Ollama instance for full-guide / section answers, so its prompt cache is never evicted by other traffic. |
| `IVR_FULL_GUIDE_MODEL_ALIAS` | `gemma-guide` | Model alias used for guide-context answers. |
| `IVR_LLM_CONTEXT_TOKENS` | from `providers.yaml` | Override the model context window used to choose full-guide vs section mode. |
| `IVR_FULL_GUIDE_CONTEXT_CHARS` | `60000` | Hard cap on assembled guide text; the real limit is the model token budget. |
| `IVR_ANSWER_CACHE_TTL_SECONDS` | `1800` | How long repeat answers are replayed without retrieval, LLM or TTS. |
| `IVR_ANSWER_CACHE_ENABLED` | `true` | Turn the per-tenant answer cache off entirely. |
| `IVR_SECTION_CONTEXT_TIMEOUT_SECONDS` | `25` | Timeout for section-mode answers (guides larger than the model context). |
| `IVR_DOMAIN_PACKS` | auto | Comma-separated domain packs to force on (`config/domain_packs/*.yaml`); `none` disables all. |
| `IVR_LEGACY_CITIZEN_KNOWLEDGE` | auto | `on`/`off` forces packs that declare `legacy_env_flag: IVR_LEGACY_CITIZEN_KNOWLEDGE`. |
| `IVR_GUIDE_BACKGROUND_LOAD` | `true` | Lazy profile / pack loads from the call path. Tests set `false`; the server preloads both at startup. |

New guides need no code: on upload/publish/archive the guide profile (sections, vocabulary, anchors, facts,
guide map) is rebuilt into `guide_profiles`, caches are cleared, and domain packs are re-matched from the
document titles. Add a pack YAML only for hand-tuned rules a guide cannot express (speech fixes, answer catalog).
