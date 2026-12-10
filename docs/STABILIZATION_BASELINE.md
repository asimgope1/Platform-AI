# Stabilization Baseline — Phase 0

**Date:** 2026-12-08  
**Scope:** Phase 0 only (read-only inventory; no deletes, ingest, or SLM retrain).  
**Programme:** Reliable Single-Document IVR (Jana Seva Odisha PDF).

## 1. Environment identity (redacted)

| Field | Value |
|---|---|
| `ENVIRONMENT` | `development` |
| `APP_PORT` | `8000` |
| `LOG_LEVEL` | `INFO` |
| Default tenant | `879e9bda-8049-4824-9aa0-fc5e9f0012d9` |
| Active `DATABASE_URL` (redacted) | `postgresql+asyncpg://localhost:5432/ai_platform_test` |
| PostgreSQL | 16.15 (Homebrew), `current_database=ai_platform_test` |
| PBX bridge | `ws://192.168.1.133:9093` |

**Staging vs live:** Only one application database is configured. There is **no separate production DB URL** in `.env`. The active DB is named `ai_platform_test` and is treated as the **working/staging database for this programme**. It is **must-not-destroy**: no silent deletes; any repair requires backup + explicit confirmation in Task 21317 Phase 5.

Local SQLite files `ai_platform.db` / `comone_v2.db` exist on disk but are **not** the active app connection.

## 2. Active retrieval index

- Vector store: PostgreSQL `document_chunks.embedding_768` (pgvector) on `ai_platform_test`.
- Factual search entry: `DocumentRepository.search_similar_chunks` (default `include_episodes=False`).
- Embedding model (freeze): `intfloat/multilingual-e5-base`, 768-d, prefixes `passage: ` / `query: `.

## 3. Artifact checksums (SHA-256 prefix)

| Path | Size | SHA-256 (16 hex) |
|---|---|---|
| `data/ivr_chunks_dump.json` | 91113 | `bd4930fcc06885d3…` |
| `data/slm_mini_ivr_model.json` | 200261 | `aded368d02aee70f…` |
| `data/slm_mini_ivr_model.json.bak` | 371434 | `08c4a960445c2f10…` |
| `config/providers.yaml` | 4723 | `50c34342f1734b5b…` |
| `data/knowledge_uploads/879e9bda-…/d7a2b30d-…/Jana_Seva_Odisha_Service_Guide.pdf` | 50402 | `05d7a6227d0448c7…` |
| Same PDF under `tenant-master/ee154761-…/` | 50402 | `05d7a6227d0448c7…` (identical) |

## 4. SQL backups present

Under `backups/`:

- `ai_platform_test_pre_phase10.sql`
- `ai_platform_test_pre_phase11.sql`
- `ai_platform_test_pre_phase11_1.sql`
- `ai_platform_test_pre_phase13.sql`

## 5. Freeze list (do not change unless defect proven)

- Embedding model: `intfloat/multilingual-e5-base` (768-d)
- Semantic chunking strategy
- Dense-only retrieval baseline (no RRF)
- Existing SLM contamination filter behaviour
- Production / external services and configs beyond this working DB
- Automatic conversation→factual learning promotion

## 6. Baseline test (isolation)

```text
pytest tests/test_rag_timeout_fallback.py::test_source_aware_retrieval_excludes_voice_learning_by_default -q
→ 1 passed
```

Note: this baseline test asserts **content-prefix** exclusion only, not `Document.source_type` filtering. Task 21317 Phase 2 must close that gap.

## 7. Snapshot note for 21317

Preliminary dump baseline (to be reconciled in 21317 Phase 1):

| Source | Count | Document ID |
|---|---|---|
| PDF guide | 43 | `a360feef-af2c-4f81-8af8-3959ab4e3484` |
| Voice-call | 31 | `07d6f8d5-f03f-40bd-b80d-8107ee19922b` |
| Total | 74 | |

Earlier “25 semantic chunks” reports are treated as a different job/snapshot scope until proven otherwise.

## 8. Phase 0 completion

- No records deleted.
- No re-ingest performed.
- SLM model files not overwritten.
- Production services not restarted or reconfigured as part of Phase 0.
