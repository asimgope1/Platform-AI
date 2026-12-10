# Task 21317 — Clean Staging Corpus and Source Isolation Audit

**Date:** 2026-12-08  
**Status:** COMPLETE (with conditional staging repair applied)  
**Production safety:** Working DB `ai_platform_test` only; no separate production URL modified. Voice-call rows untouched.

Related baseline: [`STABILIZATION_BASELINE.md`](STABILIZATION_BASELINE.md)

---

## 1. Environment and database identity

| Item | Value |
|---|---|
| App `ENVIRONMENT` | `development` |
| Active DB | `postgresql+asyncpg://localhost:5432/ai_platform_test` |
| PostgreSQL | 16.15 Homebrew |
| Tenant | `879e9bda-8049-4824-9aa0-fc5e9f0012d9` |
| Distinct production DB URL | **None configured** — single working/staging DB |
| Retrieval index | `document_chunks.embedding_768` (pgvector) on `ai_platform_test` |

---

## 2. Staging / live / dump count reconciliation

### Pre-repair (Phase 1)

| Source | Dump (`ivr_chunks_dump.json`) | Active DB | Match |
|---|---|---|---|
| PDF guide chunks | 43 | 43 | Exact |
| Voice-call chunks | 31 | 31 | Exact |
| Total | 74 | 74 | Exact ID intersection **74/74** |

| Document | ID | `source_type` | Chunks |
|---|---|---|---|
| `Jana_Seva_Odisha_Service_Guide.pdf` | `a360feef-af2c-4f81-8af8-3959ab4e3484` | `pdf` | 43 |
| `Continuous Voice Call Learnings` | `07d6f8d5-f03f-40bd-b80d-8107ee19922b` | `voice_call` | 31 |

**Dump binding:** `data/ivr_chunks_dump.json` is a faithful export of this active DB snapshot (not a divergent environment).

**“25 semantic chunks” discrepancy:** Treated as an earlier job/report scope. Not present as a separate index in this DB. Current pre-repair PDF corpus was **43** chunks.

**Orphans / duplicates:** 0 orphan chunks; 2 documents only.

### Post-repair (Phase 5)

| Source | Count |
|---|---|
| PDF guide (page-aware rechunk) | **24** |
| Voice-call | **31** (unchanged IDs) |
| Total | **55** |

All **13 PDF pages** represented in chunk `page_number` distribution:  
`{1:1, 2:2, 3:2, 4:2, 5:2, 6:1, 7:2, 8:2, 9:2, 10:2, 11:2, 12:3, 13:1}`.

---

## 3. Document inventory and metadata keys

### Pre-repair PDF meta keys (no page provenance)

`category`, `category_id`, `language`, `source`, `source_version`, `effective_date`, `verified`, `status`, `section_title`, plus optional `ask_count` / `last_asked_at` / `variants`.

**`page_number` present:** 0 / 43.

### Voice-call meta keys

`type`, `call_uuid`, `turn_count`, `category`, `language`, `verified`, `section_title`, …

### Post-repair PDF meta keys

Includes verified `page_number`, `section` / `section_title`, `source`, `verified`, `job_id=task21317_staging_repair`, `status=published`.

---

## 4. RAG source-isolation results

### Code audit (gap found and closed)

| Path | Pre-21317 behaviour | Post-21317 |
|---|---|---|
| [`DocumentRepository.search_similar_chunks`](../storage/repositories/document_repo.py) | Content-prefix only (`Call Conversation Episode…`) | **Join `Document` + `source_type.notin_(NON_GUIDE_SOURCE_TYPES)`** when `include_episodes=False`; prefix kept as defense in depth |
| [`SemanticSearchService.search`](../retrieval/search.py) | Delegates to repo | Inherits fix |
| [`HybridRetrievalService`](../services/knowledge/retrieval_service.py) | Uses SemanticSearchService | Inherits fix |
| [`NON_GUIDE_SOURCE_TYPES`](../services/conversation/guide_context.py) | `voice_call`, `candidate_draft`, `gemma_trained_chunk` | Unchanged; now enforced in vector search |

### Live staging proof

- Pre- and post-repair representative queries: **0 `voice_call` hits** with `include_episodes=False`.
- Unit tests:
  - `test_source_aware_retrieval_excludes_voice_learning_by_default` — PASS
  - `test_source_type_voice_call_excluded_even_without_episode_prefix` — PASS (new)

---

## 5. SLM training-exclusion regression

| Check | Result |
|---|---|
| Prefer non-`NON_GUIDE` documents for helpline titles | Present |
| Skip episode meta / Caller-Assistant content patterns | Present (defense in depth) |
| **Primary:** only train on chunks whose `document_id` is a guide doc | **Strengthened** in [`train_slm_mini_model_from_db`](../services/knowledge/slm_mini_ivr_model.py) |
| Regression test `tests/test_slm_source_isolation.py` | **PASS** (voice fact without episode prefix excluded) |
| SLM retrain on staging corpus | **Not performed** (no defect requiring retrain; model files preserved) |

---

## 6. Page-metadata audit

### Root cause

Modern [`ingestion_worker`](../services/knowledge/ingestion_worker.py) writes `page_number` into `meta_json`, but:

1. `chunk_extracted_pages` / `embed_semantic_chunks` were **missing** from the current [`semantic_chunker.py`](../services/knowledge/semantic_chunker.py) (ImportError) — page-aware ingestion path was broken on disk.
2. Existing 43 PDF chunks had **no** `page_number` key — provenance not recoverable from stored metadata without guessing.

### Extraction check

Original PDF (SHA `05d7a6227d0448c7…`, 13 pages) extracts successfully via `run_document_intelligence` / pypdf. Page 13 is short end-matter (explicitly retained, not fabricated).

### Decision

**Re-ingestion required** for reliable page provenance (Phase 5).

---

## 7. Conditional staging repair report

**Executed on:** `ai_platform_test` only (asserted in script).

| Step | Result |
|---|---|
| Pre-repair backup | `data/backups/task21317_pre_repair_chunks_20261208T093525Z.json` (74 records) |
| Pre-repair dump copy | `data/backups/task21317_pre_repair_ivr_chunks_dump.json` |
| Restored page-aware chunker APIs | `chunk_extracted_pages`, `embed_semantic_chunks`, `build_chunk_meta` in `semantic_chunker.py` |
| Embedding model | `intfloat/multilingual-e5-base`, 768-d, `passage: ` prefix |
| Replaced document | PDF `a360feef-…` only |
| Voice-call document | **Unchanged** (31 chunk IDs identical before/after) |
| New PDF chunks | 24 |
| Page attribution verification vs pypdf page text | **24 / 24** token-overlap ≥ 0.55 |
| Post-repair PDF inventory | `data/backups/task21317_post_repair_pdf_chunks.json` |

**Not changed:** ranking strategy, RRF, SLM model files, voice-call rows, external production services.

---

## 8. Staging retrieval evidence report

Artifact: `data/backups/task21317_post_repair_retrieval.json`

| Service | Query | Top pages (hits) | `voice_call` leaks | Page text verified on top hits |
|---|---|---|---|---|
| Subhadra | Who is eligible… | 3, 3, 12 | 0 | yes |
| Legal | What legal document services… | 4, 4, 1 | 0 | yes |
| Caste | Documents required… | 5, 5, 6 | 0 | yes |
| Income | Documents required… | 6, 10, 5 | 0 | yes |
| Aadhaar | What Aadhaar services… | 7, 7, 12 | 0 | yes |
| PAN | How do I apply… | 8, 8, 2 | 0 | yes |
| Bonafide | How can I apply… | 9, 9, 10 | 0 | yes |
| Residence | Documents required… | 10, 10, 6 | 0 | yes |
| Voter | How can I register… | 11, 11, 12 | 0 | yes |
| Safety | Share OTP… | 12, 13, 5 | 0 | yes |
| OOS | Exact government fee… | 6, 10, 5 | 0 | Retrieval returns related income chunks; **abstention is answer-layer (Task 21320), not retrieval silence** |

---

## 9. Production safety confirmation

| Item | Changed? |
|---|---|
| Separate production database | N/A (none configured) |
| Voice-call records on `ai_platform_test` | **No** |
| PDF chunks on `ai_platform_test` | **Yes — intentional staging repair only** |
| `data/slm_mini_ivr_model.json` | **No** |
| External PBX / CRM / Ollama hosts | **No** |
| Embedding / chunking strategy freeze | Preserved E5 768-d + restored missing page-aware ingest APIs required for provenance |

---

## 10. GO / NO-GO for Task 21318

### GO for Task 21318 (PDF page provenance & ingestion integrity follow-through)

Reasons:

1. Dump ↔ DB reconciled; discrepancy of “25 chunks” explained as prior snapshot.
2. Factual RAG excludes `source_type=voice_call` by explicit metadata join (not only prefix).
3. SLM exclusion regression green; no retrain performed.
4. Staging PDF corpus has **verified** `page_number` for all chunks against original PDF pages.
5. Voice-call corpus isolated and unchanged.
6. Retrieval report attached with chunk IDs / pages / source types.

### Residual risks (do not block 21318; track in later tasks)

- Answer-layer abstention for fees/dates not yet gated (21320).
- Conversation-state Yes/Continue still outstanding (21321).
- On-disk `data/ivr_chunks_dump.json` still reflects **pre-repair** 74-row snapshot; use backups + DB as source of truth until a deliberate dump refresh.
- Section titles on some pages still inherit header footers from extraction; 21318 should tighten section labelling quality without changing embeddings.

---

## Code / test changes in this task

- [`storage/repositories/document_repo.py`](../storage/repositories/document_repo.py) — source_type join filter
- [`services/knowledge/slm_mini_ivr_model.py`](../services/knowledge/slm_mini_ivr_model.py) — guide-doc-id isolation
- [`services/knowledge/semantic_chunker.py`](../services/knowledge/semantic_chunker.py) — restore page-aware chunk/embed helpers
- [`services/knowledge/ingestion_worker.py`](../services/knowledge/ingestion_worker.py) — export `build_chunk_meta`
- [`tests/test_rag_timeout_fallback.py`](../tests/test_rag_timeout_fallback.py) — source_type isolation test
- [`tests/test_slm_source_isolation.py`](../tests/test_slm_source_isolation.py) — new SLM exclusion test
