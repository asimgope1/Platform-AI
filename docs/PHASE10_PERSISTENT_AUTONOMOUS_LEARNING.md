# Phase 10 — Persistent Autonomous Learning

## 1. Database Migrations & New Tables
Added two additive SQLAlchemy models in `storage/models/knowledge.py` (created via `init_db()` without altering existing tables or 768-dim pgvector columns):
- **`structured_knowledge_facts`**: Stores `id`, `document_id` (FK `documents.id` ON DELETE CASCADE), `source_version`, `fact_category`, `fact_type`, `subject`, `attributes_json`, `fact_text`, `language`, `source_page`, `source_section`, `source_evidence`, `confidence`, `verification_status` (default `unverified`), `fact_hash` (SHA-256 deduplication), `created_at`, `updated_at`.
- **`generated_knowledge_questions`**: Stores `id`, `document_id` (FK `documents.id` ON DELETE CASCADE), `fact_id` (FK `structured_knowledge_facts.id` ON DELETE CASCADE), `question_text`, `language`, `question_type`, `source_page`, `confidence`, `question_hash` (SHA-256 deduplication), `created_at`.

Database backup taken prior to migration: `backups/ai_platform_test_pre_phase10.sql`.

## 2. Pipeline Integration & Restart Recovery
Updated `services/knowledge/ingestion_worker.py`:
1. Extracts PDF pages & classifies document (`run_document_intelligence`).
2. Extracts universal structured facts (`extract_universal_facts`) and generates questions (`generate_universal_questions`).
3. Persists facts & questions into PostgreSQL with `fact_hash` / `question_hash` deduplication before chunking/embedding.
4. Generates semantic chunks (`chunk_extracted_pages`) and 768-dim E5 embeddings (`embed_semantic_chunks`).
5. Updates `knowledge_ingestion_jobs` with `structured_facts_count`, `generated_questions_count`, `total_chunks`, `embedded_chunks`, and sets `status = 'draft'` (never auto-published).
6. Startup recovery in `_worker_loop()` resets any jobs left in `processing` after an interrupted restart back to `queued`.

## 3. Persisted Counts (`Jana_Seva_Odisha_Service_Guide.pdf`)
- **Job ID:** `d7a2b30d-791c-4788-b2dc-0cd664ecac78`
- **Document ID:** `6b6bc770-f224-4661-98e8-bfcff02807d5`
- **Status:** `draft`
- **Structured Facts Persisted:** `50`
- **Generated Questions Persisted:** `16`
- **Semantic Chunks & E5 Embeddings:** `24` / `24`

## 4. Authenticated Knowledge APIs (`api/routes/knowledge_management.py`)
- `GET /api/v1/knowledge/documents/{document_id}/facts` (supports `category` & `verification_status` filters)
- `GET /api/v1/knowledge/facts/{fact_id}`
- `GET /api/v1/knowledge/documents/{document_id}/questions` (supports `language` filter)
- `GET /api/v1/knowledge/jobs/{job_id}/learning`

## 5. Remaining Limitations
- Single-worker `asyncio` loop; multi-worker deployments would need `SELECT ... FOR UPDATE SKIP LOCKED`.
- `UniversalQuestion` currently generates English-template questions by default unless multilingual templates are explicitly invoked.
