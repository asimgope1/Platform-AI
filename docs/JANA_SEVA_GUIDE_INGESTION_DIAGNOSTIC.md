# Jana Seva Guide Ingestion Diagnostic Report

## 1. Uploaded Document & Job Identity
- **Original Filename:** `Jana_Seva_Odisha_Service_Guide.pdf`
- **Job ID:** `d7a2b30d-791c-4788-b2dc-0cd664ecac78`
- **Document ID:** `c82e5a4c-b3e4-4e9a-9423-805c4531ef97` (reprocessed; previously `752c3cd2-0399-48b0-86e1-335c6860f622`)
- **Tenant ID:** `879e9bda-8049-4824-9aa0-fc5e9f0012d9`
- **Status:** `draft` (not auto-published)
- **Storage Path:** `data/knowledge_uploads/879e9bda-8049-4824-9aa0-fc5e9f0012d9/d7a2b30d-791c-4788-b2dc-0cd664ecac78/Jana_Seva_Odisha_Service_Guide.pdf`

## 2. Exact Failure Stage & Root Cause
1. **Master-Key Tenant FK Violation (fixed):** `POST /api/v1/knowledge/ingest` with `MASTER_API_KEY` resolved `tenant_id="tenant-master"` (no row in `tenants`), causing `ForeignKeyViolationError` on `knowledge_ingestion_jobs_tenant_id_fkey`.
2. **Missing Background Worker Loop (fixed):** Uploaded jobs remained in `queued` status because no worker loop was started in `services/api/lifespan.py`.
3. **Phase 3 Autonomous Learning Not Wired (fixed):** `services/knowledge/ingestion_worker.py` ran Phase 2 (`run_document_intelligence`) and Phase 4 (`chunk_extracted_pages`, `embed_semantic_chunks`) but never invoked Phase 3 (`extract_universal_facts`, `generate_universal_questions`).

## 3. Page-by-Page Extraction Summary (13 Pages)
- `ocr_required=False`, `ocr_applied=False` (all 13 pages contain extractable text)
- Page 1: 649 chars | Page 2: 2,116 chars | Page 3: 1,498 chars | Page 4: 1,501 chars
- Page 5: 1,467 chars | Page 6: 1,174 chars | Page 7: 1,600 chars | Page 8: 1,333 chars
- Page 9: 1,297 chars | Page 10: 1,420 chars | Page 11: 1,577 chars | Page 12: 3,246 chars | Page 13: 86 chars

## 4. Chunks, Embeddings & Retrieval
- **Semantic Chunks:** `24` (covering Pages 1–13, `chunk_index` `0`–`23`)
- **Embeddings:** `24` (`768`-dim `intfloat/multilingual-e5-base` with `passage:` prefix in `document_chunks.embedding_768`)
- **Retrieval Test Results:**
  - *"What is Subhadra Scheme and how can I apply?"* → `chunk=3` (p.3), score `0.8608`
  - *"How to apply for Caste Certificate?"* → `chunk=7` (p.5), score `0.8836`
  - *"How to apply for Voter ID or electoral service?"* → `chunk=19` (p.11), score `0.8820`

## 5. Files Changed & Regression Test
- `api/routes/knowledge_management.py`: Resolve `tenant-master` to default tenant UUID on `/ingest` and `/jobs/{job_id}`.
- `services/knowledge/ingestion_worker.py`: Added background worker loop + wired `extract_universal_facts()` and `generate_universal_questions()`.
- `services/api/lifespan.py`: Started/stopped `ingestion_worker`.
- `tests/test_ingestion_worker_learning.py`: Added regression test (`1 passed in 0.09s`).

## 6. Remaining Limitations
- The running `uvicorn` daemon (`task-17836`) needs a restart to load the newly wired Phase 3 `extract_universal_facts` / `generate_universal_questions` code into memory.
