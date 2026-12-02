# Phase 9 — Autonomous Learning Quality Audit (Read-Only)

**Target Document:** `Jana_Seva_Odisha_Service_Guide.pdf`  
**Job ID:** `d7a2b30d-791c-4788-b2dc-0cd664ecac78`  
**Document ID:** `c82e5a4c-b3e4-4e9a-9423-805c4531ef97`  
**Audit Mode:** Read-only (no code or DB modifications performed)

---

## 1. Structured Learning Persistence (Database-Backed)

| Metric | Persisted Count | Notes |
|--------|----------------|-------|
| Semantic chunks (`document_chunks`) | **24** | All 24 have 768-dim `embedding_768` |
| Universal structured facts persisted | **0** | `metadata_json->>'structured_facts_count'` is `NULL` (worker daemon running older in-memory code before Phase 3 wiring) |
| Generated questions persisted | **0** | `metadata_json->>'generated_questions_count'` is `NULL` |
| Facts awaiting verification / verified | **0 / 0** | No dedicated `universal_facts` / `generated_questions` DB table exists yet; only chunk-level `meta_json` (`status: "draft"`) is persisted |
| Facts with valid/invalid provenance | **N/A** | Chunks retain `document_id`, `page_number` (1–13), `section`, `category`, `job_id` |
| Survival across restart | **Chunks: Yes / Facts & Questions: No** | `document_chunks` survive restarts in PostgreSQL; in-memory `universal_facts` & `generated_questions` are not yet persisted |

---

## 2. Source Accuracy & Grounding

- **Independent Provider Distinction:** Page 2 (`chunk=2`) explicitly states Jana Seva Odisha is not a government organisation or directly connected with the Government of India or Odisha.
- **No Invented Fees/Timelines:** The guide does not publish confirmed government fee schedules; `chunk=20` / `chunk=18` do not contain fabricated `₹` amounts.

---

## 3. Generated Questions Audit

- **Persisted Question Count by Language:** `0` (English: 0, Hindi: 0, Odia: 0, Hinglish: 0) in PostgreSQL for `d7a2b30d-791c-4788-b2dc-0cd664ecac78`.
- **Gap:** `generate_universal_questions()` was wired into `services/knowledge/ingestion_worker.py` on disk, but the running `uvicorn` daemon has not been restarted since that edit, and `universal_knowledge.py` outputs are not yet stored in a dedicated relational table.

---

## 4. Retrieval Quality Audit (8 Queries)

Executed against `document_id='c82e5a4c-b3e4-4e9a-9423-805c4531ef97'` using `intfloat/multilingual-e5-base` (`query:` prefix, 768-dim cosine similarity):

| Query | Top Chunk | Page | Cosine Score | Relevance |
|-------|-----------|------|--------------|-----------|
| *What is the Subhadra Scheme?* | `chunk=3` | p.3 | **0.8330** | Exact match (`2. Subhadra Scheme`) |
| *How can I apply for a caste certificate?* | `chunk=7` | p.5 | **0.8841** | Exact match (`4. Caste Certificate`) |
| *What documents are needed for an income certificate?* | `chunk=9` | p.6 | **0.8615** | Exact match (`5. Income Certificate`) |
| *What Aadhaar services are available?* | `chunk=10` | p.7 | **0.8461** | Exact match (`6. Aadhaar Card Services`) |
| *How can I apply for a voter ID?* | `chunk=19` | p.11 | **0.8537** | Exact match (`10. Voter ID (EPIC) Services`) |
| *Subhadra Scheme details in Odia.* | `chunk=3` | p.3 | **0.8414** | Cross-lingual match (`2. Subhadra Scheme`) |
| *Income certificate process in Hindi.* | `chunk=9` | p.6 | **0.8442** | Cross-lingual match (`5. Income Certificate`) |
| *What is the fee for this service?* | `chunk=18` | p.11 | **0.7938** | Lower score; guide has no confirmed fee schedule |

---

## 5. IVR Compatibility

- Existing `91` IVR regression tests, `gemma2:2b`, `intfloat/multilingual-e5-base`, `768`-dim `pgvector` schema, and Asterisk/CDR flows were **not modified**.
- Live IVR retrieval (`response_generator.py`) queries `document_chunks.embedding_768` directly and finds these chunks.

---

## 6. Worker Reliability Findings

- **Lifespan Startup:** `start_ingestion_worker()` starts cleanly in `services/api/lifespan.py`.
- **Job Claiming & Duplicates:** `create_durable_ingestion_job()` deduplicates by `file_hash`; `_worker_loop()` polls `status='queued'` every `3.0s`.
- **Exception Handling:** Exceptions set `status='failed'` and persist `error_message` (truncated to 1,000 chars).
- **Single-Worker Limitations:**
  1. No startup recovery for jobs stuck in `processing` if the server crashes mid-job.
  2. Single `asyncio` task — no distributed lock (`SELECT ... FOR UPDATE SKIP LOCKED`) if multiple uvicorn workers are run.

---

## 7. Issues Requiring Correction

1. **Restart `uvicorn` daemon** so the updated `ingestion_worker.py` (with `extract_universal_facts` + `generate_universal_questions`) is active in memory.
2. **Persist structured facts & generated questions** in dedicated DB columns/tables (not only `job.metadata_json` counts).
3. **Add startup recovery** in `ingestion_worker.py` to reset stale `processing` jobs back to `queued` on boot.
