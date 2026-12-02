# Phase 11.1 — Source Evidence Recovery & Quality Gate Verification

## 1. Root Cause of Evidence Loss
`UniversalStructuredFact` (`services/knowledge/universal_knowledge.py`) uses `extracted_value`, `original_evidence`, and `extraction_confidence`, whereas `services/knowledge/ingestion_worker.py` previously read `fact_text`, `source_evidence`, and `confidence`, resulting in empty strings persisted for all 50 facts.

## 2. Before & After Counts (`document_id: 6b6bc770-f224-4661-98e8-bfcff02807d5`)
- **Database Backup:** `backups/ai_platform_test_pre_phase11_1.sql`

| Metric | Before | After |
|--------|--------|-------|
| Total Facts | 50 | 50 |
| Facts with Non-Empty `source_evidence` | 0 / 50 (0.0%) | **50 / 50 (100.0%)** |
| Facts with Valid `source_page >= 1` | 50 / 50 | **50 / 50** |
| Unsupported Facts | 50 | **0** |
| Supported Questions | 16 / 16 | **16 / 16** |
| Conflict Count | 0 | **0** |
| `approval_allowed` | `False` | **`True`** (human approval still mandatory; status remains `draft`) |

## 3. Quality Report Persistence
Persisted in `knowledge_quality_reports` for `document_id: 6b6bc770-f224-4661-98e8-bfcff02807d5`, `job_id: d7a2b30d-791c-4788-b2dc-0cd664ecac78`:
- `source_coverage_pct = 100.0`, `unsupported_facts = 0`, `unsupported_questions = 0`, `conflict_count = 0`, `approval_allowed = True`.

## 4. Regression Tests
- `tests/test_knowledge_phase11.py` + Phase 1–10 knowledge suite: **35 passed in 1.95s**.
