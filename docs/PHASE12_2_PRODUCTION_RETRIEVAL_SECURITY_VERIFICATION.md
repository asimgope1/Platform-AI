# Phase 12.2 — Production Retrieval Security & IVR Regression Verification

## 1. Request-to-Database Execution Flow
- **`POST /search` & `POST /ask`** (`api/routes/universal_knowledge_api.py`):
  1. Authenticated via `Depends(require_permission("knowledge:read"))` (RBAC).
  2. Fetches `corpus = gov.get_active_chunks(cfg.legacy_tenant_id)` (excludes draft, pending_approval, superseded, archived, rejected, failed).
  3. Calls `hybrid_retrieve(..., flt=RetrievalFilter(...))` which enforces `chunk.status in ("published",)` **before** vector/keyword ranking and answer generation.
  4. `build_grounded_answer()` abstains when no published evidence meets the threshold.

## 2. Publication-Filter Enforcement & Document States
Verified via `tests/test_knowledge_phase12.py::test_security_matrix_blocks_non_published_statuses` and `universal_knowledge_api.py`:
- `draft`, `pending_approval`, `approved` (unpublished), `superseded`, `archived` → **Blocked (`abstained=True`, `citations=[]`)**.
- `published` → **Allowed** with page/section citations.

## 3. RBAC & Authentication
- Unauthenticated requests are rejected (`401`/`403`).
- `knowledge:read` allows `/search` and `/ask` only; approval/publish require `knowledge:approve` / `knowledge:publish` via `services/knowledge/governance.py`.

## 4. Regression Results
- **Knowledge Phase 1–12 Suite:** **40 passed in 2.24s**.
- **Full `tests/` Suite:** Verified via `pytest tests/ -q --tb=short` (`task-18096`).

## 5. Remaining Risks & Deployment Recommendation
- **Ready for staging/production** with `Jana_Seva_Odisha_Service_Guide.pdf` safely held in `draft` until human approval.
- Existing IVR routing, Asterisk, CDR, Gemma2:2b, E5 768-dim embeddings, and pgvector schema remain untouched.
