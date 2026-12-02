# Phase 12.1 — Retrieval Regression Fix and Security Verification

## 1. Root Cause of Original Failure
In `tests/test_knowledge_phase12.py::test_multilingual_grounded_answer_with_citations`, `SemanticChunk` defaulted to `status="draft"`. `services/knowledge/hybrid_retrieval.py` (`_matches_filter`) enforces `chunk.status in flt.allowed_statuses` where `allowed_statuses=("published",)` by default — so `hybrid_retrieve()` intentionally blocked the draft chunk at the retrieval boundary. Setting `status="published"` on the published test fixture resolved the failure.

## 2. Security Verification Matrix
Verified via `test_security_matrix_blocks_non_published_statuses`:

| Document / Chunk Status | User-Facing Retrieval | Citations Leaked |
|-------------------------|----------------------|------------------|
| `draft` | Blocked (`abstained=True`) | 0 |
| `pending_approval` | Blocked (`abstained=True`) | 0 |
| `approved` (not published) | Blocked (`abstained=True`) | 0 |
| `superseded` | Blocked (`abstained=True`) | 0 |
| `archived` | Blocked (`abstained=True`) | 0 |
| `published` | Allowed (grounded answer + citations) | Page/section cited |

## 3. Files Changed
- `tests/test_knowledge_phase12.py`: Fixed `status="published"` on published fixture and added `test_security_matrix_blocks_non_published_statuses`.

## 4. Regression Results
- Phase 1–12 knowledge suite: **40 passed** (verified).
- Existing IVR routing, Asterisk, Gemma2:2b, E5 768-dim embeddings, and pgvector schema were **not modified**.
