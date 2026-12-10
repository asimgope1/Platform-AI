# STT Entity Normalization & Query Splitting Report

**Date:** 2026-12-07T17:18+05:30  
**Evidence:** `task-20534.log`, Call UUID `2bd1ae9e-1117-4762-93f8-2c155770e23e`

## Root Cause
In `services/conversation/response_generator.py:split_subquestions()`, any comma in Whisper's transcript (`"Can you tell me about Subhadraya, Ujna?"`) was unconditionally split into `["Can you tell me about Subhadraya", "Ujna?"]`, causing both fragments to miss RAG retrieval.

## Fixes Applied (`services/conversation/response_generator.py`)
1. **Known STT Entity Normalization:** Normalized `Subhadraya, Ujna` → `Subhadra Yojana`, `suvadra|subadra|suvardha|subhadrak` → `Subhadra`, and `bona fide` → `bonafide` before splitting.
2. **Safe Comma/Semicolon Splitting:** Comma/semicolon clauses are now split **only** when every resulting clause has `>= 3` words and begins with a question/imperative starter (`what`, `when`, `where`, `who`, `how`, `is`, `can`, `tell me`, etc.).

## Regression Tests (`pytest`)
- `tests/test_stt_normalization_and_splitting.py`: **1/1 PASSED** (all 7 queries)
- `tests/test_tts_streaming.py`: **4/4 PASSED**
- `tests/test_benzfab_sow_core.py`: **4/4 PASSED**
- `tests/test_uat_intent_accuracy.py`: **2/2 PASSED**
- **Total:** **11 passed in 0.72s** (no production DB or service restarts performed).
