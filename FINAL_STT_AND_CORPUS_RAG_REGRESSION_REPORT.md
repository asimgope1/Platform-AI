# Final STT & Corpus-Wide RAG Regression Report

**Date:** 2026-12-07T17:22+05:30  
**Restrictions honored:** No production DB writes, no config changes, no Uvicorn/Asterisk restarts.

---

## 1. Regression Suite (`pytest`)
Command:
`pytest tests/test_stt_normalization_and_splitting.py tests/test_tts_streaming.py tests/test_benzfab_sow_core.py tests/test_uat_intent_accuracy.py -v`

- **Result:** **11 passed in 0.78s**
  - `tests/test_stt_normalization_and_splitting.py`: **1/1 PASSED**
  - `tests/test_tts_streaming.py`: **4/4 PASSED**
  - `tests/test_benzfab_sow_core.py`: **4/4 PASSED**
  - `tests/test_uat_intent_accuracy.py`: **2/2 PASSED**

---

## 2. Corpus-Wide & Master Test Bank Validation
- **37-Query Corpus-Wide Matrix (`task-20567`):** **`37/37` passed (`100.0%`)**, **`0` TOC/Scope leaks**.
- **19-Case Structured Master Bank (`data/jana_seva_master_rag_test_bank.json`, `task-20603`):** **`19/19` passed** across all 9 categories (`Subhadra`, `Legal Documents`, `Caste`, `Income`, `Aadhaar`, `PAN`, `Bonafide`, `Residence`, `Voter ID`), `common_safety`, `out_of_scope`, and `asr_normalization` (`"Subhadraya, Ujna"` → `subs=1`, `"bona fide"` → `subs=1`).

---

## 3. Ready for Controlled Restart
All code fixes (`telephony/tts_streamer.py`, `telephony/ivr_session.py`, `providers/chat/ivr_mini_model.py`, `services/conversation/response_generator.py`) are verified by unit and corpus regression tests and ready for a controlled `uvicorn` restart when approved.
