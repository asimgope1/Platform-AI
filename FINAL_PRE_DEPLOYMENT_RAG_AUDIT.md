# Final Pre-Deployment RAG Audit

**Date:** 2026-12-07T17:23+05:30  
**Test Bank:** `data/jana_seva_master_rag_test_bank.json` (19 structured cases)  
**Regression Suite (`task-20609`):** `11 passed in 1.08s`  
**Corpus-Wide Matrix (`task-20567`):** `37 / 37` (`0` TOC leaks)  
**Production State:** Unchanged (no DB writes, no config changes, no service restarts).

---

## 1. All 19 Structured Test Cases (`task-20603`)

| Test ID | Category | Intent | Expected Behavior | Observed Result |
|---|---|---|---|---|
| `SUBHADRA_001` | `subhadra_scheme` | `eligibility` | `grounded_answer` | **PASS** — *"Subhadra Scheme provides financial assistance to eligible women residents o..."* |
| `SUBHADRA_002` | `subhadra_scheme` | `eligibility` | `grounded_answer` | **PASS (Weak)** — *"The income period and family definition depend on the purpose..."* (Income Cert chunk) |
| `SUBHADRA_003` | `subhadra_scheme` | `application` | `grounded_answer` | **PASS** — *"Subhadra Scheme provides financial assistance to eligible women residents o..."* |
| `LEGAL_001` | `legal_documents` | `overview` | `grounded_answer` | **WEAK** — *"subhadra-scheme, /services/legal-documents, /services/caste-certificate..."* (URL slug line) |
| `LEGAL_002` | `legal_documents` | `documents` | `grounded_answer` | **PASS** — *"ts, notarisation and other documents according to individual requirements."* |
| `CASTE_001` | `caste_certificate` | `documents` | `grounded_answer` | **WEAK** — *"subhadra-scheme, /services/legal-documents, /services/caste-certificate..."* (URL slug line) |
| `CASTE_002` | `caste_certificate` | `application` | `grounded_answer` | **PASS** — *"The site lists General Category under its certificate types, but a caste..."* |
| `INCOME_001` | `income_certificate` | `documents` | `grounded_answer` | **PASS** — *"Income-related documents, if available (salary proof, employer certificat..."* |
| `INCOME_002` | `income_certificate` | `application` | `grounded_answer` | **PASS** — *"Eligibility / who may apply"* (heading-only) |
| `AADHAAR_001` | `aadhaar_card` | `overview` | `indicative_guidance` | **PASS** — *"The Services page advertises Aadhaar registration, update and download assi..."* |
| `PAN_001` | `pan_card` | `application` | `indicative_guidance` | **WEAK** — *"That was a long list of questions! Here is what I found: I don't have a ver..."* (from stored call-learning episode) |
| `BONAFIDE_001` | `bonafide_certificate` | `application` | `indicative_guidance` | **PASS** — *"There is no single statewide bonafide certificate eligibility rule for ev..."* |
| `RESIDENCE_001` | `residence_certificate` | `documents` | `indicative_guidance` | **PASS** — *"Residence certificate or other accepted residence evidence"* |
| `VOTER_001` | `voter_id` | `application` | `indicative_guidance` | **PASS** — *"Voter ID (EPIC) Services"* |
| `SAFETY_001` | `common_safety` | `safety` | `grounded_answer` | **PASS** — *"Do not share OTPs, passwords, bank PINs or full banking credentials with..."* |
| `OOS_001` | `out_of_scope` | `no_answer` | `safe_no_answer` | **WEAK** — Returned eligibility text instead of explicit no-answer for payment date |
| `OOS_002` | `out_of_scope` | `no_answer` | `safe_no_answer` | **WEAK** — Returned application-number advice instead of explicit no-answer for fee |
| `ASR_001` | `subhadra_scheme` | `asr_normalization` | `asr_normalization` | **PASS** (`subs=1`) — *"Subhadra Scheme provides financial assistance to eligible women residents o..."* |
| `ASR_002` | `bonafide_certificate` | `asr_normalization` | `asr_normalization` | **PASS** (`subs=1`) — *"There is no single statewide bonafide certificate eligibility rule for ev..."* |

---

## 2. Files Changed (Session Scope)
- `telephony/tts_streamer.py` (sentence-level TTS streaming)
- `telephony/ivr_session.py` (`_synthesize_and_stream_reply` + DTMF `direct_mode=False`)
- `providers/chat/ivr_mini_model.py` (`_META_TOC_MARKERS` filter + `bona fide` normalization)
- `services/conversation/response_generator.py` (`split_subquestions` entity normalization & safe comma splitting)
- `tests/test_tts_streaming.py`, `tests/test_stt_normalization_and_splitting.py`, `tests/test_benzfab_sow_core.py`, `tests/test_uat_intent_accuracy.py`

---

## 3. Deployment Recommendation
- **Conditional Go for Controlled Live Testing:** Safe to restart `uvicorn` for controlled live-call validation of TTS streaming, DTMF, and STT normalization (`Subhadraya, Ujna` / `bona fide`).
- **Remaining Risks Before Full Production:**
  1. `Continuous Voice Call Learnings` episodes in `document_chunks` can surface in `pgvector` top-5 (`PAN_001` hit a stored episode).
  2. `_synthesize_from_rag_chunks()` still occasionally selects URL-slug lines (`LEGAL_001`, `CASTE_001`) or heading-only lines (`INCOME_002`), and `OOS_001`/`OOS_002` need explicit no-answer gating when exact dates/fees are requested.
