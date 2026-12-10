# Bonafide Certificate RAG Failure Analysis

**Date:** 2026-12-07T17:11+05:30  
**Call UUID:** `cac850b1-08ee-4da9-8d8a-b6e292a00a0c` (`task-20534.log`)  
**Caller Question:** `"Tell me about how can I apply for bona fide certificate?"`  
**Actual AI Response:** `"Scope and how to use this guide The Jana Seva Odisha Services page visibly lists eight service cards..."`

---

## 1. Confirmed Root Causes
1. **Section Split Across 3 Chunks:** In `Jana_Seva_Odisha_Service_Guide.pdf` (`a360feef-af2c-4f81-8af8-3959ab4e3484`, `43` chunks, `768`-dim `intfloat/multilingual-e5-base`), **Section 8: Bonafide Certificate** is split across:
   - `idx=25` (`8dfe3708-420a-4f96-9ad9-d6a971082deb`): ends with `Page 9 8. Bonafide Certificate` (mixed with PAN Card).
   - `idx=26` (`ac1ea1d4-3e13-4240-9a97-e8320dfa1ff5`): eligibility (`The applicant generally needs to be a current...`).
   - `idx=27` (`90071834-a6b5-4b99-b17b-fd6b538b11bf`): `Supporting records... Typical application steps: Confirm which institution or authority must issue the certificate...` (does **not** contain the word `"Bonafide"`).
2. **Whisper Spacing (`"bona fide"` vs `"bonafide"`):** Whisper transcribed `"bona fide"` with a space.
3. **Sentence-Level Synthesizer Picked `idx=2` (`Scope`):** Because `idx=27` lacks the word `"Bonafide"` and `idx=2` (`22da15d1-3478-4866-8ac1-58617ac88869`) explicitly contains `"Bonafide Certificate"`, `ivr_mini_brain._synthesize_from_rag_chunks()` scored `idx=2`'s `"Scope and how to use this guide..."` sentence higher than `idx=27`'s `"Typical application steps"`.
4. **No Duplicate PDF Ingestion:** Only 1 `Jana_Seva_Odisha_Service_Guide.pdf` (`43` chunks) + 1 `Continuous Voice Call Learnings` (`15` chunks) exist in `documents`.

---

## 2. Top-5 `pgvector` Retrieval Results (Measured)

| Query | Top-1 | Top-2 | Top-3 | Top-4 | Top-5 | Section 8 Present? |
|---|---|---|---|---|---|---|
| `"How can I apply for a bonafide certificate?"` | `idx=27` (`0.8602`) | `idx=25` (`0.8581`) | `idx=14` (`0.8578`) | `idx=5` (`0.8415`) | `idx=8` (`0.8352`) | Yes (`25`, `27`) |
| `"What documents are required for a bonafide certificate?"` | `idx=27` (`0.8533`) | `idx=2` (`0.8421`) | `idx=25` (`0.8417`) | `idx=14` (`0.8393`) | `idx=5` (`0.8326`) | Yes (`25`, `27`) |
| `"How do I get a college bonafide certificate?"` | `idx=27` (`0.8535`) | `idx=26` (`0.8296`) | `idx=25` (`0.8296`) | `idx=14` (`0.8230`) | `idx=5` (`0.8210`) | Yes (`25`, `26`, `27`) |
| `"Bonafide certificate application process Odisha"` | `idx=25` (`0.8829`) | `idx=14` (`0.8737`) | `idx=30` (`0.8647`) | `idx=1` (`0.8611`) | `idx=18` (`0.8523`) | Yes (`25`) |

---

## 3. Recommended Fixes (Not Applied Yet)
1. **Normalize `"bona fide"` → `"bonafide"`** in query preprocessing.
2. **Filter out meta-TOC/Scope sentences** (`"Scope and how to use this guide"`, `"visibly lists eight service cards"`) in `ivr_mini_brain._synthesize_from_rag_chunks()`.
3. **Preserve section headings in every chunk** during semantic chunking so `idx=26` and `idx=27` carry `[Section: 8. Bonafide Certificate]`.
