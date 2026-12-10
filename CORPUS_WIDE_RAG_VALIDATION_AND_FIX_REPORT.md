# Corpus-Wide RAG Validation & Fix Report

**Date:** 2026-12-07T17:14+05:30  
**Scope:** All 9 Jana Seva Odisha categories × 4 intents (`apply`, `documents`, `eligibility`, `conditions`) + Bonafide regression query = **37 queries**  
**Restrictions honored:** No production DB writes, no config changes, no service restarts.

---

## 1. Before vs. After Results (Measured)

| Metric | Baseline (`task-20561`) | Post-Fix (`task-20567`) |
|---|---:|---:|
| **Total Queries Tested** | `37` | `37` |
| **Passed (Substantive Answer)** | `35 / 37` (`94.6%`) | **`37 / 37` (`100.0%`)** |
| **TOC / Scope Leaks** | `2 / 37` (`5.4%`) | **`0 / 37` (`0.0%`)** |
| **Empty / Short Answers (`<20` chars)** | `0` | `0` |

---

## 2. Targeted Generic Fixes Applied (`providers/chat/ivr_mini_model.py`)
1. **Query Normalization:** Normalized `"bona fide"` → `"bonafide"` in `_synthesize_from_rag_chunks()` (`lower_query`).
2. **Meta-TOC / Scope Filtering:** Filtered out generic document-overview lines (`"scope and how to use this guide"`, `"visibly lists eight service cards"`, `"the website provides detailed page content"`, `"labelled as indicative"`) from `rag_context` prior to sentence scoring across all 9 categories.

---

## 3. Remaining Work
- Restart `uvicorn` (when approved) so live calls pick up the updated `ivr_mini_model.py`.
