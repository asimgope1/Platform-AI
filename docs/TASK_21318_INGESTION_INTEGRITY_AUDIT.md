# Task 21318 — PDF Ingestion Integrity, Section Labels and Provenance Validation

**Date:** 2026-12-08  
**Status:** COMPLETE — **GO** for conversation-state work (Task 21319 in revised order)  
**Scope:** Audit + targeted **metadata-only** section-label repair. No embedding/chunking redesign. No SLM retrain.

Depends on: [`TASK_21317_SOURCE_ISOLATION_AUDIT.md`](TASK_21317_SOURCE_ISOLATION_AUDIT.md), [`STABILIZATION_BASELINE.md`](STABILIZATION_BASELINE.md)

---

## Clarification of the “24/24” count from Task 21317

| Concept | Count | Meaning |
|---|---|---|
| Physical PDF pages | **13** | Pages in `Jana_Seva_Odisha_Service_Guide.pdf` |
| Extracted page records | **13** | One extraction record per physical page |
| Semantic guide chunks | **24** | Page-aware chunks stored after 21317 repair |
| Unique page numbers on chunks | **13** (`1…13`) | Every physical page has ≥1 chunk |
| “24/24 verified” in 21317 | **24 chunks** | Each **chunk’s** `page_number` matched that chunk’s text against the cited physical page — **not** “24 physical pages” |

---

## 1. Environment and document identity

| Item | Value |
|---|---|
| Active DB | `ai_platform_test` @ localhost (only configured app DB — **not** a separately isolated production DB) |
| Tenant | `879e9bda-8049-4824-9aa0-fc5e9f0012d9` |
| PDF document ID | `a360feef-af2c-4f81-8af8-3959ab4e3484` |
| Voice-call document ID | `07d6f8d5-f03f-40bd-b80d-8107ee19922b` |
| PDF path | `data/knowledge_uploads/879e9bda-…/d7a2b30d-…/Jana_Seva_Odisha_Service_Guide.pdf` |

---

## 2. Current corpus counts

| Source | Count | Notes |
|---|---|---|
| Guide (`pdf`) chunks | **24** | Stable since 21317 repair |
| Voice-call chunks | **31** | IDs match 21317 pre-repair backup |
| Orphans | **0** | |
| Duplicate guide content hashes | **0** | |
| Wrong-document guide chunks | **0** | |
| Embedding dims | **768 × 24** | All present |

Voice-call ID set equality vs `data/backups/task21317_pre_repair_chunks_*.json`: **True**.

---

## 3. Original PDF physical-page inventory

| Page | Extractable chars | Chunks | Token coverage vs chunks | Service / role |
|---|---|---|---|---|
| 1 | 649 | 1 | 1.000 | Cover / directory |
| 2 | 2116 | 2 | 1.000 | Scope, independence, service list |
| 3 | 1498 | 2 | 1.000 | Subhadra |
| 4 | 1501 | 2 | 1.000 | Legal Documents |
| 5 | 1467 | 2 | 1.000 | Caste Certificate |
| 6 | 1174 | 1 | 1.000 | Income Certificate |
| 7 | 1600 | 2 | 1.000 | Aadhaar |
| 8 | 1333 | 2 | 1.000 | PAN |
| 9 | 1297 | 2 | 1.000 | Bonafide |
| 10 | 1420 | 2 | 1.000 | Residence |
| 11 | 1577 | 2 | 1.000 | Voter ID |
| 12 | 3246 | 3 | 1.000 | Additional services + safety checklist + contact/source notes |
| 13 | 86 | 1 | 1.000 | End of guide (minimal text; not fabricated) |

Raw detail: `data/backups/task21318_audit_raw.json`.

---

## 4. Page-to-chunk mapping

All 13 physical pages are represented. Distribution unchanged from 21317:

`{1:1, 2:2, 3:2, 4:2, 5:2, 6:1, 7:2, 8:2, 9:2, 10:2, 11:2, 12:3, 13:1}`.

Chunk IDs and final labels: `data/backups/task21318_section_labels_final.json`.

---

## 5. Section-label audit

### Defect found

After 21317, **all 24** `section_title` values were PDF header pollution:

`Jana Seva Odisha | Service Directory | Research date: 24 Nov 2026`

Cause: extraction set `ExtractedPage.section` from the first line (running header), and repair wrote that into chunk metadata.

### Repair performed (staging only)

- **Metadata-only** updates to `section_title` / `section` / `category` / `section_refs`.
- **No** content rewrite, **no** re-embedding, **no** chunk split/merge, **no** SLM retrain.
- Backups: `task21318_pre_section_label_repair.json`, `task21318_section_label_repairs.json`, `task21318_section_labels_final.json`.

### Final labels (summary)

Service pages 3–11 now carry true headings plus subsection qualifiers (Eligibility / Important notes / Typical steps, etc.). Page 12 split into Additional services, Common citizen checklist, and Contact/source notes. Page 13 = End of guide.

Regression: `tests/test_guide_section_labels.py` — **PASS**.

---

## 6. Text preservation audit

| Check | Result |
|---|---|
| Per-page token coverage (PDF page ↔ chunks on that page) | **1.000 on all 13 pages** |
| Missing/duplicate content groups | None detected among guide chunks |
| Critical phrase preservation | **9/9 PASS** (see below) |

| Phrase | PDF page | In chunks |
|---|---|---|
| Income limit ~2,50,000 | 3 | Yes |
| Age 18–60 | 3 | Yes |
| Up to 50,000 benefit wording | 3 | Yes |
| Aadhaar centre authorisation caveat | 7 | Yes |
| Never apply for a second PAN | 8 | Yes |
| No single statewide bonafide rule | 9 | Yes |
| Do not share OTPs | 12 | Yes |
| Not a government organisation | 2 | Yes |
| Indicative general guidance | 2 | Yes |

---

## 7. Table / list / condition audit

- Bullet/list markers (`•` / `\x7f`) preserved inside chunk text for eligibility, checklists, steps, and safety items.
- Indicative vs mandatory language retained in text (e.g. page 2 indicative guidance; page 9 statewide bonafide caveat; page 7 authorisation caveat).
- No evidence of table-column scrambling (guide is mostly prose lists, not multi-column tables).
- **Residual content noise:** running headers still appear *inside* some chunk bodies (especially page 12 start). That is extraction text, not label metadata. Acceptable for 21318; optional cleanup is a future content-normalization task — **not** a chunking redesign here.

---

## 8. Chunk boundary audit

| Observation | Assessment |
|---|---|
| One service per primary page (3–11) | Coherent |
| Subsections split across ≤2 chunks per service | Acceptable; eligibility/notes remain on correct page |
| Page 12 three-way split (nav services / checklist / contact) | Coherent after label repair |
| Unrelated multi-service merge | Not observed as primary defect |
| Conditions separated from claims | Important notes often in second chunk of a page — retrieval should fetch both for full answers (answer/evidence layer concern for later tasks) |

**No chunking strategy change.**

---

## 9. Embedding and metadata validation

| Check | Result |
|---|---|
| Model | `intfloat/multilingual-e5-base` (unchanged) |
| Dimension | 768 for all 24 guide chunks |
| Prefix convention | `passage: ` / `query: ` unchanged |
| Embeddings after label repair | **Unchanged** (metadata-only edit) |
| Invalid/missing embeddings | None |

---

## 10. Retrieval evidence report

Artifact: `data/backups/task21318_retrieval_spotcheck.json`

| Query class | Top evidence pages | Voice leaks | Evidence usable? |
|---|---|---|---|
| Subhadra eligibility | 3,3,… | 0 | Yes — Subhadra eligibility/notes |
| Legal overview | 4,4,… | 0 | Yes |
| Caste documents | 5,5,… | 0 | Yes |
| Income documents | 6,… | 0 | Yes |
| Aadhaar overview | 7,7,… | 0 | Yes |
| PAN apply | 8,8,… | 0 | Yes |
| Bonafide apply | 9,9,… | 0 | Yes |
| Residence documents | 10,10,… | 0 | Yes |
| Voter register | 11,11,… | 0 | Yes |
| OTP safety | 12,… | 0 | Yes — checklist section retrieved |
| Compound PAN + bonafide | 8,9,9 | 0 | Yes — both services in top hits |
| “Is Jana Seva government?” | weak ranking | 0 | Text exists on page 2; top-hit ranking miss — track in 21320 |
| Exact fee (OOS) | related income pages | 0 | Retrieval returns nearby guide text; **honest abstention remains answer-layer (later task)** |

---

## 11. Repairs performed

1. Section-label metadata repair for all 24 guide chunks (header pollution → service/subsection labels).
2. Page-12 label refinement (Additional services / Checklist / Contact & source notes).

Unaffected: voice-call IDs, chunk contents, embeddings, SLM files, chunk count (24).

---

## 12. Regression tests

```text
tests/test_guide_section_labels.py                                      PASS
tests/test_rag_timeout_fallback.py::test_source_type_voice_call_...     PASS
tests/test_slm_source_isolation.py                                      PASS
tests/test_rag_timeout_fallback.py::test_source_aware_retrieval_...     PASS (suite)
```

---

## 13. Production safety statement

- Only `ai_platform_test` was modified (section metadata on guide chunks).
- No separate production DB URL exists in app config — **do not claim production isolation** beyond “single working DB; no external prod host changed.”
- Voice-call factual exclusion still enforced via `source_type` join.
- No SLM retrain; no embedding model change; no RRF; no production service deploy.

---

## 14. Meaningful answers? (direct answer)

**Yes — for guide-supported questions, the corpus now contains the meaningful content required to answer.**

Evidence:

1. **Completeness:** every physical page’s extractable tokens are present in the 24 chunks (coverage 1.0).
2. **Critical facts/caveats preserved** (eligibility limits, indicative wording, Aadhaar/PAN/bonafide warnings, OTP safety).
3. **Retrieval returns the right service pages** for the nine services and for a PAN+bonafide compound probe.
4. **Labels now identify services**, so diagnostics and future evidence contracts can cite section + page meaningfully.

**Still not sufficient alone for production IVR answers:**

- Conversation-state (Yes/Continue) can still derail a correct retrieval.
- Abstention for undocumented fees/dates is not yet enforced in generation.
- Some ranking misses (e.g. “government organisation?”) need evidence-acceptance tests.
- Header text inside chunk bodies is noisy but not fatal.

So: **knowledge layer can support meaningful, guide-faithful answers; caller-experience reliability still depends on 21319+.**

---

## 15. GO / NO-GO

### GO — proceed to conversation-state lifecycle (revised Task 21319)

Gates met:

- 13 physical pages inspected and accounted for  
- 24 chunks have valid page provenance + corrected section labels  
- Text/critical caveats preserved  
- Factual retrieval remains voice-call-free  
- No chunking/embedding redesign  

### Do not move to production

Environment labelling: keep calling this the **working/test DB** until deployment config proves a true staging/prod split.
