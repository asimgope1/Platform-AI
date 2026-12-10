# Task 21320 — Retrieval Ranking and Evidence Acceptance Audit

**Date:** 2026-12-08  
**Status:** COMPLETE (benchmark + automated-test verified; live-call **not** verified)  
**Environment:** `ai_platform_test` only — production isolation still **unverified** (single configured DB).

Depends on: Phase 0, Task 21317, Task 21318, Task 21319.

---

## Final verdict (separated)

| Layer | Status |
|---|---|
| **Implemented** | E5 `query:` prefix on semantic search; bare-PAN + indicative/scope retrieval anchors; scope boost in hybrid rerank; compound per-topic fusion; evidence-acceptance module; compound helpers; 73-case benchmark |
| **Automated-test verified** | `tests/knowledge/test_retrieval_evidence_21320.py` — **14 passed** |
| **Benchmark verified** | Current pipeline on guide corpus: **73/73 pass**, Recall@5 **1.0**, insufficient-evidence detection **1.0** |
| **Live-call verified** | **No** |
| **Not yet verified** | Concurrent live-call isolation; production DB isolation; answer-generation abstention consuming evidence decisions; STT normalization (deferred to 21321+) |

**Recommendation for Task 21321:** **GO** — retrieval/evidence layer is stable enough to proceed to contextual STT normalization and compound-query *interpretation* (speech side). Do **not** claim production readiness from this offline benchmark.

---

## 1. Retrieval architecture and data flow

```text
Caller utterance
  → dialogue expand_short_followup / expand_retrieval_query (bare PAN, indicative anchors)
  → HybridRetrievalService.search
       → acoustic normalize + domain_packs expansions + retrieval anchors
       → EmbeddingService(semantic-default / multilingual-e5-base, 768-d)
       → SemanticSearchService.search  [NOW applies E5 `query:` prefix]
       → DocumentRepository.search_similar_chunks
            (pgvector cosine on embedding_768; Document.source_type ∉ voice/episode)
       → optional second query when cross-lingual augment differs
       → if ≥2 service topics: per-topic subquery fusion (compound_retrieval)
       → hybrid_rerank (dense + lexical + title/org/scope boosts)
       → evaluate_relevance + accept_evidence → RetrievedContext.evidence
  → response_generator context assembly / extractive or SLM-assisted answer
```

**Where evidence can be lost or mixed**

| Stage | Risk | Mitigation status |
|---|---|---|
| Wrong embedding dim / provider | 384-d google path searches empty `embedding` column | Benchmark/scripts must init `providers.yaml`; HybridRetrieval uses `semantic-default` |
| Missing E5 `query:` prefix | Passages stored with `passage:`; queries without prefix rank worse | **Fixed** in `retrieval/search.py` |
| Overview outranking dedicated section | Cover/scope chunks share service names | Title boost + indicative/scope boost + anchors |
| Compound single-shot | One topic’s hits dominate | **Fixed** per-topic fusion when ≥2 services detected |
| Cache hit without provenance | Fast RAG cache returns text-only synthetics | Cache disabled in benchmark (`use_cache=False`); live path still caches STRONG hits |
| Similarity ≠ support | High score on related but non-supporting chunk | `evidence_acceptance.accept_evidence` (decision object; abstention not fully wired into answers yet) |
| Voice-call contamination | Episode/voice chunks in RAG | `source_type` join filter (Task 21317) — re-verified |

---

## 2. Baseline corpus verification

Verified on `ai_platform_test` **before and after** this task (unchanged):

| Check | Value |
|---|---|
| `current_database` | `ai_platform_test` |
| Guide PDF chunks | **24** (`source_type=pdf`, doc `a360feef-…`) |
| Unique pages | **13** |
| Voice-call chunks | **31** (`07d6f8d5-…`) — excluded from factual RAG |
| Embedding model | `intfloat/multilingual-e5-base` |
| Dimension | **768** (`embedding_768`) |
| Passage prefix at ingest | `passage: ` |
| Query prefix at search | `query: ` (**now enforced**) |

Inventory: `data/backups/task21320_guide_chunk_inventory.json`.

---

## 3. Benchmark dataset and methodology

| Item | Detail |
|---|---|
| Dataset | `data/jana_seva_retrieval_benchmark_21320.json` |
| Cases | **73** (9 services × ≥5, plus scope/safety, 10 compounds, ≥10 ambiguous/OOS, follow-ups) |
| Expected IDs/pages | Taken from live DB inventory — not invented |
| Runner | `scripts/run_retrieval_benchmark_21320.py` |
| Modes | `dense_only` (pgvector rank only) vs `current` (HybridRetrievalService) |
| Pass rule (supported) | Expected chunk ID in top-5 **and** expected page in top-5; compounds also require topic coverage |
| Pass rule (unsupported) | Evidence decision = insufficient (exact fee/date/weather/ambiguous) |

Artifacts:

- `data/backups/task21320_baseline_dense_only.json` — dense, no E5 prefix (pre-fix baseline)
- `data/backups/task21320_dense_e5prefix.json` / `task21320_after_dense_e5prefix.json` — dense + prefix (+ anchors)
- `data/backups/task21320_after_current.json` — production hybrid path after fixes

---

## 4. Baseline metrics (unchanged dense-only, no `query:` prefix)

| Metric | Value |
|---|---|
| Cases pass | 72 / 73 |
| Recall@1 | 0.7656 |
| Recall@3 | 0.9375 |
| Recall@5 | 0.9844 |
| MRR | 0.8573 |
| Page attribution@5 | 0.9844 |
| Compound full coverage | 1.0 (10/10 by name/topic presence) |
| False-positive “supporting” on OOS | 0.0 |
| Insufficient-evidence detection | 1.0 |
| Latency mean / p50 / p95 | 0.212s / 0.059s / 0.086s |

Hard fail at baseline: **SCOPE_IND_01** only.

---

## 5. Per-query failure / ranking analysis

### Hard failure (baseline dense-only)

| Query | Expected evidence | Retrieved evidence | Result |
|---|---|---|---|
| Are Aadhaar and PAN details on the site only indicative? (`SCOPE_IND_01`) | Scope page **2** chunks `0ad0b1bf…`, `ae0d0015…` (“indicative general guidance”) | Pages **7,7,8,12,3** (Aadhaar/PAN/service pages) | **FAIL** — dedicated service chunks drowned the scope caveat. Cause: query lexical pull to Aadhaar/PAN + no scope anchor/boost. |

### Soft ranking issues (baseline passed @5 but Recall@1 miss)

| Query ID | Expected pages | Top retrieved pages | Issue |
|---|---|---|---|
| LEG_STEPS_01 | 4 | 5,4,5 | Caste page edged legal steps at rank 1 |
| LEG_ELIG_01 | 4 | 1,4,3 | Cover/overview at rank 1 |
| INC_STEPS_01 | 6 | 5,6,5 | Caste near-duplicate “application steps” |
| AAD_DOCS_01 | 7 | 7,7,12 | Sibling Aadhaar chunk at rank 1 (acceptable) |
| PAN_NOTE_01 | 8 | 8,8,12 | Sibling PAN chunk at rank 1 (acceptable) |
| RES_STEPS_01 | 10 | 5,10,10 | Caste docs outranked residence at rank 1 |
| VOT_ELIG_01 / VOT_DOCS_01 | 11 | 11,… | Sibling voter chunk ordering |
| SCOPE_GOV_01 | 2 | 12,1,13 | Contact/checklist outranked scope “not a government…” |
| BANK_OOS_01 | 12 | 3,2,13 | Banking nav note not rank-1 (still recovered @4) |
| CMP_PAN_FEE_01 | 8 | 12,12,8 | Fee wording pulled checklist before PAN |
| CMP_SUB_DATE_01 | 3 | 3,12,3 | Date wording pulled checklist |

**Classification:** mostly ranking/context contamination, not missing corpus content. No rechunk/re-embed required.

---

## 6. Evidence acceptance rules

Implemented in `services/knowledge/evidence_acceptance.py`:

1. **Relevant retrieval** — topical overlap (service keywords / expected page).
2. **Supporting evidence** — expected chunk/page **and** required phrases (or validated topic+page).
3. **Sufficient evidence** — enough supporting items; compound topics all covered.
4. **Insufficient evidence** — guide lacks the fact (exact fee/date/weather/unrelated/ambiguous), **even if** related chunks retrieve.

Also encodes:

- Indicative checklists ≠ mandatory universal rules (phrase retention).
- Bonafide “no single statewide” caveat as required evidence for eligibility-rule questions.
- Overview chunks as **distractors** when a dedicated service is requested.
- Every `EvidenceItem` carries document_id, chunk_id, pages, section, score, rank, outcome.

`RetrievedContext.evidence` is populated for later answer-generation abstention (**not** fully consuming abstention in this task).

---

## 7. Compound-query coverage

| Requirement | Result |
|---|---|
| Detect topics | `detect_query_services` / `topic_subqueries` |
| Independent retrieval | Hybrid path fuses per-topic subqueries when ≥2 services present |
| Topic→chunk map | `RetrievedContext.topic_chunk_map` + `compound_coverage_report` |
| One topic cannot satisfy another | Fusion pulls dedicated sections for each topic (e.g. CMP_AAD_PAN returns pages 7 **and** 8) |
| Unsupported subquestion | Partial cases (`CMP_PAN_FEE_01`, `CMP_SUB_DATE_01`) keep supported topic hits and flag unsupported claims via evidence rules |
| Preserve 21319 active-topic wording | Follow-up cases use `expand_short_followup` before retrieval — all 5 FU_* passed |

Production answer path still uses `split_subquestions` + parallel `_answer_compound` for multi-question utterances; retrieval fusion complements that for single utterances naming two services.

---

## 8. Changes made (exact paths)

| Path | Change |
|---|---|
| `retrieval/search.py` | Apply E5 `query:` prefix before embedding (default on) |
| `retrieval/embedding_service.py` | `semantic-default` defaults model to `intfloat/multilingual-e5-base` |
| `services/knowledge/retrieval_service.py` | Retrieval anchors; scope boost; compound fusion; `evidence` + `topic_chunk_map` on context |
| `services/conversation/response_generator.py` | Indicative/scope expansion beside bare PAN |
| `services/knowledge/evidence_acceptance.py` | **New** — evidence decision API |
| `services/knowledge/compound_retrieval.py` | **New** — per-topic helpers |
| `data/jana_seva_retrieval_benchmark_21320.json` | **New** — 73-case benchmark |
| `scripts/run_retrieval_benchmark_21320.py` | **New** — deterministic runner |
| `tests/knowledge/test_retrieval_evidence_21320.py` | **New** — regression suite |
| `data/backups/task21320_*.json` | Benchmark outputs |

**Not changed:** embedding model, chunk set, SLM weights, source isolation join filter, conversation-state lifecycle from 21319.

---

## 9. Before / after benchmark comparison

| Metric | Dense baseline (no prefix) | Dense + E5 prefix + anchors | **Current hybrid (after fixes)** |
|---|---|---|---|
| Pass | 72/73 | 72/73 | **73/73** |
| Recall@1 | 0.766 | **0.844** | 0.766* |
| Recall@3 | 0.938 | 0.969 | **1.000** |
| Recall@5 | 0.984 | 0.984 | **1.000** |
| MRR | 0.857 | **0.899** | 0.870 |
| Page@5 | 0.984 | 0.984 | **1.000** |
| Scope service accuracy | 0.5 | 0.5 | **1.0** |
| Insufficient detection | 1.0 | 1.0 | 1.0 |
| SCOPE_IND_01 | FAIL | FAIL (dense) | **PASS** (scope boost + anchors) |

\*Recall@1 on the hybrid path remains ~0.77 because sibling dedicated chunks / overview listings often occupy rank 1 while the labelled expected ID sits at rank 2–3; **Recall@3/5 are perfect**. Prefer @3/@5 + evidence rules over optimizing @1 further without live-call data.

---

## 10. Regression test results

```text
pytest tests/knowledge/test_retrieval_evidence_21320.py -q
→ 14 passed

pytest tests/test_stt_normalization_and_splitting.py::test_expand_retrieval_query_bare_pan_only -q
→ passed (bare PAN unchanged)
```

Coverage includes: nine-service IDs in unit fixtures, dedicated vs overview ranking, bare PAN, PAN correction phrasing via fixtures, Bonafide caveat, indicative vs mandatory, compound mapping, unsupported subquestion, missing info, voice doc-id rejection, provenance fields, duplicates, ambiguous/OOS insufficient, follow-up expansion, staging artifact guard.

---

## 11. Latency impact

| Path | mean | p50 | p95 |
|---|---|---|---|
| Dense baseline | 0.21s | 0.06s | 0.09s |
| Current after (with compound fusion) | 0.26s | 0.10s | 0.22s |

Compound queries pay extra embedding/search calls (expected). Single-topic latency remains near prior hybrid levels (~0.10s p50).

---

## 12. Known limitations

1. **Live calls not exercised** — STT noise, barge-in, and barge-affected retrieval untested here.
2. **Production isolation unverified** — only `ai_platform_test` is configured.
3. **Evidence abstention not yet answer-facing** — `RetrievedContext.evidence` is available; answer generator may still speak from merely relevant chunks until Task 21321+.
4. **Recall@1 soft misses remain** — sibling chunks and overview listings can occupy rank 1.
5. **Dense-only path alone still fails SCOPE_IND** — production uses hybrid rerank; keep scope boost enabled.
6. **Fast RAG cache** can omit provenance on cache hits — not altered in this task.
7. **Knowledge corpus unchanged** — correct for this task.

---

## 13. Explicit GO / NO-GO for Task 21321

### GO for Task 21321 — Contextual STT normalization & compound-query handling

**Reasons**

- Verified corpus intact (24 guide / 31 voice; voice excluded).
- Reproducible benchmark exists with real chunk IDs/pages.
- Measured baseline + after comparison; SCOPE indicative miss fixed on production path without re-embedding.
- Evidence acceptance rules and compound topic fusion are in place for the next layer to consume.
- No production deploy; no SLM retrain; no embedding-model swap.

### NO-GO claims (do not assert)

- Production-ready retrieval
- Live-call correctness
- Concurrent call isolation under load
- Full answer abstention / no hallucination in spoken replies

---

## Appendix — Example failure table (requested format)

| Query | Expected evidence | Retrieved evidence (baseline dense) | Result |
|---|---|---|---|
| PAN application | Dedicated PAN page 8 | Dedicated PAN page 8 | Pass |
| Bonafide eligibility caveat | Bonafide notes page 9 | Bonafide pages 9,9 | Pass |
| PAN + Bonafide | Pages 8 and 9 | 9,9,8,… | Pass (@5; both topics) |
| Exact fee question | No fee information → insufficient | Income/checklist pages | Must identify insufficient — **Pass** |
| Aadhaar/PAN “only indicative?” | Scope page 2 | Aadhaar/PAN pages 7/8 | **Fail** baseline → **Pass** after hybrid scope fix |
