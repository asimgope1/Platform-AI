# Task 21322 — Answer Generation, Evidence Enforcement and Abstention

**Date:** 2026-12-08  
**Status:** COMPLETE (automated-test + evidence-mapping verified; **audio/live-call not verified**)  
**Environment:** `ai_platform_test` only — production isolation still **unverified**.

Depends on: Phase 0, Tasks 21317–21321.

---

## Final verification labels

| Layer | Status |
|---|---|
| **Implemented** | Evidence-bound answer gate; abstention / partial policy; caveat preservation; SLM/RAG/cache bypass locks |
| **Automated-test verified** | `tests/knowledge/test_answer_abstention_21322.py` — **28 passed**; prior 21319/21320/21321/isolation — **66 passed** (portal_list deselected as unrelated) |
| **Evidence-mapping verified** | Attributions carry document/chunk/page/section/score/rank/outcome on grounded answers |
| **Claim-level verification** | **Context-level only** (not every spoken sentence independently claim-mapped) |
| **Audio-level verified** | **No** |
| **Live-call verified** | **No** |
| **Not yet verified** | Live telephony TTS/barge-in; concurrent callers; production isolation |

**Recommendation for Task 21323:** **GO** — factual answer path is evidence-gated enough to proceed to TTS streaming, barge-in, and telephony reliability. Do **not** treat offline tests as production readiness.

---

## 1. Existing answer-generation architecture (pre-change behaviour)

```text
transcript → interpret (21321) → retrieve (21320)
  → SLM mini draft
  → Ollama polish (optional)
  → extractive / deterministic / mini-brain synthesize
  → collaborative Gemma enrich
  → return grounded=True often without evidence check
  → TTS
```

**Risk points found**

| Risk | Location | Pre-21322 |
|---|---|---|
| Unsupported model knowledge | Ollama / Gemma / SLM drafts | Prompt-only “use verified knowledge” |
| Evidence discarded | Instant paths returned SLM text without acceptance | Yes |
| Caveats omitted | Short synthesizers | Frequent |
| Fallback bypass | Semantic cache, deterministic_engine fast-path, generic mini-brain | Yes |
| Compound completeness implied | Joined sub-answers without per-topic abstention | Partial |
| `grounded=True` without proof | Many return sites | Systemic |

---

## 2. Evidence acceptance integration

`services/knowledge/answer_grounding.py` consumes Task 21320 `accept_evidence` / `EvidenceDecision`.

Every factual return on the RAG-first IVR path now goes through `_apply_answer_grounding()` in `response_generator.py`, which:

1. Loads/refreshes `EvidenceDecision` from `RetrievedContext`.
2. Runs `ground_answer(query, scored_chunks, draft=…)`.
3. Returns voice text + `answerability`, `abstained`, `evidence_attributions`.

**Evidence retained on answers**

- Document ID, chunk ID, page numbers, section label, score, rank, acceptance outcome.

**Distinctions enforced**

1. Relevant vs supporting (topic-matched dedicated sections support live answers; overview distractors do not).
2. Sufficient vs insufficient (exact fee/date/time absent → abstain or partial).
3. Similarity / `grounded=True` alone never proof — draft must pass lexical support + forbidden-invention guards.

---

## 3. Claim-level validation capability and limitations

| Capability | Status |
|---|---|
| Context-level binding to accepted chunks | **Yes** |
| Forbidden invention detection (fees, guarantees, mandatory-for-every, etc.) | **Yes** |
| Lexical overlap of answer vs evidence | **Yes** |
| Caveat injection when evidence contains caveats but draft omits them | **Yes** |
| Independent verification of every spoken sentence | **No** |

`GroundedAnswerResult.validation_mode = "context_level"`.

We do **not** claim sentence-level claim verification. Strongest safe approach within architecture: evidence-bound generation + abstention + caveat preservation, without a mandatory second LLM judge.

---

## 4. Abstention policy

| Case | Behaviour |
|---|---|
| **A. Fully answerable** | Extractive/validated draft from supporting chunks; caveats appended if needed |
| **B. Unsupported** (exact fee/date/time/OOS) | Short abstention; no model fill-in |
| **C. Partial** | Answer supported part + explicit missing-fee/date/time sentence |
| **D. Conflicting** | Reserved (numeric multi-source conflict helper exists in hybrid module; Jana Seva single-doc path rarely hits) |
| **E. Empty/rejected** | Abstention; no unrestricted fallback when `tools` absent |

Voice examples (English):

- Unsupported fee: *“The guide does not specify the exact fee. Please confirm the current fee with the relevant authority.”*
- Partial: supported process text + fee abstention sentence.
- Bonafide eligibility: preserves *no single statewide / institution-dependent* language.

---

## 5. Caveat-preservation results

| Constraint | Test | Result |
|---|---|---|
| Bonafide no statewide rule | `test_bonafide_eligibility_caveat_preserved` | Pass |
| Indicative checklist | `test_bonafide_indicative_checklist` | Pass |
| Subhadra not a guarantee | `test_subhadra_supported_with_caveat` | Pass |
| PAN no invented fee/docs | fee/doc invention tests | Pass |
| Overview vs dedicated | `test_overview_not_stronger_than_dedicated_for_eligibility` | Pass |

---

## 6. SLM / RAG / fallback safety

| Path | Enforcement |
|---|---|
| `instant_mini_brain` | Draft passed through `ground_answer` |
| `instant_rag_collab` | Same |
| `section_guide_gemma` | Same |
| Semantic cache | **Skipped** for evidence-bound answering (no bypass) |
| Deterministic fast-path before retrieval | **Removed** (was bypassing evidence) |
| Empty synthesis | Abstention instead of unrestricted Gemma when no tools |
| Voice-call chunks | Still excluded at retrieval (21317); rejected voice evidence cannot support fees |
| SLM invented fee draft | Blocked (`test_slm_draft_with_invented_fee_blocked`) |

No SLM retrain performed.

---

## 7. Compound answer behaviour

`ground_compound_answers` grounds each subquestion independently.

| Example | Behaviour |
|---|---|
| Exact PAN fee + Bonafide eligibility | Partial: fee abstention + Bonafide caveat |
| Weather + cricket | Insufficient / abstain |
| Per-topic evidence | PAN evidence does not satisfy Bonafide claims |

Production compound dispatch (`split_subquestions` → parallel `_answer_compound`) still calls `generate_response` per subquestion, each now evidence-gated.

---

## 8. Before / after examples

| Query | Before (risk) | After |
|---|---|---|
| Exact PAN fee | SLM/Gemma might invent amount | Abstain / no numeric fee |
| Bonafide eligibility | “You are eligible…” | Statewide/institution caveat preserved |
| PAN apply + exact fee | Single confident answer | Process (if supported) + fee abstention |
| Cached prior answer | Could bypass new evidence rules | Cache skipped |

---

## 9. Files changed

| Path | Change |
|---|---|
| `services/knowledge/answer_grounding.py` | **New** — grounding, abstention, partial, compound |
| `services/knowledge/evidence_acceptance.py` | Live topic-matched dedicated sections → supporting |
| `services/conversation/response_generator.py` | `_apply_answer_grounding`; gate instant/section/cache paths; response metadata |
| `tests/knowledge/test_answer_abstention_21322.py` | **New** — 28-case suite |
| `docs/TASK_21322_ANSWER_ABSTENTION_AUDIT.md` | This report |
| `data/backups/task21322_reg_21320_current.json` | Retrieval regression artifact |

**Unchanged:** embeddings, chunking, retrieval ranking, SLM weights, source isolation join, STT rules from 21321.

---

## 10. Automated test results

```text
pytest tests/knowledge/test_answer_abstention_21322.py -q
→ 28 passed

pytest tests/knowledge/test_retrieval_evidence_21320.py \
        tests/test_stt_compound_21321.py \
        tests/test_conversation_state_lifecycle.py \
        tests/test_stt_normalization_and_splitting.py \
        tests/test_rag_timeout_fallback.py -k "not portal_list" -q
→ 66 passed, 1 deselected
```

(`test_portal_list_excluded_and_bare_ack_does_not_trigger_ticket` remains an unrelated mini-brain extractive wording issue from before this task.)

---

## 11. Task 21320 benchmark results

```text
python scripts/run_retrieval_benchmark_21320.py --mode current \
  --out data/backups/task21322_reg_21320_current.json
→ 73/73 pass, Recall@5 = 1.0
```

---

## 12. Corpus / source-isolation verification

| Check | Result |
|---|---|
| Guide PDF chunks | **24** |
| Voice-call records | **31** (excluded from factual retrieval) |
| Pages represented | **13** (unchanged) |
| Unintended corpus mutation | **None** |

---

## 13. Known limitations

1. **Context-level validation**, not exhaustive per-sentence claim attribution.
2. **Live-call / audio not verified** — spoken delivery, barge-in, recovery pending Task 21323.
3. **Production isolation unverified**.
4. Gemma/tool action paths with live tools still exist for CRM actions; factual guide path is gated when `tools` empty.
5. Extractive drafts may be terse; caveat append keeps safety over style.
6. Conflicting multi-document fee logic is secondary for this single-guide deployment.

---

## 14. Explicit GO / NO-GO for Task 21323

### GO for Task 21323 — TTS streaming, barge-in, telephony reliability

**Reasons**

- Factual answers require accepted evidence or explicit abstention/partial.
- Critical caveats (Bonafide, Subhadra, indicative lists) preserved in tests.
- Exact fees/dates blocked.
- Compound partial answers work.
- Retrieval benchmark unchanged (73/73).
- No production/SLM/embedding/ranking changes.

### NO-GO claims

- Production readiness
- Live-call correctness
- Full claim-level sentence verification
- Audio-level TTS/barge-in quality (next task)

---

## Release-critical outcomes checklist

| Outcome | Status |
|---|---|
| 1. No hallucinated fees or dates | **Pass** (suite) |
| 2. No invented eligibility | **Pass** (suite) |
| 3. Caveats survive | **Pass** (suite) |
| 4. Partial answers work | **Pass** (suite) |
| 5. Traceable evidence on factual answers | **Pass** (attributions) |
