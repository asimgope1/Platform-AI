# Task 21321 — Contextual STT Normalization and Compound-Query Interpretation

**Date:** 2026-12-08  
**Status:** COMPLETE (automated-test verified; **audio-level and live-call not verified**)  
**Environment:** `ai_platform_test` only — production isolation still **unverified**.

Depends on: Phase 0, Tasks 21317–21320.

---

## Final verification labels

| Layer | Status |
|---|---|
| **Implemented** | Transcript identity fields; contextual service-name normalization; clarification policy; compound topic/subquestion interpretation; dialogue-state integration for pending clarification |
| **Automated-test verified** | `tests/test_stt_compound_21321.py` **31 passed**; STT splitting **4 passed**; conversation-state lifecycle **passed**; Task 21320 evidence tests **14 passed**; source/voice isolation **2 passed** |
| **Audio-level verified** | **No** — mocked transcripts only |
| **Live-call verified** | **No** |
| **Not yet verified** | Real Whisper ASR accuracy on telephony audio; concurrent live isolation; production DB isolation; answer abstention (Task 21322) |

**Recommendation for Task 21322:** **GO** — STT interpretation layer is conservative enough (low false-normalization) to proceed to answer generation, evidence enforcement, and abstention. Do **not** claim live speech recognition readiness from mocked tests.

---

## 1. Existing STT pipeline and data flow

```text
Asterisk PCM (8 kHz)
  → IVRCallSession buffer / VAD / enhance
  → AudioService.transcribe → WhisperLocalSpeechToTextAdapter
       (language lock; optional auto-switch; provider-side phonetic helpers)
  → _last_stt_result {text, language, …}
  → ConversationIntelligence TranscriptAnalysis
       raw_text + normalized_text (banking vocab; preserves raw)
  → RAGFirstResponseGenerator.generate_response
       1. original_transcript = exact caller/STT text (immutable)
       2. optional Ollama polish on a working copy only (does not replace original)
       3. resolve pending_clarification (Task 21321) before pending_info (21319)
       4. interpret_utterance → normalized / topics / clarify?
       5. pending_info Yes/No (Task 21319)
       6. expand_short_followup / split_subquestions / expand_retrieval_query
       7. HybridRetrievalService (Task 21320) — unchanged ranking
  → TTS
```

| Concern | Finding |
|---|---|
| Where raw transcripts are stored | `_last_stt_result`, `TranscriptAnalysis.raw_text`, `ConversationState.original_transcript`, `GeneratedResponse.original_transcript` |
| Where normalization occurs | Whisper adapter phonetics; transcript_confidence banking patterns; **new** `stt_interpretation.interpret_utterance`; optional Ollama (working copy only) |
| STT confidence / language | Whisper returns language; confidence via transcript_confidence module; used for quality gates, not forced language correction |
| Before vs after intent | Deterministic interpret runs **before** affirm/pending-info and before compound split / retrieval |
| Normalized used for | Retrieval + routing; **original kept for diagnostics / history audit** |
| Caller corrections | `resolve_clarification_reply` handles Yes / No / “I meant X” against `PendingClarification` |

**Provider:** local Whisper (not replaced). No new STT vendor.

---

## 2. Observed transcription failure patterns

From staging call episodes / prior reports (`Subhadraya, Ujna`, PAN + `one of five` / `bona fives`):

| Observed STT | Likely intent | Safe rule |
|---|---|---|
| `Subhadraya, Ujna` | Subhadra Yojana | High-confidence replace (comma-split artifact) |
| `bona fide` / `bona fives certificate` | Bonafide certificate | High-confidence when “certificate” present |
| `one of five certificate` | Bonafide certificate | High-confidence **only** with “certificate” |
| `one of five options` | Unrelated | **No** substitution |
| `dark card` + Aadhaar context / active topic | Aadhaar card | Contextual only |
| `dark card` unrelated | Unrelated | **No** substitution |
| `Tell me about the certificate` | Ambiguous | **Clarify** — do not guess |

---

## 3. Normalization rules and contextual conditions

Implemented in `services/conversation/stt_interpretation.py`:

1. **High-confidence** replacements (observed entity errors with tight patterns).
2. **Contextual** replacements require certificate/service cues **or** matching `active_topic`.
3. **Ambiguity** → short voice clarification + `PendingClarification` (candidates listed).
4. **Never** overwrite `original_transcript`.
5. **Never** global-replace bare `one of five` or unrelated `dark card`.
6. Bare `pan` in ordinary conversation is **not** expanded here; retrieval-only bare `PAN` expansion remains Task 21320 `expand_retrieval_query`.
7. Hindi/Odia script for आधार/ଆଧାର, पैन, सुभद्रा adds topic labels for routing **without translating away** the original script.

Clarification is asked when:

- Ambiguous “the certificate”
- Short certificate mention with no detectable service
- (Material service uncertainty) — prefer ask over guess

Clarification is **not** asked when the service is clear, or when active topic resolves a short follow-up.

---

## 4. Original versus normalized examples

| Original | Normalized | Reason |
|---|---|---|
| `How can I apply for bona fives certificate?` | `… bonafide certificate?` | `bona_fives_certificate` |
| `Select one of five options.` | unchanged | skipped_no_context |
| `How do I update my dark card?` (active=Aadhaar) | `… Aadhaar card?` | `dark_card_contextual` |
| `The room is dark card lighting is bad` | unchanged | `dark_card_skipped_unrelated` |
| `Tell me about the certificate` | unchanged + clarify | `ambiguous_certificate` |
| `Can you tell me about Subhadraya, Ujna?` | `… Subhadra Yojana?` | `subhadra_comma_split` |

---

## 5. Compound-query interpretation examples

| Utterance | Topics | Notes |
|---|---|---|
| PAN and Bonafide certificates | PAN Card, Bonafide Certificate | Topics detected; split via existing `split_subquestions` after normalize |
| Apply for PAN + documents for Bonafide | Both | Subquestion texts preserved |
| Subhadra eligibility + Income application | Both | Question types tagged (eligibility / application) |
| Aadhaar + PAN documents | Both | |
| `And the other one?` with pending Bonafide | Bonafide | Uses `compound_topics` pending map |
| PAN + exact fee | PAN kept; fee wording preserved | Unsupported fee left for evidence/abstention (21320/21322) |

Retrieval fusion itself was **not** redesigned (Task 21320).

---

## 6. Dialogue-state integration

Extends Task 21319 lifecycle — **no second state machine**:

| Event | Behaviour |
|---|---|
| Ambiguous STT | `AWAITING_CLARIFICATION` + `pending_clarification` |
| Yes on clarification | Confirm first candidate → resume query |
| “No, I meant Bonafide” | Correct topic → resume |
| Bare Yes without clarification | Existing pending_info / active_topic path (21319) |
| Topic change | New `detect_topics` wins on next interpret |
| Interrupt | Clears same-turn `pending_clarification` with `pending_info` |
| Call end | Clears clarification + original_transcript |

Fields: `ConversationState.pending_clarification`, `original_transcript`; `dialogue_context_from_state` exports them.

---

## 7. Files changed

| Path | Change |
|---|---|
| `services/conversation/stt_interpretation.py` | **New** — interpret / clarify / compound helpers |
| `services/conversation/response_generator.py` | Preserve original; clarification resolve; interpret before routing; response metadata |
| `services/conversation/dialogue_state.py` | Export pending_clarification / original_transcript; other-one follow-up guard |
| `telephony/intelligence/session_state.py` | `pending_clarification`, `original_transcript` |
| `telephony/ivr_session.py` | Persist clarification; interrupt/call cleanup |
| `tests/test_stt_compound_21321.py` | **New** — 31 regression cases |
| `docs/TASK_21321_STT_COMPOUND_AUDIT.md` | This report |
| `data/backups/task21321_reg_21320_current.json` | 21320 benchmark regression artifact |

**Not changed:** embeddings, chunking, retrieval ranking, SLM weights, source isolation join filter.

---

## 8. Automated test results

```text
pytest tests/test_stt_compound_21321.py -q
→ 31 passed

pytest tests/test_stt_normalization_and_splitting.py tests/test_conversation_state_lifecycle.py -q
→ passed (prior STT split + 21319 lifecycle)

pytest tests/knowledge/test_retrieval_evidence_21320.py -q
→ 14 passed

pytest tests/test_rag_timeout_fallback.py -k "source or voice" -q
→ 2 passed
```

Note: `test_portal_list_excluded_and_bare_ack_does_not_trigger_ticket` failed on mini-brain extractive wording (`financial-assistance programme` not in returned span). **Unrelated to STT changes**; not modified in this task.

---

## 9. Task 21320 benchmark regression

```text
python scripts/run_retrieval_benchmark_21320.py --mode current \
  --out data/backups/task21321_reg_21320_current.json
→ 73/73 pass, Recall@5 = 1.0, insufficient detection = 1.0
```

Corpus unchanged: **24** pdf guide chunks, **31** voice_call (excluded).

---

## 10. False-normalization analysis

| Case | Normalized? | Acceptable? |
|---|---|---|
| `one of five options` | No | Yes — critical false-norm avoidance |
| `dark card` unrelated | No | Yes |
| `bona fives certificate` | Yes → bonafide | Yes — high confidence |
| Ambiguous “the certificate” | Clarify, no guess | Yes |
| Hindi आधार utterance | Script kept; topic labeled | Yes |

**Policy:** incorrect service substitution is treated as worse than one clarification. Automated suite encodes that preference.

---

## 11. Known limitations

1. **No audio-level / live-call verification** — Whisper error rates on 8 kHz PSTN unknown here.
2. **Ollama normalizer** still optional; may diverge from deterministic rules if enabled — original transcript remains authoritative.
3. **Compound split** still relies on existing `split_subquestions` heuristics; some single-clause dual-topic utterances stay one subquestion with multi-topic annotations.
4. **Production isolation unverified**.
5. **Answer generator may still over-claim** from evidence — that is Task **21322**.

---

## 12. Explicit GO / NO-GO for Task 21322

### GO for Task 21322 — Answer generation, evidence enforcement, abstention

**Reasons**

- Original vs normalized transcript identity is enforced.
- False-normalization cases for Bonafide / dark card / ambiguous certificate are covered by tests.
- Compound topic detection works with dialogue-state clarification + 21319 lifecycle.
- Task 21320 retrieval benchmark did not regress (73/73).
- No retrieval/embedding/SLM/production changes.

### NO-GO claims

- Live STT accuracy
- Audio-level verification
- Production readiness
- Safe factual answering without abstention (next gate)

---

## Metrics summary (offline / mocked)

| Metric | Result |
|---|---|
| Transcript identity preserved | Pass (suite) |
| Service-name normalization (contextual) | Pass |
| Compound topic detection | Pass |
| Clarification accuracy | Pass (confirm / reject / meant) |
| False normalization (critical cases) | **0** on suite cases designed to catch it |
| Negation preservation | Pass |
| 21320 retrieval regression | **73/73** |
