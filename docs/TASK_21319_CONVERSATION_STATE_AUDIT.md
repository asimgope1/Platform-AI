# Task 21319 — Conversation-State Lifecycle Stabilization

**Date:** 2026-12-08  
**Status:** COMPLETE (automated-test verified; live-call not yet verified)  
**Environment:** `ai_platform_test` only — production isolation still **unverified** (single configured DB).

Depends on: Phase 0, Task 21317, Task 21318.

---

## 1. Existing architecture and state ownership

| Layer | Owner | Notes |
|---|---|---|
| Per-call session | `IVRCallSession` in [`telephony/ivr_session.py`](../telephony/ivr_session.py) | Created per `call_uuid` in `pbx_connector` (`_ivr_sessions` map) |
| Conversation / emotion / transfer flags | `ConversationState` in [`telephony/intelligence/session_state.py`](../telephony/intelligence/session_state.py) | In-memory, call-scoped |
| Rolling transcript | `IVRCallSession._history` | Cleared on call end |
| Answer generation | `RAGFirstResponseGenerator` | Previously treated bare Yes/Continue as a generic clarification with **no pending context** |
| Playback / barge-in | `_stop_playback` / `_playback_task` | Cancels TTS; previously did not version dialogue offers |

**Root causes of confirmation loops / stale context**

1. Bare Yes/Continue short-circuit ignored pending informational offers and active topics.
2. Affirmations like `Yes, please.` bypassed exact-token matching (`yesplease`) and fell into RAG as a new query.
3. Mini-brain “would you like me to proceed?” created an action-shaped prompt without a structured pending-info object.
4. Interrupted TTS did not invalidate undelivered confirmation offers.
5. No explicit `turn_id` / `reply_seq` for rejecting stale async effects.

---

## 2. State-transition table (informational IVR)

| Previous | Trigger | New | Required context | Timeout | Cleanup |
|---|---|---|---|---|---|
| IDLE | Caller question | PROCESSING_QUERY | `call_uuid`, `turn_id++` | — | — |
| PROCESSING_QUERY | Answer ready | ANSWERING / IDLE | reply text | — | — |
| IDLE/ANSWERING | Reply offers continue | AWAITING_INFO_CONTINUE | `PendingInfoOffer` (120s expiry) | expire → inactive | clear on expiry/no |
| AWAITING_INFO_CONTINUE | Yes/Continue | PROCESSING_QUERY → answer | active pending | — | mark confirmed, clear pending |
| AWAITING_INFO_CONTINUE | No/Cancel | IDLE | — | — | clear pending only |
| Any | Barge-in during TTS | INTERRUPTED | `reply_seq++` | — | clear pending if `pending.turn_id == turn_id` |
| Any | Call end | IDLE (after CANCELLED) | — | — | clear pending, compound map, history |

**Invalid:** inventing a government submission `pending_action`; executing affirmations without pending/topic; sharing state across `call_uuid`s.

Supported pending type for this milestone: **informational continue only** (`PendingInfoOffer`). No unsupported application-submit actions.

---

## 3. Changes made (exact paths)

| File | Change |
|---|---|
| [`services/conversation/dialogue_state.py`](../services/conversation/dialogue_state.py) | **New** — pending-info model, affirm/negate detection, follow-up expansion, resume query builder |
| [`telephony/intelligence/session_state.py`](../telephony/intelligence/session_state.py) | Added dialogue fields; `to_intelligence_context` embeds dialogue snapshot |
| [`services/conversation/response_generator.py`](../services/conversation/response_generator.py) | Affirmatives resolve pending/topic; negatives decline; short follow-ups bind to `active_topic` |
| [`telephony/ivr_session.py`](../telephony/ivr_session.py) | Turn bookkeeping; inject dialogue into intelligence context; set/clear pending; barge-in / call-end cleanup |
| [`tests/test_conversation_state_lifecycle.py`](../tests/test_conversation_state_lifecycle.py) | **New** regression suite |

**Not changed:** embeddings, chunking, ranking, SLM weights, voice-call isolation, guide corpus (24/31 counts).

---

## 4. Before / after examples

| Scenario | Before | After |
|---|---|---|
| Assistant offers continue; caller says `Yes.` | Generic “cannot submit… which service?” or unrelated RAG | Resume informational query for pending topic/aspect |
| `Continue.` with no pending | Same confirmation loop risk / generic clarifying submission denial | Ask what to continue (eligibility/docs/steps) — **no proceed loop** |
| `Yes, please.` | Often bypassed bare-token guard → wrong RAG | Treated as affirmative via phrase detector |
| Barge-in mid-TTS after offer | Pending offer could linger | Same-turn pending cleared; `reply_seq` bumped |
| Two calls | Separate `IVRCallSession` / `ConversationState` | Unchanged ownership; dialogue fields remain per instance |

---

## 5. Tests added and results

**Executed:**

```text
pytest tests/test_conversation_state_lifecycle.py \
       tests/test_stt_normalization_and_splitting.py::test_continue_confirmation_does_not_loop \
       tests/test_rag_timeout_fallback.py::test_source_type_voice_call_excluded_even_without_episode_prefix \
       tests/test_slm_source_isolation.py \
       tests/test_guide_section_labels.py -q
→ 16 passed in 1.20s
```

Covered behaviours (automated):

1. Yes with active pending → resumes topic (no proceed loop)  
2. Continue without pending → clarification  
3. No → decline source  
4. Affirm/negate detection including `Yes, please.`  
5. Pending expiry  
6. Follow-up expansion to active topic  
7. Compound topic detection (PAN + Bonafide)  
8. Call-uuid state isolation (two `ConversationState` instances)  
9. Interrupt clears same-turn pending  
10. Source-isolation / SLM / section-label regressions still green  

**Not automated in this pass (explicit):** full TTS interrupt matrix, WebSocket reconnect, STT failure recovery, true parallel live Asterisk concurrency.

---

## 6. Concurrent-call isolation

| Check | Result |
|---|---|
| Architecture: one `IVRCallSession` per `call_uuid` | Implemented (existing `pbx_connector._ivr_sessions`) |
| Dialogue fields on `ConversationState` | Call-scoped |
| Unit isolation of two states | Automated-test verified |
| Live dual-call on PBX | **Not yet verified** |

---

## 7. Interruption / recovery

| Check | Result |
|---|---|
| Barge-in bumps `reply_seq` + sets INTERRUPTED | Implemented |
| Clears undelivered same-turn `pending_info` | Implemented |
| Unit simulation of interrupt cleanup | Automated-test verified |
| Live barge-in / stale completion / WS reconnect | **Not yet verified** |

---

## 8. Observability

Per turn, intelligence context / state now carries:

- `call_uuid`, `turn_id`, `reply_seq`
- `dialogue_state`, `active_topic`, `last_user_query`
- `pending_info` (action_id, status, topic, aspect, expiry)
- `compound_topics` status map

Logged on pending confirm resume and interrupt clear. Full structured turn diagnostic object (STT→TTS) remains a follow-on enhancement.

---

## 9. Known limitations

1. **Live-call verification pending** — required before release claims.  
2. Informational “proceed?” prompts from mini-brain still exist as text; they are now captured as `PendingInfoOffer` when detected, but ideally informational answers should offer “continue with steps/docs” without implying submission.  
3. Compound per-topic completion is best-effort (marks `done` when topic name appears in reply).  
4. Pending expiry is checked on resolve; no background sweeper.  
5. Single DB `ai_platform_test` — do not claim production isolation.  
6. Corpus unchanged: **24** guide chunks, **31** voice-call excluded.

---

## 10. Verification matrix (required distinction)

| Capability | Implemented | Automated-test verified | Live-call verified |
|---|---|---|---|
| Pending-info affirm resume | Yes | Yes | No |
| Affirm without pending → clarify | Yes | Yes | No |
| Negative clears pending | Yes | Yes | No |
| Follow-up topic binding | Yes | Yes | No |
| Compound topic detection | Yes | Yes | No |
| Barge-in pending invalidation | Yes | Yes (unit) | No |
| Call-end cleanup | Yes | No (code path) | No |
| Dual-call isolation | Yes (architecture) | Yes (unit) | No |
| Source isolation preserved | Yes | Yes | n/a |

A green unit suite alone is **not** proof of reliable live-call behaviour.

---

## 11. GO / NO-GO for Task 21320

### GO — Task 21320 (retrieval ranking & evidence acceptance)

Conversation-state lifecycle is implemented and automated-test verified with source-isolation regressions intact.

### Do not treat as production-ready

Require live-call validation of Yes/Continue, barge-in, and concurrent calls in a later telephony task (21323) before release.
