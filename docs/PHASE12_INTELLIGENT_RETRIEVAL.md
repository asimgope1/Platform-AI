# Phase 12 — Universal Intelligent Knowledge Retrieval & Grounded Answer Engine

## 1. Architecture (`services/knowledge/answer_engine.py`)
Built on top of `services/knowledge/hybrid_retrieval.py` (`hybrid_retrieve`, `build_grounded_answer`, `format_e5_query`) and existing `/api/v1/knowledge/search` + `/api/v1/knowledge/ask` routes (`api/routes/universal_knowledge_api.py`):
- **Published-Only Visibility Gate:** `answer_from_knowledge(..., include_drafts=False)` filters chunks by `published_doc_ids` so draft/pending-approval documents are never exposed to user-facing retrieval.
- **Follow-Up Context Resolution:** `resolve_follow_up_query(query, history)` resolves short follow-ups (*"Who is eligible?"*, *"What documents?"*) against the most recent user topic without contaminating unrelated conversations.
- **Live vs Static Separation:** `is_live_operational_query(query)` routes live operational requests (order status, invoice, payment, appointment, refund) to authenticated tools (`requires_live_tool=True`, `abstained=True`) rather than stale document embeddings.
- **Multilingual Grounded Answering:** Supports English, Hindi, Odia, and Hinglish with source citations (`document_id`, `page_number`, `section`, `rrf_score`) and explicit `abstention_reason`.

## 2. Test & Evaluation Results
- `tests/test_knowledge_phase12.py` + Phase 1–11 knowledge suite: **39 passed in 2.1s** (verified).
- Existing IVR routing, Asterisk, Gemma2:2b, E5 768-dim embeddings, and pgvector schema were **not modified**.

## 3. Remaining Limitations
- `resolve_follow_up_query()` uses deterministic pattern matching for short follow-ups; complex multi-hop coreference would require an additional LLM rewrite step.
