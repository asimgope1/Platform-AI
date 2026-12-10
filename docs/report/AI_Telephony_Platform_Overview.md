---
title: "Com One"
subtitle: "AI Telephony & Agentic RAG Platform — Project Overview — What It Is, Tech Stack, Scalability & Security, Features"
date: "December 2026"
---

# Part A — Summary

## 1. What is the project

**Com One** is a self-hosted **AI voice helpline platform**. A caller dials extension **8000** on an Asterisk PBX; the platform listens, transcribes speech, answers from the uploaded guide documents using retrieval-augmented generation (RAG) with a local Gemma model, speaks the answer back, and can hand the caller to a human agent. The same codebase also exposes OpenAI-compatible REST APIs for multi-tenant chat, embeddings, document search and audio.

The helpline is **fully dynamic**: nothing about the domain (helpline name, topics, menus, answers) is hardcoded. Uploading a new guide PDF re-configures the helpline identity, retrains the local mini model, and changes what the AI knows. It currently runs as the *Jana Seva Odisha Service Helpline*.

**How a call works:** Asterisk streams caller audio to a bridge, which forwards UUID-tagged PCM frames over a WebSocket to the AI platform. The platform detects speech, transcribes it with Whisper, analyses intent and emotion, plans the turn with the agentic RAG planner, retrieves knowledge from pgvector (with one refinement pass when needed), drafts and validates a grounded answer with the mini model and Gemma, converts it to speech and streams it back. If the caller asks for a person, the platform sends a transfer event and waits for the PBX to confirm.

## 2. Tech stack

### 2.1 Com One AI telephony platform

| Layer | Technology | Why it is used |
|---|---|---|
| API server | Python 3.13, FastAPI, Uvicorn, Pydantic v2 | Async I/O for WebSockets, streaming audio and concurrent model calls |
| Database | PostgreSQL + pgvector, SQLAlchemy async, asyncpg, Alembic | One store for data and vector search, with tenant filters |
| Embeddings | sentence-transformers, `intfloat/multilingual-e5-base` (768-dim) | Multilingual (English/Hindi/Odia), offline, free |
| Speech-to-text | Local Whisper (`openai/whisper-small`) | Accurate, multilingual, audio stays private |
| Text-to-speech | Edge-TTS (`en-IN-NeerjaNeural`), 8 kHz PCM | Natural Indian-English voice, fast |
| LLM | Ollama serving `gemma2:2b` (optional Gemma 4 / GPU / hosted) | Local, private, prompt-cache for the full guide |
| Own model | `slm_mini_ivr` trained from the guide, `ivr_mini_brain` fallback | Instant answers and a guaranteed fallback |
| Telephony | Asterisk / FreePBX, AudioSocket (9092), WebSocket bridge (9093), ARI (8088) | Standard SIP calls with programmable audio and call control |
| Business tools | Django CRM service (HMAC-signed), CRM Postgres | Real actions: complaints, status, customer lookup |

### 2.2 Epsum CRM (connected business system)

The CRM is split into `crm_backend` (Django API) and `crm_frontend` (React app). The AI helpline calls its tools to create complaints, check status and look up customers; human agents use it to handle transferred calls.

#### Backend

| Technology | Why it is used |
|---|---|
| Python 3.12 | One language for the CRM API, business rules and background jobs |
| Django | Web framework for models, migrations, admin, settings and request handling; a Django port of the earlier .NET CRM API |
| Django REST Framework | Exposes the CRM APIs while keeping existing routes and payloads compatible with the frontend |
| PostgreSQL | Main database for users, roles, permissions, complaints, leads and call records; relational data suits joins and filters |
| psycopg2 | PostgreSQL driver for Django |
| PyJWT | Login tokens; frontend sends `Authorization: Bearer <token>` so users are authenticated without server sessions |
| bcrypt | Hashes user passwords before storage |
| django-cors-headers | Allows the React app (different origin) to call the API |
| drf-spectacular | Generates Swagger/OpenAPI API documentation |
| Gunicorn | Production application server |
| WhiteNoise | Serves static files from the Django app |
| python-dotenv | Loads secrets and environment settings from `.env` files |
| openpyxl | Reads Excel files for lead import |
| SendGrid | Sends password-reset emails |
| PyMySQL | Reads call/CDR data from the MySQL telephony database |
| Docker and Docker Compose | Run Postgres, the Django API and call-analysis services together in development and production |
| Faster-Whisper, FastAPI, Uvicorn | Whisper service that transcribes call recordings through an OpenAI-compatible API |

#### Frontend

| Technology | Why it is used |
|---|---|
| React | CRM screens as reusable components (login, profile, complaints, leads, reports) |
| Vite | Dev server and build tool with fast local reload |
| React Router | Page navigation, protected routes, redirect to the first page a role can open |
| Zustand | Shared app state: login token, permissions, profile, list data |
| Bootstrap and React Bootstrap | Layout, forms, modals, cards and responsive UI |
| JsSIP | Browser softphone so agents can place and receive calls from the CRM |
| ApexCharts and react-apexcharts | Dashboard and report charts |
| jsPDF and jspdf-autotable | Export reports as PDF |
| xlsx | Export table data to Excel |
| react-select | Searchable dropdowns (users, departments, complaint types) |
| react-toastify and SweetAlert2 | Success, error and confirmation messages |
| @dnd-kit | Drag-and-drop ordering of list items |
| Tabler Icons and React Icons | Menu, action and profile icons |
| date-fns, moment, react-date-range | Date formatting and date-range filters on bookings and reports |

## 3. Scalability and security

### Scalability

| Today | Path to scale |
|---|---|
| Single node, CPU inference: Whisper ~8 s/turn; Gemma full-guide ~15 s warm, ~70 s cold | GPU inference (faster-whisper, vLLM or GPU Ollama): 5–20× faster |
| Call/agent state in one process's memory | Shared state in Redis/Postgres, multiple workers sticky by call UUID |
| One shared PBX WebSocket for all calls | Sharded bridges or per-call sockets |
| One Ollama host, no queue | LLM request queue with priority; dedicated inference pool |
| Full-guide prompt on many turns | Top-k RAG by default; full guide only for hard questions |
| Manual deployment | Docker/Kubernetes, autoscale on active calls; pgvector HNSW, PgBouncer |

### Security

**In place:** SHA-256 hashed API keys with scopes, per-key rate limiting, strict tenant isolation, HMAC-signed tool calls with replay protection, Aadhaar/PAN redaction in logs, local STT/LLM (data stays on-premise), groundedness and invented-fact guards on answers.

**Gaps to close:**

- PBX WebSocket 9093 is plaintext and unauthenticated: firewall it, add TLS and a token.
- Shared/hardcoded ARI and SSH credentials: rotate and move to a secrets store.
- Master API key can act as any tenant: restrict and audit.
- Recordings unencrypted at rest; API without HTTPS: add encryption and TLS.
- Internal audit verdict: **NO-GO for unsupervised production**; suitable for pilot/supervised use.

## 4. Features

- **Voice AI helpline** on extension 8000 with dynamic greeting, no fixed menu (direct voice questions).
- **Agentic RAG:** plans each turn, retrieves, refines with a second targeted search when evidence is weak, verifies the answer.
- **Full-guide Gemma answers** using the complete guide with Ollama prompt caching.
- **Compound and follow-up questions** split and answered in context.
- **Grounded answers only:** blocks invented numbers, dates and off-topic replies; safe fallback.
- **Human agent transfer** by voice ("connect me to an agent") or pressing 9, with confirmation, 20 s timeout and return-to-AI fallback.
- **Emotion-aware voice:** intent and emotion detection, adaptive speaking rate/pitch, barge-in with keypad.
- **Patient listening:** 30 s speech capture, longer silence gaps, "still listening" prompts instead of hanging up.
- **Multilingual:** English, Hindi and Odia prompts and script checks.
- **Dynamic knowledge:** upload any PDF; helpline identity, topics and own mini model update automatically.
- **Continuous learning:** answered turns reinforce knowledge; call summaries stored; unanswered questions logged.
- **Live business actions** via CRM tools (complaint creation/status, customer lookup).
- **Multi-call isolation** on a single PBX connection; call detail records (CDR) and health monitoring.
- **Multi-tenant REST APIs:** OpenAI-compatible chat, embeddings, documents/RAG search, audio.
- **Pluggable models** through `config/providers.yaml` with fallbacks.

<div class="pagebreak"></div>

# Part B — Detailed Explanation

## B.1 Purpose and scope

**What:** an AI receptionist/helpline for citizen services (currently *Jana Seva Odisha Service Helpline*), built so the same platform can serve any domain by uploading a different guide.

**Why:** callers get instant, 24×7, multilingual answers grounded in official guide content, while humans handle only escalations.

**Where it runs:**

| Component | Host |
|---|---|
| AI platform (FastAPI) | MacBook, `http://127.0.0.1:8000` |
| Asterisk PBX + bridge | Ubuntu FreePBX server `192.168.1.133` |
| Ollama (Gemma) | `192.168.1.110:11434` |
| PostgreSQL + pgvector | Local PostgreSQL |
| CRM database | `192.168.1.124:5435` |
| Django tool service | Windows host (`192.168.1.108` / `.141`) |

## B.2 Tech stack — what, why and where

### B.2.1 FastAPI + Uvicorn (API and orchestration)

- **What:** async Python web framework and ASGI server.
- **Why:** native `async`/`await` suits long-lived WebSockets, streaming audio and concurrent I/O to the database, Ollama and TTS; Pydantic gives typed request validation; automatic OpenAPI docs.
- **Where:** `services/api/main.py`, `services/api/lifespan.py` (startup: DB init, PBX connector, warmup daemon, ingestion worker), routes in `api/routes/`.

### B.2.2 PostgreSQL + pgvector

- **What:** relational database with a vector-similarity extension.
- **Why:** one store for tenants, API keys, documents, chunks, embeddings, call telemetry and ingestion jobs; vector search and SQL filters (tenant isolation) in one query; avoids running a separate vector database.
- **Where:** `storage/models/`, `storage/repositories/`, migrations in `storage/migrations/`. Chunks are stored in `document_chunks.embedding_768`.

### B.2.3 sentence-transformers (multilingual-e5-base)

- **What:** local embedding model producing 768-dimension vectors.
- **Why:** multilingual (English, Hindi, Odia), runs offline, no per-call cost.
- **Where:** `providers/embeddings/sentence_transformers.py`, used by `retrieval/embedding_service.py` and the ingestion worker.

### B.2.4 Whisper (speech-to-text)

- **What:** OpenAI's open speech-recognition model (`whisper-small`), run locally through Hugging Face `transformers`.
- **Why:** strong accuracy, multilingual, private (audio never leaves the network).
- **Where:** `providers/speech_to_text/whisper_local.py`; invoked from `telephony/ivr_session.py`. A domain vocabulary file `config/stt_vocabulary.txt` helps with names like *Subhadra*.
- **Trade-off:** ~8 s per turn on CPU; Odia accuracy is weak.

### B.2.5 Edge-TTS (text-to-speech)

- **What:** Microsoft neural voices (`en-IN-NeerjaNeural`).
- **Why:** natural Indian-English voice, emotion-aware prosody (rate/pitch), very fast.
- **Where:** `providers/text_to_speech/base.py`; output resampled to 8 kHz s16le PCM in `telephony/pcm_utils.py`; common prompts pre-rendered in `telephony/ivr_audio_cache.py` for 0 ms playback.

### B.2.6 Gemma via Ollama (LLM)

- **What:** Google's open Gemma models (`gemma2:2b`, optional `gemma4`) served by Ollama with an OpenAI-compatible API.
- **Why:** local and free to run, private, and Ollama's prompt-prefix cache lets the full guide be reused across calls.
- **Where:** aliases in `config/providers.yaml`; invoked via `orchestration/chat_orchestrator.py` from `services/conversation/response_generator.py`.

### B.2.7 Own small models: slm_mini_ivr and ivr_mini_brain

- **What:** a lightweight question-answer model automatically trained from the ingested guide, plus a rule/extractive mini brain.
- **Why:** instant answers (milliseconds) and a guaranteed fallback when Gemma is slow or offline.
- **Where:** `services/knowledge/slm_mini_ivr_model.py`, `providers/chat/ivr_mini_model.py`.

### B.2.8 Asterisk / FreePBX + AudioSocket + WebSocket bridge + ARI

- **What:** open-source PBX. AudioSocket streams raw call audio over TCP; `audio_ws_bridge.py` converts it to a WebSocket; ARI (Asterisk REST Interface) controls channels.
- **Why:** standard SIP telephony with programmable media and call control.
- **Where:** PBX host `/opt/pbx-ai/audio_ws_bridge.py` (ports 9092/9093), `/opt/pbx-ai/call_tap_ari.py`; app side `telephony/pbx_connector.py`, `telephony/pbx_ws_adapter.py`, `telephony/ivr_session.py`, `telephony/agent_dispatcher.py`.

### B.2.9 Django CRM tool service

- **What:** external business service exposing tools (create complaint, complaint status, customer lookup).
- **Why:** lets the AI perform real actions, not just answer questions.
- **Where:** `tools/remote/django_client.py` (HMAC signing), tool registry in `tools/`.

## B.3 Architecture and module map

| Package | Responsibility |
|---|---|
| `api/` | REST and WebSocket routes, schemas, middleware |
| `platform_core/` | Contracts, settings, security (auth, tenant context), logging, metrics |
| `orchestration/` | Chat orchestrator, model resolver, tool loop, context builder |
| `providers/` | Pluggable adapters: chat, embeddings, STT, TTS, vector stores |
| `retrieval/` | Chunking, embedding service, semantic search, RAG pipeline |
| `services/knowledge/` | Ingestion worker, hybrid retrieval, SLM training, guide quality, auto fine-tune |
| `services/conversation/` | RAG-first response generator, **agentic RAG planner**, context builder |
| `services/ivr/` | Dynamic IVR configuration derived from ingested data |
| `audio_intelligence/` | Audio quality, VAD, noise suppression |
| `conversation_intelligence/` | Intent, emotion, transcript confidence |
| `decision_engine/` | Decision manager, escalation rules, transfer policy |
| `telephony/` | PBX connector, call session, menus, prompts, agent dispatcher, call control/CDR |
| `storage/` | ORM models, repositories, migrations |

## B.4 Detailed flow of working

### B.4.1 Knowledge ingestion flow

1. Admin uploads a PDF in the Knowledge UI (`services/api/static/knowledge.html`).
2. `api/routes/knowledge_management.py` authenticates (API key + tenant), stores the file, and creates a `knowledge_ingestion_jobs` row (status `QUEUED`), returning `202`.
3. The background ingestion worker extracts text, splits it into chunks with section metadata, and embeds each chunk (768-dim).
4. Chunks and embeddings are saved to `document_chunks`; the job becomes `PUBLISHED`.
5. `services/ivr/dynamic_config.py` derives the helpline identity and topics from the guide (preferring uploaded guides over call-learning documents).
6. `services/knowledge/auto_finetune.py` retrains `slm_mini_ivr` on question-answer pairs and primes the Ollama full-guide prompt cache in the background.

### B.4.2 Startup / warmup flow

On server start, `services/ai_warmup_daemon.py` pre-loads Whisper weights, syncs dynamic helpline config, pre-renders TTS prompts, pins Gemma in Ollama memory (`keep_alive=-1`), warms embeddings and the database pool, syncs the CRM cache, trains the SLM and primes the full-guide cache. `/health` reports each component.

### B.4.3 Live call flow (one conversational turn)

1. **Call setup.** Caller dials 8000. Asterisk opens an AudioSocket to the bridge, which broadcasts `call_start` with the call UUID. `pbx_connector.py` creates an `IVRCallSession` for that UUID and plays the dynamic greeting.
2. **Audio streaming.** Each 20 ms audio frame arrives tagged `PBX\x01 + 16-byte UUID + PCM`, so concurrent calls never mix.
3. **Speech capture.** VAD collects speech with an 80 ms pre-roll; a turn ends after 1.2 s of silence (0.8 s for short replies) or 30 s maximum. If the caller is silent for 25 s, a "still listening" prompt plays (never hangs up).
4. **Audio intelligence.** Quality score, SNR and VAD are computed; noisy audio may be enhanced.
5. **Speech-to-text.** Whisper transcribes the utterance.
6. **Voice intelligence.** Intent, emotion, caller certainty and system confidence are estimated; `DecisionManager` chooses continue, clarify, offer transfer or transfer.
7. **Response generation** (`RAGFirstResponseGenerator`):
   a. Explicit "connect me to an agent" requests short-circuit to transfer.
   b. Meta questions ("who are you") are answered by the SLM.
   c. **Agentic planner** builds a plan for the turn (see B.5).
   d. **Full-guide Gemma path** answers from the complete guide when allowed.
   e. **Compound questions** are split and each part answered.
   f. **Hybrid retrieval** (pgvector + lexical + reranking); one refinement pass if weak.
   g. SLM draft → Gemma conversational synthesis → extractive fallback → deterministic engine → collaborative enrichment.
   h. **Validation:** groundedness, language script, no invented numbers/dates/months, relevance check.
   i. **Fallback:** mini brain if everything else fails.
8. **Text-to-speech.** Reply is cleaned (no markdown, no invented assistant names), synthesised with emotion-aware prosody, cached and streamed back in 20 ms frames. Keypad presses interrupt playback (barge-in).
9. **Follow-up.** "Do you have another question? … press 9 to talk to an agent."
10. **Learning and telemetry.** Turns reinforce matching chunks; unanswered questions are recorded; call summaries are stored in pgvector; CDR is written to `logs/cdr.jsonl`.

### B.4.4 Human agent transfer flow

1. Caller says "connect me to an agent" or presses 9.
2. `agent_dispatcher` selects an idle extension (e.g. 200) and marks it busy.
3. A transfer announcement plays; `{"event":"transfer", "uuid", "target_extension":"200", ...}` is sent to the bridge; CDR records `forwarded_to`.
4. The bridge (with the ARI patch) finds the caller's channel and calls `POST /ari/channels/{id}/redirect` to `from-internal/200`, then replies `transfer_accepted` or `transfer_failed`.
5. If the PBX does not confirm within 20 s or reports failure, the extension is released and the caller returns to the AI conversation with an apology prompt.

## B.5 Agentic RAG — what, why, where

**What:** instead of one fixed retrieve-then-answer step, each voice turn is planned and self-corrected:

1. **Plan** (`plan_ivr_turn`): classify the turn (knowledge, compound, live action, clarify), split subquestions, expand short follow-ups with the previous question, pick a retrieval budget (max 2 passes), and decide whether the full-guide path is allowed.
2. **Retrieve:** hybrid search with the plan's `top_k`.
3. **Reflect and refine:** if the result is not strong, generate focused queries from the dominant guide section (`refinement_queries`), retrieve again, merge and dedupe (`merge_retrieved`), re-score the confidence tier.
4. **Synthesize:** SLM + Gemma answer from the merged evidence.
5. **Verify:** groundedness and fact guards; fall back safely if verification fails.

**Why:** callers ask vague follow-ups ("what documents?"), noisy transcripts and multi-part questions; a second targeted pass recovers answers a single search misses, while strict budgets keep voice latency bounded.

**Where:** `services/conversation/agentic_rag.py`; wired into `services/conversation/response_generator.py`.

**Tuning flags:**

| Variable | Default | Meaning |
|---|---|---|
| `IVR_AGENTIC_RAG_ENABLED` | `true` | Enable planner/refinement |
| `IVR_AGENTIC_RAG_MAX_PASSES` | `2` | Max retrieval passes (1–2) |
| `IVR_AGENTIC_RAG_TIME_BUDGET_MS` | `2500` | Skip refinement if turn already slower |
| `IVR_FULL_GUIDE_GEMMA_ENABLED` | `true` | Allow full-guide Gemma path |
| `IVR_FULL_GUIDE_CONTEXT_CHARS` | `18000` | Max guide characters sent to Gemma |
| `IVR_FULL_GUIDE_GEMMA_TIMEOUT_SECONDS` | `80` | Full-guide answer timeout |
| `IVR_TRANSFER_TIMEOUT_SECONDS` | `20` | Wait for PBX transfer confirmation |

## B.6 Dynamic and generalized design

| Dynamic aspect | How it works | Where |
|---|---|---|
| Helpline identity and greeting | Derived from the uploaded guide title/content | `services/ivr/dynamic_config.py` |
| Topics / optional DTMF menu | Generated from guide sections; direct voice mode by default | `services/ivr/dynamic_config.py`, `telephony/ivr_menu.py` |
| Knowledge | Any PDF ingested becomes searchable immediately | ingestion worker, pgvector |
| Own mini model | Retrained automatically after each ingestion | `services/knowledge/auto_finetune.py`, `slm_mini_ivr_model.py` |
| Models | Swappable via YAML aliases and fallbacks | `config/providers.yaml` |
| Tools | Discovered from the Django service at runtime | `tools/registry`, `tools/remote/` |
| Agent extensions | Configured via `PBX_AGENT_EXTENSIONS` | `telephony/agent_dispatcher.py` |
| Languages | English, Hindi, Odia prompts and script guards | `telephony/ivr_prompts.py`, response guards |
| Continuous learning | Voice turns reinforce chunks; call summaries stored | `telephony/voice_learning.py` |
| Runtime tuning | Timeouts, silence gaps, RAG passes via environment variables | `.env` |

## B.7 Scalability

### B.7.1 Current measured performance

| Stage | Typical latency |
|---|---|
| Whisper STT (CPU) | ~8 s per turn |
| Gemma full-guide answer | ~70 s cold, ~15 s with warm prompt cache |
| Hybrid retrieval + SLM | sub-second |
| Edge-TTS | 2–5 s per reply |
| Cached prompts | 0 ms |

Earlier load tests: 5 concurrent real Whisper calls serialized at ~7.3 s per turn; bulk Gemma tests timed out under concurrent load. Ollama reported a 4096-token context, close to the ~4k-token guide prompt.

### B.7.2 Bottlenecks

1. **CPU inference** for Whisper and Gemma (largest limit).
2. **In-process state:** `agent_dispatcher`, `call_control_manager` and the session map live in one worker's memory.
3. **Single shared PBX WebSocket** for all calls; the bridge also runs Vosk STT for every call.
4. **Single Ollama host**, no request queue or priority.

### B.7.3 Scaling roadmap

| Step | Change | Effect |
|---|---|---|
| 1 | GPU inference: faster-whisper, vLLM or GPU Ollama; larger context | 5–20× lower turn latency |
| 2 | Shared state in Redis (sessions, agent busy/idle, CDR buffer) | Enables multiple workers/nodes |
| 3 | Multiple Uvicorn workers / pods behind a call-aware router (sticky by UUID) | Horizontal call capacity |
| 4 | Per-call WebSocket or sharded bridges; disable bridge-side Vosk if unused | Removes single-socket limit |
| 5 | LLM request queue with priority and timeouts; dedicated inference pool | Stable latency under load |
| 6 | Top-k RAG default, full-guide only for hard questions; streaming TTS | Fewer slow LLM calls |
| 7 | Postgres read replicas, pgvector HNSW index, connection pooling (PgBouncer) | Large knowledge bases, many tenants |
| 8 | Containerize (Docker/Kubernetes), autoscale on active calls | Elastic capacity |

## B.8 Security

### B.8.1 Controls in place

- **Authentication:** API keys stored as SHA-256 hashes; per-key scopes (`chat:completions`, `documents:write`, `audio:transcribe`, `tools:execute`).
- **Tenant isolation:** every document, chunk and query filtered by tenant; cross-tenant RAG tests pass.
- **Rate limiting:** sliding-window per key.
- **Tool calls:** HMAC-SHA256 signing, timestamp skew check, nonce replay protection.
- **Privacy:** Aadhaar/PAN redaction in logs; local STT/LLM keep audio and text inside the network.
- **Answer safety:** groundedness validation, invented-fact guard, relevance check, explicit handoff for human requests.

### B.8.2 Gaps and risks

| Risk | Impact | Mitigation |
|---|---|---|
| PBX WebSocket 9093 is plaintext and unauthenticated; `INJECT_LOCALHOST_ONLY=0` | Any LAN host could listen, inject audio, hang up or transfer calls | Firewall to AI host only, TLS (`wss://`), shared token, enable localhost-only injection |
| Hardcoded ARI defaults; shared SSH password | Unauthorized PBX control | Rotate passwords, move to secrets manager/env, SSH keys |
| Ollama and CRM DB open on LAN | Model abuse, data exposure | Bind to private interfaces, firewall, DB auth/TLS |
| Master API key can act as any tenant via `X-Tenant-ID` | Cross-tenant access if leaked | Restrict master key to admin network, audit log usage |
| Recordings/transcripts unencrypted on disk | Privacy exposure | Encrypt at rest, retention policy, access controls |
| No HTTPS on API | Credential interception | TLS termination (reverse proxy) |

### B.8.3 Production readiness

The internal audit (`docs/PRODUCTION_READINESS_AUDIT.md`) rates Com One **NO-GO for unsupervised production** due to transfer control, premature hangup edge cases, Odia/Hindi STT quality, concurrency and migration drift. Several items have since been addressed (transfer ACK/timeout fallback, keypad-9 transfer, longer listening, dynamic identity fix), but GPU inference, shared state and PBX hardening remain required for production.

## B.9 Recent work log

| Area | Change |
|---|---|
| Upload | Fixed `Queued job undefined`: tenant resolution for master key, UI error handling, 768-dim embeddings |
| Identity | Prevented call-learning documents from replacing the helpline identity |
| Listening | 30 s capture, longer silence gaps, keep-listening prompt |
| Full-guide Gemma | Complete guide in system prompt with Ollama prefix caching and background priming |
| Transfer | ACK/failure handling, 20 s timeout fallback, CDR forwarding, richer payload; PBX ARI redirect patch prepared |
| Agentic RAG | Planner, refinement retrieval pass, merge and re-score, verification |

## B.10 Glossary

| Term | Meaning |
|---|---|
| RAG | Retrieval-Augmented Generation: answer using retrieved documents |
| Agentic RAG | RAG with planning, iterative retrieval and self-verification |
| pgvector | PostgreSQL extension for vector similarity search |
| VAD | Voice Activity Detection |
| STT / TTS | Speech-to-Text / Text-to-Speech |
| AudioSocket | Asterisk protocol to stream raw call audio over TCP |
| ARI | Asterisk REST Interface for call control |
| CDR | Call Detail Record |
| DTMF | Keypad tones (e.g. pressing 9) |
| SLM | Small Language Model (here, the guide-trained mini model) |
