# ComeOne AI Platform – API Documentation

**Base URL:** `http://<HOST>:8000`  
**Interactive Docs (Swagger / OpenAPI):** `GET /docs`  
**Health Check:** `GET /health`

---

## 1. Authentication & Headers
- **Tenant Header:** `X-Tenant-ID: <tenant_uuid>` (e.g. `879e9bda-8049-4824-9aa0-fc5e9f0012d9`)
- **API Key / Auth:** `Authorization: Bearer <API_KEY>` (when enabled in environment)

---

## 2. Knowledge Base & Ingestion APIs
- **`GET /api/v1/knowledge/dashboard`** — Knowledge base summary & chunk counts
- **`POST /api/v1/knowledge/documents/upload`** — Upload a PDF/TXT/DOCX guide (`multipart/form-data`), auto-chunk into `pgvector` (`768`-dim `intfloat/multilingual-e5-base`), and auto-publish dynamic IVR config
- **`GET /api/v1/knowledge/documents`** — List ingested documents
- **`POST /api/v1/knowledge/documents/{id}/publish`** — Publish a document
- **`POST /api/v1/knowledge/documents/{id}/archive`** — Archive a document
- **`GET /api/v1/knowledge/jobs`** — List background ingestion jobs
- **`POST /api/v1/knowledge/playground`** — Test RAG retrieval & answer generation

---

## 3. Dynamic IVR & Telephony APIs
- **`GET /api/v1/ivr/config/active`** — Get the active dynamic IVR configuration (welcome greetings, DTMF service menus, services)
- **`POST /api/v1/ivr/config/publish`** — Publish/activate a new IVR configuration version
- **`WebSocket /ws/ivr`** — Real-time voice/IVR session WebSocket (8 kHz, mono, 16-bit `pcm_s16le`)
- **Asterisk AudioSocket Bridge (`ws://<ASTERISK_HOST>:9093`):**
  - Binary frames: `PBX\x01 + uuid16 (16 bytes) + pcm_s16le`
  - JSON events: `call_start`, `dtmf`, `transcript`, `transfer`, `call_end`

---

## 4. CRM & Complaints APIs
- **`GET /api/v1/complaints`** — List synced CRM complaints/tickets
- **`POST /api/v1/complaints`** — Create a new complaint/ticket

---

## 5. Quick Start (`curl`)
```bash
# Check server health
curl http://localhost:8000/health

# List ingested documents
curl -H "X-Tenant-ID: 879e9bda-8049-4824-9aa0-fc5e9f0012d9" \
  http://localhost:8000/api/v1/knowledge/documents

# Upload a new guide (auto-chunks + updates IVR)
curl -X POST \
  -H "X-Tenant-ID: 879e9bda-8049-4824-9aa0-fc5e9f0012d9" \
  -F "file=@/path/to/guide.pdf" \
  http://localhost:8000/api/v1/knowledge/documents/upload
```
