# Deployment Runbook (Single-Organization)

1. Set environment variables in `.env`: `ORG_NAME`, `APP_NAME`, `DATABASE_URL`, `OLLAMA_BASE_URL`, `OLLAMA_GEMMA_MODEL=gemma2:2b`, `EMBEDDING_MODEL=intfloat/multilingual-e5-base`, `EMBEDDING_DIMENSION=768`.
2. Start PostgreSQL + `pgvector` and verify `document_chunks` (`vector(768)`).
3. Start Ollama (`gemma2:2b` pinned `keep_alive=-1`).
4. Start FastAPI: `PYTHONPATH=. .venv/bin/uvicorn services.api.main:app --host 0.0.0.0 --port 8000`.
5. Verify `GET /health` returns `200 OK` and `is_warmed_up: true`.
