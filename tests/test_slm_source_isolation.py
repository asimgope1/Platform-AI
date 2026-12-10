"""Regression: SLM factual training must exclude voice_call documents."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import patch

import pytest


def test_train_slm_excludes_voice_call_chunks(tmp_path: Path):
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from storage.database import Base
    from storage.models.document import Document, DocumentChunk
    from storage.models.tenant import Tenant
    from services.knowledge import slm_mini_ivr_model as slm_mod

    async def _run():
        engine = create_async_engine("sqlite+aiosqlite:///:memory:")
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        SessionLocal = async_sessionmaker(engine, expire_on_commit=False)

        tenant_id = "t-slm-iso"
        async with SessionLocal() as s:
            s.add(Tenant(id=tenant_id, name="Iso"))
            s.add_all(
                [
                    Document(
                        id="d-guide",
                        tenant_id=tenant_id,
                        title="Jana_Seva_Odisha_Service_Guide.pdf",
                        source_type="pdf",
                        total_chunks=1,
                    ),
                    Document(
                        id="d-voice",
                        tenant_id=tenant_id,
                        title="Continuous Voice Call Learnings",
                        source_type="voice_call",
                        total_chunks=1,
                    ),
                ]
            )
            await s.flush()
            s.add_all(
                [
                    DocumentChunk(
                        id="c-guide",
                        document_id="d-guide",
                        tenant_id=tenant_id,
                        chunk_index=0,
                        content="Subhadra Scheme: permanent resident of Odisha, age 18-60.",
                        meta_json=json.dumps({"section_title": "Subhadra Scheme"}),
                    ),
                    DocumentChunk(
                        id="c-voice",
                        document_id="d-voice",
                        tenant_id=tenant_id,
                        chunk_index=0,
                        # Deliberately no episode prefix — must still be excluded by source_type.
                        content="CONTAMINATED_VOICE_FACT: Subhadra always pays on the first of every month.",
                        meta_json=json.dumps({"section_title": "Subhadra Scheme"}),
                    ),
                ]
            )
            await s.commit()

        model_path = tmp_path / "slm_test_model.json"
        test_model = slm_mod.SLMMiniIVRModel(model_path=model_path)

        class _CM:
            def __init__(self, session):
                self._session = session

            async def __aenter__(self):
                return self._session

            async def __aexit__(self, *args):
                return False

        async with SessionLocal() as session:
            with patch("storage.database.async_session", lambda: _CM(session)):
                with patch.object(slm_mod, "slm_mini_ivr", test_model):
                    status = await slm_mod.train_slm_mini_model_from_db(
                        tenant_id=tenant_id,
                        use_ollama=False,
                    )

        blob = model_path.read_text(encoding="utf-8") if model_path.exists() else json.dumps(status)
        assert "CONTAMINATED_VOICE_FACT" not in blob
        assert "permanent resident of Odisha" in blob or "Subhadra" in blob
        await engine.dispose()

    asyncio.run(_run())
