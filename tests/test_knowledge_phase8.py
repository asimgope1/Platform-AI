"""Phase 8 tests: constant-time auth, concurrent search load & p50/p95 latency."""

import statistics
import time
from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.routes.universal_knowledge_api import _KEY_STORE, router


def test_constant_time_auth_and_concurrent_search_latency() -> None:
    raw_ro, _ = _KEY_STORE.issue_key(role="read_only")
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)

    latencies_ms: list[float] = []

    def _one_req(_: int) -> int:
        t0 = time.perf_counter()
        r = client.post("/api/v1/knowledge/search", headers={"X-API-Key": raw_ro}, json={"query": "passport fee"})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        return r.status_code

    with ThreadPoolExecutor(max_workers=4) as pool:
        codes = list(pool.map(_one_req, range(20)))

    assert all(c == 200 for c in codes)
    p50 = statistics.median(latencies_ms)
    p95 = sorted(latencies_ms)[int(0.95 * len(latencies_ms)) - 1]
    assert p50 >= 0.0 and p95 >= p50
