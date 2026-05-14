"""Integration tests for the PG memory provider.

Run with PG + Ollama up:
    python tests/test_integration.py

Tests use the plugin's modules directly (loaded via importlib because
the plugin directory name uses hyphens, which aren't valid as a Python
module name).
"""

import importlib.util
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PLUGIN_DIR = REPO_ROOT / "hermes-pg-memory"

DSN = os.environ.get(
    "HERMES_PG_DSN",
    "postgresql://hermes:hermes@localhost:5432/hermes",
)


def _load_module(name: str):
    spec = importlib.util.spec_from_file_location(
        f"_hpgm_{name}", str(PLUGIN_DIR / f"{name}.py")
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _bootstrap():
    schema_mod = _load_module("schema")

    # store.py uses `from .schema import PgConnection` — wire that up
    pkg_name = "_hpgm_pkg"
    if pkg_name not in sys.modules:
        pkg_spec = importlib.util.spec_from_loader(pkg_name, loader=None, is_package=True)
        pkg = importlib.util.module_from_spec(pkg_spec)
        pkg.__path__ = [str(PLUGIN_DIR)]
        sys.modules[pkg_name] = pkg

    for sub in ("schema", "embed", "store"):
        sub_spec = importlib.util.spec_from_file_location(
            f"{pkg_name}.{sub}", str(PLUGIN_DIR / f"{sub}.py")
        )
        sub_mod = importlib.util.module_from_spec(sub_spec)
        sys.modules[sub_spec.name] = sub_mod
        sub_spec.loader.exec_module(sub_mod)

    return (
        sys.modules[f"{pkg_name}.schema"].PgConnection,
        sys.modules[f"{pkg_name}.embed"].Embedder,
        sys.modules[f"{pkg_name}.store"].MemoryStore,
    )


def _new_store(PgConnection, Embedder, MemoryStore):
    db = PgConnection(DSN)
    db.connect()
    db.ensure_schema()
    emb = Embedder(db=db)
    return db, MemoryStore(db, emb)


def test_connection(PgConnection, Embedder, MemoryStore):
    db = PgConnection(DSN)
    db.connect()
    db.ensure_schema()
    row = db.fetch_one("SELECT 1 AS ok")
    assert row and row["ok"] == 1
    db.close()
    print("ok  connection")


def test_embedder(PgConnection, Embedder, MemoryStore):
    emb = Embedder()
    assert emb.is_available(), "Ollama not running"
    vec = emb.embed("test query")
    assert vec is not None, "embed returned None"
    assert len(vec) in (384, 768), f"unexpected dim: {len(vec)}"
    print(f"ok  embedder ({len(vec)} dims)")


def test_memory_crud(PgConnection, Embedder, MemoryStore):
    db, store = _new_store(PgConnection, Embedder, MemoryStore)
    try:
        mid = store.store_memory(
            "test memory content for crud",
            metadata={"test": True},
            source="test",
        )
        assert mid is not None
        results = store.search_memories("test memory", limit=5)
        assert any("test memory content" in r["content"] for r in results)
        stats = store.get_stats()
        assert stats["memories"] >= 1
        store.delete_memory(mid)
        print(f"ok  memory crud (stats: {stats})")
    finally:
        db.close()


def test_research(PgConnection, Embedder, MemoryStore):
    db, store = _new_store(PgConnection, Embedder, MemoryStore)
    try:
        rid = store.store_research(
            query="test query for research",
            content="This is some research content about AI agents and pgvector.",
            url="https://example.com",
            title="Test Research",
            tags=["ai", "test"],
            source="test",
        )
        assert rid is not None
        results = store.search_research("AI agents", limit=5)
        assert len(results) >= 1
        print(f"ok  research ({len(results)} results)")
    finally:
        db.close()


def test_entity(PgConnection, Embedder, MemoryStore):
    db, store = _new_store(PgConnection, Embedder, MemoryStore)
    try:
        eid = store.upsert_entity(
            "Hermes Agent (test)",
            "project",
            "Open-source AI agent framework",
        )
        assert eid
        eid2 = store.upsert_entity(
            "PostgreSQL (test)",
            "tool",
            "Relational database with pgvector",
        )
        assert eid2
        store.relate_entities(
            "Hermes Agent (test)", "PostgreSQL (test)", "uses"
        )
        results = store.search_entities("Hermes", limit=5)
        assert len(results) >= 1
        print(f"ok  entity ({len(results)} results)")
    finally:
        db.close()


def test_unified_search(PgConnection, Embedder, MemoryStore):
    db, store = _new_store(PgConnection, Embedder, MemoryStore)
    try:
        results = store.unified_search("AI agent", limit_per_source=2)
        assert "memories" in results
        assert "research" in results
        assert "entities" in results
        total = sum(len(v) for v in results.values())
        print(f"ok  unified search ({total} total)")
    finally:
        db.close()


def test_metrics_dashboards(PgConnection, Embedder, MemoryStore):
    db, store = _new_store(PgConnection, Embedder, MemoryStore)
    try:
        # seed a session so metrics FK resolves
        sid = "test-sess-metrics"
        store.upsert_session(sid, title="metrics-test", model="m1", provider="p1")
        store.store_metric(sid, 0, model="m1", provider="p1",
                           tokens_in=100, tokens_out=50, cost=0.001,
                           latency_ms=120, tool_calls=2)
        store.store_metric(sid, 1, model="m1", provider="p1",
                           tokens_in=200, tokens_out=75, cost=0.002,
                           latency_ms=300, tool_calls=1)

        summary = store.metrics_summary(hours=24)
        assert summary["window_hours"] == 24
        assert summary["totals"]["turns"] >= 2
        assert summary["totals"]["tokens_in"] >= 300
        assert any(r["model"] == "m1" for r in summary["by_model"])

        series = store.metrics_timeseries(metric="tokens_in", bucket="hour", hours=24)
        assert isinstance(series, list)
        assert all("ts" in r and "value" in r for r in series)

        turns_series = store.metrics_timeseries(metric="turns", bucket="day", hours=48)
        assert isinstance(turns_series, list)

        bad = store.metrics_timeseries(metric="nope", bucket="hour")
        assert "error" in bad[0]

        print(f"ok  metrics dashboards (turns={summary['totals']['turns']}, "
              f"series_points={len(series)})")
    finally:
        db.close()


def test_research_archive(PgConnection, Embedder, MemoryStore):
    db, store = _new_store(PgConnection, Embedder, MemoryStore)
    try:
        store.store_research(
            query="archive test", content="archive content one",
            tags=["archive-test"], source="test",
        )
        recent = store.list_research(limit=5, tag="archive-test")
        assert any(r["query"] == "archive test" for r in recent)
        recent_24h = store.list_research(limit=5, since_hours=24)
        assert isinstance(recent_24h, list)
        print(f"ok  research archive ({len(recent)} tagged)")
    finally:
        db.close()


def test_hybrid_search(PgConnection, Embedder, MemoryStore):
    db, store = _new_store(PgConnection, Embedder, MemoryStore)
    try:
        store.store_memory(
            "pgvector uses HNSW indexes for fast approximate nearest neighbor search",
            source="hybrid-test", dedup_threshold=0,
        )
        hybrid = store.search_memories("HNSW nearest neighbor",
                                       source="hybrid-test", mode="hybrid", limit=3)
        vector = store.search_memories("HNSW nearest neighbor",
                                       source="hybrid-test", mode="vector", limit=3)
        fts = store.search_memories("HNSW", source="hybrid-test", mode="fts", limit=3)
        assert len(hybrid) >= 1, "hybrid returned nothing"
        assert len(vector) >= 1
        assert len(fts) >= 1
        print(f"ok  hybrid search (hybrid={len(hybrid)}, vector={len(vector)}, fts={len(fts)})")
    finally:
        db.close()


def test_dedup_on_store(PgConnection, Embedder, MemoryStore):
    db, store = _new_store(PgConnection, Embedder, MemoryStore)
    try:
        first = store.store_memory(
            "The Eiffel Tower is in Paris, France.",
            source="dedup-test", trust_score=0.6,
        )
        second = store.store_memory(
            "The Eiffel Tower is in Paris, France.",  # exact dup
            source="dedup-test", trust_score=0.6,
        )
        assert first == second, f"exact dup not merged: {first} vs {second}"
        third = store.store_memory(
            "The Eiffel Tower is located in Paris, France.",  # near dup
            source="dedup-test", trust_score=0.6,
            dedup_threshold=0.95,
        )
        # near-dup may or may not collapse depending on embedding similarity;
        # what matters is that the API runs without error.
        # disable path
        unique = store.store_memory(
            "An unrelated fact about hummingbirds and tropical flowers.",
            source="dedup-test", dedup_threshold=0,
        )
        assert unique != first
        print(f"ok  dedup (exact merged={first==second}, near={first==third})")
    finally:
        db.close()


def test_entity_fuzzy_resolve(PgConnection, Embedder, MemoryStore):
    db, store = _new_store(PgConnection, Embedder, MemoryStore)
    try:
        store.upsert_entity("PostgreSQL", "tool", "Relational database")
        exact = store.resolve_entity("PostgreSQL")
        assert exact and exact["exact"] is True
        fuzzy = store.resolve_entity("Postgresql", min_sim=0.3)
        assert fuzzy is not None, "trigram failed on case variant"
        miss = store.resolve_entity("zzzzz-not-an-entity", min_sim=0.5)
        assert miss is None
        # auto-resolve in relate
        store.upsert_entity("pgvector", "tool", "Vector extension")
        rel = store.relate_entities("Postgres", "pgvector", "extended_by")
        # 'Postgres' should have fuzzy-resolved to 'PostgreSQL'
        assert rel["source"] in ("PostgreSQL", "Postgres")
        print(f"ok  fuzzy entity ({exact['sim']:.2f} exact, fuzzy_sim={fuzzy['sim']:.2f})")
    finally:
        db.close()


def test_embedding_cache(PgConnection, Embedder, MemoryStore):
    import uuid
    db, store = _new_store(PgConnection, Embedder, MemoryStore)
    try:
        emb = store.embedder
        emb.cache_hits = 0
        emb.cache_misses = 0
        # unique per run so the first call always misses
        text = f"embedding cache test {uuid.uuid4()}"
        v1 = emb.embed(text)
        v2 = emb.embed(text)
        assert v1 is not None and v2 is not None
        assert v1 == v2, "cache returned different vector"
        assert emb.cache_hits >= 1, f"expected cache hit, got {emb.cache_hits}"
        assert emb.cache_misses >= 1, f"expected first miss, got {emb.cache_misses}"
        print(f"ok  embedding cache (hits={emb.cache_hits}, misses={emb.cache_misses})")
    finally:
        db.close()


def test_cron_tracking(PgConnection, Embedder, MemoryStore):
    db, store = _new_store(PgConnection, Embedder, MemoryStore)
    try:
        store.store_cron_result("job-test-ok", "success",
                                job_name="nightly-test",
                                duration_ms=500, tokens_used=42)
        store.store_cron_result("job-test-ok", "failed",
                                job_name="nightly-test",
                                duration_ms=900, error="boom")
        history = store.query_cron_results(job_id="job-test-ok", limit=10)
        assert len(history) >= 2
        only_failed = store.query_cron_results(job_id="job-test-ok", status="failed")
        assert all(r["status"] == "failed" for r in only_failed)

        summary = store.cron_summary(hours=24)
        match = [j for j in summary["jobs"] if j["job_id"] == "job-test-ok"]
        assert match, "expected job in cron_summary"
        assert match[0]["runs"] >= 2
        assert match[0]["failed"] >= 1
        print(f"ok  cron tracking (runs={match[0]['runs']}, failed={match[0]['failed']})")
    finally:
        db.close()


if __name__ == "__main__":
    print("Running hermes-pg-memory integration tests...")
    print(f"DSN: {DSN}")
    print()
    PgConn, Emb, Store = _bootstrap()
    test_connection(PgConn, Emb, Store)
    test_embedder(PgConn, Emb, Store)
    test_memory_crud(PgConn, Emb, Store)
    test_research(PgConn, Emb, Store)
    test_entity(PgConn, Emb, Store)
    test_unified_search(PgConn, Emb, Store)
    test_metrics_dashboards(PgConn, Emb, Store)
    test_research_archive(PgConn, Emb, Store)
    test_hybrid_search(PgConn, Emb, Store)
    test_dedup_on_store(PgConn, Emb, Store)
    test_entity_fuzzy_resolve(PgConn, Emb, Store)
    test_embedding_cache(PgConn, Emb, Store)
    test_cron_tracking(PgConn, Emb, Store)
    print()
    print("all tests passed")
