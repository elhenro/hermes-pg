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
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PLUGIN_DIR = REPO_ROOT / "hermes-pg-memory"

DSN = os.environ.get(
    "HERMES_PG_DSN",
    "postgresql://hermes:hermes@localhost:5432/hermes",
)


def _bootstrap():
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


def _load_provider():
    """Load the plugin package __init__ with Hermes runtime modules stubbed."""
    import json
    import types

    if "agent" not in sys.modules:
        agent = types.ModuleType("agent")
        agent.__path__ = []
        sys.modules["agent"] = agent
    if "agent.memory_provider" not in sys.modules:
        mp = types.ModuleType("agent.memory_provider")

        class MemoryProvider:
            pass

        mp.MemoryProvider = MemoryProvider
        sys.modules["agent.memory_provider"] = mp
    if "tools" not in sys.modules:
        tools = types.ModuleType("tools")
        tools.__path__ = []
        sys.modules["tools"] = tools
    if "tools.registry" not in sys.modules:
        reg = types.ModuleType("tools.registry")
        reg.tool_error = lambda msg: json.dumps({"error": str(msg)})
        sys.modules["tools.registry"] = reg

    pkg_name = "_hpgm_provider_pkg"
    if pkg_name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            pkg_name,
            str(PLUGIN_DIR / "__init__.py"),
            submodule_search_locations=[str(PLUGIN_DIR)],
        )
        mod = importlib.util.module_from_spec(spec)
        sys.modules[pkg_name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[pkg_name]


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
        store.relate_entities(
            "Hermes Agent (test)", "PostgreSQL (test)", "uses"
        )
        rel_count = db.fetch_one(
            """SELECT COUNT(*) AS n
               FROM entity_relations r
               JOIN entities s ON s.id = r.source_id
               JOIN entities t ON t.id = r.target_id
               WHERE s.name = %s AND t.name = %s AND r.relation_type = %s""",
            ("Hermes Agent (test)", "PostgreSQL (test)", "uses"),
        )
        assert rel_count["n"] == 1, f"duplicate relation rows: {rel_count}"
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
            tags=["archive-test", "has,comma", 'quo"te'], source="test",
        )
        recent = store.list_research(limit=5, tag="archive-test")
        assert any(r["query"] == "archive test" for r in recent)
        comma_recent = store.list_research(limit=5, tag="has,comma")
        assert any(r["query"] == "archive test" for r in comma_recent)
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
        # min_sim below pg_trgm's default 0.3 must still match
        store.upsert_entity("zztestqqqq", "test", "low similarity fixture")
        low = store.resolve_entity("zztestwwww", min_sim=0.2)
        assert low is not None and low["name"] == "zztestqqqq", low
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


def test_transcript_mirror(PgConnection, Embedder, MemoryStore):
    """sessions + messages with extended metadata + tool_calls + reasoning."""
    db, store = _new_store(PgConnection, Embedder, MemoryStore)
    try:
        sid = f"test-transcript-{int(time.time())}"
        store.upsert_session(
            session_id=sid,
            title="transcript-test",
            model="claude-opus-4-7",
            source="cli",
            user_id="henro",
            system_prompt="be terse",
            model_config={"max_tokens": 4096, "temperature": 0.3},
            api_call_count=3,
            cache_read_tokens=100, cache_write_tokens=50,
            reasoning_tokens=200,
            billing_provider="anthropic", billing_mode="api",
            estimated_cost_usd=0.012,
        )
        # round-trip
        row = db.fetch_one("SELECT * FROM sessions WHERE id = %s", (sid,))
        assert row["model"] == "claude-opus-4-7", row
        assert row["source"] == "cli"
        assert row["user_id"] == "henro"
        assert row["system_prompt"] == "be terse"
        assert row["model_config"]["max_tokens"] == 4096
        assert row["api_call_count"] == 3
        assert row["cache_read_tokens"] == 100
        assert row["reasoning_tokens"] == 200
        assert row["billing_provider"] == "anthropic"
        assert float(row["estimated_cost_usd"]) == 0.012

        # messages with tool_calls + reasoning
        store.store_message(
            session_id=sid, turn_index=0, role="user",
            content="run pwd", embed=False,
        )
        store.store_message(
            session_id=sid, turn_index=1, role="assistant",
            content="",
            tool_calls=[{"id": "call_1", "name": "bash",
                         "input": {"cmd": "pwd"}}],
            reasoning="user wants cwd",
            reasoning_content="think: pwd",
            finish_reason="tool_use",
            embed=False,
        )
        store.store_message(
            session_id=sid, turn_index=2, role="tool",
            content="/home/x", tool_call_id="call_1", tool_name="bash",
            embed=False,
        )
        store.store_message(
            session_id=sid, turn_index=3, role="assistant",
            content="You're in /home/x", finish_reason="stop",
            embed=False,
        )
        msgs = db.fetch_all(
            "SELECT * FROM messages WHERE session_id = %s ORDER BY turn_index",
            (sid,),
        )
        assert len(msgs) == 4, msgs
        assert msgs[1]["tool_calls"][0]["name"] == "bash"
        assert msgs[1]["reasoning"] == "user wants cwd"
        assert msgs[1]["finish_reason"] == "tool_use"
        assert msgs[2]["tool_call_id"] == "call_1"
        assert msgs[2]["tool_name"] == "bash"

        # turn_index helper
        nxt = store.next_turn_index(sid)
        assert nxt == 4, nxt

        # idempotency probe
        assert store.message_exists(sid, 0, "user")
        assert not store.message_exists(sid, 99, "user")

        print("ok  transcript mirror (4 msgs, tool_calls + reasoning roundtrip)")
    finally:
        db.close()


def test_migrate_state_db(PgConnection, Embedder, MemoryStore):
    """Smoke test: tiny SQLite fixture -> migrate_state_db.py -> verify."""
    import sqlite3
    import subprocess
    import tempfile

    db, _store = _new_store(PgConnection, Embedder, MemoryStore)
    try:
        with tempfile.TemporaryDirectory() as td:
            fixture = Path(td) / "state.db"
            sq = sqlite3.connect(str(fixture))
            sq.executescript("""
                CREATE TABLE sessions (
                    id TEXT PRIMARY KEY, source TEXT NOT NULL, user_id TEXT,
                    model TEXT, model_config TEXT, system_prompt TEXT,
                    parent_session_id TEXT, started_at REAL NOT NULL,
                    ended_at REAL, end_reason TEXT, message_count INTEGER DEFAULT 0,
                    tool_call_count INTEGER DEFAULT 0, input_tokens INTEGER DEFAULT 0,
                    output_tokens INTEGER DEFAULT 0, cache_read_tokens INTEGER DEFAULT 0,
                    cache_write_tokens INTEGER DEFAULT 0, reasoning_tokens INTEGER DEFAULT 0,
                    billing_provider TEXT, billing_base_url TEXT, billing_mode TEXT,
                    estimated_cost_usd REAL, actual_cost_usd REAL, cost_status TEXT,
                    cost_source TEXT, pricing_version TEXT, title TEXT,
                    api_call_count INTEGER DEFAULT 0, handoff_state TEXT,
                    handoff_platform TEXT, handoff_error TEXT
                );
                CREATE TABLE messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL, content TEXT, tool_call_id TEXT,
                    tool_calls TEXT, tool_name TEXT, timestamp REAL NOT NULL,
                    token_count INTEGER, finish_reason TEXT, reasoning TEXT,
                    reasoning_details TEXT, codex_reasoning_items TEXT,
                    reasoning_content TEXT, codex_message_items TEXT
                );
            """)
            sid = f"migrate-fixture-{int(time.time())}"
            sq.execute(
                "INSERT INTO sessions (id, source, model, started_at, "
                "input_tokens, output_tokens) VALUES (?, ?, ?, ?, ?, ?)",
                (sid, "cli", "test-model", time.time(), 123, 456),
            )
            for i, (role, content) in enumerate(
                [("user", "hi"), ("assistant", "yo"), ("user", "ok")]
            ):
                sq.execute(
                    "INSERT INTO messages (session_id, role, content, timestamp) "
                    "VALUES (?, ?, ?, ?)",
                    (sid, role, content, time.time() + i),
                )
            sq.commit()
            sq.close()

            script = REPO_ROOT / "infra" / "migrate_state_db.py"
            result = subprocess.run(
                [sys.executable, str(script), "--db", str(fixture), "--dsn", DSN],
                capture_output=True, text=True, timeout=30, check=False,
            )
            assert result.returncode == 0, f"stderr: {result.stderr}\nstdout: {result.stdout}"

            row = db.fetch_one("SELECT * FROM sessions WHERE id = %s", (sid,))
            assert row, "session not migrated"
            assert row["source"] == "cli"
            assert row["token_in"] == 123
            assert row["token_out"] == 456

            msgs = db.fetch_all(
                "SELECT role, content, turn_index FROM messages WHERE session_id = %s "
                "ORDER BY turn_index", (sid,),
            )
            assert len(msgs) == 3, msgs
            assert msgs[0]["role"] == "user"
            assert msgs[1]["role"] == "assistant"
            assert msgs[1]["content"] == "yo"

            # re-run -> idempotent on sessions and messages
            result2 = subprocess.run(
                [sys.executable, str(script), "--db", str(fixture), "--dsn", DSN],
                capture_output=True, text=True, timeout=30, check=False,
            )
            assert result2.returncode == 0
            after = db.fetch_one(
                "SELECT COUNT(*) AS n FROM sessions WHERE id = %s", (sid,))
            assert after["n"] == 1, "session should not duplicate"
            after_msgs = db.fetch_one(
                "SELECT COUNT(*) AS n FROM messages WHERE session_id = %s", (sid,))
            assert after_msgs["n"] == 3, f"messages duplicated on rerun: {after_msgs}"

            # new source messages still migrate incrementally
            sq = sqlite3.connect(str(fixture))
            sq.execute(
                "INSERT INTO messages (session_id, role, content, timestamp) "
                "VALUES (?, ?, ?, ?)",
                (sid, "assistant", "later", time.time() + 10),
            )
            sq.commit()
            sq.close()
            result3 = subprocess.run(
                [sys.executable, str(script), "--db", str(fixture), "--dsn", DSN],
                capture_output=True, text=True, timeout=30, check=False,
            )
            assert result3.returncode == 0, result3.stderr
            after_msgs2 = db.fetch_one(
                "SELECT COUNT(*) AS n FROM messages WHERE session_id = %s", (sid,))
            assert after_msgs2["n"] == 4, f"incremental migrate failed: {after_msgs2}"

            print("ok  migrate_state_db (1 session, 3 messages migrated + 1 incremental)")
    finally:
        db.close()


def test_provider_on_session_end(PgConnection, Embedder, MemoryStore):
    """on_session_end must dump full transcript without duplicating sync_turn rows."""
    provider_mod = _load_provider()
    sid = f"test-provider-hook-{int(time.time() * 1000)}"
    provider = provider_mod.HermesPgMemoryProvider({"dsn": DSN})
    try:
        provider.initialize(sid)
        store = provider._store
        provider.sync_turn("hi", "yo")

        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "yo"},
            {"role": "tool", "content": "out", "tool_name": "bash"},
        ]
        provider.on_session_end(messages)
        rows = store.db.fetch_all(
            "SELECT turn_index, role, content FROM messages "
            "WHERE session_id = %s ORDER BY turn_index",
            (sid,),
        )
        pairs = [(r["role"], r["content"]) for r in rows]
        assert pairs.count(("user", "hi")) == 1, pairs
        assert pairs.count(("assistant", "yo")) == 1, pairs
        assert ("system", "sys") in pairs
        assert ("tool", "out") in pairs
        assert len(rows) == 4, rows

        provider.on_session_end(messages)
        rows2 = store.db.fetch_all(
            "SELECT turn_index, role, content FROM messages WHERE session_id = %s",
            (sid,),
        )
        assert len(rows2) == 4, f"on_session_end not idempotent: {rows2}"
        print("ok  provider on_session_end (dedup + transcript fill)")
    finally:
        provider.shutdown()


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
    test_transcript_mirror(PgConn, Emb, Store)
    test_migrate_state_db(PgConn, Emb, Store)
    test_provider_on_session_end(PgConn, Emb, Store)
    print()
    print("all tests passed")
