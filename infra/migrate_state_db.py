#!/usr/bin/env python3
"""Migrate hermes core state.db (SQLite) into hermes-pg.

Reads ~/.hermes/state.db, copies `sessions` + `messages` into PG.
Idempotent: ON CONFLICT DO NOTHING for sessions; (session_id, turn_index,
role) probe for messages. Safe to re-run.

Embeddings are skipped by default (--with-embeddings to enable, requires
Ollama up). Bulk import of 20k+ messages is too slow with embeddings —
the on_session_end hook will embed turns going forward.

Usage:
    python infra/migrate_state_db.py [--db PATH] [--dsn DSN]
                                     [--limit N] [--with-embeddings]
                                     [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import time
from typing import Any

import psycopg2
from psycopg2.extras import execute_batch

DEFAULT_DB = os.path.expanduser("~/.hermes/state.db")
DEFAULT_DSN = os.environ.get(
    "HERMES_PG_DSN", "postgresql://hermes:hermes@localhost:5432/hermes"
)

SESSION_COLS = [
    "id", "source", "user_id", "model", "model_config", "system_prompt",
    "parent_session_id", "started_at", "ended_at", "end_reason",
    "message_count", "tool_call_count", "input_tokens", "output_tokens",
    "cache_read_tokens", "cache_write_tokens", "reasoning_tokens",
    "billing_provider", "billing_base_url", "billing_mode",
    "estimated_cost_usd", "actual_cost_usd", "cost_status", "cost_source",
    "pricing_version", "title", "api_call_count", "handoff_state",
    "handoff_platform", "handoff_error",
]

MESSAGE_COLS = [
    "id", "session_id", "role", "content", "tool_call_id", "tool_calls",
    "tool_name", "timestamp", "token_count", "finish_reason", "reasoning",
    "reasoning_details", "codex_reasoning_items", "reasoning_content",
    "codex_message_items",
]


def _maybe_json(value: Any) -> str | None:
    """SQLite stores JSON as TEXT. Return string-as-is for JSONB column."""
    if value is None or value == "":
        return None
    if isinstance(value, (dict, list)):
        return json.dumps(value)
    return str(value)


def _connect_sqlite(path: str) -> sqlite3.Connection:
    if not os.path.exists(path):
        sys.exit(f"sqlite db not found: {path}")
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def _connect_pg(dsn: str):
    return psycopg2.connect(dsn)


def _ensure_session_id(pg_cur, session_id: str) -> None:
    """Create a placeholder row so message FK is satisfied."""
    pg_cur.execute(
        "INSERT INTO sessions (id) VALUES (%s) ON CONFLICT DO NOTHING",
        (session_id,),
    )


def migrate_sessions(sq_cur, pg_cur, limit: int | None) -> int:
    sql = "SELECT * FROM sessions ORDER BY started_at ASC"
    if limit:
        sql += f" LIMIT {int(limit)}"
    sq_cur.execute(sql)
    rows = sq_cur.fetchall()
    count = 0
    batch = []
    for r in rows:
        d = dict(r)
        batch.append(
            (
                d["id"],
                d.get("title") or None,
                d.get("model") or None,
                None,  # provider — not in core schema
                None,  # platform — derive from source
                d.get("source") or None,
                d.get("user_id") or None,
                d.get("system_prompt") or None,
                _maybe_json(d.get("model_config")),
                d.get("parent_session_id") or None,
                d.get("end_reason") or None,
                int(d.get("message_count") or 0),
                int(d.get("message_count") or 0),
                int(d.get("tool_call_count") or 0),
                int(d.get("api_call_count") or 0),
                int(d.get("input_tokens") or 0),
                int(d.get("output_tokens") or 0),
                int(d.get("cache_read_tokens") or 0),
                int(d.get("cache_write_tokens") or 0),
                int(d.get("reasoning_tokens") or 0),
                float(d.get("actual_cost_usd") or d.get("estimated_cost_usd") or 0.0),
                d.get("billing_provider") or None,
                d.get("billing_base_url") or None,
                d.get("billing_mode") or None,
                d.get("estimated_cost_usd"),
                d.get("actual_cost_usd"),
                d.get("cost_status") or None,
                d.get("cost_source") or None,
                d.get("pricing_version") or None,
                d.get("handoff_state") or None,
                d.get("handoff_platform") or None,
                d.get("handoff_error") or None,
                d.get("started_at"),
                d.get("ended_at"),
            )
        )
        count += 1

    if not batch:
        return 0

    sql_insert = """
        INSERT INTO sessions (
            id, title, model, provider, platform, source, user_id,
            system_prompt, model_config, parent_session_id, end_reason,
            turn_count, message_count, tool_call_count, api_call_count,
            token_in, token_out, cache_read_tokens, cache_write_tokens,
            reasoning_tokens, cost, billing_provider, billing_base_url,
            billing_mode, estimated_cost_usd, actual_cost_usd, cost_status,
            cost_source, pricing_version, handoff_state, handoff_platform,
            handoff_error, started_at, ended_at
        ) VALUES (
            %s, %s, %s, %s, %s, %s, %s,
            %s, %s::jsonb, %s, %s,
            %s, %s, %s, %s,
            %s, %s, %s, %s,
            %s, %s, %s, %s,
            %s, %s, %s, %s,
            %s, %s, %s, %s,
            %s, to_timestamp(%s), to_timestamp(%s)
        )
        ON CONFLICT (id) DO NOTHING
    """
    execute_batch(pg_cur, sql_insert, batch, page_size=200)
    return count


def migrate_messages(sq_cur, pg_cur, limit: int | None, with_embeddings: bool) -> int:
    """Stream messages in batches; group by session for turn_index assignment."""
    if with_embeddings:
        # not implemented — would require Ollama. Falls back to no-embed.
        print("note: --with-embeddings is reserved; bulk embedding not implemented", file=sys.stderr)

    sql = "SELECT * FROM messages ORDER BY session_id, id ASC"
    if limit:
        sql += f" LIMIT {int(limit)}"
    sq_cur.execute(sql)

    # build a turn_index per session as we go (SQLite has no explicit one)
    per_session_idx: dict[str, int] = {}
    batch = []
    total = 0
    rows = sq_cur.fetchall()
    sids = {r["session_id"] for r in rows if r["session_id"]}
    seen_source_ids: set[tuple[str, int]] = set()

    # seed per_session_idx with existing PG max(turn_index) and skip
    # messages already migrated (keyed by SQLite row id)
    if sids:
        pg_cur.execute(
            "SELECT session_id, MAX(turn_index) AS mx FROM messages "
            "WHERE session_id = ANY(%s) GROUP BY session_id",
            (list(sids),),
        )
        for s, mx in pg_cur.fetchall():
            per_session_idx[s] = (int(mx) + 1) if mx is not None else 0

        pg_cur.execute(
            "SELECT session_id, source_message_id FROM messages "
            "WHERE session_id = ANY(%s) AND source_message_id IS NOT NULL",
            (list(sids),),
        )
        seen_source_ids = {(s, int(smid)) for s, smid in pg_cur.fetchall()}

        # ensure session FK targets exist
        for s in sids:
            _ensure_session_id(pg_cur, s)

    for r in rows:
        d = dict(r)
        sid = d.get("session_id")
        if not sid:
            continue
        src_id = d.get("id")
        source_id = int(src_id) if src_id is not None else None
        if source_id is not None and (sid, source_id) in seen_source_ids:
            continue
        ti = per_session_idx.get(sid, 0)
        per_session_idx[sid] = ti + 1
        batch.append(
            (
                sid,
                ti,
                d.get("role") or "unknown",
                d.get("content"),
                None,  # embedding — skipped in bulk
                d.get("tool_name") or None,
                int(d["token_count"]) if d.get("token_count") is not None else None,
                source_id,
                d.get("tool_call_id") or None,
                _maybe_json(d.get("tool_calls")),
                d.get("finish_reason") or None,
                d.get("reasoning") or None,
                d.get("reasoning_content") or None,
                _maybe_json(d.get("reasoning_details")),
                _maybe_json(d.get("codex_reasoning_items")),
                _maybe_json(d.get("codex_message_items")),
                d.get("timestamp"),
            )
        )
        if source_id is not None:
            seen_source_ids.add((sid, source_id))
        total += 1

    if not batch:
        return 0

    sql_insert = """
        INSERT INTO messages (
            session_id, turn_index, role, content, embedding, tool_name,
            tokens, source_message_id, tool_call_id, tool_calls, finish_reason,
            reasoning, reasoning_content, reasoning_details,
            codex_reasoning_items, codex_message_items, created_at
        ) VALUES (
            %s, %s, %s, %s, %s::vector, %s,
            %s, %s, %s, %s::jsonb, %s,
            %s, %s, %s::jsonb,
            %s::jsonb, %s::jsonb, to_timestamp(%s)
        )
        ON CONFLICT DO NOTHING
    """
    execute_batch(pg_cur, sql_insert, batch, page_size=500)
    return total


def main() -> int:
    ap = argparse.ArgumentParser(description="Migrate state.db -> hermes-pg")
    ap.add_argument("--db", default=DEFAULT_DB, help="Path to state.db")
    ap.add_argument("--dsn", default=DEFAULT_DSN, help="PG DSN")
    ap.add_argument("--limit", type=int, default=None, help="Cap rows per table (debug)")
    ap.add_argument("--with-embeddings", action="store_true",
                    help="Compute embeddings (slow; not yet implemented)")
    ap.add_argument("--dry-run", action="store_true", help="Connect + count only")
    args = ap.parse_args()

    print(f"sqlite: {args.db}")
    print(f"pg    : {args.dsn.split('@')[-1]}")

    sq = _connect_sqlite(args.db)
    sq_cur = sq.cursor()
    sq_cur.execute("SELECT COUNT(*) FROM sessions")
    s_total = sq_cur.fetchone()[0]
    sq_cur.execute("SELECT COUNT(*) FROM messages")
    m_total = sq_cur.fetchone()[0]
    print(f"source: {s_total} sessions, {m_total} messages")

    if args.dry_run:
        return 0

    pg = _connect_pg(args.dsn)
    try:
        with pg.cursor() as pg_cur:
            t0 = time.time()
            n_s = migrate_sessions(sq_cur, pg_cur, args.limit)
            pg.commit()
            print(f"sessions: {n_s} attempted in {time.time() - t0:.2f}s")

            t0 = time.time()
            n_m = migrate_messages(sq_cur, pg_cur, args.limit, args.with_embeddings)
            pg.commit()
            print(f"messages: {n_m} inserted in {time.time() - t0:.2f}s")

            pg_cur.execute("SELECT COUNT(*) FROM sessions")
            ps = pg_cur.fetchone()[0]
            pg_cur.execute("SELECT COUNT(*) FROM messages")
            pm = pg_cur.fetchone()[0]
            print(f"pg now : {ps} sessions, {pm} messages")
    finally:
        pg.close()
        sq.close()

    return 0


if __name__ == "__main__":
    sys.exit(main())
