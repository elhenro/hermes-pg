"""CRUD operations for the PG memory plugin."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Any

from .embed import Embedder
from .schema import PgConnection

logger = logging.getLogger(__name__)


def _vec_str(embedding: list[float] | None) -> str | None:
    if not embedding:
        return None
    return "[" + ",".join(str(v) for v in embedding) + "]"


def _iso(row: dict, *keys: str) -> None:
    for k in keys:
        if k in row and isinstance(row[k], datetime):
            row[k] = row[k].isoformat()


class MemoryStore:
    """High-level store operations backed by PG + embeddings."""

    def __init__(self, db: PgConnection, embedder: Embedder):
        self.db = db
        self.embedder = embedder

    # memories

    def store_memory(
        self,
        content: str,
        metadata: dict[str, Any] | None = None,
        trust_score: float = 0.5,
        source: str = "turn",
        session_id: str = "",
        platform: str = "",
        dedup_threshold: float = 0.97,
    ) -> str | None:
        """Insert a memory. If a near-duplicate exists (cosine sim >= threshold
        within the same source), bump its trust + accessed_at and return its id
        instead of inserting. Pass dedup_threshold=0 to disable.
        """
        vec = self.embedder.embed(content)
        embedding_str = _vec_str(vec)
        if vec and dedup_threshold > 0:
            dup = self.db.fetch_one(
                """SELECT id, trust_score,
                          1 - (embedding <=> %s::vector) AS sim
                   FROM memories
                   WHERE embedding IS NOT NULL AND source = %s
                   ORDER BY embedding <=> %s::vector
                   LIMIT 1""",
                (embedding_str, source, embedding_str),
            )
            if dup and dup["sim"] >= dedup_threshold:
                new_trust = min(1.0, max(float(dup["trust_score"]), float(trust_score)) + 0.05)
                self.db.execute(
                    "UPDATE memories SET accessed_at = NOW(), trust_score = %s WHERE id = %s",
                    (new_trust, dup["id"]),
                )
                return str(dup["id"])
        meta_json = json.dumps(metadata or {})
        result = self.db.fetch_one(
            """INSERT INTO memories (content, embedding, metadata, trust_score, source, session_id, platform)
               VALUES (%s, %s::vector, %s::jsonb, %s, %s, %s, %s)
               RETURNING id""",
            (content, embedding_str, meta_json, trust_score,
             source, session_id or None, platform or None),
        )
        return str(result["id"]) if result else None

    def search_memories(
        self,
        query: str,
        limit: int = 5,
        min_trust: float = 0.0,
        source: str | None = None,
        mode: str = "hybrid",
    ) -> list[dict[str, Any]]:
        """Search memories.

        mode:
          - "hybrid" (default): RRF-fused vector + FTS rankings
          - "vector": pure cosine similarity
          - "fts": full-text only (also used as fallback if embedder down)
        """
        if mode not in {"hybrid", "vector", "fts"}:
            mode = "hybrid"
        embedding = self.embedder.embed(query) if mode != "fts" else None
        embedding_str = _vec_str(embedding) if embedding else None

        if mode == "hybrid" and embedding_str:
            src_filter_sql = "AND source = %s" if source else ""
            src_param = (source,) if source else ()
            sql = f"""
                WITH vec AS (
                    SELECT id, ROW_NUMBER() OVER (ORDER BY embedding <=> %s::vector) AS rk
                    FROM memories
                    WHERE embedding IS NOT NULL AND trust_score >= %s {src_filter_sql}
                    ORDER BY embedding <=> %s::vector
                    LIMIT 50
                ),
                fts AS (
                    SELECT m.id,
                           ROW_NUMBER() OVER (
                               ORDER BY ts_rank(to_tsvector('english', m.content), q) DESC
                           ) AS rk
                    FROM memories m, plainto_tsquery('english', %s) q
                    WHERE to_tsvector('english', m.content) @@ q
                      AND m.trust_score >= %s {src_filter_sql.replace("source", "m.source")}
                    ORDER BY ts_rank(to_tsvector('english', m.content), q) DESC
                    LIMIT 50
                ),
                fused AS (
                    SELECT COALESCE(v.id, f.id) AS id,
                           (COALESCE(1.0/(60 + v.rk), 0) + COALESCE(1.0/(60 + f.rk), 0)) AS score
                    FROM vec v FULL OUTER JOIN fts f USING (id)
                )
                SELECT m.id, m.content, m.metadata, m.trust_score, m.source, m.session_id,
                       m.platform, m.created_at, fused.score AS similarity
                FROM fused JOIN memories m ON m.id = fused.id
                ORDER BY fused.score DESC
                LIMIT %s
            """
            params = (
                (embedding_str, min_trust) + src_param + (embedding_str,) +
                (query, min_trust) + src_param +
                (limit,)
            )
            rows = self.db.fetch_all(sql, params)
        elif (mode == "vector" or mode == "hybrid") and embedding_str:
            # vector-only (also when caller asked hybrid but want pure vector path)
            if source:
                rows = self.db.fetch_all(
                    """SELECT id, content, metadata, trust_score, source, session_id,
                              platform, created_at,
                              1 - (embedding <=> %s::vector) AS similarity
                       FROM memories
                       WHERE embedding IS NOT NULL AND trust_score >= %s AND source = %s
                       ORDER BY embedding <=> %s::vector
                       LIMIT %s""",
                    (embedding_str, min_trust, source, embedding_str, limit),
                )
            else:
                rows = self.db.fetch_all(
                    """SELECT id, content, metadata, trust_score, source, session_id,
                              platform, created_at,
                              1 - (embedding <=> %s::vector) AS similarity
                       FROM memories
                       WHERE embedding IS NOT NULL AND trust_score >= %s
                       ORDER BY embedding <=> %s::vector
                       LIMIT %s""",
                    (embedding_str, min_trust, embedding_str, limit),
                )
        else:
            if source:
                rows = self.db.fetch_all(
                    """SELECT id, content, metadata, trust_score, source, session_id,
                              platform, created_at, 0 AS similarity
                       FROM memories
                       WHERE trust_score >= %s AND source = %s
                         AND to_tsvector('english', content) @@ plainto_tsquery('english', %s)
                       ORDER BY created_at DESC
                       LIMIT %s""",
                    (min_trust, source, query, limit),
                )
            else:
                rows = self.db.fetch_all(
                    """SELECT id, content, metadata, trust_score, source, session_id,
                              platform, created_at, 0 AS similarity
                       FROM memories
                       WHERE trust_score >= %s
                         AND to_tsvector('english', content) @@ plainto_tsquery('english', %s)
                       ORDER BY created_at DESC
                       LIMIT %s""",
                    (min_trust, query, limit),
                )
        for row in rows:
            if row.get("id") is not None:
                row["id"] = str(row["id"])
            _iso(row, "created_at", "accessed_at")
        return rows

    def get_memory(self, memory_id: str) -> dict[str, Any] | None:
        row = self.db.fetch_one(
            "UPDATE memories SET accessed_at = NOW() WHERE id = %s RETURNING *",
            (memory_id,),
        )
        if row:
            row["id"] = str(row["id"])
            _iso(row, "created_at", "accessed_at")
        return row

    def delete_memory(self, memory_id: str) -> bool:
        self.db.execute("DELETE FROM memories WHERE id = %s", (memory_id,))
        return True

    # sessions

    def upsert_session(
        self,
        session_id: str,
        title: str = "",
        model: str = "",
        provider: str = "",
        platform: str = "",
        turn_count: int = 0,
        token_in: int = 0,
        token_out: int = 0,
        cost: float = 0.0,
        ended: bool = False,
        # extended metadata mirroring core state.db
        source: str = "",
        user_id: str = "",
        system_prompt: str = "",
        model_config: dict[str, Any] | None = None,
        parent_session_id: str = "",
        end_reason: str = "",
        message_count: int = 0,
        tool_call_count: int = 0,
        api_call_count: int = 0,
        cache_read_tokens: int = 0,
        cache_write_tokens: int = 0,
        reasoning_tokens: int = 0,
        billing_provider: str = "",
        billing_base_url: str = "",
        billing_mode: str = "",
        estimated_cost_usd: float | None = None,
        actual_cost_usd: float | None = None,
        cost_status: str = "",
        cost_source: str = "",
        pricing_version: str = "",
        handoff_state: str = "",
        handoff_platform: str = "",
        handoff_error: str = "",
        started_at: float | None = None,
        ended_at: float | None = None,
    ) -> None:
        """Upsert session row. Token/cost cols accumulate; metadata is replaced
        when non-empty. Pass `ended=True` or `ended_at` (epoch) to stamp end.
        """
        mc_json = json.dumps(model_config) if model_config else None
        # started_at/ended_at as epoch floats — convert to TIMESTAMPTZ via to_timestamp
        sa_clause = "to_timestamp(%s)" if started_at is not None else "NOW()"
        sa_param: tuple = (started_at,) if started_at is not None else ()
        ea_clause = "to_timestamp(%s)" if ended_at is not None else ("NOW()" if ended else "NULL")
        ea_param: tuple = (ended_at,) if ended_at is not None else ()
        sql = f"""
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
                %s, {sa_clause}, {ea_clause}
            )
            ON CONFLICT (id) DO UPDATE SET
                title              = COALESCE(EXCLUDED.title, sessions.title),
                model              = COALESCE(EXCLUDED.model, sessions.model),
                provider           = COALESCE(EXCLUDED.provider, sessions.provider),
                platform           = COALESCE(EXCLUDED.platform, sessions.platform),
                source             = COALESCE(EXCLUDED.source, sessions.source),
                user_id            = COALESCE(EXCLUDED.user_id, sessions.user_id),
                system_prompt      = COALESCE(EXCLUDED.system_prompt, sessions.system_prompt),
                model_config       = COALESCE(EXCLUDED.model_config, sessions.model_config),
                parent_session_id  = COALESCE(EXCLUDED.parent_session_id, sessions.parent_session_id),
                end_reason         = COALESCE(EXCLUDED.end_reason, sessions.end_reason),
                turn_count         = GREATEST(sessions.turn_count, EXCLUDED.turn_count),
                message_count      = GREATEST(sessions.message_count, EXCLUDED.message_count),
                tool_call_count    = GREATEST(sessions.tool_call_count, EXCLUDED.tool_call_count),
                api_call_count     = GREATEST(sessions.api_call_count, EXCLUDED.api_call_count),
                token_in           = sessions.token_in + EXCLUDED.token_in,
                token_out          = sessions.token_out + EXCLUDED.token_out,
                cache_read_tokens  = sessions.cache_read_tokens + EXCLUDED.cache_read_tokens,
                cache_write_tokens = sessions.cache_write_tokens + EXCLUDED.cache_write_tokens,
                reasoning_tokens   = sessions.reasoning_tokens + EXCLUDED.reasoning_tokens,
                cost               = sessions.cost + EXCLUDED.cost,
                billing_provider   = COALESCE(EXCLUDED.billing_provider, sessions.billing_provider),
                billing_base_url   = COALESCE(EXCLUDED.billing_base_url, sessions.billing_base_url),
                billing_mode       = COALESCE(EXCLUDED.billing_mode, sessions.billing_mode),
                estimated_cost_usd = COALESCE(EXCLUDED.estimated_cost_usd, sessions.estimated_cost_usd),
                actual_cost_usd    = COALESCE(EXCLUDED.actual_cost_usd, sessions.actual_cost_usd),
                cost_status        = COALESCE(EXCLUDED.cost_status, sessions.cost_status),
                cost_source        = COALESCE(EXCLUDED.cost_source, sessions.cost_source),
                pricing_version    = COALESCE(EXCLUDED.pricing_version, sessions.pricing_version),
                handoff_state      = COALESCE(EXCLUDED.handoff_state, sessions.handoff_state),
                handoff_platform   = COALESCE(EXCLUDED.handoff_platform, sessions.handoff_platform),
                handoff_error      = COALESCE(EXCLUDED.handoff_error, sessions.handoff_error),
                ended_at           = COALESCE(EXCLUDED.ended_at, sessions.ended_at)
        """
        params = (
            session_id, title or None, model or None, provider or None,
            platform or None, source or None, user_id or None,
            system_prompt or None, mc_json, parent_session_id or None,
            end_reason or None,
            turn_count, message_count, tool_call_count, api_call_count,
            token_in, token_out, cache_read_tokens, cache_write_tokens,
            reasoning_tokens, cost, billing_provider or None,
            billing_base_url or None, billing_mode or None,
            estimated_cost_usd, actual_cost_usd, cost_status or None,
            cost_source or None, pricing_version or None,
            handoff_state or None, handoff_platform or None,
            handoff_error or None,
        ) + sa_param + ea_param
        self.db.execute(sql, params)

    # messages

    def store_message(
        self,
        session_id: str,
        turn_index: int,
        role: str,
        content: str = "",
        tool_name: str = "",
        tokens: int = 0,
        tool_call_id: str = "",
        tool_calls: Any | None = None,
        finish_reason: str = "",
        reasoning: str = "",
        reasoning_content: str = "",
        reasoning_details: Any | None = None,
        codex_reasoning_items: Any | None = None,
        codex_message_items: Any | None = None,
        created_at: float | None = None,
        embed: bool = True,
    ) -> int | None:
        """Store a single message. Set embed=False to skip Ollama (bulk migration)."""
        embedding_str = _vec_str(self.embedder.embed(content)) if (embed and content) else None
        ca_clause = "to_timestamp(%s)" if created_at is not None else "NOW()"
        ca_param: tuple = (created_at,) if created_at is not None else ()
        # JSONB cols accept stringified JSON or None
        def _j(v):
            if v is None:
                return None
            if isinstance(v, str):
                return v
            return json.dumps(v)
        sql = f"""
            INSERT INTO messages (
                session_id, turn_index, role, content, embedding, tool_name,
                tokens, tool_call_id, tool_calls, finish_reason, reasoning,
                reasoning_content, reasoning_details, codex_reasoning_items,
                codex_message_items, created_at
            ) VALUES (
                %s, %s, %s, %s, %s::vector, %s,
                %s, %s, %s::jsonb, %s, %s,
                %s, %s::jsonb, %s::jsonb,
                %s::jsonb, {ca_clause}
            ) RETURNING id
        """
        params = (
            session_id, turn_index, role, content or None, embedding_str,
            tool_name or None, tokens or None, tool_call_id or None,
            _j(tool_calls), finish_reason or None, reasoning or None,
            reasoning_content or None, _j(reasoning_details),
            _j(codex_reasoning_items), _j(codex_message_items),
        ) + ca_param
        result = self.db.fetch_one(sql, params)
        return result["id"] if result else None

    def next_turn_index(self, session_id: str) -> int:
        """Return the next turn_index for a session (max+1, 0 if empty)."""
        row = self.db.fetch_one(
            "SELECT COALESCE(MAX(turn_index), -1) + 1 AS n FROM messages WHERE session_id = %s",
            (session_id,),
        )
        return int(row["n"]) if row else 0

    def message_exists(self, session_id: str, turn_index: int, role: str) -> bool:
        """Idempotency check for migrations."""
        row = self.db.fetch_one(
            "SELECT 1 FROM messages WHERE session_id = %s AND turn_index = %s AND role = %s LIMIT 1",
            (session_id, turn_index, role),
        )
        return row is not None

    # research

    def store_research(
        self,
        query: str,
        content: str,
        url: str = "",
        title: str = "",
        summary: str = "",
        tags: list[str] | None = None,
        source: str = "web_search",
        session_id: str = "",
    ) -> str | None:
        embedding_str = _vec_str(self.embedder.embed(content[:4000]))
        result = self.db.fetch_one(
            """INSERT INTO research (query, url, title, content, summary, embedding, tags, source, session_id)
               VALUES (%s, %s, %s, %s, %s, %s::vector, %s, %s, %s)
               RETURNING id""",
            (query, url or None, title or None, content, summary or None,
             embedding_str, list(tags or []), source, session_id or None),
        )
        return str(result["id"]) if result else None

    def search_research(
        self,
        query: str,
        limit: int = 5,
        mode: str = "hybrid",
    ) -> list[dict[str, Any]]:
        """Hybrid (RRF) by default. mode in {'hybrid','vector','fts'}."""
        if mode not in {"hybrid", "vector", "fts"}:
            mode = "hybrid"
        embedding = self.embedder.embed(query) if mode != "fts" else None
        embedding_str = _vec_str(embedding) if embedding else None
        if mode == "hybrid" and embedding_str:
            rows = self.db.fetch_all(
                """
                WITH vec AS (
                    SELECT id, ROW_NUMBER() OVER (ORDER BY embedding <=> %s::vector) AS rk
                    FROM research
                    WHERE embedding IS NOT NULL
                    ORDER BY embedding <=> %s::vector
                    LIMIT 50
                ),
                fts AS (
                    SELECT r.id, ROW_NUMBER() OVER (
                        ORDER BY ts_rank(
                            to_tsvector('english', r.content || ' ' || COALESCE(r.title, '')),
                            q
                        ) DESC
                    ) AS rk
                    FROM research r, plainto_tsquery('english', %s) q
                    WHERE to_tsvector('english', r.content || ' ' || COALESCE(r.title, '')) @@ q
                    ORDER BY ts_rank(
                        to_tsvector('english', r.content || ' ' || COALESCE(r.title, '')),
                        q
                    ) DESC
                    LIMIT 50
                ),
                fused AS (
                    SELECT COALESCE(v.id, f.id) AS id,
                           (COALESCE(1.0/(60 + v.rk), 0) + COALESCE(1.0/(60 + f.rk), 0)) AS score
                    FROM vec v FULL OUTER JOIN fts f USING (id)
                )
                SELECT r.id, r.query, r.url, r.title, r.content, r.summary, r.tags, r.source,
                       r.created_at, fused.score AS similarity
                FROM fused JOIN research r ON r.id = fused.id
                ORDER BY fused.score DESC
                LIMIT %s
                """,
                (embedding_str, embedding_str, query, limit),
            )
        elif embedding_str:
            rows = self.db.fetch_all(
                """SELECT id, query, url, title, content, summary, tags, source,
                          created_at, 1 - (embedding <=> %s::vector) AS similarity
                   FROM research
                   WHERE embedding IS NOT NULL
                   ORDER BY embedding <=> %s::vector
                   LIMIT %s""",
                (embedding_str, embedding_str, limit),
            )
        else:
            rows = self.db.fetch_all(
                """SELECT id, query, url, title, content, summary, tags, source,
                          created_at, 0 AS similarity
                   FROM research
                   WHERE to_tsvector('english', content || ' ' || COALESCE(title, ''))
                         @@ plainto_tsquery('english', %s)
                   ORDER BY created_at DESC
                   LIMIT %s""",
                (query, limit),
            )
        for row in rows:
            row["id"] = str(row["id"])
            _iso(row, "created_at")
        return rows

    # entities

    def upsert_entity(
        self,
        name: str,
        type_: str = "",
        description: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> str:
        embed_input = f"{name}: {description}" if description else name
        embedding_str = _vec_str(self.embedder.embed(embed_input))
        meta_json = json.dumps(metadata or {})
        result = self.db.fetch_one(
            """INSERT INTO entities (name, type, description, metadata, embedding)
               VALUES (%s, %s, %s, %s::jsonb, %s::vector)
               ON CONFLICT (name) DO UPDATE SET
                   type = EXCLUDED.type,
                   description = EXCLUDED.description,
                   metadata = EXCLUDED.metadata,
                   embedding = EXCLUDED.embedding,
                   updated_at = NOW()
               RETURNING id""",
            (name, type_ or None, description or None, meta_json, embedding_str),
        )
        return str(result["id"]) if result else ""

    def resolve_entity(
        self,
        name: str,
        min_sim: float = 0.4,
    ) -> dict[str, Any] | None:
        """Fuzzy-match entity by trigram similarity. Returns {name, sim} or None.

        Exact match wins (sim=1.0). Otherwise pg_trgm `similarity()` over name.
        """
        if not name:
            return None
        exact = self.db.fetch_one(
            "SELECT id, name, type FROM entities WHERE name = %s",
            (name,),
        )
        if exact:
            return {"id": str(exact["id"]), "name": exact["name"],
                    "type": exact.get("type"), "sim": 1.0, "exact": True}
        row = self.db.fetch_one(
            """SELECT id, name, type, similarity(name, %s) AS sim
               FROM entities
               WHERE similarity(name, %s) >= %s
               ORDER BY sim DESC
               LIMIT 1""",
            (name, name, min_sim),
        )
        if not row or row["sim"] < min_sim:
            return None
        return {"id": str(row["id"]), "name": row["name"],
                "type": row.get("type"), "sim": float(row["sim"]), "exact": False}

    def relate_entities(
        self,
        source_name: str,
        target_name: str,
        relation_type: str,
        strength: float = 1.0,
        fuzzy: bool = True,
    ) -> dict[str, Any]:
        """Create a relation. If `fuzzy` and a name doesn't match exactly,
        falls back to trigram resolution. Returns the resolved names + a
        flag for whether either side was fuzzy-matched.
        """
        s_name, t_name = source_name, target_name
        s_fuzzy = t_fuzzy = False
        if fuzzy:
            r = self.resolve_entity(source_name)
            if r and not r["exact"]:
                s_name, s_fuzzy = r["name"], True
            r = self.resolve_entity(target_name)
            if r and not r["exact"]:
                t_name, t_fuzzy = r["name"], True
        self.db.execute(
            """INSERT INTO entity_relations (source_id, target_id, relation_type, strength)
               SELECT s.id, t.id, %s, %s
               FROM entities s, entities t
               WHERE s.name = %s AND t.name = %s
               ON CONFLICT DO NOTHING""",
            (relation_type, strength, s_name, t_name),
        )
        return {"source": s_name, "target": t_name, "relation": relation_type,
                "source_fuzzy": s_fuzzy, "target_fuzzy": t_fuzzy}

    def search_entities(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        embedding = self.embedder.embed(query)
        if embedding:
            embedding_str = _vec_str(embedding)
            rows = self.db.fetch_all(
                """SELECT id, name, type, description, metadata, updated_at,
                          1 - (embedding <=> %s::vector) AS similarity
                   FROM entities
                   WHERE embedding IS NOT NULL
                   ORDER BY embedding <=> %s::vector
                   LIMIT %s""",
                (embedding_str, embedding_str, limit),
            )
        else:
            rows = self.db.fetch_all(
                """SELECT id, name, type, description, metadata, updated_at, 0 AS similarity
                   FROM entities
                   WHERE to_tsvector('english', name || ' ' || COALESCE(description, ''))
                         @@ plainto_tsquery('english', %s)
                   LIMIT %s""",
                (query, limit),
            )
        for row in rows:
            row["id"] = str(row["id"])
            _iso(row, "updated_at")
        return rows

    # metrics

    def store_metric(
        self,
        session_id: str,
        turn_index: int,
        model: str = "",
        provider: str = "",
        tokens_in: int = 0,
        tokens_out: int = 0,
        cost: float = 0.0,
        latency_ms: int = 0,
        tool_calls: int = 0,
    ) -> None:
        self.db.execute(
            """INSERT INTO metrics (session_id, turn_index, model, provider,
                                    tokens_in, tokens_out, cost, latency_ms, tool_calls)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)""",
            (session_id, turn_index, model or None, provider or None,
             tokens_in, tokens_out, cost, latency_ms, tool_calls),
        )

    def query_metrics(
        self,
        metric: str = "tokens_in",
        group_by: str = "model",
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        allowed_metrics = {"tokens_in", "tokens_out", "cost", "tool_calls", "latency_ms"}
        allowed_groups = {"model", "provider", "session_id", "DATE(created_at)"}
        if metric not in allowed_metrics:
            return [{"error": f"Invalid metric '{metric}'. Allowed: {sorted(allowed_metrics)}"}]
        if group_by not in allowed_groups:
            return [{"error": f"Invalid group_by '{group_by}'. Allowed: {sorted(allowed_groups)}"}]
        return self.db.fetch_all(
            f"SELECT {group_by} AS key, SUM({metric}) AS total, COUNT(*) AS n FROM metrics "
            f"GROUP BY {group_by} ORDER BY total DESC LIMIT %s",
            (limit,),
        )

    def metrics_summary(self, hours: int = 24) -> dict[str, Any]:
        """Dashboard rollup: totals + latency percentiles + per-model breakdown."""
        hours = max(1, int(hours))
        totals = self.db.fetch_one(
            """SELECT COUNT(*) AS turns,
                      COALESCE(SUM(tokens_in), 0)  AS tokens_in,
                      COALESCE(SUM(tokens_out), 0) AS tokens_out,
                      COALESCE(SUM(cost), 0.0)     AS cost,
                      COALESCE(SUM(tool_calls), 0) AS tool_calls,
                      COALESCE(AVG(latency_ms), 0) AS avg_latency_ms,
                      COALESCE(percentile_cont(0.5)  WITHIN GROUP (ORDER BY latency_ms), 0) AS p50_latency_ms,
                      COALESCE(percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms), 0) AS p95_latency_ms
               FROM metrics
               WHERE created_at >= NOW() - (%s || ' hours')::interval""",
            (str(hours),),
        ) or {}
        by_model = self.db.fetch_all(
            """SELECT COALESCE(model, '(unknown)') AS model,
                      COALESCE(provider, '(unknown)') AS provider,
                      COUNT(*) AS turns,
                      COALESCE(SUM(tokens_in + tokens_out), 0) AS tokens,
                      COALESCE(SUM(cost), 0.0) AS cost
               FROM metrics
               WHERE created_at >= NOW() - (%s || ' hours')::interval
               GROUP BY model, provider
               ORDER BY tokens DESC""",
            (str(hours),),
        )
        return {"window_hours": hours, "totals": totals, "by_model": by_model}

    def metrics_timeseries(
        self,
        metric: str = "tokens_in",
        bucket: str = "hour",
        hours: int = 24,
    ) -> list[dict[str, Any]]:
        """Bucketed time-series for charting. bucket: 'hour' or 'day'."""
        allowed_metrics = {"tokens_in", "tokens_out", "cost", "tool_calls", "latency_ms", "turns"}
        allowed_buckets = {"hour", "day"}
        if metric not in allowed_metrics:
            return [{"error": f"Invalid metric '{metric}'. Allowed: {sorted(allowed_metrics)}"}]
        if bucket not in allowed_buckets:
            return [{"error": f"Invalid bucket '{bucket}'. Allowed: {sorted(allowed_buckets)}"}]
        hours = max(1, int(hours))
        agg = "COUNT(*)" if metric == "turns" else f"SUM({metric})"
        rows = self.db.fetch_all(
            f"""SELECT date_trunc(%s, created_at) AS ts,
                       COALESCE({agg}, 0) AS value
                FROM metrics
                WHERE created_at >= NOW() - (%s || ' hours')::interval
                GROUP BY ts
                ORDER BY ts ASC""",
            (bucket, str(hours)),
        )
        for r in rows:
            _iso(r, "ts")
        return rows

    # research archives

    def list_research(
        self,
        limit: int = 20,
        tag: str = "",
        since_hours: int = 0,
    ) -> list[dict[str, Any]]:
        """Browse research archive without semantic search (recent-first)."""
        where = []
        params: list[Any] = []
        if tag:
            where.append("%s = ANY(tags)")
            params.append(tag)
        if since_hours and since_hours > 0:
            where.append("created_at >= NOW() - (%s || ' hours')::interval")
            params.append(str(int(since_hours)))
        clause = ("WHERE " + " AND ".join(where)) if where else ""
        params.append(int(limit))
        rows = self.db.fetch_all(
            f"""SELECT id, query, url, title, summary, tags, source, created_at
                FROM research
                {clause}
                ORDER BY created_at DESC
                LIMIT %s""",
            tuple(params),
        )
        for r in rows:
            r["id"] = str(r["id"])
            _iso(r, "created_at")
        return rows

    # cron

    def store_cron_result(
        self,
        job_id: str,
        status: str,
        job_name: str = "",
        duration_ms: int = 0,
        output_len: int = 0,
        error: str = "",
        tokens_used: int = 0,
    ) -> None:
        self.db.execute(
            """INSERT INTO cron_results (job_id, job_name, status, duration_ms,
                                         output_len, error, tokens_used)
               VALUES (%s, %s, %s, %s, %s, %s, %s)""",
            (job_id, job_name or None, status, duration_ms, output_len,
             error or None, tokens_used),
        )

    def query_cron_results(
        self,
        job_id: str = "",
        status: str = "",
        since_hours: int = 0,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Read cron job history. Filter by job_id/status/time window."""
        where = []
        params: list[Any] = []
        if job_id:
            where.append("job_id = %s")
            params.append(job_id)
        if status:
            where.append("status = %s")
            params.append(status)
        if since_hours and since_hours > 0:
            where.append("created_at >= NOW() - (%s || ' hours')::interval")
            params.append(str(int(since_hours)))
        clause = ("WHERE " + " AND ".join(where)) if where else ""
        params.append(int(limit))
        rows = self.db.fetch_all(
            f"""SELECT id, job_id, job_name, status, duration_ms, output_len,
                       error, tokens_used, created_at
                FROM cron_results
                {clause}
                ORDER BY created_at DESC
                LIMIT %s""",
            tuple(params),
        )
        for r in rows:
            _iso(r, "created_at")
        return rows

    def cron_summary(self, hours: int = 24) -> dict[str, Any]:
        """Per-job rollup: success/fail counts, avg duration, last run."""
        hours = max(1, int(hours))
        per_job = self.db.fetch_all(
            """SELECT job_id,
                      COALESCE(MAX(job_name), '') AS job_name,
                      COUNT(*) AS runs,
                      SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END) AS ok,
                      SUM(CASE WHEN status != 'success' THEN 1 ELSE 0 END) AS failed,
                      COALESCE(AVG(duration_ms), 0)::int AS avg_duration_ms,
                      MAX(created_at) AS last_run
               FROM cron_results
               WHERE created_at >= NOW() - (%s || ' hours')::interval
               GROUP BY job_id
               ORDER BY last_run DESC""",
            (str(hours),),
        )
        for r in per_job:
            _iso(r, "last_run")
        return {"window_hours": hours, "jobs": per_job}

    # preferences

    def set_preference(
        self,
        key: str,
        value: Any,
        confidence: float = 0.5,
        source: str = "",
    ) -> None:
        val_json = json.dumps(value)
        self.db.execute(
            """INSERT INTO preferences (key, value, confidence, source)
               VALUES (%s, %s::jsonb, %s, %s)
               ON CONFLICT (key) DO UPDATE SET
                   value = EXCLUDED.value,
                   confidence = EXCLUDED.confidence,
                   source = EXCLUDED.source,
                   updated_at = NOW()""",
            (key, val_json, confidence, source or None),
        )

    def get_preference(self, key: str) -> Any | None:
        row = self.db.fetch_one("SELECT value FROM preferences WHERE key = %s", (key,))
        return row["value"] if row else None

    # unified

    def unified_search(self, query: str, limit_per_source: int = 3) -> dict[str, list[dict]]:
        return {
            "memories": self.search_memories(query, limit=limit_per_source),
            "research": self.search_research(query, limit=limit_per_source),
            "entities": self.search_entities(query, limit=limit_per_source),
        }

    def get_stats(self) -> dict[str, Any]:
        counts = self.db.fetch_all(
            """SELECT 'memories' AS tbl, COUNT(*) AS n FROM memories
               UNION ALL SELECT 'messages', COUNT(*) FROM messages
               UNION ALL SELECT 'research', COUNT(*) FROM research
               UNION ALL SELECT 'entities', COUNT(*) FROM entities
               UNION ALL SELECT 'metrics', COUNT(*) FROM metrics
               UNION ALL SELECT 'cron_results', COUNT(*) FROM cron_results"""
        )
        stat_map = {r["tbl"]: int(r["n"]) for r in counts}
        stat_map["total"] = sum(stat_map.values())
        return stat_map
