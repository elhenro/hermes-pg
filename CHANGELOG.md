# Changelog

## 0.3.0 — 2026-05-14

Quality + speed wins from leveraging Postgres harder.

- **Hybrid search (RRF)**: `memory_search` and `research_search` now
  default to reciprocal-rank-fusion across vector + full-text. Big win
  on short/typo queries where pure vector underperforms. `mode` arg
  switches to `"vector"` or `"fts"` if needed.
- **Semantic dedup on `memory_store`**: pre-insert cosine check against
  same-source memories. If similarity ≥ `dedup_threshold` (default 0.97),
  the existing row's `trust_score` is bumped and its id returned —
  prevents table bloat from repeated facts. Pass `dedup_threshold=0` to
  disable.
- **pg_trgm fuzzy entity resolve**: new `entity_resolve` tool returns
  the closest existing entity by trigram similarity. `entity_relate`
  auto-resolves names that don't match exactly (e.g., `"Postgres"` →
  `"PostgreSQL"`).
- **Embedding cache**: new `embedding_cache(content_hash, model →
  vector)` table. `Embedder` consults it before calling Ollama, writes
  through on miss. Tracks `cache_hits`/`cache_misses` for inspection.
- Schema: `idx_entities_name_trgm` (GIN gin_trgm_ops) +
  `embedding_cache` table.
- Tests: 4 new cases (hybrid, dedup, fuzzy entity, cache); 13 total.

## 0.2.0 — 2026-05-14

Dashboards, archives, cron-result tracking — the "future things" from
the 0.1.0 README scope.

- `metrics_summary`: rollup of turns/tokens/cost + avg/p50/p95 latency
  over a configurable hour window, plus per-model breakdown
- `metrics_timeseries`: hour or day buckets for charting (tokens_in,
  tokens_out, cost, tool_calls, latency_ms, or turn count)
- `research_list`: recent-first archive browse with tag + recency filters
  (complement to semantic `research_search`)
- `cron_log` / `cron_history` / `cron_summary`: scheduled-job result
  tracking — write outcomes, read past runs, get per-job ok/fail rollup
- Tests: 3 new integration cases covering metrics dashboards, research
  archive, cron tracking (9 total)
- Tool count: 9 → 15

## 0.1.0 — 2026-05-14

Initial release. Postgres+pgvector memory provider for Hermes Agent.

- 9 tools: memory store/search, research store/search, entity store/relate,
  knowledge_tell, metrics_query, pg_stats
- HNSW vector indexes (works at any table size)
- Ollama `nomic-embed-text` embeddings (768d)
- Auto-starts Docker container in `is_available()` when PG is down
- Falls back to builtin memory if Docker/PG unreachable
- `get_config_schema()` + `save_config()` for `hermes memory setup` integration
- Docker infra: `pgvector/pgvector:pg16`, persistent volume, healthcheck
