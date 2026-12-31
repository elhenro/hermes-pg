# hermes-pg

Postgres+pgvector backend for [Hermes Agent](https://github.com/NousResearch/hermes-agent).

Ships a memory provider plugin (`hermes-pg-memory`) that gives Hermes
semantic recall over a local Postgres instance, plus the Docker infra
to run it. Scope is broader than memory, future Hermes/PG integrations
(metrics dashboards, research archives, cron-result tracking) will land
in this repo too.

## What you get

- **Self-hosted semantic memory**: pgvector + HNSW indexes, Ollama
  embeddings (no API key, no cloud calls)
- **16 tools** exposed to the agent: memory store (with semantic
  dedup) / hybrid search, research store / hybrid search / archive,
  entity graph + fuzzy resolve, unified `knowledge_tell`, metrics
  queries + dashboard + time-series, cron log/history/summary, storage
  stats
- **Hybrid search by default**: vector + full-text fused via RRF;
  beats either alone on short queries
- **Embedding cache**: repeated inputs skip the Ollama roundtrip
- **Auto-start**: if PG is down, plugin brings the container up on
  demand and falls back to builtin memory if Docker isn't around
- **Persistent volume**: data survives `docker rm` and `docker compose down`

## Requirements

- Docker (Desktop on macOS, engine on Linux)
- [Ollama](https://ollama.com) with `nomic-embed-text` pulled
  (`ollama pull nomic-embed-text`)
- Hermes Agent installed

## Install

### 1. Clone

```bash
git clone https://github.com/elhenro/hermes-pg.git
cd hermes-pg
```

### 2. Plug into Hermes

```bash
ln -s "$PWD/hermes-pg-memory" ~/.hermes/plugins/hermes-pg-memory
```

### 3. Bring up Postgres

```bash
cp infra/.env.example infra/.env   # set POSTGRES_PASSWORD if exposing beyond localhost
./infra/up.sh
```

Starts the `hermes-pg` Docker container on port 5432, persistent volume
`pgdata`.

### 4. Configure Hermes

```bash
hermes memory setup    # pick "hermes-pg-memory"
```

Or set `memory.provider: hermes-pg-memory` in `~/.hermes/config.yaml`.

### 5. Verify

```bash
hermes memory status
# → Provider: hermes-pg-memory ... Status: available ✓
```

## Config

All settings have sensible defaults; only override if needed.

| Key               | Env var                  | Default                                            | Description                            |
| ----------------- | ------------------------ | -------------------------------------------------- | -------------------------------------- |
| `dsn`             | `HERMES_PG_DSN`          | `postgresql://hermes:hermes@localhost:5432/hermes` | Postgres connection string             |
| `embedding_model` | `HERMES_PG_EMBED_MODEL`  | `nomic-embed-text`                                 | Ollama model                           |
| `ollama_base_url` | `OLLAMA_BASE_URL`        | `http://localhost:11434`                           | Ollama API                             |
| `embedding_dims`  | `HERMES_PG_EMBED_DIMS`   | `768`                                              | Embedding dim — schema-pinned (see note)|
| `compose_file`    | `HERMES_PG_COMPOSE_FILE` | _auto-resolved from plugin install dir_            | Path used by auto-start                |

Per-key overrides also accepted via `~/.hermes/hermes-pg-memory.json`.

> **Note on `embedding_dims`:** the schema hardcodes `vector(768)`. To use
> a different model dimension you must also edit
> [`infra/init.sql`](infra/init.sql) and `DDL_STATEMENTS` in
> [`hermes-pg-memory/schema.py`](hermes-pg-memory/schema.py) before first
> run. The env var alone won't work.

## Tools

### Memory + knowledge

| Tool                                 | Description                                                                |
| ------------------------------------ | -------------------------------------------------------------------------- |
| `memory_store`                       | Persist a fact (semantic dedup merges near-duplicates within same source)  |
| `memory_search`                      | Hybrid (RRF) / vector / fts search modes                                   |
| `research_store` / `research_search` | Save + hybrid-recall web research findings                                 |
| `research_list`                      | Browse research archive (recent-first, tag filter)                         |
| `entity_store` / `entity_relate`     | Build a knowledge graph (relate auto-resolves typos via trigram)           |
| `entity_resolve`                     | Fuzzy-match an entity name against the store (pg_trgm similarity)          |
| `knowledge_tell`                     | Unified search across memories + research + entities                       |
| `pg_stats`                           | Row counts per table                                                       |

### Metrics dashboards

| Tool                 | Description                                                    |
| -------------------- | -------------------------------------------------------------- |
| `metrics_query`      | Aggregate one metric grouped by model/provider/session         |
| `metrics_summary`    | Rollup last N hours: turns, tokens, cost, p50/p95 latency      |
| `metrics_timeseries` | Hourly/daily buckets for charting                              |

### Cron-result tracking

| Tool            | Description                                          |
| --------------- | ---------------------------------------------------- |
| `cron_log`      | Record a scheduled job's outcome (status, duration)  |
| `cron_history`  | Read past runs, filtered by job/status/window        |
| `cron_summary`  | Per-job rollup: ok/fail counts, avg duration, last   |

## Schema

11 tables: `memories`, `sessions`, `messages`, `research`,
`research_chunks`, `entities`, `entity_relations`, `metrics`,
`cron_results`, `preferences`, `embedding_cache`. Vector columns use
`vector(768)` with HNSW indexes; text columns get GIN FTS indexes;
`entities.name` has a GIN trigram index for fuzzy resolve. See
[`infra/init.sql`](infra/init.sql).

## Run integration tests

```bash
python tests/test_integration.py
```

Requires PG + Ollama running. Tests connection, embedder, memory CRUD,
research, entities, unified search, metrics dashboards, research archive,
hybrid search, semantic dedup, fuzzy entity resolve, embedding cache,
cron tracking, transcript mirror, state.db migration, and the
`on_session_end` hook. All should pass.

## Session-start prelude

`system_prompt_block()` returns more than a tool blurb — at session
start it pulls pinned/high-trust rows from `memories` and formats them
as `# USER PROFILE (from PG)` + `# MEMORY (from PG)` blocks. Rows are
selected by either `source IN ('user_md','memory_md')` or
`trust_score >= HERMES_PG_PRELUDE_MIN_TRUST`.

Migrate existing files into PG once with:

```bash
python infra/migrate_md.py \
    ~/.hermes/memories/MEMORY.md --source memory_md --trust 0.8
python infra/migrate_md.py \
    ~/.hermes/memories/USER.md --source user_md --trust 0.9
```

Tuning:

| Env var                       | Default | Purpose                              |
| ----------------------------- | ------- | ------------------------------------ |
| `HERMES_PG_PRELUDE_LIMIT`     | `50`    | Max rows in prelude                  |
| `HERMES_PG_PRELUDE_MIN_TRUST` | `0.7`   | Min trust for non-tagged rows        |

> **Heads-up — dual injection.** Hermes Agent core still injects
> `MEMORY.md` + `USER.md` from disk at session start regardless of
> `memory.provider`. Until that's gated upstream, expect both the file
> blocks and the PG prelude in your prompt. Workaround: empty those
> files after running `migrate_md.py`.

## Falls back gracefully

If PG is unreachable AND Docker can't bring it up, `is_available()`
returns False and Hermes uses its builtin SQLite memory. Setting
`memory.provider: hermes-pg-memory` in `config.yaml` is safe even on
machines without Docker.

## Why a separate repo?

Per the Hermes Agent contribution guidelines, new memory providers ship
as standalone plugins rather than landing in `hermes-agent/plugins/memory/`.
See ["Memory Providers: Ship as a Standalone Plugin"](https://github.com/NousResearch/hermes-agent/blob/main/CONTRIBUTING.md).

## License

MITNC-1.1 — see [LICENSE](LICENSE).
