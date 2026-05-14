# Hermes PG Memory Provider

Self-hosted Postgres+pgvector memory for Hermes Agent. No API keys, no
cloud — all storage and embedding (via Ollama) stay on your machine.

This README documents the **plugin**. For the full repo (Docker infra,
schema, tests, setup walk-through), see [`../README.md`](../README.md).

## Requirements

- Postgres 16+ with [`pgvector`](https://github.com/pgvector/pgvector)
  (use the `pgvector/pgvector:pg16` Docker image — `infra/up.sh`
  brings it up)
- [Ollama](https://ollama.com) with an embedding model
  (`ollama pull nomic-embed-text`)

## Setup

```bash
hermes memory setup    # select "hermes-pg-memory"
```

Or manually set `memory.provider: hermes-pg-memory` in
`~/.hermes/config.yaml`. All config is optional — defaults assume the
infra in `../infra/` is running.

## Config

Config file: `$HERMES_HOME/hermes-pg-memory.json` (optional, env vars
take precedence).

| Key | Default | Description |
|-----|---------|-------------|
| `dsn` | `postgresql://hermes:hermes@localhost:5432/hermes` | Postgres connection string |
| `embedding_model` | `nomic-embed-text` | Ollama model name |
| `ollama_base_url` | `http://localhost:11434` | Ollama API base URL |
| `embedding_dims` | `768` | Embedding vector dimension (must match model) |
| `compose_file` | _auto-resolved from plugin install dir_ | Path used by auto-start; set to empty string to disable |

Env vars (override config file): `HERMES_PG_DSN`,
`HERMES_PG_EMBED_MODEL`, `OLLAMA_BASE_URL`, `HERMES_PG_EMBED_DIMS`,
`HERMES_PG_COMPOSE_FILE`.

## Tools

| Tool | Description |
|------|-------------|
| `memory_store` | Store a fact with vector embedding |
| `memory_search` | Semantic search over memories |
| `research_store` | Save a web research finding |
| `research_search` | Recall past research findings |
| `entity_store` | Create/update a knowledge-graph entity |
| `entity_relate` | Create a relationship between entities |
| `knowledge_tell` | Unified search across memories + research + entities |
| `metrics_query` | Aggregate token/cost/latency metrics |
| `pg_stats` | Row counts per table |

## Behavior

- **Auto-start**: `is_available()` first checks PG+Ollama, then falls
  back to bringing up the Docker container if a compose file exists.
- **Fallback**: if PG can't be reached and Docker is unavailable,
  returns `False` cleanly — Hermes uses its builtin SQLite memory.
- **Per-turn writes**: `sync_turn()` persists both user and assistant
  messages with embeddings for full conversation recall.
- **Builtin memory mirror**: `on_memory_write()` mirrors `MEMORY.md`
  additions into PG (`source='memory_write'`) so semantic search
  spans both stores.
