"""Hermes PG Memory Provider — self-hosted Postgres+pgvector memory.

Connects to a local Postgres instance with pgvector. Embeddings via
Ollama (default: nomic-embed-text, 768 dims). All storage local.

Config precedence (high → low):
  1. Environment variables
  2. $HERMES_HOME/hermes-pg-memory.json
  3. Built-in defaults

Env vars:
  HERMES_PG_DSN              postgresql://hermes:hermes@localhost:5432/hermes
  HERMES_PG_EMBED_MODEL      nomic-embed-text
  OLLAMA_BASE_URL            http://localhost:11434
  HERMES_PG_EMBED_DIMS       768
  HERMES_PG_COMPOSE_FILE     (auto-resolved from plugin install dir)
  HERMES_PG_PRELUDE_LIMIT    50    # max rows in session-start prelude
  HERMES_PG_PRELUDE_MIN_TRUST 0.7  # min trust_score for non-tagged rows

If PG is unreachable on startup, the provider tries to bring up the
Docker container via `compose_file`. If Docker isn't available either,
is_available() returns False and Hermes falls back to builtin memory.

Runtime deps on hermes-agent: `agent.memory_provider`, `tools.registry`,
`hermes_constants`. This plugin only loads inside Hermes Agent.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import time
from typing import Any

import psycopg2
import requests
from agent.memory_provider import MemoryProvider
from tools.registry import tool_error

from .embed import Embedder
from .schema import PgConnection
from .store import MemoryStore

logger = logging.getLogger(__name__)

DEFAULT_DSN = "postgresql://hermes:hermes@localhost:5432/hermes"
DEFAULT_OLLAMA = "http://localhost:11434"
DEFAULT_MODEL = "nomic-embed-text"
DEFAULT_DIMS = 768
# resolved at runtime, see _resolve_compose_file()
DEFAULT_COMPOSE_FILE = ""


def _resolve_compose_file() -> str:
    """Locate infra/docker-compose.yml.

    Search order:
      1. HERMES_PG_COMPOSE_FILE env var
      2. <plugin_dir>/../infra/docker-compose.yml (clone layout)
      3. ~/.hermes/plugins/hermes-pg-memory/../infra/docker-compose.yml (symlink)
    Returns "" if none found, auto-start disabled.
    """
    env = os.environ.get("HERMES_PG_COMPOSE_FILE")
    if env:
        return os.path.expanduser(env)
    candidates = [
        os.path.join(os.path.dirname(__file__), "..", "infra", "docker-compose.yml"),
        os.path.expanduser(
            "~/.hermes/plugins/hermes-pg-memory/../infra/docker-compose.yml"
        ),
    ]
    for c in candidates:
        c_abs = os.path.abspath(c)
        if os.path.exists(c_abs):
            return c_abs
    return ""


def _load_config() -> dict:
    """Env vars take precedence over $HERMES_HOME/hermes-pg-memory.json."""
    from hermes_constants import get_hermes_home

    config: dict[str, Any] = {
        "dsn": DEFAULT_DSN,
        "embedding_model": DEFAULT_MODEL,
        "ollama_base_url": DEFAULT_OLLAMA,
        "embedding_dims": DEFAULT_DIMS,
        "compose_file": _resolve_compose_file(),
    }

    config_path = get_hermes_home() / "hermes-pg-memory.json"
    if config_path.exists():
        try:
            file_cfg = json.loads(config_path.read_text(encoding="utf-8"))
            config.update({k: v for k, v in file_cfg.items() if v not in (None, "")})
        except (OSError, ValueError, AttributeError, TypeError) as e:
            logger.warning("Failed to load %s: %s", config_path, e)

    # env vars override file
    env_map = {
        "HERMES_PG_DSN": "dsn",
        "HERMES_PG_EMBED_MODEL": "embedding_model",
        "OLLAMA_BASE_URL": "ollama_base_url",
        "HERMES_PG_EMBED_DIMS": "embedding_dims",
        "HERMES_PG_COMPOSE_FILE": "compose_file",
    }
    for env_key, cfg_key in env_map.items():
        val = os.environ.get(env_key)
        if val:
            config[cfg_key] = int(val) if cfg_key == "embedding_dims" else val

    return config


# tool schemas

TOOL_MEMORY_STORE = {
    "name": "memory_store",
    "description": (
        "Store a fact, memory, or piece of information for future recall. "
        "Use when the user says something worth remembering, or when you "
        "discover something during research. Stored with vector embedding "
        "for semantic search. Near-duplicates (cosine sim >= dedup_threshold "
        "within same source) are merged into the existing row, returning "
        "its id."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "content": {"type": "string", "description": "The fact or memory to store. Be specific and self-contained."},
            "metadata": {"type": "object", "description": "Optional structured metadata (tags, category, etc.)"},
            "trust_score": {"type": "number", "description": "Confidence in this memory (0.0-1.0). Default 0.5", "default": 0.5},
            "source": {"type": "string", "description": "Source type: 'turn', 'explicit', 'research'", "default": "explicit"},
            "dedup_threshold": {"type": "number", "description": "Cosine-sim threshold to merge with an existing memory (0 disables). Default 0.97", "default": 0.97},
        },
        "required": ["content"],
    },
}

TOOL_MEMORY_SEARCH = {
    "name": "memory_search",
    "description": (
        "Search stored memories. Default 'hybrid' mode fuses vector and "
        "full-text rankings via reciprocal rank fusion — best for short "
        "or typo-prone queries. Use 'vector' for pure semantic, 'fts' "
        "for keyword-only."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "What to search for (natural language)"},
            "limit": {"type": "integer", "description": "Max results (default 5)", "default": 5},
            "source": {"type": "string", "description": "Filter by source: 'turn', 'explicit', 'research'"},
            "mode": {"type": "string", "enum": ["hybrid", "vector", "fts"], "description": "Ranking mode (default hybrid)", "default": "hybrid"},
        },
        "required": ["query"],
    },
}

TOOL_RESEARCH_STORE = {
    "name": "research_store",
    "description": (
        "Save a web research finding to the research database. "
        "Use after a web_search to persist the result with vector "
        "embedding for future retrieval. Include the original query."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "The search query that produced this finding"},
            "content": {"type": "string", "description": "The full content or text of the finding"},
            "url": {"type": "string", "description": "Source URL"},
            "title": {"type": "string", "description": "Page title or source name"},
            "summary": {"type": "string", "description": "Brief summary of the finding"},
            "tags": {"type": "array", "items": {"type": "string"}, "description": "Tags for categorization"},
        },
        "required": ["query", "content"],
    },
}

TOOL_RESEARCH_SEARCH = {
    "name": "research_search",
    "description": (
        "Search past research findings. Default 'hybrid' mode fuses "
        "vector + full-text rankings via reciprocal rank fusion. "
        "Use when you need to recall something you found before."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "What to search for"},
            "limit": {"type": "integer", "description": "Max results (default 5)", "default": 5},
            "mode": {"type": "string", "enum": ["hybrid", "vector", "fts"], "description": "Ranking mode (default hybrid)", "default": "hybrid"},
        },
        "required": ["query"],
    },
}

TOOL_ENTITY_RESOLVE = {
    "name": "entity_resolve",
    "description": (
        "Fuzzy-match an entity name against the entity store using "
        "trigram similarity. Returns the closest existing entity (or "
        "null). Use to resolve typos / shorthand before relating "
        "entities or asking about them."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "Name to resolve"},
            "min_sim": {"type": "number", "description": "Minimum trigram similarity (0-1, default 0.4)", "default": 0.4},
        },
        "required": ["name"],
    },
}

TOOL_ENTITY_STORE = {
    "name": "entity_store",
    "description": (
        "Create or update an entity (person, project, concept, tool). "
        "Use to build a knowledge graph of named things. "
        "Entities are searchable by semantic similarity."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "Entity name (unique identifier)"},
            "type": {"type": "string", "description": "Entity type: person, project, concept, tool, framework, library"},
            "description": {"type": "string", "description": "Description of the entity"},
        },
        "required": ["name"],
    },
}

TOOL_ENTITY_RELATE = {
    "name": "entity_relate",
    "description": "Create a relationship between two existing entities.",
    "parameters": {
        "type": "object",
        "properties": {
            "source": {"type": "string", "description": "Source entity name"},
            "target": {"type": "string", "description": "Target entity name"},
            "relation": {"type": "string", "description": "Relation type: depends_on, built_with, knows, uses, part_of, related_to"},
        },
        "required": ["source", "target", "relation"],
    },
}

TOOL_KNOWLEDGE_TELL = {
    "name": "knowledge_tell",
    "description": (
        "Unified search across memories, research, and entities. "
        "Use when you want to know everything the system remembers "
        "about a topic."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "What to search for"},
            "limit": {"type": "integer", "description": "Results per category (default 3)", "default": 3},
        },
        "required": ["query"],
    },
}

TOOL_METRICS_QUERY = {
    "name": "metrics_query",
    "description": (
        "Query aggregated usage metrics. Use to answer questions "
        "about token usage, cost, model performance over time."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "metric": {
                "type": "string",
                "enum": ["tokens_in", "tokens_out", "cost", "tool_calls", "latency_ms"],
                "description": "Metric to aggregate",
            },
            "group_by": {
                "type": "string",
                "enum": ["model", "provider", "session_id"],
                "description": "How to group results",
            },
            "limit": {"type": "integer", "description": "Max results (default 10)", "default": 10},
        },
        "required": ["metric", "group_by"],
    },
}

TOOL_PG_STATS = {
    "name": "pg_stats",
    "description": "Get storage statistics for all PG-backed tables (counts per table + total).",
    "parameters": {"type": "object", "properties": {}},
}

TOOL_METRICS_SUMMARY = {
    "name": "metrics_summary",
    "description": (
        "Dashboard rollup for the last N hours: turn count, total tokens, "
        "cost, tool-call count, avg/p50/p95 latency, plus a per-model "
        "breakdown. Use for 'how much did I spend / how busy was the agent' "
        "questions."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "hours": {"type": "integer", "description": "Lookback window in hours (default 24)", "default": 24},
        },
    },
}

TOOL_METRICS_TIMESERIES = {
    "name": "metrics_timeseries",
    "description": (
        "Bucketed time-series for charting. Returns rows of {ts, value} "
        "aggregated per hour or per day."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "metric": {
                "type": "string",
                "enum": ["tokens_in", "tokens_out", "cost", "tool_calls", "latency_ms", "turns"],
                "description": "Metric to plot. 'turns' counts rows.",
            },
            "bucket": {
                "type": "string",
                "enum": ["hour", "day"],
                "description": "Bucket granularity (default 'hour')",
                "default": "hour",
            },
            "hours": {"type": "integer", "description": "Lookback window in hours (default 24)", "default": 24},
        },
        "required": ["metric"],
    },
}

TOOL_RESEARCH_LIST = {
    "name": "research_list",
    "description": (
        "Browse the research archive in reverse-chronological order. "
        "Filter by tag or recency. Unlike research_search this returns "
        "recent items rather than semantically similar ones — use for "
        "'what have I researched lately' style questions."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "limit": {"type": "integer", "description": "Max results (default 20)", "default": 20},
            "tag": {"type": "string", "description": "Only items tagged with this value"},
            "since_hours": {"type": "integer", "description": "Only items from the last N hours (0 = no filter)", "default": 0},
        },
    },
}

TOOL_CRON_LOG = {
    "name": "cron_log",
    "description": (
        "Record the outcome of a cron job run. Used by scheduled tasks "
        "to persist a status/duration/error trail."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "job_id": {"type": "string", "description": "Stable cron job identifier"},
            "status": {"type": "string", "description": "'success', 'failed', 'timeout', etc."},
            "job_name": {"type": "string", "description": "Human-readable job name"},
            "duration_ms": {"type": "integer", "description": "Wall-clock duration in ms", "default": 0},
            "output_len": {"type": "integer", "description": "Output size in bytes/chars", "default": 0},
            "error": {"type": "string", "description": "Error message if status != success"},
            "tokens_used": {"type": "integer", "description": "Tokens consumed by the run", "default": 0},
        },
        "required": ["job_id", "status"],
    },
}

TOOL_CRON_HISTORY = {
    "name": "cron_history",
    "description": (
        "Read past cron job runs. Filter by job_id, status, or time window. "
        "Use to debug 'why did this scheduled task fail' or audit recent runs."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "job_id": {"type": "string", "description": "Only runs of this job"},
            "status": {"type": "string", "description": "Filter by status ('success', 'failed', ...)"},
            "since_hours": {"type": "integer", "description": "Only runs from the last N hours (0 = no filter)", "default": 0},
            "limit": {"type": "integer", "description": "Max results (default 20)", "default": 20},
        },
    },
}

TOOL_CRON_SUMMARY = {
    "name": "cron_summary",
    "description": (
        "Per-job rollup over the last N hours: run count, success/fail counts, "
        "avg duration, last-run timestamp. Use as a cron dashboard."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "hours": {"type": "integer", "description": "Lookback window in hours (default 24)", "default": 24},
        },
    },
}


# provider

class HermesPgMemoryProvider(MemoryProvider):
    """Postgres-backed memory with pgvector semantic search."""

    def __init__(self, config: dict | None = None):
        cfg = config or _load_config()
        self._config = cfg
        self._dsn = cfg.get("dsn", DEFAULT_DSN)
        self._embed_model = cfg.get("embedding_model", DEFAULT_MODEL)
        self._ollama_url = cfg.get("ollama_base_url", DEFAULT_OLLAMA)
        self._embed_dims = int(cfg.get("embedding_dims", DEFAULT_DIMS))
        self._compose_file = os.path.expanduser(
            cfg.get("compose_file", DEFAULT_COMPOSE_FILE) or ""
        )

        self._db: PgConnection | None = None
        self._embedder: Embedder | None = None
        self._store: MemoryStore | None = None
        self._current_session_id: str = ""

    @property
    def name(self) -> str:
        return "hermes-pg-memory"

    # availability

    def _try_connect(self, timeout: int = 3) -> bool:
        try:
            conn = psycopg2.connect(self._dsn, connect_timeout=timeout)
            conn.close()
            resp = requests.get(f"{self._ollama_url}/api/tags", timeout=5)
            return resp.status_code == 200
        except (psycopg2.Error, requests.RequestException, OSError):
            return False

    def is_available(self) -> bool:
        """Check PG + Ollama; auto-start Docker container if PG is down."""
        if self._try_connect(3):
            return True

        # auto-start path
        if not self._compose_file or not os.path.exists(self._compose_file):
            logger.debug("compose_file not configured or missing: %s", self._compose_file)
            return False

        try:
            docker_bin = shutil.which("docker") or (
                "/Applications/Docker.app/Contents/Resources/bin/docker"
                if os.path.exists("/Applications/Docker.app/Contents/Resources/bin/docker")
                else None
            )
            if not docker_bin:
                logger.debug("docker binary not found")
                return False

            info = subprocess.run(
                [docker_bin, "info"], capture_output=True, timeout=5, check=False,
            )
            if info.returncode != 0:
                logger.debug("docker daemon not running")
                return False

            logger.info("PG unreachable — attempting Docker auto-start")
            result = subprocess.run(
                [docker_bin, "compose", "-f", self._compose_file, "up", "-d"],
                capture_output=True, timeout=30, check=False,
            )
            if result.returncode != 0:
                logger.debug(
                    "docker compose up failed: %s",
                    result.stderr.decode(errors="replace")[:200],
                )
                return False

            for _ in range(10):
                time.sleep(2)
                if self._try_connect(2):
                    logger.info("PG auto-started via Docker")
                    return True

            logger.debug("PG container started but not accepting connections within 20s")
            return False
        except (OSError, subprocess.SubprocessError) as e:
            logger.debug("Docker auto-start failed: %s", e)
            return False

    # lifecycle

    def initialize(self, session_id: str, **kwargs) -> None:
        self._current_session_id = session_id or ""

        # schema hardcodes vector(768); overriding HERMES_PG_EMBED_DIMS
        # without also updating DDL will produce silent mismatches at
        # insert time. Fail loud.
        if self._embed_dims != DEFAULT_DIMS:
            logger.warning(
                "embedding_dims=%d does not match the schema's vector(%d). "
                "Update infra/init.sql and hermes-pg-memory/schema.py "
                "DDL_STATEMENTS to match, or stay on %d.",
                self._embed_dims, DEFAULT_DIMS, DEFAULT_DIMS,
            )

        self._db = PgConnection(self._dsn)
        self._db.connect()
        self._db.ensure_schema()

        self._embedder = Embedder(
            model=self._embed_model,
            base_url=self._ollama_url,
            dims=self._embed_dims,
            db=self._db,
        )
        self._store = MemoryStore(self._db, self._embedder)

        # ensure session row exists so FK-bound writes don't fail
        if self._current_session_id:
            try:
                platform = kwargs.get("platform", "") or ""
                self._store.upsert_session(
                    session_id=self._current_session_id,
                    platform=platform,
                )
            except psycopg2.Error as e:
                logger.debug("session upsert at init failed: %s", e)

        logger.info("PG memory provider initialized for session %s", session_id)

    # session-start prelude: user profile + memory blocks, sourced from PG.
    # tune with HERMES_PG_PRELUDE_LIMIT and HERMES_PG_PRELUDE_MIN_TRUST.
    PRELUDE_DEFAULT_LIMIT = 50
    PRELUDE_DEFAULT_MIN_TRUST = 0.7
    PRELUDE_SOURCES = ("user_md", "memory_md")

    def system_prompt_block(self) -> str:
        tools_blurb = (
            "You have access to a Postgres-backed memory system with pgvector semantic search. "
            "Use `memory_store` to save important facts, `memory_search` to recall them. "
            "Use `research_store` and `research_search` for web research findings. "
            "Use `entity_store` and `entity_relate` to build a knowledge graph. "
            "Use `knowledge_tell` for unified search across all data. "
            "Use `metrics_query` to check token usage and costs."
        )
        prelude = self._build_prelude()
        return f"{prelude}\n\n{tools_blurb}" if prelude else tools_blurb

    def _build_prelude(self) -> str:
        """Pull pinned/high-trust memories from PG and format as a
        session-start prelude. Falls back to empty string on any error
        so a broken DB never blocks session init."""
        if not self._store:
            return ""
        try:
            limit = int(os.environ.get("HERMES_PG_PRELUDE_LIMIT", self.PRELUDE_DEFAULT_LIMIT))
            min_trust = float(
                os.environ.get("HERMES_PG_PRELUDE_MIN_TRUST", self.PRELUDE_DEFAULT_MIN_TRUST)
            )
        except (TypeError, ValueError):
            limit, min_trust = self.PRELUDE_DEFAULT_LIMIT, self.PRELUDE_DEFAULT_MIN_TRUST

        try:
            rows = self._store.db.fetch_all(
                "SELECT content, source, trust_score FROM memories "
                "WHERE (source = ANY(%s) OR trust_score >= %s) "
                "ORDER BY trust_score DESC, created_at DESC "
                "LIMIT %s",
                (list(self.PRELUDE_SOURCES), min_trust, limit),
            )
        except psycopg2.Error as e:
            logger.debug("prelude fetch failed: %s", e)
            return ""

        if not rows:
            return ""

        user_lines, mem_lines = [], []
        for r in rows:
            line = f"- {r['content']}"
            if r.get("source") == "user_md":
                user_lines.append(line)
            else:
                mem_lines.append(line)

        blocks = []
        if user_lines:
            blocks.append("# USER PROFILE (from PG)\n" + "\n".join(user_lines))
        if mem_lines:
            blocks.append("# MEMORY (from PG)\n" + "\n".join(mem_lines))
        return "\n\n".join(blocks)

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        if not self._store:
            return ""
        try:
            results = self._store.unified_search(query, limit_per_source=3)
            parts = []
            if results.get("memories"):
                parts.append("Relevant memories:")
                for m in results["memories"]:
                    parts.append(f"- {m['content']} (trust: {m.get('trust_score', 0.0):.1f})")
            if results.get("research"):
                parts.append("Relevant research:")
                for r in results["research"]:
                    title = r.get("title") or r.get("query") or ""
                    snippet = (r.get("content") or "")[:200]
                    parts.append(f"- {title}: {snippet}...")
            if results.get("entities"):
                parts.append("Relevant entities:")
                for e in results["entities"]:
                    parts.append(f"- {e['name']} ({e.get('type') or ''})")
            return "\n".join(parts) if parts else ""
        except (psycopg2.Error, TypeError, ValueError, KeyError) as e:
            logger.warning("Prefetch failed: %s", e)
            return ""

    def sync_turn(
        self,
        user_content: str,
        assistant_content: str,
        *,
        session_id: str = "",
    ) -> None:
        if not self._store:
            return
        sid = session_id or self._current_session_id
        if not sid:
            return
        try:
            self._store.upsert_session(session_id=sid)
            # semantic memory (existing behavior — truncated, indexed)
            self._store.store_memory(
                content=user_content,
                source="turn",
                session_id=sid,
                metadata={"role": "user"},
            )
            self._store.store_memory(
                content=assistant_content[:1000],
                source="turn",
                session_id=sid,
                metadata={"role": "assistant"},
            )
            # raw transcript mirror — full content, ordered
            ti = self._store.next_turn_index(sid)
            self._store.store_message(
                session_id=sid, turn_index=ti, role="user",
                content=user_content,
            )
            self._store.store_message(
                session_id=sid, turn_index=ti + 1, role="assistant",
                content=assistant_content,
            )
        except (psycopg2.Error, TypeError, ValueError) as e:
            logger.warning("sync_turn failed: %s", e)

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        return [
            TOOL_MEMORY_STORE,
            TOOL_MEMORY_SEARCH,
            TOOL_RESEARCH_STORE,
            TOOL_RESEARCH_SEARCH,
            TOOL_RESEARCH_LIST,
            TOOL_ENTITY_STORE,
            TOOL_ENTITY_RELATE,
            TOOL_ENTITY_RESOLVE,
            TOOL_KNOWLEDGE_TELL,
            TOOL_METRICS_QUERY,
            TOOL_METRICS_SUMMARY,
            TOOL_METRICS_TIMESERIES,
            TOOL_CRON_LOG,
            TOOL_CRON_HISTORY,
            TOOL_CRON_SUMMARY,
            TOOL_PG_STATS,
        ]

    def handle_tool_call(self, tool_name: str, args: dict[str, Any], **kwargs) -> str:
        if not self._store:
            return tool_error("PG memory provider not initialized")
        try:
            result = self._dispatch(tool_name, args or {})
            return json.dumps(result, default=str)
        except KeyError as e:
            return tool_error(f"Missing required arg: {e}")
        except Exception as e:  # noqa: BLE001
            logger.error("Tool call '%s' failed: %s", tool_name, e)
            return tool_error(f"PG memory error: {e}")

    def _dispatch(self, tool_name: str, args: dict) -> Any:
        store = self._store
        sid = self._current_session_id
        dispatch = {
            "memory_store": lambda: store.store_memory(
                content=args["content"],
                metadata=args.get("metadata"),
                trust_score=args.get("trust_score", 0.5),
                source=args.get("source", "explicit"),
                session_id=sid,
                dedup_threshold=args.get("dedup_threshold", 0.97),
            ),
            "memory_search": lambda: store.search_memories(
                query=args["query"],
                limit=args.get("limit", 5),
                source=args.get("source"),
                mode=args.get("mode", "hybrid"),
            ),
            "research_store": lambda: store.store_research(
                query=args["query"],
                content=args["content"],
                url=args.get("url", ""),
                title=args.get("title", ""),
                summary=args.get("summary", ""),
                tags=args.get("tags"),
                session_id=sid,
            ),
            "research_search": lambda: store.search_research(
                query=args["query"],
                limit=args.get("limit", 5),
                mode=args.get("mode", "hybrid"),
            ),
            "entity_store": lambda: store.upsert_entity(
                name=args["name"],
                type_=args.get("type", ""),
                description=args.get("description", ""),
            ),
            "entity_relate": lambda: store.relate_entities(
                source_name=args["source"],
                target_name=args["target"],
                relation_type=args["relation"],
            ),
            "entity_resolve": lambda: store.resolve_entity(
                name=args["name"],
                min_sim=args.get("min_sim", 0.4),
            ) or {"match": None},
            "knowledge_tell": lambda: store.unified_search(
                query=args["query"],
                limit_per_source=args.get("limit", 3),
            ),
            "metrics_query": lambda: store.query_metrics(
                metric=args["metric"],
                group_by=args["group_by"],
                limit=args.get("limit", 10),
            ),
            "metrics_summary": lambda: store.metrics_summary(
                hours=args.get("hours", 24),
            ),
            "metrics_timeseries": lambda: store.metrics_timeseries(
                metric=args["metric"],
                bucket=args.get("bucket", "hour"),
                hours=args.get("hours", 24),
            ),
            "research_list": lambda: store.list_research(
                limit=args.get("limit", 20),
                tag=args.get("tag", ""),
                since_hours=args.get("since_hours", 0),
            ),
            "cron_log": lambda: store.store_cron_result(
                job_id=args["job_id"],
                status=args["status"],
                job_name=args.get("job_name", ""),
                duration_ms=args.get("duration_ms", 0),
                output_len=args.get("output_len", 0),
                error=args.get("error", ""),
                tokens_used=args.get("tokens_used", 0),
            ) or {"logged": True, "job_id": args["job_id"], "status": args["status"]},
            "cron_history": lambda: store.query_cron_results(
                job_id=args.get("job_id", ""),
                status=args.get("status", ""),
                since_hours=args.get("since_hours", 0),
                limit=args.get("limit", 20),
            ),
            "cron_summary": lambda: store.cron_summary(
                hours=args.get("hours", 24),
            ),
            "pg_stats": lambda: store.get_stats(),
        }
        handler = dispatch.get(tool_name)
        if not handler:
            raise ValueError(f"Unknown tool: {tool_name}")
        return handler()

    def on_session_end(self, messages: list[dict[str, Any]]) -> None:
        if not self._store or not self._current_session_id:
            return
        sid = self._current_session_id
        try:
            turn_count = sum(1 for m in messages if m.get("role") == "user")
            message_count = len(messages)
            tool_call_count = sum(
                len(m.get("tool_calls") or []) for m in messages
            )
            self._store.db.execute(
                """UPDATE sessions SET
                       ended_at = NOW(),
                       turn_count = GREATEST(turn_count, %s),
                       message_count = GREATEST(message_count, %s),
                       tool_call_count = GREATEST(tool_call_count, %s)
                   WHERE id = %s""",
                (turn_count, message_count, tool_call_count, sid),
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("on_session_end stats update failed: %s", e)

        # full transcript dump — fills gaps sync_turn missed (tool calls,
        # tool results, system messages). sync_turn already wrote the
        # user/assistant turns, so match those by (role, content) multiset
        # to avoid duplicating them; explicit turn_index rows still probe
        # (session_id, turn_index, role).
        try:
            existing = self._store.db.fetch_all(
                "SELECT turn_index, role, content FROM messages WHERE session_id = %s",
                (sid,),
            )
            seen = {(int(r["turn_index"]), r["role"]) for r in existing}
            have: dict[tuple[str, str], int] = {}
            for r in existing:
                key = (r["role"], r["content"] or "")
                have[key] = have.get(key, 0) + 1
            next_idx = max((t for t, _ in seen), default=-1) + 1
            for m in messages:
                role = m.get("role") or "unknown"
                raw_content = m.get("content")
                content = "" if raw_content is None else str(raw_content)
                tool_name = m.get("tool_name") or m.get("name") or ""
                ti = m.get("turn_index")
                if ti is not None and (int(ti), role) in seen:
                    continue
                key = (role, content)
                if ti is None:
                    if have.get(key, 0) > 0:
                        have[key] -= 1
                        continue
                    ti = next_idx
                    next_idx += 1
                else:
                    ti = int(ti)
                    next_idx = max(next_idx, ti + 1)
                self._store.store_message(
                    session_id=sid,
                    turn_index=int(ti),
                    role=role,
                    content=content,
                    tool_name=str(tool_name) if tool_name else "",
                    tool_call_id=str(m.get("tool_call_id") or ""),
                    tool_calls=m.get("tool_calls"),
                    finish_reason=str(m.get("finish_reason") or ""),
                    reasoning=str(m.get("reasoning") or ""),
                    reasoning_content=str(m.get("reasoning_content") or ""),
                    reasoning_details=m.get("reasoning_details"),
                    codex_reasoning_items=m.get("codex_reasoning_items"),
                    codex_message_items=m.get("codex_message_items"),
                    tokens=int(m.get("token_count") or m.get("tokens") or 0),
                    embed=False,  # bulk; skip Ollama per-row
                )
                seen.add((int(ti), role))
        except Exception as e:  # noqa: BLE001
            logger.warning("on_session_end transcript dump failed: %s", e)

    def on_memory_write(
        self,
        action: str,
        target: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if not self._store or action != "add":
            return
        try:
            md = dict(metadata or {})
            sid = md.get("session_id") or self._current_session_id
            self._store.store_memory(
                content=content,
                metadata={"target": target, **md},
                source="memory_write",
                session_id=sid or "",
            )
        except Exception as e:  # noqa: BLE001
            logger.debug("on_memory_write mirror failed: %s", e)

    def on_delegation(self, task: str, result: str, **kwargs) -> None:
        if not self._store:
            return
        try:
            result_str = str(result)[:500] if result else ""
            self._store.store_memory(
                content=f"Subagent task: {task[:300]}\nResult: {result_str}",
                source="delegation",
                metadata={"subagent": True},
                session_id=self._current_session_id,
            )
        except Exception as e:  # noqa: BLE001
            logger.debug("on_delegation store failed: %s", e)

    def shutdown(self) -> None:
        if self._db:
            try:
                self._db.close()
            except Exception as e:  # noqa: BLE001
                logger.debug("shutdown close failed: %s", e)

    # config schema (for `hermes memory setup`)

    def get_config_schema(self) -> list[dict[str, Any]]:
        return [
            {
                "key": "dsn",
                "description": "Postgres connection string",
                "default": DEFAULT_DSN,
                "env_var": "HERMES_PG_DSN",
            },
            {
                "key": "embedding_model",
                "description": "Ollama embedding model (must be pulled: `ollama pull <model>`)",
                "default": DEFAULT_MODEL,
                "env_var": "HERMES_PG_EMBED_MODEL",
            },
            {
                "key": "ollama_base_url",
                "description": "Ollama API base URL",
                "default": DEFAULT_OLLAMA,
                "env_var": "OLLAMA_BASE_URL",
            },
            {
                "key": "embedding_dims",
                "description": "Embedding vector dimension (must match model — 768 for nomic-embed-text)",
                "default": DEFAULT_DIMS,
                "env_var": "HERMES_PG_EMBED_DIMS",
            },
            {
                "key": "compose_file",
                "description": "Path to docker-compose.yml for auto-start (empty disables)",
                "default": _resolve_compose_file(),
                "env_var": "HERMES_PG_COMPOSE_FILE",
            },
        ]

    def save_config(self, values: dict[str, Any], hermes_home: str) -> None:
        """Write non-secret config to $HERMES_HOME/hermes-pg-memory.json."""
        from pathlib import Path
        config_path = Path(hermes_home) / "hermes-pg-memory.json"
        config_path.write_text(json.dumps(values, indent=2), encoding="utf-8")


# entry point

def register(ctx) -> None:
    """Register the PG memory provider with Hermes."""
    ctx.register_memory_provider(HermesPgMemoryProvider())
