-- extensions
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- 1. MEMORIES
CREATE TABLE IF NOT EXISTS memories (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    content     TEXT NOT NULL,
    embedding   vector(768),
    metadata    JSONB DEFAULT '{}',
    trust_score FLOAT DEFAULT 0.5,
    source      TEXT DEFAULT 'turn',
    session_id  TEXT,
    platform    TEXT,
    created_at  TIMESTAMPTZ DEFAULT NOW(),
    accessed_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_memories_embedding ON memories
    USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS idx_memories_metadata ON memories USING GIN (metadata);
CREATE INDEX IF NOT EXISTS idx_memories_source ON memories (source);
CREATE INDEX IF NOT EXISTS idx_memories_created_at ON memories (created_at DESC);

-- 2. SESSIONS
CREATE TABLE IF NOT EXISTS sessions (
    id                  TEXT PRIMARY KEY,
    title               TEXT,
    model               TEXT,
    provider            TEXT,
    platform            TEXT,
    source              TEXT,
    user_id             TEXT,
    system_prompt       TEXT,
    model_config        JSONB,
    parent_session_id   TEXT,
    end_reason          TEXT,
    turn_count          INT DEFAULT 0,
    message_count       INT DEFAULT 0,
    tool_call_count     INT DEFAULT 0,
    api_call_count      INT DEFAULT 0,
    token_in            BIGINT DEFAULT 0,
    token_out           BIGINT DEFAULT 0,
    cache_read_tokens   BIGINT DEFAULT 0,
    cache_write_tokens  BIGINT DEFAULT 0,
    reasoning_tokens    BIGINT DEFAULT 0,
    cost                FLOAT DEFAULT 0.0,
    billing_provider    TEXT,
    billing_base_url    TEXT,
    billing_mode        TEXT,
    estimated_cost_usd  FLOAT,
    actual_cost_usd     FLOAT,
    cost_status         TEXT,
    cost_source         TEXT,
    pricing_version     TEXT,
    handoff_state       TEXT,
    handoff_platform    TEXT,
    handoff_error       TEXT,
    started_at          TIMESTAMPTZ DEFAULT NOW(),
    ended_at            TIMESTAMPTZ,
    tags                TEXT[] DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_sessions_started ON sessions (started_at DESC);
CREATE INDEX IF NOT EXISTS idx_sessions_tags ON sessions USING GIN (tags);
CREATE INDEX IF NOT EXISTS idx_sessions_source ON sessions (source);
CREATE INDEX IF NOT EXISTS idx_sessions_parent ON sessions (parent_session_id);

-- 3. MESSAGES
CREATE TABLE IF NOT EXISTS messages (
    id                      BIGSERIAL PRIMARY KEY,
    session_id              TEXT REFERENCES sessions(id) ON DELETE CASCADE,
    turn_index              INT NOT NULL,
    role                    TEXT NOT NULL,
    content                 TEXT,
    tool_name               TEXT,
    tool_call_id            TEXT,
    tool_calls              JSONB,
    tokens                  INT,
    finish_reason           TEXT,
    reasoning               TEXT,
    reasoning_content       TEXT,
    reasoning_details       JSONB,
    codex_reasoning_items   JSONB,
    codex_message_items     JSONB,
    source_message_id       BIGINT,
    embedding               vector(768),
    created_at              TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_messages_session ON messages (session_id, turn_index);
CREATE INDEX IF NOT EXISTS idx_messages_embedding ON messages
    USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS idx_messages_role ON messages (role);
CREATE INDEX IF NOT EXISTS idx_messages_tool ON messages (tool_name) WHERE tool_name IS NOT NULL;
CREATE UNIQUE INDEX IF NOT EXISTS idx_messages_source ON messages (session_id, source_message_id) WHERE source_message_id IS NOT NULL;

-- 4. RESEARCH
CREATE TABLE IF NOT EXISTS research (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    query       TEXT NOT NULL,
    url         TEXT,
    title       TEXT,
    content     TEXT NOT NULL,
    summary     TEXT,
    embedding   vector(768),
    tags        TEXT[] DEFAULT '{}',
    source      TEXT,
    session_id  TEXT,
    accessed_at TIMESTAMPTZ DEFAULT NOW(),
    created_at  TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_research_embedding ON research
    USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS idx_research_tags ON research USING GIN (tags);
CREATE INDEX IF NOT EXISTS idx_research_created ON research (created_at DESC);

-- 5. RESEARCH CHUNKS
CREATE TABLE IF NOT EXISTS research_chunks (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    research_id     UUID REFERENCES research(id) ON DELETE CASCADE,
    chunk_index     INT NOT NULL,
    content         TEXT NOT NULL,
    embedding       vector(768),
    created_at      TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_research_chunks_embedding ON research_chunks
    USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS idx_research_chunks_parent ON research_chunks (research_id);

-- 6. ENTITIES + RELATIONS
CREATE TABLE IF NOT EXISTS entities (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name        TEXT NOT NULL UNIQUE,
    type        TEXT,
    description TEXT,
    metadata    JSONB DEFAULT '{}',
    embedding   vector(768),
    created_at  TIMESTAMPTZ DEFAULT NOW(),
    updated_at  TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_entities_embedding ON entities
    USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS idx_entities_type ON entities (type);

CREATE TABLE IF NOT EXISTS entity_relations (
    id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    source_id     UUID REFERENCES entities(id) ON DELETE CASCADE,
    target_id     UUID REFERENCES entities(id) ON DELETE CASCADE,
    relation_type TEXT NOT NULL,
    strength      FLOAT DEFAULT 1.0,
    metadata      JSONB DEFAULT '{}',
    created_at    TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_relations_source ON entity_relations (source_id);
CREATE INDEX IF NOT EXISTS idx_relations_target ON entity_relations (target_id);
CREATE UNIQUE INDEX IF NOT EXISTS idx_relations_unique ON entity_relations (source_id, target_id, relation_type);

-- 7. METRICS
CREATE TABLE IF NOT EXISTS metrics (
    id          BIGSERIAL PRIMARY KEY,
    session_id  TEXT REFERENCES sessions(id) ON DELETE CASCADE,
    turn_index  INT,
    model       TEXT,
    provider    TEXT,
    tokens_in   INT DEFAULT 0,
    tokens_out  INT DEFAULT 0,
    cost        FLOAT DEFAULT 0.0,
    latency_ms  INT,
    tool_calls  INT DEFAULT 0,
    created_at  TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_metrics_session ON metrics (session_id);
CREATE INDEX IF NOT EXISTS idx_metrics_created ON metrics (created_at);
CREATE INDEX IF NOT EXISTS idx_metrics_model ON metrics (model);

-- 8. CRON RESULTS
CREATE TABLE IF NOT EXISTS cron_results (
    id          BIGSERIAL PRIMARY KEY,
    job_id      TEXT NOT NULL,
    job_name    TEXT,
    status      TEXT NOT NULL,
    duration_ms INT,
    output_len  INT,
    error       TEXT,
    tokens_used INT,
    created_at  TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_cron_job ON cron_results (job_id, created_at DESC);

-- 9. PREFERENCES
CREATE TABLE IF NOT EXISTS preferences (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    key         TEXT NOT NULL UNIQUE,
    value       JSONB NOT NULL,
    confidence  FLOAT DEFAULT 0.5,
    source      TEXT,
    updated_at  TIMESTAMPTZ DEFAULT NOW(),
    created_at  TIMESTAMPTZ DEFAULT NOW()
);

-- 10. FULL-TEXT SEARCH INDEXES
CREATE INDEX IF NOT EXISTS idx_memories_fts ON memories
    USING GIN (to_tsvector('english', content));
CREATE INDEX IF NOT EXISTS idx_research_fts ON research
    USING GIN (to_tsvector('english', content || ' ' || COALESCE(title, '')));
CREATE INDEX IF NOT EXISTS idx_messages_fts ON messages
    USING GIN (to_tsvector('english', content));

-- 11. TRIGRAM INDEX for fuzzy entity name resolution
CREATE INDEX IF NOT EXISTS idx_entities_name_trgm ON entities
    USING GIN (name gin_trgm_ops);

-- 12. EMBEDDING CACHE — skip Ollama roundtrip on repeat inputs
CREATE TABLE IF NOT EXISTS embedding_cache (
    content_hash TEXT NOT NULL,
    model        TEXT NOT NULL,
    embedding    vector(768) NOT NULL,
    created_at   TIMESTAMPTZ DEFAULT NOW(),
    PRIMARY KEY (content_hash, model)
);
