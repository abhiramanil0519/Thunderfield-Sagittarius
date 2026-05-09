-- ctxmem schema. {dim} is substituted with the embedding dimension at init time.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS snapshots (
    id          BIGSERIAL PRIMARY KEY,
    kind        TEXT NOT NULL CHECK (kind IN ('ingest', 'annotate', 'retract')),
    note        TEXT NOT NULL DEFAULT '',
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    hash         TEXT PRIMARY KEY,
    text         TEXT NOT NULL,
    n_insns      INT NOT NULL,
    embedding    vector({dim}),
    embed_model  TEXT,
    first_seen   BIGINT NOT NULL REFERENCES snapshots(id),
    tsv          tsvector GENERATED ALWAYS AS (to_tsvector('simple', text)) STORED
);

CREATE TABLE IF NOT EXISTS builds (
    id        SERIAL PRIMARY KEY,
    build_id  TEXT UNIQUE NOT NULL,
    project   TEXT NOT NULL,
    version   TEXT NOT NULL,
    compiler  TEXT NOT NULL,
    opt       TEXT NOT NULL,
    snapshot  BIGINT NOT NULL REFERENCES snapshots(id)
);

CREATE TABLE IF NOT EXISTS lineages (
    id       SERIAL PRIMARY KEY,
    project  TEXT NOT NULL,
    config   TEXT NOT NULL,
    name     TEXT NOT NULL,
    UNIQUE (project, config, name)
);

CREATE TABLE IF NOT EXISTS function_versions (
    id          BIGSERIAL PRIMARY KEY,
    build_ref   INT NOT NULL REFERENCES builds(id),
    lineage     INT NOT NULL REFERENCES lineages(id),
    name        TEXT NOT NULL,
    addr        BIGINT NOT NULL,
    chunk_hash  TEXT NOT NULL REFERENCES chunks(hash),
    callees     TEXT[] NOT NULL DEFAULT '{}',
    consts      BIGINT[] NOT NULL DEFAULT '{}',
    valid_from  BIGINT NOT NULL REFERENCES snapshots(id),
    valid_to    BIGINT REFERENCES snapshots(id),
    UNIQUE (build_ref, addr)
);

CREATE TABLE IF NOT EXISTS annotations (
    id          BIGSERIAL PRIMARY KEY,
    chunk_hash  TEXT NOT NULL REFERENCES chunks(hash),
    author      TEXT NOT NULL,
    body        TEXT NOT NULL,
    valid_from  BIGINT NOT NULL REFERENCES snapshots(id),
    valid_to    BIGINT REFERENCES snapshots(id)
);

CREATE TABLE IF NOT EXISTS ingest_log (
    snapshot        BIGINT PRIMARY KEY REFERENCES snapshots(id),
    build_id        TEXT NOT NULL,
    n_functions     INT NOT NULL,
    n_new_chunks    INT NOT NULL,
    n_reused        INT NOT NULL,
    embed_seconds   DOUBLE PRECISION NOT NULL,
    total_seconds   DOUBLE PRECISION NOT NULL
);

CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS fv_chunk ON function_versions (chunk_hash);
CREATE INDEX IF NOT EXISTS fv_lineage ON function_versions (lineage);
CREATE INDEX IF NOT EXISTS fv_validity ON function_versions (valid_from, valid_to);
CREATE INDEX IF NOT EXISTS fv_callees_gin ON function_versions USING gin (callees);
