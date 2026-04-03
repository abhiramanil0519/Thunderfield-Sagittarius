-- Initial ctxmem schema. {dim} is substituted at init time.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS snapshots (
    id          BIGSERIAL PRIMARY KEY,
    kind        TEXT NOT NULL CHECK (kind IN ('ingest', 'annotate')),
    note        TEXT NOT NULL DEFAULT '',
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    hash         TEXT PRIMARY KEY,
    text         TEXT NOT NULL,
    n_insns      INT NOT NULL,
    embedding    vector({dim}),
    embed_model  TEXT,
    first_seen   BIGINT NOT NULL REFERENCES snapshots(id)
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

CREATE TABLE IF NOT EXISTS function_versions (
    id          BIGSERIAL PRIMARY KEY,
    build_ref   INT NOT NULL REFERENCES builds(id),
    name        TEXT NOT NULL,
    addr        BIGINT NOT NULL,
    chunk_hash  TEXT NOT NULL REFERENCES chunks(hash),
    valid_from  BIGINT NOT NULL REFERENCES snapshots(id),
    valid_to    BIGINT REFERENCES snapshots(id),
    UNIQUE (build_ref, addr)
);
