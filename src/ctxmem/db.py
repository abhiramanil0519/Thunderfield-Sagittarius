"""Database connection + schema helpers."""
from __future__ import annotations

from importlib import resources

import psycopg
from pgvector.psycopg import register_vector

from .config import settings


def connect(url: str | None = None, *, vector: bool = True) -> psycopg.Connection:
    conn = psycopg.connect(url or settings.database_url, autocommit=False)
    if vector:
        register_vector(conn)
    return conn


def init_schema(conn: psycopg.Connection, dim: int | None = None, *, reset: bool = False) -> None:
    sql = resources.files("ctxmem").joinpath("schema.sql").read_text()
    sql = sql.replace("{dim}", str(dim or settings.embed_dim))
    with conn.cursor() as cur:
        if reset:
            cur.execute(
                "DROP TABLE IF EXISTS ingest_log, annotations, function_versions, lineages, "
                "builds, chunks, snapshots CASCADE"
            )
        cur.execute(sql)
    conn.commit()


def new_snapshot(cur: psycopg.Cursor, kind: str, note: str = "") -> int:
    cur.execute("INSERT INTO snapshots (kind, note) VALUES (%s, %s) RETURNING id", (kind, note))
    return cur.fetchone()[0]


def visible(alias: str = "fv", param: str = "%(snap)s") -> str:
    """SQL predicate: row visible at a pinned snapshot (MVCC read)."""
    return f"({alias}.valid_from <= {param} AND ({alias}.valid_to IS NULL OR {alias}.valid_to > {param}))"
