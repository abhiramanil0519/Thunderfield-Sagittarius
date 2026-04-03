"""Database connection + schema helpers."""
from __future__ import annotations

from importlib import resources

import psycopg
from pgvector.psycopg import register_vector

from .config import settings


def connect(url: str | None = None) -> psycopg.Connection:
    conn = psycopg.connect(url or settings.database_url, autocommit=False)
    register_vector(conn)
    return conn


def init_schema(conn: psycopg.Connection, dim: int | None = None) -> None:
    sql = resources.files("ctxmem").joinpath("schema.sql").read_text()
    sql = sql.replace("{dim}", str(dim or settings.embed_dim))
    with conn.cursor() as cur:
        cur.execute(sql)
    conn.commit()


def new_snapshot(cur: psycopg.Cursor, kind: str, note: str = "") -> int:
    cur.execute("INSERT INTO snapshots (kind, note) VALUES (%s, %s) RETURNING id", (kind, note))
    return cur.fetchone()[0]
