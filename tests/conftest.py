import uuid

import pytest


@pytest.fixture
def conn():
    """A connection whose search_path points at a throwaway schema (dropped afterwards)."""
    psycopg = pytest.importorskip("psycopg")
    from ctxmem.db import connect, init_schema

    try:
        c = connect(vector=False)
    except psycopg.OperationalError as e:
        pytest.skip(f"postgres not available: {e}")
    schema = f"test_{uuid.uuid4().hex[:10]}"
    with c.cursor() as cur:
        cur.execute(f"CREATE SCHEMA {schema}")
        cur.execute(f"SET search_path TO {schema}, public")
    c.commit()
    init_schema(c, dim=384)
    from pgvector.psycopg import register_vector
    register_vector(c)
    try:
        yield c
    finally:
        c.rollback()
        with c.cursor() as cur:
            cur.execute(f"DROP SCHEMA {schema} CASCADE")
        c.commit()
        c.close()
