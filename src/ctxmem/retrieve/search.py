"""Retrieval with version-aware dedup (problem P5) at a pinned snapshot (problem P4)."""
from __future__ import annotations

from dataclasses import dataclass, field

import psycopg

from ..db import visible


@dataclass
class Row:
    chunk_hash: str
    project: str
    version: str
    config: str
    name: str
    score: float
    n_insns: int
    text: str = ""


@dataclass
class Family:
    handle: str
    project: str
    name: str
    score: float
    n_insns: int
    versions: list[str] = field(default_factory=list)
    configs: list[str] = field(default_factory=list)
    n_rows: int = 0
    n_variants: int = 0          # distinct code bodies in the family
    chunk_hash: str = ""         # full hash of the representative


def _vkey(v: str) -> tuple:
    return tuple(int(x) if x.isdigit() else x for x in v.split("."))


def candidates(conn: psycopg.Connection, qvec, *, snap: int | None, pool: int = 200,
               include_history: bool = False, exclude_build: str | None = None,
               with_text: bool = False) -> list[Row]:
    """ANN over content-addressed chunks, then expand to function rows visible at `snap`."""
    if include_history:
        vis = "TRUE"
    elif snap is None:
        vis = "fv.valid_to IS NULL"
    else:
        vis = visible("fv", "%(snap)s")
    with conn.cursor() as cur:
        cur.execute("SET LOCAL hnsw.ef_search = %s" % max(40, pool))
        cur.execute(
            f"""
            WITH ann AS (
                SELECT hash, n_insns, {"text," if with_text else ""} embedding <=> %(q)s AS dist
                FROM chunks ORDER BY embedding <=> %(q)s LIMIT %(pool)s
            )
            SELECT ann.hash, b.project, b.version, b.compiler || '-' || b.opt, fv.name,
                   1 - ann.dist, ann.n_insns {", ann.text" if with_text else ""}
            FROM ann
            JOIN function_versions fv ON fv.chunk_hash = ann.hash
            JOIN builds b ON b.id = fv.build_ref
            WHERE ({vis}) AND fv.valid_from <= %(snap_or_max)s
              AND (%(excl)s::text IS NULL OR b.build_id <> %(excl)s)
            ORDER BY ann.dist, b.project, b.version, fv.name
            """,
            {"q": qvec, "pool": pool, "snap": snap, "snap_or_max": snap if snap is not None else 2**62,
             "excl": exclude_build},
        )
        return [Row(*r) for r in cur.fetchall()]


def naive_topk(rows: list[Row], k: int) -> list[Row]:
    return rows[:k]


def dedup_topk(rows: list[Row], k: int) -> list[Family]:
    fams: dict[tuple[str, str], Family] = {}
    variants: dict[tuple[str, str], set[str]] = {}
    for r in rows:
        key = (r.project, r.name)
        f = fams.get(key)
        if f is None:
            if len(fams) >= k:
                continue
            f = fams[key] = Family(handle=f"c:{r.chunk_hash[:12]}", project=r.project, name=r.name,
                                   score=round(r.score, 4), n_insns=r.n_insns, chunk_hash=r.chunk_hash)
            variants[key] = set()
        f.n_rows += 1
        variants[key].add(r.chunk_hash)
        if r.version not in f.versions:
            f.versions.append(r.version)
        if r.config not in f.configs:
            f.configs.append(r.config)
    for key, f in fams.items():
        f.versions.sort(key=_vkey)
        f.configs.sort()
        f.n_variants = len(variants[key])
    return list(fams.values())
