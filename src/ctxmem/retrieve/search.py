"""Retrieval with version-aware dedup (problem P5) at a pinned snapshot (problem P4).

Two result shapes are produced from the same candidate pool so they can be compared fairly:

* naive  - classic RAG: top-k *function rows*, each carrying its full code. Many rows
           are the same function in another version/build, so top-k fills with copies.
* dedup  - ctxmem: candidates are grouped first by content hash (exact duplicates), then by
           lineage family (project + function name) across versions/configs. One
           representative per family + a compact "also in" summary.

Handles are content addresses ("c:<hash12>"): stable across sessions, snapshots and
processes, which keeps tool output byte-identical for identical state (prompt-cache
friendly, problem P2).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import psycopg

# which vector column to search: "embedding" (original) or "embedding_masked" (stripped-view index)
EMBED_COLUMN = {"embedding": "embedding", "embedding_masked": "embedding_masked"}[
    os.environ.get("CTXMEM_EMBED_COLUMN", "embedding")]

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
    """ANN over content-addressed chunks, then expand to function rows visible at `snap`.

    include_history=True searches every version ever ingested (historical analysis);
    otherwise only rows current at the pinned snapshot are returned.
    """
    if include_history:
        vis = "TRUE"
    elif snap is None:
        vis = "fv.valid_to IS NULL"          # unpinned: whatever is current right now
    else:
        vis = visible("fv", "%(snap)s")
    with conn.cursor() as cur:
        cur.execute("SET LOCAL hnsw.ef_search = %s" % max(40, pool))
        cur.execute(
            f"""
            WITH ann AS (
                SELECT hash, n_insns, {"text," if with_text else ""} {EMBED_COLUMN} <=> %(q)s AS dist
                FROM chunks ORDER BY {EMBED_COLUMN} <=> %(q)s LIMIT %(pool)s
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
    for r in rows:                       # rows arrive best-first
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


def keyword_rows(conn: psycopg.Connection, query: str, *, snap: int | None, pool: int = 200) -> list[Row]:
    """Lexical channel over code tokens (callee names, mnemonics, symbols)."""
    with conn.cursor() as cur:
        cur.execute(
            f"""
            WITH kw AS (
                SELECT hash, n_insns, ts_rank(tsv, q) AS rank
                FROM chunks, plainto_tsquery('simple', %(q)s) q
                WHERE tsv @@ q ORDER BY rank DESC LIMIT %(pool)s
            )
            SELECT kw.hash, b.project, b.version, b.compiler || '-' || b.opt, fv.name, kw.rank, kw.n_insns
            FROM kw JOIN function_versions fv ON fv.chunk_hash = kw.hash
            JOIN builds b ON b.id = fv.build_ref
            WHERE {visible("fv", "%(snap)s") if snap is not None else "fv.valid_to IS NULL"}
            ORDER BY kw.rank DESC, b.project, b.version, fv.name
            """,
            {"q": query, "pool": pool, "snap": snap},
        )
        return [Row(*r) for r in cur.fetchall()]


def rrf(*ranked: list[Row], k: int = 60) -> list[Row]:
    """Reciprocal rank fusion at chunk level; returns rows ordered by fused score."""
    score: dict[str, float] = {}
    first: dict[str, list[Row]] = {}
    for lst in ranked:
        seen = []
        for r in lst:
            if r.chunk_hash not in seen:
                seen.append(r.chunk_hash)
        for rank, h in enumerate(seen):
            score[h] = score.get(h, 0.0) + 1.0 / (k + rank + 1)
        for r in lst:
            first.setdefault(r.chunk_hash, []).append(r)
    out: list[Row] = []
    for h in sorted(score, key=lambda h: (-score[h], h)):
        seen_rows = set()
        for r in first[h]:
            key = (r.project, r.version, r.config, r.name)
            if key not in seen_rows:
                seen_rows.add(key)
                out.append(Row(r.chunk_hash, r.project, r.version, r.config, r.name, round(score[h], 6), r.n_insns))
    return out
