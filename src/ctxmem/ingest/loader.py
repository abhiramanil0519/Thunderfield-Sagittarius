"""Incremental, snapshot-versioned ingest (problem P4: stale index on changing data).

Builds are replayed in release order, as a live feed would deliver them. Each build
becomes one snapshot. Only chunks never seen before are embedded; everything else
is a pointer to an existing content-addressed chunk.

Within a lineage (project, config, function name), a new version's row closes the
previous row (`valid_to = new snapshot`), so "the current state of the index" and
"the index as of snapshot S" are both a cheap predicate (see db.visible).
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Iterator

import psycopg

from ..db import new_snapshot
from .embed import Embedder


def _vkey(v: str) -> tuple:
    return tuple(int(x) if x.isdigit() else x for x in v.replace("-", ".").split("."))


def read_builds(jsonl: Path) -> list[tuple[str, list[dict]]]:
    """Group records by build, ordered by (release, project, config) to simulate a feed."""
    by_build: dict[str, list[dict]] = defaultdict(list)
    for line in jsonl.open():
        r = json.loads(line)
        by_build[r["build_id"]].append(r)
    def order(item):
        recs = item[1]
        r0 = recs[0]
        return (r0["project"], _vkey(r0["version"]), r0["compiler"], r0["opt"])
    return sorted(by_build.items(), key=order)


def interleave_by_release(builds: list[tuple[str, list[dict]]]) -> Iterator[tuple[str, list[dict]]]:
    """Round-robin across projects so the feed mixes libraries like real-world updates do."""
    per_proj: dict[str, list] = defaultdict(list)
    for b in builds:
        per_proj[b[1][0]["project"]].append(b)
    queues = [list(v) for _, v in sorted(per_proj.items())]
    while any(queues):
        for q in queues:
            if q:
                yield q.pop(0)


def ingest_build(conn: psycopg.Connection, embedder: Embedder, build_id: str, recs: list[dict]) -> dict:
    t0 = time.perf_counter()
    r0 = recs[0]
    config = f'{r0["compiler"]}-{r0["opt"]}'
    with conn.cursor() as cur:
        cur.execute("SELECT 1 FROM builds WHERE build_id = %s", (build_id,))
        if cur.fetchone():
            return {"build_id": build_id, "skipped": True}
        snap = new_snapshot(cur, "ingest", build_id)
        cur.execute(
            "INSERT INTO builds (build_id, project, version, compiler, opt, snapshot) "
            "VALUES (%s,%s,%s,%s,%s,%s) RETURNING id",
            (build_id, r0["project"], r0["version"], r0["compiler"], r0["opt"], snap),
        )
        build_ref = cur.fetchone()[0]

        # 1. content-addressed chunk insert; learn which hashes are new
        uniq = {r["chunk_hash"]: r for r in recs}
        cur.execute("SELECT hash FROM chunks WHERE hash = ANY(%s)", (list(uniq),))
        known = {h for (h,) in cur.fetchall()}
        new = [uniq[h] for h in uniq if h not in known]

        # 2. embed ONLY the new chunks
        te = time.perf_counter()
        vecs = embedder.embed([r["text"] for r in new]) if new else []
        embed_s = time.perf_counter() - te
        if new:
            cur.executemany(
                "INSERT INTO chunks (hash, text, n_insns, embedding, embed_model, first_seen) "
                "VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT (hash) DO NOTHING",
                [(r["chunk_hash"], r["text"], r["n_insns"], v, embedder.name, snap) for r, v in zip(new, vecs)],
            )

        # 3. lineages + versioned rows; close the previous version of each lineage
        names = sorted({r["name"] for r in recs})
        cur.executemany(
            "INSERT INTO lineages (project, config, name) VALUES (%s,%s,%s) ON CONFLICT DO NOTHING",
            [(r0["project"], config, n) for n in names],
        )
        cur.execute(
            "SELECT name, id FROM lineages WHERE project=%s AND config=%s AND name = ANY(%s)",
            (r0["project"], config, names),
        )
        lin = dict(cur.fetchall())
        # A new release supersedes the whole previous release of this project/config: changed and
        # unchanged functions get a fresh row, and functions removed upstream stop being "current".
        cur.execute(
            """UPDATE function_versions fv SET valid_to = %s
               FROM lineages l
               WHERE fv.lineage = l.id AND fv.valid_to IS NULL
                 AND l.project = %s AND l.config = %s""",
            (snap, r0["project"], config),
        )
        cur.executemany(
            "INSERT INTO function_versions (build_ref, lineage, name, addr, chunk_hash, callees, consts, valid_from) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING",
            [(build_ref, lin[r["name"]], r["name"], r["addr"], r["chunk_hash"], r["callees"], r["consts"], snap)
             for r in recs],
        )
        total_s = time.perf_counter() - t0
        cur.execute(
            "INSERT INTO ingest_log VALUES (%s,%s,%s,%s,%s,%s,%s)",
            (snap, build_id, len(recs), len(new), len(recs) - len(new), embed_s, total_s),
        )
    conn.commit()
    return {"build_id": build_id, "snapshot": snap, "functions": len(recs), "new_chunks": len(new),
            "reused": len(recs) - len(new), "embed_s": round(embed_s, 2), "total_s": round(total_s, 2)}


def ingest_all(conn: psycopg.Connection, embedder: Embedder, jsonl: Path,
               limit_builds: int | None = None) -> Iterable[dict]:
    builds = list(interleave_by_release(read_builds(jsonl)))
    for i, (bid, recs) in enumerate(builds):
        if limit_builds is not None and i >= limit_builds:
            break
        yield ingest_build(conn, embedder, bid, recs)
