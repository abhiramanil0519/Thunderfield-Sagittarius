"""Incremental, snapshot-versioned ingest."""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import psycopg

from ..db import new_snapshot
from .embed import Embedder


def read_builds(jsonl: Path) -> list[tuple[str, list[dict]]]:
    by_build: dict[str, list[dict]] = defaultdict(list)
    for line in jsonl.open():
        r = json.loads(line)
        by_build[r["build_id"]].append(r)
    # BUG: lexicographic version sort puts 1.10.0 before 1.2.11
    return sorted(by_build.items(), key=lambda item: (
        item[1][0]["project"], item[1][0]["version"], item[1][0]["compiler"], item[1][0]["opt"]
    ))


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

        uniq = {r["chunk_hash"]: r for r in recs}
        cur.execute("SELECT hash FROM chunks WHERE hash = ANY(%s)", (list(uniq),))
        known = {h for (h,) in cur.fetchall()}
        new = [uniq[h] for h in uniq if h not in known]

        te = time.perf_counter()
        vecs = embedder.embed([r["text"] for r in new]) if new else []
        embed_s = time.perf_counter() - te
        if new:
            cur.executemany(
                "INSERT INTO chunks (hash, text, n_insns, embedding, embed_model, first_seen) "
                "VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT (hash) DO NOTHING",
                [(r["chunk_hash"], r["text"], r["n_insns"], v, embedder.name, snap) for r, v in zip(new, vecs)],
            )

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
        # BUG: only closes lineages present in this release; removed functions stay current
        cur.execute(
            "UPDATE function_versions SET valid_to = %s WHERE lineage = ANY(%s) AND valid_to IS NULL",
            (snap, list(lin.values())),
        )
        cur.executemany(
            "INSERT INTO function_versions (build_ref, lineage, name, addr, chunk_hash, callees, consts, valid_from) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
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


def ingest_all(conn: psycopg.Connection, embedder: Embedder, jsonl: Path) -> Iterable[dict]:
    for bid, recs in read_builds(jsonl):
        yield ingest_build(conn, embedder, bid, recs)
