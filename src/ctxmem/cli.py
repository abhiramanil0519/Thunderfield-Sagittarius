"""ctxmem command line."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import settings


def _embedder(fake: bool):
    from .ingest.embed import FakeEmbedder, LocalEmbedder
    return FakeEmbedder(settings.embed_dim) if fake else LocalEmbedder()


def cmd_init_db(a) -> None:
    from .db import connect, init_schema
    with connect(vector=False) as conn:
        init_schema(conn, reset=a.reset)
    print("schema ready" + (" (reset)" if a.reset else ""))


def cmd_ingest(a) -> None:
    from .db import connect
    from .ingest.loader import ingest_all
    emb = _embedder(a.fake)
    with connect() as conn:
        for row in ingest_all(conn, emb, Path(a.jsonl), limit_builds=a.limit):
            print(json.dumps(row), flush=True)


def cmd_stats(a) -> None:
    from .db import connect
    with connect() as conn, conn.cursor() as cur:
        cur.execute("""SELECT count(*), sum(n_functions), sum(n_new_chunks), sum(n_reused),
                              sum(embed_seconds), sum(total_seconds) FROM ingest_log""")
        n, funcs, new, reused, emb_s, tot_s = cur.fetchone()
        if not n:
            print("nothing ingested"); return
        per_chunk = emb_s / new if new else 0.0
        print(f"snapshots: {n}  function rows: {funcs}  embedded chunks: {new}  reused: {reused}")
        print(f"incremental embed time: {emb_s:.1f}s  (total ingest {tot_s:.1f}s)")
        print(f"naive full re-embed of every function, at measured {per_chunk * 1000:.1f} ms/chunk: "
              f"{funcs * per_chunk:.1f}s  -> {funcs / max(new, 1):.2f}x more embedding work")


def cmd_tasks(a) -> None:
    from .bench.tasks import generate, save
    from .db import connect
    with connect() as conn:
        tasks = generate(conn, n=a.n, seed=a.seed)
    save(tasks, a.out)
    print(f"wrote {len(tasks)} tasks to {a.out}")


def cmd_offline(a) -> None:
    from .bench.offline import evaluate
    from .bench.tasks import load
    from .db import connect
    emb = _embedder(a.fake)
    with connect() as conn:
        conn.autocommit = True
        res = evaluate(conn, emb, load(a.tasks), k=a.k)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ctxmem")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("init-db"); p.add_argument("--reset", action="store_true"); p.set_defaults(fn=cmd_init_db)
    p = sub.add_parser("ingest")
    p.add_argument("jsonl", nargs="?", default=str(settings.home / "functions.jsonl"))
    p.add_argument("--fake", action="store_true", help="hashing embedder (no model download)")
    p.add_argument("--limit", type=int, help="ingest only the first N builds of the feed")
    p.set_defaults(fn=cmd_ingest)
    p = sub.add_parser("stats"); p.set_defaults(fn=cmd_stats)

    home = settings.home
    p = sub.add_parser("tasks", help="generate benchmark tasks with ground truth")
    p.add_argument("--n", type=int, default=40); p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", default=str(home / "tasks.jsonl")); p.set_defaults(fn=cmd_tasks)

    p = sub.add_parser("offline", help="no-LLM benchmark of tool surfaces (free)")
    p.add_argument("--tasks", default=str(home / "tasks.jsonl")); p.add_argument("--k", type=int, default=8)
    p.add_argument("--fake", action="store_true"); p.add_argument("--out", default=str(home / "offline.json"))
    p.set_defaults(fn=cmd_offline)

    a = ap.parse_args(argv)
    a.fn(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
