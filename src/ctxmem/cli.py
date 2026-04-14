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

    a = ap.parse_args(argv)
    a.fn(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
