"""ctxmem command line."""
from __future__ import annotations

import argparse
import sys


def cmd_init_db(a) -> None:
    from .db import connect, init_schema
    with connect(vector=False) as conn:
        init_schema(conn, reset=a.reset)
    print("schema ready" + (" (reset)" if a.reset else ""))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ctxmem")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init-db")
    p.add_argument("--reset", action="store_true")
    p.set_defaults(fn=cmd_init_db)
    a = ap.parse_args(argv)
    a.fn(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
