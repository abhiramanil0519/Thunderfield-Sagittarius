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
    print(json.dumps({k: v for k, v in res.items() if k != "per_task"}, indent=1))


def cmd_run(a) -> None:
    import anthropic

    from .bench.tasks import grade, load
    from .db import connect
    from .harness.agent import ARMS, run_task
    from .memory.pager import Pager
    import os
    key_file = settings.home / "anthropic.key"          # outside OneDrive / the repo; chmod 600
    if not os.environ.get("ANTHROPIC_API_KEY") and key_file.exists():
        os.environ["ANTHROPIC_API_KEY"] = key_file.read_text().strip()
    client = anthropic.Anthropic()
    emb = _embedder(False)
    tasks = load(a.tasks)[: a.n]
    spent = 0.0
    out = open(a.out, "a")
    with connect() as conn:
        conn.autocommit = True
        for t in tasks:
            for arm_name in a.arms.split(","):
                if spent >= a.max_usd:
                    print(f"budget reached (${spent:.2f} >= ${a.max_usd:.2f}); stopping"); out.close(); return
                pager = Pager(conn, emb)
                res = run_task(client, t, ARMS[arm_name], pager, effort=a.effort,
                               log=(lambda s: print(s, file=sys.stderr)) if a.verbose else None)
                spent += res.cost()
                row = {**res.summary(), **grade(t, res.answer), "answer": res.answer}
                out.write(json.dumps(row) + "\n"); out.flush()
                print(json.dumps({k: row[k] for k in ("task", "arm", "identified", "changed_f1", "turns",
                                                      "peak_context", "cache_read_ratio", "cost_usd")}), flush=True)
    out.close()
    print(f"total spent: ${spent:.2f}")


PREFERRED_NIM = ["qwen/qwen3-coder-480b-a35b-instruct", "moonshotai/kimi-k2-instruct",
                 "openai/gpt-oss-120b", "meta/llama-3.3-70b-instruct"]


def cmd_nim_models(a) -> None:
    """List models on the endpoint and probe whether each preferred one does tool calling."""
    from .harness.nim import nim_client
    client = nim_client()
    ids = sorted(m.id for m in client.models.list().data)
    print(f"{len(ids)} models available")
    probe_tool = [{"type": "function", "function": {"name": "ping", "description": "Reply via this tool.",
                   "parameters": {"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]}}}]
    for m in (a.models.split(",") if a.models else [m for m in PREFERRED_NIM if m in ids]):
        try:
            r = client.chat.completions.create(model=m, max_tokens=64, temperature=0, tools=probe_tool,
                                               messages=[{"role": "user", "content": "Call ping with x='ok'."}])
            ok = bool(r.choices[0].message.tool_calls)
            print(f"  {m}: tool_calls={'yes' if ok else 'NO'}")
        except Exception as e:
            print(f"  {m}: error {type(e).__name__}: {str(e)[:120]}")


def cmd_run_nim(a) -> None:
    from .bench.tasks import grade, load
    from .db import connect
    from .harness.nim import NIM_ARMS, nim_client, run_task_nim
    from .memory.pager import Pager
    client = nim_client()
    emb = _embedder(False)
    tasks = load(a.tasks)[a.offset: a.offset + a.n]
    with connect() as conn, open(a.out, "a") as out:
        conn.autocommit = True
        for t in tasks:
            for arm_name in a.arms.split(","):
                res = run_task_nim(client, a.model, t, NIM_ARMS[arm_name], Pager(conn, emb),
                                   log=(lambda s: print(s, file=sys.stderr)) if a.verbose else None)
                row = {**res.summary(), **grade(t, res.answer), "answer": res.answer}
                out.write(json.dumps(row) + "\n"); out.flush()
                print(json.dumps({k: row[k] for k in ("task", "arm", "stop", "identified", "changed_f1", "turns",
                                                      "peak_prompt_tokens", "prompt_tokens", "prefix_reuse",
                                                      "evictions")}), flush=True)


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

    p = sub.add_parser("run", help="LLM benchmark via the Claude API (costs money)")
    p.add_argument("--tasks", default=str(home / "tasks.jsonl")); p.add_argument("--n", type=int, default=5)
    p.add_argument("--arms", default="naive,paged,naive+clear,paged+clear")
    p.add_argument("--max-usd", type=float, required=True, help="hard spend cap for this run")
    p.add_argument("--effort", default="medium"); p.add_argument("--verbose", action="store_true")
    p.add_argument("--out", default=str(home / "runs.jsonl")); p.set_defaults(fn=cmd_run)

    p = sub.add_parser("nim-models", help="list NVIDIA NIM models and probe tool calling")
    p.add_argument("--models", help="comma-separated ids to probe (default: preferred list)")
    p.set_defaults(fn=cmd_nim_models)

    p = sub.add_parser("run-nim", help="LLM benchmark on NVIDIA NIM (free tier, rate-limited)")
    p.add_argument("--model", required=True)
    p.add_argument("--tasks", default=str(home / "tasks.jsonl"))
    p.add_argument("--n", type=int, default=10); p.add_argument("--offset", type=int, default=0)
    p.add_argument("--arms", default="naive,paged,naive+evict,paged+evict")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--out", default=str(home / "runs_nim.jsonl")); p.set_defaults(fn=cmd_run_nim)

    a = ap.parse_args(argv)
    a.fn(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
