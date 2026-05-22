"""Benchmark tasks with ground truth taken from the index itself.

Task: "Here is the assembly of a function from a stripped build (compiler config given).
Identify the library + function, and list the releases in which its code changed."

Internal call targets and data symbols are masked to mimic a stripped binary; calls to
external/libc functions keep their names (as PLT imports would). Ground truth = the
releases where the lineage's content hash differs from the previous release.
"""
from __future__ import annotations

import json
import random
import re

import psycopg

RIP_SYM = re.compile(r"\[rip\+[^\]]+\]")
CALL = re.compile(r"^(call|jmp)\s+(\S+)$")


def _vkey(v: str) -> tuple:
    return tuple(int(x) if x.isdigit() else x for x in v.split("."))


def mask(text: str, internal: set[str]) -> str:
    out = []
    for line in text.split("\n"):
        line = RIP_SYM.sub("[rip+DATA]", line)
        m = CALL.match(line)
        if m and m.group(2) in internal:
            line = f"{m.group(1)} FUNC"
        out.append(line)
    return "\n".join(out)


def generate(conn: psycopg.Connection, n: int = 20, seed: int = 7, min_insns: int = 40,
             max_insns: int = 250, max_query_lines: int = 120) -> list[dict]:
    rnd = random.Random(seed)
    with conn.cursor() as cur:
        cur.execute(
            """SELECT l.id, l.project, l.config, l.name,
                      array_agg(b.version ORDER BY b.snapshot), array_agg(fv.chunk_hash ORDER BY b.snapshot),
                      max(c.n_insns)
               FROM lineages l JOIN function_versions fv ON fv.lineage = l.id
               JOIN builds b ON b.id = fv.build_ref JOIN chunks c ON c.hash = fv.chunk_hash
               GROUP BY l.id HAVING count(*) >= 3 AND count(DISTINCT fv.chunk_hash) >= 2
                  AND max(c.n_insns) BETWEEN %s AND %s""",
            (min_insns, max_insns),
        )
        lineages = cur.fetchall()
        cur.execute("SELECT DISTINCT b.project, fv.name FROM function_versions fv JOIN builds b ON b.id = fv.build_ref")
        internal_by_proj: dict[str, set[str]] = {}
        for proj, name in cur.fetchall():
            internal_by_proj.setdefault(proj, set()).add(name)

    # stratify across projects so no single library dominates
    by_proj: dict[str, list] = {}
    for row in lineages:
        by_proj.setdefault(row[1], []).append(row)
    for rows in by_proj.values():
        rnd.shuffle(rows)
    picked, projs = [], sorted(by_proj)
    while len(picked) < n and any(by_proj.values()):
        for p in projs:
            if by_proj[p] and len(picked) < n:
                picked.append(by_proj[p].pop())

    tasks = []
    with conn.cursor() as cur:
        for lid, proj, cfg, name, versions, hashes, _ in picked:
            order = sorted(range(len(versions)), key=lambda i: _vkey(versions[i]))
            versions = [versions[i] for i in order]
            hashes = [hashes[i] for i in order]
            changed = [versions[i] for i in range(1, len(versions)) if hashes[i] != hashes[i - 1]]
            qi = rnd.randrange(len(versions))
            cur.execute("SELECT text FROM chunks WHERE hash = %s", (hashes[qi],))
            code = mask(cur.fetchone()[0], internal_by_proj[proj]).split("\n")
            if len(code) > max_query_lines:
                code = code[:max_query_lines] + ["..."]
            cc, opt = cfg.split("-")
            prompt = (
                f"The following function comes from a stripped shared library built with {cc} -{opt}. "
                "Internal call targets and data symbols are masked (FUNC, DATA).\n\n"
                "1. Identify which library and which function this is.\n"
                f"2. Across all releases of that library in the index, built with {cc} -{opt}, list every "
                "release in which this function's code changed compared with the previous release.\n\n"
                "```asm\n" + "\n".join(code) + "\n```"
            )
            tasks.append({
                "id": f"{proj}:{name}:{cfg}", "prompt": prompt,
                "truth": {"project": proj, "function": name, "config": cfg,
                          "versions": versions, "changed_in": changed, "query_version": versions[qi]},
            })
    return tasks


def grade(task: dict, answer: dict | None) -> dict:
    t = task["truth"]
    if not answer:
        return {"identified": False, "changed_exact": False, "changed_f1": 0.0}
    ident = (answer.get("project", "").strip().lower() == t["project"].lower()
             and answer.get("function", "").strip() == t["function"])
    got = {v.strip().lstrip("v") for v in answer.get("changed_in", [])}
    want = set(t["changed_in"])
    tp = len(got & want)
    prec = tp / len(got) if got else (1.0 if not want else 0.0)
    rec = tp / len(want) if want else (1.0 if not got else 0.0)
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"identified": ident, "changed_exact": ident and got == want, "changed_f1": round(f1, 3)}


def save(tasks: list[dict], path: str) -> None:
    with open(path, "w") as fh:
        for t in tasks:
            fh.write(json.dumps(t, sort_keys=True) + "\n")


def load(path: str) -> list[dict]:
    return [json.loads(l) for l in open(path)]
