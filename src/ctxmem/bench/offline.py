"""Offline (no-LLM) benchmark of the tool surfaces: what does each return, at what token cost?

For every task query, compare:
  naive   - top-k function rows with full code (typical RAG MCP)
  paged   - one search listing + one expand(summary) of the top family (ctxmem)

Measured per task:
  hit@1 / hit@k     - is the true (project, function) the top / among the returned results?
  distinct@k        - distinct functions among k results (dedup effect, P5)
  history coverage  - fraction of the lineage's releases whose code identity is visible in
                      the returned text (what the agent needs for 'which releases changed')
  tokens            - estimated tokens of returned text (chars/4; same estimator for both)
"""
from __future__ import annotations

import statistics as st

from ..baseline import naive_search
from ..memory.pager import Pager, est_tokens
from ..retrieve.search import candidates


def evaluate(conn, embedder, tasks: list[dict], k: int = 8) -> dict:
    rows_out = []
    for t in tasks:
        truth = t["truth"]
        q = t["prompt"].split("```asm\n", 1)[1].rsplit("\n```", 1)[0]
        want = (truth["project"], truth["function"])
        n_versions = len(truth["versions"])

        # naive
        qvec = embedder.embed([q])[0]
        nrows = candidates(conn, qvec, snap=None, include_history=True, pool=max(50, 5 * k), with_text=True)[:k]
        ntext = naive_search(conn, embedder, q, k)
        n_names = [(r.project, r.name) for r in nrows]
        n_cov = {r.version for r in nrows if (r.project, r.name) == want and r.config == truth["config"]}

        # paged
        p = Pager(conn, embedder)
        listing = p.search(q, k=k, scope="history")
        lines = [l for l in listing.split("\n")[1:-1] if l.startswith("c:")]
        p_names = [tuple(l.split()[1].split(":", 1)) for l in lines]
        ptext = listing
        p_cov: set[str] = set()
        if lines:
            hit_line = next((l for l in lines if tuple(l.split()[1].split(":", 1)) == want), lines[0])
            summary = p.expand(hit_line.split()[0], level="summary")
            ptext += "\n" + summary
            for v in truth["versions"]:
                if f"{v}/{truth['config']}" in summary:
                    p_cov.add(v)

        rows_out.append({
            "task": t["id"],
            "naive": {"hit1": n_names[:1] == [want], "hitk": want in n_names, "distinct": len(set(n_names)),
                      "coverage": len(n_cov) / n_versions, "tokens": est_tokens(ntext)},
            "paged": {"hit1": p_names[:1] == [want], "hitk": want in p_names, "distinct": len(set(p_names)),
                      "coverage": len(p_cov) / n_versions, "tokens": est_tokens(ptext)},
        })

    def agg(arm: str) -> dict:
        xs = [r[arm] for r in rows_out]
        return {"hit@1": round(st.mean(x["hit1"] for x in xs), 3), f"hit@{k}": round(st.mean(x["hitk"] for x in xs), 3),
                f"distinct@{k}": round(st.mean(x["distinct"] for x in xs), 2),
                "history_coverage": round(st.mean(x["coverage"] for x in xs), 3),
                "tokens_mean": round(st.mean(x["tokens"] for x in xs)),
                "tokens_p90": round(sorted(x["tokens"] for x in xs)[int(0.9 * (len(xs) - 1))])}

    return {"n_tasks": len(rows_out), "k": k, "naive": agg("naive"), "paged": agg("paged"), "per_task": rows_out}
