"""Naive baselines: what a typical RAG MCP does today. Used only for A/B comparison."""
from __future__ import annotations

from .retrieve.search import candidates


def naive_search(conn, embedder, query: str, k: int = 8, max_lines: int = 200) -> str:
    qvec = embedder.embed([query])[0]
    rows = candidates(conn, qvec, snap=None, include_history=True, pool=max(50, 5 * k), with_text=True)[:k]
    out = []
    for i, r in enumerate(rows, 1):
        body = r.text.split("\n")
        code = "\n".join(body[:max_lines]) + (f"\n... ({len(body) - max_lines} more)" if len(body) > max_lines else "")
        out.append(f"## result {i}: {r.project} {r.version} {r.config} {r.name} (score {r.score:.3f})\n{code}")
    return "\n\n".join(out) if out else "(no results)"
