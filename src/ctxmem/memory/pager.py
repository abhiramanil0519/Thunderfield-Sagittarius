"""Handle-based paging of retrieval results into an agent's context (problem P1).

The agent's context window is treated like VRAM: scarce, expensive, and shared by
everything the agent reads. Instead of dumping full chunks, every tool returns
*handles* plus one-line summaries; detail is paged in on demand at increasing levels:

    listing  (search result line, ~25 tokens)
    summary  (versions / variants / callees / constants, ~100 tokens)
    code     (first N normalized instructions)
    full     (everything, capped)

The pager keeps a server-side working set of what has been paged in, at which level,
at what (estimated) token cost and when it was last touched. It tells the harness which
pages are cold and safe to evict, and which pages went stale because the index changed
after the session pinned its snapshot (cache coherence, problem P4).

All output is deterministic: same state -> byte-identical text (prompt-cache friendly, P2).
"""
from __future__ import annotations

import difflib
from dataclasses import dataclass, field

import psycopg

from ..db import visible
from ..retrieve.search import Family, candidates, dedup_topk, keyword_rows, rrf

LEVELS = ("listing", "summary", "code", "full")
FULL_CAP_LINES = 400


def est_tokens(text: str) -> int:
    """Cheap live estimate (~4 chars/token). Benchmarks use API-reported usage instead."""
    return max(1, len(text) // 4)


@dataclass
class Page:
    handle: str
    chash: str
    project: str
    name: str
    level: str
    tokens: int
    last_touch: int
    touches: int = 1
    pinned: bool = False
    released: bool = False


@dataclass
class Pager:
    conn: psycopg.Connection
    embedder: object
    snapshot: int | None = None         # pinned snapshot; None -> pin to latest on first use
    idle_calls: int = 4                 # pages untouched this many calls become evictable
    pages: dict[str, Page] = field(default_factory=dict)
    clock: int = 0
    stats: dict[str, int] = field(default_factory=lambda: {"calls": 0, "tokens_out": 0})

    # ------------------------------------------------------------------ helpers
    def _tick(self) -> None:
        self.clock += 1
        self.stats["calls"] += 1
        if self.snapshot is None:
            self.snapshot = self.latest_snapshot()

    def _emit(self, text: str) -> str:
        self.stats["tokens_out"] += est_tokens(text)
        return text

    def latest_snapshot(self) -> int:
        with self.conn.cursor() as cur:
            cur.execute("SELECT coalesce(max(id), 0) FROM snapshots")
            return cur.fetchone()[0]

    def _resolve(self, handle: str) -> str:
        prefix = handle.removeprefix("c:")
        with self.conn.cursor() as cur:
            cur.execute("SELECT hash FROM chunks WHERE hash LIKE %s LIMIT 2", (prefix + "%",))
            rows = cur.fetchall()
        if len(rows) != 1:
            raise ValueError(f"unknown or ambiguous handle {handle!r}")
        return rows[0][0]

    def _touch(self, handle: str, chash: str, project: str, name: str, level: str, text: str) -> None:
        p = self.pages.get(handle)
        if p is None:
            self.pages[handle] = Page(handle, chash, project, name, level, est_tokens(text), self.clock)
            return
        if LEVELS.index(level) >= LEVELS.index(p.level):
            p.level, p.tokens = level, est_tokens(text)
        p.last_touch, p.touches, p.released = self.clock, p.touches + 1, False

    # ------------------------------------------------------------------ tools
    def search(self, query: str, k: int = 8, scope: str = "current", project: str | None = None) -> str:
        self._tick()
        qvec = self.embedder.embed([query])[0]
        hist = scope == "history"
        dense = candidates(self.conn, qvec, snap=self.snapshot, include_history=hist, pool=max(100, 20 * k))
        # lexical channel only for short, keyword-like queries (plainto_tsquery ANDs every term)
        lexical = (keyword_rows(self.conn, query, snap=self.snapshot, pool=100)
                   if not hist and len(query.split()) <= 12 else [])
        rows = rrf(dense, lexical) if lexical else dense
        if project:
            rows = [r for r in rows if r.project == project]
        fams = dedup_topk(rows, k)
        lines = [f"# search · snapshot {self.snapshot} · scope={scope} · {len(fams)} families"]
        for f in fams:
            lines.append(_listing(f))
            self._touch(f.handle, f.chunk_hash, f.project, f.name, "listing", lines[-1])
        if not fams:
            lines.append("(no results)")
        lines.append("# expand(handle, level=summary|code|full) to page in detail")
        return self._emit("\n".join(lines))

    def expand(self, handle: str, level: str = "summary", max_lines: int = 40, pin: bool = False) -> str:
        self._tick()
        if level not in LEVELS[1:]:
            raise ValueError(f"level must be one of {LEVELS[1:]}")
        h = self._resolve(handle)
        with self.conn.cursor() as cur:
            cur.execute("SELECT text, n_insns FROM chunks WHERE hash = %s", (h,))
            text, n_insns = cur.fetchone()
            cur.execute(
                """SELECT b.project, fv.name, b.version, b.compiler || '-' || b.opt, fv.callees, fv.consts
                   FROM function_versions fv JOIN builds b ON b.id = fv.build_ref
                   WHERE fv.chunk_hash = %s AND fv.valid_from <= %s
                   ORDER BY b.project, fv.name, b.version, 4""",
                (h, self.snapshot),
            )
            occ = cur.fetchall()
        if not occ:
            raise ValueError(f"{handle} is not visible at snapshot {self.snapshot}")
        project, name = occ[0][0], occ[0][1]
        hd = f"c:{h[:12]}"
        out = [f"# {hd} · {project}:{name} · {n_insns} insns · snapshot {self.snapshot}"]
        if level == "summary":
            out += self._summary(project, name, h, occ)
        else:
            body = text.split("\n")
            cap = len(body) if level == "full" else max_lines
            cap = min(cap, FULL_CAP_LINES)
            out += body[:cap]
            if len(body) > cap:
                out.append(f"... {len(body) - cap} more lines (level=full)")
        rendered = "\n".join(out)
        self._touch(hd, h, project, name, level, rendered)
        if pin:
            self.pages[hd].pinned = True
        return self._emit(rendered)

    def _summary(self, project: str, name: str, h: str, occ) -> list[str]:
        callees = sorted({c for row in occ for c in row[4]})
        consts = sorted({c for row in occ for c in row[5]})
        with self.conn.cursor() as cur:
            cur.execute(
                f"""SELECT fv.chunk_hash, b.version, b.compiler || '-' || b.opt
                    FROM function_versions fv JOIN builds b ON b.id = fv.build_ref
                    WHERE b.project = %(p)s AND fv.name = %(n)s AND fv.valid_from <= %(snap)s
                    ORDER BY b.version, 3""",
                {"p": project, "n": name, "snap": self.snapshot},
            )
            fam = cur.fetchall()
        by_hash: dict[str, list[str]] = {}
        for ch, ver, cfg in fam:
            by_hash.setdefault(ch, []).append(f"{ver}/{cfg}")
        lines = [f"variants: {len(by_hash)} code bodies across {len(fam)} builds"]
        for ch in sorted(by_hash, key=lambda c: (by_hash[c][0], c)):
            mark = " <- this" if ch == h else ""
            builds = by_hash[ch]
            shown = ", ".join(builds[:6]) + (f", +{len(builds) - 6}" if len(builds) > 6 else "")
            lines.append(f"  c:{ch[:12]}  {shown}{mark}")
        lines.append("callees: " + (", ".join(callees[:24]) if callees else "-")
                     + (f" (+{len(callees) - 24})" if len(callees) > 24 else ""))
        lines.append("consts: " + (", ".join(hex(c) for c in consts[:16]) if consts else "-"))
        return lines

    def diff(self, handle_a: str, handle_b: str, max_lines: int = 60) -> str:
        """Unified diff between two variants: answers 'what changed' without paging in both."""
        self._tick()
        ha, hb = self._resolve(handle_a), self._resolve(handle_b)
        with self.conn.cursor() as cur:
            cur.execute("SELECT hash, text FROM chunks WHERE hash = ANY(%s)", ([ha, hb],))
            texts = dict(cur.fetchall())
        d = list(difflib.unified_diff(texts[ha].split("\n"), texts[hb].split("\n"),
                                      f"c:{ha[:12]}", f"c:{hb[:12]}", n=1, lineterm=""))
        if not d:
            return self._emit(f"# diff c:{ha[:12]} c:{hb[:12]}: identical")
        body = d[:max_lines]
        if len(d) > max_lines:
            body.append(f"... {len(d) - max_lines} more diff lines")
        return self._emit("\n".join([f"# diff ({sum(l.startswith(('+', '-')) for l in d[2:])} changed lines)"] + body))

    def working_set(self, release: list[str] | None = None) -> str:
        """What is paged in, what it costs, what can be evicted, and what went stale."""
        self._tick()
        for hd in release or []:
            if hd in self.pages:
                self.pages[hd].released, self.pages[hd].pinned = True, False
        stale = self._stale_handles()
        total = sum(p.tokens for p in self.pages.values())
        lines = [f"# working set · {len(self.pages)} pages · ~{total} tokens · snapshot {self.snapshot}"]
        evict = []
        for p in sorted(self.pages.values(), key=lambda p: (-p.last_touch, p.handle)):
            idle = self.clock - p.last_touch
            state = "pinned" if p.pinned else ("evictable" if p.released or idle >= self.idle_calls else "hot")
            if state == "evictable":
                evict.append(p.handle)
            flag = " STALE" if p.handle in stale else ""
            lines.append(f"  {p.handle} {p.project}:{p.name} level={p.level} ~{p.tokens}t idle={idle} {state}{flag}")
        lines.append("evictable: " + (" ".join(evict) if evict else "-"))
        if stale:
            lines.append("stale (newer version ingested after pin): " + " ".join(sorted(stale)))
        return self._emit("\n".join(lines))

    def evictable(self) -> list[str]:
        """Programmatic form for the harness (no tool call, no tokens)."""
        return sorted(p.handle for p in self.pages.values()
                      if not p.pinned and (p.released or self.clock - p.last_touch >= self.idle_calls))

    def _stale_handles(self) -> set[str]:
        if not self.pages:
            return set()
        latest = self.latest_snapshot()
        if latest <= (self.snapshot or 0):
            return set()
        # Stale = a lineage (project, config, name) this page belongs to received a row after the
        # pin whose code differs. Per-lineage, so a different *config* is never a false alarm.
        with self.conn.cursor() as cur:
            cur.execute(
                """SELECT DISTINCT old.chunk_hash
                   FROM function_versions old
                   JOIN function_versions new ON new.lineage = old.lineage
                   WHERE old.chunk_hash = ANY(%s) AND old.valid_from <= %s
                     AND new.valid_from > %s AND new.chunk_hash <> old.chunk_hash""",
                ([p.chash for p in self.pages.values()], self.snapshot, self.snapshot),
            )
            changed = {h for (h,) in cur.fetchall()}
        return {hd for hd, p in self.pages.items() if p.chash in changed}

    def changes_since(self, repin: bool = False) -> str:
        """Summarize index changes after the pinned snapshot; optionally move the pin forward."""
        self._tick()
        latest = self.latest_snapshot()
        with self.conn.cursor() as cur:
            cur.execute(
                """SELECT b.project, count(DISTINCT b.id), count(*),
                          count(*) FILTER (WHERE c.first_seen = b.snapshot)
                   FROM builds b JOIN function_versions fv ON fv.build_ref = b.id
                   JOIN chunks c ON c.hash = fv.chunk_hash
                   WHERE b.snapshot > %s GROUP BY b.project ORDER BY b.project""",
                (self.snapshot,),
            )
            rows = cur.fetchall()
        stale = sorted(self._stale_handles())
        lines = [f"# changes since snapshot {self.snapshot} (latest {latest})"]
        for proj, nb, nf, nnew in rows:
            lines.append(f"  {proj}: {nb} new builds, {nf} functions, {nnew} new code bodies")
        if not rows:
            lines.append("  (none)")
        if stale:
            lines.append("stale pages in your working set: " + " ".join(stale))
        if repin:
            self.snapshot = latest
            lines.append(f"repinned to snapshot {latest}")
        return self._emit("\n".join(lines))


def _listing(f: Family) -> str:
    vr = f.versions[0] if len(f.versions) == 1 else f"{f.versions[0]}..{f.versions[-1]}"
    return (f"{f.handle}  {f.project}:{f.name}  s={f.score:.3f}  v{vr} ({len(f.versions)}v x {len(f.configs)}cfg)"
            f"  {f.n_variants} variant{'s' if f.n_variants != 1 else ''}  {f.n_insns} insns")
