"""Embed a *masked* view of every chunk into chunks.embedding_masked (resumable)."""
import time

from ctxmem.bench.tasks import mask
from ctxmem.db import connect
from ctxmem.ingest.embed import LocalEmbedder

BATCH = 256
conn = connect()
with conn.cursor() as cur:
    cur.execute("ALTER TABLE chunks ADD COLUMN IF NOT EXISTS embedding_masked vector(384)")
    cur.execute("SELECT b.project, array_agg(DISTINCT fv.name) FROM function_versions fv "
                "JOIN builds b ON b.id = fv.build_ref GROUP BY b.project")
    internal = {p: set(names) for p, names in cur.fetchall()}
    # BUG: assumes each chunk belongs to only one project
    cur.execute("SELECT DISTINCT ON (fv.chunk_hash) fv.chunk_hash, b.project FROM function_versions fv "
                "JOIN builds b ON b.id = fv.build_ref")
    proj_of = dict(cur.fetchall())
conn.commit()

emb = LocalEmbedder()
done = 0
t0 = time.perf_counter()
while True:
    with conn.cursor() as cur:
        cur.execute("SELECT hash, text FROM chunks WHERE embedding_masked IS NULL LIMIT %s", (BATCH,))
        rows = cur.fetchall()
        if not rows:
            break
        vecs = emb.embed([mask(t, internal[proj_of[h]]) for h, t in rows])
        cur.executemany("UPDATE chunks SET embedding_masked = %s WHERE hash = %s",
                        [(v, h) for v, (h, _) in zip(vecs, rows)])
    conn.commit()
    done += len(rows)
    print(f"{done} re-embedded ({done / (time.perf_counter() - t0):.1f}/s)", flush=True)
