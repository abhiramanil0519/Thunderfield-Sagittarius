"""Embed a *masked* view of every chunk into chunks.embedding_masked (resumable).

Queries arrive stripped (internal calls -> FUNC, data symbols -> DATA); the original index
embeds names, so query and document live in different text distributions. Indexing the same
masked view the queries have closes that gap. Separate column: running jobs are unaffected.
"""
import sys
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
    # project(s) each chunk belongs to
    cur.execute("SELECT fv.chunk_hash, array_agg(DISTINCT b.project) FROM function_versions fv "
                "JOIN builds b ON b.id = fv.build_ref GROUP BY fv.chunk_hash")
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
        names = [set().union(*(internal[p] for p in proj_of[h])) for h, _ in rows]
        vecs = emb.embed([mask(t, n) for (_, t), n in zip(rows, names)])
        cur.executemany("UPDATE chunks SET embedding_masked = %s WHERE hash = %s",
                        [(v, h) for v, (h, _) in zip(vecs, rows)])
    conn.commit()
    done += len(rows)
    print(f"{done} re-embedded ({done / (time.perf_counter() - t0):.1f}/s)", flush=True)

with conn.cursor() as cur:
    cur.execute("CREATE INDEX IF NOT EXISTS chunks_embedding_masked_hnsw "
                "ON chunks USING hnsw (embedding_masked vector_cosine_ops)")
conn.commit()
print("done; HNSW index built", file=sys.stderr)
