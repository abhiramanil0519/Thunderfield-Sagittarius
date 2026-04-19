"""Measure local embedding throughput on real corpus chunks (CPU)."""
import json
import sys
import time

from ctxmem.ingest.embed import LocalEmbedder

path = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 256
texts, seen = [], set()
for line in open(path):
    r = json.loads(line)
    if r["chunk_hash"] not in seen:
        seen.add(r["chunk_hash"])
        texts.append(r["text"])
    if len(texts) >= n:
        break

t = time.perf_counter()
emb = LocalEmbedder()
load_s = time.perf_counter() - t
emb.embed(texts[:16])  # warm-up
t = time.perf_counter()
vecs = emb.embed(texts)
dt = time.perf_counter() - t
print(f"model={emb.name} dim={emb.dim} load={load_s:.1f}s")
print(f"{len(texts)} chunks in {dt:.1f}s -> {len(texts) / dt:.1f} chunks/s ({1000 * dt / len(texts):.1f} ms/chunk)")
