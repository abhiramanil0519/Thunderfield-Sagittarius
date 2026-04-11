"""Quick table row counts for debugging ingest."""
from ctxmem.db import connect

with connect(vector=False) as conn, conn.cursor() as cur:
    for tbl in ("snapshots", "builds", "chunks", "lineages", "function_versions"):
        cur.execute(f"SELECT count(*) FROM {tbl}")
        print(f"{tbl}: {cur.fetchone()[0]}")
