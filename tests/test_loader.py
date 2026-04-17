import hashlib

from ctxmem.db import visible
from ctxmem.ingest.embed import FakeEmbedder
from ctxmem.ingest.loader import ingest_build


def rec(version, name, text, addr):
    return {"project": "demo", "version": version, "compiler": "gcc", "opt": "O0",
            "build_id": f"demo/{version}/gcc-O0", "name": name, "addr": addr,
            "n_insns": len(text.split("\n")), "callees": [], "consts": [], "text": text,
            "chunk_hash": hashlib.sha256(text.encode()).hexdigest()}


V1 = [rec("1.0", "keep", "push rbp\nmov eax,0x1\nret", 0x10),
      rec("1.0", "change", "push rbp\nmov eax,0x2\nret", 0x20),
      rec("1.0", "removed", "push rbp\nmov eax,0x3\nret", 0x30)]
V2 = [rec("1.1", "keep", "push rbp\nmov eax,0x1\nret", 0x40),          # same code, moved
      rec("1.1", "change", "push rbp\nmov eax,0x22\nret", 0x50),       # changed
      rec("1.1", "added", "push rbp\nmov eax,0x4\nret", 0x60)]


def test_only_new_content_is_embedded(conn):
    emb = FakeEmbedder()
    r1 = ingest_build(conn, emb, "demo/1.0/gcc-O0", V1)
    r2 = ingest_build(conn, emb, "demo/1.1/gcc-O0", V2)
    assert (r1["new_chunks"], r1["reused"]) == (3, 0)
    assert (r2["new_chunks"], r2["reused"]) == (2, 1)       # 'keep' reused despite new address


def test_reingest_is_idempotent(conn):
    emb = FakeEmbedder()
    ingest_build(conn, emb, "demo/1.0/gcc-O0", V1)
    assert ingest_build(conn, emb, "demo/1.0/gcc-O0", V1).get("skipped")


def test_pinned_snapshot_sees_consistent_view(conn):
    emb = FakeEmbedder()
    s1 = ingest_build(conn, emb, "demo/1.0/gcc-O0", V1)["snapshot"]
    s2 = ingest_build(conn, emb, "demo/1.1/gcc-O0", V2)["snapshot"]

    def names_at(snap):
        with conn.cursor() as cur:
            cur.execute(f"SELECT name FROM function_versions fv WHERE {visible()} ORDER BY name", {"snap": snap})
            return [n for (n,) in cur.fetchall()]

    assert names_at(s1) == ["change", "keep", "removed"]    # a session pinned at s1 never sees 1.1
    assert names_at(s2) == ["added", "change", "keep"]      # 'removed' is gone from the current view
