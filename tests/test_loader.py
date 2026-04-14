import hashlib

from ctxmem.ingest.embed import FakeEmbedder
from ctxmem.ingest.loader import ingest_build


def rec(version, name, text, addr):
    return {"project": "demo", "version": version, "compiler": "gcc", "opt": "O0",
            "build_id": f"demo/{version}/gcc-O0", "name": name, "addr": addr,
            "n_insns": len(text.split("\n")), "callees": [], "consts": [], "text": text,
            "chunk_hash": hashlib.sha256(text.encode()).hexdigest()}


V1 = [rec("1.0", "keep", "push rbp\nmov eax,0x1\nret", 0x10),
      rec("1.0", "change", "push rbp\nmov eax,0x2\nret", 0x20)]
V2 = [rec("1.1", "keep", "push rbp\nmov eax,0x1\nret", 0x40),
      rec("1.1", "change", "push rbp\nmov eax,0x22\nret", 0x50)]


def test_only_new_content_is_embedded(conn):
    emb = FakeEmbedder()
    r1 = ingest_build(conn, emb, "demo/1.0/gcc-O0", V1)
    r2 = ingest_build(conn, emb, "demo/1.1/gcc-O0", V2)
    assert (r1["new_chunks"], r1["reused"]) == (2, 0)
    assert (r2["new_chunks"], r2["reused"]) == (1, 1)


def test_reingest_is_idempotent(conn):
    emb = FakeEmbedder()
    ingest_build(conn, emb, "demo/1.0/gcc-O0", V1)
    assert ingest_build(conn, emb, "demo/1.0/gcc-O0", V1).get("skipped")
