import hashlib

from ctxmem.ingest.embed import FakeEmbedder
from ctxmem.ingest.loader import ingest_build
from ctxmem.retrieve.search import candidates, dedup_topk, naive_topk


def rec(version, name, text, addr):
    return {"project": "demo", "version": version, "compiler": "gcc", "opt": "O0",
            "build_id": f"demo/{version}/gcc-O0", "name": name, "addr": addr,
            "n_insns": len(text.split("\n")), "callees": [], "consts": [], "text": text,
            "chunk_hash": hashlib.sha256(text.encode()).hexdigest()}


CRC = "push rbp\nmov eax,0xedb88320\nxor eax,edi\nshr eax,0x1\ncall crc_table\nret"
OTHER = ["push rbp\nmov eax,0x%x\nadd eax,esi\nret" % i for i in range(1, 6)]


def _load(conn):
    emb = FakeEmbedder()
    for i, v in enumerate(["1.0", "1.1", "1.2", "1.3"]):
        # crc32 exists in every version with tiny variations -> near-duplicate family
        recs = [rec(v, "crc32", CRC + ("\nmov ecx,eax" if i % 2 else ""), 0x10)]   # 2 code variants
        recs += [rec(v, f"f{j}", t, 0x100 + j) for j, t in enumerate(OTHER)]
        ingest_build(conn, emb, f"demo/{v}/gcc-O0", recs)
    return emb


def test_naive_topk_fills_with_copies_dedup_does_not(conn):
    emb = _load(conn)
    q = emb.embed([CRC])[0]
    rows = candidates(conn, q, snap=None, include_history=True, pool=50)
    naive = naive_topk(rows, 4)
    dedup = dedup_topk(rows, 4)
    assert [r.name for r in naive] == ["crc32"] * 4          # 4 slots, 1 distinct function
    assert dedup[0].name == "crc32" and len({f.name for f in dedup}) == 4
    assert dedup[0].versions == ["1.0", "1.1", "1.2", "1.3"] and dedup[0].n_variants == 2


def test_current_view_only_returns_latest_release(conn):
    emb = _load(conn)
    rows = candidates(conn, emb.embed([CRC])[0], snap=None, pool=50)
    assert {r.version for r in rows} == {"1.3"}
