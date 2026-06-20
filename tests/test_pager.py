import hashlib

from ctxmem.ingest.embed import FakeEmbedder
from ctxmem.ingest.loader import ingest_build
from ctxmem.memory.pager import Pager


def rec(version, cfg, name, text, addr):
    cc, opt = cfg.split("-")
    return {"project": "demo", "version": version, "compiler": cc, "opt": opt,
            "build_id": f"demo/{version}/{cfg}", "name": name, "addr": addr,
            "n_insns": len(text.split("\n")), "callees": ["memcpy"], "consts": [0xedb88320], "text": text,
            "chunk_hash": hashlib.sha256(text.encode()).hexdigest()}


CRC_V1 = "\n".join(["push rbp", "mov eax,0xedb88320", "xor eax,edi"] + [f"shr eax,0x{i}" for i in range(1, 30)] + ["ret"])
CRC_V2 = CRC_V1.replace("xor eax,edi", "xor eax,esi")
OTHERS = ["push rbp\nmov eax,0x%x\nadd eax,esi\nret" % i for i in range(1, 9)]


def build(conn, emb, version, cfg, crc):
    recs = [rec(version, cfg, "crc32", crc, 0x10)] + [rec(version, cfg, f"f{j}", t, 0x100 + j) for j, t in enumerate(OTHERS)]
    return ingest_build(conn, emb, f"demo/{version}/{cfg}", recs)


def test_paging_levels_cost_increasing_tokens(conn):
    emb = FakeEmbedder()
    build(conn, emb, "1.0", "gcc-O0", CRC_V1)
    p = Pager(conn, emb)
    listing = p.search(CRC_V1, k=3)
    handle = listing.split("\n")[1].split()[0]
    assert handle.startswith("c:") and "demo:crc32" in listing
    summary, code, full = (p.expand(handle, level=l, max_lines=5) for l in ("summary", "code", "full"))
    assert len(code) < len(full) and len(summary) < len(full)
    assert "more lines" in code and "more lines" not in full


def test_output_is_deterministic_for_identical_state(conn):
    emb = FakeEmbedder()
    build(conn, emb, "1.0", "gcc-O0", CRC_V1)
    a = Pager(conn, emb).search("crc32 xor shr", k=4)
    b = Pager(conn, emb).search("crc32 xor shr", k=4)
    assert a == b                      # byte-identical -> prompt-cache friendly


def test_idle_pages_become_evictable_pinned_do_not(conn):
    emb = FakeEmbedder()
    build(conn, emb, "1.0", "gcc-O0", CRC_V1)
    p = Pager(conn, emb, idle_calls=2)
    lines = p.search(CRC_V1, k=3).split("\n")[1:4]
    h0, h1 = lines[0].split()[0], lines[1].split()[0]
    p.expand(h0, "code", pin=True)
    p.expand(h1, "code")
    p.working_set(); p.working_set()
    ev = p.evictable()
    assert h1 in ev and h0 not in ev


def test_pinned_session_detects_stale_pages_after_new_release(conn):
    emb = FakeEmbedder()
    build(conn, emb, "1.0", "gcc-O0", CRC_V1)
    build(conn, emb, "1.0", "clang-O2", CRC_V1 + "\nnop")
    p = Pager(conn, emb)
    h = p.search(CRC_V1, k=2).split("\n")[1].split()[0]
    p.expand(h, "code")
    build(conn, emb, "1.1", "clang-O2", CRC_V1 + "\nnop")   # other config, same code: not stale
    assert "STALE" not in p.working_set()
    build(conn, emb, "1.1", "gcc-O0", CRC_V2)               # this lineage changed: stale
    ws = p.working_set()
    assert "STALE" in ws and h in ws.split("stale")[-1]
    assert "repinned" in p.changes_since(repin=True)
    assert "STALE" not in p.working_set()


def test_diff_is_smaller_than_expanding_both(conn):
    emb = FakeEmbedder()
    build(conn, emb, "1.0", "gcc-O0", CRC_V1)
    build(conn, emb, "1.1", "gcc-O0", CRC_V2)
    p = Pager(conn, emb)
    ha = "c:" + hashlib.sha256(CRC_V1.encode()).hexdigest()[:12]
    hb = "c:" + hashlib.sha256(CRC_V2.encode()).hexdigest()[:12]
    d = p.diff(ha, hb)
    assert "-xor eax,edi" in d and "+xor eax,esi" in d
    assert len(d) < len(p.expand(ha, "full")) + len(p.expand(hb, "full"))
