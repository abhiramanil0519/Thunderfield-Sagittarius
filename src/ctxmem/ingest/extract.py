"""Extract per-function chunks from a built shared object.

Uses only binutils (objdump) and the standard library so it can run before any
venv exists. Each function becomes one record with *normalized* assembly: all
addresses and intra-function offsets are removed, so a function whose code did
not change between two library versions normalizes to identical text. That
property is what makes content addressing (and cheap incremental re-indexing)
work downstream.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

LABEL_RE = re.compile(r"^([0-9a-f]+) <([^>]+)>:$")
INSN_RE = re.compile(r"^\s*([0-9a-f]+):\s+(.*)$")
# "call   1050 <memcpy@plt>"  /  "jmp    11a0 <adler32_z+0x67>"
BRANCH_RE = re.compile(r"^(\w+)\s+[0-9a-f]+ <([^>+]+)(\+0x[0-9a-f]+)?>$")
# trailing objdump comment: "# 4010 <crc_table>"
COMMENT_RE = re.compile(r"\s*#\s*[0-9a-f]+ <([^>+]+)(\+0x[0-9a-f]+)?>\s*$")
HEXADDR_RE = re.compile(r"\b0x[0-9a-f]{4,}\b")
IMM_RE = re.compile(r"\b0x([0-9a-f]+)\b")

SKIP_MNEMONICS = {"nop", "int3", "endbr64", "xchg ax,ax", "data16", "cs"}


def normalize_insn(text: str, func: str) -> tuple[str, str | None, list[int]]:
    """Return (normalized instruction, callee or None, interesting constants)."""
    text = text.split("\t")[-1].strip()
    callee = None
    consts: list[int] = []

    m = BRANCH_RE.match(text)
    if m:
        mnem, target, _off = m.groups()
        target = target.replace("@plt", "")
        if target == func:
            return f"{mnem} L", None, []          # intra-function branch
        if mnem.startswith("call"):
            callee = target
        return f"{mnem} {target}", callee, []

    sym = None
    cm = COMMENT_RE.search(text)
    if cm:
        sym = cm.group(1)
        text = text[: cm.start()]
    # rip-relative displacements are layout-dependent: replace them before reading constants
    text = re.sub(r"\[rip\+0x[0-9a-f]+\]", f"[rip+{sym or 'DATA'}]", text)
    # stack-frame displacements ([rbp-0x1a8]) are not identifying constants either
    for v in IMM_RE.findall(re.sub(r"\[[^\]]*\]", "", text)):
        n = int(v, 16)
        if 0xFF < n < 0xFFFFFFFF:
            consts.append(n)
    text = HEXADDR_RE.sub("ADDR", text)
    text = re.sub(r"\s+", " ", text)
    return text, callee, consts


def extract(so_path: Path, meta: dict) -> list[dict]:
    out = subprocess.run(
        ["objdump", "-d", "-j", ".text", "--no-show-raw-insn", "-M", "intel", str(so_path)],
        check=True, capture_output=True, text=True,
    ).stdout
    records: list[dict] = []
    cur = None
    for line in out.splitlines():
        lm = LABEL_RE.match(line)
        if lm:
            if cur:
                records.append(cur)
            name = lm.group(2)
            cur = {"name": name, "addr": int(lm.group(1), 16), "insns": [], "callees": [], "consts": []}
            continue
        im = INSN_RE.match(line)
        if cur is None or not im:
            continue
        insn, callee, consts = normalize_insn(im.group(2), cur["name"])
        if not insn or insn in SKIP_MNEMONICS or insn.startswith(("nop", "cs nop", "data16")):
            continue
        cur["insns"].append(insn)
        if callee and callee not in cur["callees"]:
            cur["callees"].append(callee)
        cur["consts"].extend(c for c in consts if c not in cur["consts"])
    if cur:
        records.append(cur)

    result = []
    for r in records:
        # compiler-generated helpers carry no analysis value
        if r["name"].startswith(("_init", "_fini", "deregister_tm_clones", "register_tm_clones",
                                 "__do_global_dtors_aux", "frame_dummy")) or len(r["insns"]) < 3:
            continue
        text = "\n".join(r["insns"])
        result.append({
            **meta,
            "name": r["name"],
            "addr": r["addr"],
            "n_insns": len(r["insns"]),
            "callees": sorted(r["callees"]),
            "consts": sorted(r["consts"])[:32],
            "text": text,
            "chunk_hash": hashlib.sha256(text.encode()).hexdigest(),
        })
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("corpus", type=Path, help="corpus root containing */*/*/build.json")
    ap.add_argument("out", type=Path, help="output JSONL")
    args = ap.parse_args(argv)

    n_funcs = 0
    with args.out.open("w") as fh:
        for bj in sorted(args.corpus.glob("*/*/*/build.json")):
            meta = json.loads(bj.read_text())
            so = Path(meta.pop("path"))
            meta["build_id"] = f'{meta["project"]}/{meta["version"]}/{meta["compiler"]}-{meta["opt"]}'
            for rec in extract(so, meta):
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
                n_funcs += 1
            print(f"{meta['build_id']}: done", file=sys.stderr)
    print(f"wrote {n_funcs} function records to {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
