"""How much of the corpus actually changes between consecutive releases?

For each project and build config, compare version N with version N-1 by
content hash. 'reused' chunks need no re-embedding under content addressing;
a naive pipeline re-embeds every one of them.
"""
import json
import sys
from collections import defaultdict


def vkey(v: str) -> tuple:
    return tuple(int(x) for x in v.split("."))


def main(path: str) -> None:
    by = defaultdict(lambda: defaultdict(set))  # (project, cfg) -> version -> {hash}
    total = 0
    uniq = set()
    for line in open(path):
        r = json.loads(line)
        by[(r["project"], f'{r["compiler"]}-{r["opt"]}')][r["version"]].add(r["chunk_hash"])
        total += 1
        uniq.add(r["chunk_hash"])

    print(f"function records: {total}   unique chunks: {len(uniq)}   "
          f"(naive embeds {total}, content-addressed embeds {len(uniq)}, "
          f"saving {100 * (1 - len(uniq) / total):.1f}%)\n")
    print(f"{'project':8} {'cfg':10} {'from->to':18} {'funcs':>6} {'reused':>7} {'new':>5} {'reuse%':>7}")
    agg = defaultdict(lambda: [0, 0])
    for (proj, cfg), vers in sorted(by.items()):
        order = sorted(vers, key=vkey)
        for a, b in zip(order, order[1:]):
            reused = len(vers[b] & vers[a])
            n = len(vers[b])
            agg[proj][0] += reused
            agg[proj][1] += n
            print(f"{proj:8} {cfg:10} {a + '->' + b:18} {n:6} {reused:7} {n - reused:5} {100 * reused / n:6.1f}%")
    print()
    for proj, (r, n) in sorted(agg.items()):
        print(f"{proj}: {100 * r / n:.1f}% of functions unchanged release-to-release")


if __name__ == "__main__":
    main(sys.argv[1])
