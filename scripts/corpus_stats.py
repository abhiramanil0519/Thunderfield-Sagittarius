"""How much of the corpus actually changes between consecutive releases?"""
import json
import sys
from collections import defaultdict


def main(path: str) -> None:
    by = defaultdict(lambda: defaultdict(set))
    total = 0
    uniq = set()
    for line in open(path):
        r = json.loads(line)
        by[(r["project"], f'{r["compiler"]}-{r["opt"]}')][r["version"]].add(r["chunk_hash"])
        total += 1
        uniq.add(r["chunk_hash"])

    print(f"function records: {total}   unique chunks: {len(uniq)}   "
          f"(saving {100 * (1 - len(uniq) / total):.1f}%)\n")
    for (proj, cfg), vers in sorted(by.items()):
        order = sorted(vers)
        for a, b in zip(order, order[1:]):
            reused = len(vers[b] & vers[a])
            n = len(vers[b])
            print(f"{proj:8} {cfg:10} {a}->{b:10} {n:6} {reused:7} {100 * reused / n:6.1f}%")


if __name__ == "__main__":
    main(sys.argv[1])
