"""Aggregate run-nim results per arm into a markdown table."""
import json
import statistics as st
import sys
from collections import defaultdict

rows = [json.loads(l) for l in open(sys.argv[1])]
by = defaultdict(list)
for r in rows:
    by[r["arm"]].append(r)
print("| arm | runs | identified | changed-F1 | submitted | turns | prompt tokens/task | peak prompt | prefix reuse | evictions |")
print("|---|---|---|---|---|---|---|---|---|---|")
for arm in ["naive", "paged", "naive+evict", "paged+evict"]:
    xs = by.get(arm)
    if not xs:
        continue
    m = lambda k: st.mean(float(x[k]) for x in xs)
    print(f"| {arm} | {len(xs)} | {m('identified'):.0%} | {m('changed_f1'):.2f} | "
          f"{st.mean(x['stop'] == 'submitted' for x in xs):.0%} | {m('turns'):.1f} | {m('prompt_tokens'):,.0f} | "
          f"{m('peak_prompt_tokens'):,.0f} | {m('prefix_reuse'):.2f} | {m('evictions'):.1f} |")
