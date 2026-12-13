"""E01 passive scalar census. Run from project root with PYTHONPATH=src."""
import hashlib
import json
import random
import statistics
import sys
from collections import Counter
from itertools import combinations_with_replacement, product
from pathlib import Path

from dnl.dsl import Expr, catalogue

CHECKS = (0,1,2,3,4,5,8,10,16,32)


def enumerate_tables():
    shallow = dict(catalogue())
    expressions = tuple(shallow.values())
    full = set(shallow)
    for x in expressions:
        full.add(Expr("rotl1", (x,)).table())
    for op in ("add","xor","sub"):
        pairs = product(expressions, repeat=2) if op == "sub" else combinations_with_replacement(expressions, 2)
        for pair in pairs:
            full.add(Expr(op, pair).table())
    return shallow, sorted(full)


def profile(tables, order):
    signatures = [b""]*len(tables)
    first = [None]*len(tables)
    sizes = {}
    for q in range(33):
        if q:
            i = order[q-1]
            signatures = [s+t[i:i+1] for s,t in zip(signatures,tables)]
        counts = Counter(signatures)
        if q in CHECKS:
            sizes[q] = [counts[s] for s in signatures]
        for j,s in enumerate(signatures):
            if first[j] is None and counts[s] == 1:
                first[j] = q
    return first, sizes


def main(out):
    out.mkdir(parents=True,exist_ok=False)
    shallow, tables = enumerate_tables()
    order = list(range(512))
    random.Random(7002).shuffle(order)
    first, sizes = profile(tables, order)
    files = [Path(__file__),Path("src/dnl/dsl.py"),Path("docs/e01-census-v1.md")]
    manifest = dict(seed=7002, order=order[:32], python=sys.version,
                    hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2))
    with (out/"behaviors.jsonl").open("x") as log:
        for j,t in enumerate(tables):
            row = dict(sha256=hashlib.sha256(t).hexdigest(), shallow=t in shallow,
                       first=first[j], sizes={q:sizes[q][j] for q in CHECKS})
            print(json.dumps(row), file=log)
    lines = ["# E01 · Passive scalar census", "",
             f"{len(tables):,} distinct depth ≤2 behaviors, including constants and identity. "
             "Both groups use the entire catalogue as alternatives. One fixed input order, seed 7002.",
             "", "| Minimal depth | Behaviors | Unique by 5 | Unique by 10 | Unresolved at 32 |",
             "|---|---:|---:|---:|---:|"]
    for flag, label in [(True,"0–1"),(False,"2")]:
        group = [j for j,t in enumerate(tables) if (t in shallow)==flag]
        def unique(q):
            return sum(sizes[q][j]==1 for j in group)
        lines.append(f"| {label} | {len(group)} | {unique(5)} | {unique(10)} | {len(group)-unique(32)} |")
    lines.extend(["","| Inputs | Median compatible | Maximum compatible | Unique |",
                  "|---:|---:|---:|---:|"])
    for q,v in sizes.items():
        lines.append(f"| {q} | {statistics.median(v):g} | {max(v)} | {v.count(1)} |")
    lines.extend(["","Uniqueness measures remaining ambiguity under this order. "
                  "These counts do not measure vector task performance or active acquisition."])
    (out/"report.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
