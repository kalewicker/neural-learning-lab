"""Fixed E01 development vectors. Run from the project root."""
import hashlib
import json
import math
import random
import statistics
import sys
from itertools import permutations, product
from pathlib import Path

from census import CHECKS, profile
from dnl.dsl import Expr, catalogue

GROUPS = ("source_M", "familiar_M", "withheld_N", "plain", "shallow")
SEEDS = range(7100, 7116)


def costs():
    shallow = {t: 1 + len(e.args) for t, e in catalogue()}
    best = dict(shallow)
    for x in shallow:
        rot = bytes((v*2)%8 + v//4 for v in x)
        best[rot] = min(best.get(rot, 99), shallow[x]+1)
        for y in shallow:
            for fn in (int.__add__, int.__sub__, int.__xor__):
                t = bytes(fn(a,b) % 8 for a,b in zip(x,y))
                best[t] = min(best.get(t,99), 1+shallow[x]+shallow[y])
    return shallow, best


def motif(op, binding):
    a,b,c = binding
    left = Expr("rotl1", (Expr(f"x{a}"),))
    right = Expr("add", (Expr(f"x{b}"), Expr(str(c))))
    return Expr(op, (left,right)).table()


def distance(a, b):
    return sum(x != y for x,y in zip(zip(*a),zip(*b)))


def validate(tasks, families):
    source = tasks[:16]
    if len(set(tasks)) != 80 or len(tasks) != 80:
        raise ValueError("duplicate or missing task")
    if set(sum(source, ())) & set(sum(tasks[16:], ())):
        raise ValueError("source coordinate overlap")
    nearest = []
    for i,t in enumerate(tasks):
        flags = [tuple(x in f for f in families) for x in t]
        if flags != [(i<32, 32<=i<48), (False,False), (False,False)]:
            raise ValueError("motif leakage")
        d = min(distance(t,s) for s in source if t != s)
        if d < 32:
            raise ValueError("near duplicate")
        nearest.append(d)
    return nearest


def panel(shallow, best):
    rng = random.Random(710)
    bindings = [(a,b,c) for a,b in permutations(range(3),2) for c in range(1,8)]
    rng.shuffle(bindings)
    m,n = [[motif(op,k) for k in bindings] for op in ("xor","sub")]
    deep = sorted(set(best)-set(shallow)-set(m)-set(n))
    easy = sorted(t for t in shallow if len(set(t))>1)
    rng.shuffle(deep)
    rng.shuffle(easy)
    tasks = [(m[i], *deep[2*i:2*i+2]) for i in range(32)]
    tasks += [(n[i], *deep[2*i:2*i+2]) for i in range(16,32)]
    for pool in (deep[64:],easy):
        tasks.extend(tuple(pool[i:i+3]) for i in range(0,48,3))
    nearest = validate(tasks, (set(m),set(n)))
    return tasks, nearest, bindings


def main(out):
    out.mkdir(parents=True,exist_ok=False)
    shallow,best = costs()
    tables = sorted(best)
    if len(tables)!=3971:
        raise ValueError("catalogue drift")
    tasks,nearest,bindings = panel(shallow,best)
    ids = {t:i for i,t in enumerate(tables)}
    plans = []
    for i,t in enumerate(tasks):
        binding = bindings[i if i<32 else i-16] if i<48 else None
        plans.append(dict(group=GROUPS[i//16], task=i, ids=[ids[x] for x in t],
                          nearest=nearest[i], nodes=1+sum(best[x] for x in t),
                          binding=binding, gain=max(0,best[t[0]]-4) if binding else 0))
    files = [Path(__file__),Path("experiments/census.py"),Path("src/dnl/dsl.py"),
             Path("docs/e01-vectors-v1.md")]
    manifest = dict(tasks=plans, orders=list(SEEDS), python=sys.version,
                    hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    rows,scalar = [],[]
    for seed in SEEDS:
        order = list(range(512))
        random.Random(seed).shuffle(order)
        first,sizes = profile(tables,order)
        scalar.append([sum(sizes[5][j]==1 for j,t in enumerate(tables) if (t in shallow)==flag)
                       for flag in (True,False)])
        for task in plans:
            coords = task["ids"]
            counts = {q:math.prod(sizes[q][j] for j in coords) for q in CHECKS}
            stop = max(first[j] or 33 for j in coords)
            work = 0
            for j in coords:
                pool = tables
                for x in order[:min(stop,32)]:
                    work += len(pool)
                    y = tables[j][x]
                    pool = [t for t in pool if t[x]==y]
            rows.append(dict(seed=seed,task=task["task"],counts=counts,reads=work,
                             first=stop if stop<=32 else None,cost=min(stop,32)))
    (out/"rows.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    (out/"scalar.json").write_text(json.dumps(scalar))
    report(out,plans,rows,scalar)


def report(out,plans,rows,scalar):
    lines = ["# E01 vector development panel", "",
             "Each row covers 16 tasks under 16 shared input orders. Costs include unresolved cases at 32. "
             "The range spans order-specific mean costs. Distances count differing vector outputs out of 512, "
             "against the nearest source task excluding self.", "",
             "| Group | Mean queries | Order range | Unique by 10 | Unresolved | Min distance |",
             "|---|---:|---:|---:|---:|---:|"]
    means = {}
    for group in GROUPS:
        subset = [r for r in rows if plans[r["task"]]["group"]==group]
        values = [statistics.mean(r["cost"] for r in subset if r["seed"]==s) for s in SEEDS]
        means[group] = statistics.mean(values)
        near = min(p["nearest"] for p in plans if p["group"]==group)
        lines.append(f"| {group} | {means[group]:.3f} | {min(values):.2f}–{max(values):.2f} | "
                     f"{sum(r['counts'][10]==1 for r in subset)}/256 | "
                     f"{sum(r['first'] is None for r in subset)} | {near} |")
    diff = means["withheld_N"]-means["familiar_M"]
    wins = sum(a/86 < b/3885 for a,b in scalar)
    lines.extend(["", f"Withheld N minus familiar M averaged {diff:+.3f} queries on matched backgrounds. "
                  "This measures baseline difficulty before learning.", "",
                  f"At five inputs, a smaller fraction of shallow than deeper scalar behaviors "
                  f"was uniquely identified in {wins}/16 orders. The first census used a different order.", ""])
    for group in GROUPS[:3]:
        gain = sum(p["gain"] for p in plans if p["group"]==group)
        lines.append(f"- {group} offers {gain} gross tree nodes saved versus minimum primitive trees, "
                     f"or {gain-6} after one standalone definition.")
    lines.extend(["","Only M appears in the source. N savings require a separate definition. "
                  "These are authored opportunities under a toy cost convention. No learner was trained."])
    (out/"report.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
