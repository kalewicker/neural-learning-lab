"""Reconstruct every posterior and score from scratch without the learner or DSL."""
from itertools import product
from pathlib import Path
import json
import math
import random
import sys


def optimal(pools, rules, seen):
    # Maximize entropy by minimizing product of counts raised to scaled counts.
    scale = math.lcm(*map(len, pools))
    def penalty(i):
        result = 1
        for pool in pools:
            counts = [0]*8
            for j in pool:
                counts[rules[j][i]] += 1
            for c in counts:
                if c > 1:
                    result *= c ** (c * (scale // len(pool)))
        return result
    return min((i for i in range(512) if i not in seen), key=penalty)


def audit(path):
    domain = list(product(range(8), repeat=3))
    leaves = list(zip(*domain)) + [(i,)*512 for i in range(8)]
    rules = set(leaves)
    for x in leaves:
        rules.add(tuple(2*(a%4)+a//4 for a in x))
        for y in leaves:
            for fn in (int.__add__, int.__sub__, int.__xor__):
                rules.add(tuple(fn(a,b)%8 for a,b in zip(x,y)))
    rules = sorted(rules)
    assert len(rules) == 86
    manifest = json.loads((path/"manifest.json").read_text())
    assert manifest["cap"] == 32
    ids = random.Random(7001).sample(range(86**3), 8)
    assert ids == [a*86**2+b*86+c for a,b,c in manifest["tasks"]]
    events = iter(map(json.loads, (path/"events.jsonl").read_text().splitlines()))
    rows = iter(map(json.loads, (path/"tasks.jsonl").read_text().splitlines()))
    for k, target in enumerate(manifest["tasks"]):
        truth = list(zip(*(rules[j] for j in target)))
        for policy in ("random","active"):
            seen = set()
            curve = []
            order = list(range(512))
            random.Random(1001+k).shuffle(order)
            reads = 0
            for q in range(33):
                if q:
                    event = next(events)
                    assert (event["event"],event["policy"],event["seed"],event["q"]) == (
                        "response",policy,1001+k,q)
                    i = domain.index(tuple(event["action"]))
                    assert i not in seen and tuple(event["output"]) == truth[i]
                    expected = order[q-1] if policy == "random" else optimal(pools, rules, seen)
                    assert i == expected, (k, policy, q, i, expected)
                    if policy == "active":
                        reads += (512-len(seen))*sum(len(p) for p in pools if len(p)>1)
                    reads += sum(map(len,pools))
                    seen.add(i)
                s = next(events)
                assert (s["event"],s["policy"],s["seed"],s["q"]) == (
                    "snapshot",policy,1001+k,q)
                pools = [[j for j,r in enumerate(rules)
                          if all(r[i] == truth[i][c] for i in seen)] for c in range(3)]
                assert s["reads"] == reads
                assert s["sizes"] == list(map(len,pools))
                assert s["prediction"] == [min(p) for p in pools]
                pred = zip(*(rules[min(p)] for p in pools))
                correct = sum(x == y for x,y in zip(pred,truth))
                assert (s["correct"],s["unseen_correct"],s["unseen_total"]) == (
                    correct,correct-q,512-q)
                curve.append(correct)
                if all(len(p)==1 for p in pools):
                    break
            row = next(rows)
            assert row["policy"] == policy and row["seed"] == 1001+k
            assert row["queries"] == len(seen) and row["reads"] == s["reads"]
            assert row["identified"] == all(len(p)==1 for p in pools)
            assert row["final_exact"] == (curve[-1] == 512)
            assert row["cost"] == (curve.index(512) if 512 in curve else 32)
    assert next(events,None) is None and next(rows,None) is None
    print("Verified 16 trajectories against independently enumerated tables.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("audit requires assertions enabled")
    audit(Path(sys.argv[1]))
