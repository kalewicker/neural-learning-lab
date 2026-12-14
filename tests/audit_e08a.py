"""Reconstruct E08a from public tables and independently generated probes."""
import csv
import hashlib
import json
import random
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

from audit_e07 import ARGS, BIND, cost, dataset, evaluate, grammar, sig
from audit_e08 import families, scalar


def score(lib, order, target):
    inputs = ARGS[np.array(BIND).T][:, :, order[:3]]
    visits = 0
    counts = []
    for body in lib:
        matches = 0
        for wrapper in ("", "n", "r", "nr", "rn"):
            p = wrapper + body
            agree = evaluate(p, inputs) == target[order[:3]]
            prefixes = np.logical_and.accumulate(agree, axis=1)
            visits += cost(p) * (144 + int(prefixes[:, :2].sum()))
            matches += int(prefixes[:, 2].sum())
        counts.append(matches)
    choice = lib[int(np.argmax(counts))] if any(counts) else None
    return counts, visits, choice


def check(row, task, order, tables, charge, width):
    data, nodes, slots = tables
    definition = width * 6
    traces = []
    for j, y in enumerate(task):
        n = 86 if j else len(data)
        traces.append(scalar(data[:n], y, order, nodes[:n], slots[:n],
                             1_000_000 - charge - definition, width))
    assert len(row["trace"]) == min(map(len, traces))
    exact = []
    previous = [0] * 3
    for q, (ok, ids, work, calls) in enumerate(row["trace"]):
        fail = next((j for j, tr in enumerate(traces) if not tr[q][0]), 3)
        state = [tr[q if j <= fail else q-1] for j, tr in enumerate(traces)]
        assert ok == (fail == 3) and ids == [s[1] for s in state]
        assert work == [s[2] for s in state] and calls == sum(s[3] for s in state).tolist()
        if ok:
            previous = ids
        exact.append(q >= 3 and np.array_equal(data[previous], task))
    assert row["nodes"] == sum(work) + definition
    return dict(cost=exact.index(True) if any(exact) else 32, final=int(exact[-1]),
                limited=int(not ok), responses=max(3, q), search=row["nodes"],
                nodes=row["nodes"] + charge, used=int(slots[previous[0]] > 0))


def audit(panel, out):
    m = json.loads((out/"manifest.json").read_text())
    for path, digest in m["hashes"].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
    full = {"panel": True, "smoke": False}[m["mode"]]
    shallow, vectors, prior = dataset(panel, m)
    parents, _, tests = families(shallow, vectors, prior)

    @lru_cache(3)
    def tables(choice):
        data, info = grammar(shallow, [choice] if choice else [])
        return data, np.array([x[1] for x in info]), np.array([x[2] for x in info])

    with open("reports/e08-training.csv") as src:
        training = [r for r in csv.DictReader(src) if r["level"] == "learned"]
    rows = []
    with (out/"log.jsonl").open() as src:
        for seed in range(7600, 7605 if full else 7601):
            order = random.Random(seed)
            inputs = list(range(512))
            order.shuffle(inputs)
            lib = []
            trajectory = [r for r in training if int(r["seed"]) == seed]
            assert len(trajectory) == 16
            for k, record in enumerate(trajectory, 1):
                assert int(record["block"]) == k
                lib.extend(p for p in json.loads(record["accepted"]) if p not in lib)
                assert lib == json.loads(record["library"]) and len(lib) == k
                if k not in (4, 16):
                    continue
                groups = dict(primary=range(1, 17), retention=range(1, 5), reversal=range(21, 25))
                if not full:
                    groups = dict(primary=[1, 16], retention=[1], reversal=[21])
                for group, ids in groups.items():
                    binding = int(group == "retention")
                    for family in ids:
                        task = tests[family-1][binding]
                        oracle = next((p for p in lib if sig(p) == sig(parents[family-1])), None)
                        counts, visits, picked = score(lib, inputs, task[0])
                        for arm, choice in dict(evidence=picked, blind=lib[0], oracle=oracle).items():
                            r = json.loads(next(src))
                            charge = visits if arm == "evidence" else 0
                            result = r.pop("row")
                            assert r == dict(seed=seed, block=k, family=family, binding=binding,
                                             arm=arm, selected=choice, visits=charge,
                                             counts=counts if arm == "evidence" else [])
                            metrics = check(result, task, inputs[:32], tables(choice), charge, int(bool(choice)))
                            rows.append(dict(**r, **metrics, group=group, candidates=720*len(r["counts"]),
                                             available=int(bool(oracle)), hit=int(bool(oracle and choice == oracle))))
            print("Verified", seed, flush=True)
        assert next(src, None) is None
    assert len(rows) == m["expected"] == (720 if full else 24)
    (out/"verified.json").write_text(json.dumps(rows))
    print("Verified assignments", len(rows))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    audit(*map(Path, sys.argv[1:]))
