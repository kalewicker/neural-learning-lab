"""Rebuild crossed states and inspect retention predictions at the earlier endpoint."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from audit_e07 import dataset, grammar
from audit_e08 import families, replay_tables
from audit_e08b import promoted, tables


def witness(trace, data, target, prefix, old, q):
    ok, ids, _, _ = trace[min(q, len(trace)-1)]
    idx = ids[0] if ok else trace[-2][1][0]
    rank = prefix[idx] if idx < len(prefix) else None
    errors = int(np.count_nonzero(data[idx] != target[0]))
    return dict(query=q, rank=rank, newly_promoted=rank is not None and rank not in old,
                wrong_inputs=errors)


def audit(panel, prior, out):
    m = json.loads((out/"manifest.json").read_text())
    for path, digest in m["hashes"].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
    assert hashlib.sha256((prior/"log.jsonl").read_bytes()).hexdigest() == m["prior"]
    full = {"panel": True, "smoke": False}[m["mode"]]
    shallow, vectors, history = dataset(panel, m)
    _, train, test = families(shallow, vectors, history)
    base, info = grammar(shallow, [])
    groups = dict(primary=range(1, 17), retention=range(1, 5), reversal=range(21, 25))
    if not full:
        groups = dict(primary=[1, 16], retention=[2], reversal=[21])
    ids = [(g, i) for g, indices in groups.items() for i in indices]
    tasks = [test[i-1][int(g == "retention")] for g, i in ids]
    with open("reports/e08-training.csv") as src:
        training = {(int(r["seed"]), int(r["block"])): r for r in csv.DictReader(src)
                    if r["level"] == "learned"}
    with open("reports/e08b-tasks.csv") as src:
        diagonal = {(int(r["seed"]), int(r["block"]), r["group"], int(r["family"])): r
                    for r in csv.DictReader(src) if r["arm"] == "hybrid"}
    probes, lookup, evidence = [], [], []
    mined = 0
    with (prior/"log.jsonl").open() as archive, (out/"log.jsonl").open() as src:
        mining = (r for r in map(json.loads, archive) if r["stage"] == "mine")
        for seed in range(7600, 7605 if full else 7601):
            memory, learned, snapshots, early = [], [], {}, {}
            for k in range(1, 17):
                r = next(mining)
                assert (r["seed"], r["block"], r["lib"], r["ranks"]) == (seed, k, [], [])
                results = list(replay_tables(r, train[k-1][:16], [], base, info))
                mined += len(results)
                for row, result in zip(r["rows"], results):
                    if not result["limited"]:
                        memory.append(row["trace"][-1][1][0])
                record = training[seed, k]
                for body in json.loads(record["accepted"]):
                    if body not in learned:
                        learned.append(body)
                assert learned == json.loads(record["library"]) and len(learned) == k
                if k in (4, 16):
                    snapshots[k] = memory.copy(), learned.copy(), promoted(info, memory)
            for retrieval in (4, 16):
                ranks, _, prefix = snapshots[retrieval]
                charges = dict(reads=len(ranks), attempts=5*sum(bool(info[i][3]) for i in ranks),
                               probes=sum(bool(x[3]) for x in info))
                for library in (4, 16):
                    cell = dict(seed=seed, retrieval=retrieval, library=library)
                    lib = snapshots[library][1]
                    r = json.loads(next(src))
                    expected = dict(**cell, stage="probe", lib=lib, ranks=ranks, prefix=prefix, charges=charges)
                    assert {k: v for k, v in r.items() if k != "rows"} == expected
                    lookup.append(dict(**cell, prefix=len(prefix), **charges))
                    data, entries = tables(shallow, lib, prefix)
                    results = list(replay_tables(dict(r, block=retrieval, arm=library), tasks, lib, data, entries))
                    for (group, family), row, result, target in zip(ids, r["rows"], results, tasks):
                        result.pop("cpu")
                        trace = row["trace"]
                        result["inside"] = trace[-2 if result["limited"] else -1][1][0] < len(prefix)
                        if retrieval == library:
                            old = diagonal[seed, retrieval, group, family]
                            assert all(str(v) == old[key] for key, v in result.items())
                        probes.append(dict(**cell, group=group, family=family, **result))
                        if group != "retention":
                            continue
                        if retrieval == 4:
                            early[library, family] = result["cost"]
                        elif result["cost"] > early[library, family]:
                            detail = witness(trace, data, target, prefix, snapshots[4][2], early[library, family])
                            evidence.append(dict(**cell, family=family, late=result["cost"], **detail))
            print("Verified", seed, flush=True)
        assert next(src, None) is None
        if full:
            assert next(mining, None) is None
    assert [mined, len(probes)] == m["expected"] == ([1280, 480] if full else [256, 16])
    (out/"verified.json").write_text(json.dumps(dict(probes=probes, lookup=lookup, evidence=evidence)))
    print("Verified", m["expected"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    audit(*map(Path, sys.argv[1:]))
