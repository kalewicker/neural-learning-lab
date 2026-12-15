"""Replay all candidate orders from independent E08b tables and archived mining."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from audit_e07 import dataset, grammar
from audit_e08 import families, replay_tables
from audit_e08b import promoted, tables


def priority(info, eligible, policy):
    if policy == "all":
        return eligible, 0, 0
    shallow = [i for i in eligible if not info[i][3]]
    ranks = [i for i in eligible if info[i][3]]
    if len(ranks) <= 320 or policy == "head":
        chosen = ranks[:320]
    else:
        indices = np.linspace(0, len(ranks), 641)[1::2].astype(int)
        chosen = [ranks[i] for i in indices]
    return shallow + chosen, len(chosen), len(ranks)-len(chosen)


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
    with open("reports/e08c-probes.csv") as src:
        controls = {(int(r["seed"]), int(r["retrieval"]), int(r["library"]), r["group"], int(r["family"])): r
                    for r in csv.DictReader(src)}
    probes, lookup = [], []
    mined = 0
    with (prior/"log.jsonl").open() as archive, (out/"log.jsonl").open() as src:
        mining = (r for r in map(json.loads, archive) if r["stage"] == "mine")
        for seed in range(7600, 7605 if full else 7601):
            memory, learned, snapshots = [], [], {}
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
            for arm in ("early", "frozen", "full", "spaced", "head"):
                retrieval = 4 if arm in ("early", "frozen") else 16
                library = 4 if arm == "early" else 16
                policy = "all" if arm in ("early", "frozen", "full") else arm
                ranks, _, eligible = snapshots[retrieval]
                lib = snapshots[library][1]
                prefix, selected, deferred = priority(info, eligible, policy)
                charges = dict(reads=len(ranks), attempts=5*sum(bool(info[i][3]) for i in ranks),
                               probes=sum(bool(x[3]) for x in info), selected_reads=selected, deferred=deferred)
                cell = dict(seed=seed, arm=arm, retrieval=retrieval, library=library)
                r = json.loads(next(src))
                expected = dict(**cell, policy=policy, lib=lib, ranks=ranks, prefix=prefix, charges=charges)
                assert {k: v for k, v in r.items() if k != "rows"} == expected
                lookup.append(dict(**cell, prefix=len(prefix), **charges))
                data, entries = tables(shallow, lib, prefix)
                results = list(replay_tables(dict(r, block=retrieval), tasks, lib, data, entries))
                for (group, family), row, result in zip(ids, r["rows"], results, strict=True):
                    result.pop("cpu")
                    trace = row["trace"]
                    result["inside"] = trace[-2 if result["limited"] else -1][1][0] < len(prefix)
                    if policy == "all":
                        old = controls[seed, retrieval, library, group, family]
                        assert all(str(v) == old[key] for key, v in result.items())
                    probes.append(dict(**cell, group=group, family=family, **result))
            print("Verified", seed, flush=True)
        assert next(src, None) is None
        if full:
            assert next(mining, None) is None
    assert [mined, len(probes)] == m["expected"] == ([1280, 600] if full else [256, 20])
    (out/"verified.json").write_text(json.dumps(dict(probes=probes, lookup=lookup)))
    print("Verified", m["expected"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    audit(*map(Path, sys.argv[1:]))
