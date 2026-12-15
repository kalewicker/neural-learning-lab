"""Independently replay both available branches and reconstruct prefix evidence."""
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np

from audit_e07 import DOMAIN, dataset, grammar
from audit_e08 import families, replay_tables
from audit_e08b import promoted, tables


def selection(base, info, ranks, order, task):
    observed = task[0, order]
    same = base[ranks][:, order] == observed
    matches = int(same.all(axis=1).sum())
    lengths = 1 + np.cumprod(same[:, :3], axis=1).sum(axis=1)
    work = int(lengths @ np.array([info[i][1] for i in ranks]))
    assert len(ranks) == 960 and work <= 960*4*9
    prefix = [[DOMAIN[:, i].tolist(), int(task[0, i])] for i in order]
    return dict(ranks=ranks, prefix=prefix, count=matches, screen=work,
                choice="head" if matches != 1 else "full")


def audit(panel, mining, prior, out):
    m = json.loads((out/"manifest.json").read_text())
    for path, digest in m["hashes"].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
    assert m["archives"] == [hashlib.sha256((p/"log.jsonl").read_bytes()).hexdigest() for p in (mining, prior)]
    full = {"smoke": False, "panel": True}[m["mode"]]
    shallow, vectors, history = dataset(panel, m)
    _, train, test = families(shallow, vectors, history)
    base, info = grammar(shallow, [])
    ids = [(g, i) for g, indices in (("primary", range(1, 17)), ("retention", range(1, 5)),
                                    ("reversal", range(21, 25))) for i in indices]
    positions = list(range(24)) if full else [0, 15, 17, 20]
    tasks = [test[i-1][int(g == "retention")] for g, i in (ids[j] for j in positions)]
    with open("reports/e08-training.csv") as src:
        training = {(int(r["seed"]), int(r["block"])): r for r in csv.DictReader(src) if r["level"] == "learned"}
    with open("reports/e08d-probes.csv") as src:
        published = {(int(r["seed"]), r["arm"], r["group"], int(r["family"])): r for r in csv.DictReader(src)}
    with (prior/"log.jsonl").open() as src:
        branches = {(r["seed"], r["arm"]): r for r in map(json.loads, src) if r["arm"] in ("full", "head")}
    probes, lookup = [], []
    checked = 0
    with (mining/"log.jsonl").open() as archive, (out/"log.jsonl").open() as log:
        blocks = (r for r in map(json.loads, archive) if r["stage"] == "mine")
        for seed in range(7600, 7605 if full else 7601):
            memory, learned = [], []
            for k in range(1, 17):
                r = next(blocks)
                assert (r["seed"], r["block"], r["lib"], r["ranks"]) == (seed, k, [], [])
                results = list(replay_tables(r, train[k-1][:16], [], base, info))
                for row, result in zip(r["rows"], results, strict=True):
                    if not result["limited"]:
                        memory.append(row["trace"][-1][1][0])
                record = training[seed, k]
                for body in json.loads(record["accepted"]):
                    if body not in learned:
                        learned.append(body)
                assert learned == json.loads(record["library"]) and len(learned) == k
            eligible = promoted(info, memory)
            shallow_count = sum(not info[i][3] for i in eligible)
            cut = shallow_count + 320
            extra = eligible[cut:]
            order = list(range(512))
            random.Random(seed).shuffle(order)
            batch = []
            for j, (pos, task) in enumerate(zip(positions, tasks, strict=True)):
                group, family = ids[pos]
                decision = selection(base, info, extra, order[:4], task)
                assert json.loads(next(log)) == dict(seed=seed, task=j, **decision)
                batch.append(dict(seed=seed, group=group, family=family, count=decision["count"],
                                  screen=decision["screen"], choice=decision["choice"]))
            charges = dict(reads=len(memory), attempts=5*sum(bool(info[i][3]) for i in memory),
                           probes=sum(bool(x[3]) for x in info))
            lookup.append(dict(seed=seed, **charges, selected_reads=320, screened=960*len(batch)))
            for arm, prefix in (("full", eligible), ("head", eligible[:cut])):
                r = branches[seed, arm]
                assert r["lib"] == learned and r["ranks"] == memory and r["prefix"] == prefix
                assert r["charges"] == dict(**charges, selected_reads=320 if arm == "head" else 0,
                                           deferred=960 if arm == "head" else 0)
                assert len(r["rows"]) == len(ids)
                rows = [r["rows"][pos] for pos in positions]
                data, entries = tables(shallow, learned, prefix)
                results = replay_tables(dict(r, rows=rows, block=16), tasks, learned, data, entries)
                for item, task, row, result in zip(batch, tasks, rows, results, strict=True):
                    trace = row["trace"]
                    assert result["responses"] == 32 and not result["limited"]
                    result.pop("cpu")
                    result["inside"] = trace[-1][1][0] < len(prefix)
                    old = published[seed, arm, item["group"], item["family"]]
                    assert all(str(v) == old[key] for key, v in result.items())
                    delayed = next((q for q in range(4, 33) if np.array_equal(data[trace[q][1]], task)), 32)
                    item[arm+"_raw"] = result["cost"]
                    item[arm+"_cost"] = delayed
                    item[arm+"_nodes"] = result["nodes"]
                    item[arm+"_final"] = result["final"]
                    checked += 1
            probes.extend(batch)
            print("Verified", seed, flush=True)
        assert next(log, None) is None
        if full:
            assert next(blocks, None) is None
    assert [len(probes), checked] == m["expected"] == ([120, 240] if full else [4, 8])
    (out/"verified.json").write_text(json.dumps(dict(probes=probes, lookup=lookup)))
    print("Verified decisions and branches", m["expected"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    audit(*map(Path, sys.argv[1:]))
