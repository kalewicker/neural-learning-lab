"""Independent array replay of the committee and each fourth-query intervention."""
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


def committee(data, entries, ids, order, task):
    scores = np.zeros(8, dtype=int)
    members = []
    checks = reads = lookahead = predictions = pairs = scoring = 0
    for j, rank in enumerate(ids):
        candidates = np.arange(rank+1, min(rank+129, len(data)))
        same = data[candidates[:, None], order[:3]] == task[j, order[:3]]
        matches = np.flatnonzero(same.all(axis=1))[:3]
        n = int(matches[2])+1 if len(matches) == 3 else len(candidates)
        lengths = 1 + np.cumprod(same[:n, :2], axis=1).sum(axis=1)
        reads += n
        checks += int(lengths.sum())
        lookahead += int(lengths @ np.array([entries[k][1] for k in candidates[:n]]))
        group = [rank] + candidates[matches].tolist()
        members.append(group)
        predictions += 8*len(group)
        scoring += 8*sum(entries[k][1] for k in group)
        pairs += 4*len(group)*(len(group)-1)
        values = data[group][:, order[3:11]]
        scores += (values[:, None, :] != values[None, :, :]).sum(axis=(0, 1))//2
    assert lookahead+scoring <= 11232
    return dict(choice=int(scores.argmax()), scores=scores.tolist(), members=members, reads=reads,
                checks=checks, predictions=predictions, pairs=pairs, lookahead=lookahead, scoring=scoring)


def replay_moves(src, state, data, entries, lib, tasks, ids, positions, prefix, order, controls):
    # Permute columns in both prediction and target tables. The replay solver
    # uses the original shuffled indices and compares the entire domain.
    columns = order[3:11]
    saved = data[:, columns].copy()
    seed, block = state["seed"], state["block"]
    for offset in range(8):
        r = json.loads(next(src))
        assert (r["seed"], r["block"], r["offset"]) == (seed, block, offset)
        perm = list(range(8))
        perm.insert(0, perm.pop(offset))
        data[:, columns] = saved[:, perm]
        targets = [t.copy() for t in tasks]
        for t in targets:
            t[:, columns] = t[:, [columns[i] for i in perm]]
        results = replay_tables(dict(r, arm=offset), targets, lib, data, entries)
        for pos, row, task, result in zip(positions, r["rows"], targets, results, strict=True):
            group, family = ids[pos]
            trace = row["trace"]
            old = state["rows"][pos]["trace"]
            assert trace[:4] == old[:4] and trace[3][0]
            result.pop("cpu")
            result["inside"] = trace[-2 if result["limited"] else -1][1][0] < len(prefix)
            if offset == 0:
                assert trace == old
                ref = controls[seed, block, group, family]
                assert all(str(v) == ref[key] for key, v in result.items())
            at4 = trace[4] if trace[4][0] else trace[3]
            yield dict(seed=seed, block=block, group=group, family=family, offset=offset,
                       exact4=np.array_equal(data[at4[1]], task), **result)
    data[:, columns] = saved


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
    ids = [(g, i) for g, indices in groups.items() for i in indices]
    positions = list(range(24)) if full else [0, 15, 17, 20]
    tasks = [test[i-1][int(g == "retention")] for g, i in (ids[j] for j in positions)]
    with open("reports/e08-training.csv") as src:
        training = {(int(r["seed"]), int(r["block"])): r for r in csv.DictReader(src)
                    if r["level"] == "learned"}
    with open("reports/e08b-tasks.csv") as src:
        controls = {(int(r["seed"]), int(r["block"]), r["group"], int(r["family"])): r
                    for r in csv.DictReader(src) if r["arm"] == "hybrid"}
    with (prior/"log.jsonl").open() as src:
        states = {(r["seed"], r["block"]): r for r in map(json.loads, src) if r["arm"] == "hybrid"}
    probes, decisions, lookup = [], [], []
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
            order = list(range(512))
            random.Random(seed).shuffle(order)
            for block, (ranks, lib, prefix) in snapshots.items():
                state = states[seed, block]
                assert state["lib"] == lib and state["ranks"] == ranks and state["prefix"] == prefix
                charges = dict(reads=len(ranks), attempts=5*sum(bool(info[i][3]) for i in ranks),
                               probes=sum(bool(x[3]) for x in info))
                lookup.append(dict(seed=seed, block=block, **charges))
                data, entries = tables(shallow, lib, prefix)
                requests, choices = [], []
                for pos, task in zip(positions, tasks, strict=True):
                    group, family = ids[pos]
                    incumbents = state["rows"][pos]["trace"][3][1]
                    requests.append(dict(ids=incumbents, observed=[[DOMAIN[:, i].tolist(), task[:, i].tolist()]
                                                                  for i in order[:3]],
                                         pool=DOMAIN[:, order[3:11]].T.tolist()))
                    choice = committee(data, entries, incumbents, order, task)
                    choices.append(choice)
                    decisions.append(dict(seed=seed, block=block, group=group, family=family, **choice))
                assert json.loads(next(src)) == dict(seed=seed, block=block, prefix=prefix, charges=charges,
                    request=dict(ranks=ranks, lib=lib, tasks=requests), choices=choices)
                probes.extend(replay_moves(src, state, data, entries, lib, tasks, ids, positions, prefix, order, controls))
            print("Verified", seed, flush=True)
        assert next(src, None) is None
        if full:
            assert next(mining, None) is None
    assert [mined, len(decisions), len(probes)] == m["expected"] == ([1280, 240, 1920] if full else [256, 8, 64])
    (out/"verified.json").write_text(json.dumps(dict(probes=probes, decisions=decisions, lookup=lookup)))
    print("Verified mining, decisions and searches", m["expected"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    audit(*map(Path, sys.argv[1:]))
