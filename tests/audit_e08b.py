"""Independently reconstruct mining, promotion, slot placement and predictions."""
import csv
import hashlib
import json
import sys
from pathlib import Path

from audit_e07 import CORES, dataset, grammar
from audit_e08 import families, replay_tables


def promoted(info, ranks):
    remembered = {info[i][3:] for i in ranks if info[i][3]}
    def included(p, binding):
        return not p or any(p.startswith(w) and (p[len(w):], binding) in remembered
                            for w in ("", "n", "r", "nr", "rn"))
    return [i for i, entry in enumerate(info) if included(*entry[3:])]


def tables(shallow, lib, prefix):
    data, info = grammar(shallow, lib)
    primitive = [i for i, entry in enumerate(info) if not entry[2]]
    first = [primitive[i] for i in prefix]
    skip = set(first)
    order = first + [i for i in range(len(info)) if i not in skip]
    return data[order], [info[i] for i in order]


def compare_control(rows, control):
    for group in ("primary", "retention", "reversal"):
        part = [r for r in rows if r["group"] == group]
        c = control[part[0]["seed"], part[0]["block"], group]
        assert len(part) == int(c["tasks"])
        assert sum(r["cost"] for r in part) == float(c["cost"])*len(part)
        for field in ("final", "responses", "nodes", "limited", "calls", "used"):
            assert sum(r[field] for r in part) == int(c[field])


def audit(panel, out):
    m = json.loads((out/"manifest.json").read_text())
    for path, digest in m["hashes"].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
    full = {"smoke": False, "panel": True}[m["mode"]]
    with open("reports/e08-training.csv") as src:
        training = {(int(r["seed"]), int(r["block"])): r for r in csv.DictReader(src)
                    if r["level"] == "learned"}
    with open("reports/e08-checkpoints.csv") as src:
        control = {(int(r["seed"]), int(r["block"]), r["group"]): r
                   for r in csv.DictReader(src) if r["arm"] == "retrieval"}
    shallow, vectors, prior = dataset(panel, m)
    _, train, test = families(shallow, vectors, prior)
    base, info = grammar(shallow, [])
    groups = dict(primary=range(1, 17), retention=range(1, 5), reversal=range(21, 25))
    if not full:
        groups = dict(primary=[1, 16], retention=[1], reversal=[21])
    ids = [(g, i) for g, families_in_group in groups.items() for i in families_in_group]
    tasks = [test[i-1][int(g == "retention")] for g, i in ids]
    probes, ledger = [], []
    mined = 0
    with (out/"log.jsonl").open() as src:
        def read(stage, arm, lib, ranks):
            r = json.loads(next(src))
            assert [r[f] for f in ("seed", "block", "stage", "arm", "lib", "ranks")] == [
                seed, k, stage, arm, lib, ranks]
            return r

        for seed in range(7600, 7605 if full else 7601):
            memory, learned = [], []
            work = 0
            for k in range(1, 17):
                record = training[seed, k]
                for p in json.loads(record["accepted"]):
                    if p not in learned:
                        learned.append(p)
                assert learned == json.loads(record["library"]) and len(learned) == k
                r = read("mine", "base", [], [])
                for row, result in zip(r["rows"], replay_tables(r, train[k-1][:16], [], base, info)):
                    mined += 1
                    work += result["nodes"]
                    if not result["limited"]:
                        memory.append(row["trace"][-1][1][0])
                if k not in (4, 16):
                    continue
                prefix = promoted(info, memory)
                charges = dict(reads=len(memory), attempts=5*sum(bool(info[i][3]) for i in memory),
                               probes=sum(bool(x[3]) for x in info))
                for arm, lib in (("retrieval", []), ("hybrid", learned), ("fixed", CORES[:k])):
                    r = read("probe", arm, lib, memory)
                    assert r["prefix"] == prefix and r["charges"] == charges
                    ledger.append(dict(seed=seed, block=k, arm=arm, mining=work, prefix=len(prefix), **charges))
                    results = list(replay_tables(r, tasks, lib, *tables(shallow, lib, prefix)))
                    batch = []
                    for (group, family), row, result in zip(ids, r["rows"], results):
                        result.pop("cpu")
                        last = row["trace"][-2 if result["limited"] else -1]
                        batch.append(dict(seed=seed, block=k, arm=arm, group=group, family=family,
                                          inside=last[1][0] < len(prefix), **result))
                    if full and arm == "retrieval":
                        compare_control(batch, control)
                    probes.extend(batch)
            print("Verified", seed, flush=True)
        assert next(src, None) is None
    assert [mined, len(probes)] == m["expected"] == ([1280, 720] if full else [256, 24])
    (out/"verified.json").write_text(json.dumps(dict(probes=probes, ledger=ledger)))
    print("Verified mining and probes", m["expected"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    audit(*map(Path, sys.argv[1:]))
