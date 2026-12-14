"""Matched retrieval prefix followed by size-ordered fallback."""
import json
import sys
from functools import lru_cache

from e07_worker import CONTEXTS, additions, solve
from e07e_worker import ordered


@lru_cache(1)
def primitives():
    return ordered([], "original")


def partition(base, ranks):
    promoted = set()
    attempts = probes = 0
    for rank in ranks:
        meta = base[rank][4]
        if meta:
            body, binding = meta
            for w in CONTEXTS:
                promoted.add((w + body, binding))
                attempts += 1
    prefix, tail = [], []
    for i, entry in enumerate(base):
        meta = entry[4]
        if meta:
            probes += 1
        if not meta or meta in promoted:
            prefix.append(i)
        else:
            tail.append(entry)
    return prefix, tail, dict(reads=len(ranks), attempts=attempts, probes=probes)


def merge(base, prefix, tail, lib):
    fallback = tail.copy()
    for slot, body in enumerate(lib, 1):
        fallback.extend(additions(body, slot))
    fallback.sort(key=lambda entry: entry[0])
    return [base[i] for i in prefix] + fallback


def run(stage, lib, ranks, tapes):
    base = primitives()
    result = {}
    if stage == "mine":
        entries = base
    elif stage == "probe":
        prefix, tail, charges = partition(base, ranks)
        entries = merge(base, prefix, tail, lib)
        result.update(prefix=prefix, charges=charges)
    else:
        raise ValueError(stage)
    result["rows"] = [solve(entries, lib, 1_000_000, tape) for tape in tapes]
    return result


if __name__ == "__main__":
    for line in sys.stdin:
        print(json.dumps(run(**json.loads(line))), flush=True)
