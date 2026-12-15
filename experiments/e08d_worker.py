"""Bound priority while preserving every primitive and learned candidate."""
import json
import sys

from e08b_worker import merge, partition, primitives, solve

CAP = 320


def bounded(base, eligible, policy):
    start = next((j for j, i in enumerate(eligible) if base[i][4]), len(eligible))
    shallow = eligible[:start]
    n = len(eligible) - start
    if policy == "head":
        selected = eligible[start:start+CAP]
    elif policy == "spaced":
        selected = (eligible[start:] if n <= CAP else
                    [eligible[start+(2*i+1)*n//(2*CAP)] for i in range(CAP)])
    else:
        raise ValueError(policy)
    prefix = shallow + selected
    # Copy the gaps between selected ranks. Deferred entries retain base order.
    tail = []
    start = 0
    for rank in prefix:
        tail.extend(base[start:rank])
        start = rank + 1
    tail.extend(base[start:])
    return prefix, tail, len(selected), n-len(selected)


def run(policy, lib, ranks, tapes):
    base = primitives()
    prefix, tail, charges = partition(base, ranks)
    selected = deferred = 0
    if policy != "all":
        prefix, tail, selected, deferred = bounded(base, prefix, policy)
    charges.update(selected_reads=selected, deferred=deferred)
    entries = merge(base, prefix, tail, lib)
    rows = [solve(entries, lib, 1_000_000, tape) for tape in tapes]
    return dict(prefix=prefix, charges=charges, rows=rows)


if __name__ == "__main__":
    for line in sys.stdin:
        print(json.dumps(run(**json.loads(line))), flush=True)
