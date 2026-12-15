"""Select a fourth observation without seeing any pool responses."""
import json
import sys
from itertools import combinations

from e08b_worker import merge, partition, primitives


def choose(entries, ids, observed, pool):
    if len(ids) != 3 or len(observed) != 3 or len(pool) != 8:
        raise ValueError("expected three incumbents, three observations and eight inputs")
    scores = [0]*8
    members = []
    reads = checks = lookahead = scoring = pairs = 0
    for j, rank in enumerate(ids):
        committee = [rank]
        for i in range(rank+1, min(len(entries), rank+129)):
            _, nodes, _, fn, _ = entries[i]
            reads += 1
            for x, y in observed:
                checks += 1
                lookahead += nodes
                if fn(x) != y[j]:
                    break
            else:
                committee.append(i)
                if len(committee) == 4:
                    break
        members.append(committee)
        for i, x in enumerate(pool):
            predictions = []
            for k in committee:
                _, nodes, _, fn, _ = entries[k]
                predictions.append(fn(x))
                scoring += nodes
            for a, b in combinations(predictions, 2):
                pairs += 1
                scores[i] += int(a != b)
    return dict(choice=scores.index(max(scores)), scores=scores, members=members, reads=reads,
                checks=checks, predictions=8*sum(map(len, members)), pairs=pairs,
                lookahead=lookahead, scoring=scoring)


if __name__ == "__main__":
    for line in sys.stdin:
        request = json.loads(line)
        base = primitives()
        prefix, tail, _ = partition(base, request["ranks"])
        entries = merge(base, prefix, tail, request["lib"])
        print(json.dumps([choose(entries, **task) for task in request["tasks"]]), flush=True)
