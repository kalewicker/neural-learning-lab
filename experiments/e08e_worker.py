"""Choose a fixed E08d search order from four scalar observations."""
import json
import sys

from e08b_worker import primitives


def choose(entries, ranks, prefix):
    if len(prefix) != 4 or len(ranks) != 960 or len(set(ranks)) != 960:
        raise ValueError("expected four observations and 960 distinct ranks")
    survivors = visits = 0
    for rank in ranks:
        _, nodes, _, fn, _ = entries[rank]
        for x, y in prefix:
            visits += nodes
            if fn(x) != y:
                break
        else:
            survivors += 1
    return dict(count=survivors, screen=visits, choice="full" if survivors == 1 else "head")


if __name__ == "__main__":
    for line in sys.stdin:
        print(json.dumps(choose(primitives(), **json.loads(line))), flush=True)
