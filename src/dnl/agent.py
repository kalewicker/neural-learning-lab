"""Learner subprocess. Only public policy, tie-independent shuffle seed and replies enter."""
from .wire import receive, send
import math
import random
import sys
from collections import Counter
from .dsl import INPUTS, tables, vector


class Belief:
    def __init__(self):
        self.rules = tables()
        self.pools = [tuple(range(len(self.rules)))] * 3
        self.work = 0

    def update(self, i, output):
        self.work += sum(map(len, self.pools))
        pools = [tuple(j for j in pool if self.rules[j][i] == y)
                 for pool, y in zip(self.pools, vector(output))]
        if not all(pools):
            raise ValueError("inconsistent response")
        self.pools = pools

    def entropy(self, i):
        # Uniform behavioral prior with independent coordinates.
        bits = 0.0
        for pool in self.pools:
            n = len(pool)
            if n > 1:
                self.work += n
                counts = Counter(self.rules[j][i] for j in pool)
                bits += math.log2(n) - sum(c * math.log2(c) for c in counts.values()) / n
        return bits


def main(policy, seed):
    if policy not in ("random", "active"):
        raise ValueError(policy)
    belief = Belief()
    remaining = list(range(len(INPUTS)))
    if policy == "random":
        random.Random(seed).shuffle(remaining)
    while True:
        # A fixed tie break selects a complete prediction even before identification.
        send(sys.stdout, "snapshot", dict(prediction=[p[0] for p in belief.pools],
                              sizes=list(map(len, belief.pools)), reads=belief.work))
        request = receive(sys.stdin, "command")
        if request == "stop":
            return
        if request != "query":
            raise ValueError("unknown request")
        i = max(remaining, key=belief.entropy) if policy == "active" else remaining[0]
        remaining.remove(i)
        send(sys.stdout, "vector", INPUTS[i])
        belief.update(i, receive(sys.stdin, "vector"))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
