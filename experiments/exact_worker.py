"""Public E02 worker. Receives only a public catalogue, policy seed and responses."""
import json
import math
import random
import sys
import time
from pathlib import Path

N = 3971
TERMS = [0.0] + [k*math.log2(k) for k in range(1, N+1)]


def choose(tables, pools, remaining):
    scores = []
    for i in remaining:
        bits = 0.0
        for pool in pools:
            n = len(pool)
            if n > 1:
                histogram = [0]*8
                for j in pool:
                    histogram[tables[j][i]] += 1
                bits += math.log2(n) - math.fsum(TERMS[c] for c in histogram)/n
        scores.append(bits)
    threshold = max(scores)-1e-12
    return min(i for i,s in zip(remaining,scores) if s >= threshold)


def receive():
    line = sys.stdin.readline(128)
    if not line.endswith("\n"):
        raise ValueError("bad frame")
    return json.loads(line)


def solve(tables, seed):
    start = time.process_time_ns()
    pools = [range(N)]*3
    remaining = list(range(512))
    if seed:
        random.Random(seed).shuffle(remaining)
    selection = filtering = 0
    for q in range(33):
        sizes = list(map(len,pools))
        done = q == 32 or max(sizes) == 1
        action = None
        if not done:
            if seed:
                action = remaining[0]
            else:
                selection += len(remaining)*sum(n for n in sizes if n>1)
                action = choose(tables,pools,remaining)
            remaining.remove(action)
        print(json.dumps([sizes,[p[0] for p in pools],action,selection,filtering,
                          time.process_time_ns()-start]),flush=True)
        if done:
            return
        reply = receive()
        if type(reply) != list or len(reply)!=3 or any(type(x)!=int or not 0<=x<8 for x in reply):
            raise ValueError("invalid reply")
        filtering += sum(sizes)
        pools = [[j for j in p if tables[j][action]==v] for p,v in zip(pools,reply)]


if __name__ == "__main__":
    data = Path("public.bin").read_bytes()
    if len(data)!=N*512:
        raise ValueError("invalid catalogue")
    rules = tuple(data[i:i+512] for i in range(0,len(data),512))
    while (seed := receive()) is not None:
        if type(seed)!=int or not (seed==0 or 7100<=seed<=7115):
            raise ValueError("invalid policy")
        solve(rules,seed)
