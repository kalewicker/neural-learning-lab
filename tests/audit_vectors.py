"""Rebuild the vector panel independently of the project DSL and profiler."""
import itertools
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path


def enumerate_costs(domain):
    costs = {bytes(t):1 for t in zip(*domain)}
    costs.update({bytes([i])*512:1 for i in range(8)})
    for depth in (1,2):
        previous = costs.copy()
        for a in previous:
            t = bytes((v>>2)|((v<<1)&7) for v in a)
            costs[t] = min(costs.get(t,100), previous[a]+1)
            for b in previous:
                for op in (int.__add__,int.__xor__,int.__sub__):
                    t = bytes(op(x,y)&7 for x,y in zip(a,b))
                    costs[t] = min(costs.get(t,100), previous[a]+previous[b]+1)
    return previous,costs


def check_panel(plans,domain,shallow,costs,tables):
    rng = random.Random(710)
    keys = [[a,b,c] for a,b in itertools.permutations(range(3),2) for c in range(1,8)]
    rng.shuffle(keys)
    def family(fn):
        return [bytes(fn((x[a]*2%8)+(x[a]//4),(x[b]+c)%8)%8 for x in domain)
                for a,b,c in keys]
    m,n = family(int.__xor__),family(int.__sub__)
    assert not set(m).intersection(n)
    deep = sorted(set(tables).difference(shallow,m,n))
    easy = sorted(t for t in shallow if t.count(t[0])<512)
    rng.shuffle(deep)
    rng.shuffle(easy)
    groups = ["source_M","familiar_M","withheld_N","plain","shallow"]
    assert len(plans)==80
    tasks = []
    for i,p in enumerate(plans):
        assert p["group"]==groups[i//16] and p["task"]==i
        assert len(p["ids"])==3 and all(0<=j<len(tables) for j in p["ids"])
        task = tuple(tables[j] for j in p["ids"])
        if i<48:
            k = i if i<32 else i-16
            assert p["binding"]==keys[k]
            assert task[0]==(m if i<32 else n)[k]
            assert task[1:]==tuple(deep[2*k:2*k+2])
            assert costs[task[0]]==6 and p["gain"]==2
        else:
            start = 3*(i%16)
            pool = deep[64:] if i<64 else easy
            assert task==tuple(pool[start:start+3])
            assert p["binding"] is None and p["gain"]==0
        assert p["nodes"]==1+sum(costs[t] for t in task)
        tasks.append(task)
    assert len(set(tasks))==80
    assert not set(itertools.chain(*tasks[:16])).intersection(itertools.chain(*tasks[16:]))
    vectors = [list(zip(*t)) for t in tasks]
    for i,v in enumerate(vectors):
        nearest = min(512-sum(a==b for a,b in zip(v,u))
                      for j,u in enumerate(vectors[:16]) if i!=j)
        assert nearest==plans[i]["nearest"] and nearest>=32


def audit(path):
    domain = list(itertools.product(range(8),repeat=3))
    shallow,costs = enumerate_costs(domain)
    tables = sorted(costs)
    assert len(shallow)==86 and len(tables)==3971
    manifest = json.loads((path/"manifest.json").read_text())
    plans = manifest["tasks"]
    check_panel(plans,domain,shallow,costs,tables)
    seeds = list(range(7100,7116))
    assert manifest["orders"]==seeds
    rows = iter(map(json.loads,(path/"rows.jsonl").read_text().splitlines()))
    scalar = []
    for seed in seeds:
        order = list(range(512))
        random.Random(seed).shuffle(order)
        pools = [list(range(len(tables)))]
        sizes = [[len(tables)]*len(tables)]
        for x in order[:32]:
            v = [1]*len(tables)
            refined = []
            for pool in pools:
                buckets = defaultdict(list)
                for j in pool:
                    buckets[tables[j][x]].append(j)
                for group in buckets.values():
                    if len(group)>1:
                        refined.append(group)
                        for j in group:
                            v[j] = len(group)
            pools = refined
            sizes.append(v)
        unique = {t for j,t in enumerate(tables) if sizes[5][j]==1}
        scalar.append([len(unique.intersection(shallow)),len(unique.difference(shallow))])
        for p in plans:
            counts = [math.prod(s[j] for j in p["ids"]) for s in sizes]
            first = counts.index(1) if 1 in counts else None
            cost = first if first is not None else 32
            expected = dict(seed=seed,task=p["task"],first=first,cost=cost,
                            reads=sum(s[j] for s in sizes[:cost] for j in p["ids"]),
                            counts={str(q):counts[q] for q in (0,1,2,3,4,5,8,10,16,32)})
            assert next(rows)==expected, (seed,p["task"])
    assert next(rows,None) is None
    assert json.loads((path/"scalar.json").read_text())==scalar
    print("Verified 80 tasks, split distances, motif costs, 16 orders and 1,280 profiles.")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("audit requires assertions enabled")
    audit(Path(sys.argv[1]))
