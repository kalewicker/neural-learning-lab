"""Screen on a public prefix and vote only after exact suffix equality."""
import json
import random
import sys
from functools import lru_cache

from e07_worker import INPUTS,compile_tree,expression
from e07e_worker import batch,discover
from e07f_worker import nominate

ORDER = list(range(len(INPUTS)))
random.Random(9071).shuffle(ORDER)
POINTS = tuple(INPUTS[i] for i in ORDER)
WIDTH = 8


class Screen:
    def __init__(self,entries):
        self.buckets = {}
        self.cache = {}
        for rank,(length,_,_,fn,meta) in enumerate(entries):
            if length==6 and meta:
                key = bytes(map(fn,POINTS[:WIDTH]))
                self.buckets.setdefault(key,[]).append((rank,meta[0],fn))

    def lookup(self,outputs,stats,touched):
        if len(outputs)!=len(POINTS):
            raise ValueError("incomplete table")
        suffix = outputs[WIDTH:]
        matches = {}
        for rank,body,fn in self.buckets.get(outputs[:WIDTH],()):
            touched.add(rank)
            stats["survivors"] += 1
            if rank not in self.cache:
                self.cache[rank] = bytes(map(fn,POINTS[WIDTH:]))
                stats["fills"].append(rank)
            if self.cache[rank]==suffix:
                matches.setdefault(body,rank)
            else:
                stats["collisions"] += 1
        return matches


@lru_cache(maxsize=1)
def screen():
    from e07e_worker import ordered
    return Screen(ordered([],"original"))


def acquire(tapes):
    base,entries = batch([],tapes,"original")
    index = screen()
    stats = dict(survivors=0,collisions=0,fills=[])
    touched = set()
    groups = {}
    visits = 0
    for i,row in enumerate(base["rows"][:16]):
        ok,ids,_,_ = row["trace"][-1]
        if not ok:
            continue
        for j,k in enumerate(ids):
            _,size,_,fn,meta = entries[k]
            if meta:
                visits += size*len(POINTS)
                for p,alias in index.lookup(bytes(map(fn,POINTS)),stats,touched).items():
                    groups.setdefault(p,[]).append([i,j,k,alias])
    proposal = nominate(groups)
    trial,accepted = None,[]
    if proposal:
        generic = compile_tree(expression(proposal,(8,9,10)))
        for _,_,k,alias in groups[proposal]:
            fn = entries[k][3]
            binding = entries[alias][4][1]
            for x in INPUTS:
                if fn(x)!=generic(tuple(i if i<8 else x[i-8] for i in binding)):
                    raise ValueError("invalid rewrite")
            visits += (entries[k][1]+6)*len(INPUTS)
        trial,_ = batch([proposal],tapes[16:],"original")
        a,b = base["rows"][16:],trial["rows"]
        if all(r["trace"][-1][0] for r in a+b) and sum(r["nodes"] for r in b)<=sum(r["nodes"] for r in a):
            accepted.append(proposal)
    return dict(base=base,groups=groups,proposal=proposal,trial=trial,accepted=accepted,
                visits=visits,touched=len(touched),**stats)


if __name__=="__main__":
    for line in sys.stdin:
        cfg = json.loads(line)
        result = acquire(cfg["tapes"]) if cfg["policy"]=="acquire" else discover(**cfg)
        print(json.dumps(result),flush=True)
