"""Standalone selective acquisition. Only a chosen multiple branch builds the index."""
import json
import sys

from e07_worker import INPUTS,compile_tree,expression
from e07b_worker import gains
from e07e_worker import batch
from e07f_worker import core_index,nominate


def route(leader,runner):
    if leader<=2 or (leader>=8 and leader>2*runner):
        return "single"
    return "multiple"


def acquire(tapes):
    base,entries = batch([],tapes,"original")
    groups = {}
    inspections = 0
    for i,row in enumerate(base["rows"][:16]):
        ok,ids,_,_ = row["trace"][-1]
        if ok:
            for j,k in enumerate(ids):
                inspections += 1
                meta = entries[k][4]
                if meta:
                    groups.setdefault(meta[0],[]).append([i,j,k,k])
    counts = sorted((len({v[0] for v in h}) for h in groups.values()),reverse=True)
    leader,runner = (counts+[0,0])[:2]
    branch = route(leader,runner)
    visits = 0
    if branch=="multiple":
        index = core_index()
        alternatives = {}
        for hits in groups.values():
            for i,j,k,_ in hits:
                _,size,_,fn,_ = entries[k]
                visits += size*len(INPUTS)
                for q,rank in index.get(bytes(map(fn,INPUTS)),{}).items():
                    alternatives.setdefault(q,[]).append([i,j,k,rank])
        groups = alternatives
        proposal = nominate(groups)
    else:
        ranking = []
        for q,h in groups.items():
            gain = gains(q,[[i,j,k,0,entries[k][0]] for i,j,k,_ in h])["primitive"]
            if gain>0 and len({v[0] for v in h})>=3:
                ranking.append((-gain,q))
        proposal = min(ranking)[1] if ranking else None
    trial,accepted = None,[]
    if proposal:
        generic = compile_tree(expression(proposal,(8,9,10)))
        for _,_,k,rank in groups[proposal]:
            fn = entries[k][3]
            binding = entries[rank][4][1]
            for x in INPUTS:
                if fn(x)!=generic(tuple(i if i<8 else x[i-8] for i in binding)):
                    raise ValueError("rewrite")
            visits += (entries[k][1]+entries[rank][1])*len(INPUTS)
        trial,_ = batch([proposal],tapes[16:],"original")
        a,b = base["rows"][16:],trial["rows"]
        if all(r["trace"][-1][0] for r in a+b) and sum(r["nodes"] for r in b)<=sum(r["nodes"] for r in a):
            accepted.append(proposal)
    return dict(base=base,trial=trial,accepted=accepted,proposal=proposal,visits=visits,
                leader=leader,runner=runner,branch=branch,inspections=inspections,
                builds=core_index.cache_info().misses)


if __name__=="__main__":
    for line in sys.stdin:
        print(json.dumps(acquire(json.loads(line))),flush=True)
