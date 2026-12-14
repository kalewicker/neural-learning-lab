"""Mine alternatives from public program predictions, never private targets."""
import json
import sys
from functools import lru_cache

from e07e_worker import batch,discover,ordered
from e07_worker import INPUTS,compile_tree,expression


@lru_cache(maxsize=1)
def core_index():
    tables = {}
    for k,(length,_,_,fn,meta) in enumerate(ordered([],"original")):
        if length==6 and meta:
            tables.setdefault(bytes(map(fn,INPUTS)),{}).setdefault(meta[0],k)
    return tables


def nominate(groups):
    ranked = [(7-2*len(votes),p) for p,votes in groups.items()
              if len(votes)>=4 and len({v[0] for v in votes})>=3]
    return min(ranked)[1] if ranked else None


def acquire(tapes):
    single = discover([],tapes,"original")
    entries = ordered([],"original")
    index = core_index()
    groups = {}
    visits = 0
    for i,row in enumerate(single["base"]["rows"][:16]):
        ok,ids,_,_ = row["trace"][-1]
        if not ok:
            continue
        for j,k in enumerate(ids):
            _,size,_,fn,meta = entries[k]
            if meta:
                visits += size*len(INPUTS)
                for p,alias in index.get(bytes(map(fn,INPUTS)),{}).items():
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
                    raise ValueError("invalid equivalent rewrite")
            visits += (entries[k][1]+6)*len(INPUTS)
        trial,_ = batch([proposal],tapes[16:],"original")
        a,b = single["base"]["rows"][16:],trial["rows"]
        if all(r["trace"][-1][0] for r in a+b) and sum(r["nodes"] for r in b)<=sum(r["nodes"] for r in a):
            accepted.append(proposal)
    return dict(single=single,multiple=dict(groups=groups,proposal=proposal,trial=trial,
                                            accepted=accepted,visits=visits))


if __name__=="__main__":
    for line in sys.stdin:
        cfg = json.loads(line)
        result = acquire(cfg["tapes"]) if cfg["policy"]=="acquire" else discover(**cfg)
        print(json.dumps(result),flush=True)
