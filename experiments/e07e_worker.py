"""Public solver with a stable length-six intervention during induction only."""
import json
import sys
from functools import lru_cache

from e07_worker import INPUTS, additions, base, compile_tree, cost, expression, signature, solve
from e07b_worker import gains


@lru_cache(None)
def first_tables(body):
    entries = base() if body is None else additions(body,1)
    tables = {}
    for i,(length,_,_,fn,meta) in enumerate(entries):
        if length==6 and meta:
            tables.setdefault(bytes(map(fn,INPUTS)),i)
    return tables


def ordered(lib,policy):
    entries = base().copy()
    for slot,p in enumerate(lib,1):
        entries.extend(additions(p,slot))
    if policy=="swap":
        # Pre-sort primitive cores precede calls. The exchanged rows have equal length.
        primitive = first_tables(None)
        for table,j in first_tables(lib[0]).items():
            if table in primitive:
                i,k = primitive[table],len(base())+j
                entries[i],entries[k] = entries[k],entries[i]
    if policy=="priority":
        entries.sort(key=lambda r:(r[0],-int(r[0]==6 and r[2]==1)))
    else:
        entries.sort(key=lambda r:r[0])
    return entries


def batch(lib,tapes,policy):
    entries = ordered(lib,policy)
    definition = sum(map(cost,lib))
    rows = []
    for tape in tapes:
        row = solve(entries,lib,1000000-definition+6*len(lib),tape)
        row["nodes"] += definition-6*len(lib)
        rows.append(row)
    return dict(rows=rows),entries


def discover(lib,tapes,policy):
    if policy not in ("original","swap","priority"):
        raise ValueError(policy)
    # A new trial slot in an initially empty library is never promoted.
    order = policy if lib else "original"
    initial,entries = batch(lib,tapes,order)
    groups = {}
    for i,row in enumerate(initial["rows"][:16]):
        ok,ids,_,_ = row["trace"][-1]
        if not ok:
            continue
        for j,k in enumerate(ids):
            length,_,slot,_,meta = entries[k]
            if meta and all(signature(meta[0])!=signature(o) for o in lib):
                p,b = meta
                groups.setdefault(p,[]).append([i,j,k,slot,length,b])
    ranked = []
    for p,hits in groups.items():
        gain = gains(p,hits)["primitive"]
        if gain>0 and len({h[0] for h in hits})>=3:
            ranked.append((-gain,p))
    tested,accepted,candidates = [],[],{}
    if ranked:
        negative,p = min(ranked)
        tested.append(p)
        hits = groups[p]
        generic = compile_tree(expression(p,(8,9,10)))
        for _,_,k,_,_,binding in hits:
            fn = entries[k][3]
            for x in INPUTS:
                if fn(x)!=generic(tuple(i if i<8 else x[i-8] for i in binding)):
                    raise ValueError("rewrite")
        trial,_ = batch(lib+[p],tapes[16:],order)
        a,b = initial["rows"][16:],trial["rows"]
        if all(r["trace"][-1][0] for r in a+b) and sum(r["nodes"] for r in b)<=sum(r["nodes"] for r in a):
            accepted.append(p)
        candidates[p] = dict(support=hits,verification=len(hits)*1024*cost(p),trial=trial,primitive=-negative)
    return dict(base=initial,candidates=candidates,choices=dict(primitive=dict(tested=tested,accepted=accepted)))


if __name__=="__main__":
    for line in sys.stdin:
        print(json.dumps(discover(**json.loads(line))),flush=True)
