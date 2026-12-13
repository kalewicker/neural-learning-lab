"""Three consolidation policies over one observable search trace."""
import json
import sys

from e07_worker import INPUTS, batch, compile_tree, cost, expression, signature


def gains(body,hits):
    d = cost(body)
    return dict(actual=sum(h[4]-4 for h in hits)-d-1,
                primitive=len(hits)*(d-4)-d-1)


def choose(candidates):
    decisions = {}
    for rule in ("actual","primitive","utility"):
        if rule=="utility":
            tested = sorted(candidates)
        else:
            ranked = [(-v[rule],p) for p,v in candidates.items() if v[rule]>0]
            tested = [min(ranked)[1]] if ranked else []
        valid = [(-candidates[p]["saving"],p) for p in tested
                 if candidates[p]["saving"] is not None and candidates[p]["saving"]>=int(rule=="utility")]
        decisions[rule] = dict(tested=tested,accepted=[min(valid)[1]] if valid else [])
    return decisions


def discover(lib,tapes):
    base,entries = batch(lib,tapes)
    groups = {}
    for i,row in enumerate(base["rows"][:16]):
        ok,ids,_,_ = row["trace"][-1]
        if ok:
            for j,k in enumerate(ids):
                length,_,slot,_,meta = entries[k]
                if meta and all(signature(meta[0])!=signature(o) for o in lib):
                    p,b = meta
                    groups.setdefault(p,[]).append([i,j,k,slot,length,b])
    candidates = {}
    for p,hits in groups.items():
        if len({h[0] for h in hits})<3:
            continue
        generic = compile_tree(expression(p,(8,9,10)))
        for _,_,k,_,_,b in hits:
            fn = entries[k][3]
            for x in INPUTS:
                if fn(x)!=generic(tuple(i if i<8 else x[i-8] for i in b)):
                    raise ValueError("rewrite")
        trial,_ = batch(lib+[p],tapes[16:])
        a,b = base["rows"][16:],trial["rows"]
        saving = None
        if all(r["trace"][-1][0] for r in a+b):
            saving = sum(r["nodes"] for r in a)-sum(r["nodes"] for r in b)
        candidates[p] = dict(support=hits,verification=len(hits)*1024*cost(p),
                             trial=trial,saving=saving,**gains(p,hits))
    return dict(base=base,candidates=candidates,choices=choose(candidates))


if __name__=="__main__":
    for line in sys.stdin:
        print(json.dumps(discover(**json.loads(line))),flush=True)
