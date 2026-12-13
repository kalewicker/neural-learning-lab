"""Public bounded expression solver. Only flattened prefix expressions persist."""
import hashlib
import itertools
import json
import sys
import time
from functools import lru_cache

from dnl.dsl import INPUTS, catalogue
from e05_worker import compile_tree, size, solve, tree

CONTEXTS = ("","r","n","rn","nr")
BIND = sorted({p for a,b in itertools.permutations(range(3),2) for c in range(8)
               for p in itertools.permutations((8+a,8+b,c))})


@lru_cache(None)
def patterns(leaves,rots):
    out = ["?"] if (leaves,rots)==(1,0) else []
    if rots:
        out += ["r"+s for s in patterns(leaves,rots-1)]
    for n in range(1,leaves):
        for k in range(rots+1):
            out.extend(op+l+r for op in "asx" for l in patterns(n,k)
                       for r in patterns(leaves-n,rots-k))
    return sorted(out)


def cost(p):
    return len(p)+p.count("n")


def expression(p,binding):
    tokens = iter(p)
    args = iter(binding)
    def read():
        op = next(tokens)
        if op=="?":
            v = next(args)
            return (str(v) if v<8 else f"x{v-8}",)
        if op=="r":
            return ("rotl1",read())
        if op=="n":
            return ("sub",("0",),read())
        return ({"a":"add","s":"sub","x":"xor"}[op],read(),read())
    t = read()
    if list(tokens) or list(args):
        raise ValueError("bad prefix")
    return t


@lru_cache(None)
def signature(p):
    return min(bytes(map(compile_tree(expression(p,b)),INPUTS))
               for b in itertools.permutations((8,9,10)))


def additions(core,slot):
    for w in CONTEXTS:
        p = w+core
        encoded = cost(w)+(4 if slot else cost(core))
        for b in BIND:
            yield (encoded,cost(p),slot,compile_tree(expression(p,b)),(p,b))


@lru_cache(None)
def base():
    rows = [(size(tree(e)),size(tree(e)),0,compile_tree(tree(e)),None) for _,e in catalogue()]
    for p in patterns(3,1):
        rows.extend(additions(p,0))
    return rows


def batch(lib,tapes):
    start = time.process_time_ns()
    entries = base().copy()
    for slot,p in enumerate(lib,1):
        entries.extend(additions(p,slot))
    entries.sort(key=lambda row:row[0])
    setup = time.process_time_ns()-start
    # E05 solve already reserves six nodes per definition.
    definition = sum(map(cost,lib))
    rows = []
    for tape in tapes:
        row = solve(entries,lib,1000000-definition+6*len(lib),tape)
        row["nodes"] += definition-6*len(lib)
        rows.append(row)
    return dict(rows=rows,setup=setup),entries


def discover(lib,tapes):
    base_run,entries = batch(lib,tapes)
    start = time.process_time_ns()
    groups = {}
    for i,row in enumerate(base_run["rows"][:16]):
        ok,ids,_,_ = row["trace"][-1]
        if not ok:
            continue
        for j,k in enumerate(ids):
            length,_,slot,_,meta = entries[k]
            if meta:
                p,b = meta
                if all(signature(p)!=signature(other) for other in lib):
                    groups.setdefault(p,[]).append([i,j,k,slot,length,b])
    ranked = []
    for p,hits in groups.items():
        gain = sum(h[4]-4 for h in hits)-cost(p)-1
        if gain>0 and len({h[0] for h in hits})>=3:
            ranked.append((-gain,p))
    proposal = None
    trial = None
    accepted = []
    if ranked:
        neg,p = min(ranked)
        generic = compile_tree(expression(p,(8,9,10)))
        for _,_,k,_,_,b in groups[p]:
            fn = entries[k][3]
            for x in INPUTS:
                args = tuple(i if i<8 else x[i-8] for i in b)
                if fn(x)!=generic(args):
                    raise ValueError("rewrite")
        proposal = dict(body=p,digest=hashlib.sha256(p.encode()).hexdigest(),
                        gain=-neg,support=groups[p],verification=len(groups[p])*1024*cost(p))
    mining = time.process_time_ns()-start
    if proposal:
        trial,_ = batch(lib+[p],tapes[16:])
        a,b = base_run["rows"][16:],trial["rows"]
        if all(r["trace"][-1][0] for r in a+b) and sum(r["nodes"] for r in b)<=sum(r["nodes"] for r in a):
            accepted = [p]
    return dict(base=base_run,proposal=proposal,trial=trial,accepted=accepted,mining=mining)


if __name__=="__main__":
    for line in sys.stdin:
        cfg = json.loads(line)
        result = discover(**cfg) if sys.argv[1]=="train" else batch(**cfg)[0]
        print(json.dumps(result),flush=True)
