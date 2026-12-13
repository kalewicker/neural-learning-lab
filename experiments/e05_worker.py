"""Generic scalar subtree discovery and replay. No private generator or oracle imports."""
import hashlib
import itertools
import json
import operator
import sys
import time
from functools import lru_cache

from dnl.dsl import INPUTS, catalogue, vector

OPS = {"add": operator.add, "sub": operator.sub, "xor": operator.xor}
ROT = "rotl1"


def tree(e):
    return (e.op, *map(tree,e.args))


def size(t):
    return 1+sum(size(c) for c in t[1:])


def compile_tree(t, args=()):
    if t[0]=="?":
        return next(args)
    if len(t)==1:
        if t[0].startswith("x"):
            return operator.itemgetter(int(t[0][1]))
        return lambda x,n=int(t[0]):n
    a = compile_tree(t[1],args)
    if t[0]==ROT:
        def rotate(x):
            v = a(x)
            return (v*2)%8+v//4
        return rotate
    b = compile_tree(t[2],args)
    fn = OPS[t[0]]
    return lambda x: fn(a(x),b(x))&7


def canonical(t):
    if len(t)==1:
        return ("?",),[t]
    children = [canonical(c) for c in t[1:]]
    if t[0] in ("add","xor"):
        children.sort(key=lambda p:(size(p[0]),p[0]))
    return (t[0],*(p for p,_ in children)),sum((args for _,args in children),[])


def fragments(t):
    if size(t)==6:
        p,args = canonical(t)
        if len(args)==3:
            yield p,args,t
    for c in t[1:]:
        yield from fragments(c)


def primitive():
    base = [tree(e) for _,e in catalogue()]
    raw = base+[(ROT,t) for t in base]
    for op in OPS:
        raw.extend((op,a,b) for i,a in enumerate(base) for j,b in enumerate(base)
                   if op=="sub" or i<=j)
    return raw+[(ROT,t) for t in raw]


@lru_cache(maxsize=1)
def foundation():
    trees = primitive()
    return [(size(t),size(t),0,compile_tree(t),t) for t in trees]


def grammar(lib):
    entries = foundation().copy()
    leaves = [f for n,_,_,f,_ in entries[:86] if n==1]
    for idx,p in enumerate(lib,1):
        for wrap in (0,1):
            for args in itertools.product(leaves,repeat=3):
                fn = compile_tree((ROT,p) if wrap else p,iter(args))
                entries.append((4+wrap,6+wrap,idx,fn,None))
    return sorted(entries,key=lambda e:e[0])


def solve(entries,lib,cap,tape):
    start = time.process_time_ns()
    ids,work,calls = [0]*3,[0]*3,[0]*len(lib)
    xs,ys,trace = [],[],[[True,ids.copy(),work.copy(),calls.copy()]]
    for pair in tape:
        xs.append(vector(pair[0]))
        ys.append(vector(pair[1]))
        previous = ids.copy()
        ok = True
        for j in range(3):
            pos = len(xs)-1
            while True:
                _,cost,slot,fn,_ = entries[ids[j]]
                while pos<len(xs):
                    if work[j]+cost+6*len(lib)>cap:
                        ok = False
                        break
                    work[j] += cost
                    if slot:
                        calls[slot-1] += 1
                    if fn(xs[pos])!=ys[pos][j]:
                        break
                    pos += 1
                if not ok or pos==len(xs):
                    break
                ids[j] += 1
                pos = 0
            if not ok:
                break
        trace.append([ok,ids.copy(),work.copy(),calls.copy()])
        if not ok:
            ids = previous
            break
    return dict(trace=trace,nodes=sum(work)+6*len(lib),cpu=time.process_time_ns()-start)


def mine(entries,rows):
    hits = {}
    for i,r in enumerate(rows):
        ok,indices,_,_ = r["trace"][-1]
        if ok:
            for j,k in enumerate(indices):
                for p,args,t in fragments(entries[k][-1]):
                    hits.setdefault(p,{})[i,j] = (args,t)
    ranked = []
    for p,support in hits.items():
        gain = 2*len(support)-7
        if gain>0 and len({i for i,j in support})>=3:
            ranked.append((-gain,p))
    if not ranked:
        return None
    neg,p = min(ranked)
    for args,t in hits[p].values():
        original = compile_tree(t)
        rewritten = compile_tree(p,map(compile_tree,args))
        if any(original(x)!=rewritten(x) for x in INPUTS):
            raise ValueError("rewrite disagreement")
    return dict(body=p,gain=-neg,support=list(hits[p]),verification=12*512*len(hits[p]),
                digest=hashlib.sha256(json.dumps(p).encode()).hexdigest())


def batch(lib,cap,tapes):
    start = time.process_time_ns()
    entries = grammar(lib)
    setup = time.process_time_ns()-start
    rows = [solve(entries,lib,cap,t) for t in tapes]
    return dict(setup=setup,rows=rows),entries


def discover(tapes):
    if len(tapes)!=24:
        raise ValueError("training denominator")
    base,entries = batch([],300000,tapes)
    start = time.process_time_ns()
    proposal = mine(entries,base["rows"][:16])
    mining = time.process_time_ns()-start
    accepted = []
    trial = None
    if proposal:
        lib = [proposal["body"]]
        trial,_ = batch(lib,300000,tapes[16:])
        a,b = base["rows"][16:],trial["rows"]
        if all(r["trace"][-1][0] for r in a+b) and sum(r["nodes"] for r in b)<=sum(r["nodes"] for r in a):
            accepted = lib
    return dict(base=base,mining=mining,proposal=proposal,trial=trial,accepted=accepted)


if __name__=="__main__":
    for line in sys.stdin:
        request = json.loads(line)
        result = discover(request["tapes"]) if sys.argv[1]=="train" else batch(**request)[0]
        print(json.dumps(result),flush=True)
