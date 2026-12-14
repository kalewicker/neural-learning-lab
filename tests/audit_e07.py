"""Independent table reconstruction of the E07 curriculum, search and mediation forks."""
import hashlib
import itertools
import json
import random
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from audit_e04 import scalar_trace,endpoint,rot
from audit_e05 import dataset

DOMAIN = np.indices((8,8,8)).reshape(3,-1).astype("u1")
ARGS = np.vstack([np.repeat(np.arange(8,dtype="u1"),512).reshape(8,512),DOMAIN])
BIND = [v for v in itertools.product(range(11),repeat=3)
        if len(set(v))==3 and sum(i>=8 for i in v)==2]
CORES = sorted({"".join(p) for op in itertools.product("asx",repeat=2)
                for p in itertools.permutations((*op,"r","?","?","?"))
                if all(1+sum(1 if t in "asx" else -1 if t=="?" else 0 for t in p[:i])>0
                       for i in range(1,6))})
M,U = "xr?a??","sr?a??"
T,V = "n"+M,"n"+U


def evaluate(p,inputs):
    stack = []
    variables = list(inputs)
    for c in reversed(p):
        if c=="?":
            stack.append(variables.pop())
        elif c=="r":
            stack.append(rot(stack.pop()))
        elif c=="n":
            stack.append(np.negative(stack.pop())&7)
        else:
            stack.append({"a":np.add,"s":np.subtract,"x":np.bitwise_xor}[c](stack.pop(),stack.pop())&7)
    assert len(stack)==1 and not variables
    return stack[0]


@lru_cache(None)
def sig(p):
    return min(evaluate(p,perm).tobytes() for perm in itertools.permutations(DOMAIN))


def family(shallow,train):
    assert len(BIND)==144 and len(CORES)==90
    seen = {v.tobytes() for batch in train.values() for t in batch for v in t}
    keys = [(a,b,k) for a,b in itertools.permutations((8,9,10),2) for k in range(1,8)]
    random.Random(710).shuffle(keys)
    bindings = keys[:16]+keys[32:40]
    def build(k):
        a,b,c = ARGS[list(k)]
        return np.negative(rot(a)^((b+c)&7))&7
    b = [build(k) for k in bindings]
    c = [rot(build(k)) for k in keys[16:32]]
    reserved = seen|{x.tobytes() for x in b+c}
    bg = [t for t in sorted(shallow) if len(set(t))>1 and t not in reserved]
    random.Random(7700).shuffle(bg)
    pool = CORES.copy()
    random.Random(7701).shuffle(pool)
    d = []
    for p in pool:
        if sig(p) in (sig(M),sig(U)):
            continue
        t = evaluate("n"+p,ARGS[list(bindings[len(d)])])
        if t.tobytes() not in reserved|set(bg):
            d.append(t)
            reserved.add(t.tobytes())
        if len(d)==24:
            break
    def pack(first,backgrounds):
        it = itertools.cycle(backgrounds)
        return [np.vstack([v,np.frombuffer(next(it),"u1"),np.frombuffer(next(it),"u1")]) for v in first]
    result = dict(B=pack(b,bg[:48]),D=pack(d,bg[:48]),C=pack(c,bg[48:]))
    assert len(d)==24
    all_tasks = sum(result.values(),[])
    assert len(set(t.tobytes() for t in all_tasks))==64
    assert not seen.intersection(v.tobytes() for t in all_tasks for v in t)
    assert not {v.tobytes() for t in result["C"] for v in t}.intersection(
        v.tobytes() for t in result["B"]+result["D"] for v in t)
    for batch in result.values():
        assert min(np.any(a!=b,axis=0).sum() for a,b in itertools.combinations(batch,2))>=32
    return result


def cost(p):
    return sum(2 if c=="n" else 1 for c in p)


@lru_cache(1)
def block(cores):
    table = []
    meta = []
    inputs = ARGS[np.array(BIND).T]
    for p in cores:
        for w in ("","r","n","rn","nr"):
            table.append(evaluate(w+p,inputs))
            meta.extend((w+p,k,cost(w)) for k in BIND)
    return np.vstack(table),meta


def grammar(shallow,lib):
    base,meta = block(tuple(CORES))
    data = [np.array([list(t) for t in sorted(shallow)],dtype="u1"),base]
    info = [(shallow[t],shallow[t],0,None,None) for t in sorted(shallow)]
    info += [(6+w,6+w,0,p,b) for p,b,w in meta]
    inputs = ARGS[np.array(BIND).T]
    for slot,p in enumerate(lib,1):
        for w in ("","r","n","rn","nr"):
            data.append(evaluate(w+p,inputs))
            info.extend((4+cost(w),cost(w+p),slot,w+p,b) for b in BIND)
    order = sorted(range(len(info)),key=lambda i:info[i][0])
    return np.vstack(data)[order],[info[i] for i in order]


def verify(batch,targets,seed,lib,shallow,budgets,*,reorder=None):
    data,info = grammar(shallow,lib)
    if reorder is not None:
        data,info = reorder(data,info)
    nodes = np.array([r[1] for r in info])
    slots = np.array([r[2] for r in info])
    definition = sum(map(cost,lib))
    order = list(range(512))
    random.Random(seed).shuffle(order)
    assert len(batch["rows"])==len(targets)
    results = []
    hits = defaultdict(list)
    for i,(row,t,budget) in enumerate(zip(batch["rows"],targets,budgets)):
        traces = []
        for j,y in enumerate(t):
            stop = 86 if j>0 else len(data)
            traces.append([scalar_trace(data[:stop],nodes[:stop],(slots[:stop]==slot).astype(int),
                                        order[:budget],y,1000000-definition)[:budget+1]
                           for slot in range(1,max(1,len(lib))+1)])
        assert len(row["trace"])==min(len(tr[0]) for tr in traces)
        prev = [0]*3
        full,unseen,work = [],[],[]
        for q,(ok,ids,visits,calls) in enumerate(row["trace"]):
            fail = next((j for j,tr in enumerate(traces) if not tr[0][q][0]),3)
            assert ok==(fail==3)
            at = [q if j<=fail else q-1 for j in range(3)]
            assert ids==[tr[0][s][1] for tr,s in zip(traces,at)]
            assert visits==[tr[0][s][2] for tr,s in zip(traces,at)]
            assert calls==[sum(tr[k][s][3] for tr,s in zip(traces,at)) for k in range(len(lib))]
            if ok:
                prev = ids
            matches = (data[prev]==t).all(axis=0)
            full.append(int(matches.sum()))
            unseen.append(float(matches[order[q:]].mean()))
            work.append(sum(visits)+definition)
        assert work[-1]==row["nodes"]
        if i<16 and ok:
            for j,idx in enumerate(ids):
                n,_,slot,p,b = info[idx]
                if p and all(sig(p)!=sig(o) for o in lib):
                    hits[p].append([i,j,idx,slot,n,list(b)])
        for curve in (full,unseen):
            curve.extend([curve[-1]]*(budget+1-len(curve)))
        metrics = endpoint(full) if budget==32 else {}
        first = next((k for k,v in enumerate(full) if v==512),None)
        metrics.update(cost=budget if first is None else first,final=full[-1]==512,full=full,unseen=unseen,
                       unseen_auc=float(np.trapezoid(unseen)/budget),nodes=work[-1],
                       exact_work=work[first] if first is not None else 3000000,
                       calls=calls,selected=[int(slots[k]) for k in prev],limited=not ok,cpu=row["cpu"])
        results.append(metrics)
    return results,hits


def check_b(record,targets,shallow):
    lib,seed,budget = (record[k] for k in ("lib","seed","budget"))
    rows,hits = verify(record["base"],targets,seed,lib,shallow,[budget]*16+[32]*8)
    ranking = []
    for p,support in hits.items():
        gain = sum(v[4]-4 for v in support)-cost(p)-1
        if gain>0 and len(set(v[0] for v in support))>=3:
            ranking.append((-gain,p))
    accepted,trial,verify_work,parents = [],[],0,0
    if ranking:
        neg,p = min(ranking)
        verify_work = len(hits[p])*1024*cost(p)
        assert record["proposal"]==dict(body=p,digest=hashlib.sha256(p.encode()).hexdigest(),
            gain=-neg,support=hits[p],verification=verify_work)
        parents = len({i for i,j,k,s,n,b in hits[p] if s and sig(lib[s-1])==sig(M)})
        trial,_ = verify(record["trial"],targets[16:],seed,lib+[p],shallow,[32]*8)
        if not any(r["limited"] for r in trial+rows[16:]) and sum(r["nodes"] for r in trial)<=sum(
                r["nodes"] for r in rows[16:]):
            accepted = [p]
    else:
        assert record["proposal"] is None and record["trial"] is None
    assert accepted==record["accepted"]
    return dict(seed=seed,budget=budget,name=record["name"],lib=lib,accepted=accepted,
                proposal=record["proposal"],m2=bool(accepted and sig(accepted[0])==sig(T)),
                parents=parents,rows=rows,verification=verify_work,mining=record["mining"],
                trial=sum(r["nodes"] for r in trial),trial_cpu=sum(r["cpu"] for r in trial))


def audit(panel,prior,out):
    m = json.loads((out/"manifest.json").read_text())
    for f,h in m["hashes"].items():
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h
    assert m["mode"] in ("panel","smoke")
    seeds,count = ([7100],8) if m["mode"]=="smoke" else (list(range(7100,7105)),16)
    assert (seeds,count)==(m["seeds"],m["count"])
    source = (prior/"training.jsonl").read_bytes()
    assert hashlib.sha256(source).hexdigest()==m["prior"]
    a = {(r["seed"],r["source"]):r for r in map(json.loads,source.splitlines())}
    shallow,_,train = dataset(panel,m)
    tasks = family(shallow,train)
    def encode(t):
        return {"?":"?","rotl1":"r","xor":"x","sub":"s","add":"a"}[t[0]]+"".join(map(encode,t[1:]))
    assignments = {}
    b_rows = []
    stream = map(json.loads,(out/"b.jsonl").read_text().splitlines())
    for seed,budget in itertools.product(seeds,(4,32)):
        source_a = a[seed,"M"]
        lib = list(map(encode,source_a["accepted"]))
        absent = list(map(encode,a[seed,"D"]["accepted"]))
        assert all(sig(p)==sig(M) for p in lib)
        if lib:
            assert len({v[0] for v in source_a["proposal"]["support"]})>=3
        pair = [("access",lib),("deprived",[U])]
        random.Random(seed+17000+budget).shuffle(pair)
        for name,enabled in pair+[("intact",lib+[U]),("absent",absent),("diverse",lib)]:
            r = next(stream)
            assert (r["seed"],r["budget"],r["name"],r["lib"])==(seed,budget,name,enabled)
            if name in ("deprived","absent"):
                assert all(sig(p)!=sig(M) for p in enabled)
            result = check_b(r,tasks["D" if name=="diverse" else "B"],shallow)
            b_rows.append(result)
            learned = result["accepted"]
            other = [] if result["m2"] else learned
            for fork,expected in dict(native=lib+learned,transplant=lib+learned+[V],
                                      remove=lib+other+[V],sham=lib+learned,rescue=lib+other+[T,V]).items():
                if fork=="remove":
                    assert all(sig(p)!=sig(T) for p in expected)
                assignments[seed,budget,name,fork] = expected
    assert next(stream,None) is None
    seen = set()
    n = 0
    with (out/"c.jsonl").open() as stream,(out/"analysis.tmp").open("w") as log:
        for line in stream:
            batch = json.loads(line)
            seed,lib = batch["seed"],batch["lib"]
            key = seed,tuple(lib)
            assert key not in seen and batch["links"]
            seen.add(key)
            rows,_ = verify(batch,tasks["C"][:count],seed,lib,shallow,[32]*count)
            for budget,name,fork in batch["links"]:
                assert assignments.pop((seed,budget,name,fork))==lib
                for i,row in enumerate(rows):
                    slot = row["selected"][0]
                    use = bool(slot and sig(lib[slot-1])==sig(T))
                    print(json.dumps(dict(seed=seed,budget=budget,name=name,fork=fork,task=i,lib=lib,
                                          used_m2=use,**row)),file=log)
                    n += 1
    assert not assignments and n==m["expected"]==50*count*len(seeds)
    (out/"induction.json").write_text(json.dumps(b_rows))
    (out/"analysis.tmp").replace(out/"analysis.jsonl")
    print("Verified",len(b_rows),"B clones,",len(seen)*count,"physical C paths and",n,"assignments.")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    audit(*map(Path,sys.argv[1:]))
