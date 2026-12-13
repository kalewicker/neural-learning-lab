"""Independent semantic verifier, production count checks, shared neural fitting replay."""
import hashlib
import itertools
import json
import os
import random
import sys
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np
from audit_e04 import grammar,endpoint
from audit_e05 import dataset,library,syntax,shape,walk
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from e06_guide import fit,probabilities,language

DOMAIN = list(itertools.product(range(8),repeat=3))
SYMBOLS = list("01234567")+["x0","x1","x2","rotl1","add","sub","xor","call"]


def codes(t,context=0):
    yield context*16+SYMBOLS.index(t[0])
    for j,c in enumerate(t[1:]):
        yield from codes(c,{"rotl1":1,"add":2,"sub":4,"xor":6,"call":8}[t[0]]+j)


def recode(t,body):
    if body and json.loads(json.dumps(shape(t)))==body:
        def args(node):
            if len(node)==1:
                return [node]
            children = list(node[1:])
            if node[0] in ("add","xor"):
                children.sort(key=lambda c:(len(list(walk(c))),shape(c)))
            return sum(map(args,children),[])
        return ("call",*args(t))
    return (t[0],*(recode(c,body) for c in t[1:]))


def prepare(primitive,shallow,trees,lib):
    data,nodes,calls = library(primitive,shallow,lib)
    expr = trees.copy()
    if lib:
        leaves = [x for x in trees if len(x)==1]
        extra = [("call",*a) for a in itertools.product(leaves,repeat=3)]
        expr += extra+[("rotl1",x) for x in extra]
        expr.sort(key=lambda x:len(list(walk(x))))
    features = [list(codes(t)) for t in expr]
    lengths = np.array(list(map(len,features)))
    return data,nodes,calls,lengths,np.array(list(itertools.chain.from_iterable(features))),np.r_[0,lengths.cumsum()[:-1]]


def check_model(info,cfg,trees,primitive,lang,xs):
    mode = cfg["mode"]
    if mode=="size":
        assert info["training"] is None
        return None
    log = info["training"]
    ids = cfg["teachers"]+random.Random(cfg["seed"]+12000).choices(range(len(trees)),k=216)
    labels = [list(codes(recode(trees[i],cfg["lib"][0] if cfg["lib"] else None))) for i in ids]
    assert ids==log["ids"] and labels==log["targets"]
    assert log["visits"]==int(primitive[1][ids].sum())*3
    assert log["ys"]==primitive[0][ids][:,xs].tolist()
    if mode in ("neural","shuffled"):
        return fit(mode,cfg["seed"],cfg["lib"],cfg["teachers"],lang[0],[DOMAIN[x] for x in xs])[0]
    counts = np.ones((11,16))
    for row in labels:
        for u in row:
            if mode=="global":
                counts[:,u%16] += 1
            else:
                counts[u//16,u%16] += 1
    if not cfg["lib"]:
        counts[:,-1] = 0
    return counts/counts.sum(axis=1,keepdims=True)


def rerank(prepared,p,inc):
    lengths,tokens,start = prepared[3:]
    penalty = -np.log(np.clip(p.reshape(-1),1e-300,1))
    scores = .65*lengths+np.add.reduceat(penalty[tokens],start)/lengths
    result = np.arange(len(scores))
    free = (result>inc)&(result%10!=9)
    result[free] = np.flatnonzero(free)[scores[free].argsort(kind="stable")]
    return result


def path(events,task,t,prepared,cfg,model,order,baseline):
    data,nodes,calls = prepared[:3]
    stream = []
    while True:
        item = json.loads(next(events))
        if isinstance(item,dict):
            break
        i,x,y = item
        assert i==task and y==t[:,x].tolist() and x not in stream
        stream.append(x)
    trace = item["trace"]
    assert len(stream)+1==len(trace)<=33 and item["cpu"]>=item["rank"]>=0
    assert stream[:3]==order[:3]
    ranks = [np.arange(len(data))]*3
    if model is not None:
        probs = probabilities(model,[DOMAIN[x] for x in stream[:3]],t[:,stream[:3]].T)
        ranks = [rerank(prepared,p,i) for p,i in zip(probs,trace[3][1])]
        assert trace[3][-1]==[hashlib.sha256(r.astype("<i4").tobytes()).hexdigest() for r in ranks]
    # A fixed suffix permutation never changes the first 3 incumbents.
    # Each candidate is visited until its first contradiction.
    support = data[:,stream]
    definition = 6*len(cfg["lib"])
    bound = 300000-definition
    ledgers = []
    for j,r in enumerate(ranks):
        match = support==t[j,stream]
        length = np.argmax(~match,axis=1)+1
        length[match.all(axis=1)] = 33
        n = length[r]
        costs = (nodes[r]*n).cumsum()
        used = (calls[r]*n).cumsum()
        ledger = []
        for q in range(len(trace)):
            k = int(np.argmax(n>q))
            work = (int(costs[k-1]) if k else 0)+q*int(nodes[r[k]])
            if work>bound:
                k = int(np.searchsorted(costs,bound,side="right"))
                prev = int(costs[k-1]) if k else 0
                extra = (bound-prev)//int(nodes[r[k]])
                ledger.append((k,prev+extra*int(nodes[r[k]]),int(used[k-1] if k else 0)+extra*int(calls[r[k]]),False))
                break
            ledger.append((k,work,int(used[k-1] if k else 0)+q*int(calls[r[k]]),True))
        ledgers.append(ledger)
    full,unseen,work,total,steps = [],[],[],[],[]
    probes = probe_calls = 0
    remaining = order.copy()
    prev = [0]*3
    for q,(ok,ids,visits,ncalls,action,charge,pc,_) in enumerate(trace):
        state = [ledger[q] for ledger in ledgers]
        fail = next((j for j,v in enumerate(state) if not v[3]),3)
        for j in range(fail+1,3):
            state[j] = ledgers[j][q-1]
        assert ok==(fail==3)
        assert ids==[r[v[0]] for r,v in zip(ranks,state)] and visits==[v[1] for v in state]
        assert ncalls==sum(v[2] for v in state)
        if ok:
            prev = ids
        correct = (data[prev]==t).all(axis=0)
        full.append(int(correct.sum()))
        unseen.append(float(correct[remaining].mean()))
        work.append(sum(visits)+definition)
        total.append(work[-1]+probes)
        steps.append(sum(v[0]+1 for v in state))
        if q==32 or not ok:
            assert action is None and q==len(stream)
        else:
            expected = remaining[0]
            if cfg["active"] and q>=3:
                candidates = remaining[:32]
                votes = np.zeros(len(candidates),dtype=int)
                for j,(k,*rest) in enumerate(state):
                    for alt in ranks[j][k+1:k+33]:
                        different = np.flatnonzero(support[alt,:q]!=t[j,stream[:q]])
                        checked = int(different[0])+1 if len(different) else q
                        probes += checked*int(nodes[alt])
                        probe_calls += checked*int(calls[alt])
                        if not len(different):
                            top = ids[j]
                            probes += 32*int(nodes[alt]+nodes[top])
                            probe_calls += 32*int(calls[alt]+calls[top])
                            votes += data[alt,candidates]!=data[top,candidates]
                            break
                expected = candidates[int(votes.argmax())]
            assert stream[q]==action==expected
            remaining.remove(action)
        assert (charge,pc)==(probes,probe_calls)
    assert trace[-1][4] is None
    for values in (full,unseen):
        values.extend([values[-1]]*(33-len(values)))
    e = endpoint(full)
    if baseline is not None:
        assert (full,work[-1],ncalls)==(baseline["full"],baseline["work"],sum(baseline["calls"]))
    first = e["first"]
    return dict(**e,full=full,unseen=unseen,limited=not ok,lost=any(a==512 and b!=512 for a,b in zip(full,full[1:])),
                unseen_auc=float(np.trapezoid(unseen)/32),queries=len(stream),nodes=work[-1],probe=probes,
                calls=ncalls,probe_calls=probe_calls,cpu=item["cpu"],rank=item["rank"],expanded=steps[-1],
                exact_work=900000 if first is None else work[first],
                exact_total=(900000+int(cfg["active"])*29*3*1056*8) if first is None else total[first])


def audit(panel,prior,out):
    m = json.loads((out/"manifest.json").read_text())
    assert m["mode"] in ("smoke","panel")
    smoke = m["mode"]=="smoke"
    seeds = [7100] if smoke else list(range(7100,7105))
    indices = [16,17,32,33,80,81,96,97] if smoke else [*range(16,48),*range(80,112)]
    assert (m["seeds"],m["ids"],m["expected"])==(seeds,indices,20*len(seeds)*len(indices))
    for f,h in m["hashes"].items():
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h
    source = (prior/"training.jsonl").read_bytes()
    assert hashlib.sha256(source).hexdigest()==m["prior"]
    training = {r["seed"]:r for r in map(json.loads,source.splitlines()) if r["source"]=="M"}
    old = {(r["seed"],r["task"],r["arm"]):r for r in map(json.loads,(prior/"analysis.jsonl").read_text().splitlines())
           if r["source"]=="M" and r["arm"] in ("P","L")}
    shallow,tasks,_ = dataset(panel,m)
    primitive = grammar(shallow,"P")
    trees = syntax()
    cache = {}
    with (out/"events.jsonl").open() as events,(out/"analysis.tmp").open("w") as log:
        for active,seed,enabled,mode in itertools.product((False,True),seeds,(False,True),
                ("size","neural","global","context","shuffled")):
            block = training[seed]
            ids = [i for r in block["base"]["rows"] for i in r["trace"][-1][1]]
            lib = block["accepted"] if enabled else []
            info = json.loads(next(events))
            cfg = info["cfg"]
            assert cfg==dict(seed=seed,active=active,lib=lib,teachers=ids,mode=mode,count=len(indices))
            key = json.dumps(lib)
            if key not in cache:
                cache[key] = prepare(primitive,shallow,trees,lib),language(lib)
            prepared,lang = cache[key]
            order = list(range(512))
            random.Random(seed).shuffle(order)
            model = check_model(info,cfg,trees,primitive,lang,order[:3])
            for i in indices:
                baseline = old[seed,i,"L" if enabled else "P"] if mode=="size" and not active else None
                r = path(events,i,tasks[i],prepared,cfg,model,order,baseline)
                print(json.dumps(dict(seed=seed,task=i,lib=enabled,mode=mode,active=active,
                      fit=info["fit"],setup=info["setup"],practice=(info["training"] or {}).get("visits",0),**r)),file=log)
        assert next(events,None) is None
    (out/"analysis.tmp").replace(out/"analysis.jsonl")
    print("Verified",m["expected"],"paths including replay baselines, ranks and probe costs.")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    audit(*map(Path,sys.argv[1:]))
