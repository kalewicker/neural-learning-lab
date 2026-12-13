"""Reconstruct E05 from private tables and independent syntax ranks, without worker imports."""
import hashlib
import itertools
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from audit_vectors import enumerate_costs,check_panel
from audit_e04 import grammar,scalar_trace,rot,endpoint

OPS = {"add":np.add,"sub":np.subtract,"xor":np.bitwise_xor}
M = ["xor",["rotl1",["?"]],["add",["?"],["?"]]]
N = ["sub",["rotl1",["?"]],["add",["?"],["?"]]]


def dataset(panel,manifest):
    domain = list(itertools.product(range(8),repeat=3))
    shallow,costs = enumerate_costs(domain)
    tables = sorted(costs)
    plans = json.loads((panel/"manifest.json").read_text())["tasks"]
    assert hashlib.sha256(json.dumps(plans,sort_keys=True).encode()).hexdigest()==manifest["panel"]
    check_panel(plans,domain,shallow,costs,tables)
    tasks = [np.array([list(tables[j]) for j in p["ids"]],dtype="u1") for p in plans]
    tasks.extend(np.vstack([rot(t[0]),t[1:]]) for t in tasks[16:48])
    keys = list(itertools.product(range(3),range(3),range(1,8)))
    keys = [k for k in keys if k[0]!=k[1]]
    random.Random(710).shuffle(keys)
    x = np.array(domain,dtype="u1").T
    m,n = [[fn(rot(x[a]),(x[b]+c)&7)&7 for a,b,c in keys] for fn in (np.bitwise_xor,np.subtract)]
    exclude = {a.tobytes() for t in tasks for a in t} | {a.tobytes() for a in m+n}
    fresh = [t for t in tables if costs[t]==6 and t not in exclude]
    random.Random(7500).shuffle(fresh)
    extra = np.array(list(map(list,fresh[:40])),dtype="u1")
    bg = [t[1:] for t in tasks[:16]]+list(extra[:16].reshape(8,2,512))
    train = {}
    held = {v.tobytes() for t in tasks[16:48]+tasks[80:] for v in t}
    for name,seq in [("M",m[:16]+m[32:40]),("N",n[:16]+n[32:40]),("D",extra[16:])]:
        batch = [np.vstack([rot(v) if i>=16 and i%2 else v,bg[i]]) for i,v in enumerate(seq)]
        assert not held.intersection(a.tobytes() for t in batch for a in t)
        assert not {v.tobytes() for t in batch[:16] for v in t}.intersection(
            v.tobytes() for t in batch[16:] for v in t)
        assert min(np.any(a!=b,axis=0).sum() for a,b in itertools.combinations(batch,2))>=32
        train[name] = batch
    return shallow,tasks,train


def shape(t):
    if len(t)==1:
        return ("?",)
    children = [shape(c) for c in t[1:]]
    if t[0] in ("add","xor"):
        children.sort(key=lambda c:(len(list(walk(c))),c))
    return (t[0],*children)


def walk(t):
    yield t
    for c in t[1:]:
        yield from walk(c)


def syntax():
    a = np.indices((8,8,8)).reshape(3,-1).astype("u1")
    leaves = [(f"x{i}",) for i in range(3)]+[(str(i),) for i in range(8)]
    vals = list(a)+[np.full(512,i,dtype="u1") for i in range(8)]
    reps = {x.tobytes():t for x,t in zip(vals,leaves)}
    for x,t in zip(vals,leaves):
        reps.setdefault(rot(x).tobytes(),("rotl1",t))
    for op,fn in OPS.items():
        for i,j in itertools.product(range(11),repeat=2):
            if op=="sub" or leaves[i]<=leaves[j]:
                reps.setdefault((fn(vals[i],vals[j])&7).tobytes(),(op,leaves[i],leaves[j]))
    base = [reps[k] for k in sorted(reps)]
    raw = base+[("rotl1",x) for x in base]
    for op in OPS:
        pairs = itertools.product(base,repeat=2) if op=="sub" else itertools.combinations_with_replacement(base,2)
        raw.extend((op,x,y) for x,y in pairs)
    return sorted(raw+[("rotl1",x) for x in raw],key=lambda t:len(list(walk(t))))


def reconstruct(trees,base):
    groups = defaultdict(set)
    for i,r in enumerate(base["rows"][:16]):
        if r["trace"][-1][0]:
            for j,k in enumerate(r["trace"][-1][1]):
                for frag in walk(trees[k]):
                    parts = list(walk(frag))
                    if len(parts)==6 and sum(len(v)==1 for v in parts)==3:
                        groups[shape(frag)].add((i,j))
    eligible = [(7-2*len(s),p) for p,s in groups.items() if len(s)>=4 and len({i for i,_ in s})>=3]
    if eligible:
        neg,p = min(eligible)
        return json.loads(json.dumps(dict(body=p,gain=-neg,support=sorted(groups[p]),
                    verification=6144*len(groups[p]),digest=hashlib.sha256(json.dumps(p).encode()).hexdigest())))


def expand(p,args):
    if p==["?"]:
        return next(args)
    x = expand(p[1],args)
    if p[0]=="rotl1":
        return rot(x)
    return OPS[p[0]](x,expand(p[2],args))&7


def library(primitive,shallow,lib):
    data,work,_ = primitive
    values,charges,labels,priority = [data],[work],[np.zeros(len(data),dtype=int)],[work]
    leaves = np.array([list(t) for t in sorted(shallow) if shallow[t]==1],dtype="u1")
    args = [leaves[j] for j in np.indices((11,11,11)).reshape(3,-1)]
    for slot,p in enumerate(lib,1):
        v = expand(p,iter(args))
        values.extend([v,rot(v)])
        for w in (0,1):
            charges.append(np.full(1331,6+w))
            labels.append(np.full(1331,slot))
            priority.append(np.full(1331,4+w))
    order = np.argsort(np.concatenate(priority),kind="stable")
    return np.vstack(values)[order],np.concatenate(charges)[order],np.concatenate(labels)[order]


def verify(batch,targets,seed,config,compiled):
    data,nodes,slots = compiled
    limit = config["cap"]
    definition = 6*len(config["lib"])
    order = list(range(512))
    random.Random(seed).shuffle(order)
    order = order[:32]
    cache = {}
    assert len(batch["rows"])==len(targets) and batch["setup"]>=0
    for row,t in zip(batch["rows"],targets):
        traces = []
        for y in t:
            key = y.tobytes()
            if key not in cache:
                cache[key] = [scalar_trace(data,nodes,(slots==s).astype(int),order,y,limit-definition)
                              for s in range(1,max(1,len(config["lib"]))+1)]
            traces.append(cache[key])
        prev = [0,0,0]
        full,local,unseen,work = [],[],[],[]
        prior = None
        assert len(row["trace"])==min(len(tr[0]) for tr in traces)
        for q,(ok,ids,visits,calls) in enumerate(row["trace"]):
            state = [tr[0][q] for tr in traces]
            failure = next((j for j,v in enumerate(state) if not v[0]),3)
            assert ok==(failure==3)
            steps = [q if j<=failure else q-1 for j in range(3)]
            assert ids==[tr[0][s][1] for tr,s in zip(traces,steps)]
            assert visits==[tr[0][s][2] for tr,s in zip(traces,steps)]
            assert calls==[sum(tr[k][s][3] for tr,s in zip(traces,steps)) for k in range(len(config["lib"]))]
            if ok:
                prev = ids
            correct = data[prev]==t
            match = correct.all(axis=0)
            full.append(int(match.sum()))
            local.append(int(correct[0].sum()))
            unseen.append((full[-1]-int(match[order[:q]].sum()))/(512-q))
            work.append(sum(visits)+definition)
        assert row["nodes"]==work[-1] and row["cpu"]>=0
        for curve in (full,local,unseen):
            curve.extend([curve[-1]]*(33-len(curve)))
        result = endpoint(full)
        yield dict(**result,focus=endpoint(local),full=full,unseen=unseen,work=work[-1],
                   exact_work=work[result["cost"]] if result["first"] is not None else 3*limit,
                   selected=slots[prev].tolist(),calls=calls,limited=not ok,
                   cpu=row["cpu"],unseen_auc=float(np.trapezoid(unseen)/32))


def audit(panel,out):
    manifest = json.loads((out/"manifest.json").read_text())
    for f,h in manifest["hashes"].items():
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h
    assert manifest["mode"] in ("smoke","panel")
    smoke = manifest["mode"]=="smoke"
    seeds = [7100] if smoke else list(range(7100,7105))
    ids = [16,17,32,33,80,81,96,97] if smoke else [*range(16,48),*range(80,112)]
    assert manifest["seeds"]==seeds and manifest["ids"]==ids
    shallow,tasks,train = dataset(panel,manifest)
    primitive = grammar(shallow,"P")
    trees = syntax()
    records = list(map(json.loads,(out/"training.jsonl").read_text().splitlines()))
    assert [(r["seed"],r["source"]) for r in records]==list(itertools.product(seeds,"MND"))
    empty = dict(lib=[],cap=300000)
    assignments = {}
    training = []
    for r in records:
        seed,name = r["seed"],r["source"]
        base = list(verify(r["base"],train[name],seed,empty,library(primitive,shallow,[])))
        p = reconstruct(trees,r["base"])
        assert p==r["proposal"]
        assert bool(p)==bool(r["trial"])
        accepted,trial = [],[]
        if p:
            lib = [p["body"]]
            trial = list(verify(r["trial"],train[name][16:],seed,dict(lib=lib,cap=300000),
                                library(primitive,shallow,lib)))
            if not any(x["limited"] for x in trial+base[16:]) and sum(x["work"] for x in trial)<=sum(x["work"] for x in base[16:]):
                accepted = lib
        assert r["accepted"]==accepted
        training.append(dict(seed=seed,source=name,proposal=p,accepted=accepted,
            base=sum(x["work"] for x in base),selection=sum(x["work"] for x in base[16:]),
            trial=sum(x["work"] for x in trial),exact=sum(x["final"] for x in base),
            mining_cpu=r["mining"],setup_cpu=r["base"]["setup"]+(r["trial"]["setup"] if trial else 0),
            search_cpu=sum(x["cpu"] for x in base+trial)))
        q,z = [["rotl1",[random.Random(k).choice(list(OPS)),["?"],[op,["?"],["?"]]]]
               for k,op in [(7400,"xor"),(7501,"sub")]]
        for a,v in zip(["L","P","P2","M","N","Q","LQ","ZQ","Z"],
                       [accepted,[],[],[M],[N],[q],accepted+[q],[z,q] if accepted else [q],[z]]):
            assignments[seed,name,a] = (v,600000 if a=="P2" else 300000)
    physical = set()
    n = 0
    with (out/"evaluation.jsonl").open() as stream,(out/"analysis.tmp").open("w") as log:
        for line in stream:
            batch = json.loads(line)
            seed,lib,limit = batch["seed"],batch["lib"],batch["cap"]
            key = (seed,json.dumps(lib),limit)
            assert key not in physical and batch["assignments"]
            physical.add(key)
            metrics = list(verify(batch,[tasks[i] for i in ids],seed,batch,library(primitive,shallow,lib)))
            for name,arm in batch["assignments"]:
                assert assignments.pop((seed,name,arm))==(lib,limit)
                for i,result in zip(ids,metrics):
                    print(json.dumps(dict(seed=seed,source=name,arm=arm,task=i,**result)),file=log)
                    n += 1
    assert not assignments and n==manifest["expected"]==len(ids)*len(seeds)*27
    (out/"induction.json").write_text(json.dumps(training))
    (out/"analysis.tmp").replace(out/"analysis.jsonl")
    print("Verified",len(records),"inductions,",len(physical)*len(ids),"physical paths,",n,"assignments")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    audit(*map(Path,sys.argv[1:]))
