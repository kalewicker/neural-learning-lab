"""Independent semantic reconstruction of E07c and its assigned interventions."""
import hashlib
import itertools
import json
import random
import sys
from pathlib import Path

import numpy as np
from audit_e07 import ARGS,BIND,CORES,M,T,U,V,cost,dataset,evaluate,family,sig,verify
from audit_e07b import nodes


def screen(shallow,vectors,train,count):
    old = family(shallow,train)
    seen = set(shallow)|{v.tobytes() for tasks in [vectors,*train.values(),*old.values()]
                         for t in tasks for v in t}
    bg = [np.frombuffer(k,"u1") for k in sorted(shallow) if len(set(k))>1]
    assert len(bg)==78
    keys,cores = list(BIND),list(CORES)
    random.Random(7311).shuffle(keys)
    random.Random(7310).shuffle(cores)
    used = {sig(p) for p in (M,T,U,V,"r"+T)}
    selected = {}
    for p in cores:
        signatures = {sig(w+p) for w in ("","n","rn")}
        if len(signatures)!=3 or used & signatures:
            continue
        fresh = set()
        bindings = []
        for k in keys:
            prefixes = ("","n") if len(bindings)<24 else ("rn",)
            outputs = {evaluate(w+p,ARGS[list(k)]).tobytes() for w in prefixes}
            if len(outputs)==len(prefixes) and not outputs.intersection(seen|fresh):
                bindings.append(k)
                fresh.update(outputs)
            if len(bindings)==40:
                selected[p] = bindings
                used.update(signatures)
                seen.update(fresh)
                break
        if len(selected)==count:
            break
    assert len(selected)==count
    return selected,seen,bg,old


def reconstruct(shallow,vectors,train):
    selected,_,bg,old = screen(shallow,vectors,train,10)
    for p,u in zip(list(selected)[:5],list(selected)[5:]):
        tasks = {}
        for name,w,offset in [("A","",0),("B","n",26),("D",None,26),("C","rn",52)]:
            it = itertools.cycle(bg[offset:offset+26])
            keys = selected[p][24:] if name=="C" else selected[p][:24]
            outputs = ([t[0] for t in old["D"]] if w is None else
                       [evaluate(w+p,ARGS[list(k)]) for k in keys])
            batch = [np.vstack((v,next(it),next(it))) for v in outputs]
            assert min(np.any(x!=y,axis=0).sum() for x,y in itertools.combinations(batch,2))>=32
            tasks[name] = batch
        coordinates = {n:{v.tobytes() for t in batch for v in t} for n,batch in tasks.items()}
        for x,y in itertools.combinations(tasks,2):
            if {x,y}!={"B","D"}:
                assert coordinates[x].isdisjoint(coordinates[y])
        yield p,u,tasks


def induction(r,targets,shallow,*,reorder=None):
    seed,lib,p = r["seed"],r["lib"],r["parent"]
    first = r["stage"]=="A"
    target = p if first else "n"+p
    budget = 32 if first else 4
    rows,hits = verify(r["base"],targets,seed,lib,shallow,[budget]*16+[32]*8,reorder=reorder)
    correct = set()
    ranked = []
    for q,h in hits.items():
        if sig(q)==sig(target):
            for i,j,_,_,_,binding in h:
                if j==0 and np.array_equal(evaluate(q,ARGS[binding]),targets[i][0]):
                    correct.add(i)
        gain = (cost(q)-4)*len(h)-cost(q)-1
        if len({x[0] for x in h})>=3 and gain>0:
            ranked.append((-gain,q))
    tested,accepted = [],[]
    parents = trial_nodes = checks = 0
    if ranked:
        negative,q = min(ranked)
        tested = [q]
        candidate = r["candidates"][q]
        checks = 1024*len(hits[q])*cost(q)
        assert candidate["support"]==hits[q] and candidate["primitive"]==-negative
        assert candidate["verification"]==checks
        trial,_ = verify(candidate["trial"],targets[16:],seed,lib+[q],shallow,[32]*8,reorder=reorder)
        trial_nodes = nodes(trial)
        if not any(t["limited"] for t in rows[16:]+trial) and trial_nodes<=nodes(rows[16:]):
            accepted = [q]
            parents = len({i for i,_,_,slot,_,_ in hits[q] if slot and sig(lib[slot-1])==sig(p)})
    assert r["choices"]["primitive"]==dict(tested=tested,accepted=accepted)
    return dict(parent=p,seed=seed,name=r["stage"],accepted=accepted,
                found=any(sig(q)==sig(target) for q in accepted),correct=sorted(correct),parents=parents,
                mining=nodes(rows[:16]),selection=nodes(rows[16:]),trial=trial_nodes,checks=checks,
                queries=sum(x["cost"] for x in rows[:16]),final=sum(x["final"] for x in rows[:16]))


def audit(panel,out):
    m = json.loads((out/"manifest.json").read_text())
    for f,h in m["hashes"].items():
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h
    size,count = {"panel":(5,16),"smoke":(1,8)}[m["mode"]]
    shallow,vectors,train = dataset(panel,m)
    cases = list(reconstruct(shallow,vectors,train))[:size]
    assert m["pairs"]==[[p,u] for p,u,_ in cases] and m["count"]==count
    assert m["seeds"]==list(range(7300,7300+size))
    decisions,transfers = [],[]
    physical = 0
    with (out/"log.jsonl").open() as stream:
        for p,u,tasks in cases:
            t,v = "n"+p,"n"+u
            for seed in m["seeds"]:
                def read(name):
                    r = json.loads(next(stream))
                    assert (r["parent"],r["seed"],r["stage"])==(p,seed,name)
                    return r

                def check(name,lib,stage):
                    r = read(name)
                    assert r["lib"]==lib
                    result = induction(r,tasks[stage],shallow)
                    decisions.append(result)
                    return result

                source = check("A",[],"A")
                a = [q for q in source["accepted"] if sig(q)==sig(p) and cost(q)==6]
                source["available"] = bool(a)
                pair = [("access",a),("deprived",[u] if a else [])]
                random.Random(17004+seed).shuffle(pair)
                expected = {}
                for name,lib in pair+[("intact",a+[u] if a else []),("absent",[]),("diverse",a)]:
                    b = check(name,lib,"D" if name=="diverse" else "B")
                    added = b["accepted"]
                    other = [] if b["found"] else added
                    for fork,config in dict(native=a+added,transplant=a+added+[v],remove=a+other+[v],
                                            sham=a+added,rescue=a+other+[t,v]).items():
                        if fork=="remove":
                            assert all(sig(x)!=sig(t) for x in config)
                        expected[name,fork] = config
                seen = set()
                while expected:
                    r = read("C")
                    lib = r["lib"]
                    assert tuple(lib) not in seen and r["paths"]
                    seen.add(tuple(lib))
                    rows,_ = verify(r,tasks["C"][:count],seed,lib,shallow,[32]*count)
                    physical += count
                    for name,fork in r["paths"]:
                        assert expected.pop((name,fork))==lib
                        uses = [x["selected"][0] for x in rows if x["final"] and x["selected"][0]]
                        transfers.append(dict(parent=p,seed=seed,name=name,fork=fork,
                            queries=sum(x["cost"] for x in rows),final=sum(x["final"] for x in rows),
                            used=sum(sig(lib[k-1])==sig(t) for k in uses),nodes=nodes(rows)))
        assert next(stream,None) is None
    assert len(decisions)==size**2*6 and len(transfers)*count==m["expected"]==size**2*25*count
    (out/"verified.json").write_text(json.dumps(dict(decisions=decisions,transfers=transfers)))
    print("Verified",len(decisions),"inductions,",physical,"physical C paths,",len(transfers)*count,"assigned.")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    audit(*map(Path,sys.argv[1:]))
