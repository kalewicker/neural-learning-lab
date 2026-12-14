"""Rebuild the recurrence panel independently, then replay every physical search."""
import hashlib
import itertools
import json
import random
import sys
from pathlib import Path

import numpy as np
from audit_e07 import ARGS,BIND,CORES,dataset,evaluate,sig,verify
from audit_e07b import nodes
from audit_e07c import induction,screen
from audit_e07e import permute
from audit_e07f import acquisition,ARMS

LEVELS = ["full","half","zero"]


def reconstruct(shallow,vectors,train):
    selected,seen,bg,_ = screen(shallow,vectors,train,20)
    inputs = ARGS[np.array(BIND).T]
    for i,(p,u) in enumerate(zip(list(selected)[10:15],list(selected)[15:])):
        keys = list(range(len(BIND)))
        cores = list(CORES)
        random.Random(7420+i).shuffle(keys)
        random.Random(7410+i).shuffle(cores)
        forbidden = {v.tobytes() for v in evaluate(p,inputs)}
        signatures = {sig(p),sig(u)}
        noise = []
        for q in cores:
            if sig(q) in signatures:
                continue
            values = evaluate(q,inputs)
            idx = next((k for k in keys if values[k].tobytes() not in forbidden|seen),None)
            if idx is not None:
                signatures.add(sig(q))
                noise.append(values[idx])
                seen.add(values[idx].tobytes())
            if len(noise)==24:
                break
        assert len(signatures)==26
        tasks = {}
        for name,w,start in [("full","",0),("B","n",26),("C","rn",52)]:
            it = itertools.cycle(bg[start:start+26])
            bindings = selected[p][24:] if w=="rn" else selected[p][:24]
            tasks[name] = [np.vstack((evaluate(w+p,ARGS[list(k)]),next(it),next(it))) for k in bindings]
        for name,step in [("zero",1),("half",2)]:
            tasks[name] = [t.copy() for t in tasks["full"]]
            for k in range(step-1,24,step):
                tasks[name][k][0] = noise[k]
        for name,k in zip(LEVELS,(24,12,0)):
            assert sum(t[0].tobytes() in forbidden for t in tasks[name])==k
            assert len({t[0].tobytes() for t in tasks[name]})==24
            for x,y in itertools.combinations((name,"B","C"),2):
                assert {v.tobytes() for t in tasks[x] for v in t}.isdisjoint(
                    v.tobytes() for t in tasks[y] for v in t)
        for batch in tasks.values():
            assert min(np.any(x!=y,axis=0).sum() for x,y in itertools.combinations(batch,2))>=32
        yield p,u,tasks


def audit(panel,out):
    m = json.loads((out/"manifest.json").read_text())
    for f,h in m["hashes"].items():
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h
    size,orders,count = {"panel":(5,5,16),"smoke":(1,1,8)}[m["mode"]]
    shallow,vectors,train = dataset(panel,m)
    cases = list(reconstruct(shallow,vectors,train))[:size]
    assert m["pairs"]==[[p,u] for p,u,_ in cases] and m["count"]==count
    assert m["seeds"]==list(range(7400,7400+orders)) and m["arms"]==ARMS and m["levels"]==LEVELS
    acquisitions,decisions,transfers = [],[],[]
    physical = 0
    with (out/"log.jsonl").open() as stream:
        for p,u,tasks in cases:
            t,v = "n"+p,"n"+u
            for seed in m["seeds"]:
                def read(name):
                    r = json.loads(next(stream))
                    assert (r["parent"],r["seed"],r["stage"])==(p,seed,name)
                    return r

                pending,expected = {},{}
                for level in LEVELS:
                    source = read("A")
                    assert source["level"]==level
                    a = acquisition(source,tasks[level],shallow,None)
                    acquisitions.append(dict(a,level=level))
                    for name,lib in dict(single=a["single"],multiple=a["multiple"],empty=[],
                                         supplied=[p],sham=[u]).items():
                        pending[level,name] = lib
                seen = set()
                while pending:
                    r = read("B")
                    lib = r["lib"]
                    assert tuple(lib) not in seen and r["paths"]
                    seen.add(tuple(lib))
                    def reorder(data,info):
                        return permute(data,info,"priority" if lib else "original")
                    b = induction(r,tasks["B"],shallow,reorder=reorder)
                    added = b["accepted"]
                    other = [] if b["found"] else added
                    for level,name in r["paths"]:
                        assert pending.pop((level,name))==lib
                        decisions.append(dict(b,name=name,level=level))
                        for fork,config in dict(native=added,transplant=added+[v],remove=other+[v],
                                                sham=added,rescue=other+[t,v]).items():
                            if fork=="remove":
                                assert all(sig(x)!=sig(t) for x in config)
                            expected[level,name,fork] = config
                seen = set()
                while expected:
                    r = read("C")
                    lib = r["lib"]
                    assert tuple(lib) not in seen and r["paths"]
                    seen.add(tuple(lib))
                    rows,_ = verify(r,tasks["C"][:count],seed,lib,shallow,[32]*count)
                    physical += count
                    for level,name,fork in r["paths"]:
                        assert expected.pop((level,name,fork))==lib
                        uses = [x["selected"][0] for x in rows if x["final"] and x["selected"][0]]
                        transfers.append(dict(parent=p,seed=seed,level=level,name=name,fork=fork,
                            queries=sum(x["cost"] for x in rows),final=sum(x["final"] for x in rows),
                            used=sum(sig(lib[k-1])==sig(t) for k in uses),nodes=nodes(rows)))
        assert next(stream,None) is None
    assert len(acquisitions)==3*size*orders and len(decisions)==15*size*orders
    assert len(transfers)*count==m["expected"]==75*size*orders*count
    (out/"verified.json").write_text(json.dumps(dict(acquisitions=acquisitions,decisions=decisions,transfers=transfers)))
    print("Verified",2*len(acquisitions),"A decisions,",len(decisions),"B decisions,",physical,"physical C paths,",len(transfers)*count,"assigned.")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    audit(*map(Path,sys.argv[1:]))
