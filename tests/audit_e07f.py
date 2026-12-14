"""Independently reconstruct A equivalence classes, B priority and original C."""
import hashlib
import json
import sys
from pathlib import Path

from audit_e07 import dataset,grammar,sig,verify
from audit_e07b import nodes
from audit_e07c import induction,reconstruct
from audit_e07e import permute

ARMS = ["single","multiple","empty","sham","supplied"]


def acquisition(r,targets,shallow,old):
    p,seed = r["parent"],r["seed"]
    assert r["lib"]==[]
    single = induction(dict(r,**r["single"]),targets,shallow)
    if old is not None:
        assert dict(single,available=single["found"])==old
    data,info = grammar(shallow,[])
    aliases = {}
    for i,(size,_,_,body,_) in enumerate(info):
        if size==6 and body:
            aliases.setdefault(data[i].tobytes(),{}).setdefault(body,i)
    base = r["single"]["base"]["rows"]
    groups = {}
    visits = 0
    for i,row in enumerate(base[:16]):
        ok,ids,_,_ = row["trace"][-1]
        for j,k in enumerate(ids):
            if ok and info[k][3]:
                visits += 512*info[k][1]
                for q,rank in aliases.get(data[k].tobytes(),{}).items():
                    groups.setdefault(q,[]).append([i,j,k,rank])
    multi = r["multiple"]
    assert multi["groups"]==groups
    eligible = [q for q,h in groups.items() if 2*len(h)>7 and len(set(x[0] for x in h))>=3]
    proposal = min(eligible,key=lambda q:(-len(groups[q]),q),default=None)
    assert proposal==multi["proposal"]
    trial,accepted = [],[]
    if proposal:
        visits += sum(512*(6+info[k][1]) for _,_,k,_ in groups[proposal])
        trial,_ = verify(multi["trial"],targets[16:],seed,[proposal],shallow,[32]*8)
        if (all(x["trace"][-1][0] for x in base[16:]) and not any(x["limited"] for x in trial)
                and nodes(trial)<=single["selection"]):
            accepted = [proposal]
    else:
        assert multi["trial"] is None
    assert accepted==multi["accepted"] and visits==multi["visits"]
    tested = r["single"]["choices"]["primitive"]["tested"]
    return dict(parent=p,seed=seed,single=single["accepted"],multiple=accepted,
                single_found=single["found"],multiple_found=any(sig(q)==sig(p) for q in accepted),
                single_proposal=next(iter(tested),None),multiple_proposal=proposal,
                candidates=len(groups),eligible=len(eligible),votes=len(groups.get(proposal,[])),
                best_parent_votes=max((len(h) for q,h in groups.items() if sig(q)==sig(p)),default=0),
                mining=single["mining"],selection=single["selection"],single_trial=single["trial"],
                multiple_trial=nodes(trial),single_checks=single["checks"],multiple_checks=visits)


def compare(reference,kind,rows):
    def key(r):
        return r["parent"],r["seed"],r["name"],r.get("fork")
    old = {key(x):x for x in reference[kind] if x["policy"]=="priority"}
    for x in rows:
        if x["name"] in ("supplied","sham","empty"):
            assert dict(x,policy="priority")==old[key(x)]


def audit(panel,original,prior,out):
    m = json.loads((out/"manifest.json").read_text())
    for f,h in m["hashes"].items():
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h
    ref = json.loads((prior/"manifest.json").read_text())
    assert ref["mode"]=="panel" and m["panel"]==ref["panel"]
    assert ref["hashes"].items()<=m["hashes"].items()
    reference = json.loads((prior/"verified.json").read_text())
    old = json.loads((original/"verified.json").read_text())
    sources = {(x["parent"],x["seed"]):x for x in old["decisions"] if x["name"]=="A"}
    acquisitions = []
    orders,count = {"panel":(5,16),"smoke":(1,8)}[m["mode"]]
    shallow,vectors,train = dataset(panel,m)
    cases = [case for case in reconstruct(shallow,vectors,train) if case[0] in ("srx???","srs???")]
    assert len(cases)==2 and m["arms"]==ARMS
    assert m["pairs"]==[[p,u] for p,u,_ in cases] and m["count"]==count
    assert m["seeds"]==list(range(7300,7300+orders))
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

                source = acquisition(read("A"),tasks["A"],shallow,sources[p,seed])
                acquisitions.append(source)
                a = []
                expected = {}
                libraries = dict(single=source["single"],multiple=source["multiple"],
                                 empty=[],sham=[u],supplied=[p])
                for name in ARMS:
                    r = read(name)
                    assert r["lib"]==libraries[name]
                    def reorder(data,info):
                        return permute(data,info,"priority" if libraries[name] else "original")
                    b = induction(r,tasks["B"],shallow,reorder=reorder)
                    decisions.append(b)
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
    assert len(acquisitions)==2*orders and len(decisions)==10*orders and len(transfers)*count==m["expected"]==50*orders*count
    compare(reference,"decisions",decisions)
    if count==16:
        compare(reference,"transfers",transfers)
    (out/"verified.json").write_text(json.dumps(dict(acquisitions=acquisitions,decisions=decisions,transfers=transfers)))
    print("Verified",2*len(acquisitions),"A decisions,",len(decisions),"B decisions,",physical,"physical C paths,",len(transfers)*count,"assigned.")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    audit(*map(Path,sys.argv[1:]))
