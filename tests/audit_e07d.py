"""Reconstruct E07d and compare the overlapping conditions to audited E07c."""
import hashlib
import json
import random
import sys
from pathlib import Path

from audit_e07 import cost,dataset,sig,verify
from audit_e07b import nodes
from audit_e07c import induction,reconstruct


def compare(prior,decisions,transfers,count):
    reference = json.loads((prior/"verified.json").read_text())
    available = {(x["parent"],x["seed"]):x["available"] for x in decisions if x["name"]=="A"}
    for kind,rows in (("decisions",decisions),("transfers",transfers)):
        if kind=="transfers" and count!=16:
            continue
        def key(x):
            return x["parent"],x["seed"],x["name"],x.get("fork")
        old = {key(x):x for x in reference[kind]}
        new = {key(x):x for x in rows}
        assert len(new)==len(rows) and len(old)==len(reference[kind])
        for (p,s,name,fork),row in new.items():
            aliases = {"A":"A","learned":"access","empty":"absent"}
            if available[p,s]:
                aliases["sham"] = "deprived"
            elif name=="learned":
                assert row==dict(new[p,s,"empty",fork],name=name)
            if name in aliases:
                assert row==dict(old[p,s,aliases[name],fork],name=name),(p,s,name,fork)


def audit(panel,prior,out):
    m = json.loads((out/"manifest.json").read_text())
    for f,h in m["hashes"].items():
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h
    ref = json.loads((prior/"manifest.json").read_text())
    assert ref["mode"]=="panel" and m["panel"]==ref["panel"]
    assert ref["hashes"].items()<=m["hashes"].items()
    size,orders,count = {"panel":(5,5,16),"smoke":(2,1,8)}[m["mode"]]
    shallow,vectors,train = dataset(panel,m)
    cases = list(reconstruct(shallow,vectors,train))[:size]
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

                def check(name,lib,stage):
                    r = read(name)
                    assert r["lib"]==lib
                    result = induction(r,tasks[stage],shallow)
                    decisions.append(result)
                    return result

                source = check("A",[],"A")
                a = [q for q in source["accepted"] if sig(q)==sig(p) and cost(q)==6]
                source["available"] = bool(a)
                libraries = {"learned":a,"supplied":[p],"sham":[u],"empty":[]}
                names = list(libraries)
                random.Random(27004+seed).shuffle(names)
                expected = {}
                for name in names:
                    b = check(name,libraries[name],"B")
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
    assert len(decisions)==size*orders*5 and len(transfers)*count==m["expected"]==size*orders*20*count
    compare(prior,decisions,transfers,count)
    (out/"verified.json").write_text(json.dumps(dict(decisions=decisions,transfers=transfers)))
    print("Verified",len(decisions),"inductions,",physical,"physical C paths,",len(transfers)*count,"assigned.")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    audit(*map(Path,sys.argv[1:]))
