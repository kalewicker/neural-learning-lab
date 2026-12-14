"""Independent table permutations and comparison against the E07d baseline."""
import hashlib
import itertools
import json
import sys
from pathlib import Path

from audit_e07 import dataset,sig,verify
from audit_e07b import nodes
from audit_e07c import induction,reconstruct

POLICIES = ["original","swap","priority"]


def permute(data,info,policy):
    if policy=="original":
        return data,info
    order = list(range(len(info)))
    if policy=="priority":
        six = [i for i,row in enumerate(info) if row[0]==6]
        for i,j in zip(six,sorted(six,key=lambda k:info[k][2]!=1)):
            order[i] = j
    elif policy=="swap":
        primitive = {}
        for i,(length,_,slot,body,_) in enumerate(info):
            if length!=6 or not body:
                continue
            if slot==0:
                primitive.setdefault(data[i].tobytes(),i)
            elif slot==1:
                j = primitive.pop(data[i].tobytes(),None)
                if j is not None:
                    order[i],order[j] = j,i
    else:
        raise ValueError(policy)
    assert all(info[i][0]==info[j][0] for i,j in enumerate(order))
    reordered = data[order]
    if policy=="swap":
        assert (reordered==data).all()
    return reordered,[info[i] for i in order]


def compare(reference,kind,rows):
    def key(x):
        return x["parent"],x["seed"],x["name"],x.get("fork")
    old = {key(x):x for x in reference[kind]}
    current = {(key(x),x["policy"]):x for x in rows}
    assert len(current)==len(rows)
    for (k,policy),row in current.items():
        if policy=="original" or row["name"]=="empty":
            assert row==dict(old[k],policy=policy),(k,policy)


def audit(panel,prior,out):
    m = json.loads((out/"manifest.json").read_text())
    for f,h in m["hashes"].items():
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h
    ref = json.loads((prior/"manifest.json").read_text())
    assert ref["mode"]=="panel" and m["panel"]==ref["panel"]
    assert ref["hashes"].items()<=m["hashes"].items()
    reference = json.loads((prior/"verified.json").read_text())
    orders,count = {"panel":(5,16),"smoke":(1,8)}[m["mode"]]
    shallow,vectors,train = dataset(panel,m)
    cases = [case for case in reconstruct(shallow,vectors,train) if case[0] in ("srx???","srs???")]
    assert len(cases)==2 and m["policies"]==POLICIES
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

                source, = [x for x in reference["decisions"] if x["parent"]==p and
                           x["name"]=="A" and x["seed"]==seed]
                assert not source["available"]
                a = []
                expected = {}
                libraries = {"supplied":[p],"sham":[u],"empty":[]}
                for policy,name in itertools.product(POLICIES,libraries):
                    r = read(name)
                    assert r["policy"]==policy and r["lib"]==libraries[name]
                    def reorder(data,info):
                        return permute(data,info,policy if libraries[name] else "original")
                    b = induction(r,tasks["B"],shallow,reorder=reorder)
                    decisions.append(dict(b,policy=policy))
                    added = b["accepted"]
                    other = [] if b["found"] else added
                    for fork,config in dict(native=a+added,transplant=a+added+[v],remove=a+other+[v],
                                            sham=a+added,rescue=a+other+[t,v]).items():
                        if fork=="remove":
                            assert all(sig(x)!=sig(t) for x in config)
                        expected[policy,name,fork] = config
                seen = set()
                while expected:
                    r = read("C")
                    lib = r["lib"]
                    assert tuple(lib) not in seen and r["paths"]
                    seen.add(tuple(lib))
                    rows,_ = verify(r,tasks["C"][:count],seed,lib,shallow,[32]*count)
                    physical += count
                    for policy,name,fork in r["paths"]:
                        assert expected.pop((policy,name,fork))==lib
                        uses = [x["selected"][0] for x in rows if x["final"] and x["selected"][0]]
                        transfers.append(dict(policy=policy,parent=p,seed=seed,name=name,fork=fork,
                            queries=sum(x["cost"] for x in rows),final=sum(x["final"] for x in rows),
                            used=sum(sig(lib[k-1])==sig(t) for k in uses),nodes=nodes(rows)))
        assert next(stream,None) is None
    assert len(decisions)==18*orders and len(transfers)*count==m["expected"]==90*orders*count
    compare(reference,"decisions",decisions)
    if count==16:
        compare(reference,"transfers",transfers)
    (out/"verified.json").write_text(json.dumps(dict(decisions=decisions,transfers=transfers)))
    print("Verified",len(decisions),"inductions,",physical,"physical C paths,",len(transfers)*count,"assigned.")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    audit(*map(Path,sys.argv[1:]))
