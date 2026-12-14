"""Reconstruct complete votes independently and compare to the frozen E07h arm."""
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from audit_e07 import dataset,grammar,verify,sig
from audit_e07b import nodes,traces
from audit_e07g import reconstruct,audit_downstream
from audit_e07h import LEVELS,masks


class Reference:
    def __init__(self,shallow):
        self.data,self.info = grammar(shallow,[])
        self.exact = defaultdict(dict)
        self.buckets = defaultdict(list)
        self.cache = set()
        positions = list(range(512))
        random.Random(9071).shuffle(positions)
        self.keys = self.data[:,positions[:8]]
        for k,(size,_,_,p,_) in enumerate(self.info):
            if size==6 and p:
                self.exact[self.data[k].tobytes()].setdefault(p,k)
                self.buckets[self.keys[k].tobytes()].append(k)
        assert sum(map(len,self.buckets.values()))==12960

    def acquisition(self,r,targets,shallow,old):
        assert not r["lib"]
        if old is not None:
            assert traces(r["base"])==traces(old["single"]["base"])
            ref = old["multiple"]
            assert traces(r["trial"])==traces(ref["trial"])
            for field in ("groups","accepted","proposal","visits"):
                assert r[field]==ref[field],field
        rows,_ = verify(r["base"],targets,r["seed"],[],shallow,[32]*24)
        groups = defaultdict(list)
        touched,fills = set(),[]
        visits = queries = survivors = collisions = 0
        for i,row in enumerate(r["base"]["rows"][:16]):
            ok,ids,_,_ = row["trace"][-1]
            for j,k in enumerate(ids):
                if not ok or not self.info[k][3]:
                    continue
                queries += 1
                visits += 512*self.info[k][1]
                table = self.data[k].tobytes()
                # Full-table votes are independent of the key and cache.
                for p,rank in self.exact[table].items():
                    groups[p].append([i,j,k,rank])
                for rank in self.buckets[self.keys[k].tobytes()]:
                    survivors += 1
                    collisions += int(self.data[rank].tobytes()!=table)
                    touched.add(rank)
                    if rank not in self.cache:
                        fills.append(rank)
                        self.cache.add(rank)
        assert r["groups"]==groups and r["fills"]==fills
        assert (r["survivors"],r["collisions"],r["touched"])==(survivors,collisions,len(touched))
        eligible = [p for p,h in groups.items() if len(h)>=4 and len({x[0] for x in h})>=3]
        proposal = min(eligible,key=lambda p:(-len(groups[p]),p),default=None)
        assert proposal==r["proposal"]
        trial,accepted = [],[]
        if proposal:
            visits += sum(512*(self.info[k][1]+6) for _,_,k,_ in groups[proposal])
            trial,_ = verify(r["trial"],targets[16:],r["seed"],[proposal],shallow,[32]*8)
            if not any(x["limited"] for x in trial+rows[16:]) and nodes(trial)<=nodes(rows[16:]):
                accepted.append(proposal)
        else:
            assert r["trial"] is None
        assert r["accepted"]==accepted and r["visits"]==visits
        return dict(parent=r["parent"],seed=r["seed"],level=r["level"],queries=queries,
                    survivors=survivors,collisions=collisions,votes=sum(map(len,groups.values())),
                    fills=len(fills),touched=len(touched),proposal=proposal,accepted=accepted,
                    found=any(sig(q)==sig(r["parent"]) for q in accepted),
                    base=nodes(rows),trial=nodes(trial),checks=visits)


def key(row):
    return row["parent"],row["seed"],row["level"]


def audit(panel,prior,out):
    m = json.loads((out/"manifest.json").read_text())
    ref = json.loads((prior/"manifest.json").read_text())
    for f,h in m["hashes"].items():
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h
    assert ref["hashes"].items()<=m["hashes"].items()
    assert all(m[k]==ref[k] for k in ("mode","panel","pairs","seeds","count","levels"))
    assert m["arms"]==["screened"]
    size,orders,count = {"panel":(5,5,16),"smoke":(1,1,8)}[m["mode"]]
    shallow,vectors,train = dataset(panel,m)
    cases = list(reconstruct(shallow,vectors,train))[:size]
    assert m["pairs"]==[[p,u] for p,u,_ in cases] and m["count"]==count
    assert m["seeds"]==list(range(7500,7500+orders)) and m["levels"]==LEVELS
    with (prior/"log.jsonl").open() as stream:
        old = {key(r):r for r in map(json.loads,stream) if r["stage"]=="A"}
    reference = Reference(shallow)
    acquisitions,decisions,transfers = [],[],[]
    physical = 0
    with (out/"log.jsonl").open() as stream:
        for p,u,tasks in cases:
            for seed in m["seeds"]:
                def read(name):
                    r = json.loads(next(stream))
                    assert (r["parent"],r["seed"],r["stage"])==(p,seed,name)
                    return r

                pending = {}
                for level,mask in zip(LEVELS,masks(seed)):
                    source = read("A")
                    assert source["level"]==level
                    targets = [tasks["full" if keep else "zero"][i] for i,keep in enumerate(mask)]
                    a = reference.acquisition(source,targets,shallow,old.pop(key(source)))
                    acquisitions.append(a)
                    pending[level,"screened"] = a["accepted"]
                physical += audit_downstream(read,p,u,seed,tasks,shallow,count,pending,decisions,transfers)
        assert next(stream,None) is None and not old
    assert len(acquisitions)==len(decisions)==4*size*orders
    assert len(transfers)*count==m["expected"]==20*size*orders*count
    prior_data = json.loads((prior/"verified.json").read_text())
    for label,rows in (("decisions",decisions),("transfers",transfers)):
        expected = {(key(r),r.get("fork")):r for r in prior_data[label] if r["name"]=="multiple"}
        for row in rows:
            assert dict(row,name="multiple")==expected.pop((key(row),row.get("fork")))
        assert not expected
    (out/"verified.json").write_text(json.dumps(dict(acquisitions=acquisitions,decisions=decisions,transfers=transfers)))
    print("Verified",len(acquisitions),"A and B pairs,",physical,"physical C paths,",len(transfers)*count,"assigned.")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    audit(*map(Path,sys.argv[1:]))
