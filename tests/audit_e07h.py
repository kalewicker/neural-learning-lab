"""Replay both reference branches and independently check the isolated selector."""
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from audit_e07 import dataset,grammar
from audit_e07b import traces
from audit_e07f import acquisition
from audit_e07g import reconstruct,audit_downstream

LEVELS = ["full","half","quarter","zero"]
ARMS = ["single","multiple","selective"]


def masks(seed):
    rng = random.Random(seed+81000)
    ranks = {}
    for lo,hi in [(0,16),(16,24)]:
        indices = list(range(lo,hi))
        rng.shuffle(indices)
        ranks.update({i:j/(hi-lo) for j,i in enumerate(indices)})
    return [[ranks[i]<fraction for i in range(24)] for fraction in (1,.5,.25,0)]


def check_choice(source,info,result):
    ref = source["single"]
    chosen = source["selective"]
    assert traces(chosen["base"])==traces(ref["base"])
    seen = defaultdict(set)
    inspections = 0
    for i,row in enumerate(ref["base"]["rows"][:16]):
        ok,ids,_,_ = row["trace"][-1]
        if ok:
            for k in ids:
                inspections += 1
                if info[k][3]:
                    seen[info[k][3]].add(i)
    counts = sorted([len(v) for v in seen.values()]+[0,0])
    first,second = counts[-1],counts[-2]
    assert (first,second,inspections)==(chosen["leader"],chosen["runner"],chosen["inspections"])
    branch = "multiple" if first>=3 and (first<8 or 2*second>=first) else "single"
    assert branch==chosen["branch"]
    proposal = result[branch+"_proposal"]
    trial = source["multiple"]["trial"] if branch=="multiple" else ref["candidates"].get(proposal,{}).get("trial")
    assert traces(trial)==traces(chosen["trial"])
    assert chosen["proposal"]==proposal and chosen["accepted"]==result[branch]
    assert chosen["visits"]==result[branch+"_checks"]
    result.update(branch=branch,leader=first,runner=second,inspections=inspections,selective=result[branch],
                  selective_found=result[branch+"_found"],selective_trial=result[branch+"_trial"],
                  selective_checks=chosen["visits"])


def audit(panel,out):
    m = json.loads((out/"manifest.json").read_text())
    for f,h in m["hashes"].items():
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h
    size,orders,count = {"panel":(5,5,16),"smoke":(1,1,8)}[m["mode"]]
    shallow,vectors,train = dataset(panel,m)
    cases = list(reconstruct(shallow,vectors,train))[:size]
    assert m["pairs"]==[[p,u] for p,u,_ in cases] and m["count"]==count
    assert m["seeds"]==list(range(7500,7500+orders)) and m["arms"]==ARMS and m["levels"]==LEVELS
    acquisitions,decisions,transfers = [],[],[]
    physical = 0
    built = False
    _,info = grammar(shallow,[])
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
                    a = acquisition(source,targets,shallow,None)
                    check_choice(source,info,a)
                    built |= a["branch"]=="multiple"
                    assert source["selective"]["builds"]==int(built)
                    acquisitions.append(dict(a,level=level))
                    for name in ARMS:
                        pending[level,name] = a[name]
                physical += audit_downstream(read,p,u,seed,tasks,shallow,count,pending,decisions,transfers)
        assert next(stream,None) is None
    assert len(acquisitions)==4*size*orders and len(decisions)==12*size*orders
    assert len(transfers)*count==m["expected"]==60*size*orders*count
    (out/"verified.json").write_text(json.dumps(dict(acquisitions=acquisitions,decisions=decisions,transfers=transfers)))
    print("Verified",3*len(acquisitions),"A decisions,",len(decisions),"B decisions,",physical,"physical C paths,",len(transfers)*count,"assigned.")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    audit(*map(Path,sys.argv[1:]))
