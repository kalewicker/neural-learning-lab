"""Independent posterior reconstruction and metrics, shared-code neural replay."""
import base64
import hashlib
import itertools
import json
import math
import os
import random
import sys
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np
from audit_vectors import enumerate_costs, check_panel
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from e03_worker import Ensemble

ARMS = {"R128":(128,3971),"S128":(128,3971),"R8":(8,3971),"S8":(8,3971),
        "Rcut":(128,2048),"Scut":(128,2048),"N":(128,3971),"H":(128,3971)}


def decode(s,dtype):
    return np.frombuffer(base64.b64decode(s,validate=True),dtype=dtype)


def expected_action(arm,order,used,tables,pools,js):
    fallback = next(i for i in order if i not in used)
    if arm.startswith("R"):
        return fallback
    score = np.zeros(512)
    if arm!="N":
        for pool in pools:
            if len(pool)>1:
                v = tables[pool]
                for y in range(8):
                    p = (v==y).mean(axis=0)
                    score -= p*np.log2(np.where(p>0,p,1))
    if arm=="N":
        score = js.copy()
    if arm=="H":
        score = (score/9+js/(3*math.log2(3)))/2
    score[used] = -np.inf
    return int(np.flatnonzero(score>=score.max()-1e-12)[0]) if score.max()>0 else fallback


def endpoint(curve,unseen):
    a = curve+[curve[-1]]*(33-len(curve))
    b = unseen+[unseen[-1]]*(33-len(unseen))
    first = next((i for i,v in enumerate(a) if v==1),None)
    return dict(first=first,cost=32 if first is None else first,final=a[-1]==1,
                lost=any(x==1 and y<1 for x,y in zip(a,a[1:])),
                sustained=next((i for i in range(33) if min(a[i:])==1),None),
                first90=next((i for i,v in enumerate(a) if v>=.9),None),
                auc=float(np.trapezoid(a)/32),unseen_auc=float(np.trapezoid(b)/32),
                full=a,unseen=b)


def trajectory(events,tables,task,seed,arm):
    k,limit = ARMS[arm]
    target = task["ids"]
    truth = tables[target].T
    order = list(range(512))
    random.Random(seed).shuffle(order)
    ids = list(range(3971))
    random.Random(seed+10000).shuffle(ids)
    allowed = set(ids[:limit])
    reachable = all(j in ids[:limit] for j in target)
    live = [np.array(ids)]*3
    direct = arm in ("R128","N")
    net = Ensemble(seed) if direct or arm=="H" else None
    xs,ys,curve,unseen,ncurve,nunseen,history = [],[],[],[],[],[],[]
    nll = brier = 0.
    bins = np.zeros((10,3))
    reads = selection = 0
    reason = None
    before = 3971**3
    cursor = [0]*3
    lengths = [0]*3
    mask = np.ones(512,dtype=bool)
    for q in range(33):
        e = json.loads(next(events))
        assert (e["task"],e["seed"],e["arm"],e["q"])==(task["task"],seed,arm,q)
        js = None
        if net:
            if q:
                net.update(xs,ys)
            probs,replay = net.predict()
            js = decode(e["js"],"<f8")
            assert np.allclose(js,replay,rtol=0,atol=1e-12)
            neural = decode(e["neural"],"u1").reshape(512,3)
            assert np.array_equal(neural,probs.argmax(-1))
            acc = (neural==truth).all(axis=1)
            ncurve.append(float(acc.mean()))
            nunseen.append(float(acc[mask].mean()))
        if reason is None:
            pools = []
            reads += sum(lengths)
            for j,remaining in enumerate(live):
                p = remaining[:k].tolist()
                end = min(limit,ids.index(p[-1])+1) if len(p)==k else limit
                assert end>=cursor[j]
                reads += (end-cursor[j])*q
                cursor[j] = end
                pools.append([v for v in p if v in allowed] if limit<3971 else p)
            lengths = list(map(len,pools))
            assert e["pools"]==pools and e["cursors"]==cursor
            if not all(lengths):
                reason = "search_limit"
                acc = np.zeros(512,dtype=bool)
            else:
                acc = (tables[[min(p) for p in pools]].T==truth).all(axis=1)
                if max(lengths)==1 and min(cursor)==3971:
                    reason = "identified"
                    assert acc.all()
                elif q==32:
                    reason = "cap"
            curve.append(float(acc.mean()))
            unseen.append(float(acc[mask].mean()))
            total = math.prod(map(len,live))
            covered = all(t in pool for t,pool in zip(target,pools))
            history.append(dict(total=total,gain=math.log2(before/total),
                                covered=covered,mass=1/math.prod(lengths) if covered else 0,
                                truncated=math.prod(lengths)<total,incomplete=min(cursor)<limit))
            before = total
            terminal_cpu = e["cpu"]
        assert e["reason"]==reason and e["reads"]==reads
        if q==32 or (reason and not direct):
            assert e["x"] is None and e["reply"] is None and e["selection"]==selection
            break
        if arm.startswith("S") or arm=="H":
            selection += (512-q)*sum(n for n in lengths if n>1)
        x = expected_action(arm,order,xs,tables,pools,js)
        assert e["x"]==x and e["selection"]==selection
        assert e["reply"]==truth[x].tolist()
        if net:
            assert np.allclose(e["pre"],probs[x],atol=1e-12,rtol=0)
            y = truth[x]
            nll -= float(np.log(probs[x,np.arange(3),y]).mean())
            brier += float(((probs[x]-np.eye(8)[y])**2).sum(axis=1).mean())
            for p,v in zip(probs[x],y):
                bins[min(int(p.max()*10),9)] += [1,p.max(),int(p.argmax()==v)]
        live = [p[tables[p,x]==v] for p,v in zip(live,truth[x])]
        xs.append(x)
        ys.append(e["reply"])
        mask[x] = False
    assert reason and (reachable or reason!="identified")
    row = dict(task=task["task"],seed=seed,arm=arm,group=task["group"],reachable=reachable,
               stop=reason,history=history,reads=reads,selection=selection,scanned=sum(cursor),
               cpu=terminal_cpu,path_cpu=e["cpu"],queries=len(curve)-1,**endpoint(curve,unseen))
    if net:
        row.update(nll=nll/len(xs),brier=brier/len(xs),bins=bins.tolist(),
                   forwards=3*512*(len(xs)+1),training=3*len(xs)*(len(xs)+1)//2)
    if direct:
        row["direct"] = endpoint(ncurve,nunseen)
    return row


def audit(panel,out):
    m = json.loads((out/"manifest.json").read_text())
    assert m["mode"] in ("smoke","panel") and m["cap"]==32 and m["parameters"]==9480
    for f,h in m["hashes"].items():
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h
    tasks = json.loads((panel/"manifest.json").read_text())["tasks"]
    assert hashlib.sha256(json.dumps(tasks,sort_keys=True).encode()).hexdigest()==m["panel"]
    shallow,costs = enumerate_costs(list(itertools.product(range(8),repeat=3)))
    check_panel(tasks,list(itertools.product(range(8),repeat=3)),shallow,costs,sorted(costs))
    tables = np.frombuffer(b"".join(sorted(costs)),dtype="u1").reshape(3971,512)
    smoke = m["mode"]=="smoke"
    indices = [0,1,16,17,32,48,64,65] if smoke else list(range(80))
    seeds = [7100] if smoke else list(range(7100,7105))
    assert m["indices"]==indices and m["seeds"]==seeds and m["expected"]==8*len(indices)*len(seeds)
    with (out/"events.jsonl").open() as events, (out/"analysis.tmp").open("w") as results:
        for seed,i,arm in itertools.product(seeds,indices,ARMS):
            row = trajectory(events,tables,tasks[i],seed,arm)
            print(json.dumps(row),file=results)
        assert next(events,None) is None
    (out/"analysis.tmp").replace(out/"analysis.jsonl")
    print("Verified",m["expected"],"paths and",len(indices)*len(seeds)*2,"direct curves")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    audit(*map(Path,sys.argv[1:]))
