"""Offline E04 verifier. Rebuild all syntax ranks as vectorized semantic tables."""
import hashlib
import itertools
import json
import random
import sys
from pathlib import Path

import numpy as np
from audit_vectors import enumerate_costs, check_panel

ARMS = ["P","P2","M","N","Q","MN","NQ","I"]
GROUPS = ["source","M","N","plain","shallow","wrapM","wrapN"]
OPS = [np.add,np.subtract,np.bitwise_xor]


def rot(a):
    return ((a<<1)&7)+(a>>2)


def grammar(shallow,arm):
    base = np.array([list(t) for t in sorted(shallow)],dtype=np.int16)
    sizes = np.array([shallow[t] for t in sorted(shallow)])
    leaves = base[sizes==1]
    values = [base,rot(base)]
    nodes = [sizes,sizes+1]
    for fn in OPS:
        i,j = (np.indices((86,86)).reshape(2,-1) if fn==np.subtract else np.triu_indices(86))
        values.append(fn(base[i],base[j])&7)
        nodes.append(sizes[i]+sizes[j]+1)
    families = "" if arm in ("P","P2") else arm
    blocks = [("",np.vstack(values),np.concatenate(nodes))]
    a,b,c = (leaves[i] for i in np.indices((11,11,11)).reshape(3,-1))
    for name in families:
        if name in ("M","I"):
            v = rot(a)^((b+c)&7)
        elif name=="N":
            v = (rot(a)-((b+c)&7))&7
        else:
            v = rot(random.Random(7400).choice(OPS)(a,b^c)&7)
        blocks.append((name,v,np.full(1331,6)))
    data,work,priority,labels = [],[],[],[]
    for label,v,n in blocks:
        for w in range(2):
            data.append((rot(v) if w else v).astype("u1"))
            work.append(n+w)
            priority.append((np.full(len(n),4) if label else n)+w)
            labels.extend([label]*len(n))
    order = np.argsort(np.concatenate(priority),kind="stable")
    return np.vstack(data)[order],np.concatenate(work)[order],np.array(labels)[order]


def scalar_trace(data,nodes,calls,order,truth,limit):
    # First mismatch position determines the total visits owed for each rejected tree.
    support = data[:,order]
    lengths = np.argmax(support!=truth[order],axis=1)+1
    lengths[(support==truth[order]).all(axis=1)] = 33
    cost = np.cumsum(lengths*nodes)
    executed = np.cumsum(lengths*calls)
    idx = 0
    trace = []
    for q in range(33):
        if lengths[idx]<=q:
            idx = int(np.argmax(lengths>q))
        prev = int(cost[idx-1]) if idx else 0
        prior_calls = int(executed[idx-1]) if idx else 0
        work = prev+q*int(nodes[idx])
        if work>limit:
            fail = int(np.searchsorted(cost,limit,side="right"))
            prev = int(cost[fail-1]) if fail else 0
            prior_calls = int(executed[fail-1]) if fail else 0
            visits = (limit-prev)//int(nodes[fail])
            trace.append((False,fail,prev+visits*int(nodes[fail]),prior_calls+visits*int(calls[fail])))
            break
        trace.append((True,idx,work,prior_calls+q*int(calls[idx])))
    return trace


def endpoint(vals):
    first = next((q for q,v in enumerate(vals) if v==512),None)
    return dict(cost=first if first is not None else 32,first=first,
                sustained=next((q for q in range(33) if min(vals[q:])==512),None),
                first90=next((q for q,v in enumerate(vals) if v>=461),None),
                final=vals[-1]==512,auc=float(np.trapezoid(vals)/16384))


def verify_arm(events,arm,seeds,indices,targets,shallow,control,log):
    header = json.loads(next(events))
    data,nodes,labels = grammar(shallow,arm)
    calls = ((labels!="") & (labels!="I")).astype(int)
    assert header["count"]==len(data) and header["arm"]==arm and header["setup"]>=0
    definition = 0 if arm in ("P","P2") else 6*len(arm)
    cap = 600000 if arm=="P2" else 300000
    aliases = {row.tobytes() for row in data[labels!=""]}
    for seed in seeds:
        order = list(range(512))
        random.Random(seed).shuffle(order)
        order = order[:32]
        cache = {}
        for i in indices:
            truth = targets[i]
            traces = []
            for t in truth:
                key = t.tobytes()
                if key not in cache:
                    cache[key] = scalar_trace(data,nodes,calls,order,t,cap-definition)
                traces.append(cache[key])
            full,local,unseen,costs,local_costs,records = [],[],[],[],[],[]
            prev = [(True,0,0,0)]*3
            for q in range(33):
                if q:
                    assert json.loads(next(events))==[order[q-1],truth[:,order[q-1]].tolist()]
                name,s,j,budget,ok,ids,work,counts,cpu = json.loads(next(events))
                assert (name,s,j,budget)==(arm,seed,i,q) and cpu>=0
                state = prev.copy()
                for c in range(3):
                    state[c] = traces[c][q]
                    if not state[c][0]:
                        break
                assert ok==all(r[0] for r in state)
                assert list(zip(ids,work,counts))==[r[1:] for r in state]
                if ok:
                    prev = state
                selected = [r[1] for r in prev]
                correct = data[selected]==truth
                matches = correct.all(axis=0)
                full.append(int(matches.sum()))
                local.append(int(correct[0].sum()))
                unseen.append((full[-1]-int(matches[order[:q]].sum()))/(512-q))
                costs.append(sum(work)+definition)
                local_costs.append(work[0]+definition)
                records.append((selected,work))
                if not ok:
                    break
            if arm=="M":
                control[seed,i] = records
            if arm=="I":
                assert records==control[seed,i]
            for curve in (full,local,unseen):
                curve.extend([curve[-1]]*(33-len(curve)))
            result = endpoint(full)
            focus = endpoint(local)
            result.update(arm=arm,task=i,group=GROUPS[i//16],seed=seed,stop=q,limited=not ok,
                          definition=definition,work=costs[-1],calls=sum(counts),cpu=cpu,
                          expanded=sum(ids)+3,setup=header["setup"],templates=len(data),
                          exact_work=costs[result["cost"]] if result["first"] is not None else 3*cap,
                          focus=focus,focus_work=local_costs[focus["cost"]] if focus["first"] is not None else cap,
                          selected=labels[selected].tolist(),equivalent=[t.tobytes() in aliases for t in truth],
                          unseen_auc=float(np.trapezoid(unseen)/32),full=full,unseen=unseen)
            print(json.dumps(result),file=log)


def audit(panel,out):
    m = json.loads((out/"manifest.json").read_text())
    for f,h in m["hashes"].items():
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h
    plans = json.loads((panel/"manifest.json").read_text())["tasks"]
    assert hashlib.sha256(json.dumps(plans,sort_keys=True).encode()).hexdigest()==m["panel"]
    domain = list(itertools.product(range(8),repeat=3))
    shallow,costs = enumerate_costs(domain)
    tables = sorted(costs)
    check_panel(plans,domain,shallow,costs,tables)
    targets = [np.array([list(tables[j]) for j in p["ids"]],dtype="u1") for p in plans]
    for t in targets[16:48]:
        targets.append(np.vstack([rot(t[0]),t[1:]]))
    assert len({t.tobytes() for t in targets})==112
    for i in range(16):
        assert np.array_equal(targets[80+i][1:],targets[96+i][1:])
    assert m["mode"] in ("smoke","panel") and m["cap"]==32 and m["arms"]==ARMS
    smoke = m["mode"]=="smoke"
    indices = [0,16,32,48,64,65,80,96] if smoke else list(range(112))
    seeds = [7100] if smoke else list(range(7100,7105))
    assert m["indices"]==indices and m["seeds"]==seeds and m["expected"]==8*len(indices)*len(seeds)
    control = {}
    with (out/"events.jsonl").open() as events, (out/"analysis.tmp").open("w") as log:
        for arm in ARMS:
            verify_arm(events,arm,seeds,indices,targets,shallow,control,log)
        assert next(events,None) is None
    (out/"analysis.tmp").replace(out/"analysis.jsonl")
    print("Verified",m["expected"],"paths, including M versus inline ranks and node costs.")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    audit(*map(Path,sys.argv[1:]))
