"""Independent table and ledger reconstruction for the sustained-transfer pilot."""
import hashlib
import itertools
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from audit_e07 import ARGS,CORES,dataset,evaluate,grammar
from audit_e07c import screen
from audit_e07i import Reference

ARMS = ["fresh","learned","shuffled","unrelated","fixed","cache","retrieval","frequency"]


def families(shallow,vectors,train):
    selected,_,bg,_ = screen(shallow,vectors,train,24)
    a,c = [],[]
    for p,keys in selected.items():
        for dest,prefix,bindings,start in ((a,p,keys[:24],0),(c,"rn"+p,keys[24:],52)):
            it = itertools.cycle(bg[start:start+26])
            dest.append([np.vstack([evaluate(prefix,ARGS[list(k)]),next(it),next(it)]) for k in bindings])
    assert len({t[0].tobytes() for block in a+c for t in block})==24*40
    return list(selected),a,c


def stream_blocks(train,seed):
    rng = random.Random(18000+seed)
    def shuffled(start,end):
        rows = [r for batch in train[:16] for r in batch[start:end]]
        rng.shuffle(rows)
        return [rows[i:i+end-start] for i in range(0,len(rows),end-start)]
    return dict(learned=train[:16],shuffled=[a+b for a,b in zip(shuffled(0,16),shuffled(16,24))],
                unrelated=[train[16+i%4] for i in range(16)])


def probe_grammar(ref,shallow,lib,mode,ranks):
    if lib:
        return grammar(shallow,lib)
    info = ref.info
    if mode=="library":
        return ref.data,info
    memory = Counter((info[k][3],info[k][4]) for k in ranks if info[k][3])
    freq = Counter(info[k][3][-6:] for k in ranks if info[k][3])
    def priority(i):
        size,_,_,body,binding = info[i]
        if mode=="frequency":
            return size,-freq[body[-6:]] if body else 0
        if not body:
            return 0
        prefixes = ("",) if mode=="cache" else ("","r","n","rn","nr")
        return 1 if any(body.startswith(w) and (body[len(w):],binding) in memory for w in prefixes) else 2
    perm = sorted(range(len(info)),key=priority)
    return ref.data[perm],[info[i] for i in perm]


def scalar(data,truth,order,nodes,slots,limit,width):
    # Rejected candidates pay through their first mismatch. Compute all slot
    # counts together from the paid prefix instead of rerunning each search.
    mismatch = data[:,order]!=truth[order]
    lengths = mismatch.argmax(axis=1)+1
    lengths[~mismatch.any(axis=1)] = 33
    cumulative = np.cumsum(lengths*nodes)
    idx = paid = 0
    calls = np.zeros(width+1,dtype=int)
    result = []
    for q in range(33):
        if lengths[idx]<=q:
            idx = int(np.argmax(lengths>q))
        before = int(cumulative[idx-1]) if idx else 0
        ok = before+q*int(nodes[idx])<=limit
        if not ok:
            idx = int(np.searchsorted(cumulative,limit,side="right"))
            before = int(cumulative[idx-1]) if idx else 0
            q = (limit-before)//int(nodes[idx])
        if idx>paid:
            calls += np.bincount(slots[paid:idx],weights=lengths[paid:idx],minlength=width+1).astype(int)
            paid = idx
        actual = calls.copy()
        actual[slots[idx]] += q
        result.append((ok,idx,before+q*int(nodes[idx]),actual[1:]))
        if not ok:
            break
    return result


def replay(r,tasks,ref,shallow,lib,mode="library",ranks=()):
    data,info = probe_grammar(ref,shallow,lib,mode,ranks)
    yield from replay_tables(r,tasks,lib,data,info)


def replay_tables(r,tasks,lib,data,info):
    nodes = np.array([x[1] for x in info])
    slots = np.array([x[2] for x in info])
    order = list(range(512))
    random.Random(r["seed"]).shuffle(order)
    definition = sum(len(p)+p.count("n") for p in lib)
    assert len(r["rows"])==len(tasks)
    for row,t in zip(r["rows"],tasks):
        traces = []
        for j,y in enumerate(t):
            stop = 86 if j else len(data)
            traces.append(scalar(data[:stop],y,order[:32],nodes[:stop],slots[:stop],1000000-definition,len(lib)))
        assert len(row["trace"])==min(map(len,traces))
        exact = []
        prev = [0]*3
        for q,(ok,ids,visits,calls) in enumerate(row["trace"]):
            fail = next((j for j,tr in enumerate(traces) if not tr[q][0]),3)
            state = [tr[q if j<=fail else q-1] for j,tr in enumerate(traces)]
            assert ok==(fail==3) and ids==[x[1] for x in state] and visits==[x[2] for x in state], (r["block"],r["arm"],q,ids,visits,[x[:3] for x in state])
            assert calls==sum(x[3] for x in state).tolist()
            if ok:
                prev = ids
            exact.append(np.array_equal(data[prev],t))
        assert row["nodes"]==sum(visits)+definition
        first = next((k for k,v in enumerate(exact) if v),32)
        yield dict(cost=first,final=exact[-1],responses=q,nodes=row["nodes"],limited=not ok,
                   calls=sum(calls),used=bool(slots[prev[0]]),cpu=row["cpu"])


def audit(panel,out):
    m = json.loads((out/"manifest.json").read_text())
    for file,digest in m["hashes"].items():
        assert hashlib.sha256(Path(file).read_bytes()).hexdigest()==digest
    seeds,horizon,n,h = {"panel":(list(range(7600,7605)),16,16,4),"smoke":([7600],2,4,2)}[m["mode"]]
    points = [0,1,2,4,8,16] if horizon==16 else [0,1,2]
    shallow,vectors,prior = dataset(panel,m)
    parents,train,test = families(shallow,vectors,prior)
    assert [m[k] for k in ("seeds","horizon","points","parents","arms")]==[seeds,horizon,points,parents,ARMS]
    probes = [t[0] for t in test[:n]]+[t[1] for t in test[:h]]+[t[0] for t in test[20:20+h]]
    reference = Reference(shallow)
    learned,checkpoints,stream = [],[],[]
    with (out/"log.jsonl").open() as src:
        for seed in seeds:
            batches = stream_blocks(train,seed)
            libs = {name:[] for name in batches}
            caches = {name:set() for name in batches}
            ranks = []
            for k in range(horizon+1):
                def read(stage,name):
                    r = json.loads(next(src))
                    assert [r[f] for f in ("seed","block","stage","arm")]==[seed,k,stage,name]
                    return r
                if k:
                    for name,blocks in batches.items():
                        r = read("train",name)
                        parent = parents[k-1] if name=="learned" else parents[16+(k-1)%4]
                        verified = reference.acquisition(dict(r,parent=parent,level=name),blocks[k-1],shallow,None)
                        if name=="shuffled":
                            verified.update(parent=None,found=None)
                        for p in r["accepted"]:
                            if p not in libs[name]:
                                libs[name].append(p)
                        touched = set()
                        for row in r["base"]["rows"][:16]:
                            ok,ids,_,_ = row["trace"][-1]
                            if ok:
                                if name=="learned":
                                    ranks.append(ids[0])
                                for idx in ids:
                                    if reference.info[idx][3]:
                                        touched.update(reference.buckets[reference.keys[idx].tobytes()])
                        assert len(touched)==r["touched"]
                        fills = len(touched-caches[name])
                        caches[name].update(touched)
                        index = (622080 if k==1 else 0)+3024*fills
                        storage = 129600+504*len(caches[name])+sum(map(len,libs[name]))
                        observations = sum(len(x["trace"])-1 for x in r["base"]["rows"])
                        learned.append(dict(verified,block=k,library=list(libs[name]),logical_fills=fills,
                            index=index,storage=storage,responses=observations,
                            work=index+verified["base"]+verified["checks"]+verified["trial"]))
                if k in points:
                    for name in ARMS:
                        r = read("probe",name)
                        mode = name if name in ARMS[5:] and k else "library"
                        lib = CORES[:16] if name=="fixed" else libs.get(name,[])
                        memory = ranks if mode!="library" else []
                        assert r["config"]==dict(mode=mode,lib=lib,ranks=memory)
                        for i,row in enumerate(replay(r,probes,reference,shallow,lib,mode,memory)):
                            group = "primary" if i<n else "retention" if i<n+h else "reversal"
                            checkpoints.append(dict(seed=seed,block=k,arm=name,task=i,group=group,**row))
                if k:
                    tasks = [t[2+(k-1)//2] for t in test[(k-1)%2:16:2]]
                    for name in ("fresh","learned"):
                        r = read("stream",name)
                        assert r["lib"]==libs.get(name,[])
                        for i,row in enumerate(replay(r,tasks,reference,shallow,r["lib"])):
                            stream.append(dict(seed=seed,block=k,arm=name,task=8*(k-1)+i+1,**row))
            print("Verified order",seed,flush=True)
        assert next(src,None) is None
    assert list(map(len,(learned,checkpoints,stream)))==m["expected"]==(
        [240,5760,1280] if horizon==16 else [6,192,32])
    (out/"verified.json").write_text(json.dumps(dict(training=learned,probes=checkpoints,stream=stream)))
    print("Verified",m["expected"])


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    audit(*map(Path,sys.argv[1:]))
