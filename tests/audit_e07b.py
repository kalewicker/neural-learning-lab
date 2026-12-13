"""Replay shared traces and all policy decisions using the independent E07 tables."""
import hashlib
import json
import random
import sys
from pathlib import Path

from audit_e07 import M,T,U,V,cost,dataset,family,sig,verify


def nodes(rows):
    return sum(r["nodes"] for r in rows)


def traces(batch):
    return [(r["trace"],r["nodes"]) for r in batch["rows"]] if batch else None


def check_b(r,targets,shallow,old):
    seed,budget,lib = r["seed"],r["budget"],r["lib"]
    rows,hits = verify(r["base"],targets,seed,lib,shallow,[budget]*16+[32]*8)
    eligible = sorted(p for p,h in hits.items() if len(set(x[0] for x in h))>=3)
    assert sorted(r["candidates"])==eligible
    scores = dict(actual={},primitive={})
    savings,work,checks = {},{},{}
    for p in eligible:
        candidate = r["candidates"][p]
        h = hits[p]
        assert h==candidate["support"]
        checks[p] = 2*512*cost(p)*len(h)
        assert candidate["verification"]==checks[p]
        for rule in scores:
            gain = sum((x[4] if rule=="actual" else cost(p))-4 for x in h)-1-cost(p)
            assert candidate[rule]==gain
            scores[rule][p] = gain
        trial,_ = verify(candidate["trial"],targets[16:],seed,lib+[p],shallow,[32]*8)
        work[p] = nodes(trial)
        savings[p] = None if any(t["limited"] for t in rows[16:]+trial) else nodes(rows[16:])-work[p]
        assert candidate["saving"]==savings[p]
    assert set(r["choices"])=={"actual","primitive","utility"}
    for rule,choice in r["choices"].items():
        tested = eligible
        if rule!="utility":
            tested = sorted((p for p in eligible if scores[rule][p]>0),
                            key=scores[rule].get,reverse=True)[:1]
        valid = [p for p in tested if savings[p] is not None and
                 (savings[p]>0 or (rule!="utility" and savings[p]==0))]
        learned = [max(valid,key=savings.get)] if valid else []
        assert choice==dict(tested=tested,accepted=learned)
        if old and rule=="actual":
            assert old["accepted"]==learned and old["lib"]==lib
            assert traces(old["base"])==traces(r["base"])
            if tested:
                p = tested[0]
                assert old["proposal"]==dict(body=p,gain=scores[rule][p],support=hits[p],
                    digest=hashlib.sha256(p.encode()).hexdigest(),verification=checks[p])
                assert traces(old["trial"])==traces(r["candidates"][p]["trial"])
            else:
                assert old["proposal"] is old["trial"] is None
        parents = {i for p in learned for i,_,_,slot,_,_ in hits[p] if slot and sig(lib[slot-1])==sig(M)}
        yield dict(seed=seed,budget=budget,name=r["name"],rule=rule,accepted=learned,
                   m2=any(sig(p)==sig(T) for p in learned),parents=len(parents),
                   support=max([len({x[0] for x in h}) for p,h in hits.items() if sig(p)==sig(T)]+[0]),
                   eligible=len(eligible),tested=tested,mining=nodes(rows[:16]),selection=nodes(rows[16:]),
                   trial=sum(work[p] for p in tested),verification=sum(checks[p] for p in tested),
                   savings=[savings[p] for p in tested])


def audit(panel,prior,original,out):
    m = json.loads((out/"manifest.json").read_text())
    ref = json.loads((original/"manifest.json").read_text())
    assert m["prior"]==ref["prior"] and m["panel"]==ref["panel"]
    assert ref["hashes"].items()<=m["hashes"].items()
    for f,h in m["hashes"].items():
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h
    assert m["mode"] in ("panel","smoke")
    smoke = m["mode"]=="smoke"
    count = 8 if smoke else 16
    blocks = [[s,k] for s in range(7100,7105) for k in (4,32)]
    blocks = blocks[:2] if smoke else [[s,4] for s in range(7200,7210)]+blocks
    assert m["blocks"]==blocks and count==m["count"]
    old_b = {(r["seed"],r["budget"],r["name"]):r for r in map(json.loads,(original/"b.jsonl").read_text().splitlines())}
    old_c = {(r["seed"],r["budget"],r["name"],r["fork"],r["task"]):r
             for r in map(json.loads,(original/"analysis.jsonl").read_text().splitlines())}
    source = (prior/"training.jsonl").read_bytes()
    assert hashlib.sha256(source).hexdigest()==m["prior"]
    a = {(r["seed"],r["source"]):r for r in map(json.loads,source.splitlines())}
    shallow,_,train = dataset(panel,m)
    tasks = family(shallow,train)
    def encode(t):
        return {"?":"?","rotl1":"r","xor":"x","sub":"s","add":"a"}[t[0]]+"".join(map(encode,t[1:]))
    assignments = {}
    b_rows = []
    stream = map(json.loads,(out/"b.jsonl").read_text().splitlines())
    for seed,budget in blocks:
        source_a = a[7100+seed%5,"M"]
        lib = list(map(encode,source_a["accepted"]))
        absent = list(map(encode,a[7100+seed%5,"D"]["accepted"]))
        assert all(sig(p)==sig(M) for p in lib)
        if lib:
            assert len({v[0] for v in source_a["proposal"]["support"]})>=3
        pair = [("access",lib),("deprived",[U])]
        random.Random(seed+17000+budget).shuffle(pair)
        for name,enabled in pair+[("intact",lib+[U]),("absent",absent),("diverse",lib)]:
            r = next(stream)
            assert (r["seed"],r["budget"],r["name"],r["lib"])==(seed,budget,name,enabled)
            if name in ("deprived","absent"):
                assert all(sig(p)!=sig(M) for p in enabled)
            old = old_b[seed,budget,name] if seed<7200 else None
            for result in check_b(r,tasks["D" if name=="diverse" else "B"],shallow,old):
                b_rows.append(result)
                learned = result["accepted"]
                other = [] if result["m2"] else learned
                for fork,expected in dict(native=lib+learned,transplant=lib+learned+[V],
                                          remove=lib+other+[V],sham=lib+learned,rescue=lib+other+[T,V]).items():
                    if fork=="remove":
                        assert all(sig(p)!=sig(T) for p in expected)
                    assignments[seed,budget,name,result["rule"],fork] = expected
    assert next(stream,None) is None
    seen = set()
    n = 0
    with (out/"c.jsonl").open() as stream,(out/"analysis.tmp").open("w") as log:
        for line in stream:
            batch = json.loads(line)
            seed,lib = batch["seed"],batch["lib"]
            key = seed,tuple(lib)
            assert key not in seen and batch["links"]
            seen.add(key)
            rows,_ = verify(batch,tasks["C"][:count],seed,lib,shallow,[32]*count)
            for budget,name,rule,fork in batch["links"]:
                assert assignments.pop((seed,budget,name,rule,fork))==lib
                for i,row in enumerate(rows):
                    slot = row["selected"][0]
                    use = bool(slot and sig(lib[slot-1])==sig(T))
                    record = dict(seed=seed,budget=budget,name=name,fork=fork,task=i,lib=lib,
                                  used_m2=use,**row)
                    if seed<7200 and rule=="actual":
                        previous = old_c[seed,budget,name,fork,i]
                        assert record==dict(previous,cpu=row["cpu"])
                    print(json.dumps(dict(record,rule=rule)),file=log)
                    n += 1
    assert not assignments and n==m["expected"]==75*count*len(blocks)
    (out/"induction.json").write_text(json.dumps(b_rows))
    (out/"analysis.tmp").replace(out/"analysis.jsonl")
    print("Verified",len(b_rows),"policy decisions,",len(seen)*count,"physical C paths and",n,"assignments.")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    audit(*map(Path,sys.argv[1:]))
