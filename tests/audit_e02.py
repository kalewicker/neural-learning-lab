"""Reconstruct E02 from an independent scalar enumeration, without learner code."""
import hashlib
import itertools
import json
import math
import random
import sys
from collections import Counter
from decimal import Decimal, getcontext
from functools import lru_cache
from pathlib import Path

from audit_vectors import check_panel, enumerate_costs

getcontext().prec = 40


@lru_cache(None)
def term(n):
    return Decimal(n)*Decimal(n).ln()


def selector(tables):
    # Minimize weighted count-log-count in nats using decimal arithmetic.
    @lru_cache(256)
    def penalties(pool):
        result = []
        for x in range(512):
            counts = Counter(tables[j][x] for j in pool)
            result.append(sum(term(n) for n in counts.values())/len(pool))
        return result

    def choose(pools,seen):
        parts = [penalties(p) for p in pools if len(p)>1]
        scores = {i:sum(v[i] for v in parts) for i in range(512) if i not in seen}
        limit = min(scores.values())+Decimal("1e-12")*Decimal(2).ln()
        return min(i for i,s in scores.items() if s<=limit)
    return choose


def records(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def audit(panel,out):
    manifest = json.loads((out/"manifest.json").read_text())
    for name,h in manifest["hashes"].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==h
    assert manifest["mode"] in ("smoke","panel") and manifest["cap"]==32
    smoke = manifest["mode"]=="smoke"
    tasks = json.loads((panel/"manifest.json").read_text())["tasks"]
    assert hashlib.sha256(json.dumps(tasks,sort_keys=True).encode()).hexdigest()==manifest["panel"]
    domain = list(itertools.product(range(8),repeat=3))
    shallow,costs = enumerate_costs(domain)
    tables = sorted(costs)
    assert len(tables)==3971
    check_panel(tasks,domain,shallow,costs,tables)
    choose = selector(tables)
    reference = {(r["task"],r["seed"]):r for r in records(panel/"rows.jsonl")}
    assert len(reference)==1280
    rows = records(out/"tasks.jsonl")
    events = records(out/"events.jsonl")
    indices = [0,1,16,17,32,48,64,65] if smoke else list(range(80))
    seeds = [0,7100] if smoke else [0,*range(7100,7116)]
    assert indices==manifest["indices"] and seeds==manifest["seeds"]
    assert len(indices)*len(seeds)==manifest["expected"]
    for i,seed in itertools.product(indices,seeds):
        order = list(range(512))
        random.Random(seed).shuffle(order)
        target = tasks[i]["ids"]
        truth = list(zip(*(tables[j] for j in target)))
        pools = [tuple(range(3971))]*3
        curve,unseen,seen = [],[],set()
        previous = 3971**3
        score = work = wasted = 0
        for q in range(33):
            e = next(events)
            assert (e["task"],e["seed"],e["q"])==(i,seed,q)
            assert all(j in p for j,p in zip(target,pools))
            assert e["sizes"]==list(map(len,pools))
            pred = [min(p) for p in pools]
            assert e["pred"]==pred
            count = math.prod(map(len,pools))
            assert e["mass_denominator"]==count
            assert abs(e["gain"]-(math.log2(previous)-math.log2(count)))<1e-12
            wasted += int(q>0 and previous==count)
            previous = count
            predictions = zip(*(tables[j] for j in pred))
            correct = sum(a==b for a,b in zip(predictions,truth))
            curve.append(correct)
            unseen.append((correct-q)/(512-q))
            assert correct==e["correct"] and abs(unseen[-1]-e["unseen"])<1e-14
            assert work==e["filtering"]
            if count==1 or q==32:
                assert e["x"] is None and e["reply"] is None and score==e["selection"]
                break
            x = order[q] if seed else choose(pools,seen)
            if not seed:
                score += (512-q)*sum(len(p) for p in pools if len(p)>1)
            assert (x,score)==(e["x"],e["selection"]) and e["reply"]==list(truth[x])
            seen.add(x)
            work += sum(map(len,pools))
            pools = [tuple(j for j in p if tables[j][x]==y) for p,y in zip(pools,truth[x])]
        if seed:
            ref = reference[i,seed]
            assert (ref["cost"],ref["reads"],ref["first"] is not None)==(q,work,count==1)
        r = next(rows)
        assert r["cpu_ns"]>=0 and r["group"]==tasks[i]["group"]
        assert (r["task"],r["seed"],r["queries"],r["identified"])==(i,seed,q,count==1)
        assert (r["selection"],r["filtering"],r["wasted"])==(score,work,wasted)
        assert abs(r["bits"]-math.log2(3971**3/count))<1e-12
        exact = curve.index(512) if 512 in curve else None
        assert r["first_exact"]==r["sustained"]==exact
        assert r["final_exact"]==(exact is not None)
        assert r["cost"]==(32 if exact is None else exact)
        assert r["first90"]==next((j for j,v in enumerate(curve) if v>=461),None)
        for key,values,scale in (("auc",curve,512),("unseen_auc",unseen,1)):
            values.extend([values[-1]]*(32-q))
            assert abs(r[key]-(sum(values)-.5*(values[0]+values[-1]))/(32*scale))<1e-12
    assert next(rows,None) is None and next(events,None) is None
    print("Verified",manifest["expected"],"trajectories including truth coverage, actions, costs and E01 agreement.")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    audit(*map(Path,sys.argv[1:]))
