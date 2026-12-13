"""Interactive cost-ordered verifier. Receives configurations and vector replies only."""
import hashlib
import json
import random
import time

import numpy as np
from dnl.dsl import INPUTS, vector
from e06_guide import language, fit, probabilities, ranking


def digest(order):
    return hashlib.sha256(np.asarray(order,dtype="<i4").tobytes()).hexdigest()


def query(entries,orders,pos,remaining,xs,ys):
    tests = remaining[:32]
    votes = [0]*len(tests)
    visits = calls = 0
    for j,p in enumerate(pos):
        incumbent = entries[orders[j][p]]
        for k in orders[j][p+1:p+33]:
            rival = entries[k]
            for x,y in zip(xs,ys):
                visits += rival[1]
                calls += int(bool(rival[2]))
                if rival[3](x)!=y[j]:
                    break
            else:
                for i,index in enumerate(tests):
                    visits += incumbent[1]+rival[1]
                    calls += int(bool(incumbent[2]))+int(bool(rival[2]))
                    votes[i] += incumbent[3](INPUTS[index])!=rival[3](INPUTS[index])
                break
    return tests[votes.index(max(votes))],visits,calls


def solve(lang,model,lib,seed,active):
    entries,_,costs,tokens,starts = lang
    start = time.process_time_ns()
    remaining = list(range(512))
    random.Random(seed).shuffle(remaining)
    orders = [list(range(len(entries)))]*3
    pos,visits = [0]*3,[0]*3
    xs,ys = [],[]
    calls = probes = probe_calls = rank_ns = 0
    ok = True
    trace = []
    for q in range(33):
        hashes = None
        if q==3 and ok and model is not None:
            begin = time.process_time_ns()
            probs = probabilities(model,xs,ys)
            orders = [ranking(p,costs,tokens,starts,k+1) for p,k in zip(probs,pos)]
            rank_ns = time.process_time_ns()-begin
            hashes = [digest(order) for order in orders]
        ids = [o[k] for o,k in zip(orders,pos)]
        action = None
        if q<32 and ok:
            if active and q>=3:
                action,n,c = query(entries,orders,pos,remaining,xs,ys)
                probes += n
                probe_calls += c
            else:
                action = remaining[0]
        trace.append([ok,ids,visits.copy(),calls,action,probes,probe_calls,hashes])
        if action is None:
            break
        remaining.remove(action)
        print(action,flush=True)
        xs.append(INPUTS[action])
        ys.append(vector(json.loads(input())))
        for j in range(3):
            offset = q
            while True:
                _,n,slot,fn,_ = entries[orders[j][pos[j]]]
                while offset<=q:
                    if visits[j]+n+6*len(lib)>300000:
                        ok = False
                        break
                    visits[j] += n
                    calls += int(bool(slot))
                    if fn(xs[offset])!=ys[offset][j]:
                        break
                    offset += 1
                if not ok or offset>q:
                    break
                pos[j] += 1
                offset = 0
            if not ok:
                break
    return dict(trace=trace,cpu=time.process_time_ns()-start,rank=rank_ns)


def main():
    languages = {}
    for line in __import__("sys").stdin:
        cfg = json.loads(line)
        seed,lib = cfg["seed"],cfg["lib"]
        key = json.dumps(lib)
        start = time.process_time_ns()
        if key not in languages:
            languages[key] = language(lib)
        lang = languages[key]
        setup = time.process_time_ns()-start
        order = list(range(512))
        random.Random(seed).shuffle(order)
        begin = time.process_time_ns()
        model,training = fit(cfg["mode"],seed,lib,cfg["teachers"],lang[0],[INPUTS[i] for i in order[:3]])
        print(json.dumps(dict(setup=setup,fit=time.process_time_ns()-begin,training=training)),flush=True)
        for _ in range(cfg["count"]):
            print(json.dumps(solve(lang,model,lib,seed,cfg["active"])),flush=True)


if __name__=="__main__":
    main()
