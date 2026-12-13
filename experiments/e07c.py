"""Trusted development driver for fresh parent functions."""
import hashlib
import json
import random
import signal
import sys
import time
from pathlib import Path

from dnl.dsl import INPUTS, catalogue
from e07 import PANEL, curricula, families, tapes, targets, worker
from e07_worker import BIND, compile_tree, cost, expression, signature
from e07b import training_worker

PAIRS = [("x?sr??","x?ar??"),("srx???","s?s?r?"),("a?ra??","s?ra??"),
         ("srs???","rx?s??"),("xr?x??","a?rs??")]


def build(panel):
    old = families(panel)
    vectors = targets(panel)
    seen = {t for t,_ in catalogue()}
    bg = sorted(t for t in seen if len(set(t))>1)
    for batch in [vectors,*curricula(vectors).values(),*old.values()]:
        seen.update(t for task in batch for t in task)
    keys = BIND.copy()
    random.Random(7311).shuffle(keys)

    def pack(first,start):
        pool = bg[start:start+26]
        return [(t,pool[2*i%26],pool[(2*i+1)%26]) for i,t in enumerate(first)]

    for p,u in PAIRS:
        a,b,c = [],[],[]
        for k in keys:
            def table(w):
                return bytes(map(compile_tree(expression(w+p,k)),INPUTS))
            if len(a)<24:
                x,y = table(""),table("n")
                if x!=y and x not in seen and y not in seen:
                    a.append(x)
                    b.append(y)
                    seen.update((x,y))
            else:
                z = table("rn")
                if z not in seen:
                    c.append(z)
                    seen.add(z)
                if len(c)==16:
                    break
        if len(c)!=16:
            raise ValueError(p)
        yield p,u,dict(A=pack(a,0),B=pack(b,26),C=pack(c,52),
                       D=pack([t[0] for t in old["D"]],26))


def checkpoint(p,learned):
    return [q for q in learned if cost(q)==6 and signature(q)==signature(p)]


def arms(a,u,seed):
    sham = [u] if a else []
    pair = [("access",a),("deprived",sham)]
    random.Random(seed+17004).shuffle(pair)
    return pair+[("intact",a+sham),("absent",[]),("diverse",a)]


def recipients(a,added,p,u):
    t,v = "n"+p,"n"+u
    rest = [q for q in added if signature(q)!=signature(t)]
    return dict(native=a+added,transplant=a+added+[v],remove=a+rest+[v],
                sham=a+added,rescue=a+rest+[t,v])


def run(mode,panel,out):
    size,count = {"smoke":(1,8),"panel":(5,16)}[mode]
    start = time.monotonic()
    out.mkdir(parents=True,exist_ok=False)
    files = [Path("src/dnl/dsl.py"),Path("docs/e07c-v1.md")]
    files += [Path("experiments",name+".py") for name in
              ("e04","e05","e05_worker","e07","e07_worker","e07b","e07b_worker","e07c","vectors")]
    manifest = dict(mode=mode,panel=PANEL,python=sys.version,pairs=PAIRS[:size],
                    seeds=list(range(7300,7300+size)),count=count,expected=size**2*25*count,
                    hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    cases = list(build(panel))[:size]
    with training_worker() as train, worker("eval") as evaluate, (out/"log.jsonl").open("x") as log:
        for p,u,tasks in cases:
            for seed in manifest["seeds"]:
                def record(stage,lib,**result):
                    print(json.dumps(dict(parent=p,seed=seed,stage=stage,lib=lib,**result)),file=log,flush=True)

                def induce(name,lib):
                    streams = tapes(tasks[{"A":"A","diverse":"D"}.get(name,"B")],seed)
                    if name!="A":
                        streams = [s[:4] for s in streams[:16]]+streams[16:]
                    result = train(lib,streams)
                    record(name,lib,**result)
                    return result["choices"]["primitive"]["accepted"]

                a = checkpoint(p,induce("A",[]))
                links = {}
                for name,lib in arms(a,u,seed):
                    for fork,config in recipients(a,induce(name,lib),p,u).items():
                        links.setdefault(tuple(config),[]).append([name,fork])
                for lib,paths in links.items():
                    record("C",lib,paths=paths,**evaluate(lib,tapes(tasks["C"][:count],seed)))
    (out/"elapsed.txt").write_text(str(time.monotonic()-start))


if __name__=="__main__":
    signal.alarm(900)
    run(sys.argv[1],*map(Path,sys.argv[2:]))
