"""Vary only A recurrence with the frozen E07f learner."""
import hashlib
import json
import random
import signal
import sys
import time
from pathlib import Path

from dnl.dsl import INPUTS,catalogue
from e07 import PANEL,curricula,families,tapes,targets,worker
from e07_worker import BIND,compile_tree,expression,patterns,signature
from e07c import PAIRS,recipients
from e07f import ARMS,training_worker

FAMILIES = (("xs?r??","rss???"),("arx???","aa??r?"),("ar?x??","s?xr??"),
            ("rx?a??","xrs???"),("ras???","rs?x??"))
LEVELS = ("full","half","zero")


def table(body,key):
    return bytes(map(compile_tree(expression(body,key)),INPUTS))


def mix(base,noise,level):
    if level not in LEVELS or len(base)!=24 or len(noise)!=24:
        raise ValueError("invalid curriculum")
    return [row if level=="full" or (level=="half" and i%2==0) else (noise[i],*row[1:])
            for i,row in enumerate(base)]


def build(panel):
    vectors = targets(panel)
    seen = {t for t,_ in catalogue()}
    bg = sorted(t for t in seen if len(set(t))>1)
    for batch in [vectors,*curricula(vectors).values(),*families(panel).values()]:
        seen.update(t for task in batch for t in task)
    keys = BIND.copy()
    random.Random(7311).shuffle(keys)
    selected = {}
    for pairs in (PAIRS,FAMILIES):
        for column in zip(*pairs):
            for p in column:
                a,b,c = [],[],[]
                for k in keys:
                    if len(a)<24:
                        x,y = table(p,k),table("n"+p,k)
                        if x!=y and x not in seen and y not in seen:
                            a.append(x)
                            b.append(y)
                            seen.update((x,y))
                    else:
                        z = table("rn"+p,k)
                        if z not in seen:
                            c.append(z)
                            seen.add(z)
                        if len(c)==16:
                            break
                if len(c)!=16:
                    raise ValueError(p)
                selected[p] = a,b,c

    def pack(outputs,start):
        return [(t,bg[start+2*i%26],bg[start+(2*i+1)%26]) for i,t in enumerate(outputs)]

    for i,(p,u) in enumerate(FAMILIES):
        cores = patterns(3,1).copy()
        bindings = BIND.copy()
        random.Random(7410+i).shuffle(cores)
        random.Random(7420+i).shuffle(bindings)
        blocked = {table(p,k) for k in bindings}
        used = {signature(p),signature(u)}
        noise = []
        for q in cores:
            if signature(q) in used:
                continue
            for k in bindings:
                x = table(q,k)
                if x not in seen and x not in blocked:
                    noise.append(x)
                    seen.add(x)
                    used.add(signature(q))
                    break
            if len(noise)==24:
                break
        a,b,c = selected[p]
        yield p,u,{level:mix(pack(a,0),noise,level) for level in LEVELS},pack(b,26),pack(c,52)


def run(mode,panel,out):
    size,orders,count = {"smoke":(1,1,8),"panel":(5,5,16)}[mode]
    start = time.monotonic()
    out.mkdir(parents=True,exist_ok=False)
    files = [Path("src/dnl/dsl.py"),Path("docs/e07f-v1.md"),Path("docs/e07g-v1.md")]
    files += [Path("experiments",name+".py") for name in
              ("e04","e05","e05_worker","e07","e07_worker","e07b","e07b_worker","e07c",
               "e07e_worker","e07f","e07f_worker","e07g","vectors")]
    manifest = dict(mode=mode,panel=PANEL,python=sys.version,pairs=FAMILIES[:size],arms=ARMS,levels=LEVELS,
                    seeds=list(range(7400,7400+orders)),count=count,expected=size*orders*75*count,
                    hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    cases = list(build(panel))[:size]
    with training_worker() as train, worker("eval") as evaluate, (out/"log.jsonl").open("x") as log:
        for p,u,levels,b,c in cases:
            for seed in manifest["seeds"]:
                def record(stage,lib,**result):
                    print(json.dumps(dict(parent=p,seed=seed,stage=stage,lib=lib,**result)),file=log,flush=True)

                clones,links = {},{}
                for level,tasks in levels.items():
                    source = train([],tapes(tasks,seed),"acquire")
                    record("A",[],level=level,**source)
                    libraries = dict(single=source["single"]["choices"]["primitive"]["accepted"],
                                     multiple=source["multiple"]["accepted"],empty=[],sham=[u],supplied=[p])
                    for name,lib in libraries.items():
                        clones.setdefault(tuple(lib),[]).append([level,name])
                streams = tapes(b,seed)
                for lib,paths in clones.items():
                    result = train(lib,[s[:4] for s in streams[:16]]+streams[16:],"priority")
                    record("B",lib,paths=paths,**result)
                    added = result["choices"]["primitive"]["accepted"]
                    for fork,config in recipients([],added,p,u).items():
                        links.setdefault(tuple(config),[]).extend([*path,fork] for path in paths)
                for lib,paths in links.items():
                    record("C",lib,paths=paths,**evaluate(lib,tapes(c[:count],seed)))
    (out/"elapsed.txt").write_text(str(time.monotonic()-start))


if __name__=="__main__":
    signal.alarm(900)
    run(sys.argv[1],*map(Path,sys.argv[2:]))
