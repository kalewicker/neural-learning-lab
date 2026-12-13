"""Intervene only during B, returning all C recipients to the original A state."""
import hashlib
import json
import random
import signal
import sys
import time
from pathlib import Path

from e07 import PANEL, tapes, worker
from e07b import training_worker
from e07c import PAIRS, build, checkpoint, recipients


def arms(a,p,u,seed):
    conditions = [("learned",a),("supplied",[p]),("sham",[u]),("empty",[])]
    random.Random(seed+27004).shuffle(conditions)
    return conditions


def run(mode,panel,out):
    size,orders,count = {"smoke":(2,1,8),"panel":(5,5,16)}[mode]
    start = time.monotonic()
    out.mkdir(parents=True,exist_ok=False)
    files = [Path("src/dnl/dsl.py"),Path("docs/e07c-v1.md"),Path("docs/e07d-v1.md")]
    files += [Path("experiments",name+".py") for name in
              ("e04","e05","e05_worker","e07","e07_worker","e07b","e07b_worker","e07c","e07d","vectors")]
    manifest = dict(mode=mode,panel=PANEL,python=sys.version,pairs=PAIRS[:size],
                    seeds=list(range(7300,7300+orders)),count=count,expected=size*orders*20*count,
                    hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    cases = list(build(panel))[:size]
    with training_worker() as train, worker("eval") as evaluate, (out/"log.jsonl").open("x") as log:
        for p,u,tasks in cases:
            for seed in manifest["seeds"]:
                def record(stage,lib,**result):
                    print(json.dumps(dict(parent=p,seed=seed,stage=stage,lib=lib,**result)),file=log,flush=True)

                def induce(name,lib):
                    streams = tapes(tasks["A" if name=="A" else "B"],seed)
                    if name!="A":
                        streams = [s[:4] for s in streams[:16]]+streams[16:]
                    result = train(lib,streams)
                    record(name,lib,**result)
                    return result["choices"]["primitive"]["accepted"]

                a = checkpoint(p,induce("A",[]))
                links = {}
                for name,lib in arms(a,p,u,seed):
                    for fork,config in recipients(a,induce(name,lib),p,u).items():
                        links.setdefault(tuple(config),[]).append([name,fork])
                for lib,paths in links.items():
                    record("C",lib,paths=paths,**evaluate(lib,tapes(tasks["C"][:count],seed)))
    (out/"elapsed.txt").write_text(str(time.monotonic()-start))


if __name__=="__main__":
    signal.alarm(900)
    run(sys.argv[1],*map(Path,sys.argv[2:]))
