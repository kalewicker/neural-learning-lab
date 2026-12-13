"""Trusted E07 interventions. The learner receives no family names or private targets."""
import hashlib
import itertools
import json
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from dnl.dsl import INPUTS,catalogue
from e04 import PANEL,targets
from e05 import curricula,rotate,tapes
from e07_worker import patterns,expression,compile_tree,signature

M = "xr?a??"
U = "sr?a??"
T = "n"+M
V = "n"+U
FORKS = ("native","transplant","remove","sham","rescue")


def prefix(t):
    return {"?":"?","rotl1":"r","sub":"s","add":"a","xor":"x"}[t[0]]+"".join(map(prefix,t[1:]))


def families(panel):
    tasks = targets(panel)
    seen = {a for batch in curricula(tasks).values() for t in batch for a in t}
    keys = [(a+8,b+8,c) for a,b in itertools.permutations(range(3),2) for c in range(1,8)]
    random.Random(710).shuffle(keys)
    def table(p,k):
        return bytes(map(compile_tree(expression(p,k)),INPUTS))
    binds = keys[:16]+keys[32:40]
    b = [table(T,k) for k in binds]
    c = [table("r"+T,k) for k in keys[16:32]]
    shallow = [t for t,_ in catalogue() if len(set(t))>1 and t not in seen|set(b+c)]
    random.Random(7700).shuffle(shallow)
    pool = patterns(3,1).copy()
    random.Random(7701).shuffle(pool)
    d = []
    for p in pool:
        if signature(p) in (signature(M),signature(U)):
            continue
        t = table("n"+p,binds[len(d)])
        if t not in seen|set(b+c+d+shallow):
            d.append(t)
        if len(d)==24:
            break
    def pack(first,bg):
        return [(t,bg[2*i%len(bg)],bg[(2*i+1)%len(bg)]) for i,t in enumerate(first)]
    return dict(B=pack(b,shallow[:48]),D=pack(d,shallow[:48]),C=pack(c,shallow[48:]))


def conditions(a,d,seed,budget):
    paired = [("access",a),("deprived",[U])]
    random.Random(seed+17000+budget).shuffle(paired)
    return paired+[("intact",a+[U]),("absent",d),("diverse",a)]


def forks(a,added):
    others = [p for p in added if signature(p)!=signature(T)]
    return dict(native=a+added,transplant=a+added+[V],remove=a+others+[V],
                sham=a+added,rescue=a+others+[T,V])


@contextmanager
def worker(mode):
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        (tmp/"dnl").mkdir()
        (tmp/"dnl/__init__.py").touch()
        shutil.copyfile("src/dnl/dsl.py",tmp/"dnl/dsl.py")
        for name in ("e05_worker.py","e07_worker.py"):
            shutil.copyfile(Path("experiments")/name,tmp/name)
        cmd = [sys.executable,"-I","-S","-c",
               "import sys,runpy;sys.path.insert(0,'.');runpy.run_module('e07_worker',run_name='__main__')",mode]
        with subprocess.Popen(cmd,cwd=tmp,env={},stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as proc:
            def invoke(lib,streams):
                print(json.dumps(dict(lib=lib,tapes=streams)),file=proc.stdin,flush=True)
                return json.loads(proc.stdout.readline())
            try:
                yield invoke
                proc.stdin.close()
                if proc.wait(timeout=5) or proc.stdout.read(1):
                    raise RuntimeError("worker failure")
            finally:
                if proc.poll() is None:
                    proc.kill()


def run(mode,panel,prior,out):
    if mode not in ("smoke","panel"):
        raise ValueError(mode)
    start = time.monotonic()
    out.mkdir(parents=True,exist_ok=False)
    seeds = [7100] if mode=="smoke" else list(range(7100,7105))
    count = 8 if mode=="smoke" else 16
    source = (prior/"training.jsonl").read_bytes()
    files = [Path(p) for p in ("docs/e07-v1.md","src/dnl/dsl.py","experiments/e07.py",
            "experiments/e07_worker.py","experiments/e05_worker.py","experiments/e05.py",
            "experiments/e04.py","experiments/vectors.py")]
    manifest = dict(mode=mode,panel=PANEL,seeds=seeds,count=count,python=sys.version,
                    prior=hashlib.sha256(source).hexdigest(),expected=50*count*len(seeds),
                    hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    libs = {(r["seed"],r["source"]):list(map(prefix,r["accepted"])) for r in map(json.loads,source.splitlines())}
    tasks = families(panel)
    assignments = {}
    with (out/"b.jsonl").open("x") as log, worker("train") as train:
        for seed,budget in itertools.product(seeds,(4,32)):
            a = libs[seed,"M"]
            for name,lib in conditions(a,libs[seed,"D"],seed,budget):
                streams = tapes(tasks["D" if name=="diverse" else "B"],seed)
                record = train(lib,[s[:budget] for s in streams[:16]]+streams[16:])
                print(json.dumps(dict(seed=seed,budget=budget,name=name,lib=lib,**record)),file=log,flush=True)
                for fork,config in forks(a,record["accepted"]).items():
                    assignments.setdefault((seed,tuple(config)),[]).append([budget,name,fork])
    with (out/"c.jsonl").open("x") as log, worker("eval") as evaluate:
        for (seed,lib),links in assignments.items():
            result = evaluate(lib,tapes(tasks["C"][:count],seed))
            print(json.dumps(dict(seed=seed,lib=lib,links=links,**result)),file=log,flush=True)
    (out/"elapsed.txt").write_text(str(time.monotonic()-start))


if __name__=="__main__":
    signal.alarm(900)
    run(sys.argv[1],*map(Path,sys.argv[2:]))
