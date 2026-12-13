"""Private curriculum and post-training forks for E05."""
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

from dnl.dsl import INPUTS
from e04 import PANEL, targets
from vectors import costs, motif


def rotate(t):
    return bytes((x*2)%8+x//4 for x in t)


def curricula(tasks):
    keys = [(a,b,c) for a,b in itertools.permutations(range(3),2) for c in range(1,8)]
    random.Random(710).shuffle(keys)
    m,n = [[motif(op,k) for k in keys] for op in ("xor","sub")]
    exclude = set(m+n)
    for t in tasks:
        exclude.update(t)
    fresh = sorted(t for t,c in costs()[1].items() if c==6 and t not in exclude)
    random.Random(7500).shuffle(fresh)
    bg = [t[1:] for t in tasks[:16]]+[tuple(fresh[i:i+2]) for i in range(0,16,2)]
    result = {}
    for name,first in [("M",m[:16]+m[32:40]),("N",n[:16]+n[32:40]),("D",fresh[16:40])]:
        result[name] = [(rotate(a) if i>=16 and i%2 else a,*bg[i]) for i,a in enumerate(first)]
    return result


def forks(learned):
    leaf = ["?"]
    rot = ["rotl1",leaf]
    plus = ["add",leaf,leaf]
    m,n = ["xor",rot,plus],["sub",rot,plus]
    q,z = [["rotl1",[random.Random(seed).choice(["add","sub","xor"]),leaf,[op,leaf,leaf]]]
           for seed,op in [(7400,"xor"),(7501,"sub")]]
    libs = dict(L=learned,P=[],P2=[],M=[m],N=[n],Q=[q],LQ=learned+[q],
                ZQ=[z,q] if learned else [q],Z=[z])
    return {k:dict(lib=v,cap=600000 if k=="P2" else 300000) for k,v in libs.items()}


def tapes(tasks,seed):
    order = list(range(512))
    random.Random(seed).shuffle(order)
    return [[[INPUTS[i],[t[i] for t in task]] for i in order[:32]] for task in tasks]


@contextmanager
def worker(mode):
    with tempfile.TemporaryDirectory() as root:
        tmp = Path(root)
        (tmp/"dnl").mkdir()
        (tmp/"dnl/__init__.py").touch()
        shutil.copyfile("src/dnl/dsl.py",tmp/"dnl/dsl.py")
        shutil.copyfile("experiments/e05_worker.py",tmp/"worker.py")
        cmd = [sys.executable,"-I","-S","-c",
               "import sys,runpy;sys.path.insert(0,'.');runpy.run_module('worker',run_name='__main__')",mode]
        with subprocess.Popen(cmd,cwd=tmp,env={},stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as p:
            def invoke(**data):
                print(json.dumps(data),file=p.stdin,flush=True)
                return json.loads(p.stdout.readline())
            try:
                yield invoke
                p.stdin.close()
                if p.wait(timeout=5) or p.stdout.read(1):
                    raise RuntimeError("worker failure")
            finally:
                if p.poll() is None:
                    p.kill()


def run(mode,panel,out):
    if mode not in ("smoke","panel"):
        raise ValueError(mode)
    start = time.monotonic()
    out.mkdir(parents=True,exist_ok=False)
    ids = [16,17,32,33,80,81,96,97] if mode=="smoke" else [*range(16,48),*range(80,112)]
    seeds = [7100] if mode=="smoke" else list(range(7100,7105))
    files = [Path(f) for f in ("docs/e05-v1.md","src/dnl/dsl.py","experiments/e05_worker.py",
                              "experiments/e05.py","experiments/e04.py","experiments/vectors.py")]
    manifest = dict(mode=mode,seeds=seeds,ids=ids,panel=PANEL,python=sys.version,
                    expected=27*len(ids)*len(seeds),
                    hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    tasks = targets(panel)
    dev = [tasks[i] for i in ids]
    training = curricula(tasks)
    learned = {}
    with (out/"training.jsonl").open("x") as log, worker("train") as train:
        for seed,name in itertools.product(seeds,training):
            record = train(tapes=tapes(training[name],seed))
            learned[seed,name] = record["accepted"]
            print(json.dumps(dict(seed=seed,source=name,**record)),file=log,flush=True)
    with (out/"evaluation.jsonl").open("x") as log, worker("eval") as evaluate:
        for seed in seeds:
            streams = tapes(dev,seed)
            configs = {}
            for name in training:
                for arm,config in forks(learned[seed,name]).items():
                    configs.setdefault(json.dumps(config),[]).append([name,arm])
            for key,assignments in configs.items():
                data = json.loads(key)
                result = evaluate(tapes=streams,**data)
                print(json.dumps(dict(seed=seed,assignments=assignments,**data,**result)),file=log,flush=True)
    (out/"elapsed.txt").write_text(str(time.monotonic()-start))


if __name__=="__main__":
    signal.alarm(900)
    run(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]))
