"""Trusted E07b interventions. The learner receives no family names or private targets."""
import hashlib
import json
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from e07 import PANEL, conditions, families, forks, prefix, tapes, worker


@contextmanager
def training_worker():
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        (tmp/"dnl").mkdir()
        (tmp/"dnl/__init__.py").touch()
        shutil.copyfile("src/dnl/dsl.py",tmp/"dnl/dsl.py")
        for name in ("e05_worker.py","e07_worker.py","e07b_worker.py"):
            shutil.copyfile(Path("experiments")/name,tmp/name)
        cmd = [sys.executable,"-I","-S","-c",
               "import sys,runpy;sys.path.insert(0,'.');runpy.run_module('e07b_worker',run_name='__main__')"]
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
    blocks = [(7100,4),(7100,32)]
    if mode=="panel":
        blocks = [(s,4) for s in range(7200,7210)]+[(s,k) for s in range(7100,7105) for k in (4,32)]
    count = 8 if mode=="smoke" else 16
    source = (prior/"training.jsonl").read_bytes()
    files = [Path(p) for p in ("docs/e07b-v1.md","experiments/e07b.py",
            "experiments/e07b_worker.py","docs/e07-v1.md","src/dnl/dsl.py","experiments/e07.py",
            "experiments/e07_worker.py","experiments/e05_worker.py","experiments/e05.py",
            "experiments/e04.py","experiments/vectors.py")]
    manifest = dict(mode=mode,panel=PANEL,blocks=blocks,count=count,python=sys.version,
                    prior=hashlib.sha256(source).hexdigest(),expected=75*count*len(blocks),
                    hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    libs = {(r["seed"],r["source"]):list(map(prefix,r["accepted"])) for r in map(json.loads,source.splitlines())}
    tasks = families(panel)
    assignments = {}
    with (out/"b.jsonl").open("x") as log, training_worker() as train:
        for seed,budget in blocks:
            checkpoint = 7100+seed%5
            a = libs[checkpoint,"M"]
            for name,lib in conditions(a,libs[checkpoint,"D"],seed,budget):
                streams = tapes(tasks["D" if name=="diverse" else "B"],seed)
                record = train(lib,[s[:budget] for s in streams[:16]]+streams[16:])
                print(json.dumps(dict(seed=seed,budget=budget,name=name,lib=lib,**record)),file=log,flush=True)
                for rule,choice in record["choices"].items():
                    for fork,config in forks(a,choice["accepted"]).items():
                        assignments.setdefault((seed,tuple(config)),[]).append([budget,name,rule,fork])
    with (out/"c.jsonl").open("x") as log, worker("eval") as evaluate:
        for (seed,lib),links in assignments.items():
            result = evaluate(lib,tapes(tasks["C"][:count],seed))
            print(json.dumps(dict(seed=seed,lib=lib,links=links,**result)),file=log,flush=True)
    (out/"elapsed.txt").write_text(str(time.monotonic()-start))


if __name__=="__main__":
    signal.alarm(900)
    run(sys.argv[1],*map(Path,sys.argv[2:]))
