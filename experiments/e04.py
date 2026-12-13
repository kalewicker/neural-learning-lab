"""Private E04 controller. Only inputs and their charged replies enter the worker."""
import hashlib
import json
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from dnl.dsl import INPUTS
from vectors import costs

PANEL = "35469cd3a35d5890e95f9f020a22d35449b7fc6d72cdc010be4567af3b3816dd"
ARMS = ["P","P2","M","N","Q","MN","NQ","I"]


def targets(panel):
    plans = json.loads((panel/"manifest.json").read_text())["tasks"]
    if hashlib.sha256(json.dumps(plans,sort_keys=True).encode()).hexdigest()!=PANEL:
        raise ValueError("invalid panel")
    tables = sorted(costs()[1])
    tasks = [tuple(tables[j] for j in p["ids"]) for p in plans]
    for a,b,c in tasks[16:48]:
        tasks.append((bytes((v*2%8+v//4) for v in a),b,c))
    if len(set(tasks))!=112:
        raise ValueError("duplicate vector")
    return tasks


def send(proc,value):
    print(json.dumps(value),file=proc.stdin,flush=True)


def receive(proc):
    line = proc.stdout.readline(512)
    if not line.endswith("\n"):
        raise ValueError("invalid frame")
    return json.loads(line)


def run(mode,panel,out):
    if mode not in ("smoke","panel"):
        raise ValueError(mode)
    start = time.monotonic()
    indices = [0,16,32,48,64,65,80,96] if mode=="smoke" else list(range(112))
    seeds = [7100] if mode=="smoke" else list(range(7100,7105))
    out.mkdir(parents=True,exist_ok=False)
    files = [Path(p) for p in ("docs/e04-v1.md","experiments/e04_worker.py","experiments/e04.py",
                              "experiments/vectors.py","src/dnl/dsl.py")]
    manifest = dict(mode=mode,panel=PANEL,indices=indices,seeds=seeds,cap=32,arms=ARMS,
                    expected=len(indices)*len(seeds)*8,python=sys.version,
                    hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    tasks = targets(panel)
    with tempfile.TemporaryDirectory() as folder, (out/"events.jsonl").open("x") as log:
        tmp = Path(folder)
        (tmp/"dnl").mkdir()
        (tmp/"dnl/__init__.py").touch()
        shutil.copyfile("src/dnl/dsl.py",tmp/"dnl/dsl.py")
        shutil.copyfile("experiments/e04_worker.py",tmp/"worker.py")
        for arm in ARMS:
            cmd = [sys.executable,"-I","-S","-c",
                   "import sys,runpy;sys.path.insert(0,'.');runpy.run_module('worker',run_name='__main__')",arm]
            with subprocess.Popen(cmd,cwd=tmp,env={},stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE,text=True) as proc:
                try:
                    count,setup = receive(proc)
                    print(json.dumps(dict(arm=arm,count=count,setup=setup)),file=log,flush=True)
                    for seed in seeds:
                        order = list(range(512))
                        random.Random(seed).shuffle(order)
                        for i in indices:
                            send(proc,"begin")
                            for q in range(33):
                                x = order[q-1] if q else None
                                y = [t[x] for t in tasks[i]] if q else None
                                if q:
                                    print(json.dumps([x,y]),file=log,flush=True)
                                    send(proc,[INPUTS[x],y])
                                ok,ids,work,calls,cpu = receive(proc)
                                if type(ok)!=bool or any(type(v)!=list or len(v)!=3 or
                                    any(type(j)!=int or j<0 for j in v) for v in (ids,work,calls)):
                                    raise ValueError("invalid snapshot")
                                print(json.dumps([arm,seed,i,q,ok,ids,work,calls,cpu]),file=log,flush=True)
                                if not ok:
                                    break
                    send(proc,"stop")
                    if proc.wait(timeout=5) or proc.stdout.read(1):
                        raise RuntimeError("worker failure")
                finally:
                    if proc.poll() is None:
                        proc.kill()
    (out/"elapsed.txt").write_text(str(time.monotonic()-start))


if __name__=="__main__":
    signal.alarm(900)
    run(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]))
