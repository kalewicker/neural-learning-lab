"""Trusted E03 driver. Data leave this process only as public configurations and replies."""
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from vectors import costs

PANEL = "35469cd3a35d5890e95f9f020a22d35449b7fc6d72cdc010be4567af3b3816dd"
ARMS = {f"{p}{label}":(p,k,n) for label,k,n in
        [("128",128,3971),("8",8,3971),("cut",128,2048)] for p in "RS"}
ARMS.update(N=("N",128,3971),H=("H",128,3971))


def send(proc,value):
    print(json.dumps(value),file=proc.stdin,flush=True)


def run(mode,panel,out):
    start = time.monotonic()
    tasks = json.loads((panel/"manifest.json").read_text())["tasks"]
    if hashlib.sha256(json.dumps(tasks,sort_keys=True).encode()).hexdigest()!=PANEL:
        raise ValueError("panel changed")
    if np.__version__!="2.2.6" or mode not in ("smoke","panel"):
        raise ValueError("configuration")
    indices = [0,1,16,17,32,48,64,65] if mode=="smoke" else list(range(80))
    seeds = [7100] if mode=="smoke" else list(range(7100,7105))
    out.mkdir(parents=True,exist_ok=False)
    files = [Path(p) for p in ("docs/e03-v1.md","experiments/e03_worker.py","experiments/e03.py",
                              "experiments/vectors.py","src/dnl/dsl.py")]
    manifest = dict(mode=mode,panel=PANEL,indices=indices,seeds=seeds,cap=32,arms=ARMS,
                    parameters=3*(24*64+64+64*24+24),numpy=np.__version__,python=sys.version,
                    expected=len(indices)*len(seeds)*8,
                    hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    tables = sorted(costs()[1])
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        shutil.copyfile("experiments/e03_worker.py",tmp/"worker.py")
        (tmp/"public.bin").write_bytes(b"".join(tables))
        env = dict(OPENBLAS_NUM_THREADS="1",VECLIB_MAXIMUM_THREADS="1",OMP_NUM_THREADS="1")
        with (out/"events.jsonl").open("x") as log, subprocess.Popen(
            [sys.executable,"-I","worker.py"],cwd=tmp,env=env,
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True
        ) as proc:
            try:
                for seed in seeds:
                    for i in indices:
                        truth = [tables[j] for j in tasks[i]["ids"]]
                        for name,arm in ARMS.items():
                            send(proc,[*arm,seed])
                            seen = set()
                            for q in range(33):
                                line = proc.stdout.readline(32768)
                                if not line.endswith("\n"):
                                    raise ValueError("bad worker frame")
                                e = json.loads(line)
                                x = e["x"]
                                if x is not None and (type(x)!=int or not 0<=x<512 or x in seen or q==32):
                                    raise ValueError("invalid query")
                                reply = None if x is None else [t[x] for t in truth]
                                print(json.dumps(dict(seed=seed,task=i,arm=name,q=q,reply=reply,**e)),
                                      file=log,flush=True)
                                if x is None:
                                    break
                                seen.add(x)
                                send(proc,reply)
                send(proc,None)
                if proc.wait(timeout=5) or proc.stdout.read(1):
                    raise RuntimeError("worker failure")
            finally:
                if proc.poll() is None:
                    proc.kill()
    (out/"elapsed.txt").write_text(str(time.monotonic()-start))


if __name__=="__main__":
    signal.alarm(900)
    run(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]))
