"""Private E06 controller. Uses existing E05 fits without target feedback."""
import hashlib
import itertools
import json
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from e04 import PANEL, targets


def run(mode,panel,prior,out):
    if mode not in ("smoke","panel") or np.__version__!="2.2.6":
        raise ValueError("invalid configuration")
    out.mkdir(exist_ok=False,parents=True)
    begin = time.monotonic()
    smoke = mode=="smoke"
    ids = [16,17,32,33,80,81,96,97] if smoke else [*range(16,48),*range(80,112)]
    seeds = [7100] if smoke else list(range(7100,7105))
    files = [Path(p) for p in ("docs/e06-v1.md","experiments/e06.py","experiments/e06_guide.py",
             "experiments/e06_worker.py","experiments/e05_worker.py","experiments/e04.py",
             "experiments/vectors.py","src/dnl/dsl.py","tests/audit_e06.py")]
    source = (prior/"training.jsonl").read_bytes()
    manifest = dict(mode=mode,panel=PANEL,ids=ids,seeds=seeds,python=sys.version,numpy=np.__version__,
                    prior=hashlib.sha256(source).hexdigest(),expected=len(ids)*len(seeds)*20,
                    hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    training = {r["seed"]:r for r in map(json.loads,source.splitlines()) if r["source"]=="M"}
    tasks = targets(panel)
    with tempfile.TemporaryDirectory() as folder,(out/"events.jsonl").open("x") as log:
        tmp = Path(folder)
        (tmp/"dnl").mkdir()
        (tmp/"dnl/__init__.py").touch()
        shutil.copyfile("src/dnl/dsl.py",tmp/"dnl/dsl.py")
        for name in ("e06_guide.py","e06_worker.py","e05_worker.py"):
            shutil.copyfile(Path("experiments")/name,tmp/name)
        cmd = [sys.executable,"-I","-c","import sys;sys.path.insert(0,'.');import e06_worker;e06_worker.main()"]
        env = dict(OPENBLAS_NUM_THREADS="1",VECLIB_MAXIMUM_THREADS="1",OMP_NUM_THREADS="1")
        with subprocess.Popen(cmd,cwd=tmp,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as proc:
            try:
                for active,seed,enabled,guide in itertools.product((False,True),seeds,(False,True),
                        ("size","neural","global","context","shuffled")):
                    block = training[seed]
                    teachers = [i for r in block["base"]["rows"] for i in r["trace"][-1][1]]
                    cfg = dict(seed=seed,active=active,lib=block["accepted"] if enabled else [],
                               teachers=teachers,mode=guide,count=len(ids))
                    print(json.dumps(cfg),file=proc.stdin,flush=True)
                    info = json.loads(proc.stdout.readline())
                    print(json.dumps(dict(cfg=cfg,enabled=enabled,**info)),file=log,flush=True)
                    for task in ids:
                        seen = set()
                        while True:
                            v = json.loads(proc.stdout.readline(65536))
                            if type(v)==dict:
                                print(json.dumps(v),file=log,flush=True)
                                break
                            if type(v)!=int or not 0<=v<512 or v in seen or len(seen)>=32:
                                raise ValueError("invalid action")
                            seen.add(v)
                            y = [t[v] for t in tasks[task]]
                            print(json.dumps([task,v,y]),file=log,flush=True)
                            print(json.dumps(y),file=proc.stdin,flush=True)
                proc.stdin.close()
                if proc.wait(timeout=5) or proc.stdout.read(1):
                    raise RuntimeError("worker failure")
            finally:
                if proc.poll() is None:
                    proc.kill()
    (out/"elapsed.txt").write_text(str(time.monotonic()-begin))


if __name__=="__main__":
    signal.alarm(900)
    run(sys.argv[1],*map(Path,sys.argv[2:]))
