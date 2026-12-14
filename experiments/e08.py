"""E08 checkpoint forks and paired deployment streams."""
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
import hashlib
import json
import signal
import sys
import time
from pathlib import Path

import random

from dnl.dsl import catalogue
from e07 import PANEL, tapes, targets, curricula, families
from e07_worker import BIND,patterns
from e07g import table
from e07i import screened_worker

PARENTS = ("x?sr?? srx??? a?ra?? srs??? xr?x?? x?ar?? s?s?r? s?ra?? rx?s?? a?rs?? "
           "xs?r?? arx??? ar?x?? rx?a?? ras??? rss??? aa??r? s?xr?? xrs??? rs?x?? "
           "x?ra?? rax??? rsx??? sx??r?").split()
ARMS = ("fresh","learned","shuffled","unrelated","fixed","cache","retrieval","frequency")
CHECKPOINTS = (0,1,2,4,8,16)

@contextmanager
def probe_worker():
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        (tmp/"dnl").mkdir()
        (tmp/"dnl/__init__.py").touch()
        shutil.copyfile("src/dnl/dsl.py",tmp/"dnl/dsl.py")
        for name in ("e05_worker.py","e07_worker.py","e07b_worker.py","e07e_worker.py","e08_worker.py"):
            shutil.copyfile(Path("experiments")/name,tmp/name)
        cmd = [sys.executable,"-I","-S","-c",
               "import sys,runpy;sys.path.insert(0,'.');runpy.run_module('e08_worker',run_name='__main__')"]
        with subprocess.Popen(cmd,cwd=tmp,env={},stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as proc:
            def invoke(mode,lib,ranks,streams):
                print(json.dumps(dict(mode=mode,lib=lib,ranks=ranks,tapes=streams)),file=proc.stdin,flush=True)
                return json.loads(proc.stdout.readline())
            try:
                yield invoke
                proc.stdin.close()
                if proc.wait(timeout=5) or proc.stdout.read(1):
                    raise RuntimeError("worker failure")
            finally:
                if proc.poll() is None:
                    proc.kill()


def build(panel):
    vectors = targets(panel)
    seen = {t for t,_ in catalogue()}
    bg = sorted(t for t in seen if len(set(t))>1)
    for batch in [vectors,*curricula(vectors).values(),*families(panel).values()]:
        seen.update(t for task in batch for t in task)
    keys = BIND.copy()
    random.Random(7311).shuffle(keys)
    train,test = [],[]
    for p in PARENTS:
        a,c = [],[]
        for k in keys:
            if len(a)<24:
                x,y = table(p,k),table("n"+p,k)
                if x!=y and x not in seen and y not in seen:
                    a.append((x,*bg[2*(len(a)%13):2*(len(a)%13)+2]))
                    seen.update((x,y))
            else:
                z = table("rn"+p,k)
                if z not in seen:
                    j = 52+2*(len(c)%13)
                    c.append((z,*bg[j:j+2]))
                    seen.add(z)
                if len(c)==16:
                    break
        if len(c)!=16:
            raise ValueError(p)
        train.append(a)
        test.append(c)
    return train,test


def streams(train,seed):
    mining = [t for block in train[:16] for t in block[:16]]
    selection = [t for block in train[:16] for t in block[16:]]
    rng = random.Random(seed+18000)
    rng.shuffle(mining)
    rng.shuffle(selection)
    shuffled = [mining[16*i:16*i+16]+selection[8*i:8*i+8] for i in range(16)]
    return dict(learned=train[:16],shuffled=shuffled,unrelated=train[16:20]*4)


def run(mode,panel,out):
    seeds,horizon,n = {"smoke":([7600],2,2),"panel":(list(range(7600,7605)),16,4)}[mode]
    out.mkdir(parents=True,exist_ok=False)
    start = time.monotonic()
    files = [Path("src/dnl/dsl.py"),Path("docs/e08-v1.md"),Path("docs/e08-v2.md")]
    files += [Path("experiments",x+".py") for x in
              ("e04","e05","e05_worker","e07","e07_worker","e07b","e07b_worker","e07c",
               "e07e_worker","e07f","e07f_worker","e07g","e07h","e07i","e07i_worker","e08","e08_worker","vectors")]
    points = [k for k in CHECKPOINTS if k<=horizon]
    primary = 4 if mode=="smoke" else 16
    m = dict(mode=mode,seeds=seeds,horizon=horizon,points=points,parents=PARENTS,arms=ARMS,
             python=sys.version,panel=PANEL,expected=[len(seeds)*horizon*3,len(seeds)*len(points)*8*(primary+2*n),
             len(seeds)*horizon*16],hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    (out/"manifest.json").write_text(json.dumps(m,indent=2))
    train,test = build(panel)
    probes = [x[0] for x in test[:primary]]+[x[1] for x in test[:n]]+[x[0] for x in test[20:20+n]]
    with screened_worker() as acquire, probe_worker() as evaluate, (out/"log.jsonl").open("x") as log:
        for seed in seeds:
            batches = streams(train,seed)
            libs = {name:[] for name in batches}
            ranks = []
            for k in range(horizon+1):
                def record(stage,**data):
                    print(json.dumps(dict(seed=seed,block=k,stage=stage,**data)),file=log,flush=True)

                if k:
                    for name,blocks in batches.items():
                        result = acquire([],tapes(blocks[k-1],seed),"acquire")
                        record("train",arm=name,lib=[],**result)
                        for p in result["accepted"]:
                            if p not in libs[name]:
                                libs[name].append(p)
                        if name=="learned":
                            for row in result["base"]["rows"][:16]:
                                ok,ids,_,_ = row["trace"][-1]
                                if ok:
                                    ranks.append(ids[0])
                if k in points:
                    for name in ARMS:
                        guided = name in ("frequency","cache","retrieval") and k>0
                        lib = patterns(3,1)[:16] if name=="fixed" else libs.get(name,[])
                        config = dict(mode=name if guided else "library",lib=lib,ranks=ranks if guided else [])
                        record("probe",arm=name,config=config,**evaluate(**config,streams=tapes(probes,seed)))
                if k:
                    tasks = [test[i][2+(k-1)//2] for i in range((k-1)%2,16,2)]
                    for name in ("fresh","learned"):
                        lib = libs.get(name,[])
                        record("stream",arm=name,lib=lib,**evaluate("library",lib,[],tapes(tasks,seed)))
    (out/"elapsed.txt").write_text(str(time.monotonic()-start))


if __name__=="__main__":
    signal.alarm(900)
    run(sys.argv[1],*map(Path,sys.argv[2:]))
