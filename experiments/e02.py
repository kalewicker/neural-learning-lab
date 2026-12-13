"""Private E02 controller. Run from the project root with PYTHONPATH=src."""
import hashlib
import json
import math
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from dnl.private_env import metrics
from vectors import costs

PANEL = "35469cd3a35d5890e95f9f020a22d35449b7fc6d72cdc010be4567af3b3816dd"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def send(proc, value):
    print(json.dumps(value),file=proc.stdin,flush=True)


def snapshot(proc, q, used):
    line = proc.stdout.readline(512)
    if not line.endswith("\n"):
        raise ValueError("bad frame")
    sizes,pred,x,score,work,cpu = json.loads(line)
    for values,lo in ((sizes,1),(pred,0)):
        if type(values)!=list or len(values)!=3 or any(
            type(v)!=int or not lo<=v<3971+lo for v in values
        ):
            raise ValueError("bad posterior")
    if any(type(v)!=int or v<0 for v in (score,work,cpu)):
        raise ValueError("bad counters")
    if q==32 or max(sizes)==1:
        if x is not None:
            raise ValueError("late query")
    elif type(x)!=int or not 0<=x<512 or x in used:
        raise ValueError("invalid query")
    return sizes,pred,x,score,work,cpu


def episode(proc, tables, task, seed, log):
    send(proc,seed)
    truth = [tables[j] for j in task["ids"]]
    curve, unseen, used = [], [], set()
    previous = 3971**3
    wasted = 0
    for q in range(33):
        sizes,pred,x,score,work,cpu = snapshot(proc,q,used)
        total = math.prod(sizes)
        wrong = set()
        for j,t in zip(pred,truth):
            if tables[j]!=t:
                wrong.update(i for i,(a,b) in enumerate(zip(tables[j],t)) if a!=b)
        if used & wrong or (total==1 and wrong):
            raise ValueError("contradictory prediction")
        curve.append(512-len(wrong))
        unseen.append(1-len(wrong)/(512-q))
        wasted += int(q>0 and total==previous)
        reply = None if x is None else [t[x] for t in truth]
        event = dict(task=task["task"],seed=seed,q=q,sizes=sizes,pred=pred,
                     correct=curve[-1],unseen=unseen[-1],selection=score,filtering=work,
                     mass_denominator=total,gain=math.log2(previous/total),x=x,reply=reply)
        print(json.dumps(event),file=log,flush=True)
        if x is None:
            break
        previous = total
        used.add(x)
        send(proc,reply)
    unseen += [unseen[-1]]*(32-q)
    return dict(task=task["task"],group=task["group"],seed=seed,queries=q,
                identified=total==1,selection=score,filtering=work,cpu_ns=cpu,
                wasted=wasted,bits=math.log2(3971**3/total),
                unseen_auc=sum(a+b for a,b in zip(unseen,unseen[1:]))/64,
                **metrics(curve,32))


def run(panel,out,mode):
    started = time.monotonic()
    tasks = json.loads((panel/"manifest.json").read_text())["tasks"]
    if digest(json.dumps(tasks,sort_keys=True).encode())!=PANEL:
        raise ValueError("wrong panel")
    indices = [0,1,16,17,32,48,64,65] if mode=="smoke" else list(range(80))
    seeds = [0,7100] if mode=="smoke" else [0,*range(7100,7116)]
    out.mkdir(exist_ok=False,parents=True)
    files = [Path("docs/e02-v1.md"), *Path("experiments").glob("*.py"),
             *Path("src/dnl").glob("*.py"),Path("tests/audit_e02.py"),Path("tests/audit_vectors.py")]
    manifest = dict(mode=mode,panel=PANEL,indices=indices,seeds=seeds,cap=32,
                    expected=len(indices)*len(seeds),python=sys.version,
                    hashes={str(f):digest(f.read_bytes()) for f in files})
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    tables = sorted(costs()[1])
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        shutil.copyfile("experiments/exact_worker.py",tmp/"worker.py")
        (tmp/"public.bin").write_bytes(b"".join(tables))
        with (out/"events.jsonl").open("x") as log, (out/"tasks.jsonl").open("x") as rows, \
             subprocess.Popen([sys.executable,"-I","-S","worker.py"],cwd=tmp,env={},
                              stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as proc:
            try:
                for i in indices:
                    for seed in seeds:
                        row = episode(proc,tables,tasks[i],seed,log)
                        print(json.dumps(row),file=rows,flush=True)
                send(proc,None)
                if proc.wait(timeout=5) or proc.stdout.read(1):
                    raise RuntimeError("worker failure")
            finally:
                if proc.poll() is None:
                    proc.kill()
    (out/"elapsed.txt").write_text(str(time.monotonic()-started))


if __name__=="__main__":
    mode,panel,out = sys.argv[1:]
    if mode not in ("smoke","panel"):
        raise ValueError(mode)
    signal.alarm(900)
    run(Path(panel),Path(out),mode)
