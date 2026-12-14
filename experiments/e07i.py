"""Run E07i with the E07h curricula and a separate screened learner."""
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

from e07 import PANEL, tapes, worker
from e07c import recipients
from e07g import build,FAMILIES
from e07h import curricula,LEVELS


@contextmanager
def screened_worker():
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        (tmp/"dnl").mkdir()
        (tmp/"dnl/__init__.py").touch()
        shutil.copyfile("src/dnl/dsl.py",tmp/"dnl/dsl.py")
        for name in ("e05_worker.py","e07_worker.py","e07b_worker.py","e07e_worker.py","e07f_worker.py","e07i_worker.py"):
            shutil.copyfile(Path("experiments")/name,tmp/name)
        cmd = [sys.executable,"-I","-S","-c",
               "import sys,runpy;sys.path.insert(0,'.');runpy.run_module('e07i_worker',run_name='__main__')"]
        with subprocess.Popen(cmd,cwd=tmp,env={},stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as proc:
            def invoke(lib,streams,policy):
                print(json.dumps(dict(lib=lib,tapes=streams,policy=policy)),file=proc.stdin,flush=True)
                return json.loads(proc.stdout.readline())
            try:
                yield invoke
                proc.stdin.close()
                if proc.wait(timeout=5) or proc.stdout.read(1):
                    raise RuntimeError("worker failure")
            finally:
                if proc.poll() is None:
                    proc.kill()


def run(mode,panel,out):
    size,orders,count = {"smoke":(1,1,8),"panel":(5,5,16)}[mode]
    start = time.monotonic()
    out.mkdir(parents=True,exist_ok=False)
    files = [Path("src/dnl/dsl.py"),Path("docs/e07f-v1.md"),Path("docs/e07g-v1.md"),Path("docs/e07h-v1.md"),Path("docs/e07i-v1.md")]
    files += [Path("experiments",name+".py") for name in
              ("e04","e05","e05_worker","e07","e07_worker","e07b","e07b_worker","e07c",
               "e07e_worker","e07f","e07f_worker","e07g","e07h","e07h_worker","e07i","e07i_worker","vectors")]
    manifest = dict(mode=mode,panel=PANEL,python=sys.version,pairs=FAMILIES[:size],arms=["screened"],levels=LEVELS,
                    seeds=list(range(7500,7500+orders)),count=count,expected=size*orders*20*count,
                    hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    cases = list(build(panel))[:size]
    with (screened_worker() as train, worker("eval") as evaluate,
          (out/"log.jsonl").open("x") as log):
        for p,u,levels,b,c in cases:
            for seed in manifest["seeds"]:
                def record(stage,lib,**result):
                    print(json.dumps(dict(parent=p,seed=seed,stage=stage,lib=lib,**result)),file=log,flush=True)

                clones,links = {},{}
                for level,tasks in curricula(levels,seed):
                    source = train([],tapes(tasks,seed),"acquire")
                    record("A",[],level=level,**source)
                    clones.setdefault(tuple(source["accepted"]),[]).append([level,"screened"])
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
