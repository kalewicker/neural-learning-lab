"""Learn A from scratch and isolate what its accepted entry changes during B."""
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
from e07c import PAIRS, build, recipients

ARMS = ("single","multiple","empty","sham","supplied")
FAMILIES = (PAIRS[1],PAIRS[3])


@contextmanager
def training_worker():
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        (tmp/"dnl").mkdir()
        (tmp/"dnl/__init__.py").touch()
        shutil.copyfile("src/dnl/dsl.py",tmp/"dnl/dsl.py")
        for name in ("e05_worker.py","e07_worker.py","e07b_worker.py","e07e_worker.py","e07f_worker.py"):
            shutil.copyfile(Path("experiments")/name,tmp/name)
        cmd = [sys.executable,"-I","-S","-c",
               "import sys,runpy;sys.path.insert(0,'.');runpy.run_module('e07f_worker',run_name='__main__')"]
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
    orders,count = {"smoke":(1,8),"panel":(5,16)}[mode]
    start = time.monotonic()
    out.mkdir(parents=True,exist_ok=False)
    files = [Path("src/dnl/dsl.py"),Path("docs/e07c-v1.md"),Path("docs/e07d-v1.md"),Path("docs/e07e-v1.md"),Path("docs/e07f-v1.md")]
    files += [Path("experiments",name+".py") for name in
              ("e04","e05","e05_worker","e07","e07_worker","e07b","e07b_worker","e07c","e07d","e07e","e07e_worker","e07f","e07f_worker","vectors")]
    manifest = dict(mode=mode,panel=PANEL,python=sys.version,pairs=FAMILIES,arms=ARMS,
                    seeds=list(range(7300,7300+orders)),count=count,expected=2*orders*25*count,
                    hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    cases = [case for case in build(panel) if case[:2] in FAMILIES]
    with training_worker() as train, worker("eval") as evaluate, (out/"log.jsonl").open("x") as log:
        for p,u,tasks in cases:
            for seed in manifest["seeds"]:
                def record(stage,lib,**result):
                    print(json.dumps(dict(parent=p,seed=seed,stage=stage,lib=lib,**result)),file=log,flush=True)

                source = train([],tapes(tasks["A"],seed),"acquire")
                record("A",[],**source)
                libraries = dict(single=source["single"]["choices"]["primitive"]["accepted"],
                                 multiple=source["multiple"]["accepted"],empty=[],sham=[u],supplied=[p])
                streams = tapes(tasks["B"],seed)
                streams = [s[:4] for s in streams[:16]]+streams[16:]
                links = {}
                for name,lib in libraries.items():
                    result = train(lib,streams,"priority")
                    record(name,lib,**result)
                    added = result["choices"]["primitive"]["accepted"]
                    for fork,config in recipients([],added,p,u).items():
                        links.setdefault(tuple(config),[]).append([name,fork])
                for lib,paths in links.items():
                    record("C",lib,paths=paths,**evaluate(lib,tapes(tasks["C"][:count],seed)))
    (out/"elapsed.txt").write_text(str(time.monotonic()-start))


if __name__=="__main__":
    signal.alarm(900)
    run(sys.argv[1],*map(Path,sys.argv[2:]))
