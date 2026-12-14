"""Cross archived retrieval and learned states using the frozen E08b solver."""
import csv
import hashlib
import itertools
import json
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

from e07 import PANEL, tapes
from e08 import build
from e08b import TRAIN, WORKERS


def snapshots(prior):
    memories = {}
    with (prior/"log.jsonl").open() as src:
        for line in src:
            r = json.loads(line)
            if r["arm"] == "hybrid":
                memories[r["seed"], r["block"]] = r["ranks"]
    with TRAIN.open() as src:
        libs = {(int(r["seed"]), int(r["block"])): json.loads(r["library"])
                for r in csv.DictReader(src) if r["level"] == "learned"}
    return memories, libs


def run(mode, panel, prior, out):
    full = {"smoke": False, "panel": True}[mode]
    out.mkdir(parents=True, exist_ok=False)
    files = [TRAIN, Path("reports/e08b-tasks.csv"), Path("docs/e08c-v1.md"),
             Path("src/dnl/dsl.py"), *sorted(Path("experiments").glob("*.py")),
             *sorted(Path("tests").glob("audit*.py"))]
    manifest = dict(mode=mode, panel=PANEL, expected=[1280, 480] if full else [256, 16],
                    prior=hashlib.sha256((prior/"log.jsonl").read_bytes()).hexdigest(),
                    hashes={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2))
    memories, libs = snapshots(prior)
    _, test = build(panel)
    probes = ([x[0] for x in test[:16]] + [x[1] for x in test[:4]] + [x[0] for x in test[20:24]]
              if full else [test[0][0], test[15][0], test[1][1], test[20][0]])
    with tempfile.TemporaryDirectory() as folder, (out/"log.jsonl").open("x") as log:
        tmp = Path(folder)
        (tmp/"dnl").mkdir()
        (tmp/"dnl/__init__.py").touch()
        shutil.copyfile("src/dnl/dsl.py", tmp/"dnl/dsl.py")
        for name in WORKERS:
            shutil.copyfile(f"experiments/{name}.py", tmp/f"{name}.py")
        cmd = [sys.executable, "-I", "-S", "-c",
               "import sys,runpy;sys.path.insert(0,'.');runpy.run_module('e08b_worker',run_name='__main__')"]
        with subprocess.Popen(cmd, cwd=tmp, env={}, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True) as proc:
            for seed in range(7600, 7605 if full else 7601):
                stream = tapes(probes, seed)
                for retrieval, library in itertools.product((4, 16), repeat=2):
                    args = dict(stage="probe", ranks=memories[seed, retrieval], lib=libs[seed, library])
                    print(json.dumps(dict(**args, tapes=stream)), file=proc.stdin, flush=True)
                    result = json.loads(proc.stdout.readline())
                    record = dict(seed=seed, retrieval=retrieval, library=library, **args, **result)
                    print(json.dumps(record), file=log, flush=True)
                print("Completed", seed, flush=True)
            proc.stdin.close()
            if proc.wait(timeout=5) or proc.stdout.read(1):
                raise RuntimeError("worker failure")


if __name__ == "__main__":
    signal.alarm(900)
    run(sys.argv[1], *map(Path, sys.argv[2:]))
