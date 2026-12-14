"""Rebuild E08 mining memories and pair three search policies."""
import csv
import hashlib
import json
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

from e07 import PANEL, tapes
from e07_worker import patterns
from e08 import build

TRAIN = Path("reports/e08-training.csv")
WORKERS = ("e05_worker", "e07_worker", "e07b_worker", "e07e_worker", "e08b_worker")


def run(mode, panel, out):
    full = {"smoke": False, "panel": True}[mode]
    out.mkdir(parents=True, exist_ok=False)
    files = [TRAIN, Path("reports/e08-checkpoints.csv"), Path("docs/e08b-v1.md"),
             Path("src/dnl/dsl.py"), *sorted(Path("experiments").glob("*.py")),
             *sorted(Path("tests").glob("audit*.py"))]
    manifest = dict(mode=mode, panel=PANEL, expected=[1280, 720] if full else [256, 24],
                    hashes={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2))
    with TRAIN.open() as src:
        libraries = {(int(r["seed"]), int(r["block"])): json.loads(r["library"])
                     for r in csv.DictReader(src) if r["level"] == "learned"}
    train, test = build(panel)
    probes = ([x[0] for x in test[:16]] + [x[1] for x in test[:4]] + [x[0] for x in test[20:24]]
              if full else [test[0][0], test[15][0], test[0][1], test[20][0]])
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
            def request(stage, arm, lib, ranks, tasks):
                args = dict(stage=stage, lib=lib, ranks=ranks)
                print(json.dumps(dict(**args, tapes=tapes(tasks, seed))), file=proc.stdin, flush=True)
                result = json.loads(proc.stdout.readline())
                print(json.dumps(dict(seed=seed, block=k, arm=arm, **args, **result)), file=log, flush=True)
                return result["rows"]

            for seed in range(7600, 7605 if full else 7601):
                memory = []
                for k in range(1, 17):
                    rows = request("mine", "base", [], [], train[k-1][:16])
                    for row in rows:
                        ok, ids, _, _ = row["trace"][-1]
                        if ok:
                            memory.append(ids[0])
                    if k in (4, 16):
                        for arm, lib in (("retrieval", []), ("hybrid", libraries[seed, k]),
                                         ("fixed", patterns(3, 1)[:k])):
                            request("probe", arm, lib, memory, probes)
                print("Completed", seed, flush=True)
            proc.stdin.close()
            if proc.wait(timeout=5) or proc.stdout.read(1):
                raise RuntimeError("worker failure")


if __name__ == "__main__":
    signal.alarm(900)
    run(sys.argv[1], *map(Path, sys.argv[2:]))
