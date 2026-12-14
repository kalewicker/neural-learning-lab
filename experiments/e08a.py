"""Fork the published E08 libraries without re-running acquisition."""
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
from e07_worker import signature
from e08 import PARENTS, build

TRAIN = Path("reports/e08-training.csv")
CONTROL = Path("reports/e08-checkpoints.csv")
WORKERS = ("e05_worker", "e07_worker", "e07b_worker", "e07e_worker", "e08a_worker")


def run(mode, panel, out):
    panel_run = {"smoke": False, "panel": True}[mode]
    out.mkdir(parents=True, exist_ok=False)
    files = [TRAIN, CONTROL, Path("docs/e08a-v1.md"), Path("src/dnl/dsl.py"),
             *sorted(Path("experiments").glob("*.py")), Path("tests/audit_e08a.py")]
    manifest = dict(mode=mode, panel=PANEL, expected=720 if panel_run else 24,
                    hashes={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2))
    with TRAIN.open() as src:
        libraries = {(int(r["seed"]), int(r["block"])): json.loads(r["library"])
                     for r in csv.DictReader(src) if r["level"] == "learned"}
    _, tasks = build(panel)
    probes = [(i, 0) for i in range(16)] + [(i, 1) for i in range(4)] + [(i, 0) for i in range(20, 24)]
    if not panel_run:
        probes = [(0, 0), (15, 0), (0, 1), (20, 0)]
    with tempfile.TemporaryDirectory() as folder, (out/"log.jsonl").open("x") as log:
        tmp = Path(folder)
        (tmp/"dnl").mkdir()
        (tmp/"dnl/__init__.py").touch()
        shutil.copyfile("src/dnl/dsl.py", tmp/"dnl/dsl.py")
        for name in WORKERS:
            shutil.copyfile(f"experiments/{name}.py", tmp/f"{name}.py")
        cmd = [sys.executable, "-I", "-S", "-c",
               "import sys,runpy;sys.path.insert(0,'.');runpy.run_module('e08a_worker',run_name='__main__')"]
        with subprocess.Popen(cmd, cwd=tmp, env={}, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True) as proc:
            def request(action, **args):
                print(json.dumps(dict(action=action, **args)), file=proc.stdin, flush=True)
                return json.loads(proc.stdout.readline())

            for seed in range(7600, 7605 if panel_run else 7601):
                for block in (4, 16):
                    lib = libraries[seed, block]
                    for i, binding in probes:
                        tape, = tapes([tasks[i][binding]], seed)
                        score = request("screen", library=lib, prefix=tape[:3])
                        oracle = next((p for p in lib if signature(p) == signature(PARENTS[i])), None)
                        for arm, choice in (("evidence", score["selected"]), ("blind", lib[0]), ("oracle", oracle)):
                            visits = score["visits"] if arm == "evidence" else 0
                            row = request("adapt", tape=tape, selected=choice, visits=visits)
                            record = dict(seed=seed, block=block, family=i+1, binding=binding, arm=arm,
                                          selected=choice, visits=visits, row=row,
                                          counts=score["counts"] if arm == "evidence" else [])
                            print(json.dumps(record), file=log, flush=True)
                print("Completed", seed, flush=True)
            proc.stdin.close()
            if proc.wait(timeout=5) or proc.stdout.read(1):
                raise RuntimeError("worker failure")


if __name__ == "__main__":
    signal.alarm(900)
    run(sys.argv[1], *map(Path, sys.argv[2:]))
