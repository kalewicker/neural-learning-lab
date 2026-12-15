"""Send only the rank difference and four observed pairs to the selector."""
import hashlib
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


def run(mode, panel, mining, prior, out):
    full = {"smoke": False, "panel": True}[mode]
    out.mkdir(parents=True, exist_ok=False)
    files = [TRAIN, Path("reports/e08b-tasks.csv"), Path("reports/e08d-probes.csv"),
             Path("docs/e08e-v1.md"), Path("src/dnl/dsl.py"), *sorted(Path("experiments").glob("*.py")),
             *sorted(Path("tests").glob("audit*.py"))]
    manifest = dict(mode=mode, panel=PANEL, expected=[120, 240] if full else [4, 8],
                    archives=[hashlib.sha256((p/"log.jsonl").read_bytes()).hexdigest() for p in (mining, prior)],
                    hashes={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2))
    with (prior/"log.jsonl").open() as src:
        prefixes = {(r["seed"], r["arm"]): r["prefix"] for r in map(json.loads, src)}
    _, test = build(panel)
    probes = ([x[0] for x in test[:16]] + [x[1] for x in test[:4]] + [x[0] for x in test[20:24]]
              if full else [test[0][0], test[15][0], test[1][1], test[20][0]])
    with tempfile.TemporaryDirectory() as folder, (out/"log.jsonl").open("x") as log:
        tmp = Path(folder)
        (tmp/"dnl").mkdir()
        (tmp/"dnl/__init__.py").touch()
        shutil.copyfile("src/dnl/dsl.py", tmp/"dnl/dsl.py")
        for name in (*WORKERS, "e08e_worker"):
            shutil.copyfile(f"experiments/{name}.py", tmp/f"{name}.py")
        cmd = [sys.executable, "-I", "-S", "-c",
               "import sys,runpy;sys.path.insert(0,'.');runpy.run_module('e08e_worker',run_name='__main__')"]
        with subprocess.Popen(cmd, cwd=tmp, env={}, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True) as proc:
            for seed in range(7600, 7605 if full else 7601):
                head = set(prefixes[seed, "head"])
                ranks = [i for i in prefixes[seed, "full"] if i not in head]
                for i, tape in enumerate(tapes(probes, seed)):
                    request = dict(ranks=ranks, prefix=[[x, y[0]] for x, y in tape[:4]])
                    print(json.dumps(request), file=proc.stdin, flush=True)
                    result = json.loads(proc.stdout.readline())
                    print(json.dumps(dict(seed=seed, task=i, **request, **result)), file=log, flush=True)
            proc.stdin.close()
            if proc.wait(timeout=5) or proc.stdout.read(1):
                raise RuntimeError("worker failure")


if __name__ == "__main__":
    signal.alarm(900)
    run(sys.argv[1], *map(Path, sys.argv[2:]))
