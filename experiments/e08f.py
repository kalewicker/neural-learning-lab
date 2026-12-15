"""Select in isolation, then evaluate every possible move on the same tape."""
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
from e08b_worker import merge, partition, primitives, solve


def move(tape, offset):
    return tape[:3] + [tape[3+offset]] + tape[3:3+offset] + tape[4+offset:]


def run(mode, panel, prior, out):
    full = {"smoke": False, "panel": True}[mode]
    out.mkdir(parents=True, exist_ok=False)
    files = [TRAIN, Path("reports/e08b-tasks.csv"),
             Path("docs/e08f-v1.md"), Path("src/dnl/dsl.py"), *sorted(Path("experiments").glob("*.py")),
             *sorted(Path("tests").glob("audit*.py"))]
    manifest = dict(mode=mode, panel=PANEL, expected=[1280, 240, 1920] if full else [256, 8, 64],
                    prior=hashlib.sha256((prior/"log.jsonl").read_bytes()).hexdigest(),
                    hashes={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2))
    with (prior/"log.jsonl").open() as src:
        states = {(r["seed"], r["block"]): r for r in map(json.loads, src) if r["arm"] == "hybrid"}
    positions = list(range(24)) if full else [0, 15, 17, 20]
    _, test = build(panel)
    probes = ([x[0] for x in test[:16]] + [x[1] for x in test[:4]] + [x[0] for x in test[20:24]]
              if full else [test[0][0], test[15][0], test[1][1], test[20][0]])
    with tempfile.TemporaryDirectory() as folder, (out/"log.jsonl").open("x") as log:
        tmp = Path(folder)
        (tmp/"dnl").mkdir()
        (tmp/"dnl/__init__.py").touch()
        shutil.copyfile("src/dnl/dsl.py", tmp/"dnl/dsl.py")
        for name in (*WORKERS, "e08f_worker"):
            shutil.copyfile(f"experiments/{name}.py", tmp/f"{name}.py")
        cmd = [sys.executable, "-I", "-S", "-c",
               "import sys,runpy;sys.path.insert(0,'.');runpy.run_module('e08f_worker',run_name='__main__')"]
        with subprocess.Popen(cmd, cwd=tmp, env={}, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True) as proc:
            for seed in range(7600, 7605 if full else 7601):
                streams = tapes(probes, seed)
                for block in (4, 16):
                    state = states[seed, block]
                    lib, ranks = state["lib"], state["ranks"]
                    tasks = [dict(ids=state["rows"][pos]["trace"][3][1], observed=tape[:3],
                                  pool=[x for x, _ in tape[3:11]])
                             for pos, tape in zip(positions, streams, strict=True)]
                    request = dict(ranks=ranks, lib=lib, tasks=tasks)
                    print(json.dumps(request), file=proc.stdin, flush=True)
                    choices = json.loads(proc.stdout.readline())
                    base = primitives()
                    prefix, tail, charges = partition(base, ranks)
                    entries = merge(base, prefix, tail, lib)
                    print(json.dumps(dict(seed=seed, block=block, request=request, choices=choices,
                                          prefix=prefix, charges=charges)), file=log, flush=True)
                    for offset in range(8):
                        rows = [solve(entries, lib, 1_000_000, move(t, offset)) for t in streams]
                        print(json.dumps(dict(seed=seed, block=block, offset=offset, rows=rows)),
                              file=log, flush=True)
                print("Completed", seed, flush=True)
            proc.stdin.close()
            if proc.wait(timeout=5) or proc.stdout.read(1):
                raise RuntimeError("worker failure")


if __name__ == "__main__":
    signal.alarm(900)
    run(sys.argv[1], *map(Path, sys.argv[2:]))
