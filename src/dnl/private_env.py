"""Trusted controller, private environment and exhaustive offline scoring."""
import json
import math
import random
import subprocess
import sys
import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from .wire import receive, send
from .dsl import INPUTS, tables, vector


class World:
    def __init__(self, target, cap):
        if type(cap) is not int or not 0 <= cap <= 512:
            raise ValueError("invalid query cap")
        self.cap = cap
        self.truth = tuple(zip(*(tables()[j] for j in target)))
        self.seen = {}

    def query(self, action):
        i = INPUTS.index(vector(action))
        if i in self.seen:
            raise ValueError("repeat intervention")
        if len(self.seen) >= self.cap:
            raise ValueError("query limit")
        self.seen[i] = self.truth[i]
        return self.seen[i]

    def score(self, prediction):
        predicted = zip(*(tables()[j] for j in prediction))
        errors = [i for i, (a, b) in enumerate(zip(predicted, self.truth)) if a != b]
        if any(i in self.seen for i in errors):
            raise ValueError("prediction contradicts observations")
        unseen = 512 - len(self.seen)
        return dict(correct=512-len(errors), unseen_correct=unseen-len(errors),
                    unseen_total=unseen)


def targets(seed, count):
    n = len(tables())
    ids = random.Random(seed).sample(range(n**3), count)
    return [(i // n**2, i // n % n, i % n) for i in ids]


@contextmanager
def learner(policy, seed):
    # Keep the private package, run directory and inherited Python paths out of scope.
    with TemporaryDirectory() as tmp:
        package = Path(tmp) / "dnl"
        package.mkdir()
        for name in ("__init__.py", "agent.py", "dsl.py", "wire.py"):
            shutil.copyfile(Path(__file__).with_name(name), package / name)
        bootstrap = (
            "import sys; sys.path.insert(0,'.'); "
            "from dnl.agent import main; main(sys.argv[1],int(sys.argv[2]))"
        )
        cmd = [sys.executable, "-I", "-S", "-c", bootstrap, policy, str(seed)]
        with subprocess.Popen(cmd, cwd=tmp, env={}, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True) as proc:
            try:
                yield proc
                if proc.wait(timeout=5) or proc.stdout.read(1):
                    raise RuntimeError("learner failed or sent trailing data")
            finally:
                if proc.poll() is None:
                    proc.kill()


def episode(target, policy, seed, cap, log, *, ledger=None, max_reads=500_000):
    if type(max_reads) is not int or max_reads < 0:
        raise ValueError("invalid read cap")
    world = World(target, cap)
    curve = []
    reads = 0

    def record(**fields):
        event = dict(policy=policy, seed=seed, q=len(world.seen), **fields)
        if ledger is not None:
            ledger.record(event)
        print(json.dumps(event), file=log, flush=True)

    with learner(policy, seed) as proc:
        while True:
            state = receive(proc.stdout, "snapshot")
            if state["reads"] != reads:
                raise ValueError("work mismatch")
            score = world.score(state["prediction"])
            curve.append(score["correct"])
            sizes = state["sizes"]
            size = math.prod(sizes)
            record(event="snapshot", **state, **score)
            selection = (512-len(world.seen))*sum(n for n in sizes if n > 1)
            step = sum(sizes) + (selection if policy == "active" else 0)
            if size == 1:
                reason = "identified"
            elif len(world.seen) == cap:
                reason = "query_limit"
            elif reads + step > max_reads:
                reason = "read_limit"
            else:
                reason = None
            if reason:
                send(proc.stdin, "command", "stop")
                break
            send(proc.stdin, "command", "query")
            action = receive(proc.stdout, "vector")
            cached = ledger.peek() if ledger is not None else None
            if cached is None:
                output = world.query(action)
            else:
                # Validate the stored reply against the private table without dispatch.
                i = INPUTS.index(action)
                output = vector(json.loads(cached)["output"])
                if i in world.seen or output != world.truth[i]:
                    raise ValueError("invalid cached reply")
                world.seen[i] = output
            record(event="response", action=action, output=output)
            send(proc.stdin, "vector", output)
            reads += step
    if size == 1 and curve[-1] != 512:
        raise ValueError("incorrect singleton")
    return dict(policy=policy, seed=seed, queries=len(world.seen), stop_reason=reason,
                identified=size == 1, reads=reads, **metrics(curve, cap))


def metrics(curve, cap):
    if not curve or len(curve) > cap + 1 or any(not 0 <= n <= 512 for n in curve):
        raise ValueError("invalid curve")
    values = curve + [curve[-1]] * (cap + 1 - len(curve))
    first = next((i for i, v in enumerate(values) if v == 512), None)
    return dict(first_exact=first, cost=cap if first is None else first,
                first90=next((i for i, v in enumerate(values) if v >= 461), None),
                final_exact=values[-1] == 512,
                sustained=1 + max((i for i, v in enumerate(values) if v != 512), default=-1)
                if values[-1] == 512 else None,
                auc=sum(a+b for a, b in zip(values, values[1:])) / (1024*cap)
                if cap else None)
