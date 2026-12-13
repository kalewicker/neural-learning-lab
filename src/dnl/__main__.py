import argparse
import hashlib
import json
import platform
import statistics
import time
from pathlib import Path

from .private_env import episode, targets
from .dsl import tables
from .journal import journal
import io


def publish(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(data)
    temp.replace(path)


def run(out, resume=False):
    if not resume:
        out.mkdir(parents=True, exist_ok=False)
    elif (out / "report.md").exists():
        raise ValueError("already complete")
    start = time.monotonic()
    tasks = targets(7001, 8)
    files = sorted(Path(__file__).parent.glob("*.py"))
    manifest = dict(protocol="e00-v2", max_reads=500_000, python=platform.python_version(),
                    platform=platform.platform(), cap=32, tasks=tasks, expected=16,
                    sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                    catalogue=hashlib.sha256(b"".join(tables())).hexdigest())
    config = json.dumps(manifest, indent=2)
    path = out / "manifest.json"
    if resume:
        if path.read_text() != config:
            raise ValueError("changed run configuration")
    else:
        publish(path, config)
    rows = []
    log = io.StringIO()
    with journal(out/"ledger.sqlite", config, resume) as ledger:
        for i, target in enumerate(tasks):
            for policy in ("random", "active"):
                rows.append(episode(target, policy, 1001+i, manifest["cap"], log,
                                    ledger=ledger, max_reads=manifest["max_reads"]))
    publish(out/"events.jsonl", log.getvalue())
    publish(out/"tasks.jsonl", "".join(json.dumps(r)+"\n" for r in rows))
    report = ["# E00 development smoke v2", "",
              f"{len(tables())} scalar behaviors, {len(tasks)} paired tasks, cap 32. "
              "All predictions scored over 512 inputs. No training or locked tasks.", "",
              "| Policy | Exact at cap | Mean capped first exact | Identified | Mean queries used | Mean table reads |",
              "|---|---:|---:|---:|---:|---:|"]
    for policy in ("random", "active"):
        group = [r for r in rows if r["policy"] == policy]
        def mean(key):
            return statistics.mean(r[key] for r in group)
        report.append(f"| {policy} | {sum(r['final_exact'] for r in group)}/8 | "
                      f"{mean('cost'):.3f} | {sum(r['identified'] for r in group)}/8 | "
                      f"{mean('queries'):.3f} | {mean('reads'):.1f} |")
    report.extend(["", "First exact agreement can precede unique identification. "
                   "Reads count selection and filtering only. This small fixture checks "
                   "instrumentation and does not establish an experimental effect."])
    publish(out / "report.md", "\n".join(report)+"\n")
    print(f"Completed in {time.monotonic()-start:.2f}s")


if __name__ == "__main__":
    import signal
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["smoke", "resume"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    def timeout(*_):
        raise TimeoutError("900 second smoke limit")
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(900)
    run(args.output, args.command == "resume")
