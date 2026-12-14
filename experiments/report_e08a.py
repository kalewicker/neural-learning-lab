"""Pair independently verified E08a forks with archived E08 controls."""
import csv
import json
import sys
from pathlib import Path
from statistics import mean

SEEDS = range(7600, 7605)
ARMS = ("evidence", "blind", "oracle", "learned", "fresh", "retrieval")
GROUPS = {"primary": 16, "retention": 4, "reversal": 4}


def aggregate(rows):
    cells = {}
    with open("reports/e08-checkpoints.csv") as src:
        for r in csv.DictReader(src):
            if r["arm"] in ARMS[3:] and int(r["block"]) in (4, 16):
                key = r["arm"], int(r["block"]), r["group"], int(r["seed"])
                assert key not in cells and int(r["tasks"]) == GROUPS[r["group"]]
                cells[key] = float(r["cost"]), int(r["final"]), int(r["nodes"])
    for arm in ARMS[:3]:
        for k in (4, 16):
            for group, n in GROUPS.items():
                for seed in SEEDS:
                    key = arm, k, group, seed
                    part = [r for r in rows if (r["arm"], r["block"], r["group"], r["seed"]) == key]
                    assert len(part) == len({r["family"] for r in part}) == n
                    cells[key] = (mean(r["cost"] for r in part), sum(r["final"] for r in part),
                                  sum(r["nodes"] for r in part))
    assert len(rows) == 720 and len(cells) == 180
    return cells


def summary(cells, arm, k, group="primary"):
    costs, finals, nodes = zip(*(cells[arm, k, group, seed] for seed in SEEDS))
    return mean(costs), sum(finals), sum(nodes)


def decisions(cells):
    early, initial, _ = summary(cells, "evidence", 4)
    late, final, work = summary(cells, "evidence", 16)
    before, kept, _ = summary(cells, "evidence", 4, "retention")
    after, retained, _ = summary(cells, "evidence", 16, "retention")
    controls = [summary(cells, a, 16) for a in ("blind", "learned", "fresh", "retrieval")]
    wins = sum(cells["evidence", 4, "primary", s][0] > cells["evidence", 16, "primary", s][0]
               for s in SEEDS)
    return {"late improvement": late < early, "four improving orders": wins >= 4,
            "ahead of all four controls": late < min(c[0] for c in controls),
            "primary final successes": final >= max([initial] + [c[1] for c in controls]),
            "lower visits than full": work < summary(cells, "learned", 16)[2],
            "retention": after <= before + 0.25 and retained >= kept}


def report(source, dest):
    rows = json.loads((source/"verified.json").read_text())
    cells = aggregate(rows)
    gates = decisions(cells)
    dest.mkdir(parents=True, exist_ok=True)
    with (dest/"e08a-tasks.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# E08a · Single-entry transfer", "",
             "**Decision — " + ("pass" if all(gates.values()) else "fail") + ".**",
             ", ".join(name + (" ✓" if passed else " ✗") for name, passed in gates.items()), "",
             "[Protocol](../docs/e08a-v1.md) · [720 audited assignments](e08a-tasks.csv) · "
             "[Archived controls](e08-checkpoints.csv)", "",
             "Mean responses to first exact vector prediction, capped at 32. The three new arms "
             "abstain until response three. The archived arms can score earlier. Learned uses the "
             "full library. The family oracle receives privileged information. Visits cover the "
             "whole adaptation tape including evidence screening. Training and setup are excluded.", ""]
    for group, n in GROUPS.items():
        lines += [f"## {group.title()}", "",
                  f"| Arm | At 4 | At 16 | Final at 4 / {5*n} | Final at 16 / {5*n} | Visits at 16 |",
                  "|---|---:|---:|---:|---:|---:|"]
        for arm in ARMS:
            a, f, _ = summary(cells, arm, 4, group)
            b, g, work = summary(cells, arm, 16, group)
            lines.append(f"| {arm} | {a:.4f} | {b:.4f} | {f} | {g} | {work:,} |")
        lines.append("")
    lines += ["## Paired primary savings", "",
              "Positive favors evidence at 16. Late compares evidence at 4 with evidence at 16. "
              "The five orders reuse the same public families.", "",
              "| Order | Late | Blind | Oracle | Full | Fresh | Retrieval |", "|---|---:|---:|---:|---:|---:|---:|"]
    for s in SEEDS:
        baseline = [cells["evidence", 4, "primary", s][0]] + [cells[a, 16, "primary", s][0] for a in ARMS[1:]]
        lines.append(f"| {s} | " + " | ".join(f"{x-cells['evidence',16,'primary',s][0]:.4f}" for x in baseline) + " |")
    lines += ["", "## Screening on primary tasks", ""]
    for k in (4, 16):
        part = [r for r in rows if (r["arm"], r["block"], r["group"]) == ("evidence", k, "primary")]
        def total(field):
            return sum(r[field] for r in part)
        lines += [f"At {k} blocks evidence selected the generating family in {total('hit')}/{total('available')} "
                  f"eligible tasks. Screening tested {total('candidates'):,} candidates across all 80 tasks "
                  f"and charged {total('visits'):,} visits on top of {total('search'):,} search visits.", ""]
    delta = summary(cells, "evidence", 16, "reversal")[0] - summary(cells, "fresh", 16, "reversal")[0]
    lines += [f"At 16 blocks reversal cost relative to fresh was {delta:+.4f} queries. "
              f"Search hit the cap on {sum(r['limited'] for r in rows)}/720 assignments. "
              "These development probes cannot establish lifetime savings or confirm transfer.", ""]
    (dest/"e08a-v1.md").write_text("\n".join(lines))


if __name__ == "__main__":
    report(*map(Path, sys.argv[1:]))
