"""Registered paired comparisons from independently verified E08b assignments."""
import csv
import json
import sys
from pathlib import Path
from statistics import mean

ARMS = ("retrieval", "hybrid", "fixed")
SEEDS = range(7600, 7605)
GROUPS = dict(primary=range(1, 17), retention=range(1, 5), reversal=range(21, 25))


def select(rows, arm, k=16, group="primary", seeds=SEEDS):
    part = {(r["seed"], r["family"]): r for r in rows
            if r["arm"] == arm and r["block"] == k and r["group"] == group and r["seed"] in seeds}
    assert set(part) == {(s, i) for s in seeds for i in GROUPS[group]}
    return [part[key] for key in sorted(part)]


def summary(rows, *args):
    part = select(rows, *args)
    return (mean(r["cost"] for r in part), sum(r["final"] for r in part),
            sum(r["nodes"] for r in part))


def decisions(rows):
    hybrid = summary(rows, "hybrid")
    controls = [summary(rows, arm) for arm in ("retrieval", "fixed")]
    early = summary(rows, "hybrid", 4, "retention")
    late = summary(rows, "hybrid", 16, "retention")
    wins = sum(summary(rows, "hybrid", 16, "primary", [s])[0] <
               summary(rows, "retrieval", 16, "primary", [s])[0] for s in SEEDS)
    return {"queries below both controls": hybrid[0] < min(x[0] for x in controls),
            "four order wins": wins >= 4,
            "lower visits than both": hybrid[2] < min(x[2] for x in controls),
            "final successes": hybrid[1] >= max(x[1] for x in controls),
            "retention": late[0] <= early[0]+0.25 and late[1] >= early[1]}


def report(source, dest):
    data = json.loads((source/"verified.json").read_text())
    rows, ledger = data["probes"], data["ledger"]
    assert len(rows) == 720 and len(ledger) == 30
    gates = decisions(rows)
    dest.mkdir(parents=True, exist_ok=True)
    for label, records in (("tasks", rows), ("lookup", ledger)):
        with (dest/f"e08b-{label}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    lines = ["# E08b · Learned calls after retrieval", "",
             "**Decision — " + ("pass" if all(gates.values()) else "fail") + ".**",
             ", ".join(name + (" ✓" if passed else " ✗") for name, passed in gates.items()), "",
             "[Protocol](../docs/e08b-v1.md) · [Tasks](e08b-tasks.csv) · [Lookup costs](e08b-lookup.csv)", "",
             "Independent replay verified 1,280 mining tasks and 720 probes. Retrieval matched all "
             "30 archived E08 cells. The hybrid adds learned calls after the common prefix. "
             "Fixed adds the same number of public cores. Each order repeats the same families.", "",
             "Queries measure first exact vector agreement capped at 32. Visits include definitions "
             "and candidate evaluation across the whole tape. Final and used count exact predictions "
             "and final first-coordinate library calls respectively.", "",
             "| Group | Arm | Tasks | Queries at 4 | Queries at 16 | Final at 16 | Used at 16 | Visits at 16 |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for group in GROUPS:
        for arm in ARMS:
            part = select(rows, arm, 16, group)
            early = summary(rows, arm, 4, group)[0]
            late, final, visits = summary(rows, arm, 16, group)
            used = sum(r["used"] for r in part)
            lines.append(f"| {group} | {arm} | {len(part)} | {early:.4f} | {late:.4f} | "
                         f"{final} | {used} | {visits:,} |")
    lines += ["", "## Primary savings at 16", "",
              "Positive values favor the hybrid. Late change subtracts hybrid queries at 16 from its value at 4.", "",
              "| Order | Late change | Queries vs retrieval | Queries vs fixed | Visits vs retrieval |",
              "|---|---:|---:|---:|---:|"]
    for seed in SEEDS:
        def cell(arm, k=16):
            return summary(rows, arm, k, "primary", [seed])
        h, _, work = cell("hybrid")
        lines.append(f"| {seed} | {cell('hybrid', 4)[0]-h:.4f} | {cell('retrieval')[0]-h:.4f} | "
                     f"{cell('fixed')[0]-h:.4f} | {cell('retrieval')[2]-work:,} |")
    lines += ["", "## Where could the fallback help?", "",
              "Paired primary query outcomes for hybrid against retrieval, grouped by where "
              "retrieval alone ended on the first coordinate.", "",
              "| Block | End position | Wins | Ties | Losses | Visits saved |",
              "|---|---|---:|---:|---:|---:|"]
    for k in (4, 16):
        for inside in (True, False):
            pairs = [(a, b) for a, b in zip(select(rows, "retrieval", k), select(rows, "hybrid", k))
                     if a["inside"] == inside]
            delta = [a["cost"]-b["cost"] for a, b in pairs]
            saved = sum(a["nodes"]-b["nodes"] for a, b in pairs)
            lines.append(f"| {k} | {'prefix' if inside else 'fallback'} | {sum(x>0 for x in delta)} | "
                         f"{delta.count(0)} | {sum(x<0 for x in delta)} | {saved:,} |")
    lines += ["", "## Exploratory retention check", "",
              "Paired capped queries for every retention task that changed over time or differed "
              "between these arms. Other tasks have identical costs across both arms and checkpoints.", "",
              "| Order | Family | Retrieval 4 | Retrieval 16 | Hybrid 4 | Hybrid 16 |",
              "|---|---|---:|---:|---:|---:|"]
    groups = [select(rows, arm, k, "retention") for arm in ("retrieval", "hybrid") for k in (4, 16)]
    for task in zip(*groups):
        costs = [r["cost"] for r in task]
        if len(set(costs)) > 1:
            lines.append(f"| {task[0]['seed']} | {task[0]['family']} | " +
                         " | ".join(map(str, costs)) + " |")
    lines += ["", "## Separate resource counts", "",
              "Each arm pays these logical lookup counts once per checkpoint across five orders. "
              "Mining visits are cumulative through each checkpoint and shared across arms. "
              "The table excludes library acquisition, setup and sorting. No runtime or payback inference.", "",
              "| Block | Rank reads | Context attempts | Membership probes | Mining visits |",
              "|---|---:|---:|---:|---:|"]
    for k in (4, 16):
        costs = [tuple(sum(r[field] for r in ledger if r["arm"] == a and r["block"] == k)
                       for field in ("reads", "attempts", "probes", "mining")) for a in ARMS]
        assert len(set(costs)) == 1
        lines.append(f"| {k} | " + " | ".join(f"{x:,}" for x in costs[0]) + " |")
    lines += ["", f"Search cap reached on {sum(r['limited'] for r in rows)}/720 probes. "
              "This development comparison applies to the registered search order.", ""]
    (dest/"e08b-v1.md").write_text("\n".join(lines))


if __name__ == "__main__":
    report(*map(Path, sys.argv[1:]))
