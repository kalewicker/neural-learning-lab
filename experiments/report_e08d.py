"""Registered bounded-priority comparisons with paired retention diagnostics."""
import csv
import json
import sys
from pathlib import Path

from report_e08c import GROUPS, SEEDS, costs, retrieval, totals

ARMS = ("early", "frozen", "full", "spaced", "head")


def panel(rows):
    index = {(r["group"], r["arm"], r["seed"], r["family"]): r for r in rows}
    assert len(index) == len(rows) == 600
    return {g: {arm: [index[g, arm, s, i] for s in SEEDS for i in families]
                for arm in ARMS} for g, families in GROUPS.items()}


def savings(base, arm):
    def per_order(rows, seed):
        return costs([r for r in rows if r["seed"] == seed])
    return [per_order(base, s) - per_order(arm, s) for s in SEEDS]


def decisions(groups, baseline):
    primary = groups["primary"]
    arm, full = primary["spaced"], primary["full"]
    before, after = (groups["retention"][a] for a in ("early", "spaced"))
    return {
        "retention": costs(after) <= costs(before)+0.25 and totals(after, "final") >= totals(before, "final"),
        "beats retrieval on queries": costs(arm) < costs(baseline),
        "four order wins": sum(v > 0 for v in savings(baseline, arm)) >= 4,
        "fewer visits than retrieval": totals(arm, "nodes") < totals(baseline, "nodes"),
        "matches or beats full queries": costs(arm) <= costs(full),
        "matches or beats full visits": totals(arm, "nodes") <= totals(full, "nodes"),
        "primary final successes": totals(arm, "final") >= max(totals(baseline, "final"), totals(full, "final"))
    }


def paired(retention, arm):
    pairs = [(a["cost"], b["cost"], c["cost"]) for a, b, c in
             zip(retention["early"], retention["full"], retention[arm], strict=True)]
    return (sum(c < b for a, b, c in pairs), sum(c == b for a, b, c in pairs),
            sum(c > b for a, b, c in pairs), sum(b > a >= c for a, b, c in pairs),
            sum(b <= a < c for a, b, c in pairs))


def report(source, dest):
    data = json.loads((source/"verified.json").read_text())
    groups = panel(data["probes"])
    baseline = retrieval()
    gates = decisions(groups, baseline)
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("probes", "lookup"):
        with (dest/f"e08d-{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, list(data[name][0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data[name])
    lines = ["# E08d · Bounded retrieval priority", "",
             "**Spaced priority — " + ("pass" if all(gates.values()) else "fail") + ".**",
             ", ".join(name + (" ✓" if passed else " ✗") for name, passed in gates.items()), "",
             "[Registration](../docs/e08d-v1.md) · [Probes](e08d-probes.csv) · [Lookup](e08d-lookup.csv)", "",
             "Independent replay checked 1,280 archived mining tasks and 600 probes. All 360 control "
             "assignments matched E08c. Early uses four blocks for both memories. Frozen keeps four "
             "retrieval blocks and 16 learned definitions. Full uses 16 blocks for both. Spaced and "
             "head keep full memory and promote 320 of 1,280 eligible programs. Spaced takes interval "
             "midpoints and head takes the first 320. Only spaced enters the decision.", "",
             "Queries measure first exact vector agreement capped at 32. Visits include definitions "
             "and expanded search over the whole tape. The five orders repeat public families.", "",
             "| Group | Arm | Mean queries | Final | Visits | Final library calls¹ |",
             "|---|---|---:|---:|---:|---:|"]
    for group, cells in groups.items():
        for arm, rows in cells.items():
            lines.append(f"| {group} | {arm} | {costs(rows):.4f} | {totals(rows,'final')}/{len(rows)} "
                         f"| {totals(rows,'nodes'):,} | {totals(rows,'used')} |")
    lines += ["", "¹ Tasks whose final first coordinate used a library call.", "",
              "## Primary savings", "",
              f"Archived E08b retrieval alone at block 16 used {costs(baseline):.4f} queries and "
              f"{totals(baseline,'nodes'):,} visits with {totals(baseline,'final')}/80 exact. "
              "Positive differences favor the bounded arm. Order columns show queries saved.", "",
              "| Arm | Compared with | Visits saved | 7600 | 7601 | 7602 | 7603 | 7604 |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    primary = groups["primary"]
    for arm in ("spaced", "head"):
        for name, other in (("retrieval", baseline), ("full", primary["full"]), ("frozen", primary["frozen"])):
            saved = totals(other, "nodes")-totals(primary[arm], "nodes")
            lines.append(f"| {arm} | {name} | {saved:,} | " +
                         " | ".join(f"{x:+.4f}" for x in savings(other, primary[arm])) + " |")
    lines += ["", "## Retention on 20 paired probes", "",
              "Compare queries with full. A recovery returns a task slowed by full to its early cost "
              "or better. A new regression exceeds early cost where full did not.", "",
              "| Arm | Faster | Tied | Slower | Recoveries | New regressions |",
              "|---|---:|---:|---:|---:|---:|"]
    for arm in ("spaced", "head"):
        lines.append(f"| {arm} | " + " | ".join(map(str, paired(groups["retention"], arm))) + " |")
    lines += ["", "## Lookup totals across orders", "",
              "Selection reads count the extra ranks taken for bounded priority. Deferred programs "
              "remain in ordinary search. Training, sorting and setup are excluded. These counts "
              "do not estimate runtime or lifetime savings.", "",
              "| Arm | Memory reads | Context attempts | Membership probes | Selection reads | Deferred |",
              "|---|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        part = [r for r in data["lookup"] if r["arm"] == arm]
        assert sorted(r["seed"] for r in part) == list(SEEDS)
        fields = ("reads", "attempts", "probes", "selected_reads", "deferred")
        lines.append(f"| {arm} | " + " | ".join(f"{totals(part,k):,}" for k in fields) + " |")
    (dest/"e08d-v1.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    report(*map(Path, sys.argv[1:]))
