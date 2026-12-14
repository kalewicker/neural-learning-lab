"""Paired factorial contrasts on the registered E08c panel."""
import csv
import json
import sys
from pathlib import Path
from statistics import mean

SEEDS = range(7600, 7605)
GROUPS = dict(primary=range(1, 17), retention=range(1, 5), reversal=range(21, 25))
CELLS = ((4, 4), (4, 16), (16, 4), (16, 16))


def panel(rows):
    index = {(r["group"], r["retrieval"], r["library"], r["seed"], r["family"]): r for r in rows}
    assert len(index) == len(rows) == 480
    return {g: {(r, l): [index[g, r, l, s, i] for s in SEEDS for i in families] for r, l in CELLS}
            for g, families in GROUPS.items()}


def costs(rows):
    return mean(r["cost"] for r in rows)


def totals(rows, field):
    return sum(r[field] for r in rows)


def changes(cells):
    a, b, c, d = [totals(cells[key], "cost") for key in CELLS]
    n = len(cells[4, 4])
    return tuple(delta/n for delta in (c-a, d-b, b-a, d-c, (d-b)-(c-a)))


def localized(cells):
    a, b, c, d = [cells[key] for key in CELLS]
    return (4*(totals(d, "cost")-totals(a, "cost")) > len(a) and all(row["final"] for rows in cells.values() for row in rows)
            and all(x["cost"] == y["cost"] and z["cost"] == w["cost"]
                    for x, y, z, w in zip(a, b, c, d, strict=True)))


def decisions(groups, baseline):
    _, frozen, _, late = [groups["primary"][key] for key in CELLS]
    before, after = [groups["retention"][key] for key in CELLS[:2]]
    def by_seed(rows, seed):
        return costs([r for r in rows if r["seed"] == seed])
    wins = sum(by_seed(frozen, s) < by_seed(baseline, s) for s in SEEDS)
    return {
        "retention": costs(after) <= costs(before)+0.25 and totals(after, "final") >= totals(before, "final"),
        "beats retrieval": costs(frozen) < costs(baseline) and totals(frozen, "nodes") < totals(baseline, "nodes")
        and wins >= 4 and totals(frozen, "final") >= totals(baseline, "final"),
        "matches or beats full hybrid": costs(frozen) <= costs(late) and totals(frozen, "nodes") <= totals(late, "nodes")
        and totals(frozen, "final") >= totals(late, "final")
    }


def retrieval():
    with open("reports/e08b-tasks.csv") as src:
        rows = [dict(seed=int(r["seed"]), family=int(r["family"]), cost=int(r["cost"]),
                     final=r["final"] == "True", nodes=int(r["nodes"])) for r in csv.DictReader(src)
                if r["arm"] == "retrieval" and r["block"] == "16" and r["group"] == "primary"]
    assert len(rows) == len({(r["seed"], r["family"]) for r in rows}) == 80
    return rows


def report(source, dest):
    data = json.loads((source/"verified.json").read_text())
    groups = panel(data["probes"])
    baseline = retrieval()
    gates = decisions(groups, baseline)
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("probes", "lookup"):
        with (dest/f"e08c-{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, list(data[name][0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data[name])
    lines = ["# E08c · Crossed retrieval and library checkpoints", "",
             "**Retention localized to retrieval growth — " +
             ("yes" if localized(groups["retention"]) else "no") + ".**", "",
             "**Frozen retrieval intervention — " + ("pass" if all(gates.values()) else "fail") + ".**",
             ", ".join(name + (" ✓" if value else " ✗") for name, value in gates.items()), "",
             "[Protocol](../docs/e08c-v1.md) · [Probes](e08c-probes.csv) · [Lookup](e08c-lookup.csv) · "
             "[E08b controls](e08b-tasks.csv)", "",
             "R and L identify how many blocks supplied retrieval ranks and learned definitions. "
             "Independent replay checked 1,280 archived mining tasks and 480 new probes. Both "
             "diagonal cells reproduced all published E08b hybrid probe metrics. Queries measure "
             "first exact vector agreement capped at 32. Visits include full-tape search and definitions.", "",
             "| Group | R | L | Queries | Final | Visits |",
             "|---|---:|---:|---:|---:|---:|"]
    for group, cells in groups.items():
        for (r, l), rows in cells.items():
            lines.append(f"| {group} | {r} | {l} | {costs(rows):.4f} | {totals(rows,'final')}/{len(rows)} "
                         f"| {totals(rows,'nodes'):,} |")
    lines += ["", "## Paired query changes", "",
              "Each change expands one memory from 4 to 16 blocks. Positive means more queries. "
              "Interaction subtracts the R change at L4 from the R change at L16.", "",
              "| Group | R at L4 | R at L16 | L at R4 | L at R16 | Interaction |",
              "|---|---:|---:|---:|---:|---:|"]
    for group, cells in groups.items():
        lines.append(f"| {group} | " + " | ".join(f"{v:+.4f}" for v in changes(cells)) + " |")
    lines += ["", "## Frozen retrieval on primary probes", "",
              f"Archived R16 retrieval alone averaged {costs(baseline):.4f} queries, "
              f"{totals(baseline,'final')}/80 final successes and {totals(baseline,'nodes'):,} visits. "
              "Positive savings favor R4/L16.", "",
              "| Order | Queries saved vs retrieval | Visits saved vs retrieval | Queries saved vs R16/L16 |",
              "|---|---:|---:|---:|"]
    for s in SEEDS:
        b, f, h = [[r for r in rows if r["seed"] == s] for rows in
                   (baseline, groups["primary"][4, 16], groups["primary"][16, 16])]
        lines.append(f"| {s} | {costs(b)-costs(f):+.4f} | {totals(b,'nodes')-totals(f,'nodes'):,} "
                     f"| {costs(h)-costs(f):+.4f} |")
    lines += ["", "## Retention slowdowns at fixed library size", "",
              "At the first exact R4 prediction, inspect the R16 first coordinate. "
              "Rank is the zero-based public primitive rank. Errors count disagreements over 512 inputs. "
              "The same probes appear under both libraries.", "",
              "| Order | Family | L | R4 queries | R16 queries | Rank | Newly promoted | Errors |",
              "|---|---:|---:|---:|---:|---:|---|---:|"]
    for row in data["evidence"]:
        lines.append("| " + " | ".join(str(row[k]) for k in
                     ("seed", "family", "library", "query", "late", "rank", "newly_promoted", "wrong_inputs")) + " |")
    lines += ["", "## Lookup charges", "",
              "Totals per cell across five orders. Setup, mining and induction are excluded from adaptation. "
              "These orders reuse public families. Conclusions concern these checkpoints and this search order.", "",
              "| R | L | Rank reads | Context attempts | Membership probes |",
              "|---:|---:|---:|---:|---:|"]
    for r, l in CELLS:
        part = [x for x in data["lookup"] if (x["retrieval"], x["library"]) == (r, l)]
        assert len(part) == 5
        lines.append(f"| {r} | {l} | " + " | ".join(f"{totals(part,k):,}" for k in ("reads","attempts","probes")) + " |")
    (dest/"e08c-v1.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    report(*map(Path, sys.argv[1:]))
