"""Compare a prefix-only selector with fixed orders and privileged bounds."""
import csv
import json
import sys
from pathlib import Path

from report_e08c import GROUPS, SEEDS, costs, retrieval, totals
from report_e08d import savings


def oracle(row):
    return min(("full", "head"), key=lambda a: (row[a+"_cost"], row[a+"_nodes"]))


def mapping(rows):
    # The objective decomposes by count. No group or task identifiers enter the map.
    return {n: min(("full", "head"), key=lambda a: sum(r[a+"_cost"] for r in rows if r["count"] == n))
            for n in sorted({r["count"] for r in rows})}


def evaluate(rows):
    expected = {(s, g, f) for s in SEEDS for g, families in GROUPS.items() for f in families}
    assert len(rows) == len(expected) and {(r["seed"], r["group"], r["family"]) for r in rows} == expected
    best = mapping(rows)
    for row in rows:
        row["oracle"] = oracle(row)
        row["pooled"] = best[row["count"]]
        arm = row["choice"]
        row.update(cost=row[arm+"_cost"], nodes=row[arm+"_nodes"]+row["screen"], final=row[arm+"_final"])
    return {g: [r for r in rows if r["group"] == g] for g in GROUPS}


def fixed(rows, policy):
    result = []
    for r in rows:
        arm = r[policy] if policy in ("oracle", "pooled") else policy
        result.append(dict(seed=r["seed"], cost=r[arm+"_cost"], nodes=r[arm+"_nodes"], final=r[arm+"_final"]))
    return result


def wins(rows):
    better = [r for r in rows if r["full_cost"] != r["head_cost"]]
    return sum(r["cost"] == min(r["full_cost"], r["head_cost"]) for r in better), len(better)


def decisions(groups, baseline, early):
    p, ret = groups["primary"], groups["retention"]
    full = fixed(p, "full")
    correct, unequal = wins(p)
    signal = (costs(p) < min(costs(full), costs(fixed(p, "head"))) and 2*correct > unequal)
    gates = {
        "retention": costs(ret) <= costs(early)+0.25 and totals(ret,"final") >= totals(early,"final"),
        "beats retrieval on queries": costs(p) < costs(baseline),
        "four order wins": sum(v > 0 for v in savings(baseline, p)) >= 4,
        "fewer visits than retrieval": totals(p, "nodes") < totals(baseline, "nodes"),
        "matches or beats full queries": totals(p, "cost") <= totals(p, "full_raw"),
        "matches or beats full visits": totals(p, "nodes") <= totals(full, "nodes"),
        "primary final successes": totals(p, "final") >= max(totals(baseline,"final"), totals(full,"final"))
    }
    return signal, gates


def report(source, dest):
    data = json.loads((source/"verified.json").read_text())
    rows, lookup = data["probes"], data["lookup"]
    groups = evaluate(rows)
    baseline = retrieval()
    with open("reports/e08d-probes.csv") as src:
        early = [dict(cost=int(r["cost"]), final=r["final"] == "True") for r in csv.DictReader(src)
                 if r["arm"] == "early" and r["group"] == "retention"]
    assert len(early) == 20 and sorted(r["seed"] for r in lookup) == list(SEEDS)
    signal, gates = decisions(groups, baseline, early)
    dest.mkdir(parents=True, exist_ok=True)
    with (dest/"e08e-decisions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# E08e · Can early matches guide retrieval?", "",
             f"**Signal test — {'pass' if signal else 'fail'}. Practical test — {'pass' if all(gates.values()) else 'fail'}.**", "",
             ", ".join(name + (" ✓" if value else " ✗") for name, value in gates.items()), "",
             "[Protocol](../docs/e08e-v1.md) · [Decisions](e08e-decisions.csv) · [Fixed controls](e08d-v1.md)", "",
             "Full prioritizes 1,280 retrieved programs. Head prioritizes the first 320. After four "
             "observations the rule uses full only if exactly one of the other 960 matches all four "
             "first-coordinate outputs. Independent replay checked 120 decisions and 240 archived "
             "branches. The same development families appear under five input orders.", "",
             "## Queries to first exact agreement", "",
             "Queries are capped at 32. Raw means original E08d timing. All other columns begin "
             "scoring at response four. Pooled picks one branch per exact match count using all 120 "
             "outcomes. Oracle picks per task, breaking query ties by visits. Both are optimistic "
             "in-sample comparisons with free choice.", "",
             "| Group | Raw full | Raw head | Full | Head | Rule | Pooled | Oracle | Correct on unequal pairs |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for g, part in groups.items():
        values = [totals(part, a+"_raw")/len(part) for a in ("full","head")]
        values += [costs(part if a == "rule" else fixed(part, a)) for a in ("full","head","rule","pooled","oracle")]
        correct, n = wins(part)
        lines.append(f"| {g} | " + " | ".join(f"{v:.4f}" for v in values) + f" | {correct}/{n} |")
    lines += ["", "## Which delayed branch won?", "",
              "| Group | Matches | Full wins | Ties | Head wins |",
              "|---|---|---:|---:|---:|"]
    for g, part in groups.items():
        for n in range(3):
            diffs = [r["head_cost"]-r["full_cost"] for r in part if min(2, r["count"]) == n]
            lines.append(f"| {g} | {['0','1','2+'][n]} | {sum(x>0 for x in diffs)} | "
                         f"{diffs.count(0)} | {sum(x<0 for x in diffs)} |")
    lines += ["", "## Search and screening", "",
              "Visits cover the chosen 32-response search and all prefix screening, including repeats. "
              "The unchosen branch is used for evaluation only. Oracle visits omit selection costs.", "",
              "| Group | Full chosen | Final exact | Search | Screen | Rule total | Full | Head | Oracle |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for g, part in groups.items():
        screen, total = totals(part,"screen"), totals(part,"nodes")
        counts = [total-screen, screen, total] + [totals(fixed(part, a),"nodes") for a in ("full","head","oracle")]
        lines.append(f"| {g} | {sum(r['choice']=='full' for r in part)} | {totals(part,'final')}/{len(part)} | "
                     + " | ".join(f"{v:,}" for v in counts) + " |")
    saved = savings(baseline, groups["primary"])
    lines += ["", f"Primary savings against E08b retrieval alone ({costs(baseline):.4f} queries, "
              f"{totals(baseline,'nodes'):,} visits) in order 7600–7604 were "
              + ", ".join(f"{v:+.4f}" for v in saved) + f". Early retention averaged {costs(early):.4f}.", "",
              f"Across five orders the shared lookup used {totals(lookup,'reads'):,} memory reads, "
              f"{totals(lookup,'attempts'):,} context attempts and {totals(lookup,'probes'):,} membership probes. "
              f"Head preparation added {totals(lookup,'selected_reads'):,} rank reads. Screening tested "
              f"{totals(lookup,'screened'):,} candidates. Training and setup are excluded. "
              "No runtime or confirmation claim.", ""]
    p = groups["primary"]
    cheapest = sum(min(r["head_nodes"], r["full_nodes"]) for r in p)
    gap = cheapest + totals(p, "screen") - totals(p, "full_nodes")
    lines += ["## Exploratory cost bound", "",
              "After observing the results, we checked whether any choice between these searches "
              "could pay for the same screen. Giving each primary task its cheaper search, regardless "
              f"of queries, costs {cheapest:,} visits. Adding {totals(p,'screen'):,} screening visits "
              f"gives {cheapest+totals(p,'screen'):,}, a difference of {gap:+,} from full. "
              "This bound applies only when screening is charged separately and its work is repeated "
              "in search. The query oracle above minimizes queries first.", ""]
    (dest/"e08e-v1.md").write_text("\n".join(lines))


if __name__ == "__main__":
    report(*map(Path, sys.argv[1:]))
