"""Pair active decisions with the exact uniform reference and fourth-query bound."""
import csv
import json
import sys
from pathlib import Path
from statistics import mean

from report_e08c import SEEDS, GROUPS, totals


def pair(data):
    fields = ("seed", "block", "group", "family")
    def key(r):
        return tuple(r[f] for f in fields)
    decisions = {key(r): r for r in data["decisions"]}
    branches = {(key(r), r["offset"]): r for r in data["probes"]}
    assert len(decisions) == len(data["decisions"]) == 240
    assert len(branches) == len(data["probes"]) == 1920
    rows = []
    for seed in SEEDS:
        for block in (4, 16):
            for group, families in GROUPS.items():
                for family in families:
                    k = (seed, block, group, family)
                    d = decisions[k]
                    options = [branches[k, i] for i in range(8)]
                    active = options[d["choice"]]
                    row = dict(d, moved=d["choice"] != 0, min_nodes=min(t["nodes"] for t in options),
                               oracle=min(t["cost"] for t in options))
                    for metric in ("cost", "nodes", "final", "exact4"):
                        row["fixed_"+metric] = int(options[0][metric])
                        row["uniform_"+metric] = mean(int(t[metric]) for t in options)
                        row["active_"+metric] = int(active[metric])
                    row["charged"] = active["nodes"] + d["lookahead"] + d["scoring"]
                    rows.append(row)
    return rows


def select(rows, group, block):
    return [r for r in rows if r["group"] == group and r["block"] == block]


def avg(rows, field):
    return mean(r[field] for r in rows)


def decisions(rows):
    p = select(rows, "primary", 16)
    before, after = [select(rows, "retention", k) for k in (4, 16)]
    wins = sum(sum(r["fixed_cost"]-r["active_cost"] for r in p if r["seed"] == s) > 0 for s in SEEDS)
    signal = {
        "fewer queries than fixed": avg(p,"active_cost") < avg(p,"fixed_cost"),
        "fewer queries than uniform": avg(p,"active_cost") < avg(p,"uniform_cost"),
        "four order wins": wins >= 4,
        "final successes": totals(p,"active_final") >= max(totals(p,"fixed_final"), totals(p,"uniform_final"))
    }
    extra = {
        "charged visits": totals(p,"charged") <= totals(p,"fixed_nodes"),
        "retention": avg(after,"active_cost") <= avg(before,"active_cost")+0.25
                     and totals(after,"active_final") >= totals(before,"active_final")
    }
    return signal, extra


def report(source, dest):
    data = json.loads((source/"verified.json").read_text())
    rows = pair(data)
    signal, extra = decisions(rows)
    passed = all(signal.values())
    dest.mkdir(parents=True, exist_ok=True)
    for name, records in (("decisions", rows), ("searches", data["probes"]), ("lookup", data["lookup"])):
        with (dest/f"e08f-{name}.csv").open("w", newline="") as out:
            writer = csv.DictWriter(out, list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    lines = ["# E08f · One query chosen by disagreement", "",
             f"**Signal test — {'pass' if passed else 'fail'}. Practical test — "
             f"{'pass' if passed and all(extra.values()) else 'fail'}.**", "",
             ", ".join(k+(" ✓" if v else " ✗") for k, v in {**signal, **extra}.items()), "",
             "[Protocol](../docs/e08f-v1.md) · [Decisions](e08f-decisions.csv) · "
             "[Searches](e08f-searches.csv) · [Shared lookup](e08f-lookup.csv)", "",
             "After three responses each coordinate keeps the incumbent and up to three more "
             "consistent ranks among the next 128. The fourth input maximizes pairwise disagreement "
             "over eight options. Ties favor the earliest option. All other inputs retain relative order. "
             "Replay verified 1,280 archived mining tasks, 240 decisions and 1,920 searches. Fixed "
             "traces matched E08b. Five input orders repeat the same public families.", "",
             "## Mean queries to first exact vector", "",
             "Costs are capped at 32. Uniform averages all eight choices per task. Oracle reports "
             "the minimum with hindsight. Moved counts choices that changed the fourth input.", "",
             "| Group | Block | Tasks | Fixed | Uniform | Active | Oracle | Moved |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    parts = [(g,k,select(rows,g,k)) for g in GROUPS for k in (4,16)]
    for g,k,part in parts:
        lines.append(f"| {g} | {k} | {len(part)} | " +
                     " | ".join(f"{avg(part,f):.5f}" for f in ("fixed_cost","uniform_cost","active_cost","oracle"))
                     + f" | {totals(part,'moved')} |")
    lines += ["", "## Exact predictions", "",
              "Counts over each group. Uniform counts are expectations.", "",
              "| Group | Block | Fixed at 4 | Uniform at 4 | Active at 4 | Fixed final | Uniform final | Active final |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for g,k,part in parts:
        lines.append(f"| {g} | {k} | " + " | ".join(f"{totals(part,a+'_'+f):g}" for f in ("exact4","final")
                                                  for a in ("fixed","uniform","active")) + " |")
    lines += ["", "## Primary savings at block 16", "",
              "Positive favors active. Visit totals include selection.", "",
              "| Order | Queries vs fixed | Queries vs uniform | Visits vs fixed |",
              "|---|---:|---:|---:|"]
    p = select(rows, "primary", 16)
    for seed in SEEDS:
        part = [r for r in p if r["seed"] == seed]
        a = avg(part,"active_cost")
        lines.append(f"| {seed} | {avg(part,'fixed_cost')-a:+.6f} | {avg(part,'uniform_cost')-a:+.6f} | "
                     f"{totals(part,'fixed_nodes')-totals(part,'charged'):+,} |")
    lines += ["", "## Expanded visits", "",
              "Each active task pays for one search, including its first three responses, plus lookahead "
              "and pool scoring. The seven alternatives are evaluation only. Lookup is shared. "
              "Training, setup and sorting are excluded.", "",
              "| Group | Block | Fixed | Chosen search | Lookahead | Scoring | Active total |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for g,k,part in parts:
        lines.append(f"| {g} | {k} | " + " | ".join(f"{totals(part,f):,}" for f in
                     ("fixed_nodes","active_nodes","lookahead","scoring","charged")) + " |")
    early, late = [select(rows,"retention",k) for k in (4,16)]
    lines += ["", f"At block 16 primary selection read {totals(p,'reads'):,} additional candidate ranks, "
              f"evaluated {totals(p,'checks'):,} prefix predictions and {totals(p,'predictions'):,} pool predictions, "
              f"and compared {totals(p,'pairs'):,} pairs. Pair comparisons are separate from expression visits.", "",
              f"Active retention at 16 changed by {avg(late,'active_cost')-avg(early,'active_cost'):+.2f} queries "
              f"from active at 4 and {avg(late,'active_cost')-avg(early,'fixed_cost'):+.2f} from fixed at 4. "
              "These development results cover one query position and one candidate neighborhood.", ""]
    lines += ["## Exploratory check on tied scores", "",
              "At block 16 some primary committees gave every input the same score. "
              "The fixed-to-oracle gap sums the queries a perfect fourth choice could save. "
              "Positive savings favor active over uniform.", "",
              "| Scores | Tasks | No pairs | Fixed-to-oracle gap | Mean savings vs uniform |",
              "|---|---:|---:|---:|---:|"]
    for flat in (True, False):
        subset = [r for r in p if (len(set(r["scores"])) == 1) == flat]
        if subset:
            lines.append(f"| {'All tied' if flat else 'Varying'} | {len(subset)} | "
                         f"{sum(r['pairs']==0 for r in subset)} | "
                         f"{totals(subset,'fixed_cost')-totals(subset,'oracle')} | "
                         f"{avg(subset,'uniform_cost')-avg(subset,'active_cost'):+.4f} |")
    room = totals(p, "fixed_nodes") - totals(p, "min_nodes")
    charge = totals(p, "lookahead") + totals(p, "scoring")
    lines += ["", "## Exploratory cost bound", "",
              f"Choosing the cheapest search of eight separately for every primary probe at block 16 "
              f"could save at most {room:,} visits against fixed. Lookahead and scoring cost {charge:,}. "
              f"Even this privileged choice would exceed fixed by {charge-room:,} visits if it paid the same "
              "selection bill. This bound concerns full-tape work and says nothing about a solver "
              "that stops early or reuses evaluations.", ""]
    (dest/"e08f-v1.md").write_text("\n".join(lines))


if __name__ == "__main__":
    report(*map(Path, sys.argv[1:]))
