"""Render summaries only from complete E03 audits and the paired E02 reference."""
import csv
import itertools
import json
import statistics
import sys
from pathlib import Path

mean = statistics.mean
ARMS = ["R128","S128","R8","S8","Rcut","Scut","N","H"]


def avg(rows,key):
    return mean(r[key] for r in rows)


def report(out,reference,dest):
    rows = list(map(json.loads,(out/"analysis.jsonl").read_text().splitlines()))
    seeds = range(7100,7105)
    if [(r["seed"],r["task"],r["arm"]) for r in rows]!=list(itertools.product(seeds,range(80),ARMS)):
        raise ValueError("incomplete E03")
    ref = {(r["seed"],r["task"]):r for r in map(json.loads,(reference/"tasks.jsonl").read_text().splitlines())}
    if len(ref)!=1360:
        raise ValueError("incomplete E02")
    groups = {a:[r for r in rows if r["arm"]==a] for a in ARMS}
    groups["A"] = [r["direct"] for r in groups["R128"]]
    groups["B"] = [r["direct"] for r in groups["N"]]
    def cost(arm):
        return avg(groups[arm],"cost")
    er = mean(ref[s,i]["cost"] for s,i in itertools.product(seeds,range(80)))
    es = mean(ref[0,i]["cost"] for i in range(80))
    gap = cost("R128")-cost("S128")
    lines = ["# E03 · Bounded inference", "",
             "Each arm covers 80 development tasks × 5 paired seeds. R and S select random and maximum-entropy "
             "inputs. Numbers denote retained behaviors per coordinate. Cut limits each search to 2,048 of 3,971 "
             "behaviors at K=128. N and H use neural and hybrid acquisition with the K=128 symbolic predictor. "
             "A and B score the neural predictions on R128 and N streams respectively.", "",
             f"R128 minus S128 saved **{gap:.3f} queries** ({gap/cost('R128'):.1%}). "
             f"Matched E02 saved {er-es:.3f} ({er:.3f} random versus {es:.3f} active). "
             f"The bounded comparison retained {gap/(er-es):.1%} of that absolute gap. "
             "E02 active runs enter once per task. Repeated orders and common permutations are dependent.", "",
             "| Arm | First exact | Final exact /400 | Lost exact | Sustained | First 90% | Full AUC | Unseen AUC |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for a,g in groups.items():
        sustained = mean(32 if r["sustained"] is None else r["sustained"] for r in g)
        ninety = mean(32 if r["first90"] is None else r["first90"] for r in g)
        lines.append(f"| {a} | {cost(a):.3f} | {sum(r['final'] for r in g)} | "
                     f"{sum(r['lost'] for r in g)} | {sustained:.3f} | {ninety:.3f} | "
                     f"{avg(g,'auc'):.5f} | {avg(g,'unseen_auc'):.5f} |")
    lines += ["","Times include failures at 32. AUC is normalized over 0–32. "
              "The [curves](e03-curves.csv) include all budgets and calibration is in "
              "[reliability bins](e03-calibration.csv).", "",
              "## Search diagnostics", "",
              "| Arm | Reachable | Identified | Empty | Cap | Truth at 2 | Truth at 4 | No elimination / path | Bits / query |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a in ARMS:
        g = groups[a]
        hist = [h for r in g for h in r["history"][1:]]
        terms = [sum(r["stop"]==s for r in g) for s in ("identified","search_limit","cap")]
        cov = [mean(r["history"][min(q,r["queries"])]["covered"] for r in g) for q in (2,4)]
        lines.append(f"| {a} | {sum(r['reachable'] for r in g)} | {terms[0]} | {terms[1]} | {terms[2]} | "
                     f"{cov[0]:.1%} | {cov[1]:.1%} | {sum(h['gain']==0 for h in hist)/400:.3f} | "
                     f"{avg(hist,'gain'):.3f} |")
    lines.extend(["", "Truth requires all three coordinates retained. Early stops carry forward. "
                  "Identification requires full search certification. A restricted prefix can predict exactly "
                  "without certification. Information gain uses the private full-class posterior after the actual query.",
                  "", "## Resource ledger", "",
                  "| Arm | IDs scanned | Search reads | Selection reads | Stop query | CPU ms to stop | CPU ms whole path |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for a in ARMS:
        g = groups[a]
        lines.append(f"| {a} | {avg(g,'scanned'):.1f} | {avg(g,'reads'):,.1f} | "
                     f"{avg(g,'selection'):,.1f} | {avg(g,'queries'):.3f} | "
                     f"{avg(g,'cpu')/1e6:.3f} | {avg(g,'path_cpu')/1e6:.3f} |")
    lines.extend(["", "Means include recovery and all selection work until symbolic stop. R128 includes the A ensemble, "
                  "so compare table reads for symbolic work. A and B continue to query 32. Worker CPU includes "
                  "neural predictions and training where applicable. Setup and private evaluation are excluded. "
                  f"Batch elapsed time was {float((out/'elapsed.txt').read_text()):.2f} s. Timing is descriptive.", "",
                  "## Neural diagnostics", "",
                  "Three cold-start MLPs, 3,160 parameters each. Per-path averages count member-input pairs, "
                  "with training counted separately. NLL in nats and multiclass Brier are prequential, averaged within path.",
                  "", "| Stream | Prediction examples | Training examples | NLL | Brier |","|---|---:|---:|---:|---:|"])
    for a in ("R128","N","H"):
        g = groups[a]
        lines.append(f"| {a} | {avg(g,'forwards'):,.1f} | {avg(g,'training'):,.1f} | "
                     f"{avg(g,'nll'):.4f} | {avg(g,'brier'):.4f} |")
    lines.extend(["","## Paired savings by seed", "",
                  "| Seed | E02 | K=128 | K=8 | Cut |","|---|---:|---:|---:|---:|"])
    for s in seeds:
        def block(a):
            return avg([r for r in groups[a] if r["seed"]==s],"cost")
        gaps = [mean(ref[s,i]["cost"] for i in range(80))-es]
        gaps += [block("R"+v)-block("S"+v) for v in ("128","8","cut")]
        lines.append(f"| {s} | "+" | ".join(f"{v:.3f}" for v in gaps)+" |")
    lines.extend(["","An independent enumeration checked posterior membership, actions and read counts. "
                  "Neural outputs were replayed with the original model code. This development comparison "
                  "does not measure cross-task transfer, AST generation costs or matched compute."])
    with (dest/"e03-curves.csv").open("w",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["arm","q","exact","full","unseen","coverage","truth_mass","truncated","incomplete_scan"])
        for a,g in groups.items():
            for q in range(33):
                vals = [mean(r["full"][q]==1 for r in g)]
                vals += [mean(r[key][q] for r in g) for key in ("full","unseen")]
                if a in ARMS:
                    hist = [r["history"][min(q,r["queries"])] for r in g]
                    vals += [avg(hist,k) for k in ("covered","mass","truncated","incomplete")]
                writer.writerow([a,q,*vals,*([""]*(7-len(vals)))])
    with (dest/"e03-calibration.csv").open("w",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["arm","lower","count","mean_confidence","accuracy"])
        for a in ("R128","N","H"):
            for i in range(10):
                n,p,h = map(sum,zip(*(r["bins"][i] for r in groups[a])))
                writer.writerow([a,i/10,int(n),p/n if n else "",h/n if n else ""])
    (dest/"e03-v1.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    report(*map(Path,sys.argv[1:]))
