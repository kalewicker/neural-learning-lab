"""Render E06 only from a complete audited panel."""
import csv
import itertools
import json
import sys
from pathlib import Path
from statistics import mean

SEEDS = range(7100,7105)
IDS = [*range(16,48),*range(80,112)]
MODES = ("size","neural","global","context","shuffled")
ARMS = {"S1":(False,"size"),"S2":(True,"size"),"S3":(False,"neural"),"S4":(True,"neural"),
        "G−":(False,"global"),"G+":(True,"global"),"C−":(False,"context"),"C+":(True,"context"),
        "X−":(False,"shuffled"),"X+":(True,"shuffled")}
STAGES = ("replay","adaptive")
GROUPS = {"M":range(16,32),"N":range(32,48),"wrapM":range(80,96),"wrapN":range(96,112)}


def avg(rows,k):
    return mean(r[k] for r in rows)


def assemble(out):
    rows = list(map(json.loads,(out/"analysis.jsonl").read_text().splitlines()))
    wanted = itertools.product([False,True],SEEDS,[False,True],MODES,IDS)
    if [(r["active"],r["seed"],r["lib"],r["mode"],r["task"]) for r in rows]!=list(wanted):
        raise ValueError("full ordered panel required")
    by_arm = {}
    for index,stage in enumerate(STAGES):
        for a,(lib,mode) in ARMS.items():
            g = [r for r in rows if (r["active"],r["lib"],r["mode"])==(bool(index),lib,mode)]
            for r in g:
                r["all_nodes"] = r["nodes"]+r["probe"]
                r["group"] = next(label for label,ids in GROUPS.items() if r["task"] in ids)
                r["family"] = r["group"][-1]
                r["lost"] = int(r["lost"])
                for field in ("sustained","first90"):
                    if r[field] is None:
                        r[field] = 32
            by_arm[stage,a] = g
    return by_arm


def effects(v):
    guide0,guide1 = v["S1"]-v["S3"],v["S2"]-v["S4"]
    library0,library1 = v["S1"]-v["S2"],v["S3"]-v["S4"]
    return [(guide0+guide1)/2,(library0+library1)/2,guide0,guide1,guide1-guide0]


def report(out,prior,dest):
    data = assemble(out)
    inherited = [r for r in json.loads((prior/"induction.json").read_text()) if r["source"]=="M"]
    if [r["seed"] for r in inherited]!=list(SEEDS):
        raise ValueError("missing source")
    def metric(a,key):
        return avg(data["replay",a],key)
    work = all(metric("S4","exact_work")<metric(a,"exact_work") for a in ("S2","G+","C+","X+"))
    quality = metric("S4","cost")<=metric("S2","cost") and metric("S4","final")>=metric("S2","final")
    speed = metric("S4","cpu")<metric("S2","cpu")
    lines = ["# E06 · Neural guidance and the learned library", "",
             f"**{'Passed' if work and quality else 'Failed'} the replay development gate.** "
             f"S4 changed verifier visits by {metric('S4','exact_work')/metric('S2','exact_work')-1:+.1%} "
             f"and mean queries by {metric('S4','cost')-metric('S2','cost'):+.4f} relative to S2. "
             f"Worker CPU changed by {metric('S4','cpu')/metric('S2','cpu')-1:+.1%}.", "",
             "| Registered comparison | Outcome |","|---|---|",
             f"| Fewer visits than S2, G+, C+ and X+ | {'Pass' if work else 'Fail'} |",
             f"| Preserve S2 mean queries and final success | {'Pass' if quality else 'Fail'} |",
             f"| Lower worker CPU than S2 | {'Pass' if speed else 'Fail'} |",
             "", "Each policy has 64 E05 development tasks under five shared orders. M and N each include "
             "16 familiar bindings and 16 wrapped versions, with paired backgrounds. The 320 cases per arm "
             "are dependent. No locked data or tuning. The [protocol](../docs/e06-v1.md) freezes the comparison.",
             "", "S1 and S2 use size order. S3 and S4 use the trained guide. S2 and S4 have the E05 M library. "
             "Controls are global counts (G), context counts (C) and a shuffled-target neural model (X). "
             "Plus denotes the library, minus denotes primitives. The first three observations are shared. "
             "Only the untried suffix changes priority.",
             "", "Costs use first agreement on all 512 vectors, charging failures at the cap. "
             "Replay counts verifier visits. Adaptive totals also include rival probes before first agreement. "
             "Worker CPU runs to the end of the path including ranking, trace instrumentation and interaction, "
             "excluding fit, shared setup and private verification."]
    for stage in STAGES:
        lines += ["",f"## {stage.capitalize()}","","| Arm | Queries | Nodes to exact | M nodes | N nodes | Final /320 | Worker ms |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for arm in ARMS:
            g = data[stage,arm]
            m,n = (avg([r for r in g if r["family"]==k],"exact_total") for k in "MN")
            lines.append(f"| {arm} | {avg(g,'cost'):.4f} | {avg(g,'exact_total'):,.1f} | "
                         f"{m:,.1f} | {n:,.1f} | {sum(r['final'] for r in g)} | {avg(g,'cpu')/1e6:.2f} |")
        lines += ["", "Library effect by family. Positive values are extra visits to first exact agreement "
                  "after adding the entry. Call counts are means for enabled arms through the entire stream, "
                  "excluding the separate probe ledger.", "",
                  "| Ordering | M extra nodes | N extra nodes | M calls | N calls |",
                  "|---|---:|---:|---:|---:|"]
        for off,on in zip(list(ARMS)[::2],list(ARMS)[1::2]):
            def family(a,k,field):
                return avg([r for r in data[stage,a] if r["family"]==k],field)
            changes = [family(on,k,"exact_total")-family(off,k,"exact_total") for k in "MN"]
            calls = [family(on,k,"calls") for k in "MN"]
            lines.append(f"| {ARMS[on][1]} | {changes[0]:+,.1f} | {changes[1]:+,.1f} | "
                         f"{calls[0]:,.1f} | {calls[1]:,.1f} |")
        lines += ["","Mean factorial savings. Positive main effects mean lower cost. "
                  "Interaction is guide savings with the library minus guide savings without it.", "",
                  "| Cost | Guide | Library | Guide without library | Guide with library | Interaction |",
                  "|---|---:|---:|---:|---:|---:|"]
        for key,title in (("cost","Queries"),("exact_total","Nodes"),("cpu","Worker ms")):
            eff = effects({a:avg(data[stage,a],key)/(1e6 if key=="cpu" else 1) for a in ARMS})
            lines.append(f"| {title} | "+" | ".join(f"{v:+,.4f}" for v in eff)+" |")
        lines += ["", "S2 minus S4 by order, in node visits to exact agreement. Positive favors neural guidance.", "",
                  "| Order | M | N | Mixed |","|---|---:|---:|---:|"]
        for seed in SEEDS:
            def diff(k):
                return sum(sign*avg([r for r in data[stage,a] if r["seed"]==seed and r["family"] in k],
                                    "exact_total") for sign,a in ((1,"S2"),(-1,"S4")))
            lines.append(f"| {seed} | "+" | ".join(f"{diff(k):+,.1f}" for k in ("M","N","MN"))+" |")
    lines += ["","## Resource accounting","",
              "Each row averages a 64-task replay stream over the five orders. Fit includes teacher synthesis "
              "and one guide fit. Stream CPU includes fit and 64 complete searches. Setup is shared and reported separately. "
              "Practice visits are the three public examples per program. No new external training responses.",
              "", "| Arm | Fit ms | Practice visits | Rank ms/task | CPU s/stream | Total verifier visits/stream |",
              "|---|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        g = data["replay",arm]
        lines.append(f"| {arm} | {avg(g,'fit')/1e6:.2f} | {avg(g,'practice'):,.0f} | "
                     f"{avg(g,'rank')/1e6:.2f} | {(avg(g,'fit')+64*avg(g,'cpu'))/1e9:.3f} | "
                     f"{64*avg(g,'nodes'):,.0f} |")
    setup = sum(g[i]["setup"] for g in data.values() for i in range(0,320,64))
    lines += ["",f"Shared language setup used {setup/1e9:.3f} worker CPU seconds. "
              f"Batch elapsed time was {float((out/'elapsed.txt').read_text()):.1f} seconds. "
              "The physical run refits each model separately for the two phases. "
              f"Inherited E05 experience per order cost 768 observations and {avg(inherited,'base'):,.0f} "
              f"primitive training visits. The library additionally used {avg(inherited,'trial'):,.0f} "
              f"selection and {mean(r['proposal']['verification'] for r in inherited):,.0f} rewrite verification visits. "
              "These prior costs are outside the incremental stream ledger.",
              "", "## Audit scope", "",
              "All 6,400 paths were reconstructed with independent expression tables, including actions, "
              "verifier and probe charges, teacher labels, candidate ranks and full prediction curves. "
              "Neural fitting used shared-code deterministic replay. Size replay matched E05. "
              "The search metric excludes model arithmetic and sorting, so fewer visits alone do not establish a speedup.",
              "", "See [strata and work](e06-strata.csv) and [curves](e06-curves.csv)."]
    with (dest/"e06-strata.csv").open("w",newline="") as f,(dest/"e06-curves.csv").open("w",newline="") as c:
        w = csv.writer(f,lineterminator="\n")
        cw = csv.writer(c,lineterminator="\n")
        keys = ["cost","first90","sustained","final","lost","limited","auc","unseen_auc","queries","expanded",
                "calls","probe_calls","exact_work","exact_total","nodes","probe","all_nodes","rank","cpu"]
        w.writerow(["phase","arm","stratum","n",*keys])
        cw.writerow(["phase","arm","stratum","q","exact","full","unseen"])
        for (stage,arm),g in data.items():
            for label in GROUPS:
                b = [r for r in g if r["group"]==label]
                w.writerow([stage,arm,label,len(b),*[avg(b,key) for key in keys]])
                for q in range(33):
                    cw.writerow([stage,arm,label,q,mean(r["full"][q]==512 for r in b),
                                 mean(r["full"][q]/512 for r in b),mean(r["unseen"][q] for r in b)])
    (dest/"e06-v1.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    report(*map(Path,sys.argv[1:]))
