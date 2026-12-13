"""Summarize all registered E07c pairs without conditioning on learning success."""
import itertools
import json
import sys
from pathlib import Path

from e07c import PAIRS
from report_e07 import FORKS,NAMES
from report_e07b import write_csv

SEEDS = range(7300,7305)


def summarize(decisions,transfers):
    def index(rows,fields,expected):
        result = {tuple(row[k] for k in fields):row for row in rows}
        if len(result)!=len(rows) or set(result)!=set(expected):
            raise ValueError("incomplete or duplicate assignments")
        return result

    b = index(decisions,["seed","name"],itertools.product(SEEDS,("A",*NAMES)))
    c = index(transfers,["seed","name","fork"],itertools.product(SEEDS,NAMES,FORKS))
    a,d,t = "access","deprived","transplant"
    hits = {n:sum(b[s,n]["found"] for s in SEEDS) for n in NAMES}
    gained = lost = 0
    for s in SEEDS:
        x,y = (set(b[s,n]["correct"]) for n in (a,d))
        gained += len(x-y)
        lost += len(y-x)

    def total(n,f,key="queries"):
        return sum(c[s,n,f][key] for s in SEEDS)

    def advantage(f):
        return total(a,f)<total(d,f) and total(a,f,"final")>=total(d,f,"final")

    harm = total(a,"remove")-total(a,t)
    sham = total(a,"sham")-total(a,t)
    rescue = total(d,t)-total(d,"rescue")
    links = {
        "parent use":hits[a]>0 and all(b[s,a]["parents"]>=3 for s in SEEDS if b[s,a]["found"]),
        "discovery":hits[a]>hits[d],
        "controls":hits["absent"]==hits["diverse"]==0,
        "transfer":advantage("native") and advantage(t),
        "M2 use":total(a,t,"used")>0,
        "removal":harm>max(0,sham),
        "rescue":rescue>0 and total(d,"rescue")<=total(a,t)}
    return dict(available=sum(b[s,"A"]["available"] for s in SEEDS),hits=hits,gained=gained,lost=lost,
                facilitation=links["discovery"] and gained>lost and links["transfer"],
                failed=[name for name,ok in links.items() if not ok],
                means=[total(n,f)/80 for f in ("native",t) for n in (a,d)],
                finals=[total(n,f,"final") for f in ("native",t) for n in (a,d)],
                harm=harm/80,sham=sham/80,rescue=rescue/80)


def report(out,dest):
    data = json.loads((out/"verified.json").read_text())
    decisions,transfers = data["decisions"],data["transfers"]
    if len(decisions)!=150 or len(transfers)!=625:
        raise ValueError("expected full panel")
    result = {}
    for p,u in PAIRS:
        result[p] = summarize([x for x in decisions if x["parent"]==p],
                              [x for x in transfers if x["parent"]==p])
    export = []
    for x in decisions:
        x = x.copy()
        x.setdefault("available","")
        for key in ("correct","accepted"):
            x[key] = json.dumps(x[key])
        export.append(x)
    write_csv(dest/"e07c-decisions.csv",export)
    write_csv(dest/"e07c-forks.csv",transfers)
    passes = sum(r["facilitation"] for r in result.values())
    chains = sum(not r["failed"] for r in result.values())
    lines = ["# E07c · Does the discovery advantage recur across families?","",
             f"**Facilitation {'passed' if passes>=4 else 'failed'} in the panel** with {passes}/5 families "
             f"meeting all comparisons (required 4/5). The stricter E07 chain passed in {chains}/5 (required 5/5).",
             "", "[Registration](../docs/e07c-v1.md) · [A and B decisions](e07c-decisions.csv) · [C forks](e07c-forks.csv)",
             "", "The learner attempted each parent from scratch in five orders. "
             "An unavailable parent leaves both paired libraries empty. All 25 blocks count. "
             "The audit reconstructed 150 inductions and 10,000 assigned C trajectories. "
             "Orders reuse tasks. Families share the same negation, rotation, grammar and diverse control.",
             "", "## Parent acquisition","",
             "Final counts cover all 80 A mining tasks per family. Correct parent uses require the intended "
             "three-argument function and an exact bound first output. A different program can solve a particular "
             "binding. Positive trial costs mean the nominated definition increased selection work.",
             "", "| Parent | Final | Correct parent uses | Trials | Trial minus base selection nodes | M1 available |",
             "|---|---:|---:|---:|---:|---:|"]
    for p,r in result.items():
        a = [x for x in decisions if x["parent"]==p and x["name"]=="A"]
        trials = [x for x in a if x["trial"]]
        delta = sum(x["trial"]-x["selection"] for x in trials)
        lines.append(f"| {p} | {sum(x['final'] for x in a)} | {sum(len(x['correct']) for x in a)} "
                     f"| {len(trials)} | {delta:+,} | {r['available']}/5 |")
    lines += ["", "## Early support and discovery","",
             "M1 counts available checkpoints. The next five counts give accepted semantic M2 entries out of five orders. "
             "Gains and losses compare the same 80 mining tasks per family with access versus sham. "
             "A support must implement the right M2 and predict the bound first output on all 512 inputs after four observations.",
             "", "| Parent | Sham | M1 | Access | Deprived | Intact | Absent | Diverse | Gained | Lost | Facilitation |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for p,u in PAIRS:
        r = result[p]
        cells = [p,u,r["available"],*[r["hits"][n] for n in NAMES],r["gained"],r["lost"],
                 "pass" if r["facilitation"] else "fail"]
        lines.append("| "+" | ".join(map(str,cells))+" |")
    lines += ["","## Transfer","",
              "Each pair gives access / deprived results, with mean capped queries and final exact counts out of 80. "
              "Both recipients restore the same A checkpoint. Removal costs and deprived rescue savings are mean query differences from transplant.",
              "", "| Parent | Native | Final | Transplant | Final | Remove M2 | Remove V | Rescue | Failed E07 links |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for p,r in result.items():
        cells = [p]
        for i in (0,2):
            cells.append(" / ".join(f"{v:.4f}" for v in r["means"][i:i+2]))
            cells.append(" / ".join(map(str,r["finals"][i:i+2])))
        cells.extend(f"{r[k]:.4f}" for k in ("harm","sham","rescue"))
        cells.append(", ".join(r["failed"]) or "none")
        lines.append("| "+" | ".join(cells)+" |")
    lines += ["","## Logical work","",
              "Expanded nodes over all 25 blocks. A is charged once per block. C uses native paths only here. "
              "The CSV lists all five forks as totals across 16 tasks per order. B queries are summed capped acquisition costs over 16 mining tasks. "
              "The worker also runs shadow trials for other policies. These cannot affect the primitive decision and are excluded from logical totals.",
              "", "| Stage | Mining | Selection | Trial | Rewrite | Native C |","|---|---:|---:|---:|---:|---:|"]
    for name in ("A",*NAMES):
        work = [sum(x[k] for x in decisions if x["name"]==name) for k in ("mining","selection","trial","checks")]
        native = sum(x["nodes"] for x in transfers if x["name"]==name and x["fork"]=="native")
        lines.append("| "+" | ".join([name,*[f"{v:,}" for v in work],f"{native:,}" if name!="A" else "—"])+" |")
    (dest/"e07c-v1.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    report(*map(Path,sys.argv[1:]))
