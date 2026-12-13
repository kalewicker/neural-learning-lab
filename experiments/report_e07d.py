"""Paired E07d diagnosis with a fixed primary subset and complete block checks."""
import itertools
import json
import sys
from pathlib import Path

from e07c import PAIRS
from report_e07 import FORKS
from report_e07b import write_csv

SEEDS = range(7300,7305)
PRIMARY = ("srx???","srs???")
ARMS = ("supplied","learned","sham","empty")


def summarize(decisions,transfers):
    b = {(x["seed"],x["name"]):x for x in decisions}
    c = {(x["seed"],x["name"],x["fork"]):x for x in transfers}
    if len(decisions)!=25 or set(b)!=set(itertools.product(SEEDS,("A",*ARMS))):
        raise ValueError("incomplete induction panel")
    if len(transfers)!=100 or set(c)!=set(itertools.product(SEEDS,ARMS,FORKS)):
        raise ValueError("incomplete transfer panel")

    def total(n,f,k="queries"):
        return sum(c[s,n,f][k] for s in SEEDS)

    ref = "supplied"
    supports = {n:{(s,i) for s in SEEDS for i in b[s,n]["correct"]} for n in ARMS}
    hits = {n:{s for s in SEEDS if b[s,n]["found"]} for n in ARMS}
    contrasts = {}
    for n in ARMS[1:]:
        checks = {"support":len(supports[ref])>len(supports[n]),
                  "discovery":len(hits[ref])>len(hits[n])}
        for f in ("native","transplant"):
            checks[f] = total(ref,f)<total(n,f)
            checks[f+" final"] = total(ref,f,"final")>=total(n,f,"final")
        contrasts[n] = dict(gained=len(supports[ref]-supports[n]),lost=len(supports[n]-supports[ref]),
                            wins=len(hits[ref]-hits[n]),losses=len(hits[n]-hits[ref]),
                            failed=[k for k,v in checks.items() if not v])
    harm = total(ref,"remove")-total(ref,"transplant")
    sham = total(ref,"sham")-total(ref,"transplant")
    parents = sum(b[s,ref]["parents"]>=3 for s in hits[ref])
    uses = total(ref,"transplant","used")
    passed = (all(not contrasts[n]["failed"] for n in ("learned","sham")) and
              0<parents==len(hits[ref]) and uses>0 and harm>max(0,sham))
    metrics = {n:[len(supports[n]),len(hits[n]),
                  *[v for f in ("native","transplant") for v in
                    (f"{total(n,f)/80:.4f}",total(n,f,"final"))]] for n in ARMS}
    syntax = sorted({b[s,"A"]["accepted"][0] for s in SEEDS if b[s,"A"]["available"]})
    return dict(contrasts=contrasts,metrics=metrics,syntax=syntax,passed=passed,
                parents=parents,uses=uses,harm=harm/80,sham=sham/80)


def report(out,dest):
    data = json.loads((out/"verified.json").read_text())
    decisions,transfers = data["decisions"],data["transfers"]
    if len(decisions)!=125 or len(transfers)!=500:
        raise ValueError("full audited panel required")
    results = {p:summarize([x for x in decisions if x["parent"]==p],
                           [x for x in transfers if x["parent"]==p]) for p,_ in PAIRS}
    export = [dict(x,available=x.get("available",""),accepted=json.dumps(x["accepted"]),
                   correct=json.dumps(x["correct"])) for x in decisions]
    write_csv(dest/"e07d-decisions.csv",export)
    write_csv(dest/"e07d-forks.csv",transfers)
    passes = sum(results[p]["passed"] for p in PRIMARY)
    lines = ["# E07d · Can a supplied parent restore discovery and transfer?","",
             f"**{passes}/2 primary families passed.** The [registered diagnosis](../docs/e07d-v1.md) "
             "requires both. The two families were chosen after E07c because neither stored M1. "
             "These are repeated development tasks. Supplying M1 tests what the learner can do with it.",
             "", "[A and B decisions](e07d-decisions.csv) · [C forks](e07d-forks.csv)","",
             "The independent table audit checked 125 inductions and 8,000 assigned C paths. "
             "Overlapping decisions and transfer summaries matched E07c. All C recipients restore the learned checkpoint. "
             "Only the B addition persists from the intervention.",
             "", "## Primary comparisons","",
             "Counts compare supplied with each control. Support pairs use the same order and task. "
             "Discovery pairs use the same order. Ties fail strict improvement. Final counts must hold or improve.",
             "", "| Parent | Control | Supports gained / lost | Discoveries gained / lost | Failed checks |",
             "|---|---|---:|---:|---|"]
    for p in PRIMARY:
        r = results[p]
        for n,x in r["contrasts"].items():
            lines.append(f"| {p} | {n} | {x['gained']} / {x['lost']} | {x['wins']} / {x['losses']} "
                         f"| {', '.join(x['failed']) or 'none'} |")
    lines += ["","The supplied arm must use M1 on at least three supporting tasks per M2 discovery, "
              "use M2 in successful transplanted solutions and lose more queries from removing M2 than from removing V. "
              "Removal costs are relative to transplant. V is the matched sham definition.",
              "", "| Parent | M1 use qualified / discoveries | C uses / 80 | Remove M2 | Remove V | Overall |",
              "|---|---:|---:|---:|---:|---|"]
    for p in PRIMARY:
        r = results[p]
        lines.append(f"| {p} | {r['parents']} / {r['metrics']['supplied'][1]} | {r['uses']} "
                     f"| {r['harm']:.4f} | {r['sham']:.4f} | {'pass' if r['passed'] else 'fail'} |")
    for title,group in [("Primary outcomes",PRIMARY),("Representation checks",[p for p in results if p not in PRIMARY])]:
        lines += ["","## "+title,"","Support counts correct M2 programs after four observations. "
                  "Native and transplant show mean capped queries and final exact counts across 80 tasks each.",
                  "", "| Supplied parent | Learned syntax | B arm | Support / 80 | M2 / 5 | Native | Final | Transplant | Final |",
                  "|---|---|---|---:|---:|---:|---:|---:|---:|"]
        for p in group:
            r = results[p]
            for n,values in r["metrics"].items():
                lines.append("| "+" | ".join(map(str,[p,", ".join(r["syntax"]) or "empty",n,*values]))+" |")
    lines += ["","## Expanded node totals","",
              "Logical work across 25 blocks per row. Charge A once per block. Other C forks are in the CSV. "
              "Setup, unmetered mining overhead and the worker’s unused shadow trials are excluded.",
              "", "| Stage | Mining search | Selection base | Trial | Rewrite checks | Native C |",
              "|---|---:|---:|---:|---:|---:|"]
    for n in ("A",*ARMS):
        work = [sum(x[k] for x in decisions if x["name"]==n) for k in ("mining","selection","trial","checks")]
        native = sum(x["nodes"] for x in transfers if x["name"]==n and x["fork"]=="native")
        lines.append("| "+" | ".join([n,*[f"{v:,}" for v in work],f"{native:,}" if n!="A" else "—"])+" |")
    (dest/"e07d-v1.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    report(*map(Path,sys.argv[1:]))
