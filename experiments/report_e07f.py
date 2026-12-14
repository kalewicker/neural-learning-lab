"""Report the E07f acquisition and transfer gates over all assigned orders."""
import itertools
import json
import sys
from pathlib import Path

from e07f import ARMS,FAMILIES
from report_e07 import FORKS
from report_e07b import write_csv

SEEDS = range(7300,7305)


def index(rows,fields,keys):
    result = {tuple(x[k] for k in fields):x for x in rows}
    if len(result)!=len(rows) or set(result)!=set(keys):
        raise ValueError("incomplete or duplicate panel")
    return result


def summarize(acquisitions,decisions,transfers,*,seeds=SEEDS):
    a = index(acquisitions,["seed"],itertools.product(seeds))
    b = index(decisions,["seed","name"],itertools.product(seeds,ARMS))
    c = index(transfers,["seed","name","fork"],itertools.product(seeds,ARMS,FORKS))
    counts = {n:sum(x[n+"_found"] for x in acquisitions) for n in ("single","multiple")}
    stats = {}
    for n in ARMS:
        def total(f,k="queries"):
            return sum(c[s,n,f][k] for s in seeds)
        hits = {s for s in seeds if b[s,n]["found"]}
        support = {(s,i) for s in seeds for i in b[s,n]["correct"]}
        stats[n] = dict(hits=hits,support=support,native=total("native"),transplant=total("transplant"),
                        native_final=total("native","final"),transplant_final=total("transplant","final"),
                        uses=total("transplant","used"),harm=total("remove")-total("transplant"),
                        sham=total("sham")-total("transplant"))
    x = stats["multiple"]
    linked = sum(a[s,]["multiple_found"] and b[s,"multiple"]["parents"]>=3 for s in x["hits"])
    checks = {"acquisition":counts["multiple"]>counts["single"],"provenance":0<linked==len(x["hits"]),
              "M2 use":x["uses"]>0,"removal":x["harm"]>max(0,x["sham"])}
    contrasts = {}
    for n in ("single","sham","empty","supplied"):
        y = stats[n]
        failed = [k for k in ("hits","support") if len(x[k])<=len(y[k])]
        for f in ("native","transplant"):
            if x[f]>=y[f]:
                failed.append(f)
            if x[f+"_final"]<y[f+"_final"]:
                failed.append(f+" final")
        if n!="supplied":
            checks[n] = not failed
        pairs = [f"{len(x[k]-y[k])} / {len(y[k]-x[k])}" for k in ("support","hits")]
        contrasts[n] = [*pairs,", ".join(failed) or "none"]
    return counts,stats,linked,contrasts,[k for k,v in checks.items() if not v]


def report(out,dest):
    data = json.loads((out/"verified.json").read_text())
    blocks = [data[k] for k in ("acquisitions","decisions","transfers")]
    if list(map(len,blocks))!=[10,50,250]:
        raise ValueError("full audited panel required")
    results = {p:summarize(*[[r for r in rows if r["parent"]==p] for rows in blocks]) for p,_ in FAMILIES}
    for label,rows in zip(("acquisition","decisions","forks"),blocks):
        write_csv(dest/f"e07f-{label}.csv",[{k:json.dumps(v) if isinstance(v,list) else v
                                             for k,v in row.items()} for row in rows])
    passes = sum(not r[-1] for r in results.values())
    lines = ["# E07f · Learning the parent from alternative explanations","",
             f"**{passes}/2 families passed.** Both must pass the [registered comparisons](../docs/e07f-v1.md). "
             "The panel reuses the two subtraction families that failed acquisition in E07c and five orders per family.",
             "", "[Acquisition](e07f-acquisition.csv) · [B decisions](e07f-decisions.csv) · [C forks](e07f-forks.csv)",
             "", "The independent replay verified 20 A decisions, 50 B decisions and 4,000 assigned C paths. "
             "Single reproduced E07c acquisition. Empty, sham and supplied controls matched E07e priority.",
             "", "## Acquisition","",
             "Both methods start with the same provisional solutions. Multiple counts alternative six-node programs "
             "with identical bound outputs. Both test only one proposal on eight selection tasks. An accepted entry "
             "reaches B regardless of its semantics. M1 counts exact parent behavior up to argument permutation.",
             "", "| Family | Single M1 / 5 | Multiple M1 / 5 | Linked / M2 | C uses / 80 | Remove M2 | Remove V | Failed criteria |",
             "|---|---:|---:|---:|---:|---:|---:|---|"]
    def row(*values):
        lines.append("| "+" | ".join(map(str,values))+" |")
    for p,(counts,stats,linked,_,failed) in results.items():
        x = stats["multiple"]
        row(p,counts["single"],counts["multiple"],f"{linked} / {len(x['hits'])}",x["uses"],
            f"{x['harm']/80:.4f}",f"{x['sham']/80:.4f}",", ".join(failed) or "none")
    lines += ["","Linked discoveries require a correct acquired M1 used on at least three support tasks. "
              "C uses count successful transplanted M2 selections. Removal costs are mean extra queries relative to transplant.",
              "", "## Discovery and transfer","",
              "Support counts correct early M2 programs after four observations. Hits count semantic M2 acceptances. "
              "Only B additions reach C. Each transfer column shows mean capped queries followed by final exact counts.",
              "", "| Family | Arm | Support / 80 | Hits / 5 | Native | Final / 80 | Transplant | Final / 80 |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for p,(_,stats,_,_,_) in results.items():
        for n,x in stats.items():
            row(p,n,len(x["support"]),len(x["hits"]),f"{x['native']/80:.4f}",x["native_final"],
                f"{x['transplant']/80:.4f}",x["transplant_final"])
    lines += ["","Multiple versus each control, paired by task for supports and order for hits. "
              "Strict improvement excludes ties. Supplied is a descriptive benchmark outside the gate.",
              "", "| Family | Control | Support gained / lost | Hits gained / lost | Failed comparisons |",
              "|---|---|---:|---:|---|"]
    for p,(_,_,_,contrasts,_) in results.items():
        for n,values in contrasts.items():
            row(p,n,*values)
    a,b,c = blocks
    lines += ["","## Logical work","",
              "Expanded node visits over ten blocks. A includes shared base search, selection, proposal trials and "
              "rewrite checks. Multiple also includes per-coordinate table evaluation. The separate one-time index "
              "costs 90 × 144 × 512 × 6 = 39,813,120 visits. Setup and lookup overhead are excluded. "
              "B includes selection and checks. C shows native only. No runtime or break-even claim.",
              "", "| Arm | A excluding index | B | Native C |","|---|---:|---:|---:|"]
    for n in ARMS:
        cost = sum(r["mining"]+r["selection"]+r[n+"_trial"]+r[n+"_checks"] for r in a) if n in ("single","multiple") else None
        discovery = sum(r["mining"]+r["selection"]+r["trial"]+r["checks"] for r in b if r["name"]==n)
        native = sum(r["nodes"] for r in c if r["name"]==n and r["fork"]=="native")
        row(n,f"{cost:,}" if cost is not None else "—",f"{discovery:,}",f"{native:,}")
    (dest/"e07f-v1.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    report(*map(Path,sys.argv[1:]))
