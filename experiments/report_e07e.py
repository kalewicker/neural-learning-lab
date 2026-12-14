"""Report reuse, semantic discovery and transfer on the fixed subtraction panel."""
import itertools
import json
import sys
from pathlib import Path

from e07e import FAMILIES,POLICIES
from report_e07 import FORKS
from report_e07b import write_csv

SEEDS = range(7300,7305)
ARMS = ("supplied","sham","empty")
CELLS = tuple(itertools.product(POLICIES,ARMS))


def summarize(decisions,transfers):
    def index(rows,fields,keys):
        result = {tuple(r[f] for f in fields):r for r in rows}
        if len(rows)!=len(result) or set(result)!=set(keys):
            raise ValueError("missing or duplicate assignments")
        return result
    b = index(decisions,("seed","policy","name"),itertools.product(SEEDS,POLICIES,ARMS))
    c = index(transfers,("seed","policy","name","fork"),itertools.product(SEEDS,POLICIES,ARMS,FORKS))
    stats = {}
    for cell in CELLS:
        def total(f,k="queries"):
            return sum(c[s,*cell,f][k] for s in SEEDS)
        rows = [b[s,*cell] for s in SEEDS]
        hits = {r["seed"] for r in rows if r["found"]}
        support = {(r["seed"],i) for r in rows for i in r["correct"]}
        reuse = {r["seed"] for r in rows if r["found"] and r["parents"]>=3}
        stats[cell] = dict(hits=hits,support=support,reuse=reuse,
            native=total("native"),transplant=total("transplant"),
            native_final=total("native","final"),transplant_final=total("transplant","final"),
            uses=total("transplant","used"),harm=total("remove")-total("transplant"),
            sham=total("sham")-total("transplant"),work=sum(
                r["mining"]+r["selection"]+r["trial"] for r in rows),
            checks=sum(r["checks"] for r in rows),c_nodes=total("native","nodes"))
    contrasts = []
    gates = {}
    for policy in ("priority","swap"):
        x = stats[policy,"supplied"]
        checks = {"reuse":len(x["reuse"])>len(stats["original","supplied"]["reuse"]),
                  "C use":x["uses"]>0,"removal":x["harm"]>max(0,x["sham"])}
        controls = [("original","supplied"),(policy,"sham"),(policy,"empty")]
        if policy=="priority":
            controls.append(("swap","supplied"))
        for cell in controls:
            y = stats[cell]
            failed = [k for k in ("support","hits") if len(x[k])<=len(y[k])]
            for f in ("native","transplant"):
                if x[f]>=y[f]:
                    failed.append(f)
                if x[f+"_final"]<y[f+"_final"]:
                    failed.append(f+" final")
            label = cell[0] if cell[1]=="supplied" else cell[1]
            if label!="swap":
                checks[label] = not failed
            pairs = [f"{len(x[k]-y[k])} / {len(y[k]-x[k])}" for k in ("support","hits")]
            contrasts.append([policy,label,*pairs,", ".join(failed) or "none"])
        gates[policy] = [name for name,ok in checks.items() if not ok]
    return stats,contrasts,gates


def matched_mining(out):
    """Post hoc trace diagnostic. The independent audit checks table identity at each rank."""
    traces = {}
    with (out/"log.jsonl").open() as stream:
        for r in map(json.loads,stream):
            if r["stage"]=="supplied" and r["policy"] in ("original","swap"):
                key = r["parent"],r["seed"],r["policy"]
                if key in traces:
                    raise ValueError("duplicate trace")
                traces[key] = [[step[:2] for step in x["trace"]] for x in r["base"]["rows"][:16]]
    matches = 0
    for p,_ in FAMILIES:
        for s in SEEDS:
            a,b = traces[p,s,"original"],traces[p,s,"swap"]
            if len(a)!=16 or len(b)!=16:
                raise ValueError("missing mining trace")
            matches += sum(x==y and len(x)==5 and all(step[0] for step in x) for x,y in zip(a,b))
    return matches


def report(out,dest):
    data = json.loads((out/"verified.json").read_text())
    b,c = data["decisions"],data["transfers"]
    if len(b)!=90 or len(c)!=450:
        raise ValueError("full audited panel required")
    results = {p:summarize([r for r in b if r["parent"]==p],[r for r in c if r["parent"]==p])
               for p,_ in FAMILIES}
    write_csv(dest/"e07e-decisions.csv",[dict(r,correct=json.dumps(r["correct"]),
              accepted=json.dumps(r["accepted"])) for r in b])
    write_csv(dest/"e07e-forks.csv",c)
    counts = [sum(not gates[k] for _,_,gates in results.values()) for k in ("priority","swap")]
    lines = ["# E07e · Do more parent calls lead to better transfer?","",
             f"**Priority passed in {counts[0]}/2 families.** The [registration](../docs/e07e-v1.md) requires both. "
             f"The separate swap diagnostic passed in {counts[1]}/2.",
             "", "[Decisions](e07e-decisions.csv) · [Transfer forks](e07e-forks.csv)","",
             "Both families had empty learned checkpoints in E07d. We supplied the parent only during B. "
             "Swap exchanges equal-sized expressions with identical truth tables. Priority puts all six-token calls "
             "to the initial slot ahead of six-token primitives. C keeps the original order and receives only the B addition.",
             "", "The audit reconstructed 90 inductions and 7,200 C assignments. Original-order decisions and C summaries "
             "matched E07d. Empty controls agreed across policies. Five input orders repeat the same development problems.",
             "", "Reuse counts accepted M2 discoveries with M1 calls on at least three distinct support tasks. "
             "Support counts correct early M2 programs over 80 tasks. Hits count semantic M2 discoveries over five orders. "
             "C outcomes give mean capped queries and final exact counts over 80 tasks.",
             "", "Contrasts compare supplied against original supplied and the same policy’s sham and empty arms. "
             "Priority versus swap is descriptive. Gained / lost counts pair tasks for support and orders for hits. "
             "A tie fails strict improvement. Removal costs compare mean queries against transplant."]
    def row(*values):
        lines.append("| "+" | ".join(map(str,values))+" |")
    for p,(stats,contrasts,gates) in results.items():
        lines += ["","## "+p,"",
                  "| Policy | B arm | Reuse | Support | Hits | Native | Final | Transplant | Final |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for cell,x in stats.items():
            row(*cell,len(x["reuse"]),len(x["support"]),len(x["hits"]),f"{x['native']/80:.4f}",
                x["native_final"],f"{x['transplant']/80:.4f}",x["transplant_final"])
        lines += ["","| Supplied | Versus | Support + / − | Hits + / − | Failed comparisons |",
                  "|---|---|---:|---:|---|"]
        for values in contrasts:
            row(*values)
        lines += ["","| Supplied | Successful C uses | Remove M2 | Remove V | Failed links or controls |",
                  "|---|---:|---:|---:|---|"]
        for policy,failed in gates.items():
            x = stats[policy,"supplied"]
            row(policy,x["uses"],f"{x['harm']/80:.4f}",f"{x['sham']/80:.4f}",", ".join(failed) or "none")
    lines += ["","## Post hoc mining trace check","",
              f"Original and swap completed and chose identical ranks at every observation on {matched_mining(out)}/160 "
              "paired supplied mining tasks. The audit verified identical truth tables at each rank. "
              "A correct bound prediction can come from different general expressions. Support also requires "
              "the selected expression to match M2 across all unbound argument triples up to permutation. "
              "Changing which expression represents a prediction can therefore change consolidation.",
              "", "## Logical visits in supplied arms","",
              "B search includes mining, selection and proposal trials. Setup costs including swap table construction "
              "are excluded. These totals cannot establish runtime savings.","",
              "| Parent | Policy | B search | Rewrite checks | Native C |","|---|---|---:|---:|---:|"]
    for p,(stats,_,_) in results.items():
        for policy in POLICIES:
            x = stats[policy,"supplied"]
            row(p,policy,*[f"{x[k]:,}" for k in ("work","checks","c_nodes")])
    (dest/"e07e-v1.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    report(*map(Path,sys.argv[1:]))
