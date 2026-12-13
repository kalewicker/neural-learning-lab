"""Render paired E07b decisions and C interventions from the audited panel."""
import csv
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

from report_e07 import NAMES,FORKS

RULES = ("actual","primitive","utility")
COHORTS = (("Primary",range(7200,7210),4),("Replay",range(7100,7105),4),
           ("Sensitivity",range(7100,7105),32))


def write_csv(path,rows):
    with path.open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def report(out,dest):
    decisions = json.loads((out/"induction.json").read_text())
    expected = {(s,k,r,n) for _,seeds,k in COHORTS for s,r,n in itertools.product(seeds,RULES,NAMES)}
    def key(x):
        return x["seed"],x["budget"],x["rule"],x["name"]
    if len(decisions)!=300 or set(map(key,decisions))!=expected:
        raise ValueError("incomplete B panel")
    tasks = defaultdict(list)
    with (out/"analysis.jsonl").open() as stream:
        for x in map(json.loads,stream):
            tasks[key(x),x["fork"]].append(x)
    if set(tasks)!=set(itertools.product(expected,FORKS)):
        raise ValueError("incomplete C panel")
    transfers = []
    for (block,fork),rows in sorted(tasks.items()):
        if sorted(x["task"] for x in rows)!=list(range(16)):
            raise ValueError("invalid C tasks")
        s,k,r,n = block
        transfers.append(dict(seed=s,budget=k,rule=r,name=n,fork=fork,
            queries=mean(x["cost"] for x in rows),final=sum(x["final"] for x in rows),
            used=sum(x["used_m2"] and x["final"] for x in rows),
            nodes=sum(x["nodes"] for x in rows),calls=sum(sum(x["calls"]) for x in rows)))
    write_csv(dest/"e07b-forks.csv",transfers)
    write_csv(dest/"e07b-decisions.csv",[{k:json.dumps(v) if isinstance(v,list) else v
                                         for k,v in row.items()} for row in decisions])
    lines = ["# E07b · Changing how the learner stores M2","",
             "The [registration](../docs/e07b-v1.md) fixes the primary comparison within access. "
             "Actual scores compression against the provisional solution. Primitive expands it before scoring. "
             "Utility tests every supported candidate on eight selection tasks. All policies see identical mining evidence.",
             "", "The independent table audit checked 300 decisions and 24,000 C assignments. "
             "The actual policy reproduced the original E07 traces and decisions on both historical budgets, "
             "excluding timing. Each order reuses the same problems. The same five checkpoints recur across orders.",
             "", "[Decisions and charged B work](e07b-decisions.csv) · [C outcomes by order](e07b-forks.csv)"]
    for title,seeds,budget in COHORTS:
        lines += ["",f"## {title} · {len(seeds)} orders with {budget} mining observations per task","",
                  "M2 counts include every order. C columns show mean capped queries with access and deprivation respectively. "
                  "Final counts use the same order, out of "+str(len(seeds)*16)+" tasks per recipient.",
                  "", "| Policy | Access | Deprived | Intact | Absent | Diverse | Native | Final | Transplant | Final |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        def select(rows):
            return [x for x in rows if x["seed"] in seeds and x["budget"]==budget]
        b,c = select(decisions),select(transfers)
        def outcomes(r,n,f):
            return [x for x in c if (x["rule"],x["name"],x["fork"])==(r,n,f)]
        def queries(r,n,f):
            return mean(x["queries"] for x in outcomes(r,n,f))
        def final(r,n,f):
            return sum(x["final"] for x in outcomes(r,n,f))
        def hits(r,n):
            return sum(x["m2"] for x in b if x["rule"]==r and x["name"]==n)
        def better(r,n,ref,control):
            return hits(r,n)>hits(ref,control) and transfer(r,n,ref,control)
        def transfer(r,n,ref,control):
            return all(queries(r,n,f)<queries(ref,control,f) and final(r,n,f)>=final(ref,control,f)
                       for f in ("native","transplant"))
        a,d,t = "access","deprived","transplant"
        costs,gates = [],[]
        for r in RULES:
            cells = [r]+[str(hits(r,n)) for n in NAMES]
            for f in ("native",t):
                cells.extend([" / ".join(f"{queries(r,n,f):.4f}" for n in (a,d)),
                              " / ".join(str(final(r,n,f)) for n in (a,d))])
            lines.append("| "+" | ".join(cells)+" |")
            access = [x for x in b if x["rule"]==r and x["name"]==a]
            costs.append("| "+r+" | "+str(sum(len(x["tested"]) for x in access))+" | "+
                         " | ".join(f"{sum(x[k] for x in access):,}" for k in
                                    ("mining","selection","trial","verification"))+" |")
            harm = queries(r,a,"remove")-queries(r,a,t)
            sham = queries(r,a,"sham")-queries(r,a,t)
            rescue = queries(r,d,t)-queries(r,d,"rescue")
            links = {"parent use":hits(r,a)>0 and all(x["parents"]>=3 for x in access if x["m2"]),
                     "more discoveries":hits(r,a)>hits(r,d),
                     "negative controls":hits(r,"absent")==hits(r,"diverse")==0,
                     "transfer":transfer(r,a,r,d),
                     "M2 use":any(x["used"] for x in outcomes(r,a,t)),
                     "specific removal":harm>max(0,sham),
                     "rescue":rescue>0 and queries(r,d,"rescue")<=queries(r,a,t)}
            failed = ", ".join(k for k,v in links.items() if not v)
            gates.append(f"| {r} | {harm:.4f} | {sham:.4f} | {rescue:.4f} | {failed or 'none'} |")
        if title=="Primary":
            for r in ("utility","primitive"):
                result = "passed" if better(r,a,"actual",a) else "failed"
                lines += ["",f"**{r.capitalize()} versus actual within access {result}.** "
                          "This comparison requires more discoveries and fewer queries in both recipients with maintained final success."]
            for r in RULES:
                def orders(name):
                    return {x["seed"] for x in b if x["name"]==name and x["rule"]==r and x["m2"]}
                access_orders = orders(a)
                controls = orders("absent")
                def show(group):
                    return ", ".join(map(str,sorted(group))) or "none"
                lines += ["",f"With {r} scoring, access alone succeeded on {show(access_orders-controls)} "
                          f"and the empty library alone on {show(controls-access_orders)} "
                          f"when comparing these two conditions. Both succeeded on {show(access_orders & controls)}."]
            lines += ["","### Matched access orders","",
                      "Support counts distinct mining tasks for the most frequent M2 body. "
                      "Each policy cell gives M2 acceptance and native / transplanted mean queries.",
                      "", "| Order | Support | Actual | Primitive | Utility |","|---|---:|---|---|---|"]
            for seed in seeds:
                matches = {x["rule"]:x for x in b if x["seed"]==seed and x["name"]==a}
                cells = [str(seed),str(matches["actual"]["support"])]
                for r in RULES:
                    q = [next(x["queries"] for x in outcomes(r,a,f) if x["seed"]==seed)
                         for f in ("native",t)]
                    cells.append(f"{'yes' if matches[r]['m2'] else 'no'} · {q[0]:.4f} / {q[1]:.4f}")
                lines.append("| "+" | ".join(cells)+" |")
        lines += ["","Total access work in expanded nodes, including rejected trials. Setup and mining overhead are excluded.",
                  "", "| Policy | Trials | Mining search | Base selection | Trial search | Rewrite checks |",
                  "|---|---:|---:|---:|---:|---:|",*costs,"",
                  "Removal costs and rescue savings are mean queries relative to transplant. The last column lists failed E07 criteria.",
                  "", "| Policy | Remove M2 | Remove V | Rescue deprived | Failed links |",
                  "|---|---:|---:|---:|---|",*gates]
    (dest/"e07b-v1.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    report(*map(Path,sys.argv[1:]))
