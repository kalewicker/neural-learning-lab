"""E07h paired decisions and expanded visits including conditional index construction."""
import itertools
import json
import sys
from pathlib import Path

from e07h import ARMS,FAMILIES,LEVELS
from report_e07 import FORKS
from report_e07b import write_csv
from report_e07f import index

INDEX = 90*144*512*6
POSITIVE = LEVELS[:-1]


def paired_rows(data):
    fields = ["parent","seed","level"]
    keys = ([p for p,_ in FAMILIES],range(7500,7505),LEVELS)
    a = index(data["acquisitions"],fields,itertools.product(*keys))
    b = index(data["decisions"],fields+["name"],itertools.product(*keys,ARMS))
    c = index(data["transfers"],fields+["name","fork"],itertools.product(*keys,ARMS,FORKS))
    rows = []
    for key,x in a.items():
        for n in ARMS:
            y = b[*key,n]
            native = c[*key,n,"native"]
            transplant = c[*key,n,"transplant"]
            m1 = x[n+"_found"]
            m2 = y["found"]
            rows.append(dict(parent=x["parent"],seed=x["seed"],level=x["level"],method=n,
                branch=x["branch"] if n=="selective" else n,leader=x["leader"],runner=x["runner"],
                inspections=x["inspections"] if n=="selective" else 0,accepted=bool(x[n]),m1=m1,m2=m2,
                linked=m1 and m2 and y["parents"]>=3,parents=y["parents"],
                acquisition=x["mining"]+x["selection"]+x[n+"_trial"]+x[n+"_checks"],
                discovery=y["mining"]+y["selection"]+y["trial"]+y["checks"],transfer=native["nodes"],
                native=native["queries"],transplant=transplant["queries"],
                native_final=native["final"],transplant_final=transplant["final"]))
    return rows


def summarize(rows):
    totals = {k:sum(r[k] for r in rows) for k in ("acquisition","discovery","transfer","inspections",
              "accepted","native","transplant","native_final","transplant_final")}
    for k in ("m1","m2","linked"):
        totals[k] = {(r["parent"],r["seed"],r["level"]) for r in rows if r[k]}
    uses = sum(r["branch"]=="multiple" for r in rows)
    base = totals["acquisition"]+totals["discovery"]+totals["transfer"]
    return dict(totals,uses=uses,indexed=totals["acquisition"]+INDEX*bool(uses),
                total=base+INDEX*bool(uses),cold=base+INDEX*uses)


def evaluate(rows):
    panel = {n:summarize([r for r in rows if r["method"]==n]) for n in ARMS}
    by = {(l,n):summarize([r for r in rows if r["method"]==n and r["level"]==l])
          for l,n in itertools.product(LEVELS,ARMS)}
    x,y = panel["selective"],panel["multiple"]
    checks = {"skip at least 25":100-x["uses"]>=25,"lower A work":x["indexed"]<y["indexed"],
              "lower total work":x["total"]<y["total"],
              "zero-level acceptances":by["zero","selective"]["accepted"]<=by["zero","multiple"]["accepted"],
              "more linked discoveries than single":sum(len(by[l,"selective"]["linked"])-
                    len(by[l,"single"]["linked"]) for l in POSITIVE)>0}
    for l in POSITIVE:
        a,b = by[l,"selective"],by[l,"multiple"]
        for k in ("m1","m2","linked"):
            checks[f"{l} retains all {k.upper() if k!='linked' else k} discoveries"] = b[k]<=a[k]
        for f in ("native","transplant"):
            checks[f"{l} {f} transfer"] = a[f]<=b[f] and a[f+"_final"]>=b[f+"_final"]
    return panel,by,[k for k,v in checks.items() if not v]


def report(out,dest):
    data = json.loads((out/"verified.json").read_text())
    rows = paired_rows(data)
    panel,by,failed = evaluate(rows)
    write_csv(dest/"e07h-blocks.csv",rows)
    for label,key in (("acquisition","acquisitions"),("decisions","decisions"),("forks","transfers")):
        write_csv(dest/f"e07h-{label}.csv",[{k:json.dumps(v) if isinstance(v,list) else v
                                            for k,v in row.items()} for row in data[key]])
    lines = ["# E07h · Selective consolidation","",
             f"**Registered comparison {'failed' if failed else 'passed'}.** Failed checks — {', '.join(failed) or 'none'}.",
             "", "[Protocol](../docs/e07h-v1.md) · [Paired blocks](e07h-blocks.csv) · [A](e07h-acquisition.csv) · "
             "[B](e07h-decisions.csv) · [C](e07h-forks.csv)","",
             "The five E07g families use five new orders. Nested masks retain 24, 12, 6 or 0 parent examples. "
             "The selector counts how many mining tasks chose each syntax. It skips the alternative search when "
             "the leader has at most two tasks or at least eight and more than twice the runner-up. "
             "The independent audit verified 300 A decisions, 300 B decisions and 24,000 assigned C paths. "
             "Every selective search matched its chosen reference branch.",
             "", "## Work over 100 blocks","",
             "A includes one index build on first use (39,813,120 expanded visits). Total adds B and native C. "
             "Cold total instead rebuilds the index for every multiple block. Selector inspections count coordinates "
             "separately. Node visits exclude sorting, table lookup overhead and setup. They do not measure elapsed time.",
             "", "| Method | Multiple uses | Inspections | A with index | B | Native C | Total | Cold total |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    def row(*values):
        lines.append("| "+" | ".join(map(str,values))+" |")
    for n,x in panel.items():
        row(n,*[f"{x[k]:,}" for k in ("uses","inspections","indexed","discovery","transfer","total","cold")])
    lines += ["","## Outcomes by recurrence","",
              "Each row spans 25 blocks. Linked discoveries require correct M1, semantic M2 and at least three "
              "supporting tasks using M1. Native and transplant are mean capped queries across 400 tasks each. "
              "Final counts follow that same order. Work excludes the shared index here.",
              "", "| Level | Method | Multiple uses | Accepted | M1 | M2 | Linked | Native | Transplant | Final | Visits |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for (l,n),x in by.items():
        row(l,n,x["uses"],x["accepted"],*[len(x[k]) for k in ("m1","m2","linked")],
            f"{x['native']/400:.4f}",f"{x['transplant']/400:.4f}",
            f"{x['native_final']} / {x['transplant_final']}",f"{x['acquisition']+x['discovery']+x['transfer']:,}")
    lines += ["","## Paired gains / losses for selective","",
              "Matched by family, order and level. No gains offset a loss against multiple in the positive levels.",
              "", "| Level | Reference | M1 | M2 | Linked |","|---|---|---:|---:|---:|"]
    for l,n in itertools.product(LEVELS,("single","multiple")):
        a,b = by[l,"selective"],by[l,n]
        row(l,n,*[f"{len(a[k]-b[k])} / {len(b[k]-a[k])}" for k in ("m1","m2","linked")])
    lines += ["","## Post hoc check of low agreement","",
              "Among blocks where the leading count was at most two, the selector always used single. "
              "The table compares identical pairs of counts across recurrence levels. "
              "Lost links count blocks where multiple linked M1 to M2 and selective did not.",
              "", "| Leader | Runner-up | Level | Blocks | Lost links |","|---:|---:|---|---:|---:|"]
    signals = sorted({(r["leader"],r["runner"]) for r in rows if r["leader"]<=2})
    for leader,runner in signals:
        for l in LEVELS:
            keys = {(r["parent"],r["seed"],l) for r in rows if r["level"]==l and
                    r["leader"]==leader and r["runner"]==runner}
            if keys:
                losses = by[l,"multiple"]["linked"]-by[l,"selective"]["linked"]
                row(leader,runner,l,len(keys),len(keys & losses))
    (dest/"e07h-v1.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    report(*map(Path,sys.argv[1:]))
