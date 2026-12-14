"""Apply the frozen E07f contrasts separately at each recurrence level."""
import json
import sys
from pathlib import Path

from e07g import ARMS,FAMILIES,LEVELS
from report_e07b import write_csv
from report_e07f import summarize

SEEDS = range(7400,7405)


def acquisition_counts(rows,method):
    proposals = [r for r in rows if r[method+"_proposal"]]
    accepted = [r for r in rows if r[method]]
    return [len(proposals),len(accepted),sum(r[method+"_found"] for r in rows),
            len({r["parent"] for r in accepted})]


def gates(results,alarms):
    return dict(chain=sum(not r[-1] for r in results)>=4,
                acquisition=sum(r[0]["multiple"]>=4 for r in results)>=4,
                specificity=alarms<=2)


def report(out,dest):
    data = json.loads((out/"verified.json").read_text())
    blocks = [data[k] for k in ("acquisitions","decisions","transfers")]
    if list(map(len,blocks))!=[75,375,1875]:
        raise ValueError("full audited panel required")
    results = {}
    for level in LEVELS:
        results[level] = {p:summarize(*[[r for r in rows if r["parent"]==p and r["level"]==level]
                                         for rows in blocks],seeds=SEEDS) for p,_ in FAMILIES}
    for label,rows in zip(("acquisition","decisions","forks"),blocks):
        write_csv(dest/f"e07g-{label}.csv",[{k:json.dumps(v) if isinstance(v,list) else v
                                             for k,v in row.items()} for row in rows])
    a,b,c = blocks
    alarms = acquisition_counts([r for r in a if r["level"]=="zero"],"multiple")[1]
    lines = ["# E07g · Generalization across levels of recurrence","",
             "[Registration](../docs/e07g-v1.md) · [Acquisition](e07g-acquisition.csv) · "
             "[Discovery](e07g-decisions.csv) · [Transfer forks](e07g-forks.csv)","",
             "Five new parent functions share the same grammar, negation and rotation. Each family repeats five "
             "input orders. Full, half and zero use 24, 12 and 0 parent examples across mining and selection. "
             "Only A changes. All downstream assignments count even when A stores nothing or the wrong entry.",
             "", "The independent audit reconstructed 150 A decisions, 375 B decisions and 30,000 assigned C paths.",
             "", "## Registered decisions",""]
    def row(*values):
        lines.append("| "+" | ".join(map(str,values))+" |")
    def status(ok):
        return "pass" if ok else "fail"
    for level in ("full","half"):
        group = list(results[level].values())
        gate = gates(group,alarms)
        lines.append(f"- {level.capitalize()} recurrence — {status(gate['chain'])} on the complete comparison "
                     f"({sum(not r[-1] for r in group)}/5 families). Acquisition alone — {status(gate['acquisition'])} "
                     f"({sum(r[0]['multiple']>=4 for r in group)}/5 families).")
    lines += [f"- Zero recurrence — {status(gate['specificity'])} on specificity ({alarms}/25 acceptances, maximum two).",
              "", "Full recurrence is primary. Half is a separate robustness check. Each needs four families. "
              "Acquisition alone requires correct M1 in at least four orders per qualifying family. The complete "
              "comparison uses the [E07f criteria](../docs/e07f-v1.md), including strict improvement over single.",
              "", "## What A stored","",
              "Each row spans 25 blocks. At zero the generators are distinct and cannot produce an intended-parent "
              "example at the chosen bindings. Incidental common explanations can still exist. "
              "The last column is mean native C queries minus the matched empty control, including all 400 tasks.",
              "", "| Recurrence | Method | Nominated | Accepted | Correct M1 | Families with acceptance | Extra queries |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for level in LEVELS:
        for method in ("single","multiple"):
            counts = acquisition_counts([r for r in a if r["level"]==level],method)
            delta = sum(r[1][method]["native"]-r[1]["empty"]["native"] for r in results[level].values())
            row(level,method,*counts,f"{delta/400:+.4f}")
    lines += ["","## Family comparisons","",
              "M1 and M2 counts give single / multiple out of five. Linked counts multiple-method M2 discoveries "
              "that used the acquired parent on at least three supporting tasks. C costs show single / multiple mean "
              "capped queries over 80 tasks. Failed controls indicate at least one missed comparison. Zero has a separate specificity test.",
              "", "| Level | Parent | M1 | M2 | Linked | Native | Transplant | Failed links or controls |",
              "|---|---|---:|---:|---:|---:|---:|---|"]
    for level,group in results.items():
        for p,(counts,stats,linked,_,failed) in group.items():
            x,y = stats["single"],stats["multiple"]
            row(level,p,f"{counts['single']} / {counts['multiple']}",f"{len(x['hits'])} / {len(y['hits'])}",linked,
                *[f"{x[k]/80:.4f} / {y[k]/80:.4f}" for k in ("native","transplant")],
                (", ".join(failed) or "none") if level!="zero" else "—")
    lines += ["","## Post hoc check of the ties","",
              "Counts of orders where the two acquisition methods stored the identical nonempty program. "
              "Identical ordered libraries share downstream execution by design.",
              "", "| Parent | Full / 5 | Half / 5 |","|---|---:|---:|"]
    for p,_ in FAMILIES:
        row(p,*[sum(bool(r["single"]) and r["single"]==r["multiple"] for r in a
                    if r["parent"]==p and r["level"]==level) for level in ("full","half")])
    lines += ["","## Paired controls","",
              "Multiple versus each comparator. Gains and losses use the same task for early support and the same "
              "order for M2 hits. Strict improvement excludes ties. Final exact counts must hold or improve. "
              "Supplied is descriptive. The last two columns are costs of removing M2 and V from the multiple transplant.",
              "", "| Level | Parent | Versus | Support + / − | Hits + / − | Failed comparisons | Remove M2 | Remove V |",
              "|---|---|---|---:|---:|---|---:|---:|"]
    for level in ("full","half"):
        for p,(_,stats,_,contrasts,_) in results[level].items():
            x = stats["multiple"]
            for name,values in contrasts.items():
                row(level,p,name,*values,f"{x['harm']/80:.4f}",f"{x['sham']/80:.4f}")
    lines += ["","## Logical work and transfer","",
              "Expanded visits per 25 blocks. A and B include selection trials and rewrite checks. The multiple index "
              "adds 39,813,120 visits once across the panel. Setup and lookup overhead are excluded. Native and "
              "transplanted queries are means across 400 tasks per row. Final counts are native / transplanted.",
              "", "| Level | Arm | A excluding index | B | Native C visits | Native | Transplant | Final |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for level in LEVELS:
        for n in ARMS:
            cost = sum(x["mining"]+x["selection"]+x[n+"_trial"]+x[n+"_checks"]
                       for x in a if x["level"]==level) if n in ("single","multiple") else None
            work = sum(x["mining"]+x["selection"]+x["trial"]+x["checks"]
                       for x in b if x["level"]==level and x["name"]==n)
            native = sum(x["nodes"] for x in c if x["level"]==level and x["name"]==n and x["fork"]=="native")
            def total(k):
                return sum(r[1][n][k] for r in results[level].values())
            row(level,n,f"{cost:,}" if cost is not None else "—",f"{work:,}",f"{native:,}",
                f"{total('native')/400:.4f}",f"{total('transplant')/400:.4f}",
                f"{total('native_final')} / {total('transplant_final')}")
    (dest/"e07g-v1.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    report(*map(Path,sys.argv[1:]))
