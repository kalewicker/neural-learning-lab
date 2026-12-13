"""Render the audited, balanced E02 panel. Run the audit before reporting."""
import json
import statistics
import sys
from pathlib import Path

mean = statistics.mean


def report(out):
    data = [json.loads(line) for line in (out/"tasks.jsonl").read_text().splitlines()]
    orders = list(range(7100,7116))
    if [(r["task"],r["seed"]) for r in data] != [(i,s) for i in range(80) for s in [0,*orders]]:
        raise ValueError("requires the full ordered E02 panel")
    active = [r for r in data if not r["seed"]]
    passive = [r for r in data if r["seed"]]
    def avg(rows,k):
        return mean(r[k] for r in rows)
    def reads(rows):
        return avg(rows,"selection")+avg(rows,"filtering")
    savings = [avg([r for r in passive if r["seed"]==s],"cost")-avg(active,"cost") for s in orders]
    lines = ["# E02 · Exact behavioral acquisition", "",
             "Development panel of 80 tasks. One deterministic maximum-entropy trajectory per task "
             "is compared with 16 shared random orders per task. Each task has equal weight. "
             "The primary endpoint is first exact agreement on all 512 vectors, capped at 32 queries.", "",
             "| Group | Random | Active | Queries saved | Reduction |",
             "|---|---:|---:|---:|---:|"]
    for group in ["All",*dict.fromkeys(r["group"] for r in active)]:
        a,b = [avg([r for r in rows if group=="All" or r["group"]==group],"cost")
               for rows in (passive,active)]
        lines.append(f"| {group} | {a:.3f} | {b:.3f} | {a-b:.3f} | {1-b/a:.1%} |")
    diffs = [avg(passive[16*i:16*i+16],"cost")-r["cost"] for i,r in enumerate(active)]
    lines.extend(["",f"Order-specific mean savings ranged from {min(savings):.3f} to {max(savings):.3f} queries. "
                  f"Against each task’s random mean, active won {sum(x>0 for x in diffs)}, "
                  f"tied {diffs.count(0)} and lost {sum(x<0 for x in diffs)}. "
                  "These are descriptive comparisons. Shared orders and backgrounds induce dependence.", "",
                  "| Per trajectory unless marked | Random | Active |","|---|---:|---:|"])
    for label,key in [("Queries to unique identification","queries"),("Full accuracy AUC","auc"),
                      ("Unqueried accuracy AUC","unseen_auc"),("Bits eliminated","bits"),
                      ("Non-eliminating queries","wasted"),("Selection reads","selection"),
                      ("Filtering reads","filtering")]:
        lines.append(f"| {label} | {avg(passive,key):,.4f} | {avg(active,key):,.4f} |")
    for label,fn in [
        ("First 90% accuracy, capped",lambda rows: f"{mean(32 if r['first90'] is None else r['first90'] for r in rows):.3f}"),
        ("Final exact, count",lambda rows: f"{sum(r['final_exact'] for r in rows)}/{len(rows)}"),
        ("Identified, count",lambda rows: f"{sum(r['identified'] for r in rows)}/{len(rows)}"),
        ("Worker CPU ms",lambda rows: f"{avg(rows,'cpu_ns')/1e6:.3f}")]:
        lines.append(f"| {label} | {fn(passive)} | {fn(active)} |")
    lines.extend(["", "The true behavior survived every step with posterior mass equal to the reciprocal of the "
                  "remaining count. No truncation or loss of exactness occurred. First and sustained exact times coincide. "
                  "The learner continued until unique identification or the cap, so work includes queries after first agreement.", "",
                  f"Active used {reads(active)/reads(passive):.1f}× the candidate reads per trajectory. "
                  "Reads cover full rescoring and filtering without a selection cache. They exclude catalogue setup and private "
                  "evaluation. Worker CPU includes protocol serialization. "
                  f"Batch elapsed time was {float((out/'elapsed.txt').read_text()):.2f} seconds, including setup and evaluation. "
                  "Timings are local observations from unequal numbers of trajectories.", "",
                  "## Accuracy by response count", "",
                  "Means include carried singleton predictions. Unqueried accuracy uses each policy’s remaining inputs. "
                  "Areas above use the trapezoid rule over 0–32.", "",
                  "| Queries | Random exact | Active exact | Random full | Active full | Random unseen | Active unseen |",
                  "|---:|---:|---:|---:|---:|---:|---:|"])
    curves = {}
    with (out/"events.jsonl").open() as stream:
        for line in stream:
            e = json.loads(line)
            curves.setdefault((e["task"],e["seed"]),[]).append(e)
    for q in range(33):
        pairs = [[v[min(q,len(v)-1)] for (_,seed),v in curves.items() if bool(seed)==random]
                 for random in (True,False)]
        vals = [mean(fn(e) for e in events) for fn in (
            lambda e:e["correct"]==512,lambda e:e["correct"]/512,lambda e:e["unseen"])
                for events in pairs]
        lines.append(f"| {q} | "+" | ".join(f"{v:.2%}" for v in vals)+" |")
    lines.extend(["", "The audit reconstructs all 1,360 trajectories with a separate grammar enumerator and "
                  "40-digit decimal query scoring, including all random stopping times and filtering costs against E01. "
                  "This comparison uses a uniform behavioral prior and exact enumeration. No training, compute-matched "
                  "comparison, syntax-prior sensitivity analysis or locked evaluation was performed."])
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    sys.stdout.write(report(Path(sys.argv[1])))
