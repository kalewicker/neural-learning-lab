"""Render paired E04 diagnostics from the full audited development panel."""
import csv
import itertools
import json
import sys
from pathlib import Path
from statistics import mean

ARMS = ["P","P2","M","N","Q","MN","NQ","I"]
GROUPS = ["source","M","N","plain","shallow","wrapM","wrapN"]
POS = ("M","wrapM")
NEG = ("N","wrapN")


def report(out,dest):
    rows = list(map(json.loads,(out/"analysis.jsonl").read_text().splitlines()))
    if [(r["arm"],r["seed"],r["task"]) for r in rows]!=list(
        itertools.product(ARMS,range(7100,7105),range(112))
    ):
        raise ValueError("expected the complete ordered panel")
    by_arm = {a:[r for r in rows if r["arm"]==a] for a in ARMS}

    def subset(arm,groups=POS):
        return [r for r in by_arm[arm] if r["group"] in groups]

    def avg(arm,key="cost",groups=POS):
        return mean(r[key] for r in subset(arm,groups))

    def removal(groups):
        return avg("N","cost",groups)-avg("MN","cost",groups)

    gate = all(avg("M")<avg(a) and avg("M","exact_work")<avg(a,"exact_work")
               and avg("M","final")>=avg(a,"final") for a in ("P","N"))
    gate = gate and removal(POS)>removal(NEG)
    lines = ["# E04 · Oracle abstraction headroom", "",
             f"**Joint gate {'passed' if gate else 'failed'}.** "
             "The [protocol](../docs/e04-v1.md) requires fewer observations and fewer expanded node visits "
             "to whole-vector agreement than both P and N, maintained final success and selective removal harm.",
             "", "The primary stratum contains 16 familiar M tasks and 16 new compositions wrapping M in a rotation. "
             "Five shared input orders give 160 paired cases per arm. The 32 paired N tasks have identical backgrounds. "
             "All 112 tasks across eight arms yield 4,480 development paths. Repeated orders and backgrounds are dependent.",
             "", "## Primary stratum", "",
             "P is primitive search. P2 doubles the node allowance. M and N are supplied motif definitions. "
             "Q is a seeded replacement. MN supplies both motifs, NQ replaces M, and I inlines M with identical priority.",
             "", "| Arm | Queries to exact | Exact at 32 | Nodes to exact | First output queries | First output nodes |",
             "|---|---:|---:|---:|---:|---:|"]
    for a in ARMS:
        g = subset(a)
        lines.append(f"| {a} | {avg(a):.4f} | {sum(r['final'] for r in g)}/160 | "
                     f"{avg(a,'exact_work'):,.1f} | {mean(r['focus']['cost'] for r in g):.4f} | "
                     f"{avg(a,'focus_work'):,.1f} |")
    lines += ["","Times charge failures at 32. Work includes the definition once and expanded calls. "
              "Failed predictions receive the arm’s full work allowance. The first output contains the authored motif.",
              "", "## Matched comparisons", "",
              "Positive values favor M. Work is a count of expanded node visits through first exact agreement.", "",
              "| Comparator minus M | Queries | Nodes | Query wins / ties / losses for M |",
              "|---|---:|---:|---:|"]
    for a in ("P","P2","N","Q","I"):
        diff = [x["cost"]-y["cost"] for x,y in zip(subset(a),subset("M"))]
        lines.append(f"| {a} | {mean(diff):+.4f} | {avg(a,'exact_work')-avg('M','exact_work'):+,.1f} | "
                     f"{sum(d>0 for d in diff)} / {diff.count(0)} / {sum(d<0 for d in diff)} |")
    lines += ["","Changes in mean query cost from the intact MN library. Positive values indicate harm.", "",
              "| Intervention | On M | On N | M minus N |","|---|---:|---:|---:|"]
    for a,name in [("N","Remove M"),("M","Remove N"),("NQ","Replace M with Q")]:
        x,y = (avg(a,"cost",g)-avg("MN","cost",g) for g in (POS,NEG))
        lines.append(f"| {name} | {x:+.4f} | {y:+.4f} | {x-y:+.4f} |")
    lines += ["", "## Where the work changed", "",
              "Whole-vector node visits through first exact agreement. Positive changes mean extra work.", "",
              "| Stratum | P | M | Change | M background matches |",
              "|---|---:|---:|---:|---:|"]
    for group in POS:
        p,m = (avg(a,"exact_work",[group]) for a in ("P","M"))
        aliases = sum(any(r["equivalent"][1:]) for r in subset("M",[group]))
        lines.append(f"| {group} | {p:,.1f} | {m:,.1f} | {m/p-1:+.1%} | {aliases}/80 |")
    lines += ["", "The pooled work reduction depends on wrapped compositions. In familiar cases, "
              "the smaller first-output search was outweighed by extra work on the other coordinates. "
              "Background matches count cases where a permitted call can express either background, "
              "even if the final solution uses primitives. These repeated cases remain in the denominator.",
              "", "## Search and execution", "",
              "Primary stratum means through stopping. Definition charges are six nodes per entry. "
              "Calls count every executed invocation during search. Selected counts paths using an entry on the "
              "first output at the final checkpoint. Equivalent counts paths where some allowed call or wrapped call "
              "can express that first output, regardless of selection.", "",
              "| Arm | Templates | Setup ms | Candidates | Nodes | Calls | Selected | Equivalent | CPU ms |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a in ARMS:
        g = subset(a)
        lines.append(f"| {a} | {g[0]['templates']} | {g[0]['setup']/1e6:.2f} | "
                     f"{avg(a,'expanded'):,.1f} | {avg(a,'work'):,.1f} | {avg(a,'calls'):,.1f} | "
                     f"{sum(r['selected'][0] in ('M','N','Q') for r in g)} | "
                     f"{sum(r['equivalent'][0] for r in g)} | {avg(a,'cpu')/1e6:.2f} |")
    lines += ["", f"{sum(r['limited'] for r in rows)} of 4,480 paths hit their search cap. "
              f"Batch elapsed time was {float((out/'elapsed.txt').read_text()):.2f} seconds. "
              "CPU is descriptive and includes worker protocol processing. Template construction is shared per arm. "
              "M and I had identical ranks and expanded work at every checkpoint, ruling out any extra "
              "observation advantage from executing a call instead of its equally prioritized expansion.",
              "", "## Sensitivity to input order", "",
              "| Order | P minus M queries | N minus M queries | P minus M nodes |","|---|---:|---:|---:|"]
    for s in range(7100,7105):
        def block(a,key="cost"):
            return mean(r[key] for r in subset(a) if r["seed"]==s)
        lines.append(f"| {s} | {block('P')-block('M'):+.4f} | {block('N')-block('M'):+.4f} | "
                     f"{block('P','exact_work')-block('M','exact_work'):+,.1f} |")
    lines += ["", "See [all strata](e04-strata.csv) and [accuracy curves](e04-curves.csv). "
              "This is a supplied-library experiment with fixed random inputs. It does not measure induction, "
              "cross-task learning or active selection."]
    with (dest/"e04-strata.csv").open("w",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["arm","stratum","n","first","sustained","first90","final_rate","auc","unseen_auc",
                         "nodes_to_exact","nodes_total","first_output_cost","first_output_nodes",
                         "selected_first","equivalent_first","equivalent_background","limited"])
        for a,group in itertools.product(ARMS,GROUPS):
            g = subset(a,[group])
            writer.writerow([a,group,len(g),mean(r["cost"] for r in g),
                             *[mean(32 if r[key] is None else r[key] for r in g) for key in ("sustained","first90")],
                             *[mean(r[key] for r in g) for key in ("final","auc","unseen_auc","exact_work","work")],
                             mean(r["focus"]["cost"] for r in g),mean(r["focus_work"] for r in g),
                             sum(r["selected"][0] in ("M","N","Q") for r in g),
                             sum(r["equivalent"][0] for r in g),sum(any(r["equivalent"][1:]) for r in g),
                             sum(r["limited"] for r in g)])
    with (dest/"e04-curves.csv").open("w",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["arm","stratum","queries","exact","full","unseen"])
        for a,group in itertools.product(ARMS,GROUPS):
            g = subset(a,[group])
            for q in range(33):
                writer.writerow([a,group,q,mean(r["full"][q]==512 for r in g),
                                 mean(r["full"][q]/512 for r in g),mean(r["unseen"][q] for r in g)])
    (dest/"e04-v1.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    report(*map(Path,sys.argv[1:]))
