"""Aggregate audited E05 fork assignments without dropping failed inductions."""
import csv
import itertools
import json
import sys
from pathlib import Path
from statistics import mean

SEEDS = range(7100,7105)
GROUPS = {"M":range(16,32),"N":range(32,48),"wrapM":range(80,96),"wrapN":range(96,112)}
POS = ("M","wrapM")
NEG = ("N","wrapN")
ARMS = ("L","P","P2","M","N","Q","LQ","ZQ","Z")
M = ["xor",["rotl1",["?"]],["add",["?"],["?"]]]


def report(out,dest):
    rows = list(map(json.loads,(out/"analysis.jsonl").read_text().splitlines()))
    training = json.loads((out/"induction.json").read_text())
    ids = list(itertools.chain(*GROUPS.values()))
    keys = {(r["seed"],r["source"],r["arm"],r["task"]) for r in rows}
    if len(rows)!=8640 or keys!=set(itertools.product(SEEDS,"MND",ARMS,ids)):
        raise ValueError("incomplete fork assignments")
    if [(r["seed"],r["source"]) for r in training]!=list(itertools.product(SEEDS,"MND")):
        raise ValueError("incomplete induction panel")
    groups = {(s,a):[r for r in rows if (r["source"],r["arm"])==(s,a)] for s in "MND" for a in ARMS}
    def subset(s,a,g=POS):
        return [r for r in groups[s,a] if any(r["task"] in GROUPS[k] for k in g)]
    def avg(s,a,key="cost",g=POS):
        return mean(r[key] for r in subset(s,a,g))
    def harm(g):
        return avg("M","Q",g=g)-avg("M","LQ",g=g)
    positive = all(avg("M","L",k)<avg("M","P",k) for k in ("cost","exact_work"))
    positive &= avg("M","L","final")>=avg("M","P","final") and harm(POS)>harm(NEG)
    positive &= all(avg("M","L")<avg(s,a) for s,a in (("N","L"),("D","L"),("M","Q")))
    found = {r["seed"] for r in training if r["source"]=="M" and r["accepted"]==[M]}
    positive &= all(any(r["seed"] in found and r["final"] and r["selected"][0]==1
                        for r in subset("M","L",[g])) for g in POS)
    physical = sum(len(r["rows"]) for r in map(json.loads,(out/"evaluation.jsonl").read_text().splitlines()))
    lines = ["# E05 · Discovery from experience", "",
             f"**Development gate {'passed' if positive else 'failed'}.** "
             "The [protocol](../docs/e05-v1.md) tests selective transfer of a library mined from inferred programs. "
             "A fixed three-argument, six-node shape budget is supplied. Operators, arrangement and support are inferred. "
             "Five input orders repeat the same task families. They are not five independent curricula.", "",
             f"15 induction runs, {physical:,} distinct physical evaluation paths and 8,640 linked fork assignments. "
             "Every fork is charged its logical costs. Direct comparisons use 160 cases per family, including wrapped outputs. "
             "The same matched development targets appeared in E04. No locked evaluation.", "",
             "## Induction and internal selection", "",
             "Per-run means. Base includes all 24 training searches. Trial replays eight internal tasks on cached responses. "
             "Verification counts expanded visits for both sides of each supporting rewrite. Mining CPU includes verification.",
             "", "| Source | Proposed | Accepted | Base nodes | Trial nodes | Verification | Mining ms | Setup ms | Search ms |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for s in "MND":
        b = [r for r in training if r["source"]==s]
        vals = [mean(r[k] for r in b) for k in ("base","trial")]
        vals.append(mean((r["proposal"] or {}).get("verification",0) for r in b))
        vals.extend(mean(r[k] for r in b)/1e6 for k in ("mining_cpu","setup_cpu","search_cpu"))
        lines.append(f"| {s} | {sum(bool(r['proposal']) for r in b)}/5 | {sum(bool(r['accepted']) for r in b)}/5 | "
                     +" | ".join(f"{x:,.1f}" for x in vals)+" |")
    lines += ["", "See [proposal provenance](e05-proposals.csv) for each order, including rejected entries. "
              "M and N repeat different families. D varies the first coordinate. Selection uses observed search costs only.",
              "", "## Transfer to M", "", "L is the accepted library, empty on rejection. P removes it and P2 doubles primitive capacity. "
              "M and N as fork labels denote supplied definitions. Q and Z are seeded replacements. "
              "LQ adds an unrelated entry, ZQ replaces the learned entry. Times charge failures at 32. "
              "First-output use counts final selection of the first library entry.", "",
              "| Training | Fork | Queries | Nodes to exact | Exact /160 | First output queries | First slot used |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for s,a in [("M",a) for a in ARMS]+[("N","L"),("D","L")]:
        g = subset(s,a)
        lines.append(f"| {s} | {a} | {avg(s,a):.4f} | {avg(s,a,'exact_work'):,.1f} | "
                     f"{sum(r['final'] for r in g)} | {mean(r['focus']['cost'] for r in g):.4f} | "
                     f"{sum(r['selected'][0]==1 for r in g)} |")
    lines += ["", "Changes from LQ after M training. Positive values mean more observations were needed.", "",
              "| Intervention | M tasks | N tasks | Difference |","|---|---:|---:|---:|"]
    for label,a in (("Remove learned","Q"),("Remove unrelated","L"),("Replace learned","ZQ")):
        x,y = [avg("M",a,g=g)-avg("M","LQ",g=g) for g in (POS,NEG)]
        lines.append(f"| {label} | {x:+.4f} | {y:+.4f} | {x-y:+.4f} |")
    lines += ["", "## Cost recovery", "",
              "Mean expanded node visits per order across the indicated battery. Gross savings compare primitive and learned "
              "search through the full 32-response streams. Incremental savings subtract verification and trial replay. "
              "From-scratch savings also subtract the 24 primitive training searches. Positive values favor learning. "
              "This is a node ledger only. It excludes setup and mining overhead outside verification, and does not price observations. "
              "Prior experience costs 768 responses per run. Evaluation consumes the same fixed tapes in each fork.", "",
              "| M-trained deployment | Gross savings | Incremental savings | From-scratch savings |",
              "|---|---:|---:|---:|"]
    prior = [r for r in training if r["source"]=="M"]
    overhead = mean(r["trial"]+(r["proposal"] or {}).get("verification",0) for r in prior)
    base = mean(r["base"] for r in prior)
    for label,g in [("32 M",POS),("32 N",NEG),("64 mixed",POS+NEG)]:
        gross = (avg("M","P","work",g)-avg("M","L","work",g))*16*len(g)
        lines.append(f"| {label} | {gross:+,.1f} | {gross-overhead:+,.1f} | {gross-overhead-base:+,.1f} |")
    lines += ["","## Paired order contrasts", "",
              "Primitive minus learned after M training. Positive values favor learning.", "",
              "| Seed | M queries | M nodes to exact | N queries | N nodes to exact |","|---|---:|---:|---:|---:|"]
    for seed in SEEDS:
        def difference(g,k):
            return sum(sign*mean(r[k] for r in subset("M",a,g) if r["seed"]==seed)
                       for a,sign in (("P",1),("L",-1)))
        lines.append(f"| {seed} | "+" | ".join(f"{difference(g,k):+,.4f}" for g in (POS,NEG)
                     for k in ("cost","exact_work"))+" |")
    lines += ["",f"Search limits affected {sum(r['limited'] for r in rows)} fork assignments. "
              f"Physical run elapsed time was {float((out/'elapsed.txt').read_text()):.1f} seconds. "
              "See [all strata](e05-strata.csv) and [curves](e05-curves.csv). "
              "The same frozen definition yields the same deterministic fork as an identical supplied definition. "
              "This is a single discovery stage. Sustained improvement and discovery of further abstractions remain untested."]
    with (dest/"e05-proposals.csv").open("w",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(["source","seed","body","sha256","task_coordinate_pairs","net_tokens","accepted",
                    "base_exact_of_24","selection_base_nodes","trial_nodes","verification_nodes"])
        for r in training:
            p = r["proposal"] or {}
            w.writerow([r["source"],r["seed"],json.dumps(p.get("body")),p.get("digest"),json.dumps(p.get("support")),
                        p.get("gain"),int(bool(r["accepted"])),r["exact"],r["selection"],r["trial"],p.get("verification",0)])
    with (dest/"e05-strata.csv").open("w",newline="") as f,(dest/"e05-curves.csv").open("w",newline="") as c:
        w = csv.writer(f,lineterminator="\n")
        curve = csv.writer(c,lineterminator="\n")
        curve.writerow(["source","fork","stratum","q","exact","full","unseen"])
        keys = ["cost","sustained","first90","final","auc","unseen_auc","work","exact_work","cpu"]
        w.writerow(["source","fork","stratum","n",*keys,"lost","focus_cost","first_slot_selected","mean_calls"])
        for (s,a),g in itertools.product(groups,GROUPS):
            b = subset(s,a,[g])
            w.writerow([s,a,g,len(b),*[mean(32 if r[k] is None else r[k] for r in b) for k in keys],
                        sum(any(x==512 and y<512 for x,y in zip(r["full"],r["full"][1:])) for r in b),
                        mean(r["focus"]["cost"] for r in b),sum(r["selected"][0]==1 for r in b),
                        mean(sum(r["calls"]) for r in b)])
            for q in range(33):
                curve.writerow([s,a,g,q,mean(r["full"][q]==512 for r in b),mean(r["full"][q]/512 for r in b),
                                mean(r["unseen"][q] for r in b)])
    (dest/"e05-v1.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    report(*map(Path,sys.argv[1:]))
