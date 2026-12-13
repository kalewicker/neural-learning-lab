"""Render the two predeclared E07 budgets separately from complete audited files."""
import csv
import itertools
import json
import sys
from pathlib import Path
from statistics import mean

NAMES = ("access","deprived","intact","absent","diverse")
FORKS = ("native","transplant","remove","sham","rescue")
SEEDS = range(7100,7105)


def avg(rows,key):
    return mean(r[key] for r in rows)


def report(out,dest):
    training = json.loads((out/"induction.json").read_text())
    rows = list(map(json.loads,(out/"analysis.jsonl").read_text().splitlines()))
    bkeys = set(itertools.product(SEEDS,(4,32),NAMES))
    assert len(training)==50 and {(r["seed"],r["budget"],r["name"]) for r in training}==bkeys
    assert len(rows)==4000 and {(r["seed"],r["budget"],r["name"],r["fork"],r["task"]) for r in rows}==set(
        itertools.product(SEEDS,(4,32),NAMES,FORKS,range(16)))
    physical = sum(len(json.loads(line)["rows"]) for line in (out/"c.jsonl").open())
    lines = ["# E07 · Can one discovery enable another?", "",
             "The [protocol](../docs/e07-v1.md) separates early discovery (four B responses per mining task) "
             "from a full-evidence sensitivity check (32). C uses 16 tasks with new bindings and an additional "
             "rotation. Each cell spans five input orders on the same problems. These are dependent comparisons.",
             "", "M1 is the E05 learned expression. M2 negates its output modulo eight. Semantic tests compare "
             "all 512 argument triples up to argument permutations. Removing an entry still permits the same behavior "
             "to be composed from primitives. Only the library persists, so native and sham removal coincide.",
             "", f"The audit reconstructed 50 B clones, {physical} physical C trajectories and 4,000 assigned C paths. "
             "Identical ordered libraries share deterministic execution within each seed. "
             "All assignments contribute even when induction failed. No guide, replay memory or locked tasks."]
    for budget in (4,32):
        def b(name):
            return [r for r in training if r["budget"]==budget and r["name"]==name]
        def c(name,fork):
            return [r for r in rows if r["budget"]==budget and r["name"]==name and r["fork"]==fork]
        def cost(name,fork):
            return avg(c(name,fork),"cost")
        def hits(name):
            return sum(r["m2"] for r in b(name))
        ac,dp = "access","deprived"
        def advantage(f):
            return cost(dp,f)-cost(ac,f)
        removal = cost(ac,"remove")-cost(ac,"transplant")
        sham = cost(ac,"sham")-cost(ac,"transplant")
        rescue = cost(dp,"transplant")-cost(dp,"rescue")
        links = {
            "M1 calls on ≥3 B support tasks per access discovery":hits(ac)>0 and all(
                r["parents"]>=3 for r in b(ac) if r["m2"]),
            "More M2 discoveries with access":hits(ac)>hits(dp),
            "No M2 discoveries in absent or diverse controls":hits("absent")==hits("diverse")==0,
            "C advantage with maintained success in both recipients":all(
                advantage(f)>0 and avg(c(ac,f),"final")>=avg(c(dp,f),"final") for f in ("native","transplant")),
            "Selected M2 in final C solutions":any(r["used_m2"] and r["final"] for r in c(ac,"transplant")),
            "Positive M2 removal harm exceeding sham":removal>max(0,sham),
            "Positive rescue reaching access parity":rescue>0 and cost(dp,"rescue")<=cost(ac,"transplant")}
        label = "Primary" if budget==4 else "Sensitivity"
        lines += ["",f"## {label} · {budget} B observations", "",
                  f"**Joint criteria {'met' if all(links.values()) else 'not met'}.** "
                  f"Discovery counts with and without M1 were {hits(ac)}/5 versus {hits(dp)}/5. "
                  f"Mean C savings with access were {advantage('native'):+.4f} queries natively and "
                  f"{advantage('transplant'):+.4f} after transplant.", ""]
        lines.extend(f"- {'Pass' if yes else 'Fail'} — {k}" for k,yes in links.items())
        lines += ["","### B acquisition and discovery","",
                  "Means over 16 mining tasks per block. A proposal must compress support and survive "
                  "the separate eight-task search-cost check. M1 selections refer to the final first-output program "
                  "even when it is wrong. Access retains M1, deprivation retains the unrelated U, intact keeps both. "
                  "Absent uses E05 D and diverse uses M1 on varied B expressions.", "",
                  "| Condition | First exact | Final /80 | M1 selections | Proposals /5 | Accepted /5 | M2 /5 |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for name in NAMES:
            runs = b(name)
            g = [x for r in runs for x in r["rows"][:16]]
            used = sum(x["selected"][0]==1 for r in runs if r["name"] in ("access","intact","diverse") and
                       r["lib"] and r["lib"][0]=="xr?a??" for x in r["rows"][:16])
            lines.append(f"| {name} | {avg(g,'cost'):.4f} | {sum(x['final'] for x in g)} | {used} | "
                         f"{sum(bool(r['proposal']) for r in runs)} | {sum(bool(r['accepted']) for r in runs)} | {hits(name)} |")
        lines += ["","Expanded node visits per B block. Mining and validation are the original searches. "
                  "Trial is internal replay, and rewrite verification is charged separately. CPU includes solver "
                  "and mining time but excludes template setup.", "",
                  "| Condition | Mining | Validation | Trial | Verification | CPU ms |",
                  "|---|---:|---:|---:|---:|---:|"]
        for name in NAMES:
            runs = b(name)
            mining = mean(sum(x["nodes"] for x in r["rows"][:16]) for r in runs)
            selection = mean(sum(x["nodes"] for x in r["rows"][16:]) for r in runs)
            cpu = mean(r["mining"]+r["trial_cpu"]+sum(x["cpu"] for x in r["rows"]) for r in runs)
            lines.append(f"| {name} | {mining:,.0f} | {selection:,.0f} | {avg(runs,'trial'):,.0f} | "
                         f"{avg(runs,'verification'):,.0f} | {cpu/1e6:.1f} |")
        lines += ["","### C transfer and interventions","",
                  "Means to first exact prediction over 80 cases per cell. M1 is restored throughout. "
                  "Transplant adds matched V. Remove deletes M2 from transplant. Sham deletes V. "
                  "Rescue replaces M2 with the oracle, preserving other entries.", "",
                  "| B condition | Native | Transplant | Remove | Sham | Rescue | Final transplant /80 | M2 used /80 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for name in NAMES:
            g = c(name,"transplant")
            lines.append(f"| {name} | "+" | ".join(f"{cost(name,f):.4f}" for f in FORKS)+
                         f" | {sum(x['final'] for x in g)} | {sum(x['used_m2'] for x in g)} |")
        lines += ["", f"Access removal harm was {removal:+.4f} queries versus {sham:+.4f} for sham. "
                  f"Oracle rescue saved {rescue:+.4f} queries on the deprived branch."]
    lines += ["","## Post hoc diagnosis of the primary result","",
              "The [support ledger](e07-compression.csv) was reconstructed after the gate failed. "
              "With M1, a provisional M2 program cost six encoded tokens. Without M1 it cost eight. "
              "Calling a new entry costs four tokens in either case. Storing the flattened M2 definition "
              "and its dictionary token costs nine. The learner therefore required at least five M2 "
              "occurrences with M1 (2 × 5 > 9) and three without it (4 × 3 > 9).",
              "", "Across the five four-response orders, M2-equivalent provisional support was 2, 3, 4, 0, 4 "
              "with M1 and 2, 3, 3, 0, 2 without it. These are counts of inferred expressions, not private "
              "correctness labels. The access arm never qualified for M2 validation. The two qualifying "
              "deprived proposals both survived validation. The compression rule accounts for the observed "
              "eligibility difference. A different discovery rule has not been tested.",
              "", "With 32 responses, both arms accepted equivalent definitions with permuted arguments. "
              "Enumeration order can differ even for equivalent parameterizations. The oracle replaces an "
              "already functional definition in that sensitivity check, so rescue has little room to improve."]
    lines += ["","## Accounting and scope","",
              f"Elapsed worker batch time was {float((out/'elapsed.txt').read_text()):.1f} s. "
              f"Search caps stopped {sum(r['limited'] for r in rows)} assigned C paths. "
              "First exact times are capped. Observation streams continue to their assigned horizon. "
              "This is a finite, authored composition family and does not establish sustained accumulation or amortization.",
              "", "See [B proposals and provenance](e07-induction.csv), [C metrics](e07-forks.csv) and "
              "[prediction curves](e07-curves.csv)."]
    with (dest/"e07-induction.csv").open("w",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(["budget","seed","condition","library","proposal","support","parent_tasks","gain","accepted","m2","trial_nodes","verification_nodes"])
        for r in training:
            p = r["proposal"] or {}
            w.writerow([r["budget"],r["seed"],r["name"],json.dumps(r["lib"]),p.get("body"),json.dumps(p.get("support")),
                        r["parents"],p.get("gain"),json.dumps(r["accepted"]),int(r["m2"]),r["trial"],r["verification"]])
    with (dest/"e07-forks.csv").open("w",newline="") as f,(dest/"e07-curves.csv").open("w",newline="") as z:
        w = csv.writer(f,lineterminator="\n")
        curves = csv.writer(z,lineterminator="\n")
        keys = ["cost","first90","sustained","final","auc","unseen_auc","exact_work","nodes","cpu","used_m2","limited"]
        w.writerow(["budget","seed","condition","fork",*keys,"calls"])
        curves.writerow(["budget","condition","fork","q","exact","full","unseen"])
        for budget,name,fork in itertools.product((4,32),NAMES,FORKS):
            group = [r for r in rows if (r["budget"],r["name"],r["fork"])==(budget,name,fork)]
            for seed in SEEDS:
                g = [r for r in group if r["seed"]==seed]
                w.writerow([budget,seed,name,fork,*[mean(32 if r[k] is None else r[k] for r in g) for k in keys],
                            mean(sum(r["calls"]) for r in g)])
            for q in range(33):
                curves.writerow([budget,name,fork,q,mean(r["full"][q]==512 for r in group),
                                 mean(r["full"][q]/512 for r in group),mean(r["unseen"][q] for r in group)])
    (dest/"e07-v1.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    report(*map(Path,sys.argv[1:]))
