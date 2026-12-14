"""Render E08 from complete, independently replayed panel assignments."""
import itertools
import json
import sys
from pathlib import Path
from statistics import mean

from e08 import ARMS,CHECKPOINTS
from report_e07b import write_csv
from report_e07f import index

SEEDS = range(7600,7605)
STREAM = ("fresh","learned")
RESOURCES = ("responses","nodes","storage")
TASKS = range(1,129)


def interval(values):
    """Exact percentile bootstrap distribution over the five observed orders."""
    if len(values)!=5:
        raise ValueError("five paired orders required")
    samples = sorted(sum(v)/5 for v in itertools.product(values,repeat=5))
    return samples[78],samples[-79]


def crossing(deltas):
    """One-based first and sustained strict advantage. Equality breaks a run."""
    first = next((i for i,v in enumerate(deltas,1) if v<0),None)
    last = max((i for i,v in enumerate(deltas,1) if v>=0),default=0)
    return first,last+1 if last<len(deltas) else None


def accumulate(training,stream):
    ledger = []
    for seed,arm in itertools.product(SEEDS,STREAM):
        nodes = responses = storage = 0
        for t in TASKS:
            r = stream[seed,arm,t]
            block = (t-1)//8+1
            if r["block"]!=block:
                raise ValueError("stream order")
            delta = 0
            if arm=="learned" and t%8==1:
                a = training[seed,arm,block]
                nodes += a["work"]
                responses += a["responses"]
                delta = a["storage"]-storage
                if delta<0:
                    raise ValueError("unexpected eviction")
                storage += delta
            nodes += r["nodes"]
            responses += r["responses"]
            ledger.append(dict(seed=seed,arm=arm,task=t,block=block,responses=responses,
                               nodes=nodes,storage=storage,new_bytes=delta,cost=r["cost"],
                               final=r["final"],limited=r["limited"],adaptation_nodes=r["nodes"]))
    return ledger


def curves(ledger):
    rows = index(ledger,["seed","arm","task"],itertools.product(SEEDS,STREAM,TASKS))
    return {k:{arm:[mean(rows[s,arm,t][k] for s in SEEDS) for t in TASKS]
               for arm in STREAM} for k in RESOURCES}


def plot(series,dest):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 850" role="img">',
           '<title>Mean cumulative resources across five orders</title>',
           '<rect width="960" height="850" fill="#fafbf9"/>',
           '<g font-family="system-ui,sans-serif" fill="#143048" font-size="14">',
           '<text x="38" y="38" font-size="23" font-weight="bold">Cumulative cost across 128 deployments</text>',
           '<text x="38" y="64">Mean over five input orders, including prior training</text>']
    colors = {"fresh":"#b25322","learned":"#006e78"}
    for i,(arm,color) in enumerate(colors.items()):
        x = 686+128*i
        svg.append(f'<path d="M{x} 44h28" stroke="{color}" stroke-width="4"/>')
        svg.append(f'<text x="{x+36}" y="49">{arm.title()}</text>')
    for i,(resource,label) in enumerate(zip(RESOURCES,("External responses","Expanded node visits","Retained payload bytes"))):
        y = 116+235*i
        values = series[resource]
        high = max(1,max(map(max,values.values())))
        svg.append(f'<text x="38" y="{y-14}" font-size="17" font-weight="bold">{label}</text>')
        for j in range(5):
            baseline = y+172-j*43
            svg.append(f'<path d="M140 {baseline}H922" stroke="#cfdcda"/>')
            svg.append(f'<text x="128" y="{baseline+5}" text-anchor="end">{high*j/4:,.0f}</text>')
        for t in (0,16,32,48,64,80,96,112,128):
            x = 140+782*t/128
            svg.append(f'<text x="{x}" y="{y+194}" text-anchor="middle">{t}</text>')
        for arm,color in colors.items():
            pts = " ".join(f"{140+782*t/128:.2f},{y+172-172*v/high:.2f}" for t,v in enumerate([0]+values[arm]))
            svg.append(f'<polyline points="{pts}" stroke="{color}" fill="none" stroke-width="3"/>')
    svg.append('<text x="530" y="826" text-anchor="middle">Deployment task</text></g></svg>')
    (dest/"e08-resources.svg").write_text("\n".join(svg)+"\n")


def aggregate(probes):
    raw = index(probes,["seed","block","arm","task"],itertools.product(SEEDS,CHECKPOINTS,ARMS,range(24)))
    results = []
    for seed,k,arm in itertools.product(SEEDS,CHECKPOINTS,ARMS):
        for group,indices in (("primary",range(16)),("retention",range(16,20)),("reversal",range(20,24))):
            rows = [raw[seed,k,arm,i] for i in indices]
            if any(r["group"]!=group for r in rows):
                raise ValueError("probe group")
            results.append(dict(seed=seed,block=k,arm=arm,group=group,tasks=len(indices),
                                cost=mean(r["cost"] for r in rows),
                                **{key:sum(r[key] for r in rows) for key in
                                   ("final","responses","nodes","limited","calls","used")}))
    return results


def decisions(rows):
    def cell(k,arm="learned",group="primary",field="cost"):
        data = [r[field] for r in rows if r["block"]==k and r["arm"]==arm and r["group"]==group]
        return mean(data) if field=="cost" else sum(data)
    def contrast(start,end):
        return [next(r["cost"] for r in rows if r["seed"]==s and r["block"]==start and
                     r["group"]=="primary" and r["arm"]=="learned")-
                next(r["cost"] for r in rows if r["seed"]==s and r["block"]==end and
                     r["group"]=="primary" and r["arm"]=="learned") for s in SEEDS]
    early,late = contrast(0,4),contrast(4,16)
    checks = {"positive early savings":mean(early)>0,"positive late savings":mean(late)>0,
              "late improvement in four orders":sum(v>0 for v in late)>=4,
              "maintained success":cell(16,field="final")>=cell(4,field="final")>=cell(0,field="final"),
              "retention cost":cell(16,group="retention")<=cell(4,group="retention")+.25,
              "retention success":cell(16,group="retention",field="final")>=cell(4,group="retention",field="final")}
    for name in ARMS:
        if name!="learned":
            checks["ahead of "+name] = cell(16)<cell(16,name)
    return cell,early,late,[key for key,passed in checks.items() if not passed]


def report(out,dest):
    data = json.loads((out/"verified.json").read_text())
    training = index(data["training"],["seed","level","block"],
                     itertools.product(SEEDS,("learned","shuffled","unrelated"),range(1,17)))
    stream = index(data["stream"],["seed","arm","task"],itertools.product(SEEDS,STREAM,TASKS))
    ledger = accumulate(training,stream)
    series = curves(ledger)
    rows = aggregate(data["probes"])
    cell,early,late,failed = decisions(rows)
    write_csv(dest/"e08-checkpoints.csv",rows)
    write_csv(dest/"e08-training.csv",[dict(r,library=json.dumps(r["library"]),accepted=json.dumps(r["accepted"]))
                                       for r in data["training"]])
    write_csv(dest/"e08-stream.csv",ledger)
    plot(series,dest)
    lines = ["# E08 · Sustained transfer and deployment cost","",
             f"**Sustained transfer gate {'failed' if failed else 'passed'}.** Failed criteria — {', '.join(failed) or 'none'}.",
             "", "[Protocol](../docs/e08-v1.md) · [Smoke correction](../docs/e08-v2.md) · [Training](e08-training.csv) · "
             "[Checkpoints](e08-checkpoints.csv) · [Stream](e08-stream.csv)","",
             "The audit reconstructed 240 training blocks, 5,760 checkpoint assignments and 1,280 deployments. "
             "The original smoke stopped on a frequency ranking mismatch. All results below use v2. "
             "Five input orders repeat the same public development families. This pilot tests a symbolic library "
             "with independent acquisition per block and cumulative use at adaptation.",
             "", f"The learned arm acquired the intended function in {sum(r['found'] for r in data['training'] if r['level']=='learned')}/80 "
             f"blocks. At block 16 its final first-output program called a library entry in {cell(16,field='used')}/80 primary "
             "probes. Acquired functions are matched over 512 inputs up to argument permutation.",
             "", "## Common transfer probes","",
             "Mean capped queries to first exact agreement over 80 assigned tasks per checkpoint. Lower is better. "
             "Final success and search visits cover the complete 32-response tapes at block 16.",
             "", "| Arm | 0 | 1 | 2 | 4 | 8 | 16 | Final / 80 | Visits |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def row(*values):
        lines.append("| "+" | ".join(map(str,values))+" |")
    for arm in ARMS:
        row(arm,*[f"{cell(k,arm):.4f}" for k in CHECKPOINTS],cell(16,arm,field="final"),
            f"{cell(16,arm,field='nodes'):,}")
    lines += ["","The shuffled arm regroups training tasks. Unrelated cycles through four other families. "
              "Cache prioritizes prior bound programs and retrieval also prioritizes their wrappers. Frequency "
              "orders cores within size. Fixed supplies 16 predetermined definitions. Training costs differ.",
              "", "### Paired savings by input order","",
              "Intervals are descriptive 95% percentile intervals over all 3,125 resamples of the five orders. "
              "They do not address sampling new task families.","",
              "| Blocks | 7600 | 7601 | 7602 | 7603 | 7604 | Mean | Interval |","|---|---:|---:|---:|---:|---:|---:|---|"]
    for label,values in (("0 → 4",early),("4 → 16",late)):
        lo,hi = interval(values)
        row(label,*[f"{v:.4f}" for v in values],f"{mean(values):.4f}",f"[{lo:.4f}, {hi:.4f}]")
    lines += ["","## Retention and reversal","",
              "Retention tests a second binding of each of the first four families. Reversal switches to four "
              "families outside the curriculum. Each cost is a mean over 20 tasks. A positive reversal penalty means "
              "the learned library required more queries than fresh.","",
              "| Blocks | Mean entries | Primary final / 80 | Retention | Retained / 20 | Reversal | Reversal − fresh |",
              "|---:|---:|---:|---:|---:|---:|---:|"]
    for k in CHECKPOINTS:
        size = mean(len(training[s,"learned",k]["library"]) for s in SEEDS) if k else 0
        reversal = cell(k,group="reversal")
        row(k,f"{size:.1f}",cell(k,field="final"),f"{cell(k,group='retention'):.4f}",
            cell(k,group="retention",field="final"),f"{reversal:.4f}",f"{reversal-cell(k,'fresh','reversal'):+.4f}")
    lines += ["","## Continuous stream","",
              "Mean cumulative resources at deployment 128. Break-even requires strictly less than fresh. "
              "Sustained means remaining below fresh through deployment 128. No future usage is assumed.",
              "", "| Resource | Learned | Fresh | First | Sustained |","|---|---:|---:|---:|---:|"]
    for key in RESOURCES:
        learned,fresh = series[key]["learned"],series[key]["fresh"]
        first,last = crossing([x-y for x,y in zip(learned,fresh)])
        row(key,f"{learned[-1]:,.1f}",f"{fresh[-1]:,.1f}",first or "none",last or "none")
    lines += ["","### Stream components","",
              "Per-order means over 128 deployments. First exact counts queries to the first fully correct "
              "prediction. Adaptation work and observations continue to the cap.","",
              "| Arm | Prior visits | Adaptation visits | Mean first exact | Final / 640 | Cap failures |",
              "|---|---:|---:|---:|---:|---:|"]
    for arm in STREAM:
        subset = [r for r in ledger if r["arm"]==arm]
        visits = sum(r["adaptation_nodes"] for r in subset)/5
        row(arm,f"{series['nodes'][arm][-1]-visits:,.1f}",f"{visits:,.1f}",
            f"{mean(r['cost'] for r in subset):.4f}",sum(r["final"] for r in subset),
            sum(r["limited"] for r in subset))
    lines += ["","![Cumulative deployment resources](e08-resources.svg)","",
              "Each learned block pays for 24 prior tasks, index construction or completion, rewrite checks and "
              "selection replay before eight deployments. Fresh adapts only to deployments. Both continue after "
              "first exact agreement because the private evaluator cannot tell the learner when to stop. "
              "Training is charged once and independent probes are excluded. Retained bytes equal cumulative new "
              "payload bytes because nothing is evicted. Shared grammar, runtime overhead and CPU timing are "
              "outside this ledger. Node visits do not measure wall-clock speed."]
    (dest/"e08-v2.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    report(*map(Path,sys.argv[1:]))
