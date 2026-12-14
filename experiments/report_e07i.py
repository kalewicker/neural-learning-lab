"""Quantify exact-index work using the audited E07i block ledger."""
import itertools
import json
import sys
from pathlib import Path

from e07h import FAMILIES,LEVELS
from report_e07 import FORKS
from report_e07b import write_csv
from report_e07f import index

FULL = 12960*512*6
KEYS = 12960*8*6
SUFFIX = 504*6


def paired_rows(data):
    fields = ["parent","seed","level"]
    keys = ([p for p,_ in FAMILIES],range(7500,7505),LEVELS)
    a = index(data["acquisitions"],fields,itertools.product(*keys))
    b = index(data["decisions"],fields,itertools.product(*keys))
    c = index(data["transfers"],fields+["fork"],itertools.product(*keys,FORKS))
    rows = []
    for key,x in a.items():
        y = b[key]
        native = c[*key,"native"]
        transplant = c[*key,"transplant"]
        rows.append(dict(x,accepted=json.dumps(x["accepted"]),
            acquisition=x["base"]+x["trial"]+x["checks"],
            discovery=y["mining"]+y["selection"]+y["trial"]+y["checks"],
            transfer=native["nodes"],m2=y["found"],linked=x["found"] and y["found"] and y["parents"]>=3,
            native=native["queries"],transplant=transplant["queries"],
            native_final=native["final"],transplant_final=transplant["final"]))
    return rows


def costs(rows,cold=False):
    builds = len(rows) if cold else 1
    ranks = sum(r["touched" if cold else "fills"] for r in rows)
    a = sum(r["acquisition"] for r in rows)
    total = a+sum(r["discovery"]+r["transfer"] for r in rows)
    full,screened = builds*FULL,builds*KEYS+ranks*SUFFIX
    return {"index":(full,screened),"A":(a+full,a+screened),"A+B+native C":(total+full,total+screened)}


def passed(work):
    full,screened = work["index"]
    return 2*screened<=full and all(y<x for x,y in work.values())


def report(out,dest):
    data = json.loads((out/"verified.json").read_text())
    rows = paired_rows(data)
    write_csv(dest/"e07i-blocks.csv",rows)
    cached,cold = costs(rows),costs(rows,True)
    def total(k):
        return sum(r[k] for r in rows)
    lines = ["# E07i · Exact matching with an eight-input screen","",
             f"**Registered comparison {'passed' if passed(cached) else 'failed'}.** "
             "The primary comparison builds each index once across 100 blocks. "
             "The secondary comparison rebuilds from scratch for every block.",
             "", "[Protocol](../docs/e07i-v1.md) · [Block ledger](e07i-blocks.csv) · [E07h baseline](e07h-v1.md)","",
             "Each six-node program has a key consisting of its outputs on eight fixed inputs. "
             "An unequal key proves the tables differ. A key match triggers a comparison on the other 504 inputs. "
             "The worker caches those outputs per candidate rank and votes for a syntax only after exact equality.",
             "", "The independent audit reconstructed full tables and matched all 100 acquisition traces, "
             "vote lists, proposals and decisions to E07h’s multiple method. All 100 B decisions and "
             "8,000 assigned C paths across five forks reproduced the prior summaries.",
             "", "## Expanded node visits","",
             "| Cache | Scope | Full index | Screened | Saved | Reduction |","|---|---|---:|---:|---:|---:|"]
    def row(*values):
        lines.append("| "+" | ".join(map(str,values))+" |")
    for regime,work in (("Panel",cached),("Per block",cold)):
        for scope,(x,y) in work.items():
            row(regime,scope,f"{x:,}",f"{y:,}",f"{x-y:,}",f"{1-y/x:.2%}")
    lines += ["",f"The shared screen spent {KEYS:,} visits on keys and {total('fills')*SUFFIX:,} on "
              f"completing {total('fills'):,} of 12,960 ranks. Rebuilding would complete "
              f"{total('touched'):,} ranks across blocks. Both methods spent {total('checks'):,} visits "
              "evaluating selected programs and checking rewrites. Visits exclude hashing, sorting, byte comparisons "
              "and other setup. They do not measure runtime or memory savings.",
              "", "## Candidate screening","",
              f"Across {total('queries'):,} lookups, {total('survivors'):,} candidate occurrences matched the key. "
              f"Full checks rejected {total('collisions'):,} false matches. After keeping the earliest binding "
              f"per syntax and coordinate, {total('votes'):,} votes remained. Counts include repeated lookups.",
              "", "## Outcomes shared by both methods","",
              "Each level repeats five input orders on five E07g families. Linked discoveries used a learned "
              "M1 on at least three M2 support tasks. Query means and final exact counts span 400 C tasks per level.",
              "", "| Recurrence | M1 | M2 | Linked | Native | Transplant | Native / transplant final |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for level in LEVELS:
        def subtotal(k):
            return sum(r[k] for r in rows if r["level"]==level)
        row(level,subtotal("found"),subtotal("m2"),subtotal("linked"),
            f"{subtotal('native')/400:.4f}",f"{subtotal('transplant')/400:.4f}",
            f"{subtotal('native_final')} / {subtotal('transplant_final')}")
    lines += ["","The screen changes when an existing table is evaluated. It does not change the grammar, "
              "the ranking or the evidence. This replay tests implementation equivalence on development data."]
    (dest/"e07i-v1.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    report(*map(Path,sys.argv[1:]))
