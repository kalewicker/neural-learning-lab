"""Post hoc rank check using the independent grammar. No training or policy changes."""
import csv
import json
import sys
from pathlib import Path

from audit_e07 import BIND,CORES,dataset,grammar,sig


def diagnose(panel,out,dest):
    shallow,_,_ = dataset(panel,json.loads((out/"manifest.json").read_text()))
    decisions = json.loads((out/"verified.json").read_text())["decisions"]
    rows = []
    for p in dict.fromkeys(x["parent"] for x in decisions):
        aliases = {q for q in CORES if sig(q)==sig("n"+p)}
        data,info = grammar(shallow,[p])
        primitives = {}
        calls = []
        for i,(size,_,slot,body,_) in enumerate(info):
            if not slot and body in aliases:
                primitives.setdefault(data[i].tobytes(),i)
            if slot and body=="n"+p:
                assert size==6
                calls.append(i)
        assert len(calls)==len(BIND)==144
        earlier = sum(primitives.get(data[i].tobytes(),i)<i for i in calls)
        found = [x for x in decisions if x["parent"]==p and x["name"]=="supplied" and x["found"]]
        rows.append(dict(parent=p,primitive_aliases=" ".join(sorted(aliases)),bindings=len(calls),
                         earlier_alias=earlier,discoveries=len(found),
                         stored_alias=sum(x["accepted"][0] in aliases for x in found),
                         parent_support_tasks=sum(x["parents"] for x in found)))
    if len(rows)!=5 or len(decisions)!=125:
        raise ValueError("full panel required")
    with dest.open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    diagnose(*map(Path,sys.argv[1:]))
