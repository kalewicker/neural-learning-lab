"""Post hoc read-only decomposition of the E07 token gate. No new learner runs."""
import csv
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

from audit_vectors import enumerate_costs
from audit_e07 import grammar, sig, cost, T


def diagnose(out,dest):
    shallow,_ = enumerate_costs(list(itertools.product(range(8),repeat=3)))
    audited = {(r["seed"],r["name"]):r for r in json.loads((out/"induction.json").read_text())
               if r["budget"]==4}
    rows = []
    for line in (out/"b.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["budget"]!=4 or r["name"] not in ("access","deprived"):
            continue
        _,info = grammar(shallow,r["lib"])
        groups = defaultdict(list)
        for i,case in enumerate(r["base"]["rows"][:16]):
            ok,ids,_,_ = case["trace"][-1]
            if ok:
                for j,k in enumerate(ids):
                    n,_,slot,p,b = info[k]
                    if p and sig(p)==sig(T):
                        groups[p].append((i,j,n-4))
        assert len(groups)<=1
        p,support = next(iter(groups.items()),("",[]))
        gain = sum(v for i,j,v in support)-cost(T)-1
        accepted = audited[r["seed"],r["name"]]["m2"]
        assert all(j==0 for i,j,v in support)
        assert accepted==(gain>0 and len(support)>=3)
        rows.append([r["seed"],r["name"],p,len(support),sum(v for i,j,v in support),gain,int(accepted)])
    assert len(rows)==10
    with dest.open("w",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["seed","condition","pattern","support","gross_tokens","net_if_stored","accepted_m2"])
        writer.writerows(sorted(rows))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    diagnose(*map(Path,sys.argv[1:]))
