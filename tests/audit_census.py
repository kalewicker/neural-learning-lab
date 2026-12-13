"""Independent ordered-pair enumeration and partition refinement, no package imports."""
import hashlib
import itertools
import json
import random
import sys
from collections import defaultdict
from pathlib import Path


def expand(base):
    result = set(base)
    for a in base:
        result.add(bytes((v*2)%8+v//4 for v in a))
        for b in base:
            for f in (int.__add__,int.__sub__,int.__xor__):
                result.add(bytes(f(x,y)%8 for x,y in zip(a,b)))
    return result


def audit(path):
    domain = list(itertools.product(range(8), repeat=3))
    leaves = {bytes(a) for a in zip(*domain)} | {bytes([j])*512 for j in range(8)}
    shallow = expand(leaves)
    full = expand(shallow)
    assert len(shallow) == 86
    order = list(range(512))
    random.Random(7002).shuffle(order)
    assert json.loads((path/"manifest.json").read_text())["order"] == order[:32]
    records = list(map(json.loads,(path/"behaviors.jsonl").read_text().splitlines()))
    assert len(records) == len(full)
    rows = dict(zip(sorted(full),records))
    for t,r in rows.items():
        assert r["sha256"] == hashlib.sha256(t).hexdigest()
        assert r["shallow"] is (t in shallow)
        assert set(map(int,r["sizes"])) == {0,1,2,3,4,5,8,10,16,32}
    groups = [full]
    first = {}
    for q in range(33):
        for group in groups:
            for t in group:
                if len(group)==1:
                    first.setdefault(t,q)
                if str(q) in rows[t]["sizes"]:
                    assert rows[t]["sizes"][str(q)] == len(group)
        if q < 32:
            refined = []
            for group in groups:
                parts = defaultdict(list)
                for t in group:
                    parts[t[order[q]]].append(t)
                refined.extend(parts.values())
            groups = refined
    assert all(first.get(t) == rows[t]["first"] for t in full)
    print(f"Verified {len(full)} distinct behaviors and all ambiguity profiles.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("audit requires assertions enabled")
    audit(Path(sys.argv[1]))
