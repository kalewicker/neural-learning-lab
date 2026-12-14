"""Probe search sees only public ranks, library definitions and observation tapes."""
import json
import sys
from collections import Counter

from e07_worker import solve
from e07e_worker import batch,ordered


def promote(entries,ranks,mode):
    memories = [entries[k][4] for k in ranks if entries[k][4]]
    counts = Counter(p[-6:] for p,_ in memories)
    if mode=="frequency":
        return sorted(entries,key=lambda r:(r[0],-counts[r[4][0][-6:]] if r[4] else 0))
    if mode not in ("cache","retrieval"):
        raise ValueError(mode)
    contexts = ("",) if mode=="cache" else ("","r","n","rn","nr")
    promoted = {(w+p,b) for p,b in memories for w in contexts}
    return sorted(entries,key=lambda r:0 if not r[4] else 1 if r[4] in promoted else 2)


def evaluate(mode,lib,ranks,tapes):
    if mode=="library":
        return batch(lib,tapes,"original")[0]
    entries = promote(ordered([],"original"),ranks,mode)
    return dict(rows=[solve(entries,[],1000000,t) for t in tapes])


if __name__=="__main__":
    for line in sys.stdin:
        print(json.dumps(evaluate(**json.loads(line))),flush=True)
