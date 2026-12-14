import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from e08_worker import promote
from e08 import streams,ARMS,CHECKPOINTS
from report_e08 import SEEDS,STREAM,TASKS,accumulate,crossing,curves,decisions,interval
sys.path.pop(0)


class ControlTests(unittest.TestCase):
    def setUp(self):
        def entry(p,b):
            return len(p),len(p),0,None,(p,b)
        self.entries = [entry("x?sr??",1),entry("srs???",1),entry("rx?sr??",1),
                        entry("rsrs???",2),entry("rsrs???",1)]

    def test_frequency_carries_across_context_and_binding(self):
        order = promote(self.entries,[1],"frequency")
        self.assertEqual(order,[self.entries[i] for i in (1,0,3,4,2)])
        self.assertEqual(promote(self.entries,[0,1],"frequency"),self.entries)

    def test_retrieval_requires_binding(self):
        self.assertEqual(promote(self.entries,[1],"retrieval"),
                         [self.entries[i] for i in (1,4,0,2,3)])
        self.assertEqual(promote(self.entries,[1],"cache"),
                         [self.entries[i] for i in (1,0,2,3,4)])

    def test_shuffle_keeps_both_splits(self):
        data = [list(range(24*i,24*i+24)) for i in range(24)]
        batches = streams(data,7600)
        for start,end in [(0,16),(16,24)]:
            def flatten(name):
                return [t for block in batches[name] for t in block[start:end]]
            self.assertCountEqual(flatten("learned"),flatten("shuffled"))
            self.assertNotEqual(flatten("learned"),flatten("shuffled"))
            self.assertFalse(set(flatten("learned"))&set(flatten("unrelated")))


class LedgerTests(unittest.TestCase):
    def test_first_and_sustained_crossings(self):
        self.assertEqual(crossing([0,-1,2,-1,-2]),(2,4))
        self.assertEqual(crossing([-2,-1,0]),(1,None))
        self.assertEqual(crossing([0,1,0]),(None,None))
        self.assertEqual(crossing([-1,-3]),(1,1))

    def test_prior_cost_paid_once(self):
        training = {(s,"learned",k):dict(work=800,responses=768,storage=k*20)
                    for s in SEEDS for k in range(1,17)}
        stream = {(s,n,i):dict(block=(i-1)//8+1,nodes=20,responses=32,cost=5,limited=False,final=True)
                  for s in SEEDS for n in STREAM for i in TASKS}
        ledger = accumulate(training,stream)
        data = curves(ledger)
        self.assertEqual(data["nodes"]["learned"][:2],[820,840])
        self.assertEqual(data["nodes"]["learned"][8],1780)
        self.assertEqual(data["nodes"]["fresh"][-1],2560)
        self.assertEqual(data["responses"]["learned"][-1],16384)
        self.assertEqual(data["storage"]["learned"][-1],320)
        self.assertEqual(sum(x["new_bytes"] for x in ledger),320*5)
        with self.assertRaises(ValueError):
            curves(ledger[1:]+[ledger[-1]])

    def test_paired_thresholds_and_control_ties(self):
        rows = [dict(seed=s,arm=n,block=k,group=g,final=4,
                     cost=6 if n!="learned" else 6-k/16)
                for s in SEEDS for k in CHECKPOINTS for n in ARMS for g in ("primary","retention")]
        _,early,late,failed = decisions(rows)
        self.assertFalse(failed)
        self.assertEqual(interval(early),(.25,.25))
        self.assertEqual(interval(late),(.75,.75))
        for r in rows:
            if r["group"]=="retention" and r["arm"]=="learned" and r["block"]==16:
                r["cost"] = 6
            if r["group"]=="primary" and r["arm"]=="frequency" and r["block"]==16:
                r["cost"] = 5
        self.assertEqual(decisions(rows)[-1],["ahead of frequency"])
        for r in rows:
            if r["group"]=="retention" and r["arm"]=="learned" and r["block"]==16:
                r["cost"] = 6.01
        self.assertIn("retention cost",decisions(rows)[-1])
