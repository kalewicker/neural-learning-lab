import itertools
import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from e07e_worker import ordered
from report_e07e import CELLS,FORKS,SEEDS,summarize
sys.path.pop(0)


class TieTests(unittest.TestCase):
    def test_priority_moves_only_initial_six_token_calls(self):
        lib = ["srx???","s?rx??"]
        def ranks(policy):
            return [(length,slot,meta) for length,_,slot,_,meta in ordered(lib,policy)]
        baseline = ranks("original")
        priority = ranks("priority")
        self.assertEqual([r[0] for r in priority],[r[0] for r in baseline])
        self.assertEqual([r for r in priority if r[:2]!=(6,1)],
                         [r for r in baseline if r[:2]!=(6,1)])
        slots = [s for size,s,_ in priority if size==6]
        self.assertEqual(slots,sorted(slots,key=lambda s:s!=1))
        self.assertEqual(slots.count(1),144)
        self.assertEqual(slots.count(2),144)

    def setUp(self):
        self.b,self.c = [],[]
        for seed,(policy,name) in itertools.product(SEEDS,CELLS):
            win = policy!="original" and name=="supplied"
            self.b.append(dict(seed=seed,policy=policy,name=name,found=win,parents=3 if win else 0,
                               correct=[0,1,2] if win else [],mining=1,selection=1,trial=0,checks=0))
            for f in FORKS:
                self.c.append(dict(seed=seed,policy=policy,name=name,fork=f,final=16,nodes=1,
                                   used=int(win),queries=50 if win and f!="remove" else 70))

    def test_swap_comparison_does_not_gate_priority(self):
        _,_,gates = summarize(self.b,self.c)
        self.assertEqual(gates,{"priority":[],"swap":[]})

    def test_usage_alone_is_insufficient(self):
        for x in self.b:
            if x["policy"]=="original" and x["name"]=="supplied":
                x["found"] = True
        _,_,gates = summarize(self.b,self.c)
        self.assertEqual(gates["priority"],["original"])

    def test_controls_and_removal(self):
        for x in self.c:
            if x["policy"]=="priority" and x["name"]=="supplied":
                if x["fork"]=="transplant":
                    x["final"] = 15
                if x["fork"]=="sham":
                    x["queries"] = 70
        _,_,gates = summarize(self.b,self.c)
        self.assertEqual(set(gates["priority"]),{"original","empty","sham","removal"})
        with self.assertRaises(ValueError):
            summarize(self.b,self.c[:-1]+self.c[:1])
