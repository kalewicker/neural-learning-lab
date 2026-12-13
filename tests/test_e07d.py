import itertools
import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from e07d import arms,recipients
from report_e07d import ARMS,FORKS,SEEDS,summarize
sys.path.pop(0)


class SuppliedParentTests(unittest.TestCase):
    def test_missing_parent_and_restoration(self):
        p,u = "srx???","s?s?r?"
        self.assertEqual(dict(arms([],p,u,7300)),
                         dict(learned=[],supplied=[p],sham=[u],empty=[]))
        for lib in recipients([],["n"+p],p,u).values():
            self.assertNotIn(p,lib)

    def test_supply_preserves_distinct_syntax(self):
        a = ["x?x?r?"]
        conditions = dict(arms(a,"xr?x??","a?rs??",7301))
        self.assertEqual(conditions["learned"],a)
        self.assertEqual(conditions["supplied"],["xr?x??"])

    def setUp(self):
        self.b = [dict(seed=s,name=n,found=n=="supplied",available=False,
                       correct=[0,1,2] if n=="supplied" else [1],parents=3)
                  for s,n in itertools.product(SEEDS,("A",*ARMS))]
        self.c = [dict(seed=s,name=n,fork=f,queries=60 if n=="supplied" and f!="remove" else 80,
                       final=16,used=int(n=="supplied"))
                  for s,n,f in itertools.product(SEEDS,ARMS,FORKS)]

    def test_both_comparators_and_final_required(self):
        self.assertTrue(summarize(self.b,self.c)["passed"])
        for x in self.c:
            if x["name"]=="sham" and x["fork"]=="native":
                x["queries"] = 60
        self.assertFalse(summarize(self.b,self.c)["passed"])
        self.setUp()
        next(x for x in self.c if x["name"]=="supplied" and x["fork"]=="transplant")["final"] -= 1
        self.assertFalse(summarize(self.b,self.c)["passed"])

    def test_use_and_selective_removal(self):
        for x in self.c:
            if x["name"]=="supplied" and x["fork"]=="sham":
                x["queries"] = 80
        self.assertFalse(summarize(self.b,self.c)["passed"])
        self.setUp()
        next(x for x in self.b if x["name"]=="supplied")["parents"] = 2
        self.assertFalse(summarize(self.b,self.c)["passed"])

    def test_pairs_and_missing_rows(self):
        self.assertEqual(summarize(self.b,self.c)["contrasts"]["learned"]["gained"],10)
        with self.assertRaises(ValueError):
            summarize(self.b,self.c[:-1]+self.c[:1])
