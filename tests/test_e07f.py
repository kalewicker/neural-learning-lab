import itertools
import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from e07f_worker import nominate
from report_e07f import ARMS,FORKS,SEEDS,summarize
sys.path.pop(0)


class AcquisitionTests(unittest.TestCase):
    def test_nomination_floor_and_ties(self):
        self.assertIsNone(nominate({"a":[[0],[1],[2]],"b":[[0],[0],[1],[1]]}))
        votes = [[0],[1],[2],[2]]
        self.assertEqual(nominate({"b":votes,"a":votes}),"a")
        self.assertEqual(nominate({"b":votes+[[3]],"a":votes}),"b")

    def setUp(self):
        self.a = [dict(seed=s,single_found=False,multiple_found=True) for s in SEEDS]
        self.b,self.c = [],[]
        for s,n in itertools.product(SEEDS,ARMS):
            good = n in ("multiple","supplied")
            self.b.append(dict(seed=s,name=n,found=good,correct=[0,1,2] if good else [],parents=3))
            for f in FORKS:
                self.c.append(dict(seed=s,name=n,fork=f,final=16,used=int(good),
                                   queries=50 if good and f!="remove" else 80))

    def test_supplied_tie_allowed_but_wrong_parent_blocks(self):
        self.assertEqual(summarize(self.a,self.b,self.c)[-1],[])
        self.a[0]["multiple_found"] = False
        self.assertEqual(summarize(self.a,self.b,self.c)[-1],["provenance"])

    def test_single_acquisition_tie_and_missing_assignment(self):
        for x in self.a:
            x["single_found"] = True
        self.assertEqual(summarize(self.a,self.b,self.c)[-1],["acquisition"])
        with self.assertRaises(ValueError):
            summarize(self.a,self.b,self.c[:-1]+self.c[:1])

    def test_sham_and_parent_use_required(self):
        for x in self.b:
            if x["name"]=="sham":
                x["found"] = True
            x["parents"] = 2
        self.assertEqual(set(summarize(self.a,self.b,self.c)[-1]),{"sham","provenance"})
