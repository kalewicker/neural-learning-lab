import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from e07b_worker import choose,gains
sys.path.pop(0)


class ConsolidationTests(unittest.TestCase):
    def test_parent_compression(self):
        hit = [0,0,0,1,6,[]]
        self.assertEqual(gains("nxr?a??",[hit]*3),dict(actual=-3,primitive=3))
        self.assertEqual(gains("nxr?a??",[hit]*4)["actual"],-1)
        self.assertEqual(gains("nxr?a??",[hit]*5)["actual"],1)

    def test_rejection_without_fallback(self):
        decisions = choose({"a":dict(actual=5,primitive=5,saving=None),
                            "b":dict(actual=4,primitive=6,saving=0),
                            "c":dict(actual=-1,primitive=-1,saving=4)})
        self.assertEqual(decisions["actual"],dict(tested=["a"],accepted=[]))
        self.assertEqual(decisions["primitive"]["accepted"],["b"])
        self.assertEqual(decisions["utility"],dict(tested=["a","b","c"],accepted=["c"]))

    def test_ties_and_strict_thresholds(self):
        for choice in choose({p:dict(actual=1,primitive=1,saving=1) for p in "ba"}).values():
            self.assertEqual(choice["accepted"],["a"])
        for choice in choose({"p":dict(actual=0,primitive=0,saving=0)}).values():
            self.assertEqual(choice["accepted"],[])
        self.assertEqual(choose({})["utility"]["tested"],[])
